"""Leak-free forecast features per station, climate date and decision time."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum

import numpy as np
import pandas as pd

from kweather.timeutil import climate_day_window, ensure_utc

_DAY_S = 86400.0


class Decision(StrEnum):
    """Decision times; the value is used in file names and CSV columns."""

    D1_EVENING = "d1_2320"  # 23:20Z on D-1
    D1_MORNING = "d1_1520"  # 15:20Z on D-1
    D0_MORNING = "d0_1220"  # 12:20Z on D


_DECISION_CLOCK: dict[Decision, tuple[int, time]] = {
    Decision.D1_EVENING: (-1, time(23, 20)),
    Decision.D1_MORNING: (-1, time(15, 20)),
    Decision.D0_MORNING: (0, time(12, 20)),
}


def decision_time(decision: Decision, climate_date: date) -> datetime:
    """UTC instant at which the decision for climate date D is made."""
    day_shift, clock = _DECISION_CLOCK[decision]
    day = climate_date + timedelta(days=day_shift)
    return datetime.combine(day, clock, tzinfo=UTC)


def previous_runs_offset(climate_date: date, tz: str, decision_ts: datetime, lag_h: float) -> int:
    """Smallest Previous Runs day offset N whose runs were all published by decision_ts.

    Every hour h of the climate-day window needs h - 24 h * N + lag <= t, so the binding
    hour is the last one: N = max(1, ceil((last_hour + lag - t) / 24 h)).
    """
    t = ensure_utc(decision_ts)
    start, _ = climate_day_window(climate_date, tz)
    last_hour = start + timedelta(hours=23)
    needed_s = (last_hour - t).total_seconds() + lag_h * 3600.0
    return max(1, math.ceil(needed_s / _DAY_S))


def bias_cutoff(decision: Decision, climate_date: date) -> date:
    """Latest climate date whose CLI high is published by the decision time."""
    lag_days = 2 if decision in (Decision.D1_EVENING, Decision.D1_MORNING) else 1
    return climate_date - timedelta(days=lag_days)


def recent_bias(residuals: Mapping[date, float], cutoff: date, halflife_days: float) -> float:
    """Exponentially weighted mean of residuals on dates <= cutoff; 0.0 when there are none."""
    num = 0.0
    den = 0.0
    for d, r in residuals.items():
        if d > cutoff or not math.isfinite(r):
            continue
        w = 0.5 ** ((cutoff - d).days / halflife_days)
        num += w * r
        den += w
    return num / den if den > 0.0 else 0.0


def _bias_column(
    dates: Sequence[date], residuals: np.ndarray, cutoffs: Sequence[date], halflife_days: float
) -> np.ndarray:
    """Vectorized recent_bias for every row of one station."""
    if len(dates) == 0:
        return np.zeros(0)
    day = np.array([d.toordinal() for d in dates], dtype=float)
    cut = np.array([c.toordinal() for c in cutoffs], dtype=float)
    finite = np.isfinite(residuals)
    age = cut[:, None] - day[None, :]  # rows: target day, columns: residual day
    usable = (age >= 0.0) & finite[None, :]
    weights = np.where(usable, 0.5 ** (np.where(usable, age, 0.0) / halflife_days), 0.0)
    den = weights.sum(axis=1)
    num = weights @ np.where(finite, residuals, 0.0)
    out = np.zeros(len(dates))
    np.divide(num, den, out=out, where=den > 0.0)
    return out


def build_features(
    tmax: pd.DataFrame,
    obs: pd.DataFrame,
    tz_by_icao: Mapping[str, str],
    models: Sequence[str],
    lags: Mapping[str, float],
    decision: Decision,
    halflife_days: float,
) -> pd.DataFrame:
    """One feature row per (icao, climate_date) for a decision type, using no future data."""
    model_cols = [f"tmax_{m}" for m in models]
    columns = [
        "icao",
        "climate_date",
        "decision",
        "decision_ts",
        *model_cols,
        "n_models",
        "xbar",
        "s",
        "sin_doy",
        "cos_doy",
        "bias_r",
        "cli_high_f",
    ]
    keys = (
        tmax[["icao", "climate_date"]]
        .drop_duplicates()
        .sort_values(["icao", "climate_date"])
        .reset_index(drop=True)
    )
    if keys.empty:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})

    icaos = [str(i) for i in keys["icao"]]
    dates: list[date] = list(keys["climate_date"])
    ts = [decision_time(decision, d) for d in dates]

    # Which previous-runs offset each model may use, then look those rows up.
    lookup = (
        tmax.drop_duplicates(["icao", "climate_date", "model", "day_offset"], keep="last")
        .set_index(["icao", "climate_date", "model", "day_offset"])["tmax_lst_f"]
        .astype(float)
    )
    values = np.full((len(keys), len(models)), np.nan)
    for j, model in enumerate(models):
        wanted = [
            (icao, d, model, previous_runs_offset(d, tz_by_icao[icao], t, lags[model]))
            for icao, d, t in zip(icaos, dates, ts, strict=True)
        ]
        idx = pd.MultiIndex.from_tuples(wanted, names=lookup.index.names)
        values[:, j] = lookup.reindex(idx).to_numpy(dtype=float)

    available = np.isfinite(values)
    n_models = available.sum(axis=1)
    masked = np.where(available, values, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = masked.sum(axis=1) / n_models
        var = np.where(available, (values - xbar[:, None]) ** 2, 0.0).sum(axis=1) / n_models
    xbar = np.where(n_models > 0, xbar, np.nan)
    s = np.where(n_models > 0, np.sqrt(var), np.nan)

    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    angle = 2.0 * np.pi * doy / 365.25

    obs_lookup = (
        obs.drop_duplicates(["icao", "climate_date"], keep="last")
        .set_index(["icao", "climate_date"])["cli_high_f"]
        .astype(float)
    )
    cli = obs_lookup.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(dtype=float)

    out = pd.DataFrame(
        {
            "icao": icaos,
            "climate_date": dates,
            "decision": decision.value,
            "decision_ts": pd.to_datetime(ts, utc=True),
        }
    )
    for j, col in enumerate(model_cols):
        out[col] = values[:, j]
    out["n_models"] = n_models.astype(int)
    out["xbar"] = xbar
    out["s"] = s
    out["sin_doy"] = np.sin(angle)
    out["cos_doy"] = np.cos(angle)

    bias = np.zeros(len(out))
    residual = cli - xbar
    cutoffs = [bias_cutoff(decision, d) for d in dates]
    for _, idx_arr in out.groupby("icao").indices.items():
        rows = np.asarray(idx_arr)
        bias[rows] = _bias_column(
            [dates[i] for i in rows], residual[rows], [cutoffs[i] for i in rows], halflife_days
        )
    out["bias_r"] = bias
    out["cli_high_f"] = cli
    return out[columns]
