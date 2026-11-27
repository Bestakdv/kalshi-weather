from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from kweather.model.features import (
    Decision,
    bias_cutoff,
    build_features,
    decision_time,
    previous_runs_offset,
    recent_bias,
)
from kweather.timeutil import climate_day_window

NY = "America/New_York"
LA = "America/Los_Angeles"
D = date(2026, 1, 15)


def test_decision_values() -> None:
    assert Decision.D1_EVENING.value == "d1_2320"
    assert Decision.D1_MORNING.value == "d1_1520"
    assert Decision.D0_MORNING.value == "d0_1220"


def test_decision_time_is_utc_on_the_right_day() -> None:
    assert decision_time(Decision.D1_EVENING, D) == datetime(2026, 1, 14, 23, 20, tzinfo=UTC)
    assert decision_time(Decision.D1_MORNING, D) == datetime(2026, 1, 14, 15, 20, tzinfo=UTC)
    assert decision_time(Decision.D0_MORNING, D) == datetime(2026, 1, 15, 12, 20, tzinfo=UTC)


@pytest.mark.parametrize("lag", [5.0, 8.0])
def test_previous_runs_offset_nyc_examples(lag: float) -> None:
    for decision, expected in [
        (Decision.D1_EVENING, 2),
        (Decision.D1_MORNING, 2),
        (Decision.D0_MORNING, 1),
    ]:
        t = decision_time(decision, D)
        assert previous_runs_offset(D, NY, t, lag) == expected


def test_previous_runs_offset_lax_d0_depends_on_lag() -> None:
    t = decision_time(Decision.D0_MORNING, D)
    assert previous_runs_offset(D, LA, t, 5.0) == 1  # GFS
    assert previous_runs_offset(D, LA, t, 8.0) == 2  # ECMWF


def test_previous_runs_offset_exact_boundary_is_allowed() -> None:
    # NYC last window hour is D+1 04Z; with lag 28 h it lands exactly 24 h after t = D+1 08Z.
    t = datetime(2026, 1, 16, 8, 0, tzinfo=UTC)
    assert previous_runs_offset(D, NY, t, 28.0) == 1
    assert previous_runs_offset(D, NY, t, 28.0 + 1e-6) == 2


def test_previous_runs_offset_is_at_least_one() -> None:
    t = datetime(2026, 1, 20, tzinfo=UTC)
    assert previous_runs_offset(D, NY, t, 5.0) == 1


def test_previous_runs_offset_rejects_naive_time() -> None:
    with pytest.raises(ValueError):
        previous_runs_offset(D, NY, datetime(2026, 1, 15, 12, 20), 5.0)


def _brute_force_offset(climate_date: date, tz: str, t: datetime, lag_h: float) -> int:
    start, _ = climate_day_window(climate_date, tz)
    hours = [start + timedelta(hours=k) for k in range(24)]
    lag = timedelta(hours=lag_h)
    n = 1
    while not all(h - timedelta(hours=24 * n) + lag <= t for h in hours):
        n += 1
    return n


@pytest.mark.parametrize(
    "tz",
    [NY, "America/Chicago", "America/Denver", "America/Phoenix", LA, "America/Anchorage"],
)
def test_previous_runs_offset_matches_brute_force(tz: str) -> None:
    dates = [
        date(2026, 1, 15),
        date(2026, 3, 8),  # spring DST switch
        date(2026, 3, 9),
        date(2026, 7, 1),
        date(2026, 11, 1),  # fall DST switch
        date(2026, 11, 2),
        date(2024, 2, 29),
    ]
    for climate_date in dates:
        for decision in Decision:
            t = decision_time(decision, climate_date)
            for lag in (0.0, 2.5, 5.0, 6.0, 8.0, 13.25, 30.0):
                got = previous_runs_offset(climate_date, tz, t, lag)
                assert got == _brute_force_offset(climate_date, tz, t, lag), (
                    tz,
                    climate_date,
                    decision,
                    lag,
                )


def test_bias_cutoff_by_decision() -> None:
    assert bias_cutoff(Decision.D1_EVENING, D) == date(2026, 1, 13)
    assert bias_cutoff(Decision.D1_MORNING, D) == date(2026, 1, 13)
    assert bias_cutoff(Decision.D0_MORNING, D) == date(2026, 1, 14)


def test_recent_bias_exponential_weights() -> None:
    cutoff = date(2026, 1, 20)
    residuals = {cutoff: 2.0, date(2026, 1, 10): 4.0}
    # Weights 1 and 0.5 with a 10-day half-life: (2 + 0.5 * 4) / 1.5.
    assert recent_bias(residuals, cutoff, 10.0) == pytest.approx(4.0 / 1.5)


def test_recent_bias_ignores_dates_after_cutoff() -> None:
    cutoff = date(2026, 1, 20)
    residuals = {cutoff: 2.0, date(2026, 1, 10): 4.0, date(2026, 1, 21): 100.0}
    assert recent_bias(residuals, cutoff, 10.0) == pytest.approx(4.0 / 1.5)


def test_recent_bias_ignores_non_finite() -> None:
    cutoff = date(2026, 1, 20)
    residuals = {cutoff: float("nan"), date(2026, 1, 19): 3.0, date(2026, 1, 18): float("inf")}
    assert recent_bias(residuals, cutoff, 10.0) == pytest.approx(3.0)


def test_recent_bias_without_usable_days_is_zero() -> None:
    cutoff = date(2026, 1, 20)
    assert recent_bias({}, cutoff, 10.0) == 0.0
    assert recent_bias({date(2026, 1, 21): 5.0}, cutoff, 10.0) == 0.0


# --- build_features -------------------------------------------------------------------------

MODELS = ["gfs", "ecmwf"]
LAGS = {"gfs": 5.0, "ecmwf": 8.0}
TZ = {"KNYC": NY, "KLAX": LA}
DAYS = [date(2026, 1, 10), date(2026, 1, 11), date(2026, 1, 12)]


def _tmax_value(icao: str, day: date, model: str, offset: int) -> float:
    """Encodes the inputs so the chosen day offset can be read back from the value."""
    station = 0.0 if icao == "KNYC" else 30.0
    shift = 0.0 if model == "gfs" else 2.0
    return 40.0 + station + day.day + shift + 100.0 * (offset - 1)


def _tmax_frame(drop: set[tuple[str, date, str, int]] | None = None) -> pd.DataFrame:
    rows = []
    for icao in TZ:
        for day in DAYS:
            for model in MODELS:
                for offset in (1, 2, 3):
                    value = _tmax_value(icao, day, model, offset)
                    if drop and (icao, day, model, offset) in drop:
                        value = math.nan
                    rows.append(
                        {
                            "icao": icao,
                            "climate_date": day,
                            "model": model,
                            "day_offset": offset,
                            "tmax_lst_f": value,
                        }
                    )
    return pd.DataFrame(rows)


def _obs_frame() -> pd.DataFrame:
    rows = []
    for icao in TZ:
        for day in DAYS:
            # CLI high runs 3 above the model mean on day 10, 1 above on day 11, missing on 12.
            extra = {10: 3.0, 11: 1.0, 12: math.nan}[day.day]
            station = 0.0 if icao == "KNYC" else 30.0
            rows.append(
                {"icao": icao, "climate_date": day, "cli_high_f": 41.0 + station + day.day + extra}
            )
    return pd.DataFrame(rows)


def _features(decision: Decision, halflife: float = 10.0) -> pd.DataFrame:
    return build_features(_tmax_frame(), _obs_frame(), TZ, MODELS, LAGS, decision, halflife)


def test_build_features_columns_and_order() -> None:
    out = _features(Decision.D0_MORNING)
    assert list(out.columns) == [
        "icao",
        "climate_date",
        "decision",
        "decision_ts",
        "tmax_gfs",
        "tmax_ecmwf",
        "n_models",
        "xbar",
        "s",
        "sin_doy",
        "cos_doy",
        "bias_r",
        "cli_high_f",
    ]
    keys = list(zip(out["icao"], out["climate_date"], strict=True))
    assert keys == [("KLAX", d) for d in DAYS] + [("KNYC", d) for d in DAYS]
    assert list(out.index) == list(range(len(out)))
    assert (out["decision"] == "d0_1220").all()
    first_ts = pd.Timestamp(out["decision_ts"].iloc[0]).to_pydatetime()
    assert first_ts == datetime(2026, 1, 10, 12, 20, tzinfo=UTC)


def test_build_features_picks_offset_per_model_and_station() -> None:
    out = _features(Decision.D0_MORNING).set_index(["icao", "climate_date"])
    nyc = out.loc[("KNYC", DAYS[0])]
    assert nyc["tmax_gfs"] == _tmax_value("KNYC", DAYS[0], "gfs", 1)
    assert nyc["tmax_ecmwf"] == _tmax_value("KNYC", DAYS[0], "ecmwf", 1)
    lax = out.loc[("KLAX", DAYS[0])]
    assert lax["tmax_gfs"] == _tmax_value("KLAX", DAYS[0], "gfs", 1)
    assert lax["tmax_ecmwf"] == _tmax_value("KLAX", DAYS[0], "ecmwf", 2)


def test_build_features_d1_uses_offset_two_in_nyc() -> None:
    out = _features(Decision.D1_EVENING).set_index(["icao", "climate_date"])
    nyc = out.loc[("KNYC", DAYS[1])]
    assert nyc["tmax_gfs"] == _tmax_value("KNYC", DAYS[1], "gfs", 2)
    assert nyc["tmax_ecmwf"] == _tmax_value("KNYC", DAYS[1], "ecmwf", 2)
    assert nyc["decision"] == "d1_2320"


def test_build_features_mean_spread_and_season() -> None:
    out = _features(Decision.D0_MORNING).set_index(["icao", "climate_date"])
    row = out.loc[("KNYC", DAYS[0])]
    assert row["n_models"] == 2
    assert row["xbar"] == pytest.approx(51.0)  # 50 and 52
    assert row["s"] == pytest.approx(1.0)  # population SD of 50 and 52
    doy = 10
    assert row["sin_doy"] == pytest.approx(math.sin(2 * math.pi * doy / 365.25))
    assert row["cos_doy"] == pytest.approx(math.cos(2 * math.pi * doy / 365.25))
    assert row["cli_high_f"] == pytest.approx(54.0)


def test_build_features_bias_uses_only_published_days() -> None:
    out = _features(Decision.D0_MORNING).set_index(["icao", "climate_date"])
    # NYC residuals cli - xbar: day 10 -> +3, day 11 -> +1, day 12 -> NaN (no CLI).
    assert out.loc[("KNYC", DAYS[0]), "bias_r"] == 0.0
    assert out.loc[("KNYC", DAYS[1]), "bias_r"] == pytest.approx(3.0)
    w = 0.5 ** (1 / 10)
    assert out.loc[("KNYC", DAYS[2]), "bias_r"] == pytest.approx((1.0 + 3.0 * w) / (1.0 + w))


def test_build_features_bias_cutoff_for_d1() -> None:
    out = _features(Decision.D1_MORNING).set_index(["icao", "climate_date"])
    # D-1 decisions may only see D-2: day 11 sees nothing, day 12 sees day 10.
    assert out.loc[("KNYC", DAYS[1]), "bias_r"] == 0.0
    row10 = out.loc[("KNYC", DAYS[0])]
    resid10 = row10["cli_high_f"] - row10["xbar"]
    assert out.loc[("KNYC", DAYS[2]), "bias_r"] == pytest.approx(resid10)


def test_build_features_bias_matches_recent_bias() -> None:
    out = _features(Decision.D0_MORNING, halflife=3.0)
    for icao, group in out.groupby("icao"):
        residuals = dict(
            zip(group["climate_date"], group["cli_high_f"] - group["xbar"], strict=True)
        )
        for day, bias in zip(group["climate_date"], group["bias_r"], strict=True):
            cutoff = bias_cutoff(Decision.D0_MORNING, day)
            assert bias == pytest.approx(recent_bias(residuals, cutoff, 3.0)), (icao, day)


def test_build_features_missing_model_and_offset() -> None:
    tmax = _tmax_frame({("KNYC", DAYS[0], "ecmwf", 1)})
    # Offset 2 for KLAX ecmwf is absent altogether, not just NaN.
    absent = (
        (tmax["icao"] == "KLAX")
        & (tmax["climate_date"] == DAYS[0])
        & (tmax["model"] == "ecmwf")
        & (tmax["day_offset"] == 2)
    )
    out = build_features(
        tmax[~absent], _obs_frame(), TZ, MODELS, LAGS, Decision.D0_MORNING, 10.0
    ).set_index(["icao", "climate_date"])
    for key in [("KNYC", DAYS[0]), ("KLAX", DAYS[0])]:
        row = out.loc[key]
        assert np.isnan(row["tmax_ecmwf"])
        assert row["n_models"] == 1
        assert row["xbar"] == row["tmax_gfs"]
        assert row["s"] == 0.0


def test_build_features_no_models_gives_nan_mean() -> None:
    drop = {("KNYC", DAYS[0], m, 1) for m in MODELS}
    out = build_features(
        _tmax_frame(drop), _obs_frame(), TZ, MODELS, LAGS, Decision.D0_MORNING, 10.0
    ).set_index(["icao", "climate_date"])
    row = out.loc[("KNYC", DAYS[0])]
    assert row["n_models"] == 0
    assert np.isnan(row["xbar"])
    assert np.isnan(row["s"])
    # A day without a mean contributes no residual to later bias.
    assert out.loc[("KNYC", DAYS[1]), "bias_r"] == 0.0


def test_build_features_missing_obs_gives_nan_cli() -> None:
    obs = _obs_frame()
    out = build_features(
        _tmax_frame(), obs[obs["icao"] != "KLAX"], TZ, MODELS, LAGS, Decision.D0_MORNING, 10.0
    )
    lax = out[out["icao"] == "KLAX"]
    assert lax["cli_high_f"].isna().all()
    assert (lax["bias_r"] == 0.0).all()


def test_build_features_empty_input_keeps_columns() -> None:
    empty = _tmax_frame().iloc[0:0]
    out = build_features(empty, _obs_frame(), TZ, MODELS, LAGS, Decision.D0_MORNING, 10.0)
    assert out.empty
    assert "tmax_gfs" in out.columns
    assert "bias_r" in out.columns
