"""Forward test: score a frozen model against the market on days the bot logged live.

The backtest had to train and test on Open-Meteo Previous Runs, which only steps back in
whole days. The bot's own snapshots hold the latest forecast runs and real quotes at each
decision time, so scoring them is the fair comparison. Nothing here is tuned on these days:
the model is fit once on data that ends before the forward period and saved.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kweather.backtest.report import (
    DECISION_LABELS,
    LABELS,
    _cmp_table,
    _md,
    compare,
    edge_slope,
)
from kweather.backtest.run import Dataset, build_events
from kweather.config import Config
from kweather.evaluation import devig, scores
from kweather.model.brackets import bracket_probs
from kweather.model.features import (
    Decision,
    bias_cutoff,
    build_features,
    decision_time,
    recent_bias,
)
from kweather.model.ngr import NgrFit, fit_ngr

FORWARD_START = date(2026, 11, 27)
MAX_LATE = timedelta(hours=3)
PRELIMINARY_DAYS = 28
FORECASTERS = ("ngr", "mkt", "used")
_TWC = "twc"


@dataclass(frozen=True)
class Snapshots:
    runs: pd.DataFrame
    markets: pd.DataFrame
    forecasts: pd.DataFrame
    quotes: pd.DataFrame


@dataclass(frozen=True)
class ForwardResult:
    events: pd.DataFrame
    brackets: pd.DataFrame
    coverage: pd.DataFrame
    skipped: dict[str, int]
    waiting: int
    fits: list[NgrFit]
    forward_start: date
    obs_end: date | None


# ---------- loading ----------


def _concat(paths: Iterable[Path], usecols: Sequence[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p, usecols=list(usecols), dtype=str) for p in sorted(paths)]
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in usecols})
    return pd.concat(frames, ignore_index=True)


def load_snapshots(snap_dir: Path) -> Snapshots:
    """Read what the bot logged (a checkout of the data branch)."""
    runs = pd.read_csv(snap_dir / "runs.csv", dtype=str)
    runs = runs[runs["status"] == "ok"].copy()
    runs["started_ts"] = pd.to_datetime(runs["started_ts"], utc=True)

    markets = pd.read_csv(snap_dir / "markets.csv", dtype={"ticker": str, "result": str})
    markets["climate_date"] = pd.to_datetime(markets["climate_date"]).dt.date
    markets["close_time"] = pd.to_datetime(markets["close_time"], utc=True)
    if "regime" not in markets:
        markets["regime"] = _TWC

    forecasts = _concat(
        (snap_dir / "forecasts").glob("*.csv"),
        ["run_id", "icao", "climate_date", "model", "tmax_lst_f"],
    )
    forecasts["climate_date"] = pd.to_datetime(forecasts["climate_date"]).dt.date
    forecasts["tmax_lst_f"] = pd.to_numeric(forecasts["tmax_lst_f"], errors="coerce")

    quotes = _concat(
        (snap_dir / "quotes").glob("*.csv"), ["run_id", "ticker", "yes_bid", "yes_ask"]
    )
    for c in ("yes_bid", "yes_ask"):
        quotes[c] = pd.to_numeric(quotes[c], errors="coerce")
    return Snapshots(runs, markets, forecasts, quotes)


# ---------- decision slots ----------


def pick_runs(runs: pd.DataFrame, climate_dates: Iterable[date]) -> pd.DataFrame:
    """For each (climate date, decision type), the earliest run within MAX_LATE of it."""
    starts = runs.sort_values("started_ts")
    ts = starts["started_ts"]
    rows: list[dict[str, Any]] = []
    for d in sorted(set(climate_dates)):
        for dec in Decision:
            t = pd.Timestamp(decision_time(dec, d))
            hit = starts[(ts >= t) & (ts < t + MAX_LATE)]
            row: dict[str, Any] = {
                "climate_date": d,
                "decision": dec.value,
                "decision_ts": t,
                "run_id": None,
                "run_ts": pd.NaT,
                "late_min": math.nan,
            }
            if not hit.empty:
                first = hit.iloc[0]
                row["run_id"] = str(first["run_id"])
                row["run_ts"] = first["started_ts"]
                row["late_min"] = (first["started_ts"] - t).total_seconds() / 60.0
            rows.append(row)
    return pd.DataFrame(rows)


def coverage(slots: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Filled vs expected slots per decision type.

    A slot is due once its decision time has passed (up to the latest run) and counts only
    if the bot was already running then (its window ends after the first run started).
    """
    due = slots.iloc[0:0]
    if not runs.empty:
        first, last = runs["started_ts"].min(), runs["started_ts"].max()
        t = slots["decision_ts"]
        due = slots[(t <= last) & (t + MAX_LATE > first)]
    rows = []
    for dec in Decision:
        s = due[due["decision"] == dec.value]
        filled = s["run_id"].notna()
        rows.append(
            {
                "decision": dec.value,
                "expected": len(s),
                "filled": int(filled.sum()),
                "median_late_min": float(s.loc[filled, "late_min"].median())
                if filled.any()
                else math.nan,
            }
        )
    return pd.DataFrame(rows)


# ---------- model ----------


def training_features(dataset: Dataset, config: Config) -> dict[Decision, pd.DataFrame]:
    """Backfill features per decision type (used for the frozen fits and bias residuals)."""
    return {
        dec: build_features(
            dataset.tmax,
            dataset.obs,
            dataset.tz_by_icao,
            config.weather.deterministic_models,
            config.weather.availability_lag_h,
            dec,
            config.model.recent_bias_halflife_days,
        )
        for dec in Decision
    }


def frozen_fits(
    feats: Mapping[Decision, pd.DataFrame],
    config: Config,
    path: Path,
    icaos: Iterable[str],
    forward_start: date = FORWARD_START,
) -> dict[tuple[str, str], NgrFit]:
    """Load saved fits; fit (and save) only station x decision pairs that are missing.

    Every fit uses climate dates <= forward_start - 2 days, whenever it is computed, so a
    station that joins the live city set later is fit on the same pre-forward data.
    """
    fits: dict[tuple[str, str], NgrFit] = {}
    if path.is_file():
        for d in json.loads(path.read_text(encoding="utf-8")):
            f = NgrFit.from_dict(d)
            fits[(f.icao, f.decision)] = f
    cutoff = forward_start - timedelta(days=2)
    fit_ts = datetime.combine(forward_start, time(0), UTC)
    added = False
    for dec in Decision:
        frame = feats[dec]
        for icao in sorted(set(icaos)):
            if (icao, dec.value) in fits:
                continue
            train = frame[(frame["icao"] == icao) & (frame["climate_date"] <= cutoff)]
            if train.empty:
                continue
            fit = fit_ngr(
                train,
                config.weather.deterministic_models,
                icao=icao,
                decision=dec.value,
                sigma_floor_f=config.model.sigma_floor_f,
                min_training_days=config.model.min_training_days,
                fit_ts=fit_ts,
            )
            if fit is not None:
                fits[(icao, dec.value)] = fit
                added = True
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(fits.values(), key=lambda f: (f.icao, f.decision))
        path.write_text(json.dumps([f.to_dict() for f in ordered], indent=1) + "\n", "utf-8")
    return fits


def bias_residuals(
    feats: Mapping[Decision, pd.DataFrame],
) -> dict[tuple[str, str], dict[date, float]]:
    """cli - xbar per station and decision type, from the backfill features."""
    out: dict[tuple[str, str], dict[date, float]] = {}
    for dec, frame in feats.items():
        r = frame["cli_high_f"] - frame["xbar"]
        ok = np.isfinite(r.to_numpy(dtype=float))
        for icao, d, v in zip(frame["icao"][ok], frame["climate_date"][ok], r[ok], strict=True):
            out.setdefault((str(icao), dec.value), {})[d] = float(v)
    return out


def forward_features(
    tmax: Mapping[str, float],
    models: Sequence[str],
    icao: str,
    climate_date: date,
    decision: Decision,
    residuals: Mapping[date, float],
    halflife_days: float,
) -> pd.DataFrame:
    """One feature row built the same way as model.features.build_features."""
    values = np.array([tmax.get(m, math.nan) for m in models], dtype=float)
    ok = np.isfinite(values)
    n = int(ok.sum())
    xbar = float(values[ok].mean()) if n else math.nan
    s = float(np.sqrt(((values[ok] - xbar) ** 2).mean())) if n else math.nan
    angle = 2.0 * math.pi * climate_date.timetuple().tm_yday / 365.25
    row: dict[str, Any] = {"icao": icao, "climate_date": climate_date, "decision": decision.value}
    for m, v in zip(models, values, strict=True):
        row[f"tmax_{m}"] = float(v)
    row.update(
        n_models=n,
        xbar=xbar,
        s=s,
        sin_doy=math.sin(angle),
        cos_doy=math.cos(angle),
        bias_r=recent_bias(residuals, bias_cutoff(decision, climate_date), halflife_days),
    )
    return pd.DataFrame([row])


# ---------- scoring ----------


def run_forward(
    snap: Snapshots,
    dataset: Dataset,
    config: Config,
    fits_path: Path,
    forward_start: date = FORWARD_START,
) -> ForwardResult:
    models = config.weather.deterministic_models
    halflife = config.model.recent_bias_halflife_days
    blend_w = config.trading.blend_weight_model

    mk = snap.markets[snap.markets["climate_date"] >= forward_start]
    settled = (
        mk["result"].fillna("").str.lower().isin(["yes", "no"]).groupby(mk["event_ticker"]).all()
    )
    waiting = int((~settled).sum())
    skipped: dict[str, int] = {}
    events = build_events(mk[mk["event_ticker"].isin(settled[settled].index)], skipped)

    slots = pick_runs(snap.runs, mk["climate_date"])
    cov = coverage(slots, snap.runs)

    feats = training_features(dataset, config)
    # Fit every live station now, before any of its forward days has settled.
    fits = frozen_fits(feats, config, fits_path, set(mk["icao"].astype(str)), forward_start)
    residuals = bias_residuals(feats)

    fc: dict[tuple[str, str, date], dict[str, float]] = {}
    for r in snap.forecasts.to_dict("records"):
        key = (str(r["run_id"]), str(r["icao"]), r["climate_date"])
        fc.setdefault(key, {})[str(r["model"])] = float(r["tmax_lst_f"])
    quotes = {
        (str(r["run_id"]), str(r["ticker"])): (r["yes_bid"], r["yes_ask"])
        for r in snap.quotes.to_dict("records")
    }
    slot = {(r["climate_date"], r["decision"]): r for r in slots.to_dict("records")}

    reasons: Counter[str] = Counter(skipped)
    ev_rows: list[dict[str, Any]] = []
    br_rows: list[dict[str, Any]] = []
    for ev in events:
        for dec in Decision:
            s = slot.get((ev.climate_date, dec.value))
            if s is None or pd.isna(s["run_id"]):
                reasons["no_run_in_slot"] += 1
                continue
            run_id = str(s["run_id"])
            fit = fits.get((ev.icao, dec.value))
            if fit is None:
                reasons["no_model_for_station"] += 1
                continue
            tmax = fc.get((run_id, ev.icao, ev.climate_date))
            if not tmax:
                reasons["no_forecast"] += 1
                continue
            row = forward_features(
                tmax,
                models,
                ev.icao,
                ev.climate_date,
                dec,
                residuals.get((ev.icao, dec.value), {}),
                halflife,
            )
            mu_a, sigma_a = fit.predict(row)
            mu, sigma = float(mu_a[0]), float(sigma_a[0])
            if not (math.isfinite(mu) and math.isfinite(sigma)):
                reasons["too_few_models"] += 1
                continue
            q = [quotes.get((run_id, t)) for t in ev.tickers]
            if any(x is None for x in q):
                reasons["missing_quote"] += 1
                continue
            book = [x for x in q if x is not None]
            mids = [devig.scoring_mid(_num(b), _num(a)) for b, a in book]
            p_mkt = devig.proportional(mids)
            if p_mkt is None:
                reasons["no_market_probability"] += 1
                continue
            p_ngr = bracket_probs(mu, sigma, ev.brackets)
            probs = {"ngr": p_ngr, "mkt": p_mkt, "used": blend_w * p_ngr + (1 - blend_w) * p_mkt}

            er: dict[str, Any] = {
                "event_ticker": ev.event_ticker,
                "icao": ev.icao,
                "climate_date": ev.climate_date,
                "decision": dec.value,
                "run_id": run_id,
                "late_min": s["late_min"],
                "n_brackets": len(ev.brackets),
                "mu_ngr": mu,
                "sigma_ngr": sigma,
            }
            for f, p in probs.items():
                er[f"logloss_{f}"] = float(scores.log_loss(np.array([p[ev.outcome]]))[0])
                er[f"brier_{f}"] = scores.brier_multi(p, ev.outcome)
                er[f"rps_{f}"] = scores.rps(p, ev.outcome)
            ev_rows.append(er)
            for i, (ticker, (bid, ask)) in enumerate(zip(ev.tickers, book, strict=True)):
                br_rows.append(
                    {
                        "event_ticker": ev.event_ticker,
                        "ticker": ticker,
                        "icao": ev.icao,
                        "climate_date": ev.climate_date,
                        "decision": dec.value,
                        "outcome": int(i == ev.outcome),
                        "yes_bid": bid,
                        "yes_ask": ask,
                        **{f"p_{f}": float(p[i]) for f, p in probs.items()},
                    }
                )

    obs = dataset.obs.dropna(subset=["cli_high_f"])
    return ForwardResult(
        events=pd.DataFrame(ev_rows),
        brackets=pd.DataFrame(br_rows),
        coverage=cov,
        skipped=dict(sorted(reasons.items())),
        waiting=waiting,
        fits=sorted(fits.values(), key=lambda f: (f.icao, f.decision)),
        forward_start=forward_start,
        obs_end=max(obs["climate_date"]) if not obs.empty else None,
    )


def _num(v: object) -> float | None:
    if v is None:
        return None
    x = float(str(v))
    return None if math.isnan(x) else x


# ---------- report ----------


def _scores(events: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "forecaster": LABELS[f],
                "log loss": events[f"logloss_{f}"].mean(),
                "Brier": events[f"brier_{f}"].mean(),
                "RPS": events[f"rps_{f}"].mean(),
            }
            for f in FORECASTERS
        ]
    )


def _by_decision(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dec in Decision:
        e = events[events["decision"] == dec.value]
        row: dict[str, Any] = {"decision": DECISION_LABELS[dec.value], "city-days": len(e)}
        for f in FORECASTERS:
            row[LABELS[f]] = e[f"logloss_{f}"].mean() if len(e) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def write_forward_report(result: ForwardResult, out_dir: Path, now: datetime | None = None) -> Path:
    """Write forward.md and forward_events.csv; return the markdown path."""
    now = now or datetime.now(UTC)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = result.events
    ev.to_csv(out_dir / "forward_events.csv", index=False)
    cutoff = result.forward_start - timedelta(days=2)
    n_dates = ev["climate_date"].nunique() if len(ev) else 0

    lines = [
        "# Forward test",
        "",
        f"Generated {now:%Y-%m-%d %H:%M} UTC · forward period from {result.forward_start} · "
        f"model frozen on climate days up to {cutoff} ({len(result.fits)} station x decision "
        "fits in `forward_fits.json`).",
        "",
        "The bot logs the latest forecast runs and live quotes at each decision time. Here the "
        "frozen model and the market are scored on the same snapshots once each day settles. "
        "The model was trained on older forecasts (fixed one- or two-day-old runs) than it "
        "now receives, so its spread is probably too wide; that works against the model.",
        "",
        "## So far",
        "",
    ]
    if ev.empty:
        lines += ["No settled city-day has a scored snapshot yet.", ""]
    else:
        latest = max(ev["climate_date"])
        lines += [
            f"{len(ev)} scored city-day-decisions over {n_dates} dates (latest {latest}).",
            "",
        ]
        if n_dates < PRELIMINARY_DAYS:
            lines += [
                f"**Preliminary:** fewer than {PRELIMINARY_DAYS} dates. "
                "Read the numbers below as a progress check, not a verdict.",
                "",
            ]
        lines += [_md(_scores(ev)), ""]
        lines += ["## Model vs market (paired by date)", ""]
        cmps = [
            compare(ev, "used", "mkt", "blend minus market"),
            compare(ev, "ngr", "mkt", "NGR minus market"),
        ]
        if n_dates < 3:
            lines += ["Needs at least 3 dates.", ""]
        else:
            lines += [
                _cmp_table(cmps),
                "",
                "Negative differences favor the model. CIs come from a 7-day moving-block "
                "bootstrap; the Diebold-Mariano test uses the Harvey-Leybourne-Newbold "
                "correction.",
                "",
            ]
        slope, lo, hi, n = edge_slope(result.brackets)
        if math.isfinite(slope):
            lines += [f"Edge-bucket slope: {slope:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], {n} "
                      "bracket-days.", ""]  # fmt: skip
        else:
            lines += ["Edge-bucket slope: needs at least 10 dates.", ""]
        lines += ["By decision time (log loss):", "", _md(_by_decision(ev)), ""]

    cov = result.coverage.copy()
    cov["decision"] = [DECISION_LABELS[d] for d in cov["decision"]]
    cov = cov.rename(
        columns={
            "expected": "slots due",
            "filled": "slots with a run",
            "median_late_min": "median minutes late",
        }
    )
    lines += [
        "## Snapshot coverage",
        "",
        "A slot counts when a snapshot run started within 3 hours after the decision time.",
        "",
        _md(cov, ".0f"),
        "",
        "## Not scored",
        "",
        f"- Events waiting to settle: {result.waiting}",
    ]
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in result.skipped.items()]
    lines += [
        "",
        f"Official highs in the backfill run through {result.obs_end}; the recent-bias "
        "feature uses them. Refresh with `kweather backfill --skip-candles`.",
        "",
    ]
    path = out_dir / "forward.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
