"""Walk-forward backtest: monthly refits, every bracket-day scored, flat-size trade simulation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kweather.config import Config
from kweather.evaluation import devig, scores
from kweather.kalshi_client.fees import taker_fee
from kweather.markets.rules import Bracket
from kweather.model.brackets import NonTilingError, bracket_probs, check_tiling
from kweather.model.features import Decision, build_features
from kweather.model.ngr import NgrFit, fit_ngr

HOLDOUT_START = date(2026, 8, 1)
GAUSSIAN = ("clim", "raw", "ngr")
MARKET = ("mkt", "mkt_pow")
FORECASTERS = (*GAUSSIAN, *MARKET, "used")
CLIM_WINDOW_DAYS = 15
# Time from each decision to the next scheduled scan; alerts are cancelled 10 min before it.
NEXT_SCAN = {
    Decision.D1_EVENING: timedelta(hours=13),
    Decision.D1_MORNING: timedelta(hours=4),
    Decision.D0_MORNING: timedelta(hours=3),
}
CANCEL_LEAD = timedelta(minutes=10)
CLOSE_BUFFER = timedelta(hours=2)
SIM_CONTRACTS = 1
_ONE_CENT = 0.01


@dataclass(frozen=True)
class Dataset:
    obs: pd.DataFrame
    tmax: pd.DataFrame
    markets: pd.DataFrame
    candles: pd.DataFrame
    tz_by_icao: dict[str, str]


@dataclass(frozen=True)
class Event:
    event_ticker: str
    series: str
    icao: str
    climate_date: date
    regime: str
    tickers: tuple[str, ...]
    brackets: tuple[Bracket, ...]
    outcome: int
    close_time: datetime


@dataclass(frozen=True)
class BacktestResult:
    predictions: pd.DataFrame
    events: pd.DataFrame
    brackets: pd.DataFrame
    trades: pd.DataFrame
    fits: list[NgrFit]
    skipped: dict[str, int]
    params: dict[str, Any]


# ---------- loading ----------


def _dates(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col).dt.date


def load_dataset(data_dir: Path) -> Dataset:
    """Read the backfill outputs from a data directory."""
    bt = data_dir / "backtest"
    obs = pd.read_csv(data_dir / "observations.csv", dtype={"icao": str})
    obs["climate_date"] = _dates(obs["climate_date"])
    obs["cli_high_f"] = pd.to_numeric(obs["cli_high_f"], errors="coerce")

    tmax = pd.read_csv(bt / "tmax_previous_runs.csv", dtype={"icao": str, "model": str})
    tmax["climate_date"] = _dates(tmax["climate_date"])
    tmax["day_offset"] = tmax["day_offset"].astype(int)
    tmax["tmax_lst_f"] = pd.to_numeric(tmax["tmax_lst_f"], errors="coerce")

    markets = pd.read_csv(bt / "markets.csv", dtype={"ticker": str, "result": str})
    markets["climate_date"] = _dates(markets["climate_date"])
    markets["close_time"] = pd.to_datetime(markets["close_time"], utc=True)

    frames = [pd.read_csv(p) for p in sorted((bt / "candles").glob("*.csv"))]
    candles = pd.concat(frames, ignore_index=True) if frames else _empty_candles()
    candles["end_period_ts"] = pd.to_datetime(candles["end_period_ts"], utc=True)
    for c in ("yes_bid_close", "yes_ask_close", "price_low", "price_high"):
        candles[c] = pd.to_numeric(candles[c], errors="coerce")

    stations = json.loads((data_dir / "stations.json").read_text(encoding="utf-8"))
    tz_by_icao = {str(s["icao"]): str(s["tz"]) for s in stations.values()}
    return Dataset(obs, tmax, markets, candles, tz_by_icao)


def _empty_candles() -> pd.DataFrame:
    cols = ["ticker", "end_period_ts", "yes_bid_close", "yes_ask_close", "price_low", "price_high"]
    return pd.DataFrame({c: [] for c in cols})


# ---------- forecasts ----------


def _next_month(m: date) -> date:
    return date(m.year + (m.month == 12), m.month % 12 + 1, 1)


def climatology(
    obs_dates: Sequence[date], highs: np.ndarray, targets: Sequence[date], floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Day-of-year normal and SD from observed highs within +-15 days (circular)."""
    if len(obs_dates) == 0:
        nan = np.full(len(targets), np.nan)
        return nan, nan.copy()
    od = np.array([d.timetuple().tm_yday for d in obs_dates])
    td = np.array([d.timetuple().tm_yday for d in targets])
    dist = np.abs(td[:, None] - od[None, :])
    dist = np.minimum(dist, 365 - dist)
    mask = dist <= CLIM_WINDOW_DAYS
    counts = mask.sum(axis=1)
    sums = (mask * highs[None, :]).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = sums / counts
        var = (mask * (highs[None, :] - mu[:, None]) ** 2).sum(axis=1) / (counts - 1)
    sigma = np.maximum(np.sqrt(var), floor)
    enough = counts >= 10
    return np.where(enough, mu, np.nan), np.where(enough, sigma, np.nan)


def walk_forward(
    features: pd.DataFrame, obs: pd.DataFrame, config: Config, decision: Decision
) -> tuple[pd.DataFrame, list[NgrFit]]:
    """mu/sigma for climatology, raw ensemble mean and NGR; refit monthly.

    Month M is predicted from fits on climate days <= M - 2 days: the latest CLI high
    published before any decision for a day in M (D-1 decisions on the 1st see CLI to M - 2).
    """
    models = config.weather.deterministic_models
    floor = config.model.sigma_floor_f
    out: list[pd.DataFrame] = []
    fits: list[NgrFit] = []
    for icao, frame in features.groupby("icao", sort=True):
        f = frame.sort_values("climate_date")
        st_obs = obs[(obs["icao"] == icao) & obs["cli_high_f"].notna()]
        months = sorted({d.replace(day=1) for d in f["climate_date"]})
        for m in months:
            cutoff = m - timedelta(days=2)
            train = f[f["climate_date"] <= cutoff]
            test = f[(f["climate_date"] >= m) & (f["climate_date"] < _next_month(m))].copy()
            fit = fit_ngr(
                train,
                models,
                icao=str(icao),
                decision=decision.value,
                sigma_floor_f=floor,
                min_training_days=config.model.min_training_days,
                fit_ts=datetime.combine(m, time(0), UTC),
            )
            if fit is None or test.empty:
                continue
            fits.append(fit)
            mu, sigma = fit.predict(test)
            test["mu_ngr"], test["sigma_ngr"] = mu, sigma

            ok = train[(train["n_models"] >= 2) & train["cli_high_f"].notna()]
            resid_sd = float(np.std(ok["cli_high_f"] - ok["xbar"], ddof=1))
            usable = test["n_models"] >= 2
            test["mu_raw"] = np.where(usable, test["xbar"], np.nan)
            test["sigma_raw"] = np.where(usable, max(resid_sd, floor), np.nan)

            hist = st_obs[st_obs["climate_date"] <= cutoff]
            mu_c, sd_c = climatology(
                list(hist["climate_date"]),
                hist["cli_high_f"].to_numpy(float),
                list(test["climate_date"]),
                floor,
            )
            test["mu_clim"], test["sigma_clim"] = mu_c, sd_c
            out.append(test)
    if not out:
        return features.iloc[0:0].copy(), fits
    return pd.concat(out, ignore_index=True), fits


# ---------- events and market state ----------


def _bound(v: object) -> int | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return int(float(str(v)))


def build_events(markets: pd.DataFrame, skipped: dict[str, int]) -> list[Event]:
    """One Event per event ticker with tiling brackets and exactly one winner."""
    events: list[Event] = []
    for event_ticker, g in markets.groupby("event_ticker", sort=True):
        recs = [
            (Bracket(_bound(r["bracket_lo_f"]), _bound(r["bracket_hi_f"])), r)
            for r in g.to_dict("records")
        ]
        recs.sort(key=lambda br: -10_000 if br[0].lo is None else br[0].lo)
        brackets = tuple(b for b, _ in recs)
        try:
            check_tiling(brackets)
        except NonTilingError:
            skipped["non_tiling_event"] = skipped.get("non_tiling_event", 0) + 1
            continue
        winners = [i for i, (_, r) in enumerate(recs) if str(r["result"]).lower() == "yes"]
        if len(winners) != 1:
            skipped["no_single_winner"] = skipped.get("no_single_winner", 0) + 1
            continue
        first = recs[0][1]
        events.append(
            Event(
                event_ticker=str(event_ticker),
                series=str(first["series"]),
                icao=str(first["icao"]),
                climate_date=first["climate_date"],
                regime=str(first["regime"]),
                tickers=tuple(str(r["ticker"]) for _, r in recs),
                brackets=brackets,
                outcome=winners[0],
                close_time=min(pd.Timestamp(r["close_time"]) for _, r in recs).to_pydatetime(),
            )
        )
    return events


def market_states(candles: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """Last candle closing at or before each (ticker, decision_ts).

    No age limit: historical candles skip hours in which nothing changed, so the last
    candle before the decision still holds the quote that was standing at decision time.
    """
    if queries.empty:
        return queries.assign(yes_bid=np.nan, yes_ask=np.nan)
    left = queries.sort_values("decision_ts").reset_index(drop=True)
    right = (
        candles[["ticker", "end_period_ts", "yes_bid_close", "yes_ask_close"]]
        .dropna(subset=["end_period_ts"])
        .sort_values("end_period_ts")
    )
    merged = pd.merge_asof(
        left,
        right,
        left_on="decision_ts",
        right_on="end_period_ts",
        by="ticker",
        direction="backward",
    )
    return merged.rename(columns={"yes_bid_close": "yes_bid", "yes_ask_close": "yes_ask"})


# ---------- scoring ----------


def _crps(y: float, mu: float, sigma: float) -> float:
    return float(scores.crps_gaussian(np.array([y]), np.array([mu]), np.array([sigma]))[0])


def score(
    events: Sequence[Event],
    predictions: pd.DataFrame,
    candles: pd.DataFrame,
    obs: pd.DataFrame,
    blend_w: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Event-level scores and bracket-level probabilities for every decision."""
    pred: dict[tuple[str, date, str], dict[str, Any]] = {
        (str(r["icao"]), r["climate_date"], str(r["decision"])): {str(k): v for k, v in r.items()}
        for r in predictions.to_dict("records")
    }
    cli = obs.set_index(["icao", "climate_date"])["cli_high_f"]
    queries: list[dict[str, Any]] = []
    jobs: list[tuple[Event, str, dict[str, Any]]] = []
    for ev in events:
        for decision in Decision:
            row = pred.get((ev.icao, ev.climate_date, decision.value))
            if row is None:
                continue
            jobs.append((ev, decision.value, row))
            ts = pd.Timestamp(row["decision_ts"])
            queries.extend({"ticker": t, "decision_ts": ts} for t in ev.tickers)

    qdf = pd.DataFrame(queries)
    if not qdf.empty:
        qdf["decision_ts"] = pd.to_datetime(qdf["decision_ts"], utc=True)
    states = market_states(candles, qdf)
    state = {
        (r.ticker, r.decision_ts): (r.yes_bid, r.yes_ask) for r in states.itertuples(index=False)
    }

    ev_rows: list[dict[str, Any]] = []
    br_rows: list[dict[str, Any]] = []
    for ev, dec, row in jobs:
        ts = pd.Timestamp(row["decision_ts"])
        probs: dict[str, np.ndarray | None] = {}
        for f in GAUSSIAN:
            mu, sigma = float(row[f"mu_{f}"]), float(row[f"sigma_{f}"])
            ok = math.isfinite(mu) and math.isfinite(sigma)
            probs[f] = bracket_probs(mu, sigma, ev.brackets) if ok else None
        quotes = [state.get((t, ts), (np.nan, np.nan)) for t in ev.tickers]
        mids = [devig.scoring_mid(_num(b), _num(a)) for b, a in quotes]
        probs["mkt"] = devig.proportional(mids)
        probs["mkt_pow"] = devig.power(mids)
        p_ngr, p_mkt = probs["ngr"], probs["mkt"]
        probs["used"] = (
            blend_w * p_ngr + (1 - blend_w) * p_mkt
            if p_ngr is not None and p_mkt is not None
            else None
        )

        high = cli.get((ev.icao, ev.climate_date), np.nan)
        er: dict[str, Any] = {
            "event_ticker": ev.event_ticker,
            "icao": ev.icao,
            "climate_date": ev.climate_date,
            "decision": dec,
            "regime": ev.regime,
            "holdout": ev.climate_date >= HOLDOUT_START,
            "n_brackets": len(ev.brackets),
            "cli_high_f": high,
        }
        for f in FORECASTERS:
            p = probs[f]
            if p is None:
                er[f"logloss_{f}"] = er[f"brier_{f}"] = er[f"rps_{f}"] = np.nan
                continue
            er[f"logloss_{f}"] = float(scores.log_loss(np.array([p[ev.outcome]]))[0])
            er[f"brier_{f}"] = scores.brier_multi(p, ev.outcome)
            er[f"rps_{f}"] = scores.rps(p, ev.outcome)
        for f in GAUSSIAN:
            mu, sigma = float(row[f"mu_{f}"]), float(row[f"sigma_{f}"])
            fine = math.isfinite(high) and math.isfinite(mu) and math.isfinite(sigma)
            er[f"crps_{f}"] = _crps(high, mu, sigma) if fine else np.nan
        er["mu_ngr"], er["sigma_ngr"] = float(row["mu_ngr"]), float(row["sigma_ngr"])
        ev_rows.append(er)

        one_cent_book = all(
            (_num(b) or 0.0) <= _ONE_CENT and (_num(a) or 1.0) >= 1 - _ONE_CENT for b, a in quotes
        )
        for i, (ticker, br) in enumerate(zip(ev.tickers, ev.brackets, strict=True)):
            bid, ask = quotes[i]
            rec: dict[str, Any] = {
                "event_ticker": ev.event_ticker,
                "ticker": ticker,
                "icao": ev.icao,
                "climate_date": ev.climate_date,
                "decision": dec,
                "decision_ts": ts,
                "close_time": ev.close_time,
                "holdout": ev.climate_date >= HOLDOUT_START,
                "lo": br.lo,
                "hi": br.hi,
                "outcome": int(i == ev.outcome),
                "yes_bid": _num(bid),
                "yes_ask": _num(ask),
                "one_cent_book": one_cent_book,
            }
            for f in FORECASTERS:
                p = probs[f]
                rec[f"p_{f}"] = float(p[i]) if p is not None else np.nan
            br_rows.append(rec)
    return pd.DataFrame(ev_rows), pd.DataFrame(br_rows)


def _num(v: object) -> float | None:
    if v is None:
        return None
    x = float(v)  # type: ignore[arg-type]
    return None if math.isnan(x) else x


# ---------- trading simulation ----------


def _fee(price: float) -> float:
    cents = round(price * 100)
    return float(taker_fee(SIM_CONTRACTS, Decimal(cents) / 100))


def _cancel_by(decision: str, decision_ts: datetime, close_time: datetime) -> datetime:
    return min(decision_ts + NEXT_SCAN[Decision(decision)] - CANCEL_LEAD, close_time - CLOSE_BUFFER)


def simulate(brackets: pd.DataFrame, candles: pd.DataFrame, min_edge: float) -> pd.DataFrame:
    """Flat 1-contract trades under the live edge rules, taker and maker variants.

    Maker fills use hourly candles that start after the decision and end by cancel-by:
    a trade at or below the limit (YES) or at or above 1 - limit (NO). Book depth is
    unknown, so the visible-size rule is not applied.
    """
    paths = {t: g.sort_values("end_period_ts") for t, g in candles.groupby("ticker", sort=False)}
    rows: list[dict[str, Any]] = []
    tradable = brackets[
        brackets["p_used"].notna()
        & brackets["yes_bid"].notna()
        & brackets["yes_ask"].notna()
        & ~brackets["one_cent_book"]
    ]
    for r in tradable.to_dict("records"):
        bid, ask, p = float(r["yes_bid"]), float(r["yes_ask"]), float(r["p_used"])
        if not (0 < bid < ask < 1):
            continue
        win_yes = bool(r["outcome"])
        cands: list[tuple[str, str, float, float, float]] = []  # variant, side, price, fee, edge
        # taker
        yes_allin = ask + _fee(ask)
        no_price = 1 - bid
        no_allin = no_price + _fee(no_price)
        # (side, price, all-in cost, edge)
        taker = [
            ("yes", ask, yes_allin, p - yes_allin),
            ("no", no_price, no_allin, (1 - p) - no_allin),
        ]
        best = max(taker, key=lambda c: c[3])
        if best[3] >= min_edge:
            cands.append(("taker", best[0], best[1], best[2] - best[1], best[3]))
        # maker (needs a spread of at least 2 cents)
        if ask - bid >= 2 * _ONE_CENT - 1e-9:
            yes_l = round(min(bid + _ONE_CENT, ask - _ONE_CENT), 2)
            no_l = round(min((1 - ask) + _ONE_CENT, (1 - bid) - _ONE_CENT), 2)
            maker = [("yes", yes_l, p - yes_l), ("no", no_l, (1 - p) - no_l)]
            mbest = max(maker, key=lambda c: c[2])
            if mbest[2] >= min_edge:
                cands.append(("maker", mbest[0], mbest[1], 0.0, mbest[2]))
        if not cands:
            continue
        ts = pd.Timestamp(r["decision_ts"]).to_pydatetime()
        close = pd.Timestamp(r["close_time"]).to_pydatetime()
        cancel = _cancel_by(str(r["decision"]), ts, close)
        for variant, side, price, fee, edge in cands:
            filled = True
            if variant == "maker":
                filled = _maker_filled(paths.get(str(r["ticker"])), side, price, ts, cancel)
            won = win_yes if side == "yes" else not win_yes
            cost = price + fee
            rows.append(
                {
                    "ticker": r["ticker"],
                    "icao": r["icao"],
                    "climate_date": r["climate_date"],
                    "decision": r["decision"],
                    "holdout": r["holdout"],
                    "variant": variant,
                    "side": side,
                    "price": price,
                    "fee": fee,
                    "edge": edge,
                    "filled": filled,
                    "won": won,
                    "pnl": ((1 - cost) if won else -cost) * SIM_CONTRACTS if filled else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _maker_filled(
    path: pd.DataFrame | None, side: str, limit: float, start: datetime, cancel: datetime
) -> bool:
    if path is None or cancel <= start:
        return False
    ts = path["end_period_ts"]
    window = path[
        (ts >= pd.Timestamp(start) + pd.Timedelta(hours=1)) & (ts <= pd.Timestamp(cancel))
    ]
    if side == "yes":
        lows = window["price_low"].dropna()
        return bool((lows <= limit + 1e-9).any())
    highs = window["price_high"].dropna()
    return bool((highs >= 1 - limit - 1e-9).any())


# ---------- driver ----------


def params_hash(params: Mapping[str, Any]) -> str:
    text = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def run_backtest(dataset: Dataset, config: Config) -> BacktestResult:
    skipped: dict[str, int] = {}
    preds: list[pd.DataFrame] = []
    fits: list[NgrFit] = []
    for decision in Decision:
        feats = build_features(
            dataset.tmax,
            dataset.obs,
            dataset.tz_by_icao,
            config.weather.deterministic_models,
            config.weather.availability_lag_h,
            decision,
            config.model.recent_bias_halflife_days,
        )
        p, f = walk_forward(feats, dataset.obs, config, decision)
        preds.append(p)
        fits.extend(f)
    predictions = pd.concat(preds, ignore_index=True)
    events = build_events(dataset.markets, skipped)
    ev_df, br_df = score(
        events, predictions, dataset.candles, dataset.obs, config.trading.blend_weight_model
    )
    trades = simulate(br_df, dataset.candles, config.trading.min_edge)
    params: dict[str, Any] = {
        "models": list(config.weather.deterministic_models),
        "lags": dict(config.weather.availability_lag_h),
        "min_training_days": config.model.min_training_days,
        "halflife_days": config.model.recent_bias_halflife_days,
        "sigma_floor_f": config.model.sigma_floor_f,
        "blend_weight_model": config.trading.blend_weight_model,
        "min_edge": config.trading.min_edge,
        "holdout_start": HOLDOUT_START.isoformat(),
        "refit": "monthly",
        "sizing": f"flat {SIM_CONTRACTS} contract",
    }
    return BacktestResult(predictions, ev_df, br_df, trades, fits, skipped, params)
