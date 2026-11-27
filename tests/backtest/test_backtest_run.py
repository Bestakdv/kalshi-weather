from __future__ import annotations

import csv
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kweather.backtest.report import Comparison, passes_alert_bar, write_report
from kweather.backtest.run import (
    build_events,
    climatology,
    load_dataset,
    market_states,
    run_backtest,
    simulate,
    walk_forward,
)
from kweather.config import load_config
from kweather.model.features import Decision, build_features

CONFIG = load_config(Path(__file__).resolve().parents[2] / "config.toml")
MODELS = CONFIG.weather.deterministic_models
TZ = "America/New_York"


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# ---------- synthetic data dir ----------


def _truth(d: date) -> float:
    doy = d.timetuple().tm_yday
    return 55.0 + 20.0 * math.sin(2 * math.pi * (doy - 105) / 365.25)


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _brackets(center: int) -> list[tuple[int | None, int | None]]:
    c = center
    return [
        (None, c - 5),
        (c - 4, c - 3),
        (c - 2, c - 1),
        (c, c + 1),
        (c + 2, c + 3),
        (c + 4, None),
    ]


def make_data_dir(root: Path, market_days: int = 30) -> Path:
    rng = np.random.default_rng(7)
    start, end = date(2024, 2, 1), date(2026, 8, 20)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    highs = {d: round(_truth(d) + rng.normal(0, 3)) for d in days}

    _write(
        root / "observations.csv",
        [
            "icao",
            "climate_date",
            "cli_high_f",
            "cli_source",
            "cli_issued_ts",
            "kalshi_lo_f",
            "kalshi_hi_f",
            "agree",
        ],
        [["KNYC", d.isoformat(), highs[d], "iem_cli", "", "", "", ""] for d in days],
    )
    tmax_rows: list[list[object]] = []
    for d in days:
        for m in MODELS:
            for n in (1, 2, 3):
                tmax_rows.append(
                    ["KNYC", d.isoformat(), m, n, round(highs[d] + rng.normal(0.5, 2 + n), 1)]
                )
    _write(
        root / "backtest" / "tmax_previous_runs.csv",
        ["icao", "climate_date", "model", "day_offset", "tmax_lst_f"],
        tmax_rows,
    )

    market_rows: list[list[object]] = []
    candle_rows: list[list[object]] = []
    for d in days[-market_days:]:
        ev = f"KXHIGHNY-{d:%y%b%d}".upper()
        center = round(_truth(d))
        close = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1, hours=5)
        opened = close - timedelta(hours=39)
        for i, (lo, hi) in enumerate(_brackets(center)):
            ticker = f"{ev}-B{i}"
            inside = (lo is None or highs[d] >= lo) and (hi is None or highs[d] <= hi)
            market_rows.append(
                [
                    "".join(ticker),
                    "KXHIGHNY",
                    ev,
                    "KNYC",
                    d.isoformat(),
                    "between",
                    "",
                    "",
                    "" if lo is None else lo,
                    "" if hi is None else hi,
                    opened.isoformat(),
                    close.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "yes" if inside else "no",
                    "nws" if d < date(2026, 8, 14) else "twc",
                ]
            )
            mid = [0.05, 0.15, 0.25, 0.3, 0.15, 0.1][i]
            # the lowest bracket is a dead tail with no bid, as real books often have
            bid, ask = (0.0, 0.01) if i == 0 else (mid - 0.02, mid + 0.02)
            ts = opened
            while ts <= close:
                candle_rows.append(
                    [
                        ticker,
                        ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        f"{bid:.2f}",
                        f"{ask:.2f}",
                        f"{mid - 0.03:.2f}",
                        f"{mid + 0.03:.2f}",
                        f"{mid:.2f}",
                        "10",
                        "10",
                    ]
                )
                ts += timedelta(hours=1)
    _write(
        root / "backtest" / "markets.csv",
        [
            "ticker",
            "series",
            "event_ticker",
            "icao",
            "climate_date",
            "strike_type",
            "floor_strike",
            "cap_strike",
            "bracket_lo_f",
            "bracket_hi_f",
            "open_time",
            "close_time",
            "result",
            "regime",
        ],
        market_rows,
    )
    _write(
        root / "backtest" / "candles" / "KXHIGHNY.csv",
        [
            "ticker",
            "end_period_ts",
            "yes_bid_close",
            "yes_ask_close",
            "price_low",
            "price_high",
            "price_close",
            "volume",
            "open_interest",
        ],
        candle_rows,
    )
    (root / "stations.json").write_text(
        json.dumps({"CLINYC": {"icao": "KNYC", "tz": TZ, "cli_code": "CLINYC"}}),
        encoding="utf-8",
    )
    return root


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_data_dir(tmp_path_factory.mktemp("bt"))


# ---------- pieces ----------


def test_climatology_averages_days_within_window() -> None:
    # Obs on doy 100 (50 F) x 6 and doy 200 (90 F) x 6: a doy-105 target sees only the 50s.
    obs = [date(2020 + i, 4, 9) for i in range(6)] + [date(2020 + i, 7, 18) for i in range(6)]
    highs = np.array([50.0, 52.0, 48.0, 50.0, 51.0, 49.0, 90.0, 90, 90, 90, 90, 90])
    obs = obs + [date(2026, 4, 10 + i) for i in range(4)]
    highs = np.concatenate([highs, [50.0, 50.0, 50.0, 50.0]])
    mu, sd = climatology(obs, highs, [date(2027, 4, 15)], floor=1.0)
    assert mu[0] == pytest.approx(50.0)
    assert sd[0] == pytest.approx(np.std(highs[[0, 1, 2, 3, 4, 5, 12, 13, 14, 15]], ddof=1))


def test_climatology_needs_ten_days() -> None:
    mu, sd = climatology([date(2025, 1, 1)], np.array([40.0]), [date(2026, 1, 1)], floor=1.0)
    assert np.isnan(mu[0]) and np.isnan(sd[0])


def test_market_state_uses_last_candle_at_or_before_decision() -> None:
    candles = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "B"],
            "end_period_ts": [
                _ts("2026-08-01T06:00Z"),
                _ts("2026-08-01T12:00Z"),
                _ts("2026-08-01T13:00Z"),
                _ts("2026-08-01T13:00Z"),
            ],
            "yes_bid_close": [0.10, 0.20, 0.30, 0.50],
            "yes_ask_close": [0.12, 0.22, 0.32, 0.52],
        }
    )
    q = pd.DataFrame(
        {
            "ticker": ["A", "B", "A"],
            "decision_ts": [
                _ts("2026-08-01T12:20Z"),
                _ts("2026-08-01T12:20Z"),
                _ts("2026-08-01T11:00Z"),
            ],
        }
    )
    got = market_states(candles, q).set_index(["ticker", "decision_ts"])
    assert got.loc[("A", _ts("2026-08-01T12:20Z")), "yes_bid"] == pytest.approx(0.20)
    # A five-hour-old candle still counts: unchanged hours have no candle.
    assert got.loc[("A", _ts("2026-08-01T11:00Z")), "yes_bid"] == pytest.approx(0.10)
    assert np.isnan(got.loc[("B", _ts("2026-08-01T12:20Z")), "yes_bid"])


def _markets(rows: list[tuple[str, str, object, object, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": t,
                "event_ticker": ev,
                "series": "KXHIGHNY",
                "icao": "KNYC",
                "climate_date": date(2026, 8, 1),
                "regime": "nws",
                "bracket_lo_f": lo,
                "bracket_hi_f": hi,
                "result": res,
                "close_time": _ts("2026-08-02T05:00Z"),
            }
            for t, ev, lo, hi, res in rows
        ]
    )


def test_build_events_orders_brackets_and_finds_winner() -> None:
    m = _markets(
        [
            ("E-B3", "E", 72.0, np.nan, "no"),
            ("E-B1", "E", np.nan, 69.0, "no"),
            ("E-B2", "E", 70.0, 71.0, "yes"),
        ]
    )
    skipped: dict[str, int] = {}
    (ev,) = build_events(m, skipped)
    assert ev.tickers == ("E-B1", "E-B2", "E-B3")
    assert ev.outcome == 1
    assert skipped == {}


def test_build_events_skips_gaps_and_ambiguous_winners() -> None:
    m = _markets(
        [
            ("G-1", "G", np.nan, 69.0, "no"),
            ("G-2", "G", 71.0, np.nan, "yes"),  # 70 is missing
            ("W-1", "W", np.nan, 69.0, "yes"),
            ("W-2", "W", 70.0, np.nan, "yes"),
        ]
    )
    skipped: dict[str, int] = {}
    assert build_events(m, skipped) == []
    assert skipped == {"non_tiling_event": 1, "no_single_winner": 1}


def test_walk_forward_trains_only_on_published_days(data_dir: Path) -> None:
    ds = load_dataset(data_dir)
    feats = build_features(
        ds.tmax,
        ds.obs,
        ds.tz_by_icao,
        MODELS,
        CONFIG.weather.availability_lag_h,
        Decision.D1_EVENING,
        CONFIG.model.recent_bias_halflife_days,
    )
    preds, fits = walk_forward(feats, ds.obs, CONFIG, Decision.D1_EVENING)
    assert fits
    for fit in fits:
        month = fit.fit_ts.date()
        assert fit.train_end <= month - timedelta(days=2)
        assert fit.n_days >= CONFIG.model.min_training_days
    assert preds["climate_date"].min() >= date(2025, 2, 1)
    assert preds[["mu_ngr", "sigma_ngr", "mu_raw", "mu_clim"]].notna().all().all()


def _bracket_row(**kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "ticker": "T",
        "icao": "KNYC",
        "climate_date": date(2026, 8, 5),
        "decision": "d1_1520",
        "decision_ts": _ts("2026-08-04T15:20Z"),
        "close_time": _ts("2026-08-06T05:00Z"),
        "holdout": True,
        "outcome": 1,
        "yes_bid": 0.40,
        "yes_ask": 0.45,
        "p_used": 0.60,
        "one_cent_book": False,
    }
    row.update(kw)
    return row


def _path(lows: list[float], start: str = "2026-08-04T17:00Z") -> pd.DataFrame:
    ts = [_ts(start) + pd.Timedelta(hours=i) for i in range(len(lows))]
    return pd.DataFrame(
        {"ticker": "T", "end_period_ts": ts, "price_low": lows, "price_high": [0.9] * len(lows)}
    )


def test_simulate_taker_and_maker_yes() -> None:
    trades = simulate(pd.DataFrame([_bracket_row()]), _path([0.41]), min_edge=0.03)
    taker = trades[trades["variant"] == "taker"].iloc[0]
    # fee = ceil_cent(0.07 * 0.45 * 0.55) = ceil(0.017325) = 0.02; edge = 0.60 - 0.47 = 0.13
    assert taker["side"] == "yes"
    assert taker["fee"] == pytest.approx(0.02)
    assert taker["edge"] == pytest.approx(0.13)
    assert taker["pnl"] == pytest.approx(1 - 0.47)
    maker = trades[trades["variant"] == "maker"].iloc[0]
    # limit = min(0.40 + 0.01, 0.45 - 0.01) = 0.41; a 0.41 trade inside the window fills it
    assert maker["price"] == pytest.approx(0.41)
    assert bool(maker["filled"]) and maker["pnl"] == pytest.approx(0.59)


def test_simulate_maker_not_filled_after_cancel_by() -> None:
    # Cancel-by for a 15:20Z decision is 19:10Z; a fill at 20:00Z is too late.
    trades = simulate(pd.DataFrame([_bracket_row()]), _path([0.5, 0.5, 0.5, 0.41]), min_edge=0.03)
    maker = trades[trades["variant"] == "maker"].iloc[0]
    assert not bool(maker["filled"]) and maker["pnl"] == 0.0


def test_simulate_takes_no_side_when_buying_no_is_better() -> None:
    trades = simulate(
        pd.DataFrame([_bracket_row(p_used=0.20, outcome=0)]), _path([0.9]), min_edge=0.03
    )
    assert set(trades["side"]) == {"no"}
    taker = trades[trades["variant"] == "taker"].iloc[0]
    # NO ask = 1 - 0.40 = 0.60, fee ceil_cent(0.07*0.6*0.4 = 0.0168) = 0.02 -> edge 0.18
    assert taker["edge"] == pytest.approx(0.18)
    assert taker["pnl"] == pytest.approx(1 - 0.62)


def test_simulate_skips_one_cent_books_and_small_edges() -> None:
    # p = 0.43 vs 0.40/0.45: taker YES -0.04, taker NO -0.05, maker YES (0.41) 0.02,
    # maker NO (0.56) 0.01; all below 0.03.
    rows = [_bracket_row(one_cent_book=True), _bracket_row(ticker="U", p_used=0.43)]
    assert simulate(pd.DataFrame(rows), _path([0.9]), min_edge=0.03).empty


def test_alert_bar_rules() -> None:
    better = Comparison("x", 30, -0.01, -0.03, 0.01, -1.0, 0.3)
    worse = Comparison("x", 30, 0.02, 0.0, 0.04, 2.0, 0.05)
    assert passes_alert_bar(better, (0.0, -0.5, 0.5, 100))[0]
    assert passes_alert_bar(worse, (0.8, 0.2, 1.4, 100))[0]
    assert not passes_alert_bar(worse, (0.3, -0.2, 0.8, 100))[0]


# ---------- end to end ----------


def test_run_backtest_scores_and_writes_report(data_dir: Path, tmp_path: Path) -> None:
    result = run_backtest(load_dataset(data_dir), CONFIG)
    ev = result.events
    assert set(ev["decision"]) == {d.value for d in Decision}
    assert len(ev) == 30 * 3
    assert ev["holdout"].any() and (~ev["holdout"]).any()
    for f in ("clim", "raw", "ngr", "mkt", "mkt_pow", "used"):
        assert ev[f"logloss_{f}"].notna().all()
    # brackets of each event sum to one for every forecaster
    sums = result.brackets.groupby(["event_ticker", "decision"])[["p_ngr", "p_mkt", "p_used"]]
    assert np.allclose(sums.sum().to_numpy(), 1.0)
    # the synthetic forecasts are informative, so NGR beats climatology on CRPS
    assert ev["crps_ngr"].mean() < ev["crps_clim"].mean()

    md = write_report(result, tmp_path / "reports", now=datetime(2026, 11, 27, tzinfo=UTC))
    text = md.read_text(encoding="utf-8")
    assert "# Backtest results" in text and "## Verdict on the holdout" in text
    for chart in ("reliability", "pit", "edge_slope", "logloss_over_time", "pnl"):
        assert (tmp_path / "reports" / "charts" / f"{chart}.png").is_file()
    write_report(result, tmp_path / "reports", now=datetime(2026, 11, 28, tzinfo=UTC))
    trials = (tmp_path / "reports" / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert len(trials) == 3  # header + two runs
