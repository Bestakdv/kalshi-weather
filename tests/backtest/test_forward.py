from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from backtest_helpers import CONFIG, MODELS, make_data_dir, write_rows

from kweather.backtest.forward import (
    coverage,
    forward_features,
    frozen_fits,
    load_snapshots,
    pick_runs,
    run_forward,
    write_forward_report,
)
from kweather.backtest.run import load_dataset
from kweather.model.features import Decision, build_features, decision_time

FORWARD_START = date(2026, 8, 10)
FORWARD_DAYS = [FORWARD_START + timedelta(days=i) for i in range(5)]  # 08-10 .. 08-14
UNSETTLED = FORWARD_DAYS[-1]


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


def make_snapshot_dir(root: Path, data_dir: Path) -> Path:
    """Bot-style snapshots for KNYC: a d1_2320 run 33 min late, a d1_1520 run on time,
    a d0_1220 run 4 h late (outside its slot) and an unscored 19:20 run each day."""
    obs = pd.read_csv(data_dir / "observations.csv")
    highs = {
        date.fromisoformat(d): int(h) for d, h in zip(obs.climate_date, obs.cli_high_f, strict=True)
    }
    rng = np.random.default_rng(3)

    events: dict[date, list[tuple[str, int | None, int | None]]] = {}
    market_rows: list[list[object]] = []
    for d in FORWARD_DAYS:
        ev = f"KXHIGHNY-{d:%y%b%d}".upper()
        brs = _brackets(highs[d] + int(rng.integers(-2, 3)))
        events[d] = []
        for i, (lo, hi) in enumerate(brs):
            ticker = f"{ev}-B{i}"
            events[d].append((ticker, lo, hi))
            inside = (lo is None or highs[d] >= lo) and (hi is None or highs[d] <= hi)
            result = "" if d == UNSETTLED else ("yes" if inside else "no")
            close = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1, hours=5)
            market_rows.append(
                [ticker, "KXHIGHNY", ev, "New York", "CLINYC", "KNYC", d.isoformat(), "between",
                 "", "", "" if lo is None else lo, "" if hi is None else hi,
                 (close - timedelta(hours=39)).isoformat(), close.isoformat(), "h", result, ""]
            )  # fmt: skip
    write_rows(
        root / "markets.csv",
        ["ticker", "series", "event_ticker", "city", "cli_code", "icao", "climate_date",
         "strike_type", "floor_strike", "cap_strike", "bracket_lo_f", "bracket_hi_f",
         "open_time", "close_time", "rules_hash", "result", "settled_ts"],
        market_rows,
    )  # fmt: skip

    starts: list[datetime] = []
    for d in FORWARD_DAYS:
        starts.append(decision_time(Decision.D1_EVENING, d) + timedelta(minutes=33))
        starts.append(decision_time(Decision.D1_MORNING, d) + timedelta(minutes=5))
        starts.append(decision_time(Decision.D0_MORNING, d) + timedelta(hours=4))
        starts.append(datetime(d.year, d.month, d.day, 19, 20, tzinfo=UTC))
    starts = sorted(set(starts))
    run_ids = [f"{s:%Y%m%dT%H%M%SZ}-0000" for s in starts]
    write_rows(
        root / "runs.csv",
        ["run_id", "started_ts", "finished_ts", "kind", "git_sha", "status", "n_markets",
         "n_alerts", "notes"],
        [[r, f"{s:%Y-%m-%dT%H:%M:%SZ}", "", "snapshot", "x", "ok", 6, 0, ""]
         for r, s in zip(run_ids, starts, strict=True)],
    )  # fmt: skip

    fc_rows: list[list[object]] = []
    q_rows: list[list[object]] = []
    for run_id, s in zip(run_ids, starts, strict=True):
        for d in FORWARD_DAYS:
            if not s.date() <= d <= s.date() + timedelta(days=1):
                continue
            for m in MODELS:
                tmax = round(highs[d] + rng.normal(0.0, 1.5), 1)
                fc_rows.append([run_id, s.isoformat(), "KNYC", d.isoformat(), m, "", 0, tmax])
            for i, (ticker, _lo, _hi) in enumerate(events[d]):
                mid = [0.05, 0.15, 0.25, 0.3, 0.15, 0.1][i]
                bid, ask = (0.0, 0.01) if i == 0 else (mid - 0.02, mid + 0.02)
                q_rows.append([run_id, s.isoformat(), ticker, f"{bid:.4f}", f"{ask:.4f}"])
    day = starts[0].date()
    write_rows(
        root / "forecasts" / f"{day}.csv",
        ["run_id", "ts", "icao", "climate_date", "model", "init_time", "lead_h", "tmax_lst_f"],
        fc_rows,
    )
    write_rows(
        root / "quotes" / f"{day}.csv",
        ["run_id", "ts", "ticker", "yes_bid", "yes_ask"],
        q_rows,
    )
    return root


@pytest.fixture(scope="module")
def dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    data = make_data_dir(tmp_path_factory.mktemp("bt"))
    snaps = make_snapshot_dir(tmp_path_factory.mktemp("snap"), data)
    return data, snaps


def _runs(*starts: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": [f"r{i}" for i in range(len(starts))],
            "started_ts": pd.to_datetime(list(starts), utc=True),
        }
    )


# ---------- pieces ----------


def test_pick_runs_takes_earliest_run_within_three_hours() -> None:
    d = date(2026, 12, 2)
    runs = _runs(
        "2026-12-01T23:53Z",  # d1_2320, 33 min late
        "2026-12-02T00:10Z",  # later run in the same slot: not chosen
        "2026-12-01T18:30Z",  # 3 h 10 min after 15:20: outside the slot
        "2026-12-02T12:20Z",  # d0_1220 on time
    )
    got = pick_runs(runs, [d]).set_index("decision")
    assert got.loc["d1_2320", "run_id"] == "r0"
    assert got.loc["d1_2320", "late_min"] == pytest.approx(33.0)
    assert pd.isna(got.loc["d1_1520", "run_id"])
    assert got.loc["d0_1220", "run_id"] == "r3"


def test_pick_runs_ignores_runs_before_the_decision() -> None:
    runs = _runs("2026-12-01T23:19Z")
    got = pick_runs(runs, [date(2026, 12, 2)]).set_index("decision")
    assert pd.isna(got.loc["d1_2320", "run_id"])


def test_forward_features_match_training_formula() -> None:
    d = date(2026, 12, 2)
    tmax = {"gfs_seamless": 50.0, "ecmwf_ifs025": 52.0, "icon_seamless": math.nan}
    residuals = {date(2026, 11, 29): 2.0, date(2026, 11, 30): 4.0, date(2026, 12, 1): 100.0}
    row = forward_features(
        tmax, ["gfs_seamless", "ecmwf_ifs025", "icon_seamless"], "KNYC", d,
        Decision.D1_EVENING, residuals, halflife_days=1.0,
    )  # fmt: skip
    r = row.iloc[0]
    assert r["n_models"] == 2
    assert r["xbar"] == pytest.approx(51.0)
    assert r["s"] == pytest.approx(1.0)  # population SD of 50, 52
    doy = d.timetuple().tm_yday
    assert r["sin_doy"] == pytest.approx(math.sin(2 * math.pi * doy / 365.25))
    # D-1 decision: bias cutoff is D-2 (11-30), so 12-01 is excluded; weights 0.5 and 1
    assert r["bias_r"] == pytest.approx((0.5 * 2.0 + 1.0 * 4.0) / 1.5)
    assert math.isnan(r["tmax_icon_seamless"])


def test_frozen_fits_train_before_cutoff_and_never_refit(
    dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    data, _ = dirs
    ds = load_dataset(data)
    feats = {
        dec: build_features(
            ds.tmax, ds.obs, ds.tz_by_icao, MODELS, CONFIG.weather.availability_lag_h, dec,
            CONFIG.model.recent_bias_halflife_days,
        )
        for dec in Decision
    }  # fmt: skip
    path = tmp_path / "fits.json"
    fits = frozen_fits(feats, CONFIG, path, {"KNYC"}, FORWARD_START)
    assert set(fits) == {("KNYC", d.value) for d in Decision}
    assert all(f.train_end <= FORWARD_START - timedelta(days=2) for f in fits.values())

    saved = json.loads(path.read_text(encoding="utf-8"))
    saved[0]["a0"] = 123.0
    path.write_text(json.dumps(saved), encoding="utf-8")
    again = frozen_fits(feats, CONFIG, path, {"KNYC"}, FORWARD_START)
    key = (saved[0]["icao"], saved[0]["decision"])
    assert again[key].a0 == 123.0  # loaded from the file, not refit


# ---------- end to end ----------


def test_run_forward_scores_settled_slots(dirs: tuple[Path, Path], tmp_path: Path) -> None:
    data, snaps = dirs
    result = run_forward(
        load_snapshots(snaps), load_dataset(data), CONFIG, tmp_path / "fits.json", FORWARD_START
    )
    ev = result.events
    # 4 settled days x 2 scored slots; the d0 run is 4 h late, so it is never used
    assert len(ev) == 4 * 2
    assert set(ev["decision"]) == {"d1_2320", "d1_1520"}
    assert UNSETTLED not in set(ev["climate_date"])
    assert result.waiting == 1
    assert result.skipped.get("no_run_in_slot") == 4
    assert ev.loc[ev["decision"] == "d1_2320", "late_min"].eq(33.0).all()
    for f in ("ngr", "mkt", "used"):
        assert ev[f"logloss_{f}"].notna().all()
    sums = result.brackets.groupby(["event_ticker", "decision"])[["p_ngr", "p_mkt", "p_used"]]
    assert np.allclose(sums.sum().to_numpy(), 1.0)
    assert result.brackets.groupby(["event_ticker", "decision"])["outcome"].sum().eq(1).all()

    cov = result.coverage.set_index("decision")
    assert cov.loc["d0_1220", "filled"] == 0
    assert cov.loc["d1_1520", "filled"] == cov.loc["d1_1520", "expected"]


def test_run_forward_skips_events_with_a_missing_quote(
    dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    data, snaps = dirs
    snap = load_snapshots(snaps)
    drop = snap.quotes["ticker"].str.endswith("-B3") & snap.quotes["ticker"].str.contains("AUG10")
    snap = type(snap)(snap.runs, snap.markets, snap.forecasts, snap.quotes[~drop])
    result = run_forward(snap, load_dataset(data), CONFIG, tmp_path / "fits.json", FORWARD_START)
    assert result.skipped.get("missing_quote") == 2
    assert len(result.events) == 3 * 2


def test_write_forward_report(dirs: tuple[Path, Path], tmp_path: Path) -> None:
    data, snaps = dirs
    out = tmp_path / "reports"
    result = run_forward(
        load_snapshots(snaps), load_dataset(data), CONFIG, out / "forward_fits.json", FORWARD_START
    )
    md = write_forward_report(result, out, now=datetime(2026, 8, 20, tzinfo=UTC))
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Forward test")
    assert "## Snapshot coverage" in text and "Preliminary" in text
    events_csv = pd.read_csv(out / "forward_events.csv")
    assert len(events_csv) == len(result.events)
    assert (out / "forward_fits.json").is_file()


def test_coverage_ignores_slots_before_the_first_run() -> None:
    d = date(2026, 12, 2)
    runs = _runs("2026-12-01T23:53Z", "2026-12-02T12:30Z")
    slots = pick_runs(runs, [d])
    cov = coverage(slots, runs).set_index("decision")
    assert cov.loc["d1_1520", "expected"] == 0  # 12-01 15:20, before the bot started
    assert (cov.loc["d1_2320", "expected"], cov.loc["d1_2320", "filled"]) == (1, 1)
    assert (cov.loc["d0_1220", "expected"], cov.loc["d0_1220", "filled"]) == (1, 1)


def test_fits_cover_stations_whose_days_have_not_settled(
    dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    data, snaps = dirs
    snap = load_snapshots(snaps)
    unsettled = snap.markets.assign(result="")
    snap = type(snap)(snap.runs, unsettled, snap.forecasts, snap.quotes)
    path = tmp_path / "fits.json"
    result = run_forward(snap, load_dataset(data), CONFIG, path, FORWARD_START)
    assert result.events.empty and result.waiting == len(FORWARD_DAYS)
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 3
