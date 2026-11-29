"""Live checks: run the real commands against the real public APIs and sanity-check the output.

Unit tests use fakes and saved responses, so they can't notice a source that changed or a
command that writes the wrong cities. These checks can. They hit the network and take a few
minutes, so they are skipped by default. Run them before calling a data feature done:

    python -m pytest -m live

Nothing here touches ~/.kweather: snapshot and backfill write to temporary folders, and the
forward checks only read the local snapshots and backfill.
"""

import io
import math
import subprocess
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from kweather.__main__ import main
from kweather.backtest.forward import FORWARD_START, load_snapshots, run_forward
from kweather.backtest.run import load_dataset
from kweather.config import load_config
from kweather.slots import SLOT_TIMES, SLOT_WINDOW

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.toml"
CONFIG = load_config(CONFIG_PATH)
MODELS = CONFIG.weather.deterministic_models

# A daily high outside this range in a US city means a unit or parsing bug, not weather.
TEMP_RANGE_F = (-40.0, 130.0)
# Forecast runs come every 6-12 hours and are published within ~8, so anything older is stale.
MAX_RUN_AGE = timedelta(hours=24)

HOME = Path.home() / ".kweather"
SNAPSHOTS = HOME / "snapshots"
DATA = HOME / "data"


def _read_all(folder: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(folder.glob("*.csv"))]
    assert frames, f"no files in {folder}"
    return pd.concat(frames, ignore_index=True)


def _in_range(values: pd.Series) -> pd.Series:
    lo, hi = TEMP_RANGE_F
    return values.between(lo, hi)


# ---------- snapshot ----------


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("snapshot")
    # --dry-run prints guard warnings instead of sending them to the phone.
    argv = ["snapshot", "--data-dir", str(out), "--config", str(CONFIG_PATH), "--dry-run"]
    assert main(argv) == 0, "snapshot failed; see the output above"
    return out


def test_snapshot_run_is_ok(snapshot_dir: Path) -> None:
    runs = pd.read_csv(snapshot_dir / "runs.csv", dtype=str, keep_default_na=False)
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run["status"] == "ok", f"status {run['status']}: {run['notes']}"


def test_snapshot_logs_the_configured_number_of_cities(snapshot_dir: Path) -> None:
    markets = pd.read_csv(snapshot_dir / "markets.csv")
    assert markets["icao"].nunique() == CONFIG.kalshi.max_cities, markets["icao"].unique()
    today = datetime.now(UTC).date()
    dates = pd.to_datetime(markets["climate_date"]).dt.date
    assert dates.between(today - timedelta(days=1), today + timedelta(days=2)).all()


def test_snapshot_brackets_cover_every_temperature(snapshot_dir: Path) -> None:
    markets = pd.read_csv(snapshot_dir / "markets.csv")
    for event, group in markets.groupby("event_ticker"):
        g = group.sort_values("bracket_lo_f", na_position="first")
        lo, hi = g["bracket_lo_f"].tolist(), g["bracket_hi_f"].tolist()
        assert len(g) >= 4, f"{event}: only {len(g)} brackets"
        assert math.isnan(lo[0]) and math.isnan(hi[-1]), f"{event}: missing a tail bracket"
        # Integer brackets: each one starts one degree above where the last one ended.
        for k in range(1, len(g)):
            assert lo[k] == hi[k - 1] + 1, f"{event}: gap or overlap at bracket {k}"


def test_snapshot_quotes_are_prices(snapshot_dir: Path) -> None:
    markets = pd.read_csv(snapshot_dir / "markets.csv")
    quotes = _read_all(snapshot_dir / "quotes")
    missing = set(markets["ticker"]) - set(quotes["ticker"])
    assert not missing, f"markets without a quote: {sorted(missing)[:5]}"
    for col in ("yes_bid", "yes_ask"):
        assert quotes[col].dropna().between(0.0, 1.0).all(), f"{col} outside 0-1"
    both = quotes.dropna(subset=["yes_bid", "yes_ask"])
    assert (both["yes_bid"] <= both["yes_ask"]).all(), "a bid above its ask"


def test_snapshot_has_fresh_forecasts_from_every_model(snapshot_dir: Path) -> None:
    markets = pd.read_csv(snapshot_dir / "markets.csv")
    fc = _read_all(snapshot_dir / "forecasts")
    today = datetime.now(UTC).date().isoformat()
    for (icao, day), _ in markets[markets["climate_date"] >= today].groupby(
        ["icao", "climate_date"]
    ):
        rows = fc[(fc["icao"] == icao) & (fc["climate_date"] == day)]
        got = set(rows.dropna(subset=["tmax_lst_f"])["model"])
        assert got == set(MODELS), f"{icao} {day}: forecasts only from {sorted(got)}"
    assert _in_range(fc["tmax_lst_f"].dropna()).all(), "a forecast high outside the US range"
    age = pd.to_datetime(fc["ts"], utc=True) - pd.to_datetime(fc["init_time"], utc=True)
    stale = fc[age > MAX_RUN_AGE]
    assert stale.empty, f"stale model runs: {stale[['model', 'init_time']].drop_duplicates()}"


def test_snapshot_ensembles_have_members(snapshot_dir: Path) -> None:
    ens = _read_all(snapshot_dir / "ensembles")
    today = datetime.now(UTC).date().isoformat()
    ahead = ens[ens["climate_date"] >= today]
    assert not ahead.empty
    filled = ahead["tmax_lst_f"].notna().mean()
    assert filled >= 0.8, f"only {filled:.0%} of upcoming ensemble members have a value"
    assert _in_range(ahead["tmax_lst_f"].dropna()).all()


# ---------- backfill ----------

BACKFILL_SERIES = "KXHIGHNY"
BACKFILL_ICAO = "KNYC"


@pytest.fixture(scope="module")
def backfill_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("backfill")
    today = datetime.now(UTC).date()
    argv = [
        "backfill",
        "--config",
        str(CONFIG_PATH),
        "--data-dir",
        str(out / "data"),
        "--cache-dir",
        str(out / "cache"),
        "--series",
        BACKFILL_SERIES,
        "--markets-start",
        (today - timedelta(days=14)).isoformat(),
        "--cli-start",
        (today - timedelta(days=60)).isoformat(),
        "--skip-candles",
    ]
    assert main(argv) == 0, "backfill failed; see the output above"
    return out / "data"


def test_backfill_official_highs_are_recent_and_match_kalshi(backfill_dir: Path) -> None:
    obs = pd.read_csv(backfill_dir / "observations.csv")
    obs = obs[obs["icao"] == BACKFILL_ICAO]
    days = pd.to_datetime(obs["climate_date"]).dt.date
    today = datetime.now(UTC).date()
    # The official high is published the next morning, so 2 days back must be there.
    assert days.max() >= today - timedelta(days=2), f"latest official high is {days.max()}"
    highs = obs["cli_high_f"].dropna()
    assert len(highs) >= 50, f"only {len(highs)} of ~60 days have an official high"
    assert _in_range(highs).all()
    checked = obs[obs["agree"].notna() & (obs["agree"].astype(str) != "")]
    assert len(checked) >= 5, "too few days with a settled market to compare"
    agree = checked["agree"].astype(str).str.lower().isin(["true", "1"]).mean()
    assert agree >= 0.95, f"official high matched Kalshi's result on only {agree:.0%} of days"


def test_backfill_settled_events_have_one_winner(backfill_dir: Path) -> None:
    markets = pd.read_csv(backfill_dir / "backtest" / "markets.csv", dtype={"result": str})
    assert not markets.empty
    winners = markets["result"].str.lower().eq("yes").groupby(markets["event_ticker"]).sum()
    assert (winners == 1).all(), winners[winners != 1]


def test_backfill_forecasts_track_the_official_high(backfill_dir: Path) -> None:
    tmax = pd.read_csv(backfill_dir / "backtest" / "tmax_previous_runs.csv")
    obs = pd.read_csv(backfill_dir / "observations.csv")
    recent = tmax[(tmax["icao"] == BACKFILL_ICAO) & (tmax["day_offset"] == 1)]
    assert set(recent["model"]) == set(MODELS)
    assert _in_range(recent["tmax_lst_f"].dropna()).all()
    joined = recent.merge(obs, on=["icao", "climate_date"]).dropna(
        subset=["tmax_lst_f", "cli_high_f"]
    )
    assert len(joined) >= 100
    # Day-ahead forecasts miss by 2-3 °F on average. Much more means a wrong day window or
    # a wrong station.
    mae = (joined["tmax_lst_f"] - joined["cli_high_f"]).abs().mean()
    assert mae < 5.0, f"day-ahead forecasts miss the official high by {mae:.1f} °F on average"


# ---------- forward test on the local data ----------


@pytest.fixture(scope="module")
def local_data() -> Iterator[None]:
    if not (SNAPSHOTS / "runs.csv").is_file() or not (DATA / "backtest").is_dir():
        pytest.skip("no local snapshots or backfill in ~/.kweather")
    yield


def _forward_cities() -> set[str]:
    markets = pd.read_csv(SNAPSHOTS / "markets.csv", dtype=str)
    return set(markets.loc[markets["climate_date"] >= FORWARD_START.isoformat(), "icao"])


@pytest.mark.usefixtures("local_data")
def test_backfill_has_every_city_the_snapshots_logged() -> None:
    cities = _forward_cities()
    markets = pd.read_csv(DATA / "backtest" / "markets.csv", dtype=str)
    tmax = pd.read_csv(DATA / "backtest" / "tmax_previous_runs.csv", dtype=str)
    obs = pd.read_csv(DATA / "observations.csv", dtype=str)
    for name, frame in (("markets", markets), ("forecasts", tmax), ("official highs", obs)):
        missing = cities - set(frame["icao"])
        assert not missing, f"backfill {name} missing {sorted(missing)}: run forward --refresh"
    latest = pd.to_datetime(obs["climate_date"]).dt.date.max()
    assert latest >= datetime.now(UTC).date() - timedelta(days=3), (
        f"official highs end {latest}: run kweather forward --refresh"
    )


@pytest.mark.usefixtures("local_data")
def test_forward_scores_every_city(tmp_path: Path) -> None:
    fits_path = tmp_path / "forward_fits.json"
    fits_path.write_bytes((ROOT / "reports" / "forward_fits.json").read_bytes())
    result = run_forward(load_snapshots(SNAPSHOTS), load_dataset(DATA), CONFIG, fits_path)
    fitted = {f.icao for f in result.fits}
    assert _forward_cities() <= fitted, f"no frozen fit for {_forward_cities() - fitted}"
    assert "no_model_for_station" not in result.skipped, result.skipped
    ev = result.events
    if ev.empty:
        pytest.skip("no settled forward days yet")
    assert ev["sigma_ngr"].between(0.3, 10.0).all(), "model spread outside 0.3-10 °F"
    assert _in_range(ev["mu_ngr"]).all()
    for col in ("logloss_ngr", "logloss_mkt"):
        assert ev[col].map(math.isfinite).all(), f"non-finite {col}"


# ---------- scheduled snapshots ----------


def _published_runs() -> pd.DataFrame:
    """runs.csv as it is on GitHub's data branch right now."""
    subprocess.run(["git", "fetch", "--quiet", "origin", "data"], cwd=ROOT, check=True)
    text = subprocess.run(
        ["git", "show", "origin/data:runs.csv"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return pd.read_csv(io.StringIO(text), dtype=str)


def test_every_slot_in_the_last_day_got_a_run() -> None:
    runs = _published_runs()
    runs = runs[runs["kind"] == "snapshot"]
    started = pd.to_datetime(runs["started_ts"], utc=True)
    good = started[runs["status"].isin(["ok", "partial"])]
    now = datetime.now(UTC)
    missed = []
    for shift in range(-2, 1):
        day: date = now.date() + timedelta(days=shift)
        for clock in SLOT_TIMES:
            slot = datetime.combine(day, clock, tzinfo=UTC)
            closed = slot + SLOT_WINDOW <= now
            if not closed or slot < now - timedelta(hours=24):
                continue
            if not ((good >= slot) & (good < slot + SLOT_WINDOW)).any():
                missed.append(f"{slot:%Y-%m-%d %H:%MZ}")
    assert not missed, f"no snapshot in these slots: {missed}"
