from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kweather.config import Config, load_config
from kweather.http import HttpError
from kweather.kalshi_client.client import KalshiAPIError
from kweather.kalshi_client.models import Level, Market, Orderbook, Series, parse_market
from kweather.markets.stations import Station, StationError
from kweather.ntfy.client import SendResult
from kweather.scan import RunSummary, SnapshotClients, run_snapshot
from kweather.store import Store
from kweather.weather.openmeteo import HourlySeries, ModelRun

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 11, 26, 15, 20, tzinfo=UTC)
TODAY = NOW.date()
CONFIG: Config = load_config(ROOT / "config.toml", env={})
MODELS = CONFIG.weather.deterministic_models
INIT = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)

NYC = Station(
    "KNYC", "CLINYC", "New York City, Central Park", 40.78, -73.97, 40.0, "America/New_York"
)
CHI = Station("KMDW", "CLIMDW", "Chicago Midway", 41.78, -87.75, 188.0, "America/Chicago")
STATIONS = {"CLINYC": NYC, "CLIMDW": CHI}


def make_series(ticker: str, fee_type: str = "quadratic") -> Series:
    return Series(
        ticker=ticker,
        title=ticker,
        category="Climate and Weather",
        frequency="daily",
        fee_type=fee_type,
        fee_multiplier=Decimal(1),
        settlement_source_names=("The Weather Company",),
    )


def make_market(series: str, code: str, suffix: str, **over: Any) -> Market:
    event = f"{series}-26NOV27"
    kinds: dict[str, dict[str, Any]] = {
        "T60": {"strike_type": "less", "cap_strike": 60, "yes_sub_title": "59° or below"},
        "B61.5": {
            "strike_type": "between",
            "floor_strike": 61,
            "cap_strike": 62,
            "yes_sub_title": "61° to 62°",
        },
        "T62": {"strike_type": "greater", "floor_strike": 62, "yes_sub_title": "63° or above"},
    }
    raw: dict[str, Any] = {
        "ticker": f"{event}-{suffix}",
        "event_ticker": event,
        "status": "active",
        "rules_primary": f"max temperature at the city ({code}) for Nov 27, 2026 ...",
        "rules_secondary": "",
        "open_time": "2026-11-26T15:00:00Z",
        "close_time": "2026-11-28T06:00:00Z",
        "yes_bid_dollars": "0.4100",
        "yes_ask_dollars": "0.4300",
        "yes_bid_size_fp": "12.00",
        "yes_ask_size_fp": "7.50",
        "no_bid_dollars": "0.5700",
        "last_price_dollars": "0.4200",
        "volume_fp": "100.00",
        "open_interest_fp": "55.00",
        "result": "",
        **kinds[suffix],
        **over,
    }
    return parse_market(raw)


def city_markets(series: str, code: str) -> list[Market]:
    return [make_market(series, code, s) for s in ("T60", "B61.5", "T62")]


def hourly(
    value: float | None, start: datetime = datetime(2026, 11, 25, tzinfo=UTC)
) -> HourlySeries:
    times = tuple(start + timedelta(hours=i) for i in range(96))
    return HourlySeries(times, tuple(value for _ in times))


class FakeKalshi:
    def __init__(self, series: list[Series], markets: dict[str, list[Market]]) -> None:
        self.series = series
        self.markets = markets
        self.list_error: Exception | None = None
        self.fail_books: set[str] = set()
        self.books: dict[str, Orderbook] = {}
        self.single: dict[str, Market] = {}
        self.single_error: set[str] = set()
        self.book_calls: list[tuple[str, int]] = []
        self.market_calls: list[str] = []
        self.status_args: list[str | None] = []

    def list_series(self, category: str | None = None) -> list[Series]:
        if self.list_error is not None:
            raise self.list_error
        return self.series

    def list_markets(
        self, series_ticker: str | None = None, status: str | None = None, **_: Any
    ) -> list[Market]:
        self.status_args.append(status)
        return list(self.markets.get(series_ticker or "", []))

    def get_orderbook(self, ticker: str, depth: int = 0) -> Orderbook:
        self.book_calls.append((ticker, depth))
        if ticker in self.fail_books:
            raise KalshiAPIError(f"https://x/{ticker}/orderbook", 500, "boom")
        default = Orderbook(
            ticker,
            yes_bids=(Level(Decimal("0.40"), Decimal("5")), Level(Decimal("0.41"), Decimal("9"))),
            no_bids=(Level(Decimal("0.57"), Decimal("3.01")),),
        )
        return self.books.get(ticker, default)

    def get_market(self, ticker: str) -> Market:
        self.market_calls.append(ticker)
        if ticker in self.single_error:
            raise KalshiAPIError(f"https://x/{ticker}", 500, "boom")
        return self.single[ticker]


class FakeResolver:
    def resolve(self, cli_code: str) -> Station:
        if cli_code not in STATIONS:
            raise StationError(f"{cli_code}: unknown")
        return STATIONS[cli_code]


class FakeOpenMeteo:
    def __init__(self) -> None:
        self.failing_lats: set[float] = set()
        self.null_models: set[str] = set()
        self.forecast_calls: list[tuple[float, float, tuple[str, ...]]] = []
        self.model_run_calls: list[str] = []
        self.ensemble_run_calls: list[str] = []

    def model_run(self, model: str) -> ModelRun:
        self.model_run_calls.append(model)
        return ModelRun(model, INIT, INIT + timedelta(hours=5), INIT + timedelta(hours=5))

    def ensemble_run(self, model: str) -> ModelRun:
        self.ensemble_run_calls.append(model)
        return ModelRun(model, INIT, INIT + timedelta(hours=5), INIT + timedelta(hours=5))

    def forecast(
        self, lat: float, lon: float, models: Any, *, past_days: int = 1, forecast_days: int = 3
    ) -> dict[str, HourlySeries]:
        self.forecast_calls.append((lat, lon, tuple(models)))
        if lat in self.failing_lats:
            raise HttpError("https://api.open-meteo.com/v1/forecast: down")
        return {
            m: hourly(None if m in self.null_models else 50.0 + i) for i, m in enumerate(models)
        }

    def ensemble(
        self, lat: float, lon: float, models: Any, *, past_days: int = 0, forecast_days: int = 3
    ) -> dict[str, dict[str, HourlySeries]]:
        return {
            m: {"control": hourly(48.0), "01": hourly(49.0), "02": hourly(51.0)} for m in models
        }


class FakeNtfy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def send(self, topic: str | None, title: str, message: str, **kw: Any) -> SendResult:
        self.calls.append({"topic": topic, "title": title, "message": message, **kw})
        return SendResult(ok=True, status=200, message_id=None, error=None, dry_run=False)


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.store = Store(tmp_path)
        self.kalshi = FakeKalshi(
            [make_series("KXHIGHNY"), make_series("KXHIGHCHI")],
            {
                "KXHIGHNY": city_markets("KXHIGHNY", "CLINYC"),
                "KXHIGHCHI": city_markets("KXHIGHCHI", "CLIMDW"),
            },
        )
        self.om = FakeOpenMeteo()
        self.ntfy = FakeNtfy()

    def clients(self) -> SnapshotClients:
        return SnapshotClients(
            kalshi=self.kalshi,  # type: ignore[arg-type]
            openmeteo=self.om,  # type: ignore[arg-type]
            stations=FakeResolver(),  # type: ignore[arg-type]
            ntfy=self.ntfy,  # type: ignore[arg-type]
        )

    def run(
        self,
        *,
        now: datetime = NOW,
        run_id: str | None = "run1",
        config: Config = CONFIG,
        dry_run: bool = False,
    ) -> RunSummary:
        return run_snapshot(
            config, self.store, self.clients(), now=now, run_id=run_id, dry_run=dry_run
        )

    def files(self) -> dict[str, bytes]:
        return {
            p.relative_to(self.tmp_path).as_posix(): p.read_bytes()
            for p in sorted(self.tmp_path.rglob("*.csv"))
        }


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def quotes(s: Setup, day: date = TODAY) -> list[dict[str, str]]:
    return s.store.read("quotes", day)


# --- happy path -------------------------------------------------------------


def test_snapshot_writes_every_table_with_right_counts(setup: Setup) -> None:
    summary = setup.run()
    assert summary.run_id == "run1"
    assert summary.status == "ok"
    assert summary.n_markets == 6
    assert summary.notes == ()
    assert len(setup.store.read("markets")) == 6
    assert len(quotes(setup)) == 6
    assert len(setup.store.read("forecasts", TODAY)) == 2 * len(MODELS)
    # two stations x two ensemble models x (control + 2 members)
    assert len(setup.store.read("ensembles", TODAY)) == 2 * 2 * 3
    runs = setup.store.read("runs")
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run1"
    assert runs[0]["kind"] == "snapshot"
    assert runs[0]["status"] == "ok"
    assert runs[0]["n_markets"] == "6"
    assert runs[0]["n_alerts"] == "0"
    assert runs[0]["started_ts"] == "2026-11-26T15:20:00Z"


def test_market_rows_carry_station_and_bracket_fields(setup: Setup) -> None:
    setup.run()
    rows = {r["ticker"]: r for r in setup.store.read("markets")}
    low = rows["KXHIGHNY-26NOV27-T60"]
    assert low["series"] == "KXHIGHNY"
    assert low["event_ticker"] == "KXHIGHNY-26NOV27"
    assert low["city"] == "New York City, Central Park"
    assert low["cli_code"] == "CLINYC"
    assert low["icao"] == "KNYC"
    assert low["climate_date"] == "2026-11-27"
    assert low["strike_type"] == "less"
    assert (low["bracket_lo_f"], low["bracket_hi_f"]) == ("", "59")
    assert low["close_time"] == "2026-11-28T06:00:00Z"
    assert len(low["rules_hash"]) == 64
    assert low["result"] == ""
    mid = rows["KXHIGHNY-26NOV27-B61.5"]
    assert (mid["bracket_lo_f"], mid["bracket_hi_f"]) == ("61", "62")
    assert (mid["floor_strike"], mid["cap_strike"]) == ("61", "62")
    assert rows["KXHIGHNY-26NOV27-T62"]["bracket_lo_f"] == "63"


def test_open_markets_are_requested_with_open_status_and_depth_five(setup: Setup) -> None:
    setup.run()
    assert set(setup.kalshi.status_args) >= {"open"}
    assert {depth for _, depth in setup.kalshi.book_calls} == {5}


def test_quote_row_values_and_book_json(setup: Setup) -> None:
    setup.run()
    row = next(r for r in quotes(setup) if r["ticker"] == "KXHIGHNY-26NOV27-B61.5")
    assert row["run_id"] == "run1"
    assert row["ts"] == "2026-11-26T15:20:00Z"
    assert row["yes_bid"] == "0.4100"
    assert row["yes_ask"] == "0.4300"
    assert row["yes_bid_size"] == "12.00"
    assert row["yes_ask_size"] == "7.50"
    assert row["no_bid"] == "0.5700"
    assert row["last_price"] == "0.4200"
    assert row["volume"] == "100.00"
    assert row["open_interest"] == "55.00"
    assert json.loads(row["book_json"]) == {
        "yes": [["0.41", "9"], ["0.40", "5"]],
        "no": [["0.57", "3.01"]],
    }


def test_book_json_is_best_first_and_capped_at_five_levels(setup: Setup) -> None:
    ticker = "KXHIGHNY-26NOV27-T60"
    yes = tuple(Level(Decimal(f"0.{p}"), Decimal("1")) for p in range(10, 17))
    no = tuple(Level(Decimal(f"0.{p}"), Decimal("2")) for p in range(80, 87))
    setup.kalshi.books[ticker] = Orderbook(ticker, yes, no)
    setup.run()
    row = next(r for r in quotes(setup) if r["ticker"] == ticker)
    book = json.loads(row["book_json"])
    assert [p for p, _ in book["yes"]] == ["0.16", "0.15", "0.14", "0.13", "0.12"]
    assert [p for p, _ in book["no"]] == ["0.86", "0.85", "0.84", "0.83", "0.82"]


def test_empty_orderbook_gives_empty_book_json(setup: Setup) -> None:
    ticker = "KXHIGHNY-26NOV27-T60"
    setup.kalshi.books[ticker] = Orderbook(ticker, (), ())
    setup.run()
    row = next(r for r in quotes(setup) if r["ticker"] == ticker)
    assert json.loads(row["book_json"]) == {"yes": [], "no": []}


def test_default_run_id_is_generated(setup: Setup) -> None:
    summary = setup.run(run_id=None)
    assert summary.run_id.startswith("20261126T152000Z-")


def test_git_sha_comes_from_environment(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    setup.run()
    assert setup.store.read("runs")[0]["git_sha"] == "abc123"


def test_git_sha_empty_without_environment(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    setup.run()
    assert setup.store.read("runs")[0]["git_sha"] == ""


# --- idempotence ------------------------------------------------------------


def test_rerun_with_same_run_id_duplicates_nothing(setup: Setup) -> None:
    setup.run()
    before = setup.files()
    setup.run()
    assert setup.files() == before


# --- failures ---------------------------------------------------------------


def test_orderbook_failure_notes_one_city_and_writes_the_other(setup: Setup) -> None:
    setup.kalshi.fail_books.add("KXHIGHNY-26NOV27-B61.5")
    summary = setup.run()
    assert summary.status == "partial"
    assert len(summary.notes) == 1
    assert summary.notes[0].startswith("KXHIGHNY: ")
    tickers = {r["ticker"] for r in quotes(setup)}
    assert tickers == {f"KXHIGHCHI-26NOV27-{s}" for s in ("T60", "B61.5", "T62")}
    runs = setup.store.read("runs")
    assert runs[0]["status"] == "partial"
    assert runs[0]["notes"].startswith("KXHIGHNY: ")
    assert runs[0]["n_markets"] == "3"


def test_forecast_failure_notes_station_and_keeps_quotes(setup: Setup) -> None:
    setup.om.failing_lats.add(NYC.lat)
    summary = setup.run()
    assert summary.status == "partial"
    assert any("KNYC" in n and "open-meteo" in n for n in summary.notes)
    assert len(quotes(setup)) == 6
    forecast_icaos = {r["icao"] for r in setup.store.read("forecasts", TODAY)}
    assert forecast_icaos == {"KMDW"}


def test_discovery_failure_marks_run_failed_and_writes_runs_row(setup: Setup) -> None:
    setup.kalshi.list_error = KalshiAPIError("https://x/series", 500, "down")
    summary = setup.run()
    assert summary.status == "failed"
    assert summary.n_markets == 0
    assert summary.notes
    runs = setup.store.read("runs")
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert setup.store.read("markets") == []


def test_no_selected_series_is_a_failed_run(setup: Setup) -> None:
    setup.kalshi.series = []
    summary = setup.run()
    assert summary.status == "failed"
    assert setup.store.read("runs")[0]["status"] == "failed"


def test_model_with_no_daily_max_gives_empty_tmax(setup: Setup) -> None:
    setup.om.null_models.add("icon_seamless")
    setup.run()
    rows = [r for r in setup.store.read("forecasts", TODAY) if r["model"] == "icon_seamless"]
    assert len(rows) == 2
    assert all(r["tmax_lst_f"] == "" for r in rows)
    others = [r for r in setup.store.read("forecasts", TODAY) if r["model"] != "icon_seamless"]
    assert all(r["tmax_lst_f"] != "" for r in others)


# --- forecasts / ensembles --------------------------------------------------


def test_lead_hours_are_measured_to_the_climate_day_start(setup: Setup) -> None:
    setup.run()
    rows = setup.store.read("forecasts", TODAY)
    nyc = next(r for r in rows if r["icao"] == "KNYC" and r["model"] == MODELS[0])
    assert float(nyc["lead_h"]) == 17.0
    assert nyc["init_time"] == "2026-11-26T12:00:00Z"
    assert nyc["climate_date"] == "2026-11-27"
    chi = next(r for r in rows if r["icao"] == "KMDW" and r["model"] == MODELS[0])
    assert float(chi["lead_h"]) == 18.0


def test_forecast_values_come_from_the_lst_window(setup: Setup) -> None:
    setup.run()
    rows = setup.store.read("forecasts", TODAY)
    by_model = {r["model"]: r["tmax_lst_f"] for r in rows if r["icao"] == "KNYC"}
    assert by_model == {m: str(50 + i) for i, m in enumerate(MODELS)}


def test_ensemble_rows_include_control_and_members(setup: Setup) -> None:
    setup.run()
    rows = [
        r
        for r in setup.store.read("ensembles", TODAY)
        if r["icao"] == "KNYC" and r["model"] == "gfs025"
    ]
    assert {r["member"] for r in rows} == {"control", "01", "02"}
    assert {r["init_time"] for r in rows} == {"2026-11-26T12:00:00Z"}
    assert {r["member"]: r["tmax_lst_f"] for r in rows} == {
        "control": "48",
        "01": "49",
        "02": "51",
    }


def test_model_runs_are_fetched_once_per_run(setup: Setup) -> None:
    setup.run()
    assert sorted(setup.om.model_run_calls) == sorted(MODELS)
    assert sorted(setup.om.ensemble_run_calls) == sorted(CONFIG.weather.ensemble_models)
    assert len(setup.om.forecast_calls) == 2


# --- guard ------------------------------------------------------------------


def test_guard_issue_skips_series_records_guard_and_notifies_once(setup: Setup) -> None:
    setup.kalshi.series = [make_series("KXHIGHNY", fee_type="flat"), make_series("KXHIGHCHI")]
    config = replace(CONFIG, ntfy_topic="secret-topic")
    summary = setup.run(config=config)
    assert summary.status == "partial"
    tickers = {r["ticker"] for r in quotes(setup)}
    assert tickers == {f"KXHIGHCHI-26NOV27-{s}" for s in ("T60", "B61.5", "T62")}
    assert {r["series"] for r in setup.store.read("markets")} == {"KXHIGHCHI"}
    guards = setup.store.read("guards")
    assert len(guards) == 1
    assert guards[0]["series_ticker"] == "KXHIGHNY"
    assert guards[0]["date"] == "2026-11-26"
    assert guards[0]["run_id"] == "run1"
    assert "fee_type" in guards[0]["reason"]
    assert len(setup.ntfy.calls) == 1
    call = setup.ntfy.calls[0]
    assert call["topic"] == "secret-topic"
    assert call["title"] == "Guard: KXHIGHNY halted"
    assert "fee_type" in call["message"]
    assert call["priority"] == 3
    assert list(call["tags"]) == ["warning"]
    assert call["dry_run"] is False


def test_guard_warning_not_repeated_same_utc_day_but_repeated_next_day(setup: Setup) -> None:
    setup.kalshi.series = [make_series("KXHIGHNY", fee_type="flat"), make_series("KXHIGHCHI")]
    setup.run(run_id="run1")
    assert len(setup.ntfy.calls) == 1
    setup.run(run_id="run2", now=NOW + timedelta(hours=3))
    assert len(setup.ntfy.calls) == 1
    assert len(setup.store.read("guards")) == 1
    setup.run(run_id="run3", now=NOW + timedelta(days=1))
    assert len(setup.ntfy.calls) == 2
    assert len(setup.store.read("guards")) == 2


def test_changed_rules_text_halts_series(setup: Setup) -> None:
    setup.run(run_id="run1")
    changed = [
        make_market("KXHIGHNY", "CLINYC", s, rules_secondary="new fine print")
        for s in ("T60", "B61.5", "T62")
    ]
    setup.kalshi.markets["KXHIGHNY"] = changed
    setup.run(run_id="run2", now=NOW + timedelta(hours=3))
    reasons = [g["reason"] for g in setup.store.read("guards")]
    assert reasons
    assert all("rules text changed" in r for r in reasons)
    assert len(setup.ntfy.calls) == 1
    assert len(setup.ntfy.calls[0]["message"].splitlines()) >= 3
    assert not any(r["run_id"] == "run2" and "NY" in r["ticker"] for r in quotes(setup))


def test_missing_topic_uses_dry_run_client_without_error(setup: Setup) -> None:
    setup.kalshi.series = [make_series("KXHIGHNY", fee_type="flat"), make_series("KXHIGHCHI")]
    assert CONFIG.ntfy_topic is None
    summary = setup.run()
    assert summary.status == "partial"
    assert len(setup.ntfy.calls) == 1
    assert setup.ntfy.calls[0]["topic"] is None


def test_dry_run_flag_is_forwarded_to_ntfy(setup: Setup) -> None:
    setup.kalshi.series = [make_series("KXHIGHNY", fee_type="flat"), make_series("KXHIGHCHI")]
    setup.run(config=replace(CONFIG, ntfy_topic="secret-topic"), dry_run=True)
    assert setup.ntfy.calls[0]["dry_run"] is True


# --- settlement -------------------------------------------------------------


def stored_market(ticker: str, **over: str) -> dict[str, str]:
    row = {
        "ticker": ticker,
        "series": "KXHIGHNY",
        "event_ticker": ticker.rsplit("-", 1)[0],
        "close_time": "2026-11-26T06:00:00Z",
        "result": "",
        "settled_ts": "",
    }
    row.update(over)
    return row


def test_sweep_fills_result_and_settled_ts_for_closed_markets(setup: Setup) -> None:
    old = "KXHIGHNY-26NOV25-T60"
    future = "KXHIGHNY-26NOV29-T60"
    setup.store.upsert(
        "markets", [stored_market(old), stored_market(future, close_time="2026-11-30T06:00:00Z")]
    )
    setup.kalshi.single[old] = make_market("KXHIGHNY", "CLINYC", "T60", ticker=old, result="yes")
    setup.run()
    rows = {r["ticker"]: r for r in setup.store.read("markets")}
    assert rows[old]["result"] == "yes"
    assert rows[old]["settled_ts"] == "2026-11-26T15:20:00Z"
    assert rows[old]["series"] == "KXHIGHNY"
    assert rows[future]["result"] == ""
    assert setup.kalshi.market_calls == [old]


def test_sweep_never_overwrites_existing_settled_ts(setup: Setup) -> None:
    old = "KXHIGHNY-26NOV25-T60"
    setup.store.upsert("markets", [stored_market(old, settled_ts="2026-11-26T01:00:00Z")])
    setup.kalshi.single[old] = make_market("KXHIGHNY", "CLINYC", "T60", ticker=old, result="no")
    setup.run()
    row = next(r for r in setup.store.read("markets") if r["ticker"] == old)
    assert row["result"] == "no"
    assert row["settled_ts"] == "2026-11-26T01:00:00Z"


def test_sweep_leaves_unfinalized_market_open(setup: Setup) -> None:
    old = "KXHIGHNY-26NOV25-T60"
    setup.store.upsert("markets", [stored_market(old)])
    setup.kalshi.single[old] = make_market("KXHIGHNY", "CLINYC", "T60", ticker=old, result="")
    setup.run()
    row = next(r for r in setup.store.read("markets") if r["ticker"] == old)
    assert row["result"] == ""
    assert row["settled_ts"] == ""


def test_sweep_does_not_requery_settled_markets(setup: Setup) -> None:
    old = "KXHIGHNY-26NOV25-T60"
    setup.store.upsert(
        "markets", [stored_market(old, result="yes", settled_ts="2026-11-26T01:00:00Z")]
    )
    setup.run()
    assert setup.kalshi.market_calls == []


def test_sweep_error_is_noted_and_run_continues(setup: Setup) -> None:
    old = "KXHIGHNY-26NOV25-T60"
    setup.store.upsert("markets", [stored_market(old)])
    setup.kalshi.single_error.add(old)
    summary = setup.run()
    assert summary.status == "partial"
    assert any(old in n for n in summary.notes)
    assert len(quotes(setup)) == 6


def test_open_listing_with_result_sets_settled_ts_once(setup: Setup) -> None:
    ticker = "KXHIGHNY-26NOV27-T60"
    setup.kalshi.markets["KXHIGHNY"][0] = make_market("KXHIGHNY", "CLINYC", "T60", result="yes")
    setup.run(run_id="run1")
    row = next(r for r in setup.store.read("markets") if r["ticker"] == ticker)
    assert row["settled_ts"] == "2026-11-26T15:20:00Z"
    setup.run(run_id="run2", now=NOW + timedelta(hours=3))
    row = next(r for r in setup.store.read("markets") if r["ticker"] == ticker)
    assert row["settled_ts"] == "2026-11-26T15:20:00Z"


def test_stale_model_run_is_noted_once(setup: Setup) -> None:
    stale = NOW - timedelta(days=30)

    def old_run(model: str) -> ModelRun:
        return ModelRun(model, stale, stale, stale)

    setup.om.model_run = old_run  # type: ignore[method-assign]
    summary = setup.run()
    stale_notes = [n for n in summary.notes if "stale" in n]
    assert len(stale_notes) == len(MODELS)
    assert summary.status == "partial"
    assert len(setup.store.read("forecasts", TODAY)) == 2 * len(MODELS)


def test_run_time_lookup_failure_keeps_forecasts_with_blank_init(setup: Setup) -> None:
    failing = MODELS[0]
    real = setup.om.model_run

    def flaky(model: str) -> ModelRun:
        if model == failing:
            setup.om.model_run_calls.append(model)
            raise HttpError("https://api.open-meteo.com/data/ncep_gfs025/static/meta.json: timeout")
        return real(model)

    setup.om.model_run = flaky  # type: ignore[method-assign]
    summary = setup.run()
    rows = setup.store.read("forecasts", TODAY)
    assert {r["icao"] for r in rows} == {"KNYC", "KMDW"}
    assert len(rows) == 2 * len(MODELS)
    missing = [r for r in rows if r["model"] == failing]
    assert all(r["init_time"] == "" and r["lead_h"] == "" for r in missing)
    assert all(r["tmax_lst_f"] != "" for r in missing)
    others = [r for r in rows if r["model"] != failing]
    assert all(r["init_time"] == "2026-11-26T12:00:00Z" for r in others)
    assert summary.status == "partial"
    assert [n for n in summary.notes if failing in n and "run time" in n] == [summary.notes[0]]
    assert len(summary.notes) == 1
    assert setup.om.model_run_calls.count(failing) == 1


def test_ensemble_run_time_failure_keeps_members_with_blank_init(setup: Setup) -> None:
    failing = CONFIG.weather.ensemble_models[0]
    real = setup.om.ensemble_run

    def flaky(model: str) -> ModelRun:
        if model == failing:
            raise HttpError("https://api.open-meteo.com/data/ncep_gefs025/static/meta.json: x")
        return real(model)

    setup.om.ensemble_run = flaky  # type: ignore[method-assign]
    summary = setup.run()
    rows = setup.store.read("ensembles", TODAY)
    assert {r["icao"] for r in rows} == {"KNYC", "KMDW"}
    missing = [r for r in rows if r["model"] == failing]
    assert missing
    assert all(r["init_time"] == "" for r in missing)
    assert all(r["init_time"] != "" for r in rows if r["model"] != failing)
    assert len([n for n in summary.notes if failing in n]) == 1


def test_fresh_model_runs_add_no_note(setup: Setup) -> None:
    summary = setup.run()
    assert not any("stale" in n for n in summary.notes)
