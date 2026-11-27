from __future__ import annotations

import csv
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from backtest_helpers import (
    NYC,
    FakeKalshi,
    RoutingHttp,
    candles_from,
    load_json,
    markets_from,
)

from kweather.backtest.dataset import (
    CANDLE_COLUMNS,
    MARKET_COLUMNS,
    TMAX_COLUMNS,
    BackfillOptions,
    BackfillSources,
    CandleBackfill,
    CandleJob,
    CliDay,
    MarketSkip,
    Target,
    agreement,
    candle_rows,
    fetch_cli_days,
    fetch_settled_markets,
    format_summary,
    market_row,
    month_windows,
    observation_rows,
    parse_cli_days,
    run_backfill,
    tmax_rows,
    winning_brackets,
)
from kweather.markets.rules import Bracket
from kweather.weather.openmeteo import OpenMeteoClient

TARGET = Target("KXHIGHNY", NYC)
MODELS = ("gfs_seamless", "ecmwf_ifs025")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def hist() -> list[Any]:
    return markets_from("historical_markets_page1.json") + markets_from(
        "historical_markets_page2.json"
    )


def live() -> list[Any]:
    return markets_from("live_settled_markets.json")


# ---------- CLI highs ----------


def test_parse_cli_days_reads_high_and_issue_time() -> None:
    days = parse_cli_days(load_json("iem_cli_knyc_2025.json"))
    assert days[date(2025, 1, 15)] == CliDay(32, datetime(2025, 1, 16, 6, 19, tzinfo=UTC))
    assert len(days) == 3


def test_parse_cli_days_missing_high_and_odd_product_are_none() -> None:
    body = load_json("iem_cli_knyc_2025.json")
    body["results"][0]["high"] = "M"
    body["results"][1]["product"] = "garbage"
    days = parse_cli_days(body)
    assert days[date(2025, 1, 14)].high_f is None
    assert days[date(2025, 1, 15)].issued_ts is None


def test_fetch_cli_days_requests_station_year() -> None:
    http = RoutingHttp({"json/cli.py": load_json("iem_cli_knyc_2025.json")})
    fetch_cli_days(http.as_client(), "KNYC", 2025)
    assert http.calls == [
        ("https://mesonet.agron.iastate.edu/json/cli.py", {"station": "KNYC", "year": 2025})
    ]


def test_agreement_handles_tails_and_blanks() -> None:
    assert agreement(32, Bracket(31, 32)) is True
    assert agreement(33, Bracket(31, 32)) is False
    assert agreement(90, Bracket(70, None)) is True
    assert agreement(69, Bracket(70, None)) is False
    assert agreement(10, Bracket(None, 62)) is True
    assert agreement(None, Bracket(31, 32)) is None
    assert agreement(32, None) is None


def test_observation_rows_fill_gaps_and_mark_agreement() -> None:
    days = parse_cli_days(load_json("iem_cli_knyc_2025.json"))
    winners: dict[date, Bracket | None] = {
        date(2025, 1, 15): Bracket(31, 32),
        date(2025, 1, 16): None,
    }
    rows = observation_rows("KNYC", days, winners, date(2025, 1, 1), date(2025, 1, 17))
    by_day = {r["climate_date"]: r for r in rows}
    # Starts at the first CLI day IEM has, not at the requested start.
    assert min(by_day) == date(2025, 1, 14)
    assert by_day[date(2025, 1, 15)]["agree"] is True
    assert by_day[date(2025, 1, 15)]["kalshi_lo_f"] == 31
    assert by_day[date(2025, 1, 15)]["cli_source"] == "iem_cli"
    assert by_day[date(2025, 1, 16)]["agree"] is None
    assert by_day[date(2025, 1, 14)]["kalshi_lo_f"] is None
    gap = by_day[date(2025, 1, 17)]
    assert gap["cli_high_f"] is None
    assert gap["cli_source"] == ""


def test_observation_rows_empty_when_iem_has_nothing() -> None:
    assert observation_rows("KNYC", {}, {}, date(2025, 1, 1), date(2025, 1, 5)) == []


# ---------- Previous Runs tmax ----------


def test_month_windows_clip_to_range() -> None:
    assert month_windows(date(2024, 1, 1), date(2024, 3, 10)) == [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]
    assert month_windows(date(2024, 12, 15), date(2025, 1, 2)) == [
        (date(2024, 12, 15), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 1, 2)),
    ]
    assert month_windows(date(2025, 1, 2), date(2025, 1, 1)) == []


def test_tmax_rows_one_request_with_spill_day_and_blank_incomplete_windows() -> None:
    http = RoutingHttp({"previous-runs": load_json("previous_runs_knyc.json")})
    om = OpenMeteoClient(http.as_client())
    rows = tmax_rows(om, NYC, MODELS, date(2025, 1, 14), date(2025, 1, 15))
    assert len(http.calls) == 1
    params = http.calls[0][1]
    assert params["start_date"] == "2025-01-14"
    assert params["end_date"] == "2025-01-16"
    assert params["models"] == "gfs_seamless,ecmwf_ifs025"
    assert params["hourly"] == (
        "temperature_2m_previous_day1,temperature_2m_previous_day2,temperature_2m_previous_day3"
    )
    assert len(rows) == 2 * 2 * 3
    assert set(rows[0]) == set(TMAX_COLUMNS)
    assert {r["day_offset"] for r in rows} == {"1", "2", "3"}
    assert all(r["tmax_lst_f"] != "" for r in rows)
    # Hand check: max of GFS previous_day1 over 2025-01-15 05:00Z .. 2025-01-16 04:00Z.
    body = load_json("previous_runs_knyc.json")
    times = body["hourly"]["time"]
    vals = body["hourly"]["temperature_2m_previous_day1_gfs_seamless"]
    start = times.index("2025-01-15T05:00")
    expected = max(vals[start : start + 24])
    got = next(
        r
        for r in rows
        if r["climate_date"] == "2025-01-15" and r["model"] == "gfs_seamless"
        if r["day_offset"] == "1"
    )
    assert float(got["tmax_lst_f"]) == pytest.approx(expected)


def test_tmax_rows_blank_when_window_runs_past_the_data() -> None:
    http = RoutingHttp({"previous-runs": load_json("previous_runs_knyc.json")})
    om = OpenMeteoClient(http.as_client())
    rows = tmax_rows(om, NYC, MODELS, date(2025, 1, 16), date(2025, 1, 16))
    assert rows and all(r["tmax_lst_f"] == "" for r in rows)


# ---------- markets ----------


def test_market_row_maps_bracket_date_and_regime() -> None:
    m = next(x for x in hist() if x.ticker == "KXHIGHNY-25JAN15-B31.5")
    row = market_row(TARGET, m)
    assert set(row) == set(MARKET_COLUMNS)
    assert row["climate_date"] == "2025-01-15"
    assert (row["bracket_lo_f"], row["bracket_hi_f"]) == ("31", "32")
    assert row["regime"] == "nws"
    assert row["result"] == "yes"
    assert row["icao"] == "KNYC"
    assert row["close_time"] == "2025-01-16T04:59:00Z"
    twc = next(x for x in hist() if x.ticker == "KXHIGHNY-26SEP26-T62")
    row = market_row(TARGET, twc)
    assert (row["bracket_lo_f"], row["bracket_hi_f"]) == ("", "61")
    assert row["regime"] == "twc"


def test_market_row_skips_other_station_bad_strikes_and_unsettled() -> None:
    m = next(x for x in hist() if x.ticker == "KXHIGHNY-26SEP26-T62")
    other = replace(m, rules_primary=m.rules_primary.replace("CLINYC", "CLIMDW"))
    with pytest.raises(MarketSkip) as exc:
        market_row(TARGET, other)
    assert exc.value.kind == "other_station"
    with pytest.raises(MarketSkip) as exc:
        market_row(TARGET, replace(m, strike_type="weird", yes_sub_title="??"))
    assert exc.value.kind == "bad_strikes"
    with pytest.raises(MarketSkip) as exc:
        market_row(TARGET, replace(m, result=""))
    assert exc.value.kind == "unsettled"


def test_market_row_falls_back_to_subtitle_when_strikes_are_blank() -> None:
    # Seen live: Jan-Feb 2025 winning markets came back with no strike_type or strikes.
    m = next(x for x in hist() if x.ticker == "KXHIGHNY-25JAN15-B31.5")
    row = market_row(TARGET, replace(m, strike_type="", floor_strike=None, cap_strike=None))
    assert (row["bracket_lo_f"], row["bracket_hi_f"]) == ("31", "32")
    assert (row["strike_type"], row["floor_strike"]) == ("", "")


def test_market_row_accepts_old_rules_without_cli_code() -> None:
    m = next(x for x in hist() if x.ticker == "KXHIGHNY-25JAN15-B31.5")
    assert "(CLI" not in m.rules_primary
    assert market_row(TARGET, m)["ticker"] == m.ticker


def test_fetch_settled_markets_unions_and_dedupes() -> None:
    kalshi = FakeKalshi(historical=hist(), live=live())
    start = datetime(2025, 1, 1, tzinfo=UTC)
    out = fetch_settled_markets(kalshi.as_client(), "KXHIGHNY", start)
    tickers = [m.ticker for m in out]
    assert len(tickers) == len(set(tickers)) == 18
    assert {"path": "live", "series": "KXHIGHNY", "status": "settled"} in kalshi.list_calls
    later = fetch_settled_markets(kalshi.as_client(), "KXHIGHNY", datetime(2026, 1, 1, tzinfo=UTC))
    assert all(m.close_time is not None and m.close_time.year == 2026 for m in later)


def test_winning_brackets_need_exactly_one_yes() -> None:
    rows = [market_row(TARGET, m) for m in hist()]
    winners = winning_brackets(rows)
    assert winners[("KNYC", date(2025, 1, 15))] == Bracket(31, 32)
    assert winners[("KNYC", date(2026, 9, 26))] == Bracket(None, 61)
    doubled = [*rows, {**rows[0], "ticker": "X", "result": "yes"}]
    day = date.fromisoformat(rows[0]["climate_date"])
    assert winning_brackets(doubled)[("KNYC", day)] is None


# ---------- candles ----------


def test_candle_rows_keep_trade_range_and_blank_when_no_trades() -> None:
    rows = candle_rows("KXHIGHNY-25JAN15-B40.5", candles_from("candles_historical.json"))
    assert set(rows[0]) == set(CANDLE_COLUMNS)
    assert rows[0]["end_period_ts"] == "2025-01-15T13:00:00Z"
    assert (rows[0]["price_low"], rows[0]["price_high"], rows[0]["price_close"]) == ("", "", "")
    assert rows[0]["yes_bid_close"] == "0.2600"
    assert rows[1]["price_low"] == "0.4300"
    assert rows[1]["price_high"] == "0.4800"
    assert rows[1]["volume"] == "232.00"


def _jobs(n: int, series: str = "KXHIGHNY") -> list[CandleJob]:
    close = datetime(2025, 1, 16, 5, tzinfo=UTC)
    return [
        CandleJob(series, f"{series}-T{i:03d}", close - timedelta(hours=38), close)
        for i in range(n)
    ]


class Tick:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def test_candle_backfill_writes_done_and_rows_and_reports_progress(tmp_path: Path) -> None:
    jobs = _jobs(5)
    candles = {jobs[0].ticker: candles_from("candles_historical.json")}
    kalshi = FakeKalshi(candles=candles)
    lines: list[str] = []
    cb = CandleBackfill(
        kalshi.as_client(),
        tmp_path,
        flush_every=2,
        progress_every=2,
        clock=Tick(),
        out=lines.append,
    )
    assert cb.run(jobs) == 5
    done = read_csv(tmp_path / "candles_done.csv")
    assert [(r["ticker"], r["n_candles"]) for r in done][:2] == [
        (jobs[0].ticker, "2"),
        (jobs[1].ticker, "0"),
    ]
    assert len(done) == 5
    rows = read_csv(tmp_path / "candles" / "KXHIGHNY.csv")
    assert len(rows) == 2
    assert list(rows[0]) == list(CANDLE_COLUMNS)
    assert sum("ETA" in line for line in lines) == 2
    _, _, start, end = kalshi.candle_calls[0]
    assert end - start == timedelta(hours=38)


def test_candle_backfill_resumes_and_respects_limit(tmp_path: Path) -> None:
    jobs = _jobs(6)
    candles = {j.ticker: candles_from("candles_historical.json") for j in jobs}
    first = FakeKalshi(candles=candles)
    CandleBackfill(first.as_client(), tmp_path, out=lambda s: None).run(jobs, limit_per_series=2)
    assert len(first.candle_calls) == 2
    second = FakeKalshi(candles=candles)
    assert CandleBackfill(second.as_client(), tmp_path, out=lambda s: None).run(jobs) == 4
    assert {c[1] for c in second.candle_calls} == {j.ticker for j in jobs[2:]}
    assert len(read_csv(tmp_path / "candles" / "KXHIGHNY.csv")) == 12
    third = FakeKalshi(candles=candles)
    assert CandleBackfill(third.as_client(), tmp_path, out=lambda s: None).run(jobs) == 0


def test_candle_backfill_keeps_finished_work_when_a_call_fails(tmp_path: Path) -> None:
    jobs = _jobs(4)
    candles = {j.ticker: candles_from("candles_historical.json") for j in jobs}
    kalshi = FakeKalshi(candles=candles, fail_on=jobs[2].ticker)
    cb = CandleBackfill(kalshi.as_client(), tmp_path, flush_every=100, out=lambda s: None)
    with pytest.raises(RuntimeError, match="boom"):
        cb.run(jobs)
    assert [r["ticker"] for r in read_csv(tmp_path / "candles_done.csv")] == [
        jobs[0].ticker,
        jobs[1].ticker,
    ]
    assert len(read_csv(tmp_path / "candles" / "KXHIGHNY.csv")) == 4


def test_candle_backfill_drops_rows_of_unfinished_tickers(tmp_path: Path) -> None:
    jobs = _jobs(2)
    candles = {j.ticker: candles_from("candles_historical.json") for j in jobs}
    CandleBackfill(FakeKalshi(candles=candles).as_client(), tmp_path, out=lambda s: None).run(
        jobs[:1]
    )
    # Simulate a crash after the candle file was written but before done was updated.
    path = tmp_path / "candles" / "KXHIGHNY.csv"
    with path.open("a", encoding="utf-8", newline="") as fh:
        fh.write(f"{jobs[1].ticker},2025-01-15T13:00:00Z,,,,,,0,0\n")
    CandleBackfill(FakeKalshi(candles=candles).as_client(), tmp_path, out=lambda s: None).run(jobs)
    rows = read_csv(path)
    assert len(rows) == 4
    assert sum(r["ticker"] == jobs[1].ticker for r in rows) == 2


# ---------- end to end ----------


def _sources(kalshi: FakeKalshi) -> tuple[BackfillSources, RoutingHttp, RoutingHttp]:
    cli = load_json("iem_cli_knyc_2025.json")
    cached = RoutingHttp(
        {"previous-runs": load_json("previous_runs_knyc.json"), "json/cli.py": cli}
    )
    live_http = RoutingHttp(
        {"previous-runs": load_json("previous_runs_knyc.json"), "json/cli.py": {"results": []}}
    )
    sources = BackfillSources(
        kalshi=kalshi.as_client(),
        openmeteo_cached=OpenMeteoClient(cached.as_client()),
        openmeteo_live=OpenMeteoClient(live_http.as_client()),
        iem_cached=cached.as_client(),
        iem_live=live_http.as_client(),
    )
    return sources, cached, live_http


def _options(tmp_path: Path, **kw: Any) -> BackfillOptions:
    base: dict[str, Any] = {
        "data_dir": tmp_path,
        "cli_start": date(2024, 6, 1),
        "training_start": date(2025, 1, 14),
        "markets_start": date(2025, 1, 1),
        "end": date(2025, 1, 15),
        "today": date(2026, 11, 27),
        "models": MODELS,
        "skip_candles": False,
        "limit_markets": None,
    }
    base.update(kw)
    return BackfillOptions(**base)


def test_run_backfill_writes_all_outputs_and_is_idempotent(tmp_path: Path) -> None:
    candles = {"KXHIGHNY-25JAN15-B31.5": candles_from("candles_historical.json")}
    kalshi = FakeKalshi(historical=hist(), live=live(), candles=candles)
    sources, cached, live_http = _sources(kalshi)
    lines: list[str] = []
    summary = run_backfill([TARGET], sources, _options(tmp_path), out=lines.append)

    obs = read_csv(tmp_path / "observations.csv")
    assert [(r["climate_date"], r["cli_high_f"], r["agree"]) for r in obs] == [
        ("2025-01-14", "35", ""),
        ("2025-01-15", "32", "true"),
    ]
    assert obs[1]["cli_issued_ts"] == "2025-01-16T06:19:00Z"
    assert (obs[1]["kalshi_lo_f"], obs[1]["kalshi_hi_f"]) == ("31", "32")

    tmax = read_csv(tmp_path / "backtest" / "tmax_previous_runs.csv")
    assert list(tmax[0]) == list(TMAX_COLUMNS)
    assert len(tmax) == 2 * 2 * 3
    # Past years and old months come from the cached client; 2025 CLI did too.
    assert any("previous-runs" in u for u, _ in cached.calls)
    assert not any("previous-runs" in u for u, _ in live_http.calls)

    markets = read_csv(tmp_path / "backtest" / "markets.csv")
    assert list(markets[0]) == list(MARKET_COLUMNS)
    assert len(markets) == 18
    assert len({r["ticker"] for r in markets}) == 18

    done = read_csv(tmp_path / "backtest" / "candles_done.csv")
    assert len(done) == 18
    assert len(read_csv(tmp_path / "backtest" / "candles" / "KXHIGHNY.csv")) == 2

    st = summary.stations[0]
    assert (st.cli_days, st.cli_missing, st.markets, st.candles) == (2, 0, 18, 2)
    assert summary.agreement["nws"] == (1, 1)
    text = "\n".join(format_summary(summary))
    assert "KNYC" in text and "agreement" in text

    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
    kalshi2 = FakeKalshi(historical=hist(), live=live(), candles=candles)
    sources2, _, _ = _sources(kalshi2)
    run_backfill([TARGET], sources2, _options(tmp_path), out=lambda s: None)
    assert kalshi2.candle_calls == []
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.csv")} == snapshot


def test_run_backfill_uses_live_clients_for_recent_data(tmp_path: Path) -> None:
    kalshi = FakeKalshi(historical=hist(), live=live())
    sources, cached, live_http = _sources(kalshi)
    opts = _options(tmp_path, today=date(2025, 1, 18), skip_candles=True)
    run_backfill([TARGET], sources, opts, out=lambda s: None)
    assert any("previous-runs" in u for u, _ in live_http.calls)
    assert not any("previous-runs" in u for u, _ in cached.calls)
    years = sorted(int(p["year"]) for u, p in cached.calls if "cli.py" in u)
    assert years == [2024]
    assert [int(p["year"]) for u, p in live_http.calls if "cli.py" in u] == [2025]
    assert not (tmp_path / "backtest" / "candles_done.csv").exists()
