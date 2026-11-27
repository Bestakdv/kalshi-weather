from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from kweather.store import KEYS, SCHEMAS, Store, new_run_id

DAY = date(2026, 11, 26)


def quote(run_id: str = "r1", ticker: str = "MKT1", **extra: object) -> dict[str, object]:
    return {"run_id": run_id, "ticker": ticker, **extra}


def test_schemas_match_documented_columns() -> None:
    assert SCHEMAS["markets"][:3] == ("ticker", "series", "event_ticker")
    assert SCHEMAS["markets"][-1] == "settled_ts"
    assert SCHEMAS["quotes"][-1] == "book_json"
    assert SCHEMAS["guards"] == ("date", "series_ticker", "ticker", "reason", "run_id")
    assert KEYS["guards"] == ("date", "series_ticker", "ticker", "reason")
    assert KEYS["forecasts"] == ("run_id", "icao", "climate_date", "model")
    assert KEYS["ensembles"] == ("run_id", "icao", "climate_date", "model", "member")
    assert set(SCHEMAS) == set(KEYS)


def test_daily_path(tmp_path: Path) -> None:
    store = Store(tmp_path)
    assert store.path("quotes", DAY) == tmp_path / "quotes" / "2026-11-26.csv"
    assert store.path("markets") == tmp_path / "markets.csv"


def test_daily_table_requires_day_and_flat_table_rejects_it(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        store.path("quotes")
    with pytest.raises(ValueError):
        store.path("markets", DAY)
    with pytest.raises(ValueError):
        store.path("nope")


def test_read_missing_file_is_empty(tmp_path: Path) -> None:
    assert Store(tmp_path).read("quotes", DAY) == []


def test_append_twice_is_idempotent(tmp_path: Path) -> None:
    store = Store(tmp_path)
    rows = [quote(ticker="A"), quote(ticker="B")]
    assert store.append("quotes", rows, DAY) == 2
    assert store.append("quotes", rows, DAY) == 0
    read = store.read("quotes", DAY)
    assert [r["ticker"] for r in read] == ["A", "B"]


def test_append_skips_duplicate_keys_within_batch(tmp_path: Path) -> None:
    store = Store(tmp_path)
    assert store.append("quotes", [quote(), quote()], DAY) == 1


def test_append_keeps_existing_rows_and_adds_new(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.append("quotes", [quote(ticker="A")], DAY)
    assert store.append("quotes", [quote(ticker="A"), quote(ticker="B")], DAY) == 1
    assert [r["ticker"] for r in store.read("quotes", DAY)] == ["A", "B"]


def test_upsert_replaces_by_key_and_keeps_others_sorted(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.upsert("markets", [{"ticker": "B", "city": "old"}, {"ticker": "A", "city": "a"}])
    store.upsert("markets", [{"ticker": "B", "city": "new"}, {"ticker": "C", "city": "c"}])
    rows = store.read("markets")
    assert [(r["ticker"], r["city"]) for r in rows] == [("A", "a"), ("B", "new"), ("C", "c")]


def test_upsert_is_stable_when_repeated(tmp_path: Path) -> None:
    store = Store(tmp_path)
    rows = [{"ticker": "A", "city": "a"}]
    store.upsert("markets", rows)
    first = store.path("markets").read_bytes()
    store.upsert("markets", rows)
    assert store.path("markets").read_bytes() == first


def test_header_mismatch_raises_naming_file(tmp_path: Path) -> None:
    store = Store(tmp_path)
    path = store.path("quotes", DAY)
    path.parent.mkdir(parents=True)
    path.write_text("run_id,ticker,other\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(path.name)):
        store.read("quotes", DAY)
    with pytest.raises(ValueError, match=re.escape(path.name)):
        store.append("quotes", [quote()], DAY)


def test_unknown_column_raises(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ValueError, match="bogus"):
        store.append("quotes", [quote(bogus="x")], DAY)
    with pytest.raises(ValueError, match="bogus"):
        store.upsert("markets", [{"ticker": "A", "bogus": "x"}])
    assert not store.path("quotes", DAY).exists()


def test_missing_columns_become_empty(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.append("quotes", [quote()], DAY)
    row = store.read("quotes", DAY)[0]
    assert row["yes_bid"] == ""
    assert set(row) == set(SCHEMAS["quotes"])


def test_value_formatting(tmp_path: Path) -> None:
    store = Store(tmp_path)
    est = timezone(timedelta(hours=-5))
    store.append(
        "quotes",
        [
            quote(
                ticker="X",
                ts=datetime(2026, 11, 26, 7, 20, tzinfo=est),
                yes_bid=Decimal("0.4100"),
                yes_ask=None,
                yes_bid_size=Decimal("110.01"),
                volume=3,
                last_price=0.5,
                no_bid=0.123456,
                open_interest=17.0,
                book_json={"yes": [["0.41", "5"]], "no": []},
            )
        ],
        DAY,
    )
    row = store.read("quotes", DAY)[0]
    assert row["ts"] == "2026-11-26T12:20:00Z"
    assert row["yes_bid"] == "0.4100"
    assert row["yes_ask"] == ""
    assert row["yes_bid_size"] == "110.01"
    assert row["volume"] == "3"
    assert row["last_price"] == "0.5"
    assert row["no_bid"] == "0.12"
    assert row["open_interest"] == "17"
    assert row["book_json"] == '{"yes":[["0.41","5"]],"no":[]}'


def test_date_and_small_negative_float_formatting(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.append(
        "forecasts",
        [
            {
                "run_id": "r",
                "icao": "KNYC",
                "climate_date": date(2026, 11, 27),
                "model": "m",
                "lead_h": -0.001,
                "tmax_lst_f": -3.25,
            }
        ],
        DAY,
    )
    row = store.read("forecasts", DAY)[0]
    assert row["climate_date"] == "2026-11-27"
    assert row["lead_h"] == "0"
    assert row["tmax_lst_f"] == "-3.25"


def test_naive_datetime_raises(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ValueError, match="naive"):
        store.append("quotes", [quote(ts=datetime(2026, 11, 26, 12, 0))], DAY)


def test_file_is_lf_utf8_and_degree_sign_round_trips(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.upsert("markets", [{"ticker": "A", "city": "Café °F"}])
    raw = store.path("markets").read_bytes()
    assert b"\r" not in raw
    assert "°".encode() in raw
    assert store.read("markets")[0]["city"] == "Café °F"


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.append("quotes", [quote()], DAY)
    store.upsert("markets", [{"ticker": "A"}])
    names = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert names == {"2026-11-26.csv", "markets.csv"}


def test_new_run_id_format() -> None:
    rid = new_run_id(datetime(2026, 11, 26, 15, 20, tzinfo=UTC))
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{4}", rid)
    assert rid.startswith("20261126T152000Z-")


def test_new_run_id_converts_to_utc_and_rejects_naive() -> None:
    est = timezone(timedelta(hours=-5))
    assert new_run_id(datetime(2026, 11, 26, 10, 20, tzinfo=est)).startswith("20261126T152000Z-")
    with pytest.raises(ValueError):
        new_run_id(datetime(2026, 11, 26, 15, 20))


def test_observations_schema_and_key() -> None:
    assert SCHEMAS["observations"] == (
        "icao",
        "climate_date",
        "cli_high_f",
        "cli_source",
        "cli_issued_ts",
        "kalshi_lo_f",
        "kalshi_hi_f",
        "agree",
    )
    assert KEYS["observations"] == ("icao", "climate_date")


def test_observations_upsert_replaces_by_station_and_day(tmp_path: Path) -> None:
    store = Store(tmp_path)
    day = date(2025, 1, 15)
    store.upsert("observations", [{"icao": "KNYC", "climate_date": day, "cli_high_f": None}])
    store.upsert(
        "observations",
        [
            {"icao": "KNYC", "climate_date": day, "cli_high_f": 32, "agree": True},
            {"icao": "KMDW", "climate_date": day, "cli_high_f": 20},
        ],
    )
    rows = store.read("observations")
    assert store.path("observations") == tmp_path / "observations.csv"
    assert [(r["icao"], r["cli_high_f"], r["agree"]) for r in rows] == [
        ("KMDW", "20", ""),
        ("KNYC", "32", "true"),
    ]
