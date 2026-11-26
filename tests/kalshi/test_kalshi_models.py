import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kweather.kalshi_client.models import (
    Level,
    Orderbook,
    PriceRange,
    parse_candle,
    parse_cutoff,
    parse_market,
    parse_orderbook,
    parse_series,
)

FIX = Path(__file__).parent / "fixtures"
_MISSING = object()


def load(name: str) -> Any:
    return json.loads((FIX / name).read_bytes().decode("utf-8"))


def market(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = dict(load("market_live.json")["market"])
    for k, v in overrides.items():
        if v is _MISSING:
            d.pop(k, None)
        else:
            d[k] = v
    return d


# ---------- Market parsing ----------


def test_parse_market_fixture_fields() -> None:
    m = parse_market(load("markets_page.json")["markets"][0])
    assert m.ticker == "KXHIGHNY-26NOV27-T64"
    assert m.event_ticker == "KXHIGHNY-26NOV27"
    assert m.status == "active"
    assert m.strike_type == "greater"
    assert m.floor_strike == Decimal("64")
    assert m.cap_strike is None
    assert m.yes_ask == Decimal("0.0100")
    assert m.yes_ask_size == Decimal("3487.01")
    assert m.yes_bid == Decimal("0.0000")
    assert m.volume == Decimal("70.00")
    assert m.open_time == datetime(2026, 11, 26, 15, 0, tzinfo=UTC)
    assert m.close_time == datetime(2026, 11, 28, 6, 0, tzinfo=UTC)
    assert m.result == ""
    assert m.price_ranges == (PriceRange(Decimal("0.0000"), Decimal("1.0000"), Decimal("0.0100")),)
    assert m.price_level_structure == "linear_cent"
    assert m.raw["ticker"] == m.ticker
    assert "raw" not in repr(m)


def test_parse_market_degree_sign_survives() -> None:
    m = parse_market(market())
    assert m.yes_sub_title == "63° to 64°"


def test_parse_market_fractional_count() -> None:
    m = parse_market(market(yes_ask_size_fp="110.01"))
    assert m.yes_ask_size == Decimal("110.01")


def test_parse_market_empty_string_is_none() -> None:
    m = parse_market(market(yes_ask_dollars="", yes_ask_size_fp=""))
    assert m.yes_ask is None
    assert m.yes_ask_size is None


def test_parse_market_malformed_number_names_field_and_ticker() -> None:
    with pytest.raises(ValueError, match=r"yes_ask_dollars.*KXHIGHNY-26NOV27-B63\.5"):
        parse_market(market(yes_ask_dollars="abc"))


def test_parse_market_historical_has_both_strikes() -> None:
    m = parse_market(load("market_historical.json")["market"])
    assert m.floor_strike == Decimal("31")
    assert m.cap_strike == Decimal("32")
    assert m.result == "yes"
    assert m.status == "finalized"


# ---------- Market tradable helpers ----------


@pytest.mark.parametrize(
    ("price", "size"),
    [
        (_MISSING, "12.50"),
        ("", "12.50"),
        ("0.0000", "0.00"),
        ("0.0000", "12.50"),
        ("1.0000", "12.50"),
        ("0.4100", "0.00"),
        ("0.4100", _MISSING),
    ],
)
def test_tradable_yes_ask_none(price: Any, size: Any) -> None:
    m = parse_market(market(yes_ask_dollars=price, yes_ask_size_fp=size))
    assert m.tradable_yes_ask is None


def test_tradable_yes_ask_valid() -> None:
    m = parse_market(market(yes_ask_dollars="0.4100", yes_ask_size_fp="12.50"))
    assert m.tradable_yes_ask == Decimal("0.41")


def test_tradable_yes_bid_none_when_nobody_bids() -> None:
    m = parse_market(market(yes_bid_dollars="0.0000", yes_bid_size_fp="0.00"))
    assert m.tradable_yes_bid is None


def test_tradable_yes_bid_valid() -> None:
    m = parse_market(market(yes_bid_dollars="0.3000", yes_bid_size_fp="5.00"))
    assert m.tradable_yes_bid == Decimal("0.30")


def test_tradable_no_ask_uses_no_price_and_yes_bid_size() -> None:
    m = parse_market(market(no_ask_dollars="0.7000", yes_bid_size_fp="5.00"))
    assert m.tradable_no_ask == Decimal("0.70")
    none_sold = parse_market(market(no_ask_dollars="1.0000", yes_bid_size_fp="5.00"))
    assert none_sold.tradable_no_ask is None
    no_size = parse_market(market(no_ask_dollars="0.7000", yes_bid_size_fp="0.00"))
    assert no_size.tradable_no_ask is None


# ---------- Series / cutoff ----------


def test_parse_series() -> None:
    s = parse_series(load("series_kxhighny.json")["series"])
    assert s.ticker == "KXHIGHNY"
    assert s.fee_type == "quadratic"
    assert s.fee_multiplier == Decimal("1")
    assert s.settlement_source_names == ("The Weather Company",)
    assert s.category == "Climate and Weather"
    assert s.frequency == "daily"


def test_parse_series_null_sources() -> None:
    d = dict(load("series_kxhighny.json")["series"])
    d["settlement_sources"] = None
    assert parse_series(d).settlement_source_names == ()


def test_parse_series_bad_fee_multiplier() -> None:
    d = dict(load("series_kxhighny.json")["series"])
    d["fee_multiplier"] = "x"
    with pytest.raises(ValueError, match="fee_multiplier"):
        parse_series(d)


def test_parse_cutoff() -> None:
    c = parse_cutoff(load("cutoff.json"))
    assert c.market_settled_ts == datetime(2026, 9, 27, tzinfo=UTC)
    assert c.trades_created_ts == datetime(2026, 9, 27, tzinfo=UTC)
    assert c.orders_updated_ts == datetime(2026, 11, 12, tzinfo=UTC)


def test_parse_cutoff_missing_field() -> None:
    with pytest.raises(ValueError, match="market_settled_ts"):
        parse_cutoff({"trades_created_ts": "2026-09-27T00:00:00Z"})


# ---------- Orderbook ----------


def ob(yes: list[list[str]], no: list[list[str]]) -> Orderbook:
    return parse_orderbook("T", {"orderbook_fp": {"yes_dollars": yes, "no_dollars": no}})


def test_orderbook_fixture() -> None:
    book = parse_orderbook("KXHIGHNY-26NOV27-B63.5", load("orderbook.json"))
    assert len(book.no_bids) == 5
    assert book.yes_bids == ()
    assert book.best_no_bid == Decimal("0.99")
    assert book.yes_ask == Decimal("0.01")
    assert book.best_yes_bid is None
    assert book.no_ask is None


def test_orderbook_empty_no_side_means_no_yes_ask() -> None:
    book = ob([["0.30", "10.00"]], [])
    assert book.yes_ask is None
    assert book.no_ask == Decimal("0.70")


def test_orderbook_unknown_ticker_empty_arrays() -> None:
    book = ob([], [])
    assert book.best_yes_bid is None
    assert book.yes_ask is None
    assert book.no_ask is None


def test_orderbook_shuffled_levels_best_is_max() -> None:
    book = ob(
        [["0.20", "1"], ["0.45", "3"], ["0.10", "9"]],
        [["0.50", "1"], ["0.57", "2"], ["0.1", "1"]],
    )
    assert book.best_yes_bid == Decimal("0.45")
    assert book.best_no_bid == Decimal("0.57")


def test_orderbook_zero_count_level_ignored() -> None:
    book = ob([["0.60", "0.00"], ["0.40", "2.00"]], [])
    assert book.best_yes_bid == Decimal("0.40")


def test_orderbook_yes_ask_exact_decimal() -> None:
    book = ob([], [["0.57", "1.00"]])
    assert book.yes_ask == Decimal("0.43")
    assert str(book.yes_ask) == "0.43"


def test_orderbook_fractional_counts() -> None:
    book = ob([["0.4000", "110.01"]], [])
    assert book.yes_bids == (Level(Decimal("0.4000"), Decimal("110.01")),)


def test_orderbook_malformed_level() -> None:
    with pytest.raises(ValueError, match=r"yes_dollars.*T"):
        ob([["abc", "1"]], [])
    with pytest.raises(ValueError, match="no_dollars"):
        ob([], [["0.5"]])


def test_orderbook_missing_container() -> None:
    with pytest.raises(ValueError, match="orderbook_fp"):
        parse_orderbook("T", {})


# ---------- Candles ----------


def test_live_candle_parses() -> None:
    c = parse_candle(load("candles_live.json")["candlesticks"][0])
    assert c.end_period_ts == datetime.fromtimestamp(1795708800, UTC)
    assert c.yes_ask.open == Decimal("1.0000")
    assert c.yes_ask.high == Decimal("1.0000")
    assert c.yes_bid.close == Decimal("0.0000")
    assert c.price.close == Decimal("0.0100")
    assert c.volume == Decimal("320.00")
    assert c.open_interest == Decimal("320.00")
    assert c.price_previous is None


def test_historical_candle_parses_same_shape() -> None:
    c = parse_candle(load("candles_historical.json")["candlesticks"][1])
    assert c.end_period_ts == datetime.fromtimestamp(1736949600, UTC)
    assert c.price.open == Decimal("0.4300")
    assert c.price.close == Decimal("0.4800")
    assert c.price_previous == Decimal("0.4300")
    assert c.yes_bid.low == Decimal("0.2600")
    assert c.volume == Decimal("232.00")
    assert c.open_interest == Decimal("4893.00")


def test_live_and_historical_same_values_same_candle() -> None:
    live = {
        "end_period_ts": 1000,
        "volume_fp": "5.00",
        "open_interest_fp": "7.00",
        "price": {
            "open_dollars": "0.10",
            "high_dollars": "0.20",
            "low_dollars": "0.05",
            "close_dollars": "0.15",
            "previous_dollars": "0.10",
        },
        "yes_bid": {k + "_dollars": "0.1" for k in ("open", "high", "low", "close")},
        "yes_ask": {k + "_dollars": "0.2" for k in ("open", "high", "low", "close")},
    }
    hist = {
        "end_period_ts": 1000,
        "volume": "5.00",
        "open_interest": "7.00",
        "price": {
            "open": "0.10",
            "high": "0.20",
            "low": "0.05",
            "close": "0.15",
            "previous": "0.10",
        },
        "yes_bid": {k: "0.1" for k in ("open", "high", "low", "close")},
        "yes_ask": {k: "0.2" for k in ("open", "high", "low", "close")},
    }
    assert parse_candle(live) == parse_candle(hist)


def test_candle_price_with_only_previous_live() -> None:
    c = parse_candle(load("candles_live.json")["candlesticks"][1])
    assert (c.price.open, c.price.high, c.price.low, c.price.close) == (None,) * 4
    assert c.price_previous == Decimal("0.0100")
    assert c.volume == Decimal("0.00")


def test_candle_price_with_null_fields_historical() -> None:
    c = parse_candle(load("candles_historical.json")["candlesticks"][0])
    assert (c.price.open, c.price.high, c.price.low, c.price.close) == (None,) * 4
    assert c.price_previous == Decimal("0.4300")


def test_candle_malformed_number_names_field() -> None:
    d = dict(load("candles_live.json")["candlesticks"][0])
    d["volume_fp"] = "lots"
    with pytest.raises(ValueError, match="volume"):
        parse_candle(d)


def test_candle_missing_end_period_ts() -> None:
    with pytest.raises(ValueError, match="end_period_ts"):
        parse_candle({"price": {}})


def test_parse_market_rules_secondary() -> None:
    assert parse_market(market(rules_secondary="Second text")).rules_secondary == "Second text"
    assert parse_market(market(rules_secondary=_MISSING)).rules_secondary == ""
