"""Typed models and parsers for Kalshi public market-data responses.

All prices and counts are `Decimal`; all datetimes are timezone-aware UTC.
Prices arrive as `*_dollars` strings and counts as `*_fp` strings (counts can be
fractional); historical candles use bare field names instead. Empty strings map
to None. Malformed numbers raise ValueError naming the field (and ticker).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

_ZERO = Decimal(0)
_ONE = Decimal(1)


def _where(field_name: str, ticker: str | None) -> str:
    return f"{field_name} (ticker {ticker})" if ticker else field_name


def _dec(value: Any, field_name: str, ticker: str | None = None) -> Decimal | None:
    """Parse a number-ish value; None and "" give None."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"malformed number in {_where(field_name, ticker)}: {value!r}")
    try:
        out = Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"malformed number in {_where(field_name, ticker)}: {value!r}") from None
    if not out.is_finite():
        raise ValueError(f"malformed number in {_where(field_name, ticker)}: {value!r}")
    return out


def _req_dec(value: Any, field_name: str, ticker: str | None = None) -> Decimal:
    out = _dec(value, field_name, ticker)
    if out is None:
        raise ValueError(f"missing number in {_where(field_name, ticker)}")
    return out


def _dt(value: Any, field_name: str, ticker: str | None = None) -> datetime | None:
    """Parse an ISO-8601 string (or Unix seconds) into an aware UTC datetime."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return datetime.fromtimestamp(value, UTC)
        text = str(value).strip()
        if text.lstrip("-").isdigit():
            return datetime.fromtimestamp(int(text), UTC)
        parsed = datetime.fromisoformat(text)
    except (ValueError, OverflowError, OSError):
        raise ValueError(f"malformed datetime in {_where(field_name, ticker)}: {value!r}") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _req_dt(value: Any, field_name: str, ticker: str | None = None) -> datetime:
    out = _dt(value, field_name, ticker)
    if out is None:
        raise ValueError(f"missing datetime in {_where(field_name, ticker)}")
    return out


def _str(value: Any) -> str:
    return "" if value is None else str(value)


def _valid_price(price: Decimal | None, size: Decimal | None) -> Decimal | None:
    """Return the price if it is strictly inside (0, 1) and there is shown size."""
    if price is None or size is None or price <= _ZERO or price >= _ONE or size <= _ZERO:
        return None
    return price


@dataclass(frozen=True)
class PriceRange:
    start: Decimal
    end: Decimal
    step: Decimal


@dataclass(frozen=True)
class Series:
    ticker: str
    title: str
    category: str
    frequency: str
    fee_type: str
    fee_multiplier: Decimal
    settlement_source_names: tuple[str, ...]


@dataclass(frozen=True)
class Market:
    ticker: str
    event_ticker: str
    status: str
    strike_type: str
    floor_strike: Decimal | None
    cap_strike: Decimal | None
    yes_sub_title: str
    no_sub_title: str
    rules_primary: str
    rules_secondary: str
    open_time: datetime | None
    close_time: datetime | None
    yes_bid: Decimal | None
    yes_ask: Decimal | None
    no_bid: Decimal | None
    no_ask: Decimal | None
    yes_bid_size: Decimal | None
    yes_ask_size: Decimal | None
    last_price: Decimal | None
    volume: Decimal | None
    volume_24h: Decimal | None
    open_interest: Decimal | None
    result: str
    price_ranges: tuple[PriceRange, ...]
    price_level_structure: str
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def tradable_yes_ask(self) -> Decimal | None:
        """YES ask if a real offer exists (0 < price < 1 and shown size > 0)."""
        return _valid_price(self.yes_ask, self.yes_ask_size)

    @property
    def tradable_yes_bid(self) -> Decimal | None:
        """YES bid if a real bid exists (0 < price < 1 and shown size > 0)."""
        return _valid_price(self.yes_bid, self.yes_bid_size)

    @property
    def tradable_no_ask(self) -> Decimal | None:
        """NO ask if real. The NO offer is the YES bid, so the YES bid size applies."""
        return _valid_price(self.no_ask, self.yes_bid_size)


@dataclass(frozen=True)
class Level:
    price: Decimal
    count: Decimal


def _best_bid(levels: tuple[Level, ...]) -> Decimal | None:
    prices = [lv.price for lv in levels if lv.count > _ZERO]
    return max(prices) if prices else None


@dataclass(frozen=True)
class Orderbook:
    ticker: str
    yes_bids: tuple[Level, ...]
    no_bids: tuple[Level, ...]

    @property
    def best_yes_bid(self) -> Decimal | None:
        return _best_bid(self.yes_bids)

    @property
    def best_no_bid(self) -> Decimal | None:
        return _best_bid(self.no_bids)

    @property
    def yes_ask(self) -> Decimal | None:
        """Cost to buy YES = 1 - best NO bid."""
        best = self.best_no_bid
        return None if best is None else _ONE - best

    @property
    def no_ask(self) -> Decimal | None:
        """Cost to buy NO = 1 - best YES bid."""
        best = self.best_yes_bid
        return None if best is None else _ONE - best


@dataclass(frozen=True)
class OHLC:
    open: Decimal | None
    high: Decimal | None
    low: Decimal | None
    close: Decimal | None


@dataclass(frozen=True)
class Candle:
    end_period_ts: datetime
    yes_bid: OHLC
    yes_ask: OHLC
    price: OHLC
    price_previous: Decimal | None
    volume: Decimal | None
    open_interest: Decimal | None


@dataclass(frozen=True)
class HistoricalCutoff:
    market_settled_ts: datetime
    trades_created_ts: datetime | None
    orders_updated_ts: datetime | None


# ---------- parsers ----------


def parse_series(d: Mapping[str, Any]) -> Series:
    ticker = _str(d.get("ticker"))
    sources = d.get("settlement_sources") or []
    return Series(
        ticker=ticker,
        title=_str(d.get("title")),
        category=_str(d.get("category")),
        frequency=_str(d.get("frequency")),
        fee_type=_str(d.get("fee_type")),
        fee_multiplier=_req_dec(d.get("fee_multiplier"), "fee_multiplier", ticker),
        settlement_source_names=tuple(_str(s.get("name")) for s in sources),
    )


def _price_ranges(d: Mapping[str, Any], ticker: str) -> tuple[PriceRange, ...]:
    return tuple(
        PriceRange(
            _req_dec(r.get("start"), "price_ranges.start", ticker),
            _req_dec(r.get("end"), "price_ranges.end", ticker),
            _req_dec(r.get("step"), "price_ranges.step", ticker),
        )
        for r in d.get("price_ranges") or []
    )


def parse_market(d: Mapping[str, Any]) -> Market:
    t = _str(d.get("ticker"))
    return Market(
        ticker=t,
        event_ticker=_str(d.get("event_ticker")),
        status=_str(d.get("status")),
        strike_type=_str(d.get("strike_type")),
        floor_strike=_dec(d.get("floor_strike"), "floor_strike", t),
        cap_strike=_dec(d.get("cap_strike"), "cap_strike", t),
        yes_sub_title=_str(d.get("yes_sub_title")),
        no_sub_title=_str(d.get("no_sub_title")),
        rules_primary=_str(d.get("rules_primary")),
        rules_secondary=_str(d.get("rules_secondary")),
        open_time=_dt(d.get("open_time"), "open_time", t),
        close_time=_dt(d.get("close_time"), "close_time", t),
        yes_bid=_dec(d.get("yes_bid_dollars"), "yes_bid_dollars", t),
        yes_ask=_dec(d.get("yes_ask_dollars"), "yes_ask_dollars", t),
        no_bid=_dec(d.get("no_bid_dollars"), "no_bid_dollars", t),
        no_ask=_dec(d.get("no_ask_dollars"), "no_ask_dollars", t),
        yes_bid_size=_dec(d.get("yes_bid_size_fp"), "yes_bid_size_fp", t),
        yes_ask_size=_dec(d.get("yes_ask_size_fp"), "yes_ask_size_fp", t),
        last_price=_dec(d.get("last_price_dollars"), "last_price_dollars", t),
        volume=_dec(d.get("volume_fp"), "volume_fp", t),
        volume_24h=_dec(d.get("volume_24h_fp"), "volume_24h_fp", t),
        open_interest=_dec(d.get("open_interest_fp"), "open_interest_fp", t),
        result=_str(d.get("result")),
        price_ranges=_price_ranges(d, t),
        price_level_structure=_str(d.get("price_level_structure")),
        raw=dict(d),
    )


def _levels(raw: Any, side: str, ticker: str) -> tuple[Level, ...]:
    out: list[Level] = []
    for item in raw or []:
        if not isinstance(item, list | tuple) or len(item) != 2:
            raise ValueError(f"malformed level in {_where(side, ticker)}: {item!r}")
        out.append(Level(_req_dec(item[0], side, ticker), _req_dec(item[1], side, ticker)))
    return tuple(out)


def parse_orderbook(ticker: str, d: Mapping[str, Any]) -> Orderbook:
    book = d.get("orderbook_fp")
    if not isinstance(book, Mapping):
        raise ValueError(f"missing orderbook_fp in orderbook response (ticker {ticker})")
    return Orderbook(
        ticker=ticker,
        yes_bids=_levels(book.get("yes_dollars"), "yes_dollars", ticker),
        no_bids=_levels(book.get("no_dollars"), "no_dollars", ticker),
    )


def _get(d: Mapping[str, Any], name: str, suffix: str) -> Any:
    """Look up `name+suffix` (live) and fall back to the bare `name` (historical)."""
    if name + suffix in d:
        return d[name + suffix]
    return d.get(name)


def _ohlc(d: Mapping[str, Any] | None, label: str) -> OHLC:
    d = d or {}
    return OHLC(
        open=_dec(_get(d, "open", "_dollars"), f"{label}.open"),
        high=_dec(_get(d, "high", "_dollars"), f"{label}.high"),
        low=_dec(_get(d, "low", "_dollars"), f"{label}.low"),
        close=_dec(_get(d, "close", "_dollars"), f"{label}.close"),
    )


def parse_candle(d: Mapping[str, Any]) -> Candle:
    """Parse a live (`*_dollars`/`*_fp`) or historical (bare names) candlestick."""
    price = d.get("price") or {}
    return Candle(
        end_period_ts=_req_dt(d.get("end_period_ts"), "end_period_ts"),
        yes_bid=_ohlc(d.get("yes_bid"), "yes_bid"),
        yes_ask=_ohlc(d.get("yes_ask"), "yes_ask"),
        price=_ohlc(price, "price"),
        price_previous=_dec(_get(price, "previous", "_dollars"), "price.previous"),
        volume=_dec(_get(d, "volume", "_fp"), "volume"),
        open_interest=_dec(_get(d, "open_interest", "_fp"), "open_interest"),
    )


def parse_cutoff(d: Mapping[str, Any]) -> HistoricalCutoff:
    return HistoricalCutoff(
        market_settled_ts=_req_dt(d.get("market_settled_ts"), "market_settled_ts"),
        trades_created_ts=_dt(d.get("trades_created_ts"), "trades_created_ts"),
        orders_updated_ts=_dt(d.get("orders_updated_ts"), "orders_updated_ts"),
    )
