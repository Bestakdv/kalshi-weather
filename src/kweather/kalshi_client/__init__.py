"""Read-only Kalshi public market-data client (no authentication)."""

from .client import KalshiAPIError, KalshiClient, KalshiNotFound
from .fees import all_in_price, maker_fee, taker_fee
from .models import (
    OHLC,
    Candle,
    HistoricalCutoff,
    Level,
    Market,
    Orderbook,
    PriceRange,
    Series,
    parse_candle,
    parse_cutoff,
    parse_market,
    parse_orderbook,
    parse_series,
)

__all__ = [
    "OHLC",
    "Candle",
    "HistoricalCutoff",
    "KalshiAPIError",
    "KalshiClient",
    "KalshiNotFound",
    "Level",
    "Market",
    "Orderbook",
    "PriceRange",
    "Series",
    "all_in_price",
    "maker_fee",
    "parse_candle",
    "parse_cutoff",
    "parse_market",
    "parse_orderbook",
    "parse_series",
    "taker_fee",
]
