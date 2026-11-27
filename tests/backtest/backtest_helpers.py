from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from kweather.http import HttpClient
from kweather.kalshi_client.client import KalshiClient
from kweather.kalshi_client.models import Candle, Market, parse_candle, parse_market
from kweather.markets.stations import Station

FIXTURES = Path(__file__).parent / "fixtures"

NYC = Station(
    icao="KNYC",
    cli_code="CLINYC",
    name="New York City, Central Park",
    lat=40.78,
    lon=-73.97,
    elevation_m=40.0,
    tz="America/New_York",
)


def load_json(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def markets_from(name: str) -> list[Market]:
    return [parse_market(m) for m in load_json(name)["markets"]]


def candles_from(name: str) -> list[Candle]:
    return [parse_candle(c) for c in load_json(name)["candlesticks"]]


class RoutingHttp:
    """Stands in for HttpClient: picks a canned body by a substring of the URL + params."""

    def __init__(self, routes: Mapping[str, Any]) -> None:
        self.routes = dict(routes)
        self.calls: list[tuple[str, dict[str, str | int | float]]] = []

    def get_json(self, url: str, params: Mapping[str, str | int | float] | None = None) -> Any:
        p = dict(params or {})
        self.calls.append((url, p))
        key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted(p.items()))
        for needle, body in self.routes.items():
            if needle in key:
                return json.loads(json.dumps(body))
        raise AssertionError(f"no canned response for {key}")

    def as_client(self) -> HttpClient:
        return cast(HttpClient, self)


class FakeKalshi:
    """Stands in for KalshiClient with canned markets and candles."""

    def __init__(
        self,
        historical: list[Market] | None = None,
        live: list[Market] | None = None,
        candles: Mapping[str, list[Candle]] | None = None,
        fail_on: str | None = None,
    ) -> None:
        self.historical = historical or []
        self.live = live or []
        self.candles = dict(candles or {})
        self.fail_on = fail_on
        self.candle_calls: list[tuple[str, str, datetime, datetime]] = []
        self.list_calls: list[dict[str, Any]] = []

    def list_historical_markets(
        self, series_ticker: str, min_close_ts: datetime | None = None
    ) -> list[Market]:
        self.list_calls.append({"path": "historical", "series": series_ticker})
        return [
            m
            for m in self.historical
            if min_close_ts is None or (m.close_time is not None and m.close_time >= min_close_ts)
        ]

    def list_markets(
        self,
        series_ticker: str | None = None,
        status: str | None = None,
        event_ticker: str | None = None,
        min_close_ts: datetime | None = None,
    ) -> list[Market]:
        self.list_calls.append({"path": "live", "series": series_ticker, "status": status})
        return list(self.live)

    def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        close_time: datetime,
        start: datetime,
        end: datetime,
        period_interval: int,
    ) -> list[Candle]:
        assert period_interval == 60
        if ticker == self.fail_on:
            raise RuntimeError(f"boom for {ticker}")
        self.candle_calls.append((series_ticker, ticker, start, end))
        return list(self.candles.get(ticker, []))

    def as_client(self) -> KalshiClient:
        return cast(KalshiClient, self)
