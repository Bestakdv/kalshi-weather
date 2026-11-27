"""Read-only client for Kalshi's public market-data API (no authentication).

Self-contained: imports nothing from `kweather` outside this subpackage.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import requests

from .models import (
    Candle,
    HistoricalCutoff,
    Market,
    Orderbook,
    Series,
    parse_candle,
    parse_cutoff,
    parse_market,
    parse_orderbook,
    parse_series,
)

DEFAULT_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
DEFAULT_FALLBACK_URL = "https://api.elections.kalshi.com/trade-api/v2"

_MAX_RETRY_AFTER_S = 60.0
_MAX_PERIODS = 5000
_PERIODS = frozenset({1, 60, 1440})


class KalshiAPIError(Exception):
    """A request failed. `status` is None for timeouts/connection errors."""

    def __init__(self, url: str, status: int | None, snippet: str) -> None:
        self.url = url
        self.status = status
        self.snippet = snippet
        shown = "no response" if status is None else f"HTTP {status}"
        super().__init__(f"{url} -> {shown}: {snippet}")


class KalshiNotFound(KalshiAPIError):
    """HTTP 404."""


def _require_aware(value: datetime | None, name: str) -> None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError(f"{name} must be an aware datetime")


def _snippet(content: bytes) -> str:
    return content[:200].decode("utf-8", "replace")


class KalshiClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        fallback_base_url: str | None = None,
        *,
        min_delay_s: float = 0.25,
        timeout_s: float = 20.0,
        max_retries: int = 3,
        user_agent: str = "kalshi-weather",
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._fallback = fallback_base_url.rstrip("/") if fallback_base_url else None
        self._min_delay = min_delay_s
        self._timeout = timeout_s
        self._max_retries = max_retries
        self._headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self._session: Any = session if session is not None else requests.Session()
        self._sleep = sleep
        self._clock = clock
        self._last_request_end: float | None = None
        self._cutoff: HistoricalCutoff | None = None

    # ---------- transport ----------

    def _pace(self) -> None:
        if self._last_request_end is None:
            return
        wait = self._min_delay - (self._clock() - self._last_request_end)
        if wait > 0:
            self._sleep(wait)

    @staticmethod
    def _backoff(attempt: int, headers: Any) -> float:
        delay = float(2**attempt)
        raw = headers.get("Retry-After") if headers else None
        if raw is not None:
            with contextlib.suppress(ValueError):
                value = float(raw)
                if math.isfinite(value):
                    delay = max(0.0, value)
        return min(delay, _MAX_RETRY_AFTER_S)

    def _fetch(self, base: str, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET one base URL with retries on 429/5xx/timeouts/connection errors."""
        url = base + path
        for attempt in range(self._max_retries + 1):
            self._pace()
            status: int | None
            headers: Any = None
            try:
                resp = self._session.get(
                    url, params=params, headers=self._headers, timeout=self._timeout
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                status, content = None, str(exc).encode("utf-8")
            else:
                status, content, headers = resp.status_code, resp.content, resp.headers
            finally:
                self._last_request_end = self._clock()

            if status is not None and status < 400:
                return self._decode(url, status, content)
            if status == 404:
                raise KalshiNotFound(url, status, _snippet(content))
            retryable = status is None or status == 429 or status >= 500
            if not retryable:
                raise KalshiAPIError(url, status, _snippet(content))
            if attempt == self._max_retries:
                raise KalshiAPIError(url, status, _snippet(content))
            self._sleep(self._backoff(attempt, headers))
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _decode(url: str, status: int, content: bytes) -> dict[str, Any]:
        if not content or not content.strip():
            raise KalshiAPIError(url, status, "empty response body")
        try:
            # Decode bytes ourselves: header-based guessing can turn '°' into 'Â°'.
            data = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise KalshiAPIError(url, status, f"invalid JSON: {_snippet(content)}") from None
        if not isinstance(data, dict):
            raise KalshiAPIError(url, status, "JSON body is not an object")
        return data

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        try:
            return self._fetch(self._base, path, params)
        except KalshiAPIError as exc:
            server_side = exc.status is None or exc.status >= 500
            if self._fallback is None or not server_side:
                raise
        return self._fetch(self._fallback, path, params)

    # ---------- endpoints ----------

    def get_series(self, ticker: str) -> Series:
        return parse_series(self._get(f"/series/{ticker}")["series"])

    def list_series(self, category: str | None = None) -> list[Series]:
        params: dict[str, Any] = {}
        if category:
            params["category"] = category
        return [parse_series(s) for s in self._get("/series", params).get("series") or []]

    def list_markets(
        self,
        series_ticker: str | None = None,
        status: str | None = None,
        event_ticker: str | None = None,
        min_close_ts: datetime | None = None,
    ) -> list[Market]:
        _require_aware(min_close_ts, "min_close_ts")
        params: dict[str, Any] = {}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status:
            params["status"] = status
        if event_ticker:
            params["event_ticker"] = event_ticker
        if min_close_ts is not None:
            params["min_close_ts"] = int(min_close_ts.timestamp())
        return self._paginate_markets("/markets", params)

    def list_historical_markets(
        self, series_ticker: str, min_close_ts: datetime | None = None
    ) -> list[Market]:
        """Markets settled before the historical cutoff, newest first.

        The server ignores `min_close_ts` on this path, so it is applied here instead.
        """
        _require_aware(min_close_ts, "min_close_ts")
        markets = self._paginate_markets("/historical/markets", {"series_ticker": series_ticker})
        if min_close_ts is None:
            return markets
        return [m for m in markets if m.close_time is not None and m.close_time >= min_close_ts]

    def _paginate_markets(self, path: str, params: dict[str, Any]) -> list[Market]:
        params = {"limit": 1000, **params}
        out: dict[str, Market] = {}
        seen_cursors: set[str] = set()
        while True:
            page = self._get(path, params)
            for raw in page.get("markets") or []:
                m = parse_market(raw)
                out.setdefault(m.ticker, m)
            cursor = page.get("cursor")
            if not cursor or cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            params = {**params, "cursor": cursor}
        return list(out.values())

    def get_market(self, ticker: str) -> Market:
        try:
            data = self._get(f"/markets/{ticker}")
        except KalshiNotFound:
            data = self._get(f"/historical/markets/{ticker}")
        return parse_market(data["market"])

    def get_orderbook(self, ticker: str, depth: int = 0) -> Orderbook:
        params: dict[str, Any] = {"depth": depth} if depth else {}
        return parse_orderbook(ticker, self._get(f"/markets/{ticker}/orderbook", params))

    def get_historical_cutoff(self) -> HistoricalCutoff:
        if self._cutoff is None:
            self._cutoff = parse_cutoff(self._get("/historical/cutoff"))
        return self._cutoff

    def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        close_time: datetime,
        start: datetime,
        end: datetime,
        period_interval: int,
    ) -> list[Candle]:
        for name, value in (("close_time", close_time), ("start", start), ("end", end)):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be an aware datetime")
        if start >= end:
            raise ValueError("start must be before end")
        if period_interval not in _PERIODS:
            raise ValueError(f"period_interval must be one of {sorted(_PERIODS)}")
        if end - start > timedelta(minutes=period_interval) * _MAX_PERIODS:
            raise ValueError(f"window exceeds {_MAX_PERIODS} periods of {period_interval} min")

        params = {
            "start_ts": int(start.timestamp()),
            "end_ts": int(end.timestamp()),
            "period_interval": period_interval,
        }
        historical = f"/historical/markets/{ticker}/candlesticks"
        live = f"/series/{series_ticker}/markets/{ticker}/candlesticks"
        # Route by the cutoff. A market that closed just before the cutoff can settle just
        # after it and still be on the live path, so a 404 retries the other path once.
        if close_time < self.get_historical_cutoff().market_settled_ts:
            first, second = historical, live
        else:
            first, second = live, historical
        try:
            data = self._get(first, params)
        except KalshiNotFound:
            data = self._get(second, params)
        return [parse_candle(c) for c in data.get("candlesticks") or []]
