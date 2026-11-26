"""Find the daily-high series worth trading: one per city, official station resolved."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from kweather.kalshi_client.client import KalshiAPIError, KalshiClient
from kweather.kalshi_client.models import Series
from kweather.markets.rules import parse_cli_codes
from kweather.markets.stations import Station, StationError, StationResolver

_LOOKBACK = timedelta(days=7)


@dataclass(frozen=True)
class SelectedSeries:
    series: Series
    cli_code: str
    station: Station
    volume_7d: Decimal


@dataclass(frozen=True)
class Exclusion:
    series_ticker: str
    reason: str


@dataclass(frozen=True)
class DiscoveryResult:
    selected: tuple[SelectedSeries, ...]
    excluded: tuple[Exclusion, ...]


def discover(
    client: KalshiClient,
    resolver: StationResolver,
    *,
    series_regex: str,
    max_cities: int,
    now: datetime,
    category: str = "Climate and Weather",
) -> DiscoveryResult:
    if max_cities < 1:
        raise ValueError("max_cities must be at least 1")
    pattern = re.compile(series_regex)
    excluded: list[Exclusion] = []
    candidates: list[SelectedSeries] = []

    for series in client.list_series(category):
        if not pattern.search(series.ticker):
            continue
        if series.frequency != "daily":
            excluded.append(
                Exclusion(series.ticker, f"frequency is {series.frequency!r}, not 'daily'")
            )
            continue
        try:
            markets = client.list_markets(series_ticker=series.ticker, min_close_ts=now - _LOOKBACK)
        except KalshiAPIError as exc:
            excluded.append(Exclusion(series.ticker, f"market lookup failed: {exc}"))
            continue
        if not markets:
            excluded.append(Exclusion(series.ticker, "no markets in the last 7 days"))
            continue
        codes = list(dict.fromkeys(c for m in markets for c in parse_cli_codes(m.rules_primary)))
        if len(codes) != 1:
            found = codes if codes else "none"
            excluded.append(
                Exclusion(series.ticker, f"expected exactly one CLI station code, found {found}")
            )
            continue
        try:
            station = resolver.resolve(codes[0])
        except StationError as exc:
            excluded.append(Exclusion(series.ticker, str(exc)))
            continue
        volume = sum((m.volume or Decimal(0) for m in markets), Decimal(0))
        candidates.append(SelectedSeries(series, codes[0], station, volume))

    best: dict[str, SelectedSeries] = {}
    for cand in sorted(candidates, key=lambda c: (-c.volume_7d, c.series.ticker)):
        winner = best.get(cand.cli_code)
        if winner is None:
            best[cand.cli_code] = cand
        else:
            excluded.append(
                Exclusion(
                    cand.series.ticker,
                    f"same station {cand.cli_code} as {winner.series.ticker}, "
                    "which has higher volume",
                )
            )

    ranked = sorted(best.values(), key=lambda c: (-c.volume_7d, c.series.ticker))
    for cand in ranked[max_cities:]:
        excluded.append(Exclusion(cand.series.ticker, f"below the top {max_cities} by volume"))
    return DiscoveryResult(tuple(ranked[:max_cities]), tuple(excluded))
