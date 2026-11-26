from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from kweather.kalshi_client.client import KalshiAPIError
from kweather.kalshi_client.models import Market, Series, parse_market
from kweather.markets.discovery import discover
from kweather.markets.stations import Station, StationError

NOW = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
REGEX = r"^KXHIGH[A-Z]+$"


def series(ticker: str, frequency: str = "daily") -> Series:
    return Series(
        ticker=ticker,
        title=ticker,
        category="Climate and Weather",
        frequency=frequency,
        fee_type="quadratic",
        fee_multiplier=Decimal(1),
        settlement_source_names=("The Weather Company",),
    )


def market(ticker: str, code: str | None, volume: str) -> Market:
    rules = f"max temperature at somewhere ({code}) is above 60" if code else "no code"
    return parse_market(
        {
            "ticker": ticker,
            "event_ticker": ticker.rsplit("-", 1)[0],
            "status": "active",
            "rules_primary": rules,
            "volume_fp": volume,
        }
    )


class FakeClient:
    def __init__(self, all_series: list[Series], markets: dict[str, list[Market]]) -> None:
        self.all_series = all_series
        self.markets = markets
        self.series_categories: list[Any] = []
        self.market_calls: list[dict[str, Any]] = []

    def list_series(self, category: str | None = None) -> list[Series]:
        self.series_categories.append(category)
        return self.all_series

    def list_markets(self, series_ticker: str | None = None, **kw: Any) -> list[Market]:
        self.market_calls.append({"series_ticker": series_ticker, **kw})
        return self.markets.get(series_ticker or "", [])


class FakeResolver:
    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()

    def resolve(self, cli_code: str) -> Station:
        if cli_code in self.failing:
            raise StationError(f"{cli_code}: station lookup failed")
        return Station(
            "K" + cli_code[3:], cli_code, cli_code, 40.0, -70.0, 10.0, "America/New_York"
        )


def run(client: FakeClient, resolver: FakeResolver | None = None, max_cities: int = 5) -> Any:
    return discover(
        client,  # type: ignore[arg-type]
        resolver or FakeResolver(),  # type: ignore[arg-type]
        series_regex=REGEX,
        max_cities=max_cities,
        now=NOW,
    )


def city(ticker: str, code: str, volume: str) -> tuple[Series, list[Market]]:
    return series(ticker), [market(f"{ticker}-26NOV27-T60", code, volume)]


def build(*cities: tuple[Series, list[Market]], extra: list[Series] | None = None) -> FakeClient:
    return FakeClient(
        [s for s, _ in cities] + (extra or []),
        {s.ticker: ms for s, ms in cities},
    )


def excluded(result: Any) -> dict[str, str]:
    return {e.series_ticker: e.reason for e in result.excluded}


def test_selects_valid_city_with_station_and_volume() -> None:
    s = series("KXHIGHNY")
    ms = [
        market("KXHIGHNY-26NOV27-T60", "CLINYC", "10.5"),
        market("KXHIGHNY-26NOV27-T61", "CLINYC", "4"),
    ]
    result = run(FakeClient([s], {"KXHIGHNY": ms}))
    assert len(result.selected) == 1
    sel = result.selected[0]
    assert sel.series == s
    assert sel.cli_code == "CLINYC"
    assert sel.station.icao == "KNYC"
    assert sel.volume_7d == Decimal("14.5")
    assert result.excluded == ()


def test_uses_category_and_min_close_ts_seven_days_back() -> None:
    client = build(city("KXHIGHNY", "CLINYC", "1"))
    run(client)
    assert client.series_categories == ["Climate and Weather"]
    assert client.market_calls[0]["min_close_ts"] == NOW - timedelta(days=7)
    assert client.market_calls[0]["series_ticker"] == "KXHIGHNY"


def test_non_matching_series_ignored_silently() -> None:
    other = series("KXRAINNYC")
    client = build(city("KXHIGHNY", "CLINYC", "1"), extra=[other])
    result = run(client)
    assert "KXRAINNYC" not in excluded(result)
    assert [c["series_ticker"] for c in client.market_calls] == ["KXHIGHNY"]


def test_hourly_series_excluded() -> None:
    client = build(city("KXHIGHNY", "CLINYC", "1"), extra=[series("KXHIGHNYD", "hourly")])
    result = run(client)
    assert [x.series.ticker for x in result.selected] == ["KXHIGHNY"]
    assert "hourly" in excluded(result)["KXHIGHNYD"]


def test_series_without_recent_markets_excluded() -> None:
    client = build(city("KXHIGHNY", "CLINYC", "1"), extra=[series("KXHIGHTLON")])
    result = run(client)
    assert "no markets in the last 7 days" in excluded(result)["KXHIGHTLON"]


def test_markets_citing_two_codes_excluded() -> None:
    s = series("KXHIGHCHI")
    ms = [
        market("KXHIGHCHI-26NOV27-T60", "CLIMDW", "5"),
        market("KXHIGHCHI-26NOV27-T61", "CLIORD", "5"),
    ]
    result = run(FakeClient([s], {"KXHIGHCHI": ms}))
    assert result.selected == ()
    reason = excluded(result)["KXHIGHCHI"]
    assert "CLIMDW" in reason and "CLIORD" in reason


def test_markets_citing_no_code_excluded() -> None:
    s = series("KXHIGHX")
    result = run(FakeClient([s], {"KXHIGHX": [market("KXHIGHX-26NOV27-T60", None, "5")]}))
    assert result.selected == ()
    assert "KXHIGHX" in excluded(result)


def test_duplicate_city_keeps_higher_volume() -> None:
    client = build(city("KXHIGHHOU", "CLIHOU", "10"), city("KXHIGHOU", "CLIHOU", "50"))
    result = run(client)
    assert [x.series.ticker for x in result.selected] == ["KXHIGHOU"]
    assert "KXHIGHOU" in excluded(result)["KXHIGHHOU"]


def test_station_failure_excluded_with_message() -> None:
    client = build(city("KXHIGHNY", "CLINYC", "1"), city("KXHIGHBAD", "CLIBAD", "9"))
    result = run(client, FakeResolver(failing={"CLIBAD"}))
    assert [x.series.ticker for x in result.selected] == ["KXHIGHNY"]
    assert "station lookup failed" in excluded(result)["KXHIGHBAD"]


def test_top_n_by_volume_rest_excluded() -> None:
    cities = [
        city(f"KXHIGHA{c}", f"CLI{c}XX", str(v))
        for c, v in zip("ABCDEFG", range(10, 80, 10), strict=True)
    ]
    result = run(build(*cities), max_cities=5)
    assert [x.series.ticker for x in result.selected] == [
        "KXHIGHAG",
        "KXHIGHAF",
        "KXHIGHAE",
        "KXHIGHAD",
        "KXHIGHAC",
    ]
    assert set(excluded(result)) == {"KXHIGHAB", "KXHIGHAA"}
    assert all("below the top 5 by volume" in r for r in excluded(result).values())


def test_fewer_cities_than_max() -> None:
    cities = [city(f"KXHIGHA{c}", f"CLI{c}XX", "5") for c in "ABC"]
    result = run(build(*cities), max_cities=5)
    assert len(result.selected) == 3
    assert result.excluded == ()


def test_volume_ties_broken_by_ticker() -> None:
    cities = [city("KXHIGHZZ", "CLIZZZ", "5"), city("KXHIGHAA", "CLIAAA", "5")]
    result = run(build(*cities), max_cities=1)
    assert [x.series.ticker for x in result.selected] == ["KXHIGHAA"]
    assert "KXHIGHZZ" in excluded(result)


def test_missing_volume_counts_as_zero() -> None:
    s = series("KXHIGHNY")
    m = parse_market(
        {"ticker": "KXHIGHNY-26NOV27-T60", "rules_primary": "at (CLINYC) now", "status": "active"}
    )
    result = run(FakeClient([s], {"KXHIGHNY": [m]}))
    assert result.selected[0].volume_7d == Decimal(0)


def test_every_regex_match_is_selected_or_excluded() -> None:
    client = build(
        city("KXHIGHNY", "CLINYC", "1"),
        city("KXHIGHHOU", "CLIHOU", "2"),
        city("KXHIGHOU", "CLIHOU", "3"),
        extra=[series("KXHIGHNYD", "hourly"), series("KXHIGHTLON")],
    )
    result = run(client, max_cities=1)
    accounted = {x.series.ticker for x in result.selected} | set(excluded(result))
    assert accounted == {"KXHIGHNY", "KXHIGHHOU", "KXHIGHOU", "KXHIGHNYD", "KXHIGHTLON"}


def test_market_lookup_failure_skips_only_that_series() -> None:
    class FailingClient(FakeClient):
        def list_markets(self, series_ticker: str | None = None, **kw: Any) -> list[Market]:
            if series_ticker == "KXHIGHCHI":
                raise KalshiAPIError("https://x.test/markets", 503, "unavailable")
            return super().list_markets(series_ticker, **kw)

    ny, chi = city("KXHIGHNY", "CLINYC", "100"), city("KXHIGHCHI", "CLIMDW", "200")
    client = FailingClient([ny[0], chi[0]], {"KXHIGHNY": ny[1], "KXHIGHCHI": chi[1]})
    result = run(client)
    assert [s.series.ticker for s in result.selected] == ["KXHIGHNY"]
    assert "market lookup failed" in excluded(result)["KXHIGHCHI"]


def test_invalid_max_cities_rejected() -> None:
    with pytest.raises(ValueError):
        run(build(), max_cities=0)
