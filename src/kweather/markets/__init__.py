"""Market discovery, station mapping and the rules guard for daily-high series."""

from kweather.markets.discovery import DiscoveryResult, Exclusion, SelectedSeries, discover
from kweather.markets.rules import (
    CLI_CODE_RE,
    Bracket,
    GuardIssue,
    bracket_bounds,
    check_markets,
    check_series,
    climate_date_from_event,
    parse_cli_codes,
    parse_subtitle,
    rules_hash,
)
from kweather.markets.stations import Station, StationError, StationResolver, cli_to_icao

__all__ = [
    "CLI_CODE_RE",
    "Bracket",
    "DiscoveryResult",
    "Exclusion",
    "GuardIssue",
    "SelectedSeries",
    "Station",
    "StationError",
    "StationResolver",
    "bracket_bounds",
    "check_markets",
    "check_series",
    "cli_to_icao",
    "climate_date_from_event",
    "discover",
    "parse_cli_codes",
    "parse_subtitle",
    "rules_hash",
]
