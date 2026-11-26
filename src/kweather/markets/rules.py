"""Rules guard: station citation, bracket bounds, fee and settlement checks."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from kweather.kalshi_client.models import Market, Series

CLI_CODE_RE = re.compile(r"\((CLI[A-Z]{3})\)")

_OPEN_STATUSES = frozenset({"active", "open"})
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1
    )
}
_EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})$")
_SUB_ABOVE_RE = re.compile(r"^(-?\d+)\s*°?\s*or\s+above$", re.IGNORECASE)
_SUB_BELOW_RE = re.compile(r"^(-?\d+)\s*°?\s*or\s+below$", re.IGNORECASE)
_SUB_BETWEEN_RE = re.compile(r"^(-?\d+)\s*°?\s*to\s+(-?\d+)\s*°?$", re.IGNORECASE)


def parse_cli_codes(rules: str) -> list[str]:
    """Distinct CLI station codes cited in a rules text, in order of appearance."""
    return list(dict.fromkeys(CLI_CODE_RE.findall(rules)))


def rules_hash(market: Market) -> str:
    text = market.rules_primary + "\n" + market.rules_secondary
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Bracket:
    """Inclusive whole-degree Fahrenheit bounds; None marks an open tail."""

    lo: int | None
    hi: int | None


def _whole(value: Decimal | None, name: str) -> int:
    if value is None:
        raise ValueError(f"missing {name} strike")
    if value != value.to_integral_value():
        raise ValueError(f"{name} strike is not a whole number: {value}")
    return int(value)


def bracket_bounds(
    strike_type: str, floor_strike: Decimal | None, cap_strike: Decimal | None
) -> Bracket:
    if strike_type == "greater":
        return Bracket(_whole(floor_strike, "floor") + 1, None)
    if strike_type == "less":
        return Bracket(None, _whole(cap_strike, "cap") - 1)
    if strike_type == "between":
        lo = _whole(floor_strike, "floor")
        hi = _whole(cap_strike, "cap")
        if lo > hi:
            raise ValueError(f"floor strike {lo} is above cap strike {hi}")
        return Bracket(lo, hi)
    raise ValueError(f"unknown strike_type: {strike_type!r}")


def parse_subtitle(text: str) -> Bracket:
    s = text.strip()
    if m := _SUB_ABOVE_RE.match(s):
        return Bracket(int(m.group(1)), None)
    if m := _SUB_BELOW_RE.match(s):
        return Bracket(None, int(m.group(1)))
    if m := _SUB_BETWEEN_RE.match(s):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo > hi:
            raise ValueError(f"subtitle bounds out of order: {text!r}")
        return Bracket(lo, hi)
    raise ValueError(f"unrecognized subtitle: {text!r}")


def climate_date_from_event(event_ticker: str) -> date:
    """KXHIGHNY-26NOV27 -> 2026-11-27."""
    m = _EVENT_DATE_RE.search(event_ticker)
    if m is None or m.group(2) not in _MONTHS:
        raise ValueError(f"cannot read a date from event ticker {event_ticker!r}")
    try:
        return date(2000 + int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)))
    except ValueError:
        raise ValueError(f"invalid date in event ticker {event_ticker!r}") from None


@dataclass(frozen=True)
class GuardIssue:
    series_ticker: str
    ticker: str | None
    reason: str


def check_series(
    series: Series,
    *,
    expected_fee_type: str,
    expected_fee_multiplier: Decimal,
    expected_settlement_source: str,
) -> list[GuardIssue]:
    issues: list[GuardIssue] = []

    def add(reason: str) -> None:
        issues.append(GuardIssue(series.ticker, None, reason))

    if series.fee_type != expected_fee_type:
        add(f"fee_type is {series.fee_type!r}, expected {expected_fee_type!r}")
    if series.fee_multiplier != expected_fee_multiplier:
        add(f"fee multiplier is {series.fee_multiplier}, expected {expected_fee_multiplier}")
    names = series.settlement_source_names
    if not names or set(names) != {expected_settlement_source}:
        add(f"settlement sources are {list(names)}, expected only {expected_settlement_source!r}")
    return issues


def check_markets(
    series_ticker: str, markets: Sequence[Market], known_hashes: Mapping[str, str]
) -> list[GuardIssue]:
    issues: list[GuardIssue] = []
    series_codes: list[str] = []

    for m in markets:

        def add(reason: str, m: Market = m) -> None:
            issues.append(GuardIssue(series_ticker, m.ticker, reason))

        codes = parse_cli_codes(m.rules_primary)
        if not codes:
            add("rules cite no CLI station code")
        elif len(codes) > 1:
            add(f"rules cite more than one CLI station code: {codes}")
        else:
            series_codes.extend(codes)

        try:
            expected = bracket_bounds(m.strike_type, m.floor_strike, m.cap_strike)
        except ValueError as exc:
            add(f"unusable strikes: {exc}")
        else:
            try:
                shown = parse_subtitle(m.yes_sub_title)
            except ValueError as exc:
                add(f"unusable subtitle: {exc}")
            else:
                if shown != expected:
                    add(
                        f"subtitle {m.yes_sub_title!r} disagrees with strikes "
                        f"(subtitle {shown}, strikes {expected})"
                    )

        known = known_hashes.get(m.ticker)
        if m.status in _OPEN_STATUSES and known is not None and rules_hash(m) != known:
            add("rules text changed since first seen")

    distinct = list(dict.fromkeys(series_codes))
    if len(distinct) > 1:
        issues.append(
            GuardIssue(series_ticker, None, f"markets cite different CLI station codes: {distinct}")
        )
    return issues
