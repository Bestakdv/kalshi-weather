"""Pure METAR remark parsers. Temperatures are degrees Celsius; None when absent or malformed."""

from __future__ import annotations

import re

_RMK = " RMK "
_T_GROUP = re.compile(r"(?:^|\s)T([01])(\d{3})([01])(\d{3})(?=\s|$)")
_SIX_HOUR_MAX = re.compile(r"(?:^|\s)1([01])(\d{3})(?=\s|$)")
_DAY_EXTREMES = re.compile(r"(?:^|\s)4([01])(\d{3})([01])(\d{3})(?=\s|$)")


def remarks(raw: str) -> str:
    """Text after the first ' RMK ' marker, or '' when the report has none."""
    _, sep, rest = raw.partition(_RMK)
    return rest.strip() if sep else ""


def _signed_tenths(sign: str, digits: str) -> float:
    value = int(digits) / 10
    return -value if sign == "1" else value


def parse_t_group(raw: str) -> float | None:
    """Temperature from the remarks T-group (`T00221061` -> 2.2)."""
    match = _T_GROUP.search(remarks(raw))
    if match is None:
        return None
    return _signed_tenths(match.group(1), match.group(2))


def parse_six_hour_max(raw: str) -> float | None:
    """Six-hour maximum from the remarks `1snTTT` group (`10056` -> 5.6, `11056` -> -5.6)."""
    match = _SIX_HOUR_MAX.search(remarks(raw))
    if match is None:
        return None
    return _signed_tenths(match.group(1), match.group(2))


def parse_24h_max(raw: str) -> float | None:
    """Maximum part of the remarks 24-hour `4snTTTsnTTT` group."""
    match = _DAY_EXTREMES.search(remarks(raw))
    if match is None:
        return None
    return _signed_tenths(match.group(1), match.group(2))


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32
