import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kweather.kalshi_client.models import Market, Series, parse_market, parse_series
from kweather.markets.rules import (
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

FIX = Path(__file__).parent / "fixtures"
D = Decimal


def rules_text(code: str = "CLINYC") -> str:
    return (
        f"If the maximum temperature recorded at New York ({code}) for Nov 27, 2026, "
        "is greater than 64° fahrenheit according to The Weather Company, "
        "then the market resolves to Yes."
    )


def mk(
    ticker: str = "KXHIGHNY-26NOV27-T64",
    *,
    strike_type: str = "greater",
    floor: str | None = "64",
    cap: str | None = None,
    subtitle: str = "65° or above",
    rules: str | None = None,
    secondary: str = "second",
    status: str = "active",
) -> Market:
    raw: dict[str, Any] = {
        "ticker": ticker,
        "event_ticker": ticker.rsplit("-", 1)[0],
        "status": status,
        "strike_type": strike_type,
        "floor_strike": floor,
        "cap_strike": cap,
        "yes_sub_title": subtitle,
        "rules_primary": rules if rules is not None else rules_text(),
        "rules_secondary": secondary,
    }
    return parse_market(raw)


# ---------- parse_cli_codes ----------


def test_parse_cli_codes_none() -> None:
    assert parse_cli_codes("no station mentioned here (KNYC)") == []


def test_parse_cli_codes_duplicate_collapses() -> None:
    assert parse_cli_codes("at (CLINYC) and again (CLINYC)") == ["CLINYC"]


def test_parse_cli_codes_two_codes_in_order() -> None:
    assert parse_cli_codes("(CLIMDW) then (CLINYC)") == ["CLIMDW", "CLINYC"]


def test_parse_cli_codes_from_real_text() -> None:
    assert parse_cli_codes(rules_text("CLIPHX")) == ["CLIPHX"]


# ---------- rules_hash ----------


def test_rules_hash_is_sha256_of_joined_rules() -> None:
    m = mk(rules="A", secondary="B")
    assert rules_hash(m) == hashlib.sha256(b"A\nB").hexdigest()


def test_rules_hash_changes_with_secondary() -> None:
    assert rules_hash(mk(secondary="x")) != rules_hash(mk(secondary="y"))


# ---------- bracket_bounds ----------


@pytest.mark.parametrize(
    ("stype", "floor", "cap", "expected"),
    [
        ("greater", D(64), None, Bracket(65, None)),
        ("less", None, D(57), Bracket(None, 56)),
        ("between", D(57), D(58), Bracket(57, 58)),
        ("between", D(51), D(52), Bracket(51, 52)),
        ("greater", D("64.00"), None, Bracket(65, None)),
    ],
)
def test_bracket_bounds(stype: str, floor: Any, cap: Any, expected: Bracket) -> None:
    assert bracket_bounds(stype, floor, cap) == expected


@pytest.mark.parametrize(
    ("stype", "floor", "cap"),
    [
        ("greater", None, None),
        ("greater", D("64.5"), None),
        ("less", None, None),
        ("less", None, D("57.5")),
        ("between", D(58), D(57)),
        ("between", D(57), None),
        ("between", None, D(58)),
        ("weird", D(1), D(2)),
    ],
)
def test_bracket_bounds_rejects(stype: str, floor: Any, cap: Any) -> None:
    with pytest.raises(ValueError):
        bracket_bounds(stype, floor, cap)


# ---------- parse_subtitle ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("65° or above", Bracket(65, None)),
        ("56° or below", Bracket(None, 56)),
        ("57° to 58°", Bracket(57, 58)),
        ("57 to 58", Bracket(57, 58)),
        ("  57°   to   58°  ", Bracket(57, 58)),
        ("65 or above", Bracket(65, None)),
    ],
)
def test_parse_subtitle(text: str, expected: Bracket) -> None:
    assert parse_subtitle(text) == expected


@pytest.mark.parametrize("text", ["", "garbage", "57° to", "above 65°", "58° to 57°"])
def test_parse_subtitle_garbage(text: str) -> None:
    with pytest.raises(ValueError):
        parse_subtitle(text)


# ---------- climate_date_from_event ----------


def test_climate_date_from_event() -> None:
    assert climate_date_from_event("KXHIGHTPHX-26NOV27") == date(2026, 11, 27)
    assert climate_date_from_event("KXHIGHNY-26NOV27") == date(2026, 11, 27)


@pytest.mark.parametrize("bad", ["KXHIGHNY-26FEB30", "nonsense", "KXHIGHNY-26XXX27", ""])
def test_climate_date_from_event_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        climate_date_from_event(bad)


# ---------- check_series ----------


def series_fixture(ticker: str) -> Series:
    doc = json.loads((FIX / "series_list.json").read_bytes().decode("utf-8"))
    return parse_series(next(s for s in doc["series"] if s["ticker"] == ticker))


def guard(s: Series, **over: Any) -> list[GuardIssue]:
    kw: dict[str, Any] = {
        "expected_fee_type": "quadratic",
        "expected_fee_multiplier": D(1),
        "expected_settlement_source": "The Weather Company",
    }
    kw.update(over)
    return check_series(s, **kw)


def test_check_series_all_match() -> None:
    assert guard(series_fixture("KXHIGHNY")) == []


def test_check_series_fee_type() -> None:
    issues = guard(series_fixture("KXHIGHNY"), expected_fee_type="quadratic_with_maker_fees")
    assert len(issues) == 1
    assert issues[0].series_ticker == "KXHIGHNY"
    assert issues[0].ticker is None
    assert "fee_type" in issues[0].reason


def test_check_series_multiplier() -> None:
    issues = guard(series_fixture("KXHIGHNY"), expected_fee_multiplier=D(2))
    assert len(issues) == 1
    assert "multiplier" in issues[0].reason


def test_check_series_settlement_source_houston() -> None:
    issues = guard(series_fixture("KXHIGHHOU"))
    assert len(issues) == 1
    assert "NWS Climatological Report Houston" in issues[0].reason


def test_check_series_reports_each_mismatch() -> None:
    issues = guard(
        series_fixture("KXHIGHHOU"),
        expected_fee_type="other",
        expected_fee_multiplier=D(2),
    )
    assert len(issues) == 3


# ---------- check_markets ----------


def test_check_markets_clean() -> None:
    ms = [
        mk("KXHIGHNY-26NOV27-T64"),
        mk(
            "KXHIGHNY-26NOV27-B57.5",
            strike_type="between",
            floor="57",
            cap="58",
            subtitle="57° to 58°",
        ),
        mk(
            "KXHIGHNY-26NOV27-T57",
            strike_type="less",
            floor=None,
            cap="57",
            subtitle="56° or below",
        ),
    ]
    assert check_markets("KXHIGHNY", ms, {}) == []


def test_check_markets_no_cli_code() -> None:
    issues = check_markets("KXHIGHNY", [mk(rules="no code at all")], {})
    assert len(issues) == 1
    assert issues[0].ticker == "KXHIGHNY-26NOV27-T64"
    assert "CLI" in issues[0].reason


def test_check_markets_two_codes_in_one_market() -> None:
    m = mk(rules="at (CLINYC) or (CLIMDW)")
    issues = check_markets("KXHIGHNY", [m], {})
    assert len(issues) == 1
    assert "CLINYC" in issues[0].reason and "CLIMDW" in issues[0].reason


def test_check_markets_codes_differ_across_series_markets() -> None:
    a = mk("KXHIGHNY-26NOV27-T64", rules=rules_text("CLINYC"))
    b = mk("KXHIGHNY-26NOV28-T64", rules=rules_text("CLIMDW"))
    issues = check_markets("KXHIGHNY", [a, b], {})
    assert len(issues) == 1
    assert issues[0].ticker is None
    assert "CLINYC" in issues[0].reason and "CLIMDW" in issues[0].reason


def test_check_markets_subtitle_mismatch() -> None:
    m = mk(subtitle="64° or above")
    issues = check_markets("KXHIGHNY", [m], {})
    assert len(issues) == 1
    assert issues[0].ticker == m.ticker
    assert "subtitle" in issues[0].reason


def test_check_markets_unparseable_subtitle() -> None:
    issues = check_markets("KXHIGHNY", [mk(subtitle="warm")], {})
    assert len(issues) == 1
    assert "subtitle" in issues[0].reason


def test_check_markets_bad_strikes() -> None:
    issues = check_markets("KXHIGHNY", [mk(strike_type="greater", floor=None)], {})
    assert len(issues) == 1
    assert "strike" in issues[0].reason


def test_check_markets_open_market_changed_hash() -> None:
    m = mk()
    issues = check_markets("KXHIGHNY", [m], {m.ticker: "0" * 64})
    assert len(issues) == 1
    assert issues[0].ticker == m.ticker
    assert "rules" in issues[0].reason


def test_check_markets_matching_hash_ok() -> None:
    m = mk()
    assert check_markets("KXHIGHNY", [m], {m.ticker: rules_hash(m)}) == []


def test_check_markets_finalized_market_changed_hash_ok() -> None:
    m = mk(status="finalized")
    assert check_markets("KXHIGHNY", [m], {m.ticker: "0" * 64}) == []


def test_check_markets_status_open_counts_as_open() -> None:
    m = mk(status="open")
    assert len(check_markets("KXHIGHNY", [m], {m.ticker: "0" * 64})) == 1


def test_check_markets_unseen_ticker_ok() -> None:
    m = mk()
    assert check_markets("KXHIGHNY", [m], {"OTHER": "0" * 64}) == []
