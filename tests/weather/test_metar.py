from __future__ import annotations

import pytest

from kweather.weather.metar import (
    c_to_f,
    parse_24h_max,
    parse_six_hour_max,
    parse_t_group,
    remarks,
)

BASE = "KNYC 251451Z AUTO 05008G16KT 10SM CLR 04/M04 A3075"


def test_remarks_returns_text_after_rmk() -> None:
    assert remarks(f"{BASE} RMK AO2 SLP406 T00441039") == "AO2 SLP406 T00441039"


def test_remarks_empty_without_rmk() -> None:
    assert remarks(BASE) == ""


def test_t_group_positive() -> None:
    assert parse_t_group(f"{BASE} RMK AO2 SLP404 T00221061 $") == 2.2


def test_t_group_negative() -> None:
    assert parse_t_group(f"{BASE} RMK AO2 T10061017") == -0.6


def test_t_group_none_without_rmk() -> None:
    assert parse_t_group(BASE + " T00221061") is None


def test_t_group_none_when_remarks_lack_it() -> None:
    assert parse_t_group(f"{BASE} RMK AO2 SLP406 51015") is None


def test_t_group_with_missing_values_is_ignored() -> None:
    assert parse_t_group(f"{BASE} RMK AO2 T0022////") is None
    assert parse_t_group(f"{BASE} RMK AO2 TM022M061") is None


@pytest.mark.parametrize(
    ("token", "expected"),
    [("11056", -5.6), ("10056", 5.6), ("10142", 14.2), ("11023", -2.3), ("10000", 0.0)],
)
def test_six_hour_max(token: str, expected: float) -> None:
    assert parse_six_hour_max(f"{BASE} RMK AO2 SLP406 {token} T00441039") == expected


def test_six_hour_max_ignores_other_remark_tokens() -> None:
    raw = f"{BASE} RMK AO2 SLP406 T00441039 51015 60012 70010 P0001 4/012"
    assert parse_six_hour_max(raw) is None


def test_six_hour_max_ignores_digits_inside_longer_tokens() -> None:
    assert parse_six_hour_max(f"{BASE} RMK AO2 SLP110 T11001100 401001015") is None


def test_six_hour_max_rejects_bad_sign_digit() -> None:
    assert parse_six_hour_max(f"{BASE} RMK AO2 12345") is None


def test_six_hour_max_none_without_rmk() -> None:
    assert parse_six_hour_max(f"{BASE} 11056") is None


def test_six_hour_max_missing_value_is_ignored() -> None:
    assert parse_six_hour_max(f"{BASE} RMK AO2 1////") is None


def test_24h_max_takes_max_part() -> None:
    assert parse_24h_max(f"{BASE} RMK AO2 401001015") == 10.0


def test_24h_max_negative_max_part() -> None:
    assert parse_24h_max(f"{BASE} RMK AO2 410231100") == -2.3


def test_24h_max_with_negative_min_part() -> None:
    assert parse_24h_max(f"{BASE} RMK AO2 400501023") == 5.0


def test_24h_max_none_when_absent() -> None:
    assert parse_24h_max(f"{BASE} RMK AO2 SLP406 11056") is None


def test_24h_max_missing_value_is_ignored() -> None:
    assert parse_24h_max(f"{BASE} RMK AO2 4////////") is None


@pytest.mark.parametrize("raw", ["", " RMK ", "RMK", "garbage T", "KNYC RMK T1", "RMK T00221"])
def test_parsers_never_raise_on_malformed_input(raw: str) -> None:
    assert parse_t_group(raw) is None
    assert parse_six_hour_max(raw) is None
    assert parse_24h_max(raw) is None


def test_c_to_f_known_points() -> None:
    assert c_to_f(0) == 32.0
    assert c_to_f(-40) == -40.0
    assert c_to_f(100) == 212.0
