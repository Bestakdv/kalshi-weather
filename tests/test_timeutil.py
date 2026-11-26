from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfoNotFoundError

import pytest

from kweather.timeutil import (
    climate_date_for,
    climate_day_window,
    ensure_utc,
    standard_utc_offset,
)

NY = "America/New_York"
CHI = "America/Chicago"


def z(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def test_nyc_summer_window() -> None:
    assert climate_day_window(date(2026, 7, 15), NY) == (z(2026, 7, 15, 5), z(2026, 7, 16, 5))


def test_nyc_winter_window() -> None:
    assert climate_day_window(date(2026, 1, 15), NY) == (z(2026, 1, 15, 5), z(2026, 1, 16, 5))


@pytest.mark.parametrize("day", [date(2026, 3, 8), date(2026, 11, 1)])
@pytest.mark.parametrize(("tz", "start_hour"), [(NY, 5), (CHI, 6)])
def test_dst_switch_days_are_24h(day: date, tz: str, start_hour: int) -> None:
    start, end = climate_day_window(day, tz)
    assert end - start == timedelta(hours=24)
    assert start == datetime(day.year, day.month, day.day, start_hour, tzinfo=UTC)


@pytest.mark.parametrize("month", [1, 7])
def test_phoenix_and_la_standard_offsets(month: int) -> None:
    d = date(2026, month, 15)
    assert climate_day_window(d, "America/Phoenix")[0] == z(2026, month, 15, 7)
    assert climate_day_window(d, "America/Los_Angeles")[0] == z(2026, month, 15, 8)
    assert standard_utc_offset("America/Phoenix", 2026) == timedelta(hours=-7)
    assert standard_utc_offset("America/Los_Angeles", 2026) == timedelta(hours=-8)


def test_climate_date_before_start_belongs_to_previous_day() -> None:
    assert climate_date_for(z(2026, 7, 16, 4, 30), NY) == date(2026, 7, 15)


def test_climate_date_start_inclusive() -> None:
    assert climate_date_for(z(2026, 7, 16, 5), NY) == date(2026, 7, 16)


def test_climate_date_end_exclusive_last_minute() -> None:
    assert climate_date_for(z(2026, 7, 17, 4, 59), NY) == date(2026, 7, 16)


def test_climate_date_accepts_non_utc_aware() -> None:
    ny_dt = datetime.fromisoformat("2026-07-16T00:30:00-04:00")
    assert climate_date_for(ny_dt, NY) == date(2026, 7, 15)


def test_ensure_utc_converts() -> None:
    out = ensure_utc(datetime.fromisoformat("2026-07-16T00:30:00-04:00"))
    assert out == z(2026, 7, 16, 4, 30)
    assert out.utcoffset() == timedelta(0)


def test_ensure_utc_rejects_naive() -> None:
    with pytest.raises(ValueError, match="naive"):
        ensure_utc(datetime(2026, 7, 16))


def test_climate_date_for_rejects_naive() -> None:
    with pytest.raises(ValueError, match="naive"):
        climate_date_for(datetime(2026, 7, 16), NY)


def test_unknown_tz_raises() -> None:
    with pytest.raises((ZoneInfoNotFoundError, ValueError)):
        standard_utc_offset("Mars/Olympus", 2026)
    with pytest.raises((ZoneInfoNotFoundError, ValueError)):
        climate_day_window(date(2026, 7, 15), "Mars/Olympus")
