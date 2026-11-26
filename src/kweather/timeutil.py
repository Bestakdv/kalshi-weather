"""Climate-day helpers. A climate day runs midnight to midnight local *standard* time."""

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo


def ensure_utc(dt: datetime) -> datetime:
    """Convert an aware datetime to UTC; reject naive ones."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("naive datetime is not allowed; pass a timezone-aware datetime")
    return dt.astimezone(UTC)


def standard_utc_offset(tz: str, year: int) -> timedelta:
    """Standard-time (non-DST) UTC offset of an IANA zone, read from mid-January."""
    offset = ZoneInfo(tz).utcoffset(datetime(year, 1, 15))
    if offset is None:
        raise ValueError(f"no UTC offset for timezone {tz!r}")
    return offset


def climate_day_window(climate_date: date, tz: str) -> tuple[datetime, datetime]:
    """UTC-aware [D 00:00 LST, D+1 00:00 LST), always exactly 24 h."""
    offset = standard_utc_offset(tz, climate_date.year)
    start = datetime.combine(climate_date, time(0), tzinfo=UTC) - offset
    return start, start + timedelta(hours=24)


def climate_date_for(ts: datetime, tz: str) -> date:
    """Climate date that an aware instant belongs to."""
    utc = ensure_utc(ts)
    offset = standard_utc_offset(tz, utc.year)
    return (utc + offset).date()
