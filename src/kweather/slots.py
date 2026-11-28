"""Snapshot slots: the scheduled times a snapshot should cover, and whether one already has.

GitHub's scheduler starts cron jobs late and sometimes drops them, so the scan workflow fires
several backup triggers per slot. Each trigger asks `slot_to_fill`; only the first one that
finds its slot still open and without an ok run does the work, so backups add no duplicate data.
"""

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, time, timedelta

from kweather.timeutil import ensure_utc

# 12:20Z, 15:20Z and 23:20Z are the decision times; 19:20Z is the extra afternoon scan.
SLOT_TIMES: tuple[time, ...] = (time(12, 20), time(15, 20), time(19, 20), time(23, 20))

# A run counts for a slot if it starts this long after it at most (the forward test's limit).
SLOT_WINDOW = timedelta(hours=3)


def open_slot(now: datetime) -> datetime | None:
    """Latest slot that started at or before `now` and is still inside its window, if any."""
    now = ensure_utc(now)
    starts = [
        datetime.combine(now.date() + timedelta(days=shift), clock, tzinfo=UTC)
        for shift in (-1, 0)
        for clock in SLOT_TIMES
    ]
    current = [s for s in starts if s <= now < s + SLOT_WINDOW]
    return max(current) if current else None


def slot_filled(slot: datetime, runs: Iterable[Mapping[str, str]]) -> bool:
    """True if an ok snapshot run started inside the slot's window."""
    slot = ensure_utc(slot)
    for run in runs:
        if run.get("kind") != "snapshot" or run.get("status") != "ok":
            continue
        try:
            started = ensure_utc(datetime.fromisoformat(run.get("started_ts", "")))
        except ValueError:
            continue
        if slot <= started < slot + SLOT_WINDOW:
            return True
    return False


def slot_to_fill(now: datetime, runs: Iterable[Mapping[str, str]]) -> tuple[datetime | None, str]:
    """The open slot a run at `now` should fill, or None plus the reason to skip."""
    slot = open_slot(now)
    if slot is None:
        return None, f"no slot is open at {ensure_utc(now):%Y-%m-%dT%H:%MZ}"
    if slot_filled(slot, runs):
        return None, f"slot {slot:%Y-%m-%dT%H:%MZ} already has an ok run"
    return slot, f"filling slot {slot:%Y-%m-%dT%H:%MZ}"
