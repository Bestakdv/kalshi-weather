import re
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from kweather import __main__ as cli
from kweather.__main__ import main
from kweather.model.features import Decision, decision_time
from kweather.scan import RunSummary
from kweather.slots import SLOT_TIMES, SLOT_WINDOW, open_slot, slot_filled, slot_to_fill
from kweather.store import Store

ROOT = Path(__file__).resolve().parents[1]


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def _run(started: str, status: str = "ok", kind: str = "snapshot") -> dict[str, str]:
    return {"run_id": f"r-{started}", "started_ts": started, "kind": kind, "status": status}


@pytest.mark.parametrize(
    ("now", "slot"),
    [
        ("2026-11-28T12:20:00", "2026-11-28T12:20:00"),
        ("2026-11-28T14:05:00", "2026-11-28T12:20:00"),
        ("2026-11-28T15:19:59", "2026-11-28T12:20:00"),
        ("2026-11-28T15:20:00", "2026-11-28T15:20:00"),
        ("2026-11-28T18:19:59", "2026-11-28T15:20:00"),
        ("2026-11-28T21:00:00", "2026-11-28T19:20:00"),
        ("2026-11-28T23:20:00", "2026-11-28T23:20:00"),
        ("2026-11-29T00:47:00", "2026-11-28T23:20:00"),
        ("2026-11-29T02:19:59", "2026-11-28T23:20:00"),
    ],
)
def test_open_slot_is_the_latest_slot_inside_its_window(now: str, slot: str) -> None:
    assert open_slot(_utc(now)) == _utc(slot)


@pytest.mark.parametrize(
    "now",
    ["2026-11-28T12:19:59", "2026-11-28T02:20:00", "2026-11-28T05:00:00", "2026-11-28T18:20:00"],
)
def test_open_slot_is_none_between_windows(now: str) -> None:
    assert open_slot(_utc(now)) is None


def test_open_slot_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError):
        open_slot(datetime(2026, 11, 28, 12, 30))


def test_every_decision_time_is_a_slot() -> None:
    for dec in Decision:
        assert decision_time(dec, date(2026, 11, 28)).time() in SLOT_TIMES


def test_ok_snapshot_inside_the_window_fills_the_slot() -> None:
    slot = _utc("2026-11-28T12:20:00")
    assert slot_filled(slot, [_run("2026-11-28T12:20:00Z")])
    assert slot_filled(slot, [_run("2026-11-28T15:19:59Z")])


@pytest.mark.parametrize(
    "run",
    [
        _run("2026-11-28T12:30:00Z", status="partial"),
        _run("2026-11-28T12:30:00Z", status="failed"),
        _run("2026-11-28T12:30:00Z", kind="backfill"),
        _run("2026-11-28T12:19:59Z"),
        _run("2026-11-28T15:20:00Z"),
        _run("not-a-time"),
    ],
)
def test_runs_that_do_not_fill_the_slot(run: dict[str, str]) -> None:
    assert not slot_filled(_utc("2026-11-28T12:20:00"), [run])


def test_slot_to_fill_skips_a_filled_slot_and_fills_an_empty_one() -> None:
    runs = [_run("2026-11-28T12:22:10Z")]
    slot, reason = slot_to_fill(_utc("2026-11-28T12:47:00"), runs)
    assert slot is None
    assert "already has an ok run" in reason
    slot, reason = slot_to_fill(_utc("2026-11-28T15:47:00"), runs)
    assert slot == _utc("2026-11-28T15:20:00")
    assert "filling slot 2026-11-28T15:20Z" in reason


def test_slot_to_fill_retries_after_a_partial_run() -> None:
    runs = [_run("2026-11-28T12:21:00Z", status="partial")]
    slot, _ = slot_to_fill(_utc("2026-11-28T12:47:00"), runs)
    assert slot == _utc("2026-11-28T12:20:00")


def test_slot_to_fill_skips_outside_every_window() -> None:
    slot, reason = slot_to_fill(_utc("2026-11-28T04:45:00"), [])
    assert slot is None
    assert "no slot is open" in reason


# ---------- the workflow schedule ----------


def _cron_triggers() -> list[tuple[int, int]]:
    """(hour, minute) of every scheduled trigger in scan.yml; only plain lists are supported."""
    text = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    triggers: list[tuple[int, int]] = []
    for minutes, hours in re.findall(r'cron:\s*"([\d,]+) ([\d,]+) \* \* \*"', text):
        triggers += [(int(h), int(m)) for h in hours.split(",") for m in minutes.split(",")]
    return triggers


def test_every_cron_trigger_lands_inside_a_slot_window() -> None:
    triggers = _cron_triggers()
    assert triggers
    day = date(2026, 11, 28)
    per_slot: Counter[datetime] = Counter()
    for hour, minute in triggers:
        when = datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
        slot = open_slot(when)
        assert slot is not None, f"trigger {hour:02d}:{minute:02d} is outside every slot"
        assert when - slot <= SLOT_WINDOW / 2, "backups should leave time for their own delay"
        per_slot[slot.replace(year=2000, month=1, day=1)] += 1
    assert sorted(t.time() for t in per_slot) == sorted(SLOT_TIMES)
    assert all(n >= 3 for n in per_slot.values()), per_slot


def test_primary_trigger_is_at_each_slot_time() -> None:
    triggers = set(_cron_triggers())
    for clock in SLOT_TIMES:
        assert (clock.hour, clock.minute) in triggers


def test_outside_trigger_can_ask_for_a_slot_only_run() -> None:
    text = (ROOT / ".github" / "workflows" / "scan.yml").read_text(encoding="utf-8")
    assert re.search(r"workflow_dispatch:\s+inputs:\s+slot_only:", text)
    flag = re.search(r"SLOT_FLAG: \$\{\{ (.+) \}\}", text)
    assert flag is not None
    assert flag.group(1) == (
        "(github.event_name == 'schedule' || inputs.slot_only) && '--once-per-slot' || ''"
    )


# ---------- the CLI flag ----------


def _fake_snapshot(monkeypatch: pytest.MonkeyPatch, now: datetime) -> list[datetime]:
    calls: list[datetime] = []

    def fake_run(config: Any, store: Any, clients: Any, **kwargs: Any) -> RunSummary:
        calls.append(kwargs["now"])
        return RunSummary("rid-1", "ok", 4, ())

    monkeypatch.setattr(cli, "run_snapshot", fake_run)
    monkeypatch.setattr(cli, "_utcnow", lambda: now)
    return calls


def _argv(data_dir: Path, *extra: str) -> list[str]:
    config = ROOT / "config.toml"
    return ["snapshot", "--data-dir", str(data_dir), "--config", str(config), *extra]


def test_once_per_slot_skips_a_filled_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Store(tmp_path).append("runs", [_run("2026-11-28T12:21:00Z")])
    calls = _fake_snapshot(monkeypatch, _utc("2026-11-28T12:47:00"))
    assert main(_argv(tmp_path, "--once-per-slot")) == 0
    assert calls == []
    assert (
        "snapshot skipped: slot 2026-11-28T12:20Z already has an ok run" in capsys.readouterr().out
    )


def test_once_per_slot_runs_when_the_slot_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Store(tmp_path).append("runs", [_run("2026-11-28T12:21:00Z", status="partial")])
    now = _utc("2026-11-28T12:47:00")
    calls = _fake_snapshot(monkeypatch, now)
    assert main(_argv(tmp_path, "--once-per-slot")) == 0
    assert calls == [now]
    assert "filling slot 2026-11-28T12:20Z" in capsys.readouterr().out


def test_without_the_flag_a_filled_slot_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Store(tmp_path).append("runs", [_run("2026-11-28T12:21:00Z")])
    calls = _fake_snapshot(monkeypatch, _utc("2026-11-28T12:47:00"))
    assert main(_argv(tmp_path)) == 0
    assert len(calls) == 1
