import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import kweather
from kweather import __main__ as cli
from kweather.__main__ import main
from kweather.backtest.dataset import BackfillSummary, Target
from kweather.markets.stations import Station
from kweather.scan import RunSummary


def test_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_no_subcommand_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("cmd", ["scan", "fit", "report", "fill", "settle"])
def test_subcommands_not_implemented(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([cmd]) == 1
    assert f"kweather {cmd}: not implemented yet" in capsys.readouterr().err


def test_forward_without_snapshots_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["forward", "--snapshots", str(tmp_path), "--data-dir", str(tmp_path)]) == 2
    assert "no snapshots found" in capsys.readouterr().err


def test_backtest_without_backfill_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["backtest", "--data-dir", str(tmp_path)]) == 2
    assert "no backfill found" in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert kweather.__version__ in capsys.readouterr().out


def test_version_matches_metadata() -> None:
    assert kweather.__version__ == "0.1.0"


def test_module_entry_point() -> None:
    r = subprocess.run(
        [sys.executable, "-m", "kweather", "--help"], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0
    assert "kweather" in r.stdout


def test_snapshot_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["snapshot", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--data-dir" in out
    assert "--dry-run" in out


def test_snapshot_requires_data_dir() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["snapshot"])
    assert exc.value.code == 2


@pytest.mark.parametrize(("status", "code"), [("ok", 0), ("partial", 0), ("failed", 1)])
def test_snapshot_exit_code_follows_status(
    status: str,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(config: Any, store: Any, clients: Any, **kwargs: Any) -> RunSummary:
        seen.update(kwargs)
        seen["topic"] = config.ntfy_topic
        return RunSummary("rid-1", status, 4, ("KXHIGHNY: boom",))

    monkeypatch.setattr(cli, "run_snapshot", fake_run)
    monkeypatch.setenv("NTFY_TOPIC", "super-secret-topic")
    config = Path(__file__).resolve().parents[1] / "config.toml"
    argv = ["snapshot", "--data-dir", str(tmp_path), "--config", str(config), "--dry-run"]
    assert main(argv) == code
    out = capsys.readouterr()
    assert f"status={status}" in out.out
    assert "rid-1" in out.out
    assert "super-secret-topic" not in out.out + out.err
    assert seen["dry_run"] is True
    assert seen["topic"] == "super-secret-topic"


def test_snapshot_bad_config_exits_2_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.toml"
    code = main(["snapshot", "--data-dir", str(tmp_path), "--config", str(missing)])
    assert code == 2
    assert "file not found" in capsys.readouterr().err


CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
NYC = Station("KNYC", "CLINYC", "Central Park", 40.78, -73.97, 40.0, "America/New_York")


def _fake_backfill(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_targets(kalshi: Any, resolver: Any, series: Any, kc: Any, now: Any) -> list[Target]:
        seen["series"] = series
        return [Target("KXHIGHNY", NYC)]

    def fake_run(targets: Any, sources: Any, options: Any, **kw: Any) -> BackfillSummary:
        seen["options"] = options
        seen["sources"] = sources
        return BackfillSummary([], {"all": (0, 0), "nws": (0, 0), "twc": (0, 0)}, {}, 0)

    monkeypatch.setattr(cli, "resolve_targets", fake_targets)
    monkeypatch.setattr(cli, "run_backfill", fake_run)
    return seen


def test_backfill_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _fake_backfill(monkeypatch)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert main(["backfill", "--config", str(CONFIG)]) == 0
    opts = seen["options"]
    assert opts.data_dir == tmp_path / ".kweather" / "data"
    assert opts.end == datetime.now(UTC).date() - timedelta(days=1)
    assert opts.cli_start == date(2010, 1, 1)
    assert opts.training_start == date(2024, 1, 1)
    assert opts.markets_start == date(2025, 1, 1)
    assert opts.models == ("gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless")
    assert opts.skip_candles is False
    assert opts.limit_markets is None
    assert seen["series"] is None
    assert "backfill summary" in capsys.readouterr().out


def test_backfill_options_are_passed_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_backfill(monkeypatch)
    argv = [
        "backfill",
        "--config",
        str(CONFIG),
        "--data-dir",
        str(tmp_path / "d"),
        "--cache-dir",
        str(tmp_path / "c"),
        "--series",
        "KXHIGHNY, KXHIGHCHI",
        "--markets-start",
        "2026-10-01",
        "--cli-start",
        "2020-01-01",
        "--end",
        "2026-11-01",
        "--skip-candles",
        "--limit-markets",
        "30",
    ]
    assert main(argv) == 0
    opts = seen["options"]
    assert seen["series"] == ["KXHIGHNY", "KXHIGHCHI"]
    assert opts.data_dir == tmp_path / "d"
    assert opts.markets_start == date(2026, 10, 1)
    assert opts.cli_start == date(2020, 1, 1)
    assert opts.end == date(2026, 11, 1)
    assert opts.skip_candles is True
    assert opts.limit_markets == 30


def test_backfill_bad_date_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["backfill", "--end", "yesterday"])
    assert exc.value.code == 2


def test_backfill_bad_config_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["backfill", "--config", str(tmp_path / "nope.toml"), "--data-dir", str(tmp_path)])
    assert code == 2
    assert "file not found" in capsys.readouterr().err
