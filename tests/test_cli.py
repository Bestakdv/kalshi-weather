import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import kweather
from kweather import __main__ as cli
from kweather.__main__ import main
from kweather.scan import RunSummary


def test_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_no_subcommand_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("cmd", ["scan", "backfill", "fit", "backtest", "report", "fill", "settle"])
def test_subcommands_not_implemented(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([cmd]) == 1
    assert f"kweather {cmd}: not implemented yet" in capsys.readouterr().err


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
