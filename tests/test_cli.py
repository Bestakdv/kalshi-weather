import subprocess
import sys

import pytest

import kweather
from kweather.__main__ import main


def test_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_no_subcommand_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


@pytest.mark.parametrize(
    "cmd", ["snapshot", "scan", "backfill", "fit", "backtest", "report", "fill", "settle"]
)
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
