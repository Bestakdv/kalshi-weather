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
from kweather.http import HttpError
from kweather.kalshi_client.client import KalshiAPIError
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


def _fake_backfill(
    monkeypatch: pytest.MonkeyPatch, fail_with: Exception | None = None
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_targets(kalshi: Any, resolver: Any, series: Any, kc: Any, now: Any) -> list[Target]:
        seen["series"] = series
        return [Target("KXHIGHNY", NYC)]

    def fake_run(targets: Any, sources: Any, options: Any, **kw: Any) -> BackfillSummary:
        seen["options"] = options
        seen["sources"] = sources
        if fail_with is not None:
            raise fail_with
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


# --- forward --refresh --------------------------------------------------------


def _forward_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "forward",
        "--config",
        str(CONFIG),
        "--snapshots",
        str(tmp_path / "snaps"),
        "--data-dir",
        str(tmp_path / "data"),
        *extra,
    ]


def _record_steps(monkeypatch: pytest.MonkeyPatch, pull_error: str | None = None) -> list[str]:
    steps: list[str] = []

    def fake_pull(snap_dir: Path) -> str | None:
        steps.append(f"pull {snap_dir.name}")
        return pull_error

    def fake_score(args: Any) -> int:
        steps.append("score")
        return 0

    monkeypatch.setattr(cli, "_pull_snapshots", fake_pull)
    monkeypatch.setattr(cli, "_score_forward", fake_score)
    return steps


def test_forward_refresh_pulls_then_backfills_then_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_steps(monkeypatch)
    seen = _fake_backfill(monkeypatch)
    assert main(_forward_argv(tmp_path, "--refresh")) == 0
    assert steps == ["pull snaps", "score"]
    opts = seen["options"]
    assert opts.skip_candles is True
    assert opts.data_dir == tmp_path / "data"
    assert opts.end == datetime.now(UTC).date() - timedelta(days=1)


def _write_series(path: Path, *series: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{s}-26NOV28-B50.5,{s}\n" for s in series)
    path.write_text("ticker,series\n" + rows, encoding="utf-8")


def test_forward_refresh_keeps_every_logged_and_backfilled_city(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The backfill rewrites its files with only the series it is given, so the refresh must
    # name every city the snapshots logged and every city already backfilled.
    _record_steps(monkeypatch)
    seen = _fake_backfill(monkeypatch)
    _write_series(tmp_path / "snaps" / "markets.csv", "KXHIGHNY", "KXHIGHAUS", "KXHIGHAUS")
    _write_series(tmp_path / "data" / "backtest" / "markets.csv", "KXHIGHTSFO", "KXHIGHNY")
    assert main(_forward_argv(tmp_path, "--refresh")) == 0
    assert seen["series"] == ["KXHIGHAUS", "KXHIGHNY", "KXHIGHTSFO"]


def test_forward_refresh_stops_when_pull_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    steps = _record_steps(monkeypatch, pull_error="not a git repository")
    seen = _fake_backfill(monkeypatch)
    assert main(_forward_argv(tmp_path, "--refresh")) == 1
    assert steps == ["pull snaps"]
    assert "options" not in seen
    assert "not a git repository" in capsys.readouterr().err


_IEM_DOWN = HttpError(
    "Giving up on https://mesonet.agron.iastate.edu/json/cli.py?station=KAUS&year=2026 "
    "after 4 attempts: ConnectTimeout"
)


@pytest.mark.parametrize(
    "error",
    [_IEM_DOWN, KalshiAPIError("https://api.elections.kalshi.com/x", None, "timed out")],
)
def test_backfill_source_down_exits_1_with_one_line(
    error: Exception,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_backfill(monkeypatch, fail_with=error)
    code = main(["backfill", "--config", str(CONFIG), "--data-dir", str(tmp_path)])
    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("kweather backfill: a data source did not answer: ")
    assert str(error) in err
    assert "try again later" in err
    assert "Traceback" not in err


def test_forward_refresh_stops_when_a_source_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    steps = _record_steps(monkeypatch)
    _fake_backfill(monkeypatch, fail_with=_IEM_DOWN)
    assert main(_forward_argv(tmp_path, "--refresh")) == 1
    assert steps == ["pull snaps"]
    err = capsys.readouterr().err
    assert "mesonet.agron.iastate.edu" in err
    assert "kweather forward: refresh stopped, report not updated" in err


def test_forward_without_refresh_only_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_steps(monkeypatch)
    seen = _fake_backfill(monkeypatch)
    assert main(_forward_argv(tmp_path)) == 0
    assert steps == ["score"]
    assert "options" not in seen


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_pull_snapshots_fast_forwards_a_checkout(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git("init", "-q", "-b", "data", cwd=origin)
    _git("config", "user.email", "t@example.com", cwd=origin)
    _git("config", "user.name", "t", cwd=origin)
    (origin / "runs.csv").write_text("run_id\n", encoding="utf-8")
    _git("add", ".", cwd=origin)
    _git("commit", "-q", "-m", "first", cwd=origin)
    _git("clone", "-q", str(origin), "snaps", cwd=tmp_path)
    (origin / "runs.csv").write_text("run_id\nr2\n", encoding="utf-8")
    _git("commit", "-q", "-am", "second", cwd=origin)

    assert cli._pull_snapshots(tmp_path / "snaps") is None
    assert (tmp_path / "snaps" / "runs.csv").read_text(encoding="utf-8") == "run_id\nr2\n"


def test_pull_snapshots_reports_a_folder_that_is_not_a_checkout(tmp_path: Path) -> None:
    error = cli._pull_snapshots(tmp_path)
    assert error is not None
    assert str(tmp_path) in error
