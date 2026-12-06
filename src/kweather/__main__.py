"""Command-line entry point."""

import argparse
import csv
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from kweather import __version__
from kweather.backtest.dataset import (
    BackfillOptions,
    BackfillSources,
    format_summary,
    resolve_targets,
    run_backfill,
)
from kweather.config import Config, ConfigError, load_config
from kweather.http import HttpClient, HttpError, default_user_agent
from kweather.kalshi_client.client import KalshiAPIError, KalshiClient
from kweather.markets.stations import StationResolver
from kweather.ntfy.client import NtfyClient
from kweather.scan import SnapshotClients, run_snapshot
from kweather.slots import slot_to_fill
from kweather.store import Store
from kweather.weather.openmeteo import OpenMeteoClient

COMMANDS = (
    "snapshot",
    "scan",
    "backfill",
    "fit",
    "backtest",
    "forward",
    "report",
    "fill",
    "settle",
)

# Weather hosts get a slower pace than Kalshi: Open-Meteo counts long requests as several calls.
_WEATHER_MIN_DELAY_S = 1.0


def _iso_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date YYYY-MM-DD, got {text!r}") from None


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _add_backtest_parser(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    home = Path.home() / ".kweather"
    bt = sub.add_parser("backtest", help="walk-forward backtest and report from backfilled data")
    bt.add_argument("--data-dir", type=Path, default=None, help=f"default {home / 'data'}")
    bt.add_argument("--reports-dir", type=Path, default=Path("reports"))
    bt.add_argument("--config", type=Path, default=Path("config.toml"))


def _add_forward_parser(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    home = Path.home() / ".kweather"
    fw = sub.add_parser(
        "forward", help="score the frozen model against the market on live snapshots"
    )
    fw.add_argument(
        "--snapshots",
        type=Path,
        default=None,
        help=f"data-branch checkout, default {home / 'snapshots'}",
    )
    fw.add_argument(
        "--data-dir", type=Path, default=None, help=f"backfill, default {home / 'data'}"
    )
    fw.add_argument("--reports-dir", type=Path, default=Path("reports"))
    fw.add_argument("--config", type=Path, default=Path("config.toml"))
    fw.add_argument(
        "--refresh",
        action="store_true",
        help="first pull new snapshots and refresh official highs for every logged city",
    )


def _add_backfill_parser(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    home = Path.home() / ".kweather"
    bf = sub.add_parser("backfill", help="download historical CLI highs, forecasts and markets")
    bf.add_argument("--data-dir", type=Path, default=None, help=f"default {home / 'data'}")
    bf.add_argument("--cache-dir", type=Path, default=None, help=f"default {home / 'cache'}")
    bf.add_argument("--config", type=Path, default=Path("config.toml"))
    bf.add_argument("--series", default=None, help="comma list (default: discovered series)")
    bf.add_argument("--markets-start", type=_iso_date, default=date(2025, 1, 1))
    bf.add_argument("--cli-start", type=_iso_date, default=date(2010, 1, 1))
    bf.add_argument("--end", type=_iso_date, default=None, help="default: yesterday (UTC)")
    bf.add_argument("--skip-candles", action="store_true")
    bf.add_argument(
        "--limit-markets",
        type=_positive_int,
        default=None,
        help="fetch candles for at most N markets per series (smoke tests)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kweather", description="Read-only Kalshi weather trade-idea tool."
    )
    parser.add_argument("--version", action="version", version=f"kweather {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name in COMMANDS:
        if name == "backfill":
            _add_backfill_parser(sub)
        elif name == "backtest":
            _add_backtest_parser(sub)
        elif name == "forward":
            _add_forward_parser(sub)
        elif name == "snapshot":
            snap = sub.add_parser(name, help="record quotes, order books and forecasts")
            snap.add_argument("--data-dir", type=Path, required=True, help="CSV data directory")
            snap.add_argument("--config", type=Path, default=Path("config.toml"))
            snap.add_argument(
                "--dry-run", action="store_true", help="print notifications instead of sending"
            )
            snap.add_argument(
                "--once-per-slot",
                action="store_true",
                help="skip unless a scheduled slot is open and has no ok run yet",
            )
        else:
            sub.add_parser(name, help=f"{name} (not implemented yet)")
    return parser


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _build_clients(config: Config, data_dir: Path) -> SnapshotClients:
    http = HttpClient(default_user_agent(), min_delay_s=config.kalshi.min_delay_s)
    kalshi = KalshiClient(
        config.kalshi.base_url,
        config.kalshi.fallback_base_url,
        min_delay_s=config.kalshi.min_delay_s,
        user_agent=default_user_agent(),
    )
    return SnapshotClients(
        kalshi=kalshi,
        openmeteo=OpenMeteoClient(http),
        stations=StationResolver(http, cache_path=data_dir / "stations.json"),
        ntfy=NtfyClient(),
    )


def _snapshot(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"kweather snapshot: {exc}", file=sys.stderr)
        return 2
    data_dir: Path = args.data_dir
    store = Store(data_dir)
    now = _utcnow()
    if args.once_per_slot:
        slot, reason = slot_to_fill(now, store.read("runs"))
        if slot is None:
            print(f"snapshot skipped: {reason}")
            return 0
        print(f"snapshot: {reason}")
    summary = run_snapshot(
        config,
        store,
        _build_clients(config, data_dir),
        now=now,
        dry_run=args.dry_run,
    )
    print(
        f"snapshot run_id={summary.run_id} status={summary.status} "
        f"markets={summary.n_markets} notes={len(summary.notes)}"
    )
    for note in summary.notes:
        print(f"  note: {note}")
    return 1 if summary.status == "failed" else 0


def _backfill(args: argparse.Namespace) -> int:
    try:
        return _run_backfill(args)
    except (HttpError, KalshiAPIError) as exc:
        # A source that stays down past the retries is not a bug: name it, skip the traceback.
        print(
            f"kweather backfill: a data source did not answer: {exc}\n"
            "  The site may be down; try again later.",
            file=sys.stderr,
        )
        return 1


def _run_backfill(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"kweather backfill: {exc}", file=sys.stderr)
        return 2
    home = Path.home() / ".kweather"
    data_dir: Path = args.data_dir or home / "data"
    cache_dir: Path = args.cache_dir or home / "cache"
    now = datetime.now(UTC)
    today = now.date()
    agent = default_user_agent()

    def weather_http(cache: Path | None) -> HttpClient:
        return HttpClient(agent, min_delay_s=_WEATHER_MIN_DELAY_S, cache_dir=cache)

    kalshi = KalshiClient(
        config.kalshi.base_url,
        config.kalshi.fallback_base_url,
        min_delay_s=config.kalshi.min_delay_s,
        user_agent=agent,
    )
    resolver = StationResolver(weather_http(None), cache_path=data_dir / "stations.json")
    series = [s.strip() for s in args.series.split(",") if s.strip()] if args.series else None
    targets = resolve_targets(kalshi, resolver, series, config.kalshi, now)
    print("backfill series: " + ", ".join(f"{t.series} ({t.station.icao})" for t in targets))
    sources = BackfillSources(
        kalshi=kalshi,
        openmeteo_cached=OpenMeteoClient(weather_http(cache_dir / "openmeteo")),
        openmeteo_live=OpenMeteoClient(weather_http(None)),
        iem_cached=weather_http(cache_dir / "iem"),
        iem_live=weather_http(None),
    )
    options = BackfillOptions(
        data_dir=data_dir,
        cli_start=args.cli_start,
        training_start=config.model.training_start,
        markets_start=args.markets_start,
        end=args.end or today - timedelta(days=1),
        today=today,
        models=config.weather.deterministic_models,
        skip_candles=args.skip_candles,
        limit_markets=args.limit_markets,
    )
    summary = run_backfill(targets, sources, options)
    for line in format_summary(summary):
        print(line)
    return 0


def _backtest(args: argparse.Namespace) -> int:
    from kweather.backtest.report import write_report
    from kweather.backtest.run import load_dataset, run_backtest

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"kweather backtest: {exc}", file=sys.stderr)
        return 2
    data_dir: Path = args.data_dir or Path.home() / ".kweather" / "data"
    if not (data_dir / "backtest" / "markets.csv").is_file():
        print(f"kweather backtest: no backfill found in {data_dir}", file=sys.stderr)
        return 2
    result = run_backtest(load_dataset(data_dir), config)
    path = write_report(result, args.reports_dir)
    print(
        f"backtest: {len(result.events)} city-day-decisions, {len(result.fits)} fits, "
        f"{len(result.trades)} simulated trades; report at {path}"
    )
    return 0


def _pull_snapshots(snap_dir: Path) -> str | None:
    """Fast-forward the data-branch checkout; return an error message, or None on success."""
    try:
        result = subprocess.run(
            ["git", "-C", str(snap_dir), "pull", "--ff-only", "--quiet"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return f"could not run git: {exc}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        return f"git pull in {snap_dir} failed: {detail}"
    return None


def _refresh_series(snap_dir: Path, data_dir: Path) -> list[str]:
    """Every series the snapshots logged or the backfill already holds, sorted.

    The backfill rewrites its files with only the series it is given, and without a list it
    picks today's top cities. Naming all of them keeps the forward test's cities in the
    backfill and never drops one that is already there.
    """
    found: set[str] = set()
    for path in (snap_dir / "markets.csv", data_dir / "backtest" / "markets.csv"):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as fh:
                found.update(row["series"] for row in csv.DictReader(fh) if row.get("series"))
    return sorted(found)


def _forward(args: argparse.Namespace) -> int:
    home = Path.home() / ".kweather"
    args.snapshots = args.snapshots or home / "snapshots"
    args.data_dir = args.data_dir or home / "data"
    if args.refresh:
        print(f"forward: pulling new snapshots into {args.snapshots}")
        error = _pull_snapshots(args.snapshots)
        if error is not None:
            print(f"kweather forward: {error}", file=sys.stderr)
            return 1
        print("forward: refreshing official highs (backfill --skip-candles)")
        backfill_argv = ["backfill", "--skip-candles", "--data-dir", str(args.data_dir)]
        series = _refresh_series(args.snapshots, args.data_dir)
        if series:
            backfill_argv += ["--series", ",".join(series)]
        backfill_args = build_parser().parse_args([*backfill_argv, "--config", str(args.config)])
        code = _backfill(backfill_args)
        if code != 0:
            print("kweather forward: refresh stopped, report not updated", file=sys.stderr)
            return code
    return _score_forward(args)


def _score_forward(args: argparse.Namespace) -> int:
    from kweather.backtest.forward import load_snapshots, run_forward, write_forward_report
    from kweather.backtest.run import load_dataset

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"kweather forward: {exc}", file=sys.stderr)
        return 2
    snap_dir: Path = args.snapshots
    data_dir: Path = args.data_dir
    if not (snap_dir / "runs.csv").is_file():
        print(f"kweather forward: no snapshots found in {snap_dir}", file=sys.stderr)
        return 2
    if not (data_dir / "backtest" / "markets.csv").is_file():
        print(f"kweather forward: no backfill found in {data_dir}", file=sys.stderr)
        return 2
    reports: Path = args.reports_dir
    result = run_forward(
        load_snapshots(snap_dir), load_dataset(data_dir), config, reports / "forward_fits.json"
    )
    path = write_forward_report(result, reports)
    n_dates = result.events["climate_date"].nunique() if len(result.events) else 0
    print(
        f"forward: {len(result.events)} scored city-day-decisions over {n_dates} dates, "
        f"{result.waiting} events waiting to settle; report at {path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "snapshot":
        return _snapshot(args)
    if args.command == "backfill":
        return _backfill(args)
    if args.command == "backtest":
        return _backtest(args)
    if args.command == "forward":
        return _forward(args)
    print(f"kweather {args.command}: not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
