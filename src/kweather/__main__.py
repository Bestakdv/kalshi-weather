"""Command-line entry point."""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from kweather import __version__
from kweather.config import Config, ConfigError, load_config
from kweather.http import HttpClient, default_user_agent
from kweather.kalshi_client.client import KalshiClient
from kweather.markets.stations import StationResolver
from kweather.ntfy.client import NtfyClient
from kweather.scan import SnapshotClients, run_snapshot
from kweather.store import Store
from kweather.weather.openmeteo import OpenMeteoClient

COMMANDS = ("snapshot", "scan", "backfill", "fit", "backtest", "report", "fill", "settle")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kweather", description="Read-only Kalshi weather trade-idea tool."
    )
    parser.add_argument("--version", action="version", version=f"kweather {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name in COMMANDS:
        if name == "snapshot":
            snap = sub.add_parser(name, help="record quotes, order books and forecasts")
            snap.add_argument("--data-dir", type=Path, required=True, help="CSV data directory")
            snap.add_argument("--config", type=Path, default=Path("config.toml"))
            snap.add_argument(
                "--dry-run", action="store_true", help="print notifications instead of sending"
            )
        else:
            sub.add_parser(name, help=f"{name} (not implemented yet)")
    return parser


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
    summary = run_snapshot(
        config,
        Store(data_dir),
        _build_clients(config, data_dir),
        now=datetime.now(UTC),
        dry_run=args.dry_run,
    )
    print(
        f"snapshot run_id={summary.run_id} status={summary.status} "
        f"markets={summary.n_markets} notes={len(summary.notes)}"
    )
    for note in summary.notes:
        print(f"  note: {note}")
    return 1 if summary.status == "failed" else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "snapshot":
        return _snapshot(args)
    print(f"kweather {args.command}: not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
