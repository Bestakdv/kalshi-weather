"""Command-line entry point."""

import argparse
import sys

from kweather import __version__

COMMANDS = ("snapshot", "scan", "backfill", "fit", "backtest", "report", "fill", "settle")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kweather", description="Read-only Kalshi weather trade-idea tool."
    )
    parser.add_argument("--version", action="version", version=f"kweather {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name in COMMANDS:
        sub.add_parser(name, help=f"{name} (not implemented yet)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    print(f"kweather {args.command}: not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
