"""Idempotent CSV storage: daily append-only tables and keyed upsert tables."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import secrets
import tempfile
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from kweather.timeutil import ensure_utc

SCHEMAS: Mapping[str, tuple[str, ...]] = {
    "markets": (
        "ticker",
        "series",
        "event_ticker",
        "city",
        "cli_code",
        "icao",
        "climate_date",
        "strike_type",
        "floor_strike",
        "cap_strike",
        "bracket_lo_f",
        "bracket_hi_f",
        "open_time",
        "close_time",
        "rules_hash",
        "result",
        "settled_ts",
    ),
    "runs": (
        "run_id",
        "started_ts",
        "finished_ts",
        "kind",
        "git_sha",
        "status",
        "n_markets",
        "n_alerts",
        "notes",
    ),
    "quotes": (
        "run_id",
        "ts",
        "ticker",
        "yes_bid",
        "yes_ask",
        "yes_bid_size",
        "yes_ask_size",
        "no_bid",
        "last_price",
        "volume",
        "open_interest",
        "book_json",
    ),
    "forecasts": (
        "run_id",
        "ts",
        "icao",
        "climate_date",
        "model",
        "init_time",
        "lead_h",
        "tmax_lst_f",
    ),
    "ensembles": (
        "run_id",
        "ts",
        "icao",
        "climate_date",
        "model",
        "init_time",
        "member",
        "tmax_lst_f",
    ),
    "guards": ("date", "series_ticker", "ticker", "reason", "run_id"),
    "observations": (
        "icao",
        "climate_date",
        "cli_high_f",
        "cli_source",
        "cli_issued_ts",
        "kalshi_lo_f",
        "kalshi_hi_f",
        "agree",
    ),
}

KEYS: Mapping[str, tuple[str, ...]] = {
    "markets": ("ticker",),
    "runs": ("run_id",),
    "quotes": ("run_id", "ticker"),
    "forecasts": ("run_id", "icao", "climate_date", "model"),
    "ensembles": ("run_id", "icao", "climate_date", "model", "member"),
    "guards": ("date", "series_ticker", "ticker", "reason"),
    "observations": ("icao", "climate_date"),
}

_DAILY = frozenset({"quotes", "forecasts", "ensembles"})


def new_run_id(now: datetime) -> str:
    """UTC timestamp plus four random hex characters, e.g. 20261126T152000Z-a1b2."""
    return f"{ensure_utc(now):%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


def _format_float(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _format(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return ensure_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        return _format_float(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    raise TypeError(f"cannot store value of type {type(value).__name__}")


class Store:
    def __init__(self, data_dir: Path) -> None:
        self._dir = data_dir

    def path(self, table: str, day: date | None = None) -> Path:
        if table not in SCHEMAS:
            raise ValueError(f"unknown table {table!r}")
        if table in _DAILY:
            if day is None:
                raise ValueError(f"table {table!r} is split by day; pass a date")
            return self._dir / table / f"{day.isoformat()}.csv"
        if day is not None:
            raise ValueError(f"table {table!r} is not split by day")
        return self._dir / f"{table}.csv"

    def read(self, table: str, day: date | None = None) -> list[dict[str, str]]:
        path = self.path(table, day)
        if not path.is_file():
            return []
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return []
            columns = SCHEMAS[table]
            if tuple(header) != columns:
                raise ValueError(
                    f"{path}: header {header} does not match the {table} schema {list(columns)}"
                )
            return [dict(zip(columns, row, strict=True)) for row in reader]

    def append(self, table: str, rows: Iterable[Mapping[str, Any]], day: date | None = None) -> int:
        path = self.path(table, day)
        formatted = [_normalize(table, row) for row in rows]
        existing = self.read(table, day)
        keys = {_key(table, r) for r in existing}
        fresh: list[dict[str, str]] = []
        for row in formatted:
            key = _key(table, row)
            if key not in keys:
                keys.add(key)
                fresh.append(row)
        if fresh:
            _write(path, table, existing + fresh)
        return len(fresh)

    def upsert(self, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
        path = self.path(table)
        formatted = [_normalize(table, row) for row in rows]
        merged = {_key(table, r): r for r in self.read(table)}
        for row in formatted:
            merged[_key(table, row)] = row
        _write(path, table, [merged[k] for k in sorted(merged)])
        return len(formatted)


def _normalize(table: str, row: Mapping[str, Any]) -> dict[str, str]:
    columns = SCHEMAS[table]
    unknown = [name for name in row if name not in columns]
    if unknown:
        raise ValueError(f"unknown column(s) for {table}: {', '.join(unknown)}")
    return {name: _format(row.get(name)) for name in columns}


def _key(table: str, row: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(row[name] for name in KEYS[table])


def _write(path: Path, table: str, rows: list[dict[str, str]]) -> None:
    columns = SCHEMAS[table]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(columns)
            for row in rows:
                writer.writerow([row[name] for name in columns])
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
