"""Historical backfill: CLI highs, Previous Runs tmax, settled markets and hourly candles.

Every file is written atomically (temp file + os.replace) and re-runs are idempotent.
Candles are resumable: `candles_done.csv` lists finished tickers, which are skipped.
"""

from __future__ import annotations

import contextlib
import csv
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from kweather.config import KalshiConfig
from kweather.http import HttpClient
from kweather.kalshi_client.client import KalshiClient
from kweather.kalshi_client.models import Candle, Market
from kweather.markets.discovery import discover
from kweather.markets.rules import (
    Bracket,
    bracket_bounds,
    climate_date_from_event,
    parse_cli_codes,
    parse_subtitle,
)
from kweather.markets.stations import Station, StationResolver
from kweather.store import Store
from kweather.weather.openmeteo import OpenMeteoClient, daily_max_lst

TWC_START = date(2026, 8, 14)
IEM_BASE_URL = "https://mesonet.agron.iastate.edu"
DAY_OFFSETS = (1, 2, 3)
CANDLE_PERIOD_MIN = 60
CLI_SOURCE = "iem_cli"
# Open-Meteo responses for windows ending at least this long ago no longer change.
OPENMETEO_SETTLE_DAYS = 3
_MAX_CANDLE_WINDOW = timedelta(minutes=CANDLE_PERIOD_MIN) * 5000
_RECENT_MARKETS = timedelta(days=7)
_STRIKE_TYPES = frozenset({"greater", "less", "between"})

TMAX_COLUMNS = ("icao", "climate_date", "model", "day_offset", "tmax_lst_f")
MARKET_COLUMNS = (
    "ticker",
    "series",
    "event_ticker",
    "icao",
    "climate_date",
    "strike_type",
    "floor_strike",
    "cap_strike",
    "bracket_lo_f",
    "bracket_hi_f",
    "open_time",
    "close_time",
    "result",
    "regime",
)
CANDLE_COLUMNS = (
    "ticker",
    "end_period_ts",
    "yes_bid_close",
    "yes_ask_close",
    "price_low",
    "price_high",
    "price_close",
    "volume",
    "open_interest",
)
DONE_COLUMNS = ("ticker", "n_candles")


class BackfillError(RuntimeError):
    """The backfill cannot continue (e.g. a series' station cannot be determined)."""


class MarketSkip(ValueError):
    """A market left out of markets.csv; `kind` is the summary counter key."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Target:
    series: str
    station: Station


@dataclass(frozen=True)
class CliDay:
    high_f: int | None
    issued_ts: datetime | None


@dataclass(frozen=True)
class CandleJob:
    series: str
    ticker: str
    open_time: datetime
    close_time: datetime


@dataclass(frozen=True)
class BackfillSources:
    kalshi: KalshiClient
    openmeteo_cached: OpenMeteoClient
    openmeteo_live: OpenMeteoClient
    iem_cached: HttpClient
    iem_live: HttpClient


@dataclass(frozen=True)
class BackfillOptions:
    data_dir: Path
    cli_start: date
    training_start: date
    markets_start: date
    end: date
    today: date
    models: tuple[str, ...]
    skip_candles: bool = False
    limit_markets: int | None = None


@dataclass
class StationSummary:
    series: str
    icao: str
    first_cli_date: date | None = None
    cli_days: int = 0
    cli_missing: int = 0
    tmax_rows: int = 0
    tmax_blank: dict[str, int] = field(default_factory=dict)
    markets: int = 0
    days_without_winner: int = 0
    brackets_from_subtitle: int = 0
    candle_markets: int = 0
    candles: int = 0


@dataclass
class BackfillSummary:
    stations: list[StationSummary]
    agreement: dict[str, tuple[int, int]]
    skipped: dict[str, int]
    candle_markets_fetched: int


# ---------- small helpers ----------


def _ts(value: datetime | None) -> str:
    return "" if value is None else value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dec(value: Decimal | None) -> str:
    return "" if value is None else str(value)


def _int(value: int | None) -> str:
    return "" if value is None else str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    """Write a whole CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(columns)
            for row in rows:
                writer.writerow([row[c] for c in columns])
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def append_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    """Append rows atomically: copy the file to a temp file, append, then replace."""
    if not path.is_file():
        write_csv(path, columns, rows)
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(path, tmp)
        with open(tmp, "a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            for row in rows:
                writer.writerow([row[c] for c in columns])
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_csv(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Read a CSV written by this module; a missing file is empty."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return []
        if tuple(header) != tuple(columns):
            raise ValueError(f"{path}: header {header} does not match {list(columns)}")
        return [dict(zip(columns, row, strict=True)) for row in reader]


# ---------- CLI highs (IEM) ----------


def _issued_ts(product: Any) -> datetime | None:
    """IEM product ids start with the issue time, e.g. '202501160619-KOKX-CDUS41-CLINYC'."""
    if not isinstance(product, str) or len(product) < 12:
        return None
    try:
        return datetime.strptime(product[:12], "%Y%m%d%H%M").replace(tzinfo=UTC)
    except ValueError:
        return None


def parse_cli_days(body: Mapping[str, Any]) -> dict[date, CliDay]:
    """IEM cli.py JSON -> per-day high (None for 'M'/missing) and report issue time."""
    days: dict[date, CliDay] = {}
    for record in body["results"]:
        high = record.get("high")
        value = high if isinstance(high, int) and not isinstance(high, bool) else None
        days[date.fromisoformat(record["valid"])] = CliDay(value, _issued_ts(record.get("product")))
    return days


def fetch_cli_days(
    http: HttpClient, icao: str, year: int, base_url: str = IEM_BASE_URL
) -> dict[date, CliDay]:
    body = http.get_json(f"{base_url.rstrip('/')}/json/cli.py", {"station": icao, "year": year})
    return parse_cli_days(body)


def agreement(high_f: int | None, bracket: Bracket | None) -> bool | None:
    """Whether the CLI high falls in Kalshi's winning bracket; None if either is unknown."""
    if high_f is None or bracket is None:
        return None
    return (bracket.lo is None or high_f >= bracket.lo) and (
        bracket.hi is None or high_f <= bracket.hi
    )


def observation_rows(
    icao: str,
    days: Mapping[date, CliDay],
    winners: Mapping[date, Bracket | None],
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    """One row per day from the first CLI day IEM has (or `start`) to `end`, gaps kept."""
    if not days:
        return []
    rows: list[dict[str, Any]] = []
    day = max(start, min(days))
    while day <= end:
        cli = days.get(day)
        high = cli.high_f if cli else None
        bracket = winners.get(day)
        rows.append(
            {
                "icao": icao,
                "climate_date": day,
                "cli_high_f": high,
                "cli_source": CLI_SOURCE if cli else "",
                "cli_issued_ts": cli.issued_ts if cli else None,
                "kalshi_lo_f": bracket.lo if bracket else None,
                "kalshi_hi_f": bracket.hi if bracket else None,
                "agree": agreement(high, bracket),
            }
        )
        day += timedelta(days=1)
    return rows


# ---------- Previous Runs tmax (Open-Meteo) ----------


def month_windows(start: date, end: date) -> list[tuple[date, date]]:
    """Calendar months covering [start, end], clipped to the range."""
    out: list[tuple[date, date]] = []
    first = start
    while first <= end:
        next_month = date(first.year + first.month // 12, first.month % 12 + 1, 1)
        last = min(next_month - timedelta(days=1), end)
        out.append((first, last))
        first = next_month
    return out


def tmax_rows(
    om: OpenMeteoClient, station: Station, models: Sequence[str], first: date, last: date
) -> list[dict[str, str]]:
    """One Previous Runs request for [first, last + 1 day]; tmax per day, model and offset.

    The extra day covers climate-day windows that run past UTC midnight.
    """
    series = om.previous_runs(
        station.lat, station.lon, models, DAY_OFFSETS, first, last + timedelta(days=1)
    )
    rows: list[dict[str, str]] = []
    day = first
    while day <= last:
        for model in models:
            for n in DAY_OFFSETS:
                tmax = daily_max_lst(series[(model, n)], day, station.tz)
                rows.append(
                    {
                        "icao": station.icao,
                        "climate_date": day.isoformat(),
                        "model": model,
                        "day_offset": str(n),
                        "tmax_lst_f": "" if tmax is None else f"{tmax:.1f}",
                    }
                )
        day += timedelta(days=1)
    return rows


# ---------- markets (Kalshi) ----------


def market_row(target: Target, m: Market) -> dict[str, str]:
    """markets.csv row for a settled market, or MarketSkip saying why it is left out."""
    if m.result not in ("yes", "no"):
        raise MarketSkip("unsettled", f"{m.ticker}: result is {m.result!r}")
    codes = parse_cli_codes(m.rules_primary)
    # Rules before the TWC switch name the station in words only, with no CLI code.
    if codes and codes != [target.station.cli_code]:
        raise MarketSkip(
            "other_station", f"{m.ticker}: rules cite {codes}, not {target.station.cli_code}"
        )
    try:
        bracket = bracket_bounds(m.strike_type, m.floor_strike, m.cap_strike)
    except ValueError as exc:
        # Some settled markets lost their strike fields; the subtitle still names the bracket.
        try:
            bracket = parse_subtitle(m.yes_sub_title)
        except ValueError:
            raise MarketSkip("bad_strikes", f"{m.ticker}: {exc}") from None
    try:
        climate_date = climate_date_from_event(m.event_ticker)
    except ValueError as exc:
        raise MarketSkip("bad_event", f"{m.ticker}: {exc}") from None
    if m.open_time is None or m.close_time is None:
        raise MarketSkip("no_times", f"{m.ticker}: missing open or close time")
    return {
        "ticker": m.ticker,
        "series": target.series,
        "event_ticker": m.event_ticker,
        "icao": target.station.icao,
        "climate_date": climate_date.isoformat(),
        "strike_type": m.strike_type,
        "floor_strike": _dec(m.floor_strike),
        "cap_strike": _dec(m.cap_strike),
        "bracket_lo_f": _int(bracket.lo),
        "bracket_hi_f": _int(bracket.hi),
        "open_time": _ts(m.open_time),
        "close_time": _ts(m.close_time),
        "result": m.result,
        "regime": "twc" if climate_date >= TWC_START else "nws",
    }


def fetch_settled_markets(kalshi: KalshiClient, series: str, min_close: datetime) -> list[Market]:
    """Historical (pre-cutoff) plus live settled markets closing at or after `min_close`."""
    out: dict[str, Market] = {}
    for m in kalshi.list_historical_markets(series, min_close_ts=min_close):
        out.setdefault(m.ticker, m)
    for m in kalshi.list_markets(series_ticker=series, status="settled", min_close_ts=min_close):
        out.setdefault(m.ticker, m)
    return [m for m in out.values() if m.close_time is not None and m.close_time >= min_close]


def winning_brackets(rows: Iterable[Mapping[str, str]]) -> dict[tuple[str, date], Bracket | None]:
    """(icao, climate_date) -> the single 'yes' bracket, or None when there isn't exactly one."""
    yes: dict[tuple[str, date], list[Bracket]] = defaultdict(list)
    keys: set[tuple[str, date]] = set()
    for r in rows:
        key = (r["icao"], date.fromisoformat(r["climate_date"]))
        keys.add(key)
        if r["result"] == "yes":
            lo, hi = r["bracket_lo_f"], r["bracket_hi_f"]
            yes[key].append(Bracket(int(lo) if lo else None, int(hi) if hi else None))
    return {k: (yes[k][0] if len(yes[k]) == 1 else None) for k in keys}


# ---------- candles (Kalshi) ----------


def candle_rows(ticker: str, candles: Iterable[Candle]) -> list[dict[str, str]]:
    return [
        {
            "ticker": ticker,
            "end_period_ts": _ts(c.end_period_ts),
            "yes_bid_close": _dec(c.yes_bid.close),
            "yes_ask_close": _dec(c.yes_ask.close),
            "price_low": _dec(c.price.low),
            "price_high": _dec(c.price.high),
            "price_close": _dec(c.price.close),
            "volume": _dec(c.volume),
            "open_interest": _dec(c.open_interest),
        }
        for c in candles
    ]


class CandleBackfill:
    """Fetch hourly candles market by market; resumable through candles_done.csv."""

    def __init__(
        self,
        kalshi: KalshiClient,
        backtest_dir: Path,
        *,
        flush_every: int = 200,
        progress_every: int = 100,
        clock: Callable[[], float] = time.monotonic,
        out: Callable[[str], None] = print,
    ) -> None:
        self._kalshi = kalshi
        self._done_path = backtest_dir / "candles_done.csv"
        self._candle_dir = backtest_dir / "candles"
        self._flush_every = flush_every
        self._progress_every = progress_every
        self._clock = clock
        self._out = out
        self._done: dict[str, int] = {}
        self._pending_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._pending_done: list[tuple[str, int]] = []

    def series_path(self, series: str) -> Path:
        return self._candle_dir / f"{series}.csv"

    def done(self) -> dict[str, int]:
        return {r["ticker"]: int(r["n_candles"]) for r in read_csv(self._done_path, DONE_COLUMNS)}

    def run(self, jobs: Sequence[CandleJob], limit_per_series: int | None = None) -> int:
        """Fetch candles for every job not yet done; returns how many markets were fetched."""
        self._done = self.done()
        for series in sorted({j.series for j in jobs}):
            self._drop_unfinished(series)
        todo: list[CandleJob] = []
        per_series: Counter[str] = Counter()
        for job in jobs:
            if job.ticker in self._done:
                continue
            if limit_per_series is not None and per_series[job.series] >= limit_per_series:
                continue
            per_series[job.series] += 1
            todo.append(job)

        started = self._clock()
        count = 0
        try:
            for job in todo:
                self._fetch(job)
                count += 1
                if count % self._flush_every == 0:
                    self._flush()
                if count % self._progress_every == 0:
                    self._out(self._progress(count, len(todo), started))
        finally:
            self._flush()
        self._out(f"candles: fetched {count} markets ({len(self._done)} done in total)")
        return count

    def _fetch(self, job: CandleJob) -> None:
        start = max(job.open_time, job.close_time - _MAX_CANDLE_WINDOW)
        candles: list[Candle] = []
        if start < job.close_time:
            candles = self._kalshi.get_candlesticks(
                job.series, job.ticker, job.close_time, start, job.close_time, CANDLE_PERIOD_MIN
            )
        self._pending_rows[job.series].extend(candle_rows(job.ticker, candles))
        self._pending_done.append((job.ticker, len(candles)))

    def _progress(self, count: int, total: int, started: float) -> str:
        elapsed = self._clock() - started
        rate = count / elapsed if elapsed > 0 else 0.0
        eta_min = (total - count) / rate / 60 if rate > 0 else 0.0
        return f"candles: {count}/{total} markets, {rate:.1f}/s, ETA {eta_min:.0f} min"

    def _flush(self) -> None:
        """Candle rows first, then the done list, so a crash never marks unwritten work done."""
        for series, rows in self._pending_rows.items():
            if rows:
                append_csv(self.series_path(series), CANDLE_COLUMNS, rows)
        self._pending_rows.clear()
        if self._pending_done:
            self._done.update(self._pending_done)
            self._pending_done.clear()
            write_csv(
                self._done_path,
                DONE_COLUMNS,
                ({"ticker": t, "n_candles": str(n)} for t, n in self._done.items()),
            )

    def _drop_unfinished(self, series: str) -> None:
        """Remove candle rows of tickers missing from the done list (left by a crash)."""
        path = self.series_path(series)
        rows = read_csv(path, CANDLE_COLUMNS)
        kept = [r for r in rows if r["ticker"] in self._done]
        if len(kept) != len(rows):
            write_csv(path, CANDLE_COLUMNS, kept)


# ---------- running the backfill ----------


def series_target(
    kalshi: KalshiClient, resolver: StationResolver, series: str, now: datetime
) -> Target:
    """Station of a series, read from the CLI code its recent markets cite."""
    markets = kalshi.list_markets(series_ticker=series, min_close_ts=now - _RECENT_MARKETS)
    codes = list(dict.fromkeys(c for m in markets for c in parse_cli_codes(m.rules_primary)))
    if len(codes) != 1:
        raise BackfillError(
            f"{series}: expected one CLI code in recent markets, found {codes or 'none'}"
        )
    return Target(series, resolver.resolve(codes[0]))


def resolve_targets(
    kalshi: KalshiClient,
    resolver: StationResolver,
    series: Sequence[str] | None,
    kalshi_config: KalshiConfig,
    now: datetime,
) -> list[Target]:
    """Explicit series, or the ones discovery selects (as the snapshot does)."""
    if series:
        return [series_target(kalshi, resolver, s, now) for s in series]
    result = discover(
        kalshi,
        resolver,
        series_regex=kalshi_config.series_regex,
        max_cities=kalshi_config.max_cities,
        now=now,
    )
    if not result.selected:
        raise BackfillError("discovery selected no series")
    return [Target(s.series.ticker, s.station) for s in result.selected]


def _start_of(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def run_backfill(
    targets: Sequence[Target],
    sources: BackfillSources,
    options: BackfillOptions,
    *,
    out: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
) -> BackfillSummary:
    bt_dir = options.data_dir / "backtest"
    summaries = {t.series: StationSummary(t.series, t.station.icao) for t in targets}
    skipped: Counter[str] = Counter()

    # 1. Settled markets.
    market_rows: list[dict[str, str]] = []
    jobs: list[CandleJob] = []
    for t in targets:
        markets = fetch_settled_markets(sources.kalshi, t.series, _start_of(options.markets_start))
        kept = 0
        for m in sorted(markets, key=lambda x: (x.close_time or _start_of(date.min), x.ticker)):
            try:
                row = market_row(t, m)
            except MarketSkip as exc:
                skipped[exc.kind] += 1
                continue
            market_rows.append(row)
            if row["strike_type"] not in _STRIKE_TYPES:
                summaries[t.series].brackets_from_subtitle += 1
            if m.open_time is not None and m.close_time is not None:  # checked by market_row
                jobs.append(CandleJob(t.series, m.ticker, m.open_time, m.close_time))
            kept += 1
        summaries[t.series].markets = kept
        out(f"markets {t.series}: {kept} settled ({len(markets) - kept} skipped)")
    write_csv(bt_dir / "markets.csv", MARKET_COLUMNS, market_rows)
    winners = winning_brackets(market_rows)

    # 2. CLI highs -> observations.csv.
    agree: dict[str, list[int]] = {"all": [0, 0], "nws": [0, 0], "twc": [0, 0]}
    obs_rows: list[dict[str, Any]] = []
    for t in targets:
        icao = t.station.icao
        days: dict[date, CliDay] = {}
        for year in range(options.cli_start.year, options.end.year + 1):
            http = sources.iem_cached if year < options.today.year else sources.iem_live
            days.update(fetch_cli_days(http, icao, year))
        mine = {d: b for (i, d), b in winners.items() if i == icao}
        rows = observation_rows(icao, days, mine, options.cli_start, options.end)
        s = summaries[t.series]
        s.days_without_winner = sum(b is None for b in mine.values())
        s.first_cli_date = rows[0]["climate_date"] if rows else None
        s.cli_days = sum(r["cli_high_f"] is not None for r in rows)
        s.cli_missing = len(rows) - s.cli_days
        for r in rows:
            if r["agree"] is None:
                continue
            regime = "twc" if r["climate_date"] >= TWC_START else "nws"
            for key in ("all", regime):
                agree[key][0] += int(r["agree"])
                agree[key][1] += 1
        obs_rows.extend(rows)
        out(f"observations {icao}: {s.cli_days} CLI days, {s.cli_missing} missing")
    Store(options.data_dir).upsert("observations", obs_rows)

    # 3. Previous Runs tmax.
    settled_before = options.today - timedelta(days=OPENMETEO_SETTLE_DAYS)
    tmax: list[dict[str, str]] = []
    for t in targets:
        s = summaries[t.series]
        s.tmax_blank = dict.fromkeys(options.models, 0)
        for first, last in month_windows(options.training_start, options.end):
            cacheable = last + timedelta(days=1) < settled_before
            om = sources.openmeteo_cached if cacheable else sources.openmeteo_live
            rows = tmax_rows(om, t.station, options.models, first, last)
            for r in rows:
                if r["tmax_lst_f"] == "":
                    s.tmax_blank[r["model"]] += 1
            s.tmax_rows += len(rows)
            tmax.extend(rows)
        out(f"tmax {t.station.icao}: {s.tmax_rows} rows")
    write_csv(bt_dir / "tmax_previous_runs.csv", TMAX_COLUMNS, tmax)

    # 4. Hourly candles.
    candles = CandleBackfill(sources.kalshi, bt_dir, clock=clock, out=out)
    fetched = 0
    if not options.skip_candles:
        fetched = candles.run(jobs, options.limit_markets)
    done = candles.done()
    for job in jobs:
        if job.ticker in done:
            s = summaries[job.series]
            s.candle_markets += 1
            s.candles += done[job.ticker]

    return BackfillSummary(
        stations=list(summaries.values()),
        agreement={k: (v[0], v[1]) for k, v in agree.items()},
        skipped=dict(skipped),
        candle_markets_fetched=fetched,
    )


def _rate(pair: tuple[int, int]) -> str:
    hits, total = pair
    return f"{hits}/{total} ({hits / total:.1%})" if total else "n/a"


def format_summary(summary: BackfillSummary) -> list[str]:
    lines = ["backfill summary"]
    for s in summary.stations:
        blanks = ", ".join(f"{m} {n}" for m, n in s.tmax_blank.items())
        lines.append(
            f"  {s.icao} ({s.series}): CLI {s.cli_days} days, {s.cli_missing} missing"
            f" (from {s.first_cli_date or 'n/a'}); tmax {s.tmax_rows} rows, blank: {blanks};"
            f" markets {s.markets} ({s.days_without_winner} days without one winner,"
            f" {s.brackets_from_subtitle} brackets read from the subtitle);"
            f" candles {s.candles} over {s.candle_markets} markets"
        )
    a = summary.agreement
    lines.append(
        f"  CLI-vs-Kalshi agreement: {_rate(a['all'])}; "
        f"nws {_rate(a['nws'])}; twc {_rate(a['twc'])}"
    )
    skipped = ", ".join(f"{k} {v}" for k, v in sorted(summary.skipped.items())) or "none"
    lines.append(f"  skipped markets: {skipped}")
    lines.append(f"  candle markets fetched this run: {summary.candle_markets_fetched}")
    return lines
