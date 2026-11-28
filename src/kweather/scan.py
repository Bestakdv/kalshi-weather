"""Snapshot run: record Kalshi quotes, order books and weather forecasts, idempotently."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from kweather.config import Config
from kweather.http import HttpError
from kweather.kalshi_client.client import KalshiAPIError, KalshiClient
from kweather.kalshi_client.models import Level, Market, Orderbook
from kweather.markets.discovery import SelectedSeries, discover
from kweather.markets.rules import (
    GuardIssue,
    bracket_bounds,
    check_markets,
    check_series,
    climate_date_from_event,
    rules_hash,
)
from kweather.markets.stations import Station, StationError, StationResolver
from kweather.ntfy.client import NtfyClient
from kweather.store import Store, new_run_id
from kweather.timeutil import climate_day_window, ensure_utc
from kweather.weather.openmeteo import ModelRun, OpenMeteoClient, OpenMeteoError, daily_max_lst

_ERRORS = (KalshiAPIError, HttpError, OpenMeteoError, StationError, ValueError)
_BOOK_DEPTH = 5
STALE_RUN_AGE = timedelta(hours=48)


@dataclass
class SnapshotClients:
    kalshi: KalshiClient
    openmeteo: OpenMeteoClient
    stations: StationResolver
    ntfy: NtfyClient


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    status: str
    n_markets: int
    notes: tuple[str, ...]


def run_snapshot(
    config: Config,
    store: Store,
    clients: SnapshotClients,
    *,
    now: datetime,
    run_id: str | None = None,
    dry_run: bool = False,
) -> RunSummary:
    now = ensure_utc(now)
    run = _Snapshot(config, store, clients, now, run_id or new_run_id(now), dry_run)
    return run.execute()


class _Snapshot:
    def __init__(
        self,
        config: Config,
        store: Store,
        clients: SnapshotClients,
        now: datetime,
        run_id: str,
        dry_run: bool,
    ) -> None:
        self.config = config
        self.store = store
        self.clients = clients
        self.now = now
        self.today = now.date()
        self.run_id = run_id
        self.dry_run = dry_run
        self.notes: list[str] = []
        self.n_markets = 0
        # None marks a run-time lookup that failed; it is not retried within the run.
        self.model_runs: dict[str, ModelRun | None] = {}
        self.ensemble_runs: dict[str, ModelRun | None] = {}

    def execute(self) -> RunSummary:
        selected = self._discover()
        if selected is None:
            return self._finish("failed")
        station_dates: dict[str, tuple[Station, set[date]]] = {}
        for sel in selected:
            try:
                dates = self._snapshot_series(sel)
            except _ERRORS as exc:
                self.notes.append(f"{sel.series.ticker}: {exc}")
                continue
            if dates:
                station_dates.setdefault(sel.station.icao, (sel.station, set()))[1].update(dates)
        for station, dates in station_dates.values():
            self._forecasts(station, dates)
            self._ensembles(station, dates)
        self._sweep_settlements()
        return self._finish("partial" if self.notes else "ok")

    def _finish(self, status: str) -> RunSummary:
        finished = max(datetime.now(UTC), self.now)
        self.store.append(
            "runs",
            [
                {
                    "run_id": self.run_id,
                    "started_ts": self.now,
                    "finished_ts": finished,
                    "kind": "snapshot",
                    "git_sha": os.environ.get("GITHUB_SHA", ""),
                    "status": status,
                    "n_markets": self.n_markets,
                    "n_alerts": 0,
                    "notes": " | ".join(self.notes),
                }
            ],
        )
        return RunSummary(self.run_id, status, self.n_markets, tuple(self.notes))

    # --- discovery and guard -------------------------------------------------

    def _discover(self) -> tuple[SelectedSeries, ...] | None:
        kc = self.config.kalshi
        try:
            result = discover(
                self.clients.kalshi,
                self.clients.stations,
                series_regex=kc.series_regex,
                max_cities=kc.max_cities,
                now=self.now,
            )
        except _ERRORS as exc:
            self.notes.append(f"discovery: {exc}")
            return None
        if not result.selected:
            self.notes.append("discovery: no series selected")
            return None
        return result.selected

    def _report_guard(self, series_ticker: str, issues: Sequence[GuardIssue]) -> None:
        """Warn once per UTC day for each (series, ticker, reason); remember what was sent."""
        today = self.today.isoformat()
        seen = {
            (g["series_ticker"], g["ticker"], g["reason"])
            for g in self.store.read("guards")
            if g["date"] == today
        }
        fresh: dict[tuple[str, str, str], GuardIssue] = {}
        for issue in issues:
            key = (issue.series_ticker, issue.ticker or "", issue.reason)
            if key not in seen:
                fresh.setdefault(key, issue)
        if not fresh:
            return
        message = "\n".join(f"{i.ticker or 'series'}: {i.reason}" for i in fresh.values())
        result = self.clients.ntfy.send(
            self.config.ntfy_topic,
            f"Guard: {series_ticker} halted",
            message,
            priority=3,
            tags=["warning"],
            dry_run=self.dry_run,
        )
        if not result.ok:
            self.notes.append(f"{series_ticker}: guard warning not sent ({result.error})")
            return
        self.store.append(
            "guards",
            [
                {
                    "date": today,
                    "series_ticker": series_ticker,
                    "ticker": ticker,
                    "reason": reason,
                    "run_id": self.run_id,
                }
                for _, ticker, reason in fresh
            ],
        )

    # --- markets and quotes --------------------------------------------------

    def _snapshot_series(self, sel: SelectedSeries) -> set[date]:
        series_ticker = sel.series.ticker
        kc = self.config.kalshi
        markets = self.clients.kalshi.list_markets(series_ticker=series_ticker, status="open")
        known = {r["ticker"]: r["rules_hash"] for r in self.store.read("markets")}
        issues = check_series(
            sel.series,
            expected_fee_type=kc.expected_fee_type,
            expected_fee_multiplier=Decimal(str(kc.expected_fee_multiplier)),
            expected_settlement_source=kc.expected_settlement_source,
        )
        issues += check_markets(series_ticker, markets, known)
        if issues:
            self.notes.append(f"{series_ticker}: halted by rules guard ({len(issues)} issue(s))")
            self._report_guard(series_ticker, issues)
            return set()

        existing = {r["ticker"]: r for r in self.store.read("markets")}
        market_rows = [self._market_row(sel, m, existing.get(m.ticker, {})) for m in markets]
        quote_rows = [
            self._quote_row(m, self.clients.kalshi.get_orderbook(m.ticker, depth=_BOOK_DEPTH))
            for m in markets
        ]
        self.store.upsert("markets", market_rows)
        self.store.append("quotes", quote_rows, self.today)
        self.n_markets += len(markets)
        return {climate_date_from_event(m.event_ticker) for m in markets}

    def _market_row(self, sel: SelectedSeries, m: Market, prev: dict[str, str]) -> dict[str, Any]:
        bounds = bracket_bounds(m.strike_type, m.floor_strike, m.cap_strike)
        result = m.result or prev.get("result", "")
        settled: Any = prev.get("settled_ts", "") or (self.now if result else "")
        return {
            "ticker": m.ticker,
            "series": sel.series.ticker,
            "event_ticker": m.event_ticker,
            "city": sel.station.name,
            "cli_code": sel.cli_code,
            "icao": sel.station.icao,
            "climate_date": climate_date_from_event(m.event_ticker),
            "strike_type": m.strike_type,
            "floor_strike": m.floor_strike,
            "cap_strike": m.cap_strike,
            "bracket_lo_f": bounds.lo,
            "bracket_hi_f": bounds.hi,
            "open_time": m.open_time,
            "close_time": m.close_time,
            "rules_hash": rules_hash(m),
            "result": result,
            "settled_ts": settled,
        }

    def _quote_row(self, m: Market, book: Orderbook) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ts": self.now,
            "ticker": m.ticker,
            "yes_bid": m.yes_bid,
            "yes_ask": m.yes_ask,
            "yes_bid_size": m.yes_bid_size,
            "yes_ask_size": m.yes_ask_size,
            "no_bid": m.no_bid,
            "last_price": m.last_price,
            "volume": m.volume,
            "open_interest": m.open_interest,
            "book_json": {"yes": _top_levels(book.yes_bids), "no": _top_levels(book.no_bids)},
        }

    # --- weather -------------------------------------------------------------

    def _fresh(self, run: ModelRun) -> ModelRun:
        """Note a model run older than STALE_RUN_AGE: its metadata location has likely moved."""
        if self.now - run.init_time > STALE_RUN_AGE:
            self.notes.append(
                f"{run.model}: latest run time {run.init_time:%Y-%m-%dT%H:%MZ} looks stale"
            )
        return run

    def _run_time(
        self, cache: dict[str, ModelRun | None], model: str, lookup: Callable[[str], ModelRun]
    ) -> datetime | None:
        """Latest run's init time, or None if its metadata can't be read.

        The run time is only bookkeeping, so a failed lookup must not cost the forecast itself.
        """
        if model not in cache:
            try:
                cache[model] = self._fresh(lookup(model))
            except _ERRORS as exc:
                self.notes.append(f"{model}: run time unavailable: {exc}")
                cache[model] = None
        run = cache[model]
        return None if run is None else run.init_time

    def _forecasts(self, station: Station, dates: set[date]) -> None:
        models = self.config.weather.deterministic_models
        inits = {
            m: self._run_time(self.model_runs, m, self.clients.openmeteo.model_run) for m in models
        }
        try:
            series = self.clients.openmeteo.forecast(
                station.lat, station.lon, models, past_days=1, forecast_days=3
            )
            rows: list[dict[str, Any]] = []
            for day in sorted(dates):
                start, _ = climate_day_window(day, station.tz)
                for model in models:
                    init = inits[model]
                    lead_h = (
                        None if init is None else round((start - init).total_seconds() / 3600, 1)
                    )
                    rows.append(
                        {
                            "run_id": self.run_id,
                            "ts": self.now,
                            "icao": station.icao,
                            "climate_date": day,
                            "model": model,
                            "init_time": init,
                            "lead_h": lead_h,
                            "tmax_lst_f": daily_max_lst(series[model], day, station.tz),
                        }
                    )
            self.store.append("forecasts", rows, self.today)
        except _ERRORS as exc:
            self.notes.append(f"{station.icao}: {exc}")

    def _ensembles(self, station: Station, dates: set[date]) -> None:
        models = self.config.weather.ensemble_models
        om = self.clients.openmeteo
        inits = {m: self._run_time(self.ensemble_runs, m, om.ensemble_run) for m in models}
        try:
            members = om.ensemble(station.lat, station.lon, models)
            rows: list[dict[str, Any]] = []
            for day in sorted(dates):
                for model in models:
                    init = inits[model]
                    for member, series in members[model].items():
                        rows.append(
                            {
                                "run_id": self.run_id,
                                "ts": self.now,
                                "icao": station.icao,
                                "climate_date": day,
                                "model": model,
                                "init_time": init,
                                "member": member,
                                "tmax_lst_f": daily_max_lst(series, day, station.tz),
                            }
                        )
            self.store.append("ensembles", rows, self.today)
        except _ERRORS as exc:
            self.notes.append(f"{station.icao}: {exc}")

    # --- settlement ----------------------------------------------------------

    def _sweep_settlements(self) -> None:
        pending = [r for r in self.store.read("markets") if r["result"] == ""]
        for row in pending:
            ticker = row["ticker"]
            try:
                if not row["close_time"] or datetime.fromisoformat(row["close_time"]) >= self.now:
                    continue
                market = self.clients.kalshi.get_market(ticker)
            except _ERRORS as exc:
                self.notes.append(f"settle {ticker}: {exc}")
                continue
            if not market.result:
                continue
            updated: dict[str, Any] = dict(row)
            updated["result"] = market.result
            updated["settled_ts"] = row["settled_ts"] or self.now
            self.store.upsert("markets", [updated])


def _top_levels(levels: Sequence[Level]) -> list[list[str]]:
    best_first = sorted(levels, key=lambda lv: lv.price, reverse=True)
    return [[str(lv.price), str(lv.count)] for lv in best_first[:_BOOK_DEPTH]]
