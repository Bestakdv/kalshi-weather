from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np

from kweather.config import load_config
from kweather.http import HttpClient
from kweather.kalshi_client.client import KalshiClient
from kweather.kalshi_client.models import Candle, Market, parse_candle, parse_market
from kweather.markets.stations import Station

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = load_config(Path(__file__).resolve().parents[2] / "config.toml")
MODELS = CONFIG.weather.deterministic_models
TZ = "America/New_York"

NYC = Station(
    icao="KNYC",
    cli_code="CLINYC",
    name="New York City, Central Park",
    lat=40.78,
    lon=-73.97,
    elevation_m=40.0,
    tz="America/New_York",
)


def load_json(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def markets_from(name: str) -> list[Market]:
    return [parse_market(m) for m in load_json(name)["markets"]]


def candles_from(name: str) -> list[Candle]:
    return [parse_candle(c) for c in load_json(name)["candlesticks"]]


class RoutingHttp:
    """Stands in for HttpClient: picks a canned body by a substring of the URL + params."""

    def __init__(self, routes: Mapping[str, Any]) -> None:
        self.routes = dict(routes)
        self.calls: list[tuple[str, dict[str, str | int | float]]] = []

    def get_json(self, url: str, params: Mapping[str, str | int | float] | None = None) -> Any:
        p = dict(params or {})
        self.calls.append((url, p))
        key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted(p.items()))
        for needle, body in self.routes.items():
            if needle in key:
                return json.loads(json.dumps(body))
        raise AssertionError(f"no canned response for {key}")

    def as_client(self) -> HttpClient:
        return cast(HttpClient, self)


class FakeKalshi:
    """Stands in for KalshiClient with canned markets and candles."""

    def __init__(
        self,
        historical: list[Market] | None = None,
        live: list[Market] | None = None,
        candles: Mapping[str, list[Candle]] | None = None,
        fail_on: str | None = None,
    ) -> None:
        self.historical = historical or []
        self.live = live or []
        self.candles = dict(candles or {})
        self.fail_on = fail_on
        self.candle_calls: list[tuple[str, str, datetime, datetime]] = []
        self.list_calls: list[dict[str, Any]] = []

    def list_historical_markets(
        self, series_ticker: str, min_close_ts: datetime | None = None
    ) -> list[Market]:
        self.list_calls.append({"path": "historical", "series": series_ticker})
        return [
            m
            for m in self.historical
            if min_close_ts is None or (m.close_time is not None and m.close_time >= min_close_ts)
        ]

    def list_markets(
        self,
        series_ticker: str | None = None,
        status: str | None = None,
        event_ticker: str | None = None,
        min_close_ts: datetime | None = None,
    ) -> list[Market]:
        self.list_calls.append({"path": "live", "series": series_ticker, "status": status})
        return list(self.live)

    def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        close_time: datetime,
        start: datetime,
        end: datetime,
        period_interval: int,
    ) -> list[Candle]:
        assert period_interval == 60
        if ticker == self.fail_on:
            raise RuntimeError(f"boom for {ticker}")
        self.candle_calls.append((series_ticker, ticker, start, end))
        return list(self.candles.get(ticker, []))

    def as_client(self) -> KalshiClient:
        return cast(KalshiClient, self)


# ---------- synthetic data dir ----------


def truth(d: date) -> float:
    doy = d.timetuple().tm_yday
    return 55.0 + 20.0 * math.sin(2 * math.pi * (doy - 105) / 365.25)


def write_rows(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _brackets(center: int) -> list[tuple[int | None, int | None]]:
    c = center
    return [
        (None, c - 5),
        (c - 4, c - 3),
        (c - 2, c - 1),
        (c, c + 1),
        (c + 2, c + 3),
        (c + 4, None),
    ]


def make_data_dir(root: Path, market_days: int = 30) -> Path:
    rng = np.random.default_rng(7)
    start, end = date(2024, 2, 1), date(2026, 8, 20)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    highs = {d: round(truth(d) + rng.normal(0, 3)) for d in days}

    write_rows(
        root / "observations.csv",
        [
            "icao",
            "climate_date",
            "cli_high_f",
            "cli_source",
            "cli_issued_ts",
            "kalshi_lo_f",
            "kalshi_hi_f",
            "agree",
        ],
        [["KNYC", d.isoformat(), highs[d], "iem_cli", "", "", "", ""] for d in days],
    )
    tmax_rows: list[list[object]] = []
    for d in days:
        for m in MODELS:
            for n in (1, 2, 3):
                tmax_rows.append(
                    ["KNYC", d.isoformat(), m, n, round(highs[d] + rng.normal(0.5, 2 + n), 1)]
                )
    write_rows(
        root / "backtest" / "tmax_previous_runs.csv",
        ["icao", "climate_date", "model", "day_offset", "tmax_lst_f"],
        tmax_rows,
    )

    market_rows: list[list[object]] = []
    candle_rows: list[list[object]] = []
    for d in days[-market_days:]:
        ev = f"KXHIGHNY-{d:%y%b%d}".upper()
        center = round(truth(d))
        close = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1, hours=5)
        opened = close - timedelta(hours=39)
        for i, (lo, hi) in enumerate(_brackets(center)):
            ticker = f"{ev}-B{i}"
            inside = (lo is None or highs[d] >= lo) and (hi is None or highs[d] <= hi)
            market_rows.append(
                [
                    "".join(ticker),
                    "KXHIGHNY",
                    ev,
                    "KNYC",
                    d.isoformat(),
                    "between",
                    "",
                    "",
                    "" if lo is None else lo,
                    "" if hi is None else hi,
                    opened.isoformat(),
                    close.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "yes" if inside else "no",
                    "nws" if d < date(2026, 8, 14) else "twc",
                ]
            )
            mid = [0.05, 0.15, 0.25, 0.3, 0.15, 0.1][i]
            # the lowest bracket is a dead tail with no bid, as real books often have
            bid, ask = (0.0, 0.01) if i == 0 else (mid - 0.02, mid + 0.02)
            ts = opened
            while ts <= close:
                candle_rows.append(
                    [
                        ticker,
                        ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        f"{bid:.2f}",
                        f"{ask:.2f}",
                        f"{mid - 0.03:.2f}",
                        f"{mid + 0.03:.2f}",
                        f"{mid:.2f}",
                        "10",
                        "10",
                    ]
                )
                ts += timedelta(hours=1)
    write_rows(
        root / "backtest" / "markets.csv",
        [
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
        ],
        market_rows,
    )
    write_rows(
        root / "backtest" / "candles" / "KXHIGHNY.csv",
        [
            "ticker",
            "end_period_ts",
            "yes_bid_close",
            "yes_ask_close",
            "price_low",
            "price_high",
            "price_close",
            "volume",
            "open_interest",
        ],
        candle_rows,
    )
    (root / "stations.json").write_text(
        json.dumps({"CLINYC": {"icao": "KNYC", "tz": TZ, "cli_code": "CLINYC"}}),
        encoding="utf-8",
    )
    return root
