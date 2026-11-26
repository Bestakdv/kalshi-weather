"""Map a Kalshi CLI code (e.g. CLINYC) to its official NWS observation station."""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from kweather.http import HttpClient, HttpError

_CLI_RE = re.compile(r"^CLI([A-Z]{3})$")


class StationError(ValueError):
    """A station could not be resolved or its metadata is unusable."""


@dataclass(frozen=True)
class Station:
    icao: str
    cli_code: str
    name: str
    lat: float
    lon: float
    elevation_m: float
    tz: str


def cli_to_icao(cli_code: str) -> str:
    """CLINYC -> KNYC (contiguous US stations only; the ICAO is K + the 3 letters)."""
    m = _CLI_RE.match(cli_code)
    if m is None:
        raise ValueError(f"not a CLI code: {cli_code!r}")
    return "K" + m.group(1)


def _number(value: Any, what: str, cli_code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StationError(f"{cli_code}: missing or invalid {what}")
    return float(value)


def _parse_station(cli_code: str, icao: str, doc: Any) -> Station:
    try:
        props = doc["properties"]
        name = props["name"]
        tz = props["timeZone"]
        elevation = props["elevation"]["value"]
        lon, lat = doc["geometry"]["coordinates"][:2]
    except (KeyError, TypeError, ValueError):
        raise StationError(f"{cli_code}: station {icao} response is missing fields") from None
    if not isinstance(name, str) or not name:
        raise StationError(f"{cli_code}: missing or invalid name")
    if not isinstance(tz, str) or not tz:
        raise StationError(f"{cli_code}: missing or invalid timeZone")
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise StationError(f"{cli_code}: unknown timeZone {tz!r}") from None
    return Station(
        icao=icao,
        cli_code=cli_code,
        name=name,
        lat=_number(lat, "latitude", cli_code),
        lon=_number(lon, "longitude", cli_code),
        elevation_m=_number(elevation, "elevation", cli_code),
        tz=tz,
    )


class StationResolver:
    def __init__(
        self,
        http: HttpClient,
        cache_path: Path | None = None,
        base_url: str = "https://api.weather.gov",
    ) -> None:
        self._http = http
        self._cache_path = cache_path
        self._base = base_url.rstrip("/")
        self._memo: dict[str, Station] = {}

    def resolve(self, cli_code: str) -> Station:
        icao = cli_to_icao(cli_code)
        if cli_code in self._memo:
            return self._memo[cli_code]
        cached = self._read_cache().get(cli_code)
        if cached is not None:
            try:
                station = Station(**cached)
            except TypeError:
                station = None
            if station is not None:
                self._memo[cli_code] = station
                return station
        try:
            doc = self._http.get_json(f"{self._base}/stations/{icao}")
        except HttpError as exc:
            raise StationError(f"{cli_code}: could not fetch station {icao}: {exc}") from exc
        station = _parse_station(cli_code, icao, doc)
        self._memo[cli_code] = station
        self._write_cache(station)
        return station

    def _read_cache(self) -> dict[str, dict[str, Any]]:
        if self._cache_path is None or not self._cache_path.is_file():
            return {}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_cache(self, station: Station) -> None:
        if self._cache_path is None:
            return
        data = self._read_cache()
        data[station.cli_code] = asdict(station)
        path = self._cache_path
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, sort_keys=True, indent=2, ensure_ascii=False)
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
