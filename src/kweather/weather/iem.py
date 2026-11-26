"""Iowa Environmental Mesonet clients: daily climate-report highs and raw METARs."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import UTC, date, datetime

from kweather.http import HttpClient
from kweather.timeutil import ensure_utc

# 3 = routine reports, 4 = specials; the endpoint accepts the parameter more than once.
_METAR_REPORT_TYPES = (3, 4)


@dataclass(frozen=True)
class MetarReport:
    station: str
    valid: datetime
    raw: str


def asos_id(icao: str) -> str:
    """IEM's ASOS id: a US ICAO id without its leading K ('KNYC' -> 'NYC')."""
    if len(icao) == 4 and icao.startswith("K"):
        return icao[1:]
    return icao


class IemClient:
    def __init__(
        self, http: HttpClient, base_url: str = "https://mesonet.agron.iastate.edu"
    ) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")

    def cli_highs(self, icao: str, year: int) -> dict[date, int | None]:
        """Official daily highs (degF) from climate reports; missing or trace days map to None."""
        body = self._http.get_json(f"{self._base_url}/json/cli.py", {"station": icao, "year": year})
        highs: dict[date, int | None] = {}
        for record in body["results"]:
            high = record.get("high")
            highs[date.fromisoformat(record["valid"])] = (
                high if isinstance(high, int) and not isinstance(high, bool) else None
            )
        return highs

    def metars(self, icao: str, start: datetime, end: datetime) -> list[MetarReport]:
        """Raw routine and special METARs in [start, end], both timezone-aware."""
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        types = "&".join(f"report_type={t}" for t in _METAR_REPORT_TYPES)
        text = self._http.get_text(
            f"{self._base_url}/cgi-bin/request/asos.py?{types}",
            {
                "station": asos_id(icao),
                "data": "metar",
                "sts": start_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "ets": end_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "tz": "Etc/UTC",
                "format": "onlycomma",
                "latlon": "no",
            },
        )
        reports: list[MetarReport] = []
        for row in csv.DictReader(io.StringIO(text)):
            valid = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            reports.append(MetarReport(row["station"], valid, row["metar"]))
        return reports
