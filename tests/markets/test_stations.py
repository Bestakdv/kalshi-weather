import json
from pathlib import Path
from typing import Any

import pytest

from kweather.http import HttpError
from kweather.markets.stations import Station, StationError, StationResolver, cli_to_icao

FIX = Path(__file__).parent / "fixtures"


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIX / name).read_bytes().decode("utf-8"))
    return data


class FakeHttp:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.urls: list[str] = []

    def get_json(self, url: str, params: Any = None) -> Any:
        self.urls.append(url)
        r = self.responses[url]
        if isinstance(r, Exception):
            raise r
        return r


BASE = "https://api.weather.gov"


def resolver(http: FakeHttp, cache: Path | None = None) -> StationResolver:
    return StationResolver(http, cache_path=cache)  # type: ignore[arg-type]


def test_cli_to_icao() -> None:
    assert cli_to_icao("CLINYC") == "KNYC"
    assert cli_to_icao("CLIMDW") == "KMDW"


@pytest.mark.parametrize("bad", ["CLINY", "XYZNYC", "clinyc", "CLINYCX", ""])
def test_cli_to_icao_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        cli_to_icao(bad)


def test_resolve_parses_fixture_with_lat_lon_order() -> None:
    http = FakeHttp({f"{BASE}/stations/KNYC": load("knyc.json")})
    st = resolver(http).resolve("CLINYC")
    assert st == Station(
        icao="KNYC",
        cli_code="CLINYC",
        name="New York City, Central Park",
        lat=st.lat,
        lon=st.lon,
        elevation_m=st.elevation_m,
        tz="America/New_York",
    )
    assert st.lat == pytest.approx(40.78, abs=0.01)
    assert st.lon == pytest.approx(-73.97, abs=0.01)
    assert st.elevation_m == pytest.approx(46.94, abs=0.1)


def test_resolve_phoenix_timezone() -> None:
    http = FakeHttp({f"{BASE}/stations/KPHX": load("kphx.json")})
    assert resolver(http).resolve("CLIPHX").tz == "America/Phoenix"


def test_cache_hit_makes_no_http_call(tmp_path: Path) -> None:
    cache = tmp_path / "stations.json"
    http = FakeHttp({f"{BASE}/stations/KNYC": load("knyc.json")})
    first = resolver(http, cache).resolve("CLINYC")
    assert http.urls == [f"{BASE}/stations/KNYC"]
    http2 = FakeHttp({})
    second = resolver(http2, cache).resolve("CLINYC")
    assert http2.urls == []
    assert second == first


def test_cache_written_as_valid_sorted_json(tmp_path: Path) -> None:
    cache = tmp_path / "sub" / "stations.json"
    http = FakeHttp(
        {
            f"{BASE}/stations/KPHX": load("kphx.json"),
            f"{BASE}/stations/KNYC": load("knyc.json"),
        }
    )
    r = resolver(http, cache)
    r.resolve("CLIPHX")
    r.resolve("CLINYC")
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert list(data) == ["CLINYC", "CLIPHX"]
    assert data["CLINYC"]["icao"] == "KNYC"
    assert not list(cache.parent.glob("*.tmp"))


def test_http_error_becomes_station_error() -> None:
    http = FakeHttp({f"{BASE}/stations/KNYC": HttpError("HTTP 500")})
    with pytest.raises(StationError, match="CLINYC"):
        resolver(http).resolve("CLINYC")


def test_missing_timezone_is_station_error() -> None:
    doc = load("knyc.json")
    del doc["properties"]["timeZone"]
    http = FakeHttp({f"{BASE}/stations/KNYC": doc})
    with pytest.raises(StationError, match="CLINYC"):
        resolver(http).resolve("CLINYC")


def test_unknown_timezone_is_station_error() -> None:
    doc = load("knyc.json")
    doc["properties"]["timeZone"] = "Mars/Olympus"
    http = FakeHttp({f"{BASE}/stations/KNYC": doc})
    with pytest.raises(StationError, match="CLINYC"):
        resolver(http).resolve("CLINYC")


def test_missing_coordinates_is_station_error() -> None:
    doc = load("knyc.json")
    del doc["geometry"]
    http = FakeHttp({f"{BASE}/stations/KNYC": doc})
    with pytest.raises(StationError, match="CLINYC"):
        resolver(http).resolve("CLINYC")


def test_null_elevation_is_station_error() -> None:
    doc = load("knyc.json")
    doc["properties"]["elevation"] = {"unitCode": "wmoUnit:m", "value": None}
    http = FakeHttp({f"{BASE}/stations/KNYC": doc})
    with pytest.raises(StationError, match="CLINYC"):
        resolver(http).resolve("CLINYC")


def test_malformed_cli_code_is_value_error() -> None:
    with pytest.raises(ValueError):
        resolver(FakeHttp({})).resolve("NYC")
