from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from weather_helpers import FakeHttp, load_json, load_text

from kweather.weather.iem import IemClient, MetarReport, asos_id


def test_asos_id_drops_leading_k() -> None:
    assert asos_id("KNYC") == "NYC"
    assert asos_id("KLAX") == "LAX"


def test_asos_id_keeps_non_k_ids() -> None:
    assert asos_id("PHNL") == "PHNL"


def test_cli_highs_parses_integers_and_missing() -> None:
    http = FakeHttp(load_json("cli_knyc.json"))
    highs = IemClient(http.as_client()).cli_highs("KNYC", 2026)
    assert highs == {
        date(2026, 1, 1): 36,
        date(2026, 1, 2): 30,
        date(2026, 1, 3): None,
        date(2026, 1, 4): 35,
    }
    url, params = http.calls[0]
    assert url == "https://mesonet.agron.iastate.edu/json/cli.py"
    assert params == {"station": "KNYC", "year": 2026}


def test_cli_highs_trace_and_other_non_integers_are_none() -> None:
    body = {
        "results": [
            {"valid": "2026-02-01", "high": "T"},
            {"valid": "2026-02-02", "high": None},
            {"valid": "2026-02-03", "high": 41},
        ]
    }
    highs = IemClient(FakeHttp(body).as_client()).cli_highs("KNYC", 2026)
    assert highs == {date(2026, 2, 1): None, date(2026, 2, 2): None, date(2026, 2, 3): 41}


def test_metars_parse_to_aware_utc() -> None:
    http = FakeHttp(load_text("asos_nyc.csv"))
    start = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
    reports = IemClient(http.as_client()).metars("KNYC", start, start + timedelta(hours=3))
    assert len(reports) == 3
    first = reports[0]
    assert isinstance(first, MetarReport)
    assert first.station == "NYC"
    assert first.valid == datetime(2026, 11, 25, 12, 51, tzinfo=UTC)
    assert first.valid.utcoffset() == timedelta(0)
    assert first.raw.startswith("KNYC 251251Z AUTO")
    assert reports[2].raw.endswith("51015 $")


def test_metars_request_uses_three_letter_id_and_both_report_types() -> None:
    http = FakeHttp(load_text("asos_nyc.csv"))
    est = timezone(timedelta(hours=-5))
    IemClient(http.as_client()).metars(
        "KNYC", datetime(2026, 11, 25, 7, 0, tzinfo=est), datetime(2026, 11, 25, 10, 0, tzinfo=est)
    )
    url, params = http.calls[0]
    assert url.startswith("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py")
    assert "report_type=3" in url and "report_type=4" in url
    assert params["station"] == "NYC"
    assert params["sts"] == "2026-11-25T12:00Z"
    assert params["ets"] == "2026-11-25T15:00Z"
    assert params["data"] == "metar"
    assert params["format"] == "onlycomma"


def test_metars_header_only_csv_is_empty() -> None:
    http = FakeHttp("station,valid,metar\n")
    start = datetime(2026, 11, 25, 12, tzinfo=UTC)
    assert IemClient(http.as_client()).metars("KNYC", start, start + timedelta(hours=1)) == []


def test_metars_naive_datetime_raises() -> None:
    client = IemClient(FakeHttp("").as_client())
    with pytest.raises(ValueError):
        client.metars("KNYC", datetime(2026, 11, 25, 12), datetime(2026, 11, 25, 15, tzinfo=UTC))
    with pytest.raises(ValueError):
        client.metars("KNYC", datetime(2026, 11, 25, 12, tzinfo=UTC), datetime(2026, 11, 25, 15))
