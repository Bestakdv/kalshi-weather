from __future__ import annotations

import copy
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from weather_helpers import FakeHttp, load_json

from kweather.weather.openmeteo import (
    ENSEMBLE_RESPONSE_NAMES,
    MODEL_META_DIRS,
    HourlySeries,
    ModelRun,
    OpenMeteoClient,
    OpenMeteoError,
    daily_max_lst,
)

MODELS = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless"]
NYC = (40.78, -73.97)


def client_for(body: Any) -> tuple[OpenMeteoClient, FakeHttp]:
    http = FakeHttp(body)
    return OpenMeteoClient(http.as_client()), http


def hourly_series(start: datetime, values: list[float | None]) -> HourlySeries:
    times = tuple(start + timedelta(hours=i) for i in range(len(values)))
    return HourlySeries(times, tuple(values))


# --- HourlySeries ---------------------------------------------------------


def test_hourly_series_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        HourlySeries((datetime(2026, 1, 1, tzinfo=UTC),), (1.0, 2.0))


# --- forecast -------------------------------------------------------------


def test_forecast_parses_four_models_with_aware_utc_times() -> None:
    client, _ = client_for(load_json("forecast.json"))
    result = client.forecast(*NYC, MODELS)
    assert list(result) == MODELS
    for series in result.values():
        assert len(series.times) == len(series.values) == 48
        assert series.times[0] == datetime(2026, 11, 25, 0, 0, tzinfo=UTC)
        assert series.times[0].utcoffset() == timedelta(0)
        assert all(isinstance(v, float) for v in series.values)


def test_forecast_request_params() -> None:
    client, http = client_for(load_json("forecast.json"))
    client.forecast(*NYC, MODELS)
    url, params = http.calls[0]
    assert url == "https://api.open-meteo.com/v1/forecast"
    assert params["temperature_unit"] == "fahrenheit"
    assert params["timezone"] == "GMT"
    assert params["models"] == ",".join(MODELS)
    assert params["hourly"] == "temperature_2m"
    assert params["latitude"] == 40.78
    assert params["longitude"] == -73.97
    assert params["past_days"] == 1
    assert params["forecast_days"] == 3


def test_forecast_celsius_unit_raises() -> None:
    body = load_json("forecast.json")
    body["hourly_units"]["temperature_2m_gfs_seamless"] = "°C"
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError):
        client.forecast(*NYC, MODELS)


def test_forecast_missing_model_key_raises_naming_model() -> None:
    body = load_json("forecast.json")
    del body["hourly"]["temperature_2m_icon_seamless"]
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError, match="icon_seamless"):
        client.forecast(*NYC, MODELS)


def test_forecast_nonzero_utc_offset_raises() -> None:
    body = load_json("forecast.json")
    body["utc_offset_seconds"] = 3600
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError, match="utc_offset"):
        client.forecast(*NYC, MODELS)


def test_forecast_null_values_become_none() -> None:
    body = load_json("forecast.json")
    body["hourly"]["temperature_2m_gfs_seamless"][3] = None
    client, _ = client_for(body)
    series = client.forecast(*NYC, MODELS)["gfs_seamless"]
    assert series.values[3] is None
    assert series.values[2] is not None


# --- previous runs --------------------------------------------------------


def test_previous_runs_keyed_by_model_and_offset() -> None:
    client, http = client_for(load_json("previous_runs.json"))
    models = ["gfs_seamless", "ecmwf_ifs025"]
    result = client.previous_runs(*NYC, models, [1, 2], date(2026, 11, 24), date(2026, 11, 25))
    assert set(result) == {(m, n) for m in models for n in (1, 2)}
    assert len(result[("gfs_seamless", 2)].values) == 48
    assert result[("gfs_seamless", 1)].times[0].tzinfo is UTC
    url, params = http.calls[0]
    assert url == "https://previous-runs-api.open-meteo.com/v1/forecast"
    assert params["hourly"] == "temperature_2m_previous_day1,temperature_2m_previous_day2"
    assert params["start_date"] == "2026-11-24"
    assert params["end_date"] == "2026-11-25"
    assert params["temperature_unit"] == "fahrenheit"
    assert params["timezone"] == "GMT"


def test_previous_runs_null_only_series_keeps_none_values() -> None:
    body = copy.deepcopy(load_json("previous_runs.json"))
    key = "temperature_2m_previous_day2_gfs_seamless"
    body["hourly"][key] = [None] * len(body["hourly"]["time"])
    client, _ = client_for(body)
    result = client.previous_runs(
        *NYC, ["gfs_seamless", "ecmwf_ifs025"], [1, 2], date(2026, 11, 24), date(2026, 11, 25)
    )
    series = result[("gfs_seamless", 2)]
    assert len(series.values) == 48
    assert set(series.values) == {None}


def test_previous_runs_missing_key_raises() -> None:
    body = load_json("previous_runs.json")
    del body["hourly"]["temperature_2m_previous_day1_ecmwf_ifs025"]
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError, match="previous_day1_ecmwf_ifs025"):
        client.previous_runs(
            *NYC, ["gfs_seamless", "ecmwf_ifs025"], [1, 2], date(2026, 11, 24), date(2026, 11, 25)
        )


# --- ensemble -------------------------------------------------------------


def test_ensemble_maps_request_names_to_response_names() -> None:
    assert ENSEMBLE_RESPONSE_NAMES == {
        "gfs025": "ncep_gefs025",
        "ecmwf_ifs025": "ecmwf_ifs025_ensemble",
    }
    client, http = client_for(load_json("ensemble.json"))
    result = client.ensemble(*NYC, ["gfs025", "ecmwf_ifs025"])
    assert list(result) == ["gfs025", "ecmwf_ifs025"]
    assert list(result["gfs025"]) == ["control", "01", "02"]
    assert list(result["ecmwf_ifs025"]) == ["control", "01", "02"]
    assert len(result["gfs025"]["01"].values) == 48
    _, params = http.calls[0]
    assert params["models"] == "gfs025,ecmwf_ifs025"
    assert params["temperature_unit"] == "fahrenheit"
    assert params["timezone"] == "GMT"


def test_ensemble_full_member_range_for_gfs() -> None:
    body = load_json("ensemble.json")
    n = len(body["hourly"]["time"])
    body["hourly"]["temperature_2m_ncep_gefs025"] = [50.0] * n
    for i in range(1, 31):
        body["hourly"][f"temperature_2m_member{i:02d}_ncep_gefs025"] = [50.0 + i] * n
        body["hourly_units"][f"temperature_2m_member{i:02d}_ncep_gefs025"] = "°F"
    client, _ = client_for(body)
    members = client.ensemble(*NYC, ["gfs025"])["gfs025"]
    assert list(members) == ["control"] + [f"{i:02d}" for i in range(1, 31)]
    assert members["30"].values[0] == 80.0


def test_ensemble_missing_control_key_raises() -> None:
    body = load_json("ensemble.json")
    del body["hourly"]["temperature_2m_ecmwf_ifs025_ensemble"]
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError, match="ecmwf_ifs025"):
        client.ensemble(*NYC, ["gfs025", "ecmwf_ifs025"])


def test_ensemble_celsius_unit_raises() -> None:
    body = load_json("ensemble.json")
    body["hourly_units"]["temperature_2m_member01_ncep_gefs025"] = "°C"
    client, _ = client_for(body)
    with pytest.raises(OpenMeteoError):
        client.ensemble(*NYC, ["gfs025", "ecmwf_ifs025"])


def test_ensemble_unknown_model_raises() -> None:
    client, _ = client_for(load_json("ensemble.json"))
    with pytest.raises(OpenMeteoError, match="icon"):
        client.ensemble(*NYC, ["icon"])


# --- model_run ------------------------------------------------------------


def test_model_meta_dirs() -> None:
    assert MODEL_META_DIRS["gfs_seamless"] == "ncep_gfs025"
    assert MODEL_META_DIRS["ecmwf_ifs025"] == "ecmwf_ifs025"
    assert MODEL_META_DIRS["icon_seamless"] == "dwd_icon"
    # cmc_gem_gdps stopped updating in May 2026; the 15 km dir is current.
    assert MODEL_META_DIRS["gem_seamless"] == "cmc_gem_gdps_15km"
    assert MODEL_META_DIRS["ncep_nbm_conus"] == "ncep_nbm_conus"


def test_model_run_converts_unix_seconds_to_aware_utc() -> None:
    meta = load_json("meta_gfs.json")
    client, http = client_for(meta)
    run = client.model_run("gfs_seamless")
    assert isinstance(run, ModelRun)
    assert run.model == "gfs_seamless"
    assert run.init_time == datetime.fromtimestamp(meta["last_run_initialisation_time"], UTC)
    assert run.availability_time == datetime.fromtimestamp(meta["last_run_availability_time"], UTC)
    assert run.modification_time == datetime.fromtimestamp(meta["last_run_modification_time"], UTC)
    assert run.init_time.utcoffset() == timedelta(0)
    assert run.availability_time >= run.init_time
    assert http.calls[0][0] == "https://api.open-meteo.com/data/ncep_gfs025/static/meta.json"


def test_model_run_unknown_model_raises() -> None:
    client, http = client_for({})
    with pytest.raises(OpenMeteoError, match="nope"):
        client.model_run("nope")
    assert http.calls == []


def test_ensemble_run_uses_ensemble_meta_directory() -> None:
    meta = load_json("meta_gfs.json")
    client, http = client_for(meta)
    run = client.ensemble_run("gfs025")
    assert run.model == "gfs025"
    assert run.init_time == datetime.fromtimestamp(meta["last_run_initialisation_time"], UTC)
    assert http.calls[0][0] == "https://api.open-meteo.com/data/ncep_gefs025/static/meta.json"
    client.ensemble_run("ecmwf_ifs025")
    assert http.calls[1][0] == (
        "https://api.open-meteo.com/data/ecmwf_ifs025_ensemble/static/meta.json"
    )


def test_ensemble_run_unknown_model_raises() -> None:
    client, http = client_for({})
    with pytest.raises(OpenMeteoError, match="nope"):
        client.ensemble_run("nope")
    assert http.calls == []


# --- daily_max_lst --------------------------------------------------------


def window_series(
    start: datetime, hours: int, fill: float = 50.0, **overrides: float | None
) -> HourlySeries:
    """Hourly series from `start`; overrides map 'h<offset>' to a value."""
    values: list[float | None] = [fill] * hours
    for key, value in overrides.items():
        values[int(key[1:])] = value
    return hourly_series(start, values)


def test_daily_max_takes_exactly_the_window_nyc() -> None:
    # Window for 2026-11-26 NYC is 05:00Z -> 05:00Z next day. Series starts 03:00Z.
    start = datetime(2026, 11, 26, 3, tzinfo=UTC)
    series = window_series(start, 30, h1=99.0, h2=60.0, h26=70.0, h28=99.0)
    # h1 = 04:00Z (before window), h2 = 05:00Z (first slot), h26 = 05:00Z next day (excluded).
    # h28 = 07:00Z next day (outside).
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") == 60.0


def test_daily_max_includes_last_slot_of_window() -> None:
    start = datetime(2026, 11, 26, 5, tzinfo=UTC)
    series = window_series(start, 24, h23=77.5)
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") == 77.5


def test_daily_max_none_when_a_slot_is_none() -> None:
    start = datetime(2026, 11, 26, 5, tzinfo=UTC)
    series = window_series(start, 24, h10=None)
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") is None


def test_daily_max_none_when_series_ends_early() -> None:
    start = datetime(2026, 11, 26, 5, tzinfo=UTC)
    series = window_series(start, 23)
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") is None


def test_daily_max_none_when_series_starts_late() -> None:
    start = datetime(2026, 11, 26, 6, tzinfo=UTC)
    series = window_series(start, 30)
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") is None


def test_daily_max_none_when_interior_hour_is_absent() -> None:
    start = datetime(2026, 11, 26, 5, tzinfo=UTC)
    full = window_series(start, 24)
    keep = [i for i in range(24) if i != 7]
    series = HourlySeries(tuple(full.times[i] for i in keep), tuple(full.values[i] for i in keep))
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") is None


def test_daily_max_uses_standard_time_boundaries_in_summer() -> None:
    # 2026-07-15 NYC: LST window is still 05:00Z -> 05:00Z, not 04:00Z.
    start = datetime(2026, 7, 15, 3, tzinfo=UTC)
    series = window_series(start, 30, h1=99.0, h2=61.0, h26=99.0)
    assert daily_max_lst(series, date(2026, 7, 15), "America/New_York") == 61.0


def test_daily_max_los_angeles_uses_0800z() -> None:
    start = datetime(2026, 11, 26, 6, tzinfo=UTC)
    series = window_series(start, 30, h1=99.0, h2=58.0, h26=99.0)
    # h1 = 07:00Z (before), h2 = 08:00Z (first slot), h26 = 08:00Z next day (excluded).
    assert daily_max_lst(series, date(2026, 11, 26), "America/Los_Angeles") == 58.0


def test_daily_max_on_recorded_forecast_with_full_day() -> None:
    client, _ = client_for(load_json("forecast.json"))
    series = client.forecast(*NYC, MODELS)["gfs_seamless"]
    # Recorded series spans 2026-11-25T00Z..2026-11-26T23Z: the 25th NYC window
    # (05Z -> 05Z) is fully covered, the 26th is not.
    assert daily_max_lst(series, date(2026, 11, 25), "America/New_York") is not None
    assert daily_max_lst(series, date(2026, 11, 26), "America/New_York") is None


# --- single-model responses -------------------------------------------------


def _unsuffixed(body: Any, suffix: str) -> Any:
    """Simulate Open-Meteo's single-model response: keys lose their model suffix."""
    out = copy.deepcopy(body)
    for section in ("hourly", "hourly_units"):
        out[section] = {
            (k.removesuffix(f"_{suffix}") if k.endswith(f"_{suffix}") else k): v
            for k, v in out[section].items()
            if k == "time" or k.endswith(f"_{suffix}")
        }
    return out


def test_forecast_single_model_without_suffix() -> None:
    body = _unsuffixed(load_json("forecast.json"), "gfs_seamless")
    assert "temperature_2m" in body["hourly"]
    client, _ = client_for(body)
    result = client.forecast(*NYC, ["gfs_seamless"])
    assert len(result["gfs_seamless"].values) == 48


def test_ensemble_single_model_without_suffix() -> None:
    body = _unsuffixed(load_json("ensemble.json"), "ncep_gefs025")
    assert "temperature_2m_member01" in body["hourly"]
    client, _ = client_for(body)
    members = client.ensemble(*NYC, ["gfs025"])["gfs025"]
    assert "control" in members and "01" in members
