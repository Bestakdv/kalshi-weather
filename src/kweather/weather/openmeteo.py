"""Open-Meteo clients: forecast, previous runs, ensemble and model run times (degF, UTC)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from kweather.http import HttpClient
from kweather.timeutil import climate_day_window

MODEL_META_DIRS: Mapping[str, str] = {
    "gfs_seamless": "ncep_gfs025",
    "ecmwf_ifs025": "ecmwf_ifs025",
    "icon_seamless": "dwd_icon",
    "gem_seamless": "cmc_gem_gdps_15km",
    "ncep_nbm_conus": "ncep_nbm_conus",
}

ENSEMBLE_RESPONSE_NAMES: Mapping[str, str] = {
    "gfs025": "ncep_gefs025",
    "ecmwf_ifs025": "ecmwf_ifs025_ensemble",
}

_TEMPERATURE_PREFIX = "temperature_2m"
_EXPECTED_UNIT = "°F"
_WINDOW_HOURS = 24


class OpenMeteoError(RuntimeError):
    """Unexpected Open-Meteo response or an unknown model name."""


@dataclass(frozen=True)
class HourlySeries:
    times: tuple[datetime, ...]
    values: tuple[float | None, ...]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.values):
            raise ValueError(
                f"times and values differ in length: {len(self.times)} != {len(self.values)}"
            )


@dataclass(frozen=True)
class ModelRun:
    model: str
    init_time: datetime
    availability_time: datetime
    modification_time: datetime


class OpenMeteoClient:
    def __init__(
        self,
        http: HttpClient,
        *,
        forecast_url: str = "https://api.open-meteo.com/v1/forecast",
        previous_runs_url: str = "https://previous-runs-api.open-meteo.com/v1/forecast",
        ensemble_url: str = "https://ensemble-api.open-meteo.com/v1/ensemble",
        meta_url_template: str = "https://api.open-meteo.com/data/{dir}/static/meta.json",
    ) -> None:
        self._http = http
        self._forecast_url = forecast_url
        self._previous_runs_url = previous_runs_url
        self._ensemble_url = ensemble_url
        self._meta_url_template = meta_url_template

    def forecast(
        self,
        lat: float,
        lon: float,
        models: Sequence[str],
        *,
        past_days: int = 1,
        forecast_days: int = 3,
    ) -> dict[str, HourlySeries]:
        params = _base_params(lat, lon, models)
        params.update(
            {"hourly": _TEMPERATURE_PREFIX, "past_days": past_days, "forecast_days": forecast_days}
        )
        body = _with_model_suffix(self._http.get_json(self._forecast_url, params), models)
        times = _validated_times(body)
        return {
            model: _series(body, times, f"{_TEMPERATURE_PREFIX}_{model}", model) for model in models
        }

    def previous_runs(
        self,
        lat: float,
        lon: float,
        models: Sequence[str],
        day_offsets: Sequence[int],
        start: date,
        end: date,
    ) -> dict[tuple[str, int], HourlySeries]:
        params = _base_params(lat, lon, models)
        params.update(
            {
                "hourly": ",".join(f"{_TEMPERATURE_PREFIX}_previous_day{n}" for n in day_offsets),
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
            }
        )
        body = _with_model_suffix(self._http.get_json(self._previous_runs_url, params), models)
        times = _validated_times(body)
        result: dict[tuple[str, int], HourlySeries] = {}
        for model in models:
            for n in day_offsets:
                key = f"{_TEMPERATURE_PREFIX}_previous_day{n}_{model}"
                result[(model, n)] = _series(body, times, key, f"{model} previous_day{n}")
        return result

    def ensemble(
        self,
        lat: float,
        lon: float,
        models: Sequence[str],
        *,
        past_days: int = 0,
        forecast_days: int = 3,
    ) -> dict[str, dict[str, HourlySeries]]:
        unknown = [m for m in models if m not in ENSEMBLE_RESPONSE_NAMES]
        if unknown:
            raise OpenMeteoError(f"unknown ensemble model(s): {', '.join(unknown)}")
        params = _base_params(lat, lon, models)
        params.update(
            {"hourly": _TEMPERATURE_PREFIX, "past_days": past_days, "forecast_days": forecast_days}
        )
        body = _with_model_suffix(
            self._http.get_json(self._ensemble_url, params),
            [ENSEMBLE_RESPONSE_NAMES[m] for m in models],
        )
        times = _validated_times(body)
        hourly: Mapping[str, Any] = body["hourly"]
        result: dict[str, dict[str, HourlySeries]] = {}
        for model in models:
            suffix = ENSEMBLE_RESPONSE_NAMES[model]
            members: dict[str, HourlySeries] = {
                "control": _series(
                    body, times, f"{_TEMPERATURE_PREFIX}_{suffix}", f"{model} control"
                )
            }
            pattern = re.compile(rf"^{_TEMPERATURE_PREFIX}_member(\d+)_{re.escape(suffix)}$")
            found = sorted(
                (m.group(1), key) for key in hourly if (m := pattern.match(key)) is not None
            )
            for member_id, key in found:
                members[member_id] = _series(body, times, key, f"{model} member{member_id}")
            result[model] = members
        return result

    def model_run(self, model: str) -> ModelRun:
        directory = MODEL_META_DIRS.get(model)
        if directory is None:
            raise OpenMeteoError(f"unknown model {model!r}; known: {', '.join(MODEL_META_DIRS)}")
        return self._run_from_meta(model, directory)

    def ensemble_run(self, model: str) -> ModelRun:
        directory = ENSEMBLE_RESPONSE_NAMES.get(model)
        if directory is None:
            raise OpenMeteoError(
                f"unknown ensemble model {model!r}; known: {', '.join(ENSEMBLE_RESPONSE_NAMES)}"
            )
        return self._run_from_meta(model, directory)

    def _run_from_meta(self, model: str, directory: str) -> ModelRun:
        meta = self._http.get_json(self._meta_url_template.format(dir=directory))
        try:
            return ModelRun(
                model=model,
                init_time=_from_unix(meta["last_run_initialisation_time"]),
                availability_time=_from_unix(meta["last_run_availability_time"]),
                modification_time=_from_unix(meta["last_run_modification_time"]),
            )
        except KeyError as exc:
            raise OpenMeteoError(f"meta.json for {model} lacks key {exc}") from exc


def daily_max_lst(series: HourlySeries, climate_date: date, tz: str) -> float | None:
    """Max over the 24-hour climate-day window, or None unless every hourly slot is present."""
    start, _ = climate_day_window(climate_date, tz)
    by_time = dict(zip(series.times, series.values, strict=True))
    window: list[float] = []
    for i in range(_WINDOW_HOURS):
        value = by_time.get(start + timedelta(hours=i))
        if value is None:
            return None
        window.append(value)
    return max(window)


def _from_unix(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


def _base_params(lat: float, lon: float, models: Sequence[str]) -> dict[str, str | int | float]:
    return {
        "latitude": lat,
        "longitude": lon,
        "models": ",".join(models),
        "temperature_unit": "fahrenheit",
        "timezone": "GMT",
    }


def _with_model_suffix(body: Any, suffixes: Sequence[str]) -> Any:
    """Open-Meteo drops the model suffix from keys when only one model is requested.

    Add it back so callers can always look up `temperature_2m..._<model>`.
    """
    if len(suffixes) != 1 or not isinstance(body, dict):
        return body
    tail = f"_{suffixes[0]}"
    for section in ("hourly", "hourly_units"):
        table = body.get(section)
        if isinstance(table, dict):
            body[section] = {
                (
                    f"{k}{tail}"
                    if k.startswith(_TEMPERATURE_PREFIX) and not k.endswith(tail)
                    else k
                ): v
                for k, v in table.items()
            }
    return body


def _validated_times(body: Mapping[str, Any]) -> tuple[datetime, ...]:
    """Check offset and units, then return the parsed hourly timestamps (aware UTC)."""
    offset = body.get("utc_offset_seconds")
    if offset != 0:
        raise OpenMeteoError(f"expected utc_offset_seconds == 0, got {offset!r}")
    units: Mapping[str, str] = body.get("hourly_units", {})
    for key, unit in units.items():
        if key.startswith(_TEMPERATURE_PREFIX) and unit != _EXPECTED_UNIT:
            raise OpenMeteoError(f"{key} is in {unit!r}, expected {_EXPECTED_UNIT!r}")
    try:
        raw_times: Sequence[str] = body["hourly"]["time"]
    except KeyError as exc:
        raise OpenMeteoError("response has no hourly time axis") from exc
    return tuple(datetime.fromisoformat(t).replace(tzinfo=UTC) for t in raw_times)


def _series(
    body: Mapping[str, Any], times: tuple[datetime, ...], key: str, label: str
) -> HourlySeries:
    hourly: Mapping[str, Any] = body["hourly"]
    if key not in hourly:
        raise OpenMeteoError(f"response lacks {key} for {label}")
    if body.get("hourly_units", {}).get(key) != _EXPECTED_UNIT:
        raise OpenMeteoError(f"{key} has no {_EXPECTED_UNIT!r} unit for {label}")
    values = tuple(None if v is None else float(v) for v in hourly[key])
    return HourlySeries(times, values)
