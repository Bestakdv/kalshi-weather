"""Typed loader for config.toml. The only secret (NTFY_TOPIC) comes from the environment."""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Invalid or missing configuration. Messages name the file and dotted key."""


@dataclass(frozen=True)
class KalshiConfig:
    base_url: str
    fallback_base_url: str
    min_delay_s: float
    series_regex: str
    max_cities: int
    expected_fee_type: str
    expected_fee_multiplier: float
    expected_settlement_source: str


@dataclass(frozen=True)
class WeatherConfig:
    deterministic_models: tuple[str, ...]
    nbm_model: str
    ensemble_models: tuple[str, ...]
    availability_lag_h: Mapping[str, float]


@dataclass(frozen=True)
class ModelConfig:
    training_start: date
    min_training_days: int
    recent_bias_halflife_days: float
    sigma_floor_f: float


@dataclass(frozen=True)
class TradingConfig:
    bankroll: float
    blend_weight_model: float
    min_edge: float
    kelly_fraction: float
    max_trade_frac: float
    max_event_frac: float
    max_day_frac: float
    daily_loss_stop_frac: float
    drawdown_halve_frac: float
    drawdown_stop_frac: float
    min_ask_size: int
    min_contracts: int
    sanity_gap: float
    liquid_open_interest: int
    realert_edge_increase: float


@dataclass(frozen=True)
class AlertsConfig:
    cancel_by_minutes_before_next_scan: int
    summary_run_utc: str


@dataclass(frozen=True)
class Config:
    kalshi: KalshiConfig
    weather: WeatherConfig
    model: ModelConfig
    trading: TradingConfig
    alerts: AlertsConfig
    ntfy_topic: str | None = field(default=None, repr=False)


_FRACTIONS = (
    "blend_weight_model",
    "min_edge",
    "kelly_fraction",
    "max_trade_frac",
    "max_event_frac",
    "max_day_frac",
    "daily_loss_stop_frac",
    "drawdown_halve_frac",
    "drawdown_stop_frac",
    "sanity_gap",
    "realert_edge_increase",
)

_SECTIONS = ("kalshi", "weather", "model", "trading", "alerts")


class _Reader:
    def __init__(self, path: Path) -> None:
        self.path = path

    def err(self, key: str, msg: str) -> ConfigError:
        return ConfigError(f"{self.path}: {key}: {msg}")

    def table(self, data: Mapping[str, Any], key: str, expected: tuple[str, ...]) -> dict[str, Any]:
        for name in data:
            if name not in expected:
                raise self.err(f"{key}.{name}" if key else name, "unknown key")
        for name in expected:
            if name not in data:
                raise self.err(f"{key}.{name}" if key else name, "missing key")
        return dict(data)

    def str_(self, key: str, v: object) -> str:
        if not isinstance(v, str):
            raise self.err(key, f"expected string, got {type(v).__name__}")
        return v

    def int_(self, key: str, v: object) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise self.err(key, f"expected integer, got {type(v).__name__}")
        return v

    def float_(self, key: str, v: object) -> float:
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise self.err(key, f"expected number, got {type(v).__name__}")
        return float(v)

    def str_list(self, key: str, v: object) -> tuple[str, ...]:
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise self.err(key, "expected list of strings")
        return tuple(v)

    def num_map(self, key: str, v: object) -> dict[str, float]:
        if not isinstance(v, dict):
            raise self.err(key, "expected table of numbers")
        out: dict[str, float] = {}
        for k, x in v.items():
            if isinstance(x, bool) or not isinstance(x, int | float):
                raise self.err(f"{key}.{k}", "expected number")
            out[str(k)] = float(x)
        return out

    def fraction(self, key: str, v: object) -> float:
        x = self.float_(key, v)
        if not 0.0 <= x <= 1.0:
            raise self.err(key, f"must be within [0, 1], got {x}")
        return x


def _kalshi(r: _Reader, raw: Mapping[str, Any]) -> KalshiConfig:
    names = tuple(KalshiConfig.__dataclass_fields__)
    t = r.table(raw, "kalshi", names)
    return KalshiConfig(
        base_url=r.str_("kalshi.base_url", t["base_url"]),
        fallback_base_url=r.str_("kalshi.fallback_base_url", t["fallback_base_url"]),
        min_delay_s=r.float_("kalshi.min_delay_s", t["min_delay_s"]),
        series_regex=r.str_("kalshi.series_regex", t["series_regex"]),
        max_cities=r.int_("kalshi.max_cities", t["max_cities"]),
        expected_fee_type=r.str_("kalshi.expected_fee_type", t["expected_fee_type"]),
        expected_fee_multiplier=r.float_(
            "kalshi.expected_fee_multiplier", t["expected_fee_multiplier"]
        ),
        expected_settlement_source=r.str_(
            "kalshi.expected_settlement_source", t["expected_settlement_source"]
        ),
    )


def _weather(r: _Reader, raw: Mapping[str, Any]) -> WeatherConfig:
    t = r.table(raw, "weather", tuple(WeatherConfig.__dataclass_fields__))
    return WeatherConfig(
        deterministic_models=r.str_list("weather.deterministic_models", t["deterministic_models"]),
        nbm_model=r.str_("weather.nbm_model", t["nbm_model"]),
        ensemble_models=r.str_list("weather.ensemble_models", t["ensemble_models"]),
        availability_lag_h=r.num_map("weather.availability_lag_h", t["availability_lag_h"]),
    )


def _model(r: _Reader, raw: Mapping[str, Any]) -> ModelConfig:
    t = r.table(raw, "model", tuple(ModelConfig.__dataclass_fields__))
    start_raw = r.str_("model.training_start", t["training_start"])
    try:
        start = date.fromisoformat(start_raw)
    except ValueError:
        raise r.err("model.training_start", "expected ISO date YYYY-MM-DD") from None
    return ModelConfig(
        training_start=start,
        min_training_days=r.int_("model.min_training_days", t["min_training_days"]),
        recent_bias_halflife_days=r.float_(
            "model.recent_bias_halflife_days", t["recent_bias_halflife_days"]
        ),
        sigma_floor_f=r.float_("model.sigma_floor_f", t["sigma_floor_f"]),
    )


def _trading(r: _Reader, raw: Mapping[str, Any]) -> TradingConfig:
    t = r.table(raw, "trading", tuple(TradingConfig.__dataclass_fields__))
    bankroll = r.float_("trading.bankroll", t["bankroll"])
    if bankroll <= 0:
        raise r.err("trading.bankroll", f"must be > 0, got {bankroll}")
    vals: dict[str, Any] = {"bankroll": bankroll}
    for name in _FRACTIONS:
        vals[name] = r.fraction(f"trading.{name}", t[name])
    for name in ("min_ask_size", "min_contracts", "liquid_open_interest"):
        vals[name] = r.int_(f"trading.{name}", t[name])
    return TradingConfig(**vals)


def _alerts(r: _Reader, raw: Mapping[str, Any]) -> AlertsConfig:
    t = r.table(raw, "alerts", tuple(AlertsConfig.__dataclass_fields__))
    return AlertsConfig(
        cancel_by_minutes_before_next_scan=r.int_(
            "alerts.cancel_by_minutes_before_next_scan", t["cancel_by_minutes_before_next_scan"]
        ),
        summary_run_utc=r.str_("alerts.summary_run_utc", t["summary_run_utc"]),
    )


def load_config(path: Path = Path("config.toml"), env: Mapping[str, str] | None = None) -> Config:
    """Load and validate config.toml; NTFY_TOPIC is read from env only."""
    if env is None:
        env = os.environ
    r = _Reader(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None

    top = r.table(data, "", _SECTIONS)
    sections: dict[str, Mapping[str, Any]] = {}
    for name in _SECTIONS:
        if not isinstance(top[name], dict):
            raise r.err(name, "expected a table")
        sections[name] = top[name]

    topic = env.get("NTFY_TOPIC", "").strip()
    return Config(
        kalshi=_kalshi(r, sections["kalshi"]),
        weather=_weather(r, sections["weather"]),
        model=_model(r, sections["model"]),
        trading=_trading(r, sections["trading"]),
        alerts=_alerts(r, sections["alerts"]),
        ntfy_topic=topic or None,
    )
