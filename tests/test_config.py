from datetime import date
from pathlib import Path

import pytest

from kweather.config import Config, ConfigError, load_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.toml"
SECRET = "supersecret-topic"


def make(tmp_path: Path, old: str | None = None, new: str = "") -> Path:
    text = REPO_CONFIG.read_text(encoding="utf-8")
    if old is not None:
        assert old in text, old
        text = text.replace(old, new, 1)
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_real_config_loads() -> None:
    cfg = load_config(REPO_CONFIG, env={})
    assert isinstance(cfg, Config)
    assert cfg.trading.min_edge == 0.03
    assert cfg.weather.availability_lag_h["ecmwf_ifs025"] == 8
    assert cfg.model.training_start == date(2024, 1, 1)
    assert cfg.kalshi.max_cities == 5
    assert cfg.weather.deterministic_models[0] == "gfs_seamless"
    assert cfg.alerts.summary_run_utc == "12:20"
    assert cfg.ntfy_topic is None


def test_default_path_is_cwd_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_CONFIG.parent)
    assert load_config(env={}).trading.bankroll == 50.0


def test_missing_file(tmp_path: Path) -> None:
    p = tmp_path / "nope.toml"
    with pytest.raises(ConfigError, match=r"nope\.toml"):
        load_config(p, env={})


def test_config_error_is_value_error() -> None:
    assert issubclass(ConfigError, ValueError)


def test_missing_key(tmp_path: Path) -> None:
    p = make(tmp_path, "min_edge = 0.03", "")
    with pytest.raises(ConfigError, match=r"trading\.min_edge") as e:
        load_config(p, env={})
    assert "config.toml" in str(e.value)


def test_missing_section(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text("[kalshi]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="weather: missing key"):
        load_config(p, env={})


def test_unknown_key(tmp_path: Path) -> None:
    p = make(tmp_path, "min_edge = 0.03", "min_egde = 0.03\nmin_edge = 0.03")
    with pytest.raises(ConfigError, match=r"trading\.min_egde"):
        load_config(p, env={})


def test_unknown_section(tmp_path: Path) -> None:
    p = make(tmp_path)
    p.write_text(p.read_text(encoding="utf-8") + "\n[extra]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="extra"):
        load_config(p, env={})


def test_string_for_float(tmp_path: Path) -> None:
    p = make(tmp_path, "min_edge = 0.03", 'min_edge = "0.03"')
    with pytest.raises(ConfigError, match=r"trading\.min_edge"):
        load_config(p, env={})


def test_bool_for_float(tmp_path: Path) -> None:
    p = make(tmp_path, "bankroll = 50.0", "bankroll = true")
    with pytest.raises(ConfigError, match=r"trading\.bankroll"):
        load_config(p, env={})


def test_bool_for_int(tmp_path: Path) -> None:
    p = make(tmp_path, "max_cities = 5", "max_cities = true")
    with pytest.raises(ConfigError, match=r"kalshi\.max_cities"):
        load_config(p, env={})


def test_float_for_int_rejected(tmp_path: Path) -> None:
    p = make(tmp_path, "max_cities = 5", "max_cities = 5.5")
    with pytest.raises(ConfigError, match=r"kalshi\.max_cities"):
        load_config(p, env={})


def test_int_accepted_for_float(tmp_path: Path) -> None:
    p = make(tmp_path, "bankroll = 50.0", "bankroll = 50")
    cfg = load_config(p, env={})
    assert cfg.trading.bankroll == 50.0
    assert isinstance(cfg.trading.bankroll, float)


def test_fraction_out_of_range(tmp_path: Path) -> None:
    p = make(tmp_path, "kelly_fraction = 0.25", "kelly_fraction = 1.5")
    with pytest.raises(ConfigError, match=r"trading\.kelly_fraction"):
        load_config(p, env={})


def test_fraction_negative(tmp_path: Path) -> None:
    p = make(tmp_path, "min_edge = 0.03", "min_edge = -0.01")
    with pytest.raises(ConfigError, match=r"trading\.min_edge"):
        load_config(p, env={})


def test_fraction_bounds_inclusive(tmp_path: Path) -> None:
    p = make(tmp_path, "kelly_fraction = 0.25", "kelly_fraction = 1")
    assert load_config(p, env={}).trading.kelly_fraction == 1.0


def test_bankroll_zero(tmp_path: Path) -> None:
    p = make(tmp_path, "bankroll = 50.0", "bankroll = 0")
    with pytest.raises(ConfigError, match=r"trading\.bankroll"):
        load_config(p, env={})


def test_bad_training_start(tmp_path: Path) -> None:
    p = make(tmp_path, 'training_start = "2024-01-01"', 'training_start = "not-a-date"')
    with pytest.raises(ConfigError, match=r"model\.training_start"):
        load_config(p, env={})


def test_bad_list_element_type(tmp_path: Path) -> None:
    p = make(tmp_path, 'ensemble_models = ["gfs025", "ecmwf_ifs025"]', "ensemble_models = [1]")
    with pytest.raises(ConfigError, match=r"weather\.ensemble_models"):
        load_config(p, env={})


def test_bad_lag_value(tmp_path: Path) -> None:
    p = make(tmp_path, "gfs_seamless = 5,", "gfs_seamless = true,")
    with pytest.raises(ConfigError, match=r"weather\.availability_lag_h"):
        load_config(p, env={})


def test_invalid_toml(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text("[kalshi\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"c\.toml"):
        load_config(p, env={})


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"NTFY_TOPIC": ""}, None),
        ({"NTFY_TOPIC": "   "}, None),
        ({"NTFY_TOPIC": "abc"}, "abc"),
    ],
)
def test_ntfy_topic(env: dict[str, str], expected: str | None) -> None:
    assert load_config(REPO_CONFIG, env=env).ntfy_topic == expected


def test_env_defaults_to_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NTFY_TOPIC", "fromos")
    assert load_config(REPO_CONFIG).ntfy_topic == "fromos"


def test_error_never_leaks_topic(tmp_path: Path) -> None:
    p = make(tmp_path, "min_edge = 0.03", 'min_edge = "x"')
    with pytest.raises(ConfigError) as e:
        load_config(p, env={"NTFY_TOPIC": SECRET})
    assert SECRET not in str(e.value)


def test_topic_not_in_repr() -> None:
    cfg = load_config(REPO_CONFIG, env={"NTFY_TOPIC": SECRET})
    assert SECRET not in repr(cfg)
