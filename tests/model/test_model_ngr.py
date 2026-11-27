from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from kweather.model.ngr import NgrFit, crps_normal, fit_ngr

FIT_TS = datetime(2026, 11, 27, 12, 20, tzinfo=UTC)
MODELS = ("gfs", "ecmwf")


def test_crps_standard_normal_at_mean() -> None:
    expected = 2.0 / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi)
    assert float(crps_normal(0.0, 0.0, 1.0)) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(0.23370, abs=1e-5)


def test_crps_scales_with_sigma_and_shifts_with_mu() -> None:
    base = float(crps_normal(1.0, 0.0, 1.0))
    assert float(crps_normal(12.0, 10.0, 2.0)) == pytest.approx(2.0 * base)


def test_crps_hand_value_one_sigma_out() -> None:
    # w = 1: w(2Phi(1) - 1) + 2phi(1) - 1/sqrt(pi)
    phi1 = math.exp(-0.5) / math.sqrt(2.0 * math.pi)
    cdf1 = 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0)))
    expected = (2.0 * cdf1 - 1.0) + 2.0 * phi1 - 1.0 / math.sqrt(math.pi)
    assert float(crps_normal(1.0, 0.0, 1.0)) == pytest.approx(expected, abs=1e-12)
    assert float(crps_normal(-1.0, 0.0, 1.0)) == pytest.approx(expected, abs=1e-12)


def test_crps_broadcasts() -> None:
    out = crps_normal(np.array([0.0, 1.0, 2.0]), 0.0, np.array([1.0, 1.0, 1.0]))
    assert out.shape == (3,)
    assert out[0] < out[1] < out[2]


def test_crps_approaches_absolute_error_for_tiny_sigma() -> None:
    assert float(crps_normal(3.0, 1.0, 1e-9)) == pytest.approx(2.0, abs=1e-6)


def _synthetic(
    n: int,
    *,
    seed: int,
    b1: float,
    a: tuple[float, float, float, float, float, float] = (2.0, 0.6, 0.35, 1.5, -1.0, 0.5),
    b0: float = 0.4,
) -> pd.DataFrame:
    """Draws data from the NGR model itself so the true coefficients are known."""
    rng = np.random.default_rng(seed)
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(n)]
    doy = np.array([d.timetuple().tm_yday for d in days], dtype=float)
    sin_doy = np.sin(2 * np.pi * doy / 365.25)
    cos_doy = np.cos(2 * np.pi * doy / 365.25)
    truth = 60.0 + 15.0 * sin_doy + rng.normal(0.0, 6.0, n)
    spread = rng.gamma(2.0, 1.0, n)
    gfs = truth + rng.normal(0.0, 1.0, n) + spread
    ecmwf = truth + rng.normal(0.0, 1.0, n) - spread
    bias_r = rng.normal(0.0, 1.0, n)
    xbar = (gfs + ecmwf) / 2.0
    s = np.abs(gfs - ecmwf) / 2.0
    mu = a[0] + a[1] * gfs + a[2] * ecmwf + a[3] * sin_doy + a[4] * cos_doy + a[5] * bias_r
    sigma = np.exp(b0 + b1 * np.log(s + 0.5))
    y = mu + sigma * rng.standard_normal(n)
    return pd.DataFrame(
        {
            "icao": "KNYC",
            "climate_date": days,
            "decision": "d0_1220",
            "tmax_gfs": gfs,
            "tmax_ecmwf": ecmwf,
            "n_models": 2,
            "xbar": xbar,
            "s": s,
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
            "bias_r": bias_r,
            "cli_high_f": y,
        }
    )


def _fit(features: pd.DataFrame, **kwargs: float) -> NgrFit:
    fit = fit_ngr(
        features,
        list(MODELS),
        icao="KNYC",
        decision="d0_1220",
        sigma_floor_f=float(kwargs.get("sigma_floor_f", 0.5)),
        min_training_days=int(kwargs.get("min_training_days", 30)),
        fit_ts=FIT_TS,
    )
    assert fit is not None
    return fit


def test_fit_recovers_known_coefficients() -> None:
    fit = _fit(_synthetic(4000, seed=7, b1=0.5))
    assert fit.models == MODELS
    assert fit.a_models[0] == pytest.approx(0.6, abs=0.05)
    assert fit.a_models[1] == pytest.approx(0.35, abs=0.05)
    assert fit.a_sin == pytest.approx(1.5, abs=0.3)
    assert fit.a_cos == pytest.approx(-1.0, abs=0.3)
    assert fit.a_bias == pytest.approx(0.5, abs=0.1)
    assert fit.b0 == pytest.approx(0.4, abs=0.15)
    assert fit.b1 == pytest.approx(0.5, abs=0.15)


def test_fit_records_training_window() -> None:
    features = _synthetic(200, seed=1, b1=0.0)
    features.loc[0, "cli_high_f"] = np.nan  # not a training row
    features.loc[len(features) - 1, "n_models"] = 1  # not a training row
    fit = _fit(features)
    assert fit.n_days == 198
    assert fit.train_start == date(2020, 1, 2)
    assert fit.train_end == features["climate_date"].iloc[-2]
    assert fit.icao == "KNYC"
    assert fit.decision == "d0_1220"
    assert fit.fit_ts == FIT_TS


def test_fit_sigma_grows_with_spread_when_noise_does() -> None:
    features = _synthetic(3000, seed=3, b1=0.8)
    fit = _fit(features)
    assert fit.b1 > 0.4
    narrow = features.iloc[[0]].assign(s=0.2)
    wide = features.iloc[[0]].assign(s=5.0)
    _, sigma_narrow = fit.predict(narrow)
    _, sigma_wide = fit.predict(wide)
    assert sigma_wide[0] > sigma_narrow[0]


def test_fit_ignores_spread_when_noise_is_constant() -> None:
    fit = _fit(_synthetic(3000, seed=4, b1=0.0))
    assert abs(fit.b1) < 0.15


def test_zero_spread_everywhere_stays_finite_and_floored() -> None:
    features = _synthetic(300, seed=5, b1=0.0)
    features["tmax_ecmwf"] = features["tmax_gfs"]
    features["xbar"] = features["tmax_gfs"]
    features["s"] = 0.0
    fit = _fit(features, sigma_floor_f=3.0)
    assert all(math.isfinite(v) for v in (fit.a0, fit.b0, fit.b1, *fit.a_models))
    mu, sigma = fit.predict(features)
    assert np.isfinite(mu).all()
    assert np.isfinite(sigma).all()
    assert (sigma >= 3.0).all()


def test_sigma_floor_applies_in_predict() -> None:
    fit = _fit(_synthetic(300, seed=6, b1=0.0))
    floored = replace(fit, sigma_floor_f=50.0)
    _, sigma = floored.predict(_synthetic(5, seed=9, b1=0.0))
    assert (sigma == 50.0).all()


def test_too_few_days_returns_none() -> None:
    features = _synthetic(40, seed=8, b1=0.0)
    features.loc[:5, "cli_high_f"] = np.nan  # 34 usable rows

    def fit_with(min_days: int) -> NgrFit | None:
        return fit_ngr(
            features,
            list(MODELS),
            icao="KNYC",
            decision="d0_1220",
            sigma_floor_f=0.5,
            min_training_days=min_days,
            fit_ts=FIT_TS,
        )

    assert fit_with(35) is None
    assert fit_with(34) is not None


def _hand_fit() -> NgrFit:
    return NgrFit(
        icao="KNYC",
        decision="d0_1220",
        models=MODELS,
        a0=1.0,
        a_models=(0.5, 0.25),
        a_sin=2.0,
        a_cos=-1.0,
        a_bias=0.5,
        b0=0.0,
        b1=1.0,
        sigma_floor_f=0.1,
        n_days=100,
        train_start=date(2025, 1, 1),
        train_end=date(2025, 4, 10),
        fit_ts=FIT_TS,
    )


def _row(**overrides: float) -> dict[str, float]:
    row = {
        "tmax_gfs": 60.0,
        "tmax_ecmwf": 64.0,
        "n_models": 2.0,
        "xbar": 62.0,
        "s": 2.0,
        "sin_doy": 0.5,
        "cos_doy": 0.25,
        "bias_r": 2.0,
    }
    row.update(overrides)
    return row


def test_predict_hand_computed() -> None:
    mu, sigma = _hand_fit().predict(pd.DataFrame([_row()]))
    # 1 + 0.5*60 + 0.25*64 + 2*0.5 - 1*0.25 + 0.5*2 = 48.75 ; sigma = exp(log(2.5)) = 2.5
    assert mu[0] == pytest.approx(48.75)
    assert sigma[0] == pytest.approx(2.5)


def test_predict_fills_missing_model_with_xbar() -> None:
    frame = pd.DataFrame([_row(tmax_ecmwf=math.nan, n_models=2.0, xbar=62.0)])
    mu, _ = _hand_fit().predict(frame)
    # ecmwf replaced by xbar = 62: 48.75 - 0.25 * (64 - 62)
    assert mu[0] == pytest.approx(48.25)


def test_predict_needs_two_models() -> None:
    frame = pd.DataFrame([_row(), _row(n_models=1.0, tmax_ecmwf=math.nan, xbar=60.0, s=0.0)])
    mu, sigma = _hand_fit().predict(frame)
    assert math.isfinite(mu[0])
    assert math.isfinite(sigma[0])
    assert np.isnan(mu[1])
    assert np.isnan(sigma[1])


def test_fit_with_missing_model_values() -> None:
    features = _synthetic(400, seed=10, b1=0.0)
    features["tmax_third"] = features["tmax_gfs"] + 1.0
    features.loc[::3, "tmax_third"] = np.nan
    fit = fit_ngr(
        features,
        ["gfs", "ecmwf", "third"],
        icao="KNYC",
        decision="d0_1220",
        sigma_floor_f=0.5,
        min_training_days=30,
        fit_ts=FIT_TS,
    )
    assert fit is not None
    assert len(fit.a_models) == 3
    mu, sigma = fit.predict(features)
    assert np.isfinite(mu).all()
    assert np.isfinite(sigma).all()


def test_round_trip_through_json() -> None:
    fit = _fit(_synthetic(200, seed=11, b1=0.3))
    text = json.dumps(fit.to_dict())
    again = NgrFit.from_dict(json.loads(text))
    assert again == fit
    assert isinstance(again.models, tuple)
    assert isinstance(again.a_models, tuple)
    assert again.fit_ts.tzinfo is not None


def test_to_dict_uses_plain_types() -> None:
    d = _hand_fit().to_dict()
    assert d["models"] == ["gfs", "ecmwf"]
    assert d["train_start"] == "2025-01-01"
    assert isinstance(d["a0"], float)
    assert isinstance(d["n_days"], int)


def test_fit_beats_raw_mean_crps() -> None:
    features = _synthetic(1500, seed=12, b1=0.5)
    train, test = features.iloc[:1000], features.iloc[1000:]
    fit = _fit(train)
    mu, sigma = fit.predict(test)
    y = test["cli_high_f"].to_numpy()
    fitted = crps_normal(y, mu, sigma).mean()
    raw = crps_normal(y, test["xbar"].to_numpy(), np.full(len(test), 3.0)).mean()
    assert fitted < raw


def test_analytic_gradient_matches_finite_differences() -> None:
    from scipy.optimize import check_grad  # type: ignore[import-untyped]

    from kweather.model.ngr import _design, _objective

    features = _synthetic(200, seed=13, b1=0.4)
    x, z, y = _design(features, list(MODELS))
    rng = np.random.default_rng(0)
    for _ in range(3):
        theta = np.concatenate([rng.normal(0.0, 0.3, x.shape[1]), rng.normal(0.0, 0.3, 2)])
        err = check_grad(
            lambda t: _objective(t, x, z, y, 1e-3)[0],
            lambda t: _objective(t, x, z, y, 1e-3)[1],
            theta,
        )
        assert err < 1e-4 * max(1.0, float(np.abs(_objective(theta, x, z, y, 1e-3)[1]).max()))
