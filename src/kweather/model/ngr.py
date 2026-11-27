"""Nonhomogeneous Gaussian regression (EMOS) fitted by minimum CRPS."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize  # type: ignore[import-untyped]
from scipy.special import ndtr  # type: ignore[import-untyped]

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SIGMA_LIMIT = 10.0  # keeps exp() finite while the optimizer explores
_SPREAD_OFFSET = 0.5  # log(s + 0.5) stays finite when every model agrees


def _cdf(w: np.ndarray) -> np.ndarray:
    return np.asarray(ndtr(w), dtype=float)


def crps_normal(y: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Closed-form CRPS of Normal(mu, sigma) at observation y (Gneiting et al. 2005)."""
    y_a = np.asarray(y, dtype=float)
    mu_a = np.asarray(mu, dtype=float)
    sigma_a = np.asarray(sigma, dtype=float)
    w = (y_a - mu_a) / sigma_a
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * w * w)
    return np.asarray(sigma_a * (w * (2.0 * _cdf(w) - 1.0) + 2.0 * pdf - _INV_SQRT_PI))


def _design(
    features: pd.DataFrame, models: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean design matrix [1, tmax_m..., sin, cos, bias], log-spread z, and target y."""
    n = len(features)
    xbar = features["xbar"].to_numpy(dtype=float)
    cols = [np.ones(n)]
    for m in models:
        if f"tmax_{m}" in features:
            v = features[f"tmax_{m}"].to_numpy(dtype=float)
        else:
            v = np.full(n, np.nan)
        cols.append(np.where(np.isfinite(v), v, xbar))
    cols += [features[c].to_numpy(dtype=float) for c in ("sin_doy", "cos_doy", "bias_r")]
    x = np.column_stack(cols)
    z = np.log(features["s"].to_numpy(dtype=float) + _SPREAD_OFFSET)
    if "cli_high_f" in features:
        y = features["cli_high_f"].to_numpy(dtype=float)
    else:
        y = np.full(n, np.nan)
    return x, z, y


def _objective(
    theta: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    ridge: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Mean CRPS plus ridge on the non-intercept mean coefficients, and its gradient.

    theta = [a (one per column of x), b0, b1]. ridge is a scalar or one weight per a[1:].
    """
    p = x.shape[1]
    a = theta[:p]
    b0, b1 = theta[p], theta[p + 1]
    raw_log_sigma = b0 + b1 * z
    log_sigma = np.clip(raw_log_sigma, -_LOG_SIGMA_LIMIT, _LOG_SIGMA_LIMIT)
    sigma = np.exp(log_sigma)
    w = (y - x @ a) / sigma
    cdf = _cdf(w)
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * w * w)
    crps = sigma * (w * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)
    n = len(y)
    penalty_w = np.broadcast_to(np.asarray(ridge, dtype=float), (p - 1,))
    value = float(crps.mean() + np.sum(penalty_w * a[1:] ** 2))

    d_mu = 1.0 - 2.0 * cdf  # dCRPS/dmu
    d_log_sigma = sigma * (2.0 * pdf - _INV_SQRT_PI)  # dCRPS/dlog(sigma)
    d_log_sigma = np.where(raw_log_sigma == log_sigma, d_log_sigma, 0.0)
    grad = np.empty(p + 2)
    grad[:p] = x.T @ d_mu / n
    grad[1:p] += 2.0 * penalty_w * a[1:]
    grad[p] = d_log_sigma.mean()
    grad[p + 1] = (d_log_sigma * z).mean()
    return value, grad


@dataclass(frozen=True)
class NgrFit:
    """Fitted NGR coefficients for one station and decision type."""

    icao: str
    decision: str
    models: tuple[str, ...]
    a0: float
    a_models: tuple[float, ...]
    a_sin: float
    a_cos: float
    a_bias: float
    b0: float
    b1: float
    sigma_floor_f: float
    n_days: int
    train_start: date
    train_end: date
    fit_ts: datetime

    def _a(self) -> np.ndarray:
        return np.array([self.a0, *self.a_models, self.a_sin, self.a_cos, self.a_bias])

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mu and floored sigma; NaN for rows with fewer than two models."""
        x, z, _ = _design(features, self.models)
        mu = x @ self._a()
        sigma = np.maximum(np.exp(self.b0 + self.b1 * z), self.sigma_floor_f)
        n_models = features["n_models"].to_numpy(dtype=float)
        ok = n_models >= 2
        return np.where(ok, mu, np.nan), np.where(ok, sigma, np.nan)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation."""
        return {
            "icao": self.icao,
            "decision": self.decision,
            "models": list(self.models),
            "a0": float(self.a0),
            "a_models": [float(v) for v in self.a_models],
            "a_sin": float(self.a_sin),
            "a_cos": float(self.a_cos),
            "a_bias": float(self.a_bias),
            "b0": float(self.b0),
            "b1": float(self.b1),
            "sigma_floor_f": float(self.sigma_floor_f),
            "n_days": int(self.n_days),
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "fit_ts": self.fit_ts.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NgrFit:
        """Inverse of to_dict."""
        return cls(
            icao=str(d["icao"]),
            decision=str(d["decision"]),
            models=tuple(str(m) for m in d["models"]),
            a0=float(d["a0"]),
            a_models=tuple(float(v) for v in d["a_models"]),
            a_sin=float(d["a_sin"]),
            a_cos=float(d["a_cos"]),
            a_bias=float(d["a_bias"]),
            b0=float(d["b0"]),
            b1=float(d["b1"]),
            sigma_floor_f=float(d["sigma_floor_f"]),
            n_days=int(d["n_days"]),
            train_start=date.fromisoformat(d["train_start"]),
            train_end=date.fromisoformat(d["train_end"]),
            fit_ts=datetime.fromisoformat(d["fit_ts"]),
        )


def fit_ngr(
    features: pd.DataFrame,
    models: Sequence[str],
    *,
    icao: str,
    decision: str,
    sigma_floor_f: float,
    min_training_days: int,
    fit_ts: datetime,
    ridge: float = 1e-3,
) -> NgrFit | None:
    """Fit NGR by minimum mean CRPS; None when there are too few usable days."""
    x_all, z_all, y_all = _design(features, models)
    n_models = features["n_models"].to_numpy(dtype=float)
    use = np.isfinite(y_all) & (n_models >= 2) & np.isfinite(x_all).all(axis=1) & np.isfinite(z_all)
    n_days = int(use.sum())
    if n_days < min_training_days or n_days == 0:
        return None
    x, z, y = x_all[use], z_all[use], y_all[use]

    # Optimize on centred, scaled columns for conditioning; the ridge is rescaled so the
    # penalty is the same as on the original coefficients.
    mean = x[:, 1:].mean(axis=0)
    scale = x[:, 1:].std(axis=0)
    scale[scale == 0.0] = 1.0
    xs = np.column_stack([np.ones(len(y)), (x[:, 1:] - mean) / scale])
    z_mean = float(z.mean())
    zc = z - z_mean
    ridge_w = ridge / scale**2

    a_start, *_ = np.linalg.lstsq(xs, y, rcond=None)
    resid_sd = float(np.std(y - xs @ a_start))
    theta0 = np.concatenate([a_start, [math.log(max(resid_sd, 1e-3)), 0.0]])
    result = minimize(
        _objective,
        theta0,
        args=(xs, zc, y, ridge_w),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000},
    )
    theta = np.asarray(result.x, dtype=float)
    if not np.isfinite(theta).all():
        theta = theta0

    p = xs.shape[1]
    a_scaled = theta[1:p] / scale
    a0 = float(theta[0] - a_scaled @ mean)
    b1 = float(theta[p + 1])
    b0 = float(theta[p] - b1 * z_mean)
    n_m = len(models)
    dates = features.loc[use, "climate_date"]
    return NgrFit(
        icao=icao,
        decision=decision,
        models=tuple(models),
        a0=a0,
        a_models=tuple(float(v) for v in a_scaled[:n_m]),
        a_sin=float(a_scaled[n_m]),
        a_cos=float(a_scaled[n_m + 1]),
        a_bias=float(a_scaled[n_m + 2]),
        b0=b0,
        b1=b1,
        sigma_floor_f=float(sigma_floor_f),
        n_days=n_days,
        train_start=min(dates),
        train_end=max(dates),
        fit_ts=fit_ts,
    )
