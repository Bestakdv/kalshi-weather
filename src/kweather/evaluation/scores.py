"""Proper scoring rules for bracket and Gaussian forecasts (lower is better)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike
from scipy import special  # type: ignore[import-untyped]

LOG_LOSS_CLIP: tuple[float, float] = (0.005, 0.995)

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def log_loss(p_verifying: ArrayLike) -> npt.NDArray[np.float64]:
    """-log p of the verifying bracket, elementwise, with p clipped to LOG_LOSS_CLIP."""
    p = np.clip(np.asarray(p_verifying, dtype=float), *LOG_LOSS_CLIP)
    return np.asarray(-np.log(p), dtype=np.float64)


def _one_forecast(probs: ArrayLike, outcome: int) -> npt.NDArray[np.float64]:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("probs must be a 1-D array of bracket probabilities")
    if not 0 <= outcome < p.size:
        raise ValueError(f"outcome {outcome} out of range for {p.size} brackets")
    return p


def brier_multi(probs: ArrayLike, outcome: int) -> float:
    """Multi-category Brier score: sum_j (p_j - 1[j == outcome])^2, range [0, 2]."""
    p = _one_forecast(probs, outcome)
    o = np.zeros_like(p)
    o[outcome] = 1.0
    return float(np.sum((p - o) ** 2))


def rps(probs: ArrayLike, outcome: int) -> float:
    """Ranked probability score for ordered brackets (ascending), normalized to [0, 1].

    RPS = sum_{j=1}^{k-1} (P_j - O_j)^2 / (k - 1), where P and O are the cumulative
    forecast and outcome over the first j brackets. The k-th term (always 1 vs 1) is
    dropped, and dividing by k - 1 makes events with different bracket counts comparable.
    """
    p = _one_forecast(probs, outcome)
    k = p.size
    if k < 2:
        raise ValueError("RPS needs at least two brackets")
    cum_p = np.cumsum(p)[:-1]
    cum_o = (np.arange(k - 1) >= outcome).astype(np.float64)
    return float(np.sum((cum_p - cum_o) ** 2) / (k - 1))


def crps_gaussian(y: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> npt.NDArray[np.float64]:
    """Closed-form CRPS of N(mu, sigma^2) at y (Gneiting et al. 2005), elementwise."""
    s = np.asarray(sigma, dtype=np.float64)
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / s
    cdf = special.ndtr(z)
    pdf = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
    return np.asarray(s * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI), dtype=np.float64)


def skill_score(score: ArrayLike, reference: ArrayLike) -> float:
    """1 - mean(score) / mean(reference); NaN when the reference mean is 0."""
    ref = float(np.mean(np.asarray(reference, dtype=np.float64)))
    if ref == 0.0:
        return math.nan
    return 1.0 - float(np.mean(np.asarray(score, dtype=np.float64))) / ref
