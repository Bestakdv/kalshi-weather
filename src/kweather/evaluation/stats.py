"""Significance tests for paired forecast comparisons."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike
from scipy import stats as sps  # type: ignore[import-untyped]


def diebold_mariano(d: ArrayLike, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    d is the daily loss difference series (model - market), in date order. The long-run
    variance uses autocovariances up to lag h - 1; if that sum is not positive (possible
    for h > 1) it falls back to the lag-0 variance. Returns (statistic, two-sided p) with
    p from Student-t on n - 1 df. A constant series returns (0.0, 1.0) when it is 0 and
    (+-inf, 0.0) otherwise.
    """
    x = np.asarray(d, dtype=np.float64).ravel()
    n = x.size
    if n < 2:
        raise ValueError("Diebold-Mariano needs at least two observations")
    if h < 1:
        raise ValueError("h must be >= 1")
    if np.all(x == x[0]):
        if x[0] == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, float(x[0])), 0.0

    mean = float(x.mean())
    dev = x - mean
    gamma0 = float(dev @ dev) / n
    lrv = gamma0 + 2.0 * sum(float(dev[j:] @ dev[:-j]) / n for j in range(1, min(h, n)))
    if lrv <= 0.0:
        lrv = gamma0
    dm = mean / math.sqrt(lrv / n)
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2.0 * float(sps.t.sf(abs(stat), df=n - 1))
    return stat, p


def _block_starts(
    rng: np.random.Generator, n: int, block: int, n_resamples: int
) -> npt.NDArray[np.intp]:
    """Indices (n_resamples, n) of circular moving blocks, truncated to length n."""
    block = max(1, min(block, n))
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return np.asarray(idx.reshape(n_resamples, n_blocks * block)[:, :n], dtype=np.intp)


def block_bootstrap_ci(
    d: ArrayLike,
    *,
    block: int = 7,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of d with a percentile CI from a circular moving-block bootstrap.

    Each resample strings together random blocks of `block` consecutive observations
    (wrapping from the end back to the start) and keeps the first n values. A block longer
    than the series is shortened to n. Returns (mean, lo, hi).
    """
    x = np.asarray(d, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("empty series")
    rng = np.random.default_rng(seed)
    means = x[_block_starts(rng, x.size, block, n_resamples)].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def edge_slope(
    x: ArrayLike,
    y: ArrayLike,
    dates: ArrayLike,
    *,
    block: int = 7,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """OLS slope (with intercept) of y on x, with a date-block bootstrap percentile CI.

    The bootstrap resamples circular blocks of consecutive dates from the sorted unique
    dates (consecutive in that list, so calendar gaps are skipped) and keeps every row of
    each drawn date. Returns (slope, lo, hi).
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    da = np.asarray(dates).ravel()
    if not xa.size == ya.size == da.size:
        raise ValueError("x, y and dates must have the same length")
    _, codes = np.unique(da, return_inverse=True)
    n_dates = int(codes.max()) + 1

    # Per-date sufficient statistics: rows, sum x, sum y, sum x^2, sum xy.
    suff = np.stack(
        [np.bincount(codes, weights=w, minlength=n_dates) for w in (None, xa, ya, xa**2, xa * ya)],
        axis=1,
    )
    slope = float(_slope_from_sums(suff.sum(axis=0, keepdims=True))[0])
    if not math.isfinite(slope):
        raise ValueError("x has zero variance; slope undefined")

    rng = np.random.default_rng(seed)
    idx = _block_starts(rng, n_dates, block, n_resamples)
    counts = np.zeros((n_resamples, n_dates))
    np.add.at(counts, (np.arange(n_resamples)[:, None], idx), 1.0)
    boot = _slope_from_sums(np.asarray(counts @ suff, dtype=np.float64))
    lo, hi = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2])
    return slope, float(lo), float(hi)


def _slope_from_sums(sums: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """OLS slopes from rows of (n, Sx, Sy, Sxx, Sxy); NaN where x has no spread."""
    n, sx, sy, sxx, sxy = sums.T
    cov = sxy - sx * sy / n
    var = sxx - sx**2 / n
    # Relative tolerance so float noise in a constant x does not yield a huge slope.
    ok = var > 1e-12 * np.maximum(sxx, 1e-300)
    out = np.full(n.shape, np.nan)
    np.divide(cov, var, out=out, where=ok)
    return out
