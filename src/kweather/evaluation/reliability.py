"""Calibration diagnostics: reliability tables, consistency bars and PIT values."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.typing import ArrayLike
from scipy import special  # type: ignore[import-untyped]


def quantile_edges(p: ArrayLike, n_bins: int = 10) -> npt.NDArray[np.float64]:
    """Bin edges at the 0, 1/n_bins, ..., 1 quantiles of p, with duplicate edges merged.

    Quantiles use the inverted-CDF rule, so every edge is an observed value. Combined with
    the bins of `assign_bins` this guarantees no bin is empty, though ties can leave fewer
    than n_bins bins. A constant p gives the single bin [v, v].
    """
    pa = np.asarray(p, dtype=np.float64).ravel()
    if pa.size == 0:
        raise ValueError("empty forecast array")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    edges = np.unique(np.quantile(pa, np.linspace(0, 1, n_bins + 1), method="inverted_cdf"))
    if edges.size == 1:
        edges = np.repeat(edges, 2)
    return np.asarray(edges, dtype=np.float64)


def assign_bins(p: ArrayLike, edges: ArrayLike) -> npt.NDArray[np.intp]:
    """Bin index per forecast: [e0, e1], (e1, e2], ..., (e_{m-1}, e_m].

    Values below e0 or above e_m go to the first or last bin.
    """
    e = np.asarray(edges, dtype=np.float64).ravel()
    n_bins = max(e.size - 1, 1)
    idx = np.searchsorted(e, np.asarray(p, dtype=np.float64).ravel(), side="left") - 1
    return np.asarray(np.clip(idx, 0, n_bins - 1), dtype=np.intp)


def reliability_table(p: ArrayLike, y: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Observed frequency per quantile bin of the forecast probability.

    Columns: bin, p_lo, p_hi (bin edges), p_mean, obs_freq, n. The edges from
    `quantile_edges` are also stored in `df.attrs["edges"]` for `consistency_bars`.
    """
    pa = np.asarray(p, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if pa.size != ya.size:
        raise ValueError("p and y must have the same length")
    edges = quantile_edges(pa, n_bins)
    bins = assign_bins(pa, edges)
    m = edges.size - 1
    n = np.bincount(bins, minlength=m)
    keep = n > 0
    p_sum = np.bincount(bins, weights=pa, minlength=m)
    y_sum = np.bincount(bins, weights=ya, minlength=m)
    df = pd.DataFrame(
        {
            "bin": np.arange(m)[keep],
            "p_lo": edges[:-1][keep],
            "p_hi": edges[1:][keep],
            "p_mean": p_sum[keep] / n[keep],
            "obs_freq": y_sum[keep] / n[keep],
            "n": n[keep],
        }
    )
    df.attrs["edges"] = edges
    return df


def consistency_bars(
    p: ArrayLike,
    groups: ArrayLike,
    bin_edges: ArrayLike,
    *,
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Bröcker & Smith (2007) consistency bars, resampling whole groups (city-days).

    Each resample draws groups with replacement, draws y* ~ Bernoulli(p) independently for
    every resampled forecast, and recomputes the observed frequency per bin. Columns: bin,
    lo, hi (the alpha/2 and 1 - alpha/2 quantiles; NaN for a bin that is never filled).
    """
    pa = np.asarray(p, dtype=np.float64).ravel()
    ga = np.asarray(groups).ravel()
    if pa.size != ga.size:
        raise ValueError("p and groups must have the same length")
    edges = np.asarray(bin_edges, dtype=np.float64).ravel()
    m = max(edges.size - 1, 1)
    bins = assign_bins(pa, edges)
    _, codes = np.unique(ga, return_inverse=True)
    n_groups = int(codes.max()) + 1

    rng = np.random.default_rng(seed)
    freq = np.full((n_resamples, m), np.nan)
    for r in range(n_resamples):
        group_counts = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        copies = group_counts[codes]  # how many times each row was drawn
        hits = rng.binomial(copies, pa)  # sum of `copies` Bernoulli(p) draws
        n_bin = np.bincount(bins, weights=copies, minlength=m)
        hit_bin = np.bincount(bins, weights=hits, minlength=m)
        np.divide(hit_bin, n_bin, out=freq[r], where=n_bin > 0)

    lo = np.full(m, np.nan)
    hi = np.full(m, np.nan)
    filled = ~np.all(np.isnan(freq), axis=0)
    if filled.any():
        q = np.nanquantile(freq[:, filled], [alpha / 2, 1 - alpha / 2], axis=0)
        lo[filled], hi[filled] = q[0], q[1]
    return pd.DataFrame({"bin": np.arange(m), "lo": lo, "hi": hi})


def randomized_pit(
    cdf_below: ArrayLike, cdf_at: ArrayLike, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Randomized PIT for discrete outcomes: u = F(y-) + V (F(y) - F(y-)), V ~ U(0, 1)."""
    lo = np.asarray(cdf_below, dtype=np.float64)
    hi = np.asarray(cdf_at, dtype=np.float64)
    if np.any(hi < lo):
        raise ValueError("cdf_at must be >= cdf_below")
    v = np.random.default_rng(seed).uniform(size=np.broadcast(lo, hi).shape)
    return np.asarray(lo + v * (hi - lo), dtype=np.float64)


def pit_gaussian_integer(
    y: ArrayLike, mu: ArrayLike, sigma: ArrayLike, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Randomized PIT of integer y under N(mu, sigma^2) rounded to the nearest integer."""
    ya = np.asarray(y, dtype=np.float64)
    ma = np.asarray(mu, dtype=np.float64)
    sa = np.asarray(sigma, dtype=np.float64)
    below = special.ndtr((ya - 0.5 - ma) / sa)
    at = special.ndtr((ya + 0.5 - ma) / sa)
    return randomized_pit(below, at, seed=seed)


def pit_histogram(u: ArrayLike, n_bins: int = 10) -> npt.NDArray[np.int64]:
    """Counts of u in n_bins equal bins on [0, 1] (1.0 falls in the last bin)."""
    counts, _ = np.histogram(np.asarray(u, dtype=np.float64), bins=n_bins, range=(0.0, 1.0))
    return np.asarray(counts, dtype=np.int64)
