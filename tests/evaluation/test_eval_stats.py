from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from kweather.evaluation.stats import block_bootstrap_ci, diebold_mariano, edge_slope


def test_dm_hand_value_h1() -> None:
    # d = [1, 2, 3, 4]: mean 2.5, deviations [-1.5, -0.5, 0.5, 1.5]
    # gamma0 = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
    # DM = 2.5 / sqrt(1.25 / 4) = 4.472136
    # HLN factor sqrt((4 + 1 - 2 + 0) / 4) = sqrt(0.75) -> stat = sqrt(15) = 3.872983
    # t(3) CDF: 1/2 + (1/pi)[(t/sqrt3)/(1 + t^2/3) + atan(t/sqrt3)], t/sqrt3 = sqrt5
    # = 0.5 + (0.372678 + 1.150262)/pi = 0.984766 -> p = 2 * 0.015234 = 0.030466
    stat, p = diebold_mariano([1.0, 2.0, 3.0, 4.0])
    assert stat == pytest.approx(math.sqrt(15))
    assert p == pytest.approx(0.030466291662170977, rel=1e-6)


def test_dm_hand_value_h2() -> None:
    # gamma1 = [(-0.5)(-1.5) + (0.5)(-0.5) + (1.5)(0.5)] / 4 = 1.25 / 4 = 0.3125
    # LRV = 1.25 + 2 * 0.3125 = 1.875 -> DM = 2.5 / sqrt(1.875 / 4) = 3.651484
    # HLN: (4 + 1 - 4 + 2 * 1 / 4) / 4 = 0.375 -> sqrt = 0.612372 -> stat = sqrt(5)
    stat, p = diebold_mariano([1.0, 2.0, 3.0, 4.0], h=2)
    assert stat == pytest.approx(math.sqrt(5))
    assert p == pytest.approx(0.11136715471408383, rel=1e-6)


def test_dm_sign_follows_mean() -> None:
    stat, _ = diebold_mariano([-1.0, -2.0, -3.0, -4.0])
    assert stat == pytest.approx(-math.sqrt(15))


def test_dm_constant_nonzero_differences() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert diebold_mariano([0.1] * 10) == (math.inf, 0.0)
        assert diebold_mariano([-0.1] * 10) == (-math.inf, 0.0)


def test_dm_constant_zero_differences() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert diebold_mariano([0.0] * 10) == (0.0, 1.0)


def test_dm_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        diebold_mariano([1.0])
    with pytest.raises(ValueError):
        diebold_mariano([1.0, 2.0, 3.0], h=0)


def test_bootstrap_fixed_seed_is_reproducible() -> None:
    d = np.random.default_rng(42).normal(0.1, 1.0, size=60)
    first = block_bootstrap_ci(d, seed=7)
    second = block_bootstrap_ci(d, seed=7)
    assert first == second
    assert block_bootstrap_ci(d, seed=8) != first


def test_bootstrap_returns_sample_mean_inside_ci() -> None:
    d = np.random.default_rng(1).normal(0.5, 1.0, size=200)
    mean, lo, hi = block_bootstrap_ci(d)
    assert mean == pytest.approx(d.mean())
    assert lo < mean < hi
    # iid-ish data: width near 2 * 1.96 / sqrt(200) = 0.277
    assert 0.15 < hi - lo < 0.45


def test_bootstrap_constant_series_has_zero_width() -> None:
    assert block_bootstrap_ci([0.25] * 20) == pytest.approx((0.25, 0.25, 0.25))


def test_bootstrap_block_longer_than_series() -> None:
    mean, lo, hi = block_bootstrap_ci([1.0, 2.0, 3.0], block=7, n_resamples=200)
    # circular blocks of the full length always hold every value once -> mean 2
    assert (mean, lo, hi) == pytest.approx((2.0, 2.0, 2.0))


def test_bootstrap_wider_for_autocorrelated_series() -> None:
    # Smooth series: neighbours are alike, so blocks capture more variance than iid.
    t = np.arange(140)
    d = np.sin(2 * np.pi * t / 28)
    _, lo1, hi1 = block_bootstrap_ci(d, block=1)
    _, lo7, hi7 = block_bootstrap_ci(d, block=7)
    assert hi7 - lo7 > hi1 - lo1


def test_edge_slope_hand_value() -> None:
    # x = [0, 1, 2], y = [1, 2, 4]: xbar = 1, ybar = 7/3
    # Sxy = (-1)(-4/3) + 0 + (1)(5/3) = 3, Sxx = 2 -> slope 1.5
    slope, _, _ = edge_slope([0.0, 1.0, 2.0], [1.0, 2.0, 4.0], ["a", "b", "c"])
    assert slope == pytest.approx(1.5)


def test_edge_slope_exact_line_has_zero_width_ci() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=90)
    y = 2.0 * x + 1.0
    dates = np.repeat(np.arange(30), 3)
    assert edge_slope(x, y, dates) == pytest.approx((2.0, 2.0, 2.0))


def test_edge_slope_ci_covers_true_slope_and_is_reproducible() -> None:
    rng = np.random.default_rng(5)
    dates = np.repeat(np.arange("2025-01-01", "2025-05-01", dtype="datetime64[D]"), 8)
    x = rng.normal(0, 0.1, size=dates.size)
    y = 0.8 * x + rng.normal(0, 0.2, size=dates.size)
    order = rng.permutation(dates.size)  # row order must not matter
    first = edge_slope(x[order], y[order], dates[order], seed=11)
    assert first == edge_slope(x[order], y[order], dates[order], seed=11)
    slope, lo, hi = first
    assert lo < 0.8 < hi
    assert lo < slope < hi


def test_edge_slope_rejects_constant_x() -> None:
    with pytest.raises(ValueError):
        edge_slope([0.1, 0.1], [0.0, 1.0], ["a", "b"])
