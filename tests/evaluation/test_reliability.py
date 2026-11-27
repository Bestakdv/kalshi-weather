from __future__ import annotations

import numpy as np
import pytest

from kweather.evaluation.reliability import (
    assign_bins,
    consistency_bars,
    pit_gaussian_integer,
    pit_histogram,
    quantile_edges,
    randomized_pit,
    reliability_table,
)


def test_quantile_edges_are_data_quantiles() -> None:
    # 8 values, 4 bins: inverted-CDF quantiles at 0, .25, .5, .75, 1 -> 0.1, 0.2, 0.4, 0.6, 0.8
    p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    np.testing.assert_allclose(quantile_edges(p, 4), [0.1, 0.2, 0.4, 0.6, 0.8])


def test_quantile_edges_merge_ties() -> None:
    # 6 of 8 values are 0: the 0, .25, .5, .75 quantiles are all 0 and merge into one edge
    p = [0.0] * 6 + [0.5, 0.9]
    edges = quantile_edges(p, 4)
    assert np.all(np.diff(edges) > 0)
    np.testing.assert_allclose(edges, [0.0, 0.9])


def test_assign_bins_right_closed_first_bin_closed() -> None:
    # bins [0, 0.5] and (0.5, 1]; values outside the edges go to the end bins
    edges = np.array([0.0, 0.5, 1.0])
    out = assign_bins([-0.1, 0.0, 0.49, 0.5, 0.51, 1.0, 1.2], edges)
    np.testing.assert_array_equal(out, [0, 0, 0, 0, 1, 1, 1])


def test_reliability_table_hand_values() -> None:
    # edges [0.1, 0.2, 0.4, 0.6, 0.8]; bins [0.1,0.2] (0.2,0.4] (0.4,0.6] (0.6,0.8]
    p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    y = [0, 0, 1, 0, 1, 1, 0, 1]
    df = reliability_table(p, y, n_bins=4)
    assert list(df.columns) == ["bin", "p_lo", "p_hi", "p_mean", "obs_freq", "n"]
    np.testing.assert_array_equal(df["n"], [2, 2, 2, 2])
    # bin 0: p = 0.1, 0.2 -> mean 0.15, y = 0, 0 -> 0
    # bin 1: p = 0.3, 0.4 -> mean 0.35, y = 1, 0 -> 0.5
    # bin 2: p = 0.5, 0.6 -> mean 0.55, y = 1, 1 -> 1
    # bin 3: p = 0.7, 0.8 -> mean 0.75, y = 0, 1 -> 0.5
    np.testing.assert_allclose(df["p_mean"], [0.15, 0.35, 0.55, 0.75])
    np.testing.assert_allclose(df["obs_freq"], [0.0, 0.5, 1.0, 0.5])
    np.testing.assert_allclose(df["p_lo"], [0.1, 0.2, 0.4, 0.6])
    np.testing.assert_allclose(df["p_hi"], [0.2, 0.4, 0.6, 0.8])
    np.testing.assert_allclose(df.attrs["edges"], [0.1, 0.2, 0.4, 0.6, 0.8])


def test_reliability_table_ties_leave_no_empty_bins() -> None:
    p = [0.0] * 50 + list(np.linspace(0.01, 0.99, 50))
    y = [0] * 50 + [1] * 50
    df = reliability_table(p, y, n_bins=10)
    assert (df["n"] > 0).all()
    assert df["n"].sum() == 100


def test_consistency_bars_cover_calibrated_frequency() -> None:
    # 400 groups of 2 rows, p = 0.3 in bin 0 and 0.7 in bin 1, all calibrated.
    # Binomial SE for 400 draws at 0.3: sqrt(0.21/400) = 0.023 -> bar about +-0.045.
    p = np.tile([0.3, 0.7], 400)
    groups = np.repeat(np.arange(400), 2)
    df = consistency_bars(p, groups, [0.0, 0.5, 1.0])
    assert list(df.columns) == ["bin", "lo", "hi"]
    np.testing.assert_array_equal(df["bin"], [0, 1])
    assert (df["lo"] < [0.3, 0.7]).all()
    assert (df["hi"] > [0.3, 0.7]).all()
    assert ((df["hi"] - df["lo"]) < 0.15).all()


def test_consistency_bars_seeded_reproducible() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(size=120)
    groups = np.repeat(np.arange(40), 3)
    edges = quantile_edges(p, 5)
    first = consistency_bars(p, groups, edges, n_resamples=100, seed=4)
    second = consistency_bars(p, groups, edges, n_resamples=100, seed=4)
    assert first.equals(second)
    assert not first.equals(consistency_bars(p, groups, edges, n_resamples=100, seed=5))


def test_randomized_pit_hand_values() -> None:
    # point mass at the observed value -> u = F(y-) exactly; else u in [F(y-), F(y)]
    u = randomized_pit([0.3, 0.2], [0.3, 0.6], seed=1)
    assert u[0] == pytest.approx(0.3)
    assert 0.2 <= u[1] <= 0.6
    np.testing.assert_array_equal(u, randomized_pit([0.3, 0.2], [0.3, 0.6], seed=1))


def test_randomized_pit_rejects_decreasing_cdf() -> None:
    with pytest.raises(ValueError):
        randomized_pit([0.5], [0.4])


def test_pit_gaussian_integer_range() -> None:
    # y = mu, sigma = 1: F(y-) = Phi(-0.5) = 0.308538, F(y) = Phi(0.5) = 0.691462
    u = pit_gaussian_integer([50.0] * 200, [50.0] * 200, [1.0] * 200, seed=2)
    assert u.min() >= 0.3085375387259869
    assert u.max() <= 0.6914624612740131


def test_pit_gaussian_integer_uniform_for_true_model() -> None:
    # latent T ~ N(mu, sigma), y = round(T): exactly the model pit_gaussian_integer assumes
    rng = np.random.default_rng(9)
    n = 20_000
    mu = rng.uniform(30, 90, size=n)
    sigma = rng.uniform(1.0, 4.0, size=n)
    y = np.round(rng.normal(mu, sigma))
    counts = pit_histogram(pit_gaussian_integer(y, mu, sigma, seed=3), n_bins=10)
    # expected 2000 per bin, binomial SD = sqrt(20000 * 0.1 * 0.9) = 42.4; allow ~4 SD
    assert np.all(np.abs(counts - 2000) < 170)


def test_pit_gaussian_integer_detects_biased_model() -> None:
    rng = np.random.default_rng(10)
    n = 5_000
    y = np.round(rng.normal(60.0, 2.0, size=n))
    counts = pit_histogram(pit_gaussian_integer(y, np.full(n, 62.0), np.full(n, 2.0)))
    # model runs 1 sigma warm -> PIT piles up near 0
    assert counts[0] > 3 * counts[-1]


def test_pit_histogram_hand_counts() -> None:
    # 0.05 -> bin 0; 0.15, 0.15 -> bin 1; 0.95 and 1.0 -> bin 9 (right edge included)
    counts = pit_histogram([0.05, 0.15, 0.15, 0.95, 1.0], n_bins=10)
    np.testing.assert_array_equal(counts, [1, 2, 0, 0, 0, 0, 0, 0, 0, 2])
