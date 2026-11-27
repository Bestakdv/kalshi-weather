from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from kweather.evaluation.scores import (
    LOG_LOSS_CLIP,
    brier_multi,
    crps_gaussian,
    log_loss,
    rps,
    skill_score,
)


def test_log_loss_clip_bounds() -> None:
    assert LOG_LOSS_CLIP == (0.005, 0.995)


def test_log_loss_of_half_is_log_two() -> None:
    # -log(0.5) = 0.693147...
    assert log_loss(0.5) == pytest.approx(math.log(2))


def test_log_loss_zero_probability_is_clipped() -> None:
    # p = 0 -> clip to 0.005 -> -log(0.005) = 5.298317...
    out = log_loss([0.0, 1.0])
    assert out[0] == pytest.approx(5.298317366548036)
    # p = 1 -> clip to 0.995 -> -log(0.995) = 0.0050125...
    assert out[1] == pytest.approx(0.005012541823544286)
    assert np.all(np.isfinite(out))


def test_log_loss_is_elementwise() -> None:
    out = log_loss([[0.5, 0.25], [0.1, 0.9]])
    assert out.shape == (2, 2)
    assert out[0, 1] == pytest.approx(-math.log(0.25))


def test_brier_multi_hand_value() -> None:
    # (0.2-0)^2 + (0.5-1)^2 + (0.3-0)^2 = 0.04 + 0.25 + 0.09 = 0.38
    assert brier_multi([0.2, 0.5, 0.3], 1) == pytest.approx(0.38)


def test_brier_multi_perfect_forecast_is_zero() -> None:
    assert brier_multi([0.0, 0.0, 1.0, 0.0], 2) == 0.0


def test_brier_multi_rejects_bad_outcome() -> None:
    with pytest.raises(ValueError):
        brier_multi([0.5, 0.5], 2)
    with pytest.raises(ValueError):
        brier_multi([0.5, 0.5], -1)


def test_rps_hand_value() -> None:
    # cumulative P = [0.2, 0.7], O = [0, 1] (last category dropped, always 1 vs 1)
    # ((0.2-0)^2 + (0.7-1)^2) / (3-1) = (0.04 + 0.09) / 2 = 0.065
    assert rps([0.2, 0.5, 0.3], 1) == pytest.approx(0.065)


def test_rps_penalizes_distance() -> None:
    # all mass on bracket 0, outcome 3 of k=4: cumulative P = [1, 1, 1], O = [0, 0, 0]
    # (1 + 1 + 1) / 3 = 1.0; outcome 1: P = [1,1,1], O = [0,1,1] -> 1/3
    assert rps([1.0, 0.0, 0.0, 0.0], 3) == pytest.approx(1.0)
    assert rps([1.0, 0.0, 0.0, 0.0], 1) == pytest.approx(1.0 / 3.0)


def test_rps_two_categories_equals_half_brier() -> None:
    # k = 2: RPS = (p0 - o0)^2, Brier = 2 (p0 - o0)^2
    assert rps([0.3, 0.7], 0) == pytest.approx(0.49)
    assert brier_multi([0.3, 0.7], 0) == pytest.approx(0.98)


def test_rps_needs_two_categories() -> None:
    with pytest.raises(ValueError):
        rps([1.0], 0)


def test_crps_gaussian_at_mean() -> None:
    # z = 0: sigma * (0 + 2 phi(0) - 1/sqrt(pi)) = 2*0.398942 - 0.564190 = 0.233695
    out = crps_gaussian([0.0, 5.0], [0.0, 5.0], [1.0, 2.0])
    assert out[0] == pytest.approx(0.23369497725510913)
    # scales linearly with sigma
    assert out[1] == pytest.approx(2 * 0.23369497725510913)


def test_crps_gaussian_matches_numeric_integral() -> None:
    # CRPS = integral (F(x) - 1{x >= y})^2 dx, here y = 1, N(0, 1)
    def integrand(x: float) -> float:
        return float((stats.norm.cdf(x) - (x >= 1.0)) ** 2)

    expected = integrate.quad(integrand, -20, 1)[0] + integrate.quad(integrand, 1, 20)[0]
    assert crps_gaussian(1.0, 0.0, 1.0) == pytest.approx(expected, rel=1e-8)


def test_skill_score_hand_value() -> None:
    # 1 - mean([0.1, 0.3]) / mean([0.4, 0.4]) = 1 - 0.2 / 0.4 = 0.5
    assert skill_score([0.1, 0.3], [0.4, 0.4]) == pytest.approx(0.5)


def test_skill_score_negative_when_worse() -> None:
    # 1 - 0.6 / 0.4 = -0.5
    assert skill_score([0.6], [0.4]) == pytest.approx(-0.5)


def test_skill_score_zero_reference_is_nan() -> None:
    assert math.isnan(skill_score([0.1], [0.0]))
