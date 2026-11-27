from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from kweather.markets.rules import Bracket, bracket_bounds
from kweather.model.brackets import NonTilingError, bracket_probs, check_tiling

EVENT = [Bracket(None, 47), Bracket(48, 49), Bracket(50, 51), Bracket(52, None)]


def _phi_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_check_tiling_returns_sorted_copy() -> None:
    shuffled = [EVENT[2], EVENT[0], EVENT[3], EVENT[1]]
    assert check_tiling(shuffled) == EVENT
    assert shuffled[0] == EVENT[2]


def test_check_tiling_accepts_two_tails_only() -> None:
    assert check_tiling([Bracket(50, None), Bracket(None, 49)]) == [
        Bracket(None, 49),
        Bracket(50, None),
    ]


def test_check_tiling_rejects_gap() -> None:
    with pytest.raises(NonTilingError):
        check_tiling([Bracket(None, 47), Bracket(49, 50), Bracket(51, None)])


def test_check_tiling_rejects_overlap() -> None:
    with pytest.raises(NonTilingError):
        check_tiling([Bracket(None, 48), Bracket(48, 49), Bracket(50, None)])


def test_check_tiling_rejects_missing_tail() -> None:
    with pytest.raises(NonTilingError):
        check_tiling([Bracket(None, 47), Bracket(48, 49)])
    with pytest.raises(NonTilingError):
        check_tiling([Bracket(48, 49), Bracket(50, None)])


def test_check_tiling_rejects_two_lower_tails() -> None:
    with pytest.raises(NonTilingError):
        check_tiling([Bracket(None, 47), Bracket(None, 49), Bracket(50, None)])


def test_check_tiling_rejects_empty() -> None:
    with pytest.raises(NonTilingError):
        check_tiling([])


def test_non_tiling_error_is_value_error() -> None:
    assert issubclass(NonTilingError, ValueError)


def test_bracket_probs_hand_computed_case() -> None:
    # mu = 50, sigma = 2: z edges at -1.25, -0.25, 0.75.
    probs = bracket_probs(50.0, 2.0, EVENT)
    expected = [0.1056498, 0.2956439, 0.3720791, 0.2266274]
    np.testing.assert_allclose(probs, expected, atol=1e-6)


def test_bracket_probs_keeps_input_order() -> None:
    shuffled = [EVENT[3], EVENT[1], EVENT[0], EVENT[2]]
    probs = bracket_probs(50.0, 2.0, shuffled)
    np.testing.assert_allclose(probs, [0.2266274, 0.2956439, 0.1056498, 0.3720791], atol=1e-6)


def test_bracket_probs_sum_to_one_over_grid() -> None:
    event = [Bracket(None, 40), *[Bracket(k, k + 1) for k in range(41, 61, 2)], Bracket(61, None)]
    for mu in np.linspace(-40.0, 140.0, 37):
        for sigma in (0.05, 0.5, 1.0, 2.5, 7.0, 40.0):
            probs = bracket_probs(float(mu), sigma, event)
            assert not np.isnan(probs).any()
            assert ((probs >= 0.0) & (probs <= 1.0)).all()
            assert abs(probs.sum() - 1.0) <= 1e-9


@pytest.mark.parametrize(("mu", "tail"), [(1000.0, -1), (-1000.0, 0), (120.0, -1), (-20.0, 0)])
def test_bracket_probs_far_mu_puts_mass_in_tail(mu: float, tail: int) -> None:
    probs = bracket_probs(mu, 1.5, EVENT)
    assert not np.isnan(probs).any()
    assert probs[tail] == pytest.approx(1.0, abs=1e-12)


def test_bracket_probs_upper_tail_keeps_precision_far_below() -> None:
    # Far below, the upper tail is tiny but must not round to zero.
    probs = bracket_probs(30.0, 2.0, EVENT)
    expected = 0.5 * math.erfc((52 - 0.5 - 30.0) / 2.0 / math.sqrt(2.0))
    assert probs[-1] > 0.0
    assert probs[-1] == pytest.approx(expected, rel=1e-9)


def test_bracket_probs_spec_greater_example() -> None:
    bracket = bracket_bounds("greater", Decimal(56), None)  # T56 = 57 or above
    assert bracket == Bracket(57, None)
    p = bracket_probs(55.0, 2.0, [Bracket(None, 56), bracket])
    assert p[1] == pytest.approx(1.0 - _phi_cdf((56 + 0.5 - 55.0) / 2.0), abs=1e-12)


def test_bracket_probs_spec_less_example() -> None:
    bracket = bracket_bounds("less", None, Decimal(49))  # T49 = 48 or below
    assert bracket == Bracket(None, 48)
    p = bracket_probs(50.0, 2.0, [bracket, Bracket(49, None)])
    assert p[0] == pytest.approx(_phi_cdf((49 - 0.5 - 50.0) / 2.0), abs=1e-12)


def test_bracket_probs_spec_between_example() -> None:
    bracket = bracket_bounds("between", Decimal(51), Decimal(52))  # B51.5 = 51 to 52
    assert bracket == Bracket(51, 52)
    p = bracket_probs(51.0, 2.0, [Bracket(None, 50), bracket, Bracket(53, None)])
    expected = _phi_cdf((52 + 0.5 - 51.0) / 2.0) - _phi_cdf((51 - 0.5 - 51.0) / 2.0)
    assert p[1] == pytest.approx(expected, abs=1e-12)


def test_bracket_probs_rejects_non_tiling() -> None:
    with pytest.raises(NonTilingError):
        bracket_probs(50.0, 2.0, [Bracket(None, 47), Bracket(49, None)])


def test_bracket_probs_rejects_bad_sigma() -> None:
    with pytest.raises(ValueError):
        bracket_probs(50.0, 0.0, EVENT)
    with pytest.raises(ValueError):
        bracket_probs(float("nan"), 1.0, EVENT)
