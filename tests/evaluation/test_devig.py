from __future__ import annotations

import math

import numpy as np
import pytest

from kweather.evaluation.devig import mid, power, proportional, scoring_mid

GOLDEN = (math.sqrt(5) - 1) / 2  # 0.6180339887...


def test_mid_is_average_of_bid_and_ask() -> None:
    # (0.40 + 0.44) / 2 = 0.42
    assert mid(0.40, 0.44) == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("bid", "ask"),
    [
        (None, 0.44),  # missing bid
        (0.40, None),  # missing ask
        (0.0, 0.05),  # no bid
        (0.95, 1.0),  # no offer
        (0.45, 0.45),  # locked
        (0.50, 0.45),  # crossed
    ],
)
def test_mid_none_for_one_sided_or_crossed_book(bid: float | None, ask: float | None) -> None:
    assert mid(bid, ask) is None


def test_scoring_mid_matches_mid_on_a_two_sided_book() -> None:
    assert scoring_mid(0.40, 0.44) == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("bid", "ask", "expected"),
    [
        (0.0, 0.01, 0.005),  # dead tail: no bid, 1c offer
        (None, 0.04, 0.02),  # missing bid counts as 0
        (0.97, 1.0, 0.985),  # no offer: ask counts as 100c
        (0.97, None, 0.985),  # missing ask counts as 100c
    ],
)
def test_scoring_mid_fills_a_missing_side_with_its_limit(
    bid: float | None, ask: float | None, expected: float
) -> None:
    assert scoring_mid(bid, ask) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("bid", "ask"),
    [
        (None, None),  # no candle
        (0.0, 1.0),  # empty book
        (0.45, 0.45),  # locked
        (0.50, 0.45),  # crossed
    ],
)
def test_scoring_mid_none_for_empty_or_crossed_book(bid: float | None, ask: float | None) -> None:
    assert scoring_mid(bid, ask) is None


def test_proportional_normalizes_by_sum() -> None:
    # sum = 0.5 -> [0.1, 0.2, 0.2] / 0.5 = [0.2, 0.4, 0.4]
    out = proportional([0.1, 0.2, 0.2])
    assert out is not None
    np.testing.assert_allclose(out, [0.2, 0.4, 0.4])


def test_proportional_none_when_a_mid_is_missing() -> None:
    assert proportional([0.3, None, 0.5]) is None


def test_proportional_none_when_sum_is_zero() -> None:
    assert proportional([0.0, 0.0]) is None


def test_power_sum_below_one_finds_k_below_one() -> None:
    # 0.25^k + 0.5^k = 1; with x = 0.5^k: x^2 + x - 1 = 0 -> x = (sqrt5 - 1)/2 = 0.618034
    # k = ln(0.618034)/ln(0.5) = 0.694 < 1 -> [x^2, x] = [0.381966, 0.618034]
    out = power([0.25, 0.5])
    assert out is not None
    np.testing.assert_allclose(out, [GOLDEN**2, GOLDEN], atol=1e-10)
    assert abs(out.sum() - 1.0) < 1e-9


def test_power_sum_above_one_finds_k_above_one() -> None:
    # 0.81^k + 0.9^k = 1; with x = 0.9^k: x^2 + x - 1 = 0 -> same x = 0.618034
    # k = ln(0.618034)/ln(0.9) = 4.57 > 1. Proportional would give [0.4737, 0.5263].
    out = power([0.81, 0.9])
    assert out is not None
    np.testing.assert_allclose(out, [GOLDEN**2, GOLDEN], atol=1e-10)
    assert abs(out.sum() - 1.0) < 1e-9


def test_power_symmetric_mids_split_evenly() -> None:
    # 2 * 0.3^k = 1 -> k = ln(0.5)/ln(0.3) = 0.5757 -> [0.5, 0.5]
    out = power([0.3, 0.3])
    assert out is not None
    np.testing.assert_allclose(out, [0.5, 0.5], atol=1e-10)


def test_power_sum_equal_one_is_identity() -> None:
    out = power([0.2, 0.3, 0.5])
    assert out is not None
    np.testing.assert_allclose(out, [0.2, 0.3, 0.5], atol=1e-12)


def test_power_handles_zero_mids() -> None:
    # 0^k = 0 for k > 0; the rest solve 0.25^k + 0.5^k = 1 as above
    out = power([0.0, 0.25, 0.5, 0.0])
    assert out is not None
    np.testing.assert_allclose(out, [0.0, GOLDEN**2, GOLDEN, 0.0], atol=1e-10)


def test_power_single_positive_mid_gets_all_mass() -> None:
    # limit k -> 0: 0.4^k -> 1
    out = power([0.0, 0.4, 0.0])
    assert out is not None
    np.testing.assert_allclose(out, [0.0, 1.0, 0.0])


def test_power_none_when_missing_or_all_zero() -> None:
    assert power([0.3, None]) is None
    assert power([0.0, 0.0, 0.0]) is None


def test_power_many_brackets_sums_to_one() -> None:
    mids = [0.01, 0.03, 0.08, 0.2, 0.33, 0.24, 0.1, 0.04, 0.015, 0.005]  # sum 1.05
    out = power(mids)
    assert out is not None
    assert abs(out.sum() - 1.0) < 1e-9
    # x^k is monotone, so the ranking of brackets is unchanged
    assert np.array_equal(np.argsort(out), np.argsort(mids))


def test_power_rejects_mid_out_of_range() -> None:
    with pytest.raises(ValueError):
        power([1.0, 0.2])
    with pytest.raises(ValueError):
        power([-0.1, 0.2])
