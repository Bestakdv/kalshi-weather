"""Tests for Kalshi fee math. All expected values are exact Decimals."""

from decimal import Decimal as D

import pytest

from kweather.kalshi_client.fees import all_in_price, maker_fee, taker_fee


@pytest.mark.parametrize(
    ("contracts", "expected"),
    [(1, "0.02"), (10, "0.18"), (100, "1.75")],
)
def test_fee_at_half(contracts: int, expected: str) -> None:
    # 100 * 0.07 * 0.25 = 1.75 exactly (floats give 1.76).
    assert taker_fee(contracts, D("0.50")) == D(expected)


@pytest.mark.parametrize("price", ["0.01", "0.99", "0.10"])
def test_one_contract_extremes_round_up_to_one_cent(price: str) -> None:
    assert taker_fee(1, D(price)) == D("0.01")


@pytest.mark.parametrize(("contracts", "price"), [(1, "0.00"), (1, "1.00"), (0, "0.50")])
def test_zero_fee_cases(contracts: int, price: str) -> None:
    assert taker_fee(contracts, D(price)) == D("0.00")


def test_fractional_contracts() -> None:
    # 0.07 * 2.5 * 0.25 = 0.04375 -> 0.05
    assert taker_fee(D("2.5"), D("0.50")) == D("0.05")


def test_sub_cent_price() -> None:
    # 0.07 * 10 * 0.4150 * 0.5850 = 0.7 * 0.242775 = 0.1699425 -> ceil to 0.17
    assert taker_fee(10, D("0.4150")) == D("0.17")


def test_multiplier() -> None:
    # 2 * 0.07 * 10 * 0.25 = 0.35 exactly
    assert taker_fee(10, D("0.50"), 2) == D("0.35")
    assert taker_fee(10, D("0.50"), 0) == D("0.00")


def test_result_has_two_decimal_places() -> None:
    for fee in (taker_fee(10, D("0.50")), taker_fee(0, D("0.50")), taker_fee(1, 1)):
        assert isinstance(fee, D)
        assert fee.as_tuple().exponent == -2


def test_int_inputs_accepted() -> None:
    assert taker_fee(10, 1) == D("0.00")


@pytest.mark.parametrize(
    "args",
    [(0.5, D("0.5")), (D("1"), 0.5), (D("1"), D("0.5"), 1.0)],
)
def test_float_rejected(args: tuple[object, ...]) -> None:
    with pytest.raises(TypeError):
        taker_fee(*args)  # type: ignore[arg-type]


def test_float_rejected_elsewhere() -> None:
    with pytest.raises(TypeError):
        maker_fee(0.5, D("0.5"), "quadratic")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        all_in_price(10, D("0.5"), 0.18)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("contracts", "price", "multiplier"),
    [
        (1, D("1.01"), 1),
        (1, D("-0.01"), 1),
        (-1, D("0.5"), 1),
        (1, D("0.5"), -1),
        (D("NaN"), D("0.5"), 1),
        (1, D("NaN"), 1),
        (1, D("0.5"), D("NaN")),
        (D("Infinity"), D("0.5"), 1),
        (1, D("0.5"), D("Infinity")),
    ],
)
def test_invalid_values(contracts: D | int, price: D | int, multiplier: D | int) -> None:
    with pytest.raises(ValueError):
        taker_fee(contracts, price, multiplier)


def test_maker_fee_quadratic_is_zero() -> None:
    fee = maker_fee(10, D("0.50"), "quadratic")
    assert fee == D("0.00")
    assert fee.as_tuple().exponent == -2


@pytest.mark.parametrize("fee_type", ["something_else", "quadratic_with_maker_fees", "flat", ""])
def test_maker_fee_other_types_raise(fee_type: str) -> None:
    with pytest.raises(ValueError):
        maker_fee(10, D("0.50"), fee_type)


def test_maker_fee_validates_inputs() -> None:
    with pytest.raises(ValueError):
        maker_fee(10, D("1.5"), "quadratic")


def test_all_in_price() -> None:
    assert all_in_price(10, D("0.50"), D("0.18")) == D("0.518")


def test_all_in_price_zero_contracts() -> None:
    with pytest.raises(ValueError):
        all_in_price(0, D("0.50"), D("0.00"))


def test_all_in_price_rejects_bad_price_and_fee() -> None:
    with pytest.raises(ValueError):
        all_in_price(10, D("1.5"), D("0.18"))
    with pytest.raises(ValueError):
        all_in_price(10, D("0.5"), D("NaN"))
    with pytest.raises(ValueError):
        all_in_price(10, D("0.5"), D("-0.01"))


def test_fee_symmetric_in_price() -> None:
    for cents in range(1, 100):
        p = D(cents) / 100
        assert taker_fee(10, p) == taker_fee(10, 1 - p), cents
