"""Kalshi trading-fee math with exact Decimal arithmetic.

Taker fee per order = ceil_to_cent(0.07 * multiplier * C * P * (1 - P)).
Sources: https://kalshi.com/fee-schedule and
https://docs.kalshi.com/getting_started/fee_rounding. The docs describe sub-cent
per-fill rounding with a rebate accumulator; we deliberately use the conservative
whole-cent ceiling per order.
"""

from decimal import ROUND_CEILING, Decimal

_RATE = Decimal("0.07")
_CENT = Decimal("0.01")
_ZERO = Decimal(0)
_ONE = Decimal(1)


def _dec(value: object, name: str) -> Decimal:
    """Coerce Decimal/int to a finite Decimal; reject floats (and bools) and NaN/Inf."""
    if isinstance(value, bool) or not isinstance(value, Decimal | int):
        raise TypeError(f"{name} must be Decimal or int, got {type(value).__name__}")
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError(f"{name} must be finite, got {result}")
    return result


def _validate(contracts: object, price: object) -> tuple[Decimal, Decimal]:
    c = _dec(contracts, "contracts")
    p = _dec(price, "price")
    if c < 0:
        raise ValueError(f"contracts must be >= 0, got {c}")
    if not _ZERO <= p <= _ONE:
        raise ValueError(f"price must be within [0, 1], got {p}")
    return c, p


def taker_fee(
    contracts: Decimal | int, price: Decimal | int, multiplier: Decimal | int = 1
) -> Decimal:
    """Taker fee in dollars, ceiled to the cent."""
    c, p = _validate(contracts, price)
    m = _dec(multiplier, "multiplier")
    if m < 0:
        raise ValueError(f"multiplier must be >= 0, got {m}")
    return (_RATE * m * c * p * (_ONE - p)).quantize(_CENT, rounding=ROUND_CEILING)


def maker_fee(contracts: Decimal | int, price: Decimal | int, fee_type: str) -> Decimal:
    """Maker fee in dollars. Zero for fee_type "quadratic"; other schedules are unsupported."""
    _validate(contracts, price)
    if fee_type != "quadratic":
        raise ValueError(f"unsupported fee_type for maker fee: {fee_type!r}")
    return Decimal("0.00")


def all_in_price(contracts: Decimal | int, price: Decimal | int, fee: Decimal) -> Decimal:
    """Per-contract cost: price + fee / contracts."""
    c, p = _validate(contracts, price)
    f = _dec(fee, "fee")
    if c == 0:
        raise ValueError("contracts must be > 0")
    if f < 0:
        raise ValueError(f"fee must be >= 0, got {f}")
    return p + f / c
