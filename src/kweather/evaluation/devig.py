"""Turn bracket quotes into market probabilities (mid prices and de-vig)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import optimize  # type: ignore[import-untyped]


def mid(yes_bid: float | None, yes_ask: float | None) -> float | None:
    """(bid + ask) / 2, or None for a one-sided, empty or crossed/locked book."""
    if yes_bid is None or yes_ask is None:
        return None
    if yes_bid <= 0.0 or yes_ask >= 1.0 or yes_bid >= yes_ask:
        return None
    return (yes_bid + yes_ask) / 2.0


def scoring_mid(yes_bid: float | None, yes_ask: float | None) -> float | None:
    """Mid for scoring the market as a forecaster: a missing side takes its limit.

    No bid counts as 0 and no offer as 1, so a dead tail bracket quoted 0/1c counts as
    0.5c instead of removing the whole event from the sample. Only an empty book (no
    quotes at all) or a locked/crossed book has no mid. Trading still uses `mid`.
    """
    bid = 0.0 if yes_bid is None else yes_bid
    ask = 1.0 if yes_ask is None else yes_ask
    if bid <= 0.0 and ask >= 1.0:
        return None
    if bid >= ask:
        return None
    return (bid + ask) / 2.0


def _as_array(mids: Sequence[float | None]) -> npt.NDArray[np.float64] | None:
    if any(m is None for m in mids):
        return None
    return np.array(mids, dtype=np.float64)


def proportional(mids: Sequence[float | None]) -> npt.NDArray[np.float64] | None:
    """mid_i / sum(mid); None if any mid is missing or the sum is 0."""
    m = _as_array(mids)
    if m is None:
        return None
    total = float(m.sum())
    if total == 0.0:
        return None
    return m / total


def power(mids: Sequence[float | None]) -> npt.NDArray[np.float64] | None:
    """mid_i^k with k > 0 solving sum(mid_i^k) = 1; None if any mid is missing or all are 0.

    Mids must lie in [0, 1). Then sum(mid^k) falls strictly in k, so the root is unique:
    k < 1 when sum(mid) < 1 and k > 1 when sum(mid) > 1. With a single positive mid there
    is no root (the k -> 0 limit puts all mass on it), so that bracket gets 1. The result
    is divided by its sum to remove the solver's last ~1e-15 of error.
    """
    m = _as_array(mids)
    if m is None:
        return None
    if np.any(m < 0.0) or np.any(m >= 1.0):
        raise ValueError("power de-vig needs every mid in [0, 1)")
    pos = m > 0.0
    n_pos = int(pos.sum())
    if n_pos == 0:
        return None
    if n_pos == 1:
        return pos.astype(np.float64)

    x = m[pos]

    def excess(k: float) -> float:
        return float(np.sum(x**k)) - 1.0

    f1 = excess(1.0)
    if f1 == 0.0:
        k = 1.0
    else:
        # Bracket the root: excess(0+) = n_pos - 1 > 0 and excess(inf) = -1.
        lo, hi = 1.0, 1.0
        if f1 > 0.0:
            while excess(hi) > 0.0:
                hi *= 2.0
        else:
            while excess(lo) < 0.0:
                lo /= 2.0
        k = float(optimize.brentq(excess, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500))
    out = np.zeros_like(m)
    out[pos] = x**k
    return out / out.sum()
