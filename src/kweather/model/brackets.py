"""Bracket probabilities from a Normal forecast of an integer daily high."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

from kweather.markets.rules import Bracket


class NonTilingError(ValueError):
    """The brackets of an event do not cover the integers exactly once."""


def _sort_key(bracket: Bracket) -> float:
    return -math.inf if bracket.lo is None else bracket.lo


def check_tiling(brackets: Sequence[Bracket]) -> list[Bracket]:
    """Sorted copy of an event's brackets; raises NonTilingError on a gap, overlap or bad tail."""
    lower = [b for b in brackets if b.lo is None]
    upper = [b for b in brackets if b.hi is None]
    if len(lower) != 1 or len(upper) != 1:
        raise NonTilingError(
            f"need exactly one lower and one upper tail, got {len(lower)} and {len(upper)}"
        )
    if lower[0].hi is None:
        raise NonTilingError("a single bracket cannot be both tails")
    ordered = sorted(brackets, key=_sort_key)
    for prev, nxt in itertools.pairwise(ordered):
        if prev.hi is None or nxt.lo is None:
            raise NonTilingError(f"tail bracket in the middle: {prev} then {nxt}")
        if nxt.lo != prev.hi + 1:
            kind = "gap" if nxt.lo > prev.hi + 1 else "overlap"
            raise NonTilingError(f"{kind} between {prev} and {nxt}")
    for b in ordered:
        if b.lo is not None and b.hi is not None and b.lo > b.hi:
            raise NonTilingError(f"empty bracket {b}")
    return ordered


def _cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _prob(mu: float, sigma: float, bracket: Bracket) -> float:
    """P(lo <= round(high) <= hi) with a +/-0.5 continuity correction."""
    z_lo = -math.inf if bracket.lo is None else (bracket.lo - 0.5 - mu) / sigma
    z_hi = math.inf if bracket.hi is None else (bracket.hi + 0.5 - mu) / sigma
    # Difference the tail that is small, so far-out brackets keep their precision.
    if z_lo > 0.0:
        return max(_sf(z_lo) - _sf(z_hi), 0.0)
    return max(_cdf(z_hi) - _cdf(z_lo), 0.0)


def bracket_probs(mu: float, sigma: float, brackets: Sequence[Bracket]) -> np.ndarray:
    """Probability of each bracket under Normal(mu, sigma), in input order."""
    if not (math.isfinite(mu) and math.isfinite(sigma)) or sigma <= 0.0:
        raise ValueError(f"need finite mu and positive sigma, got mu={mu}, sigma={sigma}")
    check_tiling(brackets)
    return np.array([_prob(mu, sigma, b) for b in brackets], dtype=float)
