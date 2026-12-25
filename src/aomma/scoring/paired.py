"""Two arms compared room by room by an exact paired test: how often swapping each room's two arms gives a change at
least as large as the one seen.

A fresh rebuild repeats exactly (lab/20261214-baseline-sam-b: all 28 twins byte-identical), so what a comparison is
unsure of is which rooms were sampled. On 8 to 16 rooms, counting whole objects, a percentile bootstrap over the rooms
claims more than they show, because a resample can only draw changes some room showed: +1 object in 3 of 8 rooms and
nothing elsewhere comes out a real gain, since a resample draws only unchanged rooms 2.3% of the time, under the 2.5%
the interval's end needs. If a change does nothing, a room's two arms are exchangeable, so the change seen is one of
2^n equally likely changes, one for each way of swapping the rooms' arms (256 on 8 rooms, 65,536 on 16). Its p is the
share of them at least as large: 1/8 for that case.

One-sided at 2.5%, as the lower end of a two-sided 95% interval is. Past `EXACT_UP_TO` rooms the swaps are a seeded
sample, the identity always first.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np

# One-sided, as the lower end of a two-sided 95% interval.
LEVEL = 0.025
# Every swap up to this many rooms: 2^18 patterns, about 40 MB, under a second.
EXACT_UP_TO = 18
# Past EXACT_UP_TO rooms, this many swaps drawn: a p near 2.5% is then known to about +-0.001.
SAMPLED = 100_000
SEED = 20261215

# Maps (patterns, columns) of before's and after's totals over the rooms to one value a pattern.
Statistic = Callable[[np.ndarray, np.ndarray], np.ndarray]


@lru_cache(maxsize=8)
def swaps(rooms: int, seed: int = SEED) -> np.ndarray:
    """(patterns, rooms) of 0 and 1, 1 where a room's two arms are swapped: every pattern, the first swapping none;
    past `EXACT_UP_TO` rooms that first and `SAMPLED` drawn with `seed`. Read-only, since it is shared."""
    if rooms <= EXACT_UP_TO:
        codes = np.arange(2**rooms, dtype=np.int64)
        found = ((codes[:, None] >> np.arange(rooms)) & 1).astype(float)
    else:
        drawn = np.random.default_rng(seed).integers(0, 2, (SAMPLED, rooms)).astype(float)
        found = np.vstack([np.zeros((1, rooms)), drawn])
    found.setflags(write=False)
    return found


def exact(rooms: int) -> bool:
    """Whether every swap is counted for this many rooms, rather than a sample."""
    return rooms <= EXACT_UP_TO


def p_values(before: np.ndarray, after: np.ndarray, statistic: Statistic, seed: int = SEED) -> tuple[float, float]:
    """(rise, fall): the share of swaps whose statistic is at least, and at most, the one seen. `before` and `after`
    are (rooms, columns) of per-room counts, row for row the same rooms. Swapping a room moves its change from after's
    totals to before's."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    moved = swaps(len(before), seed) @ (after - before)
    values = statistic(before.sum(0) + moved, after.sum(0) - moved)
    seen = values[0]
    slack = 1e-9 * max(1.0, abs(float(seen)))
    return float(np.mean(values >= seen - slack)), float(np.mean(values <= seen + slack))


def total(column: int) -> Statistic:
    """After's total of `column` less before's."""
    return lambda b, a: a[:, column] - b[:, column]


def per(part: int, whole: int) -> Statistic:
    """After's total of `part` over its total of `whole`, less before's; a whole of 0 is taken as 1, as a room with no
    matched object has no duplicates per match to speak of."""
    return lambda b, a: a[:, part] / np.maximum(a[:, whole], 1) - b[:, part] / np.maximum(b[:, whole], 1)


def p_not_down(before: np.ndarray, after: np.ndarray, column: int, margin: float, seed: int = SEED) -> float:
    """p for "after's total of `column` is down by `margin` or more": each room's change raised by its share of the
    margin, then the rise tested, so a fall of exactly `margin` reads as no change. Under `LEVEL`, a fall that large
    is ruled out."""
    lifted = np.asarray(after, float).copy()
    lifted[:, column] += margin / len(lifted)
    return p_values(before, lifted, total(column), seed)[0]


def value(before: np.ndarray, after: np.ndarray, statistic: Statistic) -> float:
    """The statistic on the arms as they are."""
    b, a = np.asarray(before, float).sum(0)[None], np.asarray(after, float).sum(0)[None]
    return float(statistic(b, a)[0])
