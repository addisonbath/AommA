"""The exact paired test over rooms, on hand-counted cases."""

import numpy as np

from aomma.scoring import paired


def _arms(changes, base=10):
    """Before and after as one column of per-room counts: before `base` in every room, after moved by `changes`."""
    before = np.full((len(changes), 1), float(base))
    return before, before + np.array(changes, float)[:, None]


def test_every_swap_is_counted_once_and_the_first_swaps_nothing():
    found = paired.swaps(3)
    assert found.shape == (8, 3)
    assert not found[0].any()
    assert len({tuple(row) for row in found}) == 8


def test_one_object_in_three_of_eight_rooms_is_not_a_real_gain():
    # Only the patterns leaving all three changed rooms unswapped give +3: 32 of 256, whatever the other five do. The
    # percentile bootstrap called this a real gain (a resample of only unchanged rooms is 0.625^8 = 2.3%, under 2.5%).
    rise, fall = paired.p_values(*_arms([1, 1, 1, 0, 0, 0, 0, 0]), paired.total(0))
    assert rise == 32 / 256 and fall == 1.0
    assert rise >= paired.LEVEL


def test_one_object_in_every_room_is_as_sure_as_eight_rooms_allow():
    rise, _ = paired.p_values(*_arms([1] * 8), paired.total(0))
    assert rise == 1 / 256 and rise < paired.LEVEL


def test_no_change_is_never_a_rise_or_a_fall():
    assert paired.p_values(*_arms([0] * 8), paired.total(0)) == (1.0, 1.0)


def test_a_fall_is_tested_as_a_rise_is():
    rise, fall = paired.p_values(*_arms([-1] * 6 + [0, 0]), paired.total(0))
    # 6 changed rooms: only the pattern swapping none of them gives -6, so 4 of 256 (the two unchanged rooms free).
    assert fall == 4 / 256 and rise == 1.0


def test_a_ratio_of_totals_moves_with_each_rooms_swap():
    # Duplicates over matched: before 10 duplicates of 10 matched in each of 4 rooms; after, one room 0 duplicates.
    before = np.array([[10.0, 10.0]] * 4)
    after = before.copy()
    after[0, 0] = 0
    statistic = paired.per(0, 1)
    assert paired.value(before, after, statistic) == 30 / 40 - 1.0
    rise, fall = paired.p_values(before, after, statistic)
    # Half the 16 patterns leave room 0 unswapped (the fall seen), half swap it (the same rise).
    assert fall == 8 / 16 and rise == 1.0


def test_a_fall_under_the_margin_is_ruled_out_and_one_over_it_is_not():
    # Margin 5 over 8 rooms: no change lifts each room by 5/8, a rise every room shows, p = 1/256.
    before, after = _arms([0] * 8)
    assert paired.p_not_down(before, after, 0, 5.0) == 1 / 256
    # Each room down 1 (8 in all): lifted to -3/8 each, a fall, never shown to be under 5.
    before, after = _arms([-1] * 8)
    assert paired.p_not_down(before, after, 0, 5.0) == 1.0


def test_past_the_exact_count_the_swaps_are_a_seeded_sample():
    rooms = paired.EXACT_UP_TO + 1
    drawn = paired.swaps(rooms, seed=7)
    assert drawn.shape == (paired.SAMPLED + 1, rooms) and not drawn[0].any()
    assert np.array_equal(drawn, paired.swaps(rooms, seed=7)) and not paired.exact(rooms)
