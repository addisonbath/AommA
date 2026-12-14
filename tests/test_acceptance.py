"""The acceptance rule on hand-made comparisons: each check's pass, fail and undecided case."""

import pytest

from aomma.loop import acceptance as a


def _protocol(**changes) -> a.Protocol:
    base = {"accept_source": "arkitscenes", "accept_on": ["lidar.capped_cm"], "floors_cm": {"lidar.capped_cm": 1.0},
            "ours_gate_from": 3, "ours_spread_cm": {"lidar.capped_cm": 0.5}, "reasons": {},
            "smallest_loss_cm": 0.15}
    return a.Protocol(**(base | changes))


def _entry(mean, low, high, venues=18, one_sided=False):
    return {"venues": venues, "mean_difference_cm": mean, "low_cm": low, "high_cm": high, "one_sided": one_sided,
            "mde_cm": 1.0, "venues_without_score": []}


def _comparison(one_sided=False, **entries):
    return {"one_sided": one_sided, **{k.replace("__", "/").replace("_cm", ".capped_cm"): v for k, v in entries.items()}}


def test_the_protocol_file_loads_and_names_a_floor_for_each_score_it_accepts_on():
    protocol = a.load()
    assert set(protocol.accept_on) <= set(protocol.floors_cm)


def test_a_clear_gain_above_its_floor_is_accepted_on_dev():
    c = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0))
    assert a.judge(c, "dev", _protocol()).accepted is True


def test_a_gain_whose_interval_reaches_zero_or_under_the_floor_is_rejected():
    assert a.judge(_comparison(arkitscenes__lidar_cm=_entry(-2.0, -4.0, 0.1)), "dev", _protocol()).accepted is False
    assert a.judge(_comparison(arkitscenes__lidar_cm=_entry(-0.5, -0.8, -0.2)), "dev", _protocol()).accepted is False


def test_a_floor_not_yet_measured_leaves_the_verdict_undecided():
    c = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0))
    assert a.judge(c, "dev", _protocol(floors_cm={"lidar.capped_cm": None})).accepted is None


def test_a_sure_loss_on_another_score_of_the_source_rejects():
    c = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0), arkitscenes__laser_cm=_entry(1.0, 0.2, 1.8))
    verdict = a.judge(c, "dev", _protocol())
    assert verdict.accepted is False
    assert [ch.name for ch in verdict.checks if ch.passed is False] == ["arkitscenes/laser.capped_cm no loss"]


def test_our_rooms_are_reported_until_there_are_enough_then_gate_on_their_spread():
    gain = _entry(-2.0, -3.0, -1.0)
    one_room = _comparison(arkitscenes__lidar_cm=gain, ours__lidar_cm=_entry(3.0, 3.0, 3.0, venues=1))
    assert a.judge(one_room, "dev", _protocol()).accepted is True
    three = _comparison(arkitscenes__lidar_cm=gain, ours__lidar_cm=_entry(3.0, 1.0, 5.0, venues=3))
    assert a.judge(three, "dev", _protocol()).accepted is False
    within = _comparison(arkitscenes__lidar_cm=gain, ours__lidar_cm=_entry(0.3, -1.0, 1.6, venues=3))
    assert a.judge(within, "dev", _protocol()).accepted is True


def test_val_confirms_by_the_one_sided_interval_with_no_floor():
    p = _protocol()
    assert a.judge(_comparison(True, arkitscenes__lidar_cm=_entry(-0.2, float("-inf"), -0.05, one_sided=True)), "val", p).accepted
    assert a.judge(_comparison(True, arkitscenes__lidar_cm=_entry(-0.2, float("-inf"), 0.1, one_sided=True)), "val", p).accepted is False


def test_the_wrong_kind_of_interval_or_a_missing_score_is_an_error():
    with pytest.raises(ValueError, match="one-sided"):
        a.judge(_comparison(False, arkitscenes__lidar_cm=_entry(-2, -3, -1)), "val", _protocol())
    with pytest.raises(ValueError, match="has no"):
        a.judge(_comparison(False), "dev", _protocol())


def test_a_guarded_condition_with_nothing_scored_rejects():
    gain = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0))
    flat = _comparison(arkitscenes__lidar_cm=_entry(0.0, -0.5, 0.5))
    assert a.judge_conditions(gain, _protocol(), {"photo": flat}).accepted is True
    unscored = _comparison(arkitscenes__lidar_cm={"venues_without_score": ["v1", "v2"]})
    verdict = a.judge_conditions(gain, _protocol(), {"photo": unscored})
    assert verdict.accepted is False and verdict.checks[-1].detail == "no venue scored"


def test_a_sure_loss_under_the_smallest_refused_passes_and_one_at_it_fails():
    gain = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0))
    for mean, passed in ((0.02, True), (0.14, True), (0.15, False)):
        loss = _entry(mean, 0.01, mean + 0.05)
        c = _comparison(arkitscenes__lidar_cm=_entry(-2.0, -3.0, -1.0), arkitscenes__laser_cm=loss)
        assert a.judge(c, "dev", _protocol()).accepted is passed
        assert a.judge_conditions(gain, _protocol(), {"photo": _comparison(arkitscenes__lidar_cm=loss)}).accepted is passed


def test_the_smallest_loss_not_set_leaves_only_a_sure_loss_undecided():
    gain = _entry(-2.0, -3.0, -1.0)
    unset = _protocol(smallest_loss_cm=None)
    flat = _comparison(arkitscenes__lidar_cm=gain, arkitscenes__laser_cm=_entry(0.0, -0.1, 0.1))
    assert a.judge(flat, "dev", unset).accepted is True
    sure = _comparison(arkitscenes__lidar_cm=gain, arkitscenes__laser_cm=_entry(0.05, 0.01, 0.1))
    assert a.judge(sure, "dev", unset).accepted is None
