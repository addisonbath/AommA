"""The loop's machinery on hand-made ledgers: the schema (loopledger), proposals (piece 3), blocks (piece 4).

Every expected value here is worked out by hand from the rules in specs/loop-protocol.md, not read from the code.
"""

import pytest
from pydantic import ValidationError

from aomma.loop import acceptance, blocks, loopledger, proposals

from aomma.ops import rounds
from aomma.loop.loopledger import (Attempt, BlockEnd, Change, DevVerdict, Outcome, Registered, Score,
                              ValGrowth, ValVerdict)

AT, COMMIT = "2026-12-07 12:00:00", "abc1234"
SCORES = ("lidar.capped_seen_cm", "laser.capped_seen_cm")
PROTOCOL = acceptance.Protocol(accept_source="arkitscenes", accept_on=list(SCORES),
                               floors_cm={s: 1.0 for s in SCORES}, ours_gate_from=3,
                               ours_spread_cm={}, reasons={}, smallest_loss_cm=0.15)


def _entry(mean, low, high, one_sided=False, venues=18):
    return {"venues_without_score": [], "venues": venues, "mean_difference_cm": mean, "low_cm": low,
            "high_cm": high, "one_sided": one_sided, "mde_cm": 0.5, "before_cm": 20.0, "after_cm": 20.0 + mean}


def _comparison(mean, low, high, one_sided=False):
    return {"one_sided": one_sided, **{f"arkitscenes/{s}": _entry(mean, low, high, one_sided) for s in SCORES}}


def _score(mean, high, low=None):
    return Score(mean_cm=mean, low_cm=low, high_cm=high, venues=35, mde_cm=0.5, one_sided=low is None)


def _registration(pid="fix-floor", gain=3.0):
    return proposals.Registration(id=pid, target_group="floor/behind", target_cost_cm=4.06, hypothesis="h",
                                  expected_score="lidar.capped_seen_cm", expected_gain_cm=gain,
                                  change=Change(kind="switch", name="floor_on_plane"))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(proposals, "FOLDER", tmp_path / "proposals")
    return tmp_path / "proposals"


# ---- the schema


def test_every_kind_round_trips_and_a_bad_line_is_refused():
    examples = [
        Registered(at=AT, commit=COMMIT, proposal="p", registration_hash="h", block=1, target_group="g",
                   target_cost_cm=1, expected_score="s", expected_gain_cm=2, condition="depth",
                   change=Change(kind="switch", name="x")),
        Attempt(at=AT, commit=COMMIT, proposal="p", number=1, round_folder="lab/r"),
        BlockEnd(at=AT, commit=COMMIT, block=1, condition="depth", dev_gains_cm=[1.0],
                 val_change={"s": _score(-1, -0.2)}, val_noise_cm=0.1, ratio=0.5, guard={}, guard_passed=True,
                 decision="continue"),
        ValGrowth(at=AT, commit=COMMIT, before_block=2, old_venues=35, new_venues=70, trigger="t"),
    ]
    for entry in examples:
        assert loopledger.parse(loopledger.dump(entry)) == entry
    assert len(loopledger.KINDS) == 14  # 13 and merged
    with pytest.raises(ValidationError):
        loopledger.parse('{"kind": "attempt", "at": "x", "commit": "y"}')  # fields missing
    with pytest.raises(ValidationError):
        loopledger.parse('{"kind": "guess"}')


def test_a_held_out_venue_anywhere_in_an_entry_is_found():
    names = {"900001", "90000001"}
    clean = Attempt(at=AT, commit=COMMIT, proposal="p", number=1, round_folder="lab/r")
    leaked = Attempt(at=AT, commit=COMMIT, proposal="p", number=1,
                     round_folder="runs/20261207-090000-arkitscenes-90000001-1.0-depth")
    assert loopledger.held_out_names_in(clean, names) == []
    assert loopledger.held_out_names_in(leaked, names) == ["90000001"]


def test_val_scores_keep_no_venue():
    entry = _entry(-1.0, None, -0.2, one_sided=True) | {"venues_without_score": ["900001"]}
    assert "900001" not in Score.from_comparison(entry).model_dump_json()


# ---- proposals


def test_a_registration_is_written_once_and_never_edited(folder):
    registered = proposals.register(_registration(), 1, "depth", COMMIT, AT)
    with pytest.raises(FileExistsError):
        proposals.register(_registration(), 1, "depth", COMMIT, AT)
    assert proposals.registered([registered], "fix-floor") == registered
    path = folder / "fix-floor" / proposals.REGISTRATION
    path.write_text(path.read_text().replace("3.0", "5.0"))
    with pytest.raises(ValueError, match="never edited"):
        proposals.registered([registered], "fix-floor")


def test_only_a_switch_and_a_plain_id(folder):
    with pytest.raises(ValueError, match="switch"):
        proposals.register(_registration().model_copy(update={"change": Change(kind="tunable", name="t", value="2")}),
                           1, "depth", COMMIT, AT)
    with pytest.raises(ValueError, match="id"):
        proposals.register(_registration(pid="Fix Floor"), 1, "depth", COMMIT, AT)


def test_the_expected_score_is_one_acceptance_judges(folder):
    odd = _registration().model_copy(update={"expected_score": "lidar.coverage"})
    with pytest.raises(ValueError, match="expected_score"):
        proposals.register(odd, 1, "depth", COMMIT, AT, accept_on=list(SCORES))


def test_two_attempts_then_none():
    entries = []
    assert proposals.next_attempt(entries, "p") == 1
    entries.append(Attempt(at=AT, commit=COMMIT, proposal="p", number=1, round_folder="a"))
    assert proposals.next_attempt(entries, "p") == 2
    entries.append(Attempt(at=AT, commit=COMMIT, proposal="p", number=2, round_folder="b"))
    with pytest.raises(ValueError, match="2 attempts"):
        proposals.next_attempt(entries, "p")


@pytest.mark.parametrize("depth,photo,accepted", [
    (_comparison(-2.0, -3.0, -1.0), _comparison(0.1, -0.5, 0.7), True),     # depth gains past the floor, photo flat
    (_comparison(-2.0, -3.0, -1.0), _comparison(1.0, 0.4, 1.6), False),     # photo worse beyond its interval
    (_comparison(-0.6, -1.0, -0.2), _comparison(0.0, -0.5, 0.5), False),    # depth gains, but under the 1 cm floor
    (_comparison(-2.0, -3.5, 0.3), _comparison(0.0, -0.5, 0.5), False),     # depth's interval reaches 0
])
def test_dev_judges_depth_and_guards_photo(folder, depth, photo, accepted):
    entries = [proposals.register(_registration(), 1, "depth", COMMIT, AT)]
    verdict = proposals.dev_verdict(entries, "fix-floor", 1, {"depth": depth, "photo": photo}, PROTOCOL, COMMIT, AT)
    assert verdict.accepted is accepted and verdict.condition == "depth"
    assert set(verdict.scores) == {"depth", "photo"}


def test_dev_is_undecided_until_the_floor_is_set(folder):
    entries = [proposals.register(_registration(), 1, "depth", COMMIT, AT)]
    unset = PROTOCOL.model_copy(update={"floors_cm": {s: None for s in SCORES}})
    verdict = proposals.dev_verdict(entries, "fix-floor", 1, {"depth": _comparison(-2, -3, -1),
                                                              "photo": _comparison(0, -0.5, 0.5)}, unset, COMMIT, AT)
    assert verdict.accepted is None


def _through_dev(folder, depth, photo, attempts=1):
    entries = [proposals.register(_registration(), 1, "depth", COMMIT, AT)]
    for n in range(1, attempts + 1):
        entries.append(Attempt(at=AT, commit=COMMIT, proposal="fix-floor", number=n, round_folder=f"r{n}"))
        entries.append(proposals.dev_verdict(entries, "fix-floor", n, {"depth": depth, "photo": photo}, PROTOCOL,
                                             COMMIT, AT))
    return entries


def test_outcomes_and_what_may_come_back(folder):
    # Dev accepts, val confirms: accepted, and only then may the switch be flipped.
    entries = _through_dev(folder, _comparison(-2, -3, -1), _comparison(0, -0.5, 0.5))
    assert proposals.outcome(entries, "fix-floor", COMMIT, AT) is None  # val not run yet
    assert not proposals.may_merge(entries, "fix-floor")
    good = entries + [proposals.val_verdict(entries, "fix-floor", _comparison(-1.5, None, -0.4, True), PROTOCOL,
                                            COMMIT, AT)]
    done = proposals.outcome(good, "fix-floor", COMMIT, AT)
    assert (done.result, done.reproposable) == ("accepted", False)
    assert proposals.may_merge(good + [done], "fix-floor")
    # Val cannot confirm: rejected, but it may come back if val grows.
    bad = entries + [proposals.val_verdict(entries, "fix-floor", _comparison(-0.3, None, 0.4, True), PROTOCOL,
                                           COMMIT, AT)]
    done = proposals.outcome(bad, "fix-floor", COMMIT, AT)
    assert (done.result, done.reproposable) == ("rejected", True)


def test_dev_rejections_end_only_after_the_budget(folder):
    # No depth gain, photo gained: after one attempt it may be tried again; after two it is rejected, re-proposable.
    one = _through_dev(folder, _comparison(0.1, -0.4, 0.6), _comparison(-2, -3, -1), attempts=1)
    assert proposals.outcome(one, "fix-floor", COMMIT, AT) is None
    two = one + [Attempt(at=AT, commit=COMMIT, proposal="fix-floor", number=2, round_folder="r2")]
    two.append(proposals.dev_verdict(two, "fix-floor", 2, {"depth": _comparison(0.1, -0.4, 0.6),
                                                           "photo": _comparison(-2, -3, -1)}, PROTOCOL, COMMIT, AT))
    done = proposals.outcome(two, "fix-floor", COMMIT, AT)
    assert (done.result, done.reproposable) == ("rejected", True) and "other condition gained" in done.reason


def test_val_only_after_a_dev_accept(folder):
    entries = _through_dev(folder, _comparison(0.1, -0.4, 0.6), _comparison(0, -0.5, 0.5))
    with pytest.raises(ValueError, match="after a dev accept"):
        proposals.val_verdict(entries, "fix-floor", _comparison(-1, None, -0.2, True), PROTOCOL, COMMIT, AT)


def test_the_budget_check_speaks_at_four_late_accepts():
    entries = []
    for i in range(4):
        p = f"p{i}"
        entries += [DevVerdict(at=AT, commit=COMMIT, proposal=p, attempt=2, accepted=True, condition="depth",
                               scores={}),
                    Outcome(at=AT, commit=COMMIT, proposal=p, result="accepted", reason="r")]
        assert (proposals.budget_check(entries) is None) == (i < 3)


def test_attempt_and_val_plans_pass_the_round_checks(folder, tmp_path):
    registered = proposals.register(_registration(), 1, "depth", COMMIT, AT)
    for name, text in (("attempt.toml", proposals.attempt_plan(registered, 1, {"depth": "lab/b/score-depth",
                                                                               "photo": "lab/b/score-photo"})),
                       ("val.toml", proposals.val_plan(registered, "lab/b/val-score-depth"))):
        path = tmp_path / name
        path.write_text(text)
        plan = rounds.load_plan(path)
        assert any("lab/with.py floor_on_plane" in s["command"] for s in plan["step"])
    attempt = rounds.load_plan(tmp_path / "attempt.toml")
    assert [s["id"] for s in attempt["step"] if s["id"].startswith("compare")] == ["compare-depth", "compare-photo"]
    val = rounds.load_plan(tmp_path / "val.toml")
    assert any("--role val --condition depth" in s["command"] for s in val["step"])
    assert any("--one-sided" in s["command"] for s in val["step"])


# ---- blocks


def _block(entries, n=1, condition="depth"):
    entries.append(blocks.block_start(entries, {"depth": "d", "photo": "p"}, {"depth": "vd", "photo": "vp"}, 35,
                                      COMMIT, AT))
    return entries


def _decide(entries, pid, result, gain=2.0, block=1):
    entries.append(Registered(at=AT, commit=COMMIT, proposal=pid, registration_hash="h", block=block,
                              target_group="g", target_cost_cm=4, expected_score="lidar.capped_seen_cm",
                              expected_gain_cm=gain, condition="depth", change=Change(kind="switch", name="x")))
    entries.append(DevVerdict(at=AT, commit=COMMIT, proposal=pid, attempt=1, accepted=result == "accepted",
                              condition="depth", scores={"depth": {"lidar.capped_seen_cm": _score(-gain, -0.5, -3)}}))
    entries.append(Outcome(at=AT, commit=COMMIT, proposal=pid, result=result, reason="r"))


def test_sizes_are_3_3_then_5():
    assert [blocks.size_of(n) for n in (1, 2, 3, 4, 9)] == [3, 3, 5, 5, 5]


@pytest.mark.parametrize("val_mean,gains,size,remeasured,decision", [
    (-2.5, [2.0, 2.0], 3, False, "continue"),   # val kept 2.5 of 4: over half
    (-1.5, [2.0, 2.0], 3, False, "stop"),       # val kept 1.5 of 4: under half
    (0.5, [2.0], 3, False, "stop"),             # worse than the start by more than the noise (0.3)
    (-0.2, [0.3], 3, False, "remeasure"),       # inside the noise, a block of 3: once
    (-0.2, [0.3], 3, True, "continue"),         # re-measured: the ratio decides (0.2 >= 0.15)
    (-0.2, [2.0], 5, False, "stop"),            # inside the noise, a block of 5: the ratio decides (0.2 < 1.0)
    (0.1, [], 5, False, "continue"),            # nothing accepted: worse inside the noise is noise
    (0.1, [], 3, False, "continue"),            # ... and nothing to re-measure
    (0.5, [], 5, False, "stop"),                # nothing accepted, yet worse beyond the noise
])
def test_the_stop_rule(val_mean, gains, size, remeasured, decision):
    assert blocks.stop_rule(_score(val_mean, val_mean + 0.4), gains, 0.3, size, remeasured) == decision


def test_a_block_ends_only_when_full_and_counts_accepted_gains():
    entries = _block([])
    _decide(entries, "a", "accepted", 2.0)
    _decide(entries, "b", "rejected", 1.0)
    assert not blocks.block_full(entries)
    entries.append(Outcome(at=AT, commit=COMMIT, proposal="c", result="abandoned", reason="r"))  # not counted
    with pytest.raises(ValueError, match="2 of 3"):
        blocks.block_end(entries, {"lidar.capped_seen_cm": _score(-1.5, -0.5)}, 0.3, {}, "lidar.capped_seen_cm",
                         COMMIT, AT)
    _decide(entries, "d", "accepted", 1.0)
    assert blocks.block_full(entries)
    end = blocks.block_end(entries, {"lidar.capped_seen_cm": _score(-1.6, -0.6)}, 0.3, {}, "lidar.capped_seen_cm",
                           COMMIT, AT)
    assert end.dev_gains_cm == [2.0, 1.0] and end.decision == "continue"  # 1.6 >= 0.5 x 3


def test_the_guard_fails_against_the_loops_start_though_the_block_alone_passes():
    small_loss = {"block-start": {"lidar.capped_seen_cm": _score(-0.3, 0.1)},   # inside the interval: passes
                  "loop-start": {"lidar.capped_seen_cm": _score(-0.9, -0.2)}}   # start surely lower: fails
    assert blocks.guard_passed({"block-start": small_loss["block-start"]})
    assert not blocks.guard_passed(small_loss)
    entries = _block([])
    for p in "abc":
        _decide(entries, p, "accepted")
    end = blocks.block_end(entries, {"lidar.capped_seen_cm": _score(-5.0, -3.0)}, 0.3, small_loss,
                           "lidar.capped_seen_cm", COMMIT, AT)
    assert (end.guard_passed, end.decision) == (False, "guard-failed")


def test_the_condition_changes_and_val_grows_only_between_blocks():
    entries = _block([])
    with pytest.raises(ValueError, match="between blocks"):
        blocks.condition_change(entries, "photo", "focus on photo", COMMIT, AT)
    for p in "abc":
        _decide(entries, p, "accepted")
    entries.append(blocks.block_end(entries, {"lidar.capped_seen_cm": _score(-5.0, -3.0)}, 0.3, {},
                                    "lidar.capped_seen_cm", COMMIT, AT))
    change = blocks.condition_change(entries, "photo", "focus on photo", COMMIT, AT)
    assert (change.before_block, change.old, change.new) == (2, "depth", "photo")
    entries.append(change)
    started = blocks.block_start(entries, {"depth": "d", "photo": "p"}, {"depth": "vd", "photo": "vp"}, 35,
                                 COMMIT, AT)
    assert (started.block, started.size, started.condition, started.loop_start) == (2, 3, "photo", False)


def test_growth_is_proposed_on_a_small_expected_gain_or_two_val_failures():
    entries = []
    _decide(entries, "big", "accepted", gain=3.0)
    assert blocks.growth_due(entries) is None
    _decide(entries, "small", "accepted", gain=1.2)
    assert "small expects 1.20" in blocks.growth_due(entries)
    entries.append(ValGrowth(at=AT, commit=COMMIT, before_block=2, old_venues=35, new_venues=70, trigger="t"))
    assert blocks.growth_due(entries) is None  # counted again from the growth
    for p in ("x", "y"):
        entries.append(ValVerdict(at=AT, commit=COMMIT, proposal=p, accepted=False, condition="depth", scores={}))
    assert "2 dev-accepted changes failed on val" in blocks.growth_due(entries)
