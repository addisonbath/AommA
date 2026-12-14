"""The ledger file and its state: `append`, `read` and the `State` that follows from a ledger.

Every expected value here is worked out by hand from specs/loop-protocol.md, "The record", not read from the code.
"""

import json

import pytest

from aomma.loop import loopledger
from aomma.loop.loopledger import (Attempt, AuditDrawn, AuditVerdict, BlockClosed, BlockEnd, BlockStart, Change, ConditionChange,
                                   DevVerdict, MeasureChange, Merged, Outcome, Registered, Review, Score,
                                   ValGrowth, ValVerdict)

AT, COMMIT = "2026-12-07 12:00:00", "abc1234"


def _score(mean=-1.0, high=-0.2):
    return Score(mean_cm=mean, low_cm=None, high_cm=high, venues=35, mde_cm=0.5, one_sided=True)


def _registration(pid):
    return Registered(at=AT, commit=COMMIT, proposal=pid, registration_hash=f"h-{pid}", block=1,
                      target_group="floor/behind", target_cost_cm=4.0, expected_score="lidar.capped_seen_cm",
                      expected_gain_cm=3.0, condition="depth", change=Change(kind="switch", name="floor_on_plane"))


def _all_kinds() -> list:
    """One entry of every kind in KINDS, in KINDS' order, none naming a held-out venue."""
    return [
        _registration("p1"),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1"),
        DevVerdict(at=AT, commit=COMMIT, proposal="p1", attempt=1, accepted=True, condition="depth",
                   scores={"depth": {"lidar.capped_seen_cm": _score()},
                           "photo": {"lidar.capped_seen_cm": _score(0.1, 0.4)}}),
        ValVerdict(at=AT, commit=COMMIT, proposal="p1", accepted=True, condition="depth",
                   scores={"lidar.capped_seen_cm": _score()}),
        Outcome(at=AT, commit=COMMIT, proposal="p1", result="accepted", reason="dev and val agree"),
        AuditDrawn(at=AT, commit=COMMIT, proposal="p1", seed=7, venues=["venue-a", "venue-b", "venue-c"]),
        AuditVerdict(at=AT, commit=COMMIT, proposal="p1", venue="venue-a", verdict="better", moved_over_5cm=True),
        BlockStart(at=AT, commit=COMMIT, block=1, size=3, condition="depth", val_venues=35,
                   dev_baseline_folders={"depth": "lab/base-dev"}, val_baseline_folders={"depth": "lab/base-val"}),
        BlockEnd(at=AT, commit=COMMIT, block=1, condition="depth", dev_gains_cm=[1.0, 2.0],
                 val_change={"lidar.capped_seen_cm": _score()}, val_noise_cm=0.1, ratio=0.5, guard={},
                 guard_passed=True, decision="continue"),
        BlockClosed(at=AT, commit=COMMIT, block=1, reason="the pipeline it measures was replaced", by="the user"),
        MeasureChange(at=AT, commit=COMMIT, what="floors_cm.lidar.capped_seen_cm", old="1.68", new="1.35",
                      reason="val's baseline says how many venues have a seen score", by="user"),
        ConditionChange(at=AT, commit=COMMIT, before_block=2, old="depth", new="photo", reason="the user's focus"),
        ValGrowth(at=AT, commit=COMMIT, before_block=2, old_venues=35, new_venues=70,
                  trigger="two dev-accepted changes failed on val"),
        Merged(at=AT, commit=COMMIT, proposal="p1", branch="loop/p1"),
        Review(at=AT, commit=COMMIT, branch="qwen4/loopledger-piece1", verdict="accepted", notes="lab/review.md"),
    ]


def test_one_entry_of_every_kind_round_trips(tmp_path):
    # The folder does not exist yet: append must make it. The file must hold exactly one of every kind, in order.
    path = tmp_path / "lab" / "loop" / "ledger.jsonl"
    entries = _all_kinds()
    for entry in entries:
        loopledger.append(entry, path=path, names=set())
    lines = path.read_text().splitlines()
    assert len(lines) == 15  # the brief's 13 kinds, merged (added with the loop commands) and block-closed
    assert {json.loads(line)["kind"] for line in lines} == set(loopledger.KINDS)
    assert loopledger.read(path) == entries


def test_a_bad_line_stops_the_read_naming_its_line_number(tmp_path):
    path = tmp_path / "ledger.jsonl"
    good = loopledger.dump(Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1"))
    path.write_text(good + "\n" + '{"kind": "attempt", "at": "' + AT + '", "commit": "' + COMMIT + '"}\n')
    with pytest.raises(ValueError, match="line 2"):
        loopledger.read(path)


def test_an_entry_naming_a_held_out_venue_is_refused_and_the_file_unchanged(tmp_path):
    path = tmp_path / "ledger.jsonl"
    clean = Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1")
    loopledger.append(clean, path=path, names={"900001"})
    before = path.read_text()
    leaked = Attempt(at=AT, commit=COMMIT, proposal="p1", number=2,
                     round_folder="runs/20261207-090000-arkitscenes-900001-1.0-depth")
    with pytest.raises(ValueError):
        loopledger.append(leaked, path=path, names={"900001"})
    assert path.read_text() == before


def test_a_hand_written_ledger_gives_the_state_worked_out_by_hand(tmp_path):
    # Three registrations (p1, p2, p3); two attempts on p1; p1 accepted, p2 rejected and re-proposable; one block
    # started and ended. By hand: p1 and p2 are decided, so open is p3 alone, in registration order; attempts are
    # {"p1": 2}; outcomes one accepted, one rejected, none abandoned; p2's only outcome is a re-proposable
    # rejection; the blocks count one each.
    entries = [
        _registration("p1"),
        _registration("p2"),
        _registration("p3"),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1"),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=2, round_folder="lab/r1b"),
        Outcome(at=AT, commit=COMMIT, proposal="p1", result="accepted", reason="dev and val agree"),
        Outcome(at=AT, commit=COMMIT, proposal="p2", result="rejected",
                reason="no gain in the confirming condition", reproposable=True),
        BlockStart(at=AT, commit=COMMIT, block=1, size=3, condition="depth", val_venues=35,
                   dev_baseline_folders={"depth": "lab/base-dev"}, val_baseline_folders={"depth": "lab/base-val"}),
        BlockEnd(at=AT, commit=COMMIT, block=1, condition="depth", dev_gains_cm=[1.0, 2.0],
                 val_change={"lidar.capped_seen_cm": _score()}, val_noise_cm=0.1, ratio=0.5, guard={},
                 guard_passed=True, decision="continue"),
    ]
    expected = loopledger.State(
        open_proposals=["p3"],
        attempts={"p1": 2},
        outcomes={"accepted": 1, "rejected": 1, "abandoned": 0},
        reproposable=["p2"],
        blocks_started=1,
        blocks_ended=1,
    )
    path = tmp_path / "ledger.jsonl"
    for entry in entries:
        loopledger.append(entry, path=path, names=set())
    assert loopledger.state(loopledger.read(path)) == expected


def test_a_later_outcome_replaces_an_earlier_one_for_reproposable(tmp_path):
    # p1 is rejected re-proposable, then accepted: its latest outcome is the acceptance, so it is not re-proposable.
    # p2 stays a re-proposable rejection. By hand: nothing open, p1's two attempts; the three outcomes are one
    # accepted and two rejected (p1's and p2's rejections), none abandoned; reproposable is p2 alone (p1's latest
    # outcome is the acceptance); no blocks.
    entries = [
        _registration("p1"),
        _registration("p2"),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1"),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=2, round_folder="lab/r1b"),
        Outcome(at=AT, commit=COMMIT, proposal="p1", result="rejected",
                reason="no gain in the confirming condition", reproposable=True),
        Outcome(at=AT, commit=COMMIT, proposal="p1", result="accepted", reason="val grew and confirmed"),
        Outcome(at=AT, commit=COMMIT, proposal="p2", result="rejected",
                reason="no gain in the confirming condition", reproposable=True),
    ]
    expected = loopledger.State(
        open_proposals=[],
        attempts={"p1": 2},
        outcomes={"accepted": 1, "rejected": 2, "abandoned": 0},
        reproposable=["p2"],
        blocks_started=0,
        blocks_ended=0,
    )
    path = tmp_path / "ledger.jsonl"
    for entry in entries:
        loopledger.append(entry, path=path, names=set())
    assert loopledger.state(loopledger.read(path)) == expected


def test_append_and_read_use_the_ledger_path_at_call_time(tmp_path, monkeypatch):
    # LEDGER is resolved when append and read are called, not when the module loads: the constant patched in after
    # load is the one written to and read back.
    path = tmp_path / "loop" / "ledger.jsonl"
    monkeypatch.setattr(loopledger, "LEDGER", path)
    entry = Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder="lab/r1")
    loopledger.append(entry, names=set())
    assert path.read_text().splitlines() == [loopledger.dump(entry)]
    assert loopledger.read() == [entry]


def test_read_of_a_missing_file_is_an_empty_ledger(tmp_path):
    assert loopledger.read(tmp_path / "no-such-ledger.jsonl") == []
