"""The weekly digest on a hand-made ledger: what it lists for the week, what it asks of the user, the failure groups
against the previous block's, and the held-out check. Every expected line is worked out by hand from the entries."""

import json

import pytest

from aomma.loop import digest
from aomma.loop.loopledger import (Attempt, AuditDrawn, AuditVerdict, BlockStart, Change, DevVerdict, MeasureChange,
                                   Outcome, Registered, Score, ValVerdict)
from datetime import datetime

END = datetime(2026, 12, 8, 12, 0, 0)
C = "abc1234"


def _reg(p, at, block=2):
    return Registered(at=at, commit=C, proposal=p, registration_hash="h", block=block, target_group="floor/behind",
                      target_cost_cm=4.06, expected_score="lidar.capped_seen_cm", expected_gain_cm=3.0,
                      condition="depth", change=Change(kind="switch", name="floor_seen_only"))


def _score(mean, low, high, venues, one_sided=False):
    return Score(mean_cm=mean, low_cm=low, high_cm=high, venues=venues, mde_cm=0.5, one_sided=one_sided)


def _baseline(folder, costs):
    """A dev score folder whose LiDAR depth rows give each cell the cost in `costs` at one venue (so the group's cost,
    the mean over venues, is that number)."""
    folder.mkdir()
    row = {"run": "r", "venue": "v1", "input": "i", "source": "arkitscenes", "condition": "depth", "view": "x",
           "reference": "lidar", "scored": True, "capped_cm": 30.0, "capped_seen_cm": 15.0, "cells_seen_cm": costs}
    (folder / "views.jsonl").write_text(json.dumps(row) + "\n")
    return str(folder)


def _ledger(tmp_path):
    b1 = _baseline(tmp_path / "b1", {"floor/behind": 4.0, "none/unbuilt": 3.0})
    b2 = _baseline(tmp_path / "b2", {"floor/behind": 2.5, "none/unbuilt": 3.5, "wall/behind": 1.0})
    return [
        BlockStart(at="2026-11-20 09:00:00", commit=C, block=1, size=3, condition="depth", val_venues=35,
                   dev_baseline_folders={"depth": b1, "photo": "p"}, val_baseline_folders={"depth": "x", "photo": "y"}),
        MeasureChange(at="2026-11-25 09:00:00", commit=C, what="floors_cm.lidar.capped_seen_cm", old="null",
                      new="1.36", reason="r", by="the user"),  # outside the week (12-01 12:00 to 12-08 12:00)
        BlockStart(at="2026-12-02 09:00:00", commit=C, block=2, size=3, condition="depth", val_venues=35,
                   dev_baseline_folders={"depth": b2, "photo": "p"}, val_baseline_folders={"depth": "x", "photo": "y"}),
        _reg("p1", "2026-12-03 09:00:00"),
        Attempt(at="2026-12-03 10:00:00", commit=C, proposal="p1", number=1, round_folder="lab/r1"),
        DevVerdict(at="2026-12-04 09:00:00", commit=C, proposal="p1", attempt=1, accepted=True, condition="depth",
                   scores={"depth": {"lidar.capped_seen_cm": _score(-2.0, -3.0, -1.0, 18)},
                           "photo": {"lidar.capped_seen_cm": _score(0.1, -0.4, 0.6, 18)}}),
        ValVerdict(at="2026-12-05 09:00:00", commit=C, proposal="p1", accepted=True, condition="depth",
                   scores={"lidar.capped_seen_cm": _score(-1.5, None, -0.5, 31, one_sided=True)}),
        Outcome(at="2026-12-05 10:00:00", commit=C, proposal="p1", result="accepted", reason="dev and val accepted"),
        AuditDrawn(at="2026-12-05 11:00:00", commit=C, proposal="p1", seed=1, venues=["v1", "v2", "v3"]),
        AuditVerdict(at="2026-12-06 09:00:00", commit=C, proposal="p1", venue="v1", verdict="better",
                     moved_over_5cm=True),
        _reg("p2", "2026-12-07 09:00:00"),
        Attempt(at="2026-12-07 10:00:00", commit=C, proposal="p2", number=1, round_folder="lab/r2"),
    ]


def test_the_week_and_what_it_asks(tmp_path):
    text = digest.digest(_ledger(tmp_path), END)
    # Block 2 under way, 1 of its 3 decided (p1 accepted); one accepted in all, p2 open.
    assert "Block 2 under way: 1 of 3 proposals decided, confirmed on depth, val 35 venues." in text
    assert "Since the loop began: 1 accepted, 0 rejected, 0 abandoned; 1 open." in text
    # For the user: p1 may be merged (dev and val accepted); 2 audit venues wait, at 5 minutes each 10.
    assert "- Merge p1: `aomma loop-merge p1`" in text
    assert "- Audits waiting in the Review tab: 2 venues of 1 proposals (p1), about 10 minutes" in text
    # Dev depth: mean -2.0 is a gain of +2.00, interval -high..-low = [+1.00, +3.00]; photo +0.1 is a loss -0.10,
    # [-0.60, +0.40]. Val one-sided: +1.50, at least -(-0.5) = +0.50.
    assert "  - depth lidar.capped_seen_cm: +2.00 cm [+1.00, +3.00] (18 venues)" in text
    assert "  - photo lidar.capped_seen_cm: -0.10 cm [-0.60, +0.40] (18 venues)" in text
    assert "  - lidar.capped_seen_cm: +1.50 cm (at least +0.50, 31 venues)" in text
    assert "- Audit: pending; v1 better, v2 waiting, v3 waiting" in text
    assert "- Open: 1 of 2 attempts made" in text  # p2
    # The measure change of 25 Nov is outside the week; the audit drawn on 5 Dec is inside.
    assert "Measure change" not in text and "- Audit drawn: p1, 3 dev venues" in text


def test_failure_groups_against_the_previous_block(tmp_path):
    text = digest.digest(_ledger(tmp_path), END)
    # Block 2's baseline: none/unbuilt 3.50 (was 3.0: +0.50), floor/behind 2.50 (was 4.0: -1.50), wall/behind 1.00
    # (new: +1.00), ranked by cost.
    rows = [line for line in text.splitlines() if line.startswith("| ") and "group" not in line and "---" not in line]
    assert rows == ["| none/unbuilt | 3.50 | 1 | +0.50 |", "| floor/behind | 2.50 | 1 | -1.50 |",
                    "| wall/behind | 1.00 | 1 | +1.00 |"]


def test_write_refuses_a_held_out_name(tmp_path):
    entries = _ledger(tmp_path)
    path = digest.write(entries, END, folder=tmp_path / "loop", names={"99999999"})
    assert path.name == "digest-2026-12-08.md" and path.read_text().startswith("# The loop's week, 01 Dec to 08 Dec")
    with pytest.raises(ValueError):
        digest.write(entries, END, folder=tmp_path / "loop2", names={"floor_seen_only"})
    assert not (tmp_path / "loop2").exists()


def test_an_empty_ledger(tmp_path):
    text = digest.digest([], END)
    assert "No block under way." in text and "Nothing this week." in text and "No block has started." in text
