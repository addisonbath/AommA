"""The audit's rules on hand-made ledgers, its per-input moves on hand-made score rows, its error map on a toy grid,
and its verdicts read back from the Review tab. Every expected value is worked out by hand from
specs/loop-protocol.md, "The audit", not read from the code."""

import json

import numpy as np
import pytest

from aomma.dashboard import eye
from aomma.loop import audit
from aomma.loop.loopledger import Attempt, AuditDrawn, AuditVerdict, BlockStart, Change, Outcome, Registered

AT, COMMIT = "2026-12-08 12:00:00", "abc1234"
VENUES = ["v1", "v2", "v3"]


def _drawn(p):
    return AuditDrawn(at=AT, commit=COMMIT, proposal=p, seed=1, venues=VENUES)


def _outcome(p, result="accepted"):
    return Outcome(at=AT, commit=COMMIT, proposal=p, result=result, reason="r")


def _verdicts(p, *verdicts, moved=True):
    return [AuditVerdict(at=AT, commit=COMMIT, proposal=p, venue=v, verdict=x, moved_over_5cm=moved)
            for v, x in zip(VENUES, verdicts)]


@pytest.mark.parametrize("result, verdicts, finding", [
    ("accepted", ("worse", "worse", "better"), "reopen"),  # 2 worse of 3
    ("accepted", ("worse", "better", "cant-see"), "passed"),  # 1 worse
    ("accepted", ("worse", "worse"), "pending"),  # the third venue not judged
    ("rejected", ("better", "better", "worse"), "wrong-rejection"),  # 2 better of 3
    ("abandoned", ("better", "cant-see", "worse"), "rejection-stands"),  # 1 better
])
def test_tally_findings(result, verdicts, finding):
    entries = [_outcome("p1", result), _drawn("p1"), *_verdicts("p1", *verdicts)]
    assert audit.tally(entries, "p1").finding == finding


def test_a_verdict_given_again_replaces_the_earlier_one():
    # v1 first worse, then better: the verdicts are better, worse, better -> 1 worse, passed.
    entries = [_outcome("p1"), _drawn("p1"), *_verdicts("p1", "worse", "worse", "better"),
               AuditVerdict(at=AT, commit=COMMIT, proposal="p1", venue="v1", verdict="better", moved_over_5cm=True)]
    t = audit.tally(entries, "p1")
    assert t.verdicts == {"v1": "better", "v2": "worse", "v3": "better"} and t.finding == "passed"


def test_not_drawn_is_none():
    assert audit.tally([_outcome("p1")], "p1") is None


def _audited(p, *verdicts, moved=True):
    return [_outcome(p), _drawn(p), *_verdicts(p, *verdicts, moved=moved)]


def test_visibility_check_fires_on_two_unseen_of_the_first_five():
    # p1 and p3 each have 2 venues can't-see on moved inputs; p2, p4, p5 none -> 2 of the first 5: fires.
    entries = (_audited("p1", "cant-see", "cant-see", "better") + _audited("p2", "better", "better", "better")
               + _audited("p3", "cant-see", "worse", "cant-see") + _audited("p4", "better", "worse", "better")
               + _audited("p5", "better", "better", "worse"))
    message = audit.visibility_check(entries)
    assert message is not None and "p1, p3" in message and "2 of the first 5" in message


def test_visibility_check_counts_only_moved_inputs_and_only_the_first_five():
    # p1 unseen on moved inputs (counts); p2 unseen but its inputs moved under 5 cm (does not count); p3-p5 seen;
    # p6, the sixth completed, unseen on moved inputs but outside the first five -> only 1 counts: no message.
    entries = (_audited("p1", "cant-see", "cant-see", "better") + _audited("p2", "cant-see", "cant-see", "cant-see",
                                                                           moved=False)
               + _audited("p3", "better", "better", "better") + _audited("p4", "better", "worse", "better")
               + _audited("p5", "better", "better", "worse") + _audited("p6", "cant-see", "cant-see", "worse"))
    assert audit.visibility_check(entries) is None


def test_visibility_check_orders_by_completion_not_by_draw():
    # Drawn p0 first, but its audit completes last (after p1-p5): the first five completed are p1-p5, of which p1 and
    # p2 are unseen on moved inputs -> fires, without p0.
    entries = [_outcome("p0"), _drawn("p0")]
    for p in ("p1", "p2"):
        entries += _audited(p, "cant-see", "cant-see", "better")
    for p in ("p3", "p4", "p5"):
        entries += _audited(p, "better", "better", "better")
    entries += _verdicts("p0", "cant-see", "cant-see", "cant-see")
    message = audit.visibility_check(entries)
    assert message is not None and "p1, p2" in message and "p0" not in message


def _row(run, inp, view, seen, venue="v1", reference="lidar"):
    return {"run": run, "venue": venue, "input": inp, "source": "arkitscenes", "condition": "depth", "view": view,
            "reference": reference, "scored": True, "capped_cm": 30.0, "coverage": 0.5, "capped_seen_cm": seen}


def test_input_moves_rank_inputs_by_their_seen_change():
    # Input a: views x 10 -> 4 (-6), y 10 -> 10 (0): mean 10 -> 7, change -3, moved most on x.
    # Input b: views x 20 -> 28 (+8), y 20 -> 26 (+6): mean 20 -> 27, change +7 (over 5 cm), moved most on x.
    # Input c: no seen score in either arm, so measured on the whole view: 30 -> 30 on its one view x, change 0,
    # after the seen inputs.
    # A laser row and another venue's row are ignored. Ranked: b (|7|), a (|3|), c.
    before = [_row("A-a", "a", "x", 10.0), _row("A-a", "a", "y", 10.0), _row("A-b", "b", "x", 20.0),
              _row("A-b", "b", "y", 20.0), _row("A-c", "c", "x", None), _row("A-a", "a", "x", 99.0, reference="laser"),
              _row("A-z", "z", "x", 1.0, venue="v2")]
    after = [_row("B-a", "a", "x", 4.0), _row("B-a", "a", "y", 10.0), _row("B-b", "b", "x", 28.0),
             _row("B-b", "b", "y", 26.0), _row("B-c", "c", "x", None), _row("B-a", "a", "x", 1.0, reference="laser"),
             _row("B-z", "z", "x", 1.0, venue="v2")]
    moves = audit.input_moves(before, after, "v1")
    assert [m.input for m in moves] == ["b", "a", "c"]
    b, a, c = moves
    assert (b.before_cm, b.after_cm, b.change_cm, b.view, b.moved) == (20.0, 27.0, 7.0, "x", True)
    assert (a.change_cm, a.view, a.moved, a.before_run, a.after_run) == (-3.0, "x", False, "A-a", "B-a")
    assert (c.measure, c.change_cm, c.view, c.moved) == ("whole", 0.0, "x", False)
    assert (b.measure, a.measure) == ("seen", "seen")


def test_error_image_colours():
    # Truth 1 m everywhere. Rendered: exact (white); 0.25 m too far, half the 0.5 m scale (red, G and B at
    # 255 * 0.5 = 127.5 -> 128); 0.5 m too near, full scale (blue: R and G 0); nothing built (black); a pixel with no
    # reference depth (grey 0.6 * 255 = 153).
    truth = np.ones((1, 5))
    rendered = np.array([[1.0, 1.25, 0.5, np.inf, 1.0]])
    valid = np.array([[True, True, True, True, False]])
    pixels = np.asarray(audit.error_image(rendered, truth, valid))[0].tolist()
    assert pixels == [[255, 255, 255], [255, 128, 128], [0, 0, 255], [0, 0, 0], [153, 153, 153]]


def test_verdicts_read_back_from_the_review_tab(tmp_path):
    # Two audit items: v1 judged pass (better), v2 not judged. Then nothing new once better is in the ledger; a
    # changed verdict (fail, worse) is recorded again.
    for venue, moved in (("v1", True), ("v2", False)):
        item = eye.ask(tmp_path, "audit", f"audit {venue}", "q", item_id=f"audit-p1-{venue}", meanings=audit.MEANINGS)
        (tmp_path / item / audit.META).write_text(json.dumps({"proposal": "p1", "venue": venue,
                                                              "moved_over_5cm": moved}))
    eye.judge(tmp_path, "audit-p1-v1", "pass", "")
    found = audit.verdicts_from_eye(tmp_path, [], COMMIT, AT)
    assert [(v.proposal, v.venue, v.verdict, v.moved_over_5cm) for v in found] == [("p1", "v1", "better", True)]
    assert audit.verdicts_from_eye(tmp_path, found, COMMIT, AT) == []
    (tmp_path / "audit-p1-v1" / "verdict.json").unlink()
    eye.judge(tmp_path, "audit-p1-v1", "fail", "")
    again = audit.verdicts_from_eye(tmp_path, found, COMMIT, AT)
    assert [v.verdict for v in again] == ["worse"]


def test_arms_from_the_ledger(tmp_path):
    # Registered in block 1 on depth, target "floor/behind"; block 1's depth baseline is tmp/base; two attempts, the
    # last in tmp/r2, so after is tmp/r2/score-depth. Baseline lidar rows: v1 has floor/behind 2.0 (a target), v2 has
    # it at 0 (not), v3 has none; a laser row of v4 is not a lidar venue. Dev venues v1-v3, targets v1.
    base = tmp_path / "base"
    base.mkdir()
    rows = [_row("r", "a", "x", 10.0, venue="v1") | {"cells_seen_cm": {"floor/behind": 2.0}},
            _row("r", "a", "x", 10.0, venue="v2") | {"cells_seen_cm": {"floor/behind": 0.0, "wall/behind": 1.0}},
            _row("r", "a", "x", 10.0, venue="v3"),
            _row("r", "a", "x", 10.0, venue="v4", reference="laser") | {"cells_seen_cm": {"floor/behind": 5.0}}]
    (base / "views.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    entries = [
        BlockStart(at=AT, commit=COMMIT, block=1, size=3, condition="depth", val_venues=35,
                   dev_baseline_folders={"depth": str(base), "photo": "elsewhere"}, val_baseline_folders={}),
        Registered(at=AT, commit=COMMIT, proposal="p1", registration_hash="h", block=1, target_group="floor/behind",
                   target_cost_cm=4.0, expected_score="lidar.capped_seen_cm", expected_gain_cm=3.0,
                   condition="depth", change=Change(kind="switch", name="s")),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=1, round_folder=str(tmp_path / "r1")),
        Attempt(at=AT, commit=COMMIT, proposal="p1", number=2, round_folder=str(tmp_path / "r2")),
    ]
    found = audit.arms(entries, "p1")
    assert (found.condition, found.before, found.after) == ("depth", base, tmp_path / "r2" / "score-depth")
    assert (found.dev_venues, found.target_venues) == (["v1", "v2", "v3"], ["v1"])
    with pytest.raises(LookupError):
        audit.arms(entries[:2], "p1")


def test_the_changed_mask_marks_surfaces_moved_added_or_removed():
    import numpy as np

    from aomma.loop import audit

    nan = np.nan
    before = np.array([[1.0, 1.0, nan, 2.0], [1.0, 1.0, 1.0, nan]])
    after = np.array([[1.0, 1.01, 3.0, nan], [1.5, 1.0, 1.0, nan]])
    # Unchanged, moved under 2 cm (noise), added, removed / moved 50 cm, unchanged, unchanged, unbuilt in both.
    assert audit.changed_mask(before, after).tolist() == [[False, False, True, True], [True, False, False, False]]


def test_the_change_is_described_by_its_attempt_commit_without_the_switch(monkeypatch):
    from aomma.loop import harness
    from aomma.loop.loopledger import Attempt

    attempts = [Attempt(at="2026-12-10 18:00:00", commit="aaa", proposal="p", number=1, round_folder="r1"),
                Attempt(at="2026-12-10 19:00:00", commit="bbb", proposal="p", number=2, round_folder="r2")]
    seen = []
    monkeypatch.setattr(harness, "_git", lambda *a, **k: seen.append(a) or "Twin: a thing drawn as its cells (switch x_y, off)\n")
    assert harness.change_described(attempts, "p") == "Twin: a thing drawn as its cells"
    assert seen[-1][-1] == "bbb"  # the latest attempt's commit
    assert harness.change_described(attempts, "other") == ""


def test_the_audit_shows_the_view_where_the_most_of_the_twin_changed(tmp_path):
    from aomma.loop import audit

    before, after = tmp_path / "before", tmp_path / "after"
    for folder, run in ((before, "run-a"), (after, "run-b")):
        (folder / "renders" / run).mkdir(parents=True)
    flat = np.ones((8, 8))
    one_corner, half = flat.copy(), flat.copy()
    one_corner[:2, :2] = np.inf  # 1 cell of the 4x4 grid unbuilt after
    half[:, :4] = 3.0  # half the view moved 2 m
    for view, a, b in (("1.0", flat, one_corner), ("2.0", flat, half), ("3.0", flat, flat)):
        np.save(before / "renders" / "run-a" / f"{view}_lidar.npy", a)
        np.save(after / "renders" / "run-b" / f"{view}_lidar.npy", b)
    np.save(before / "renders" / "run-a" / "2.0_laser.npy", flat)  # another reference's render is not read
    move = audit.InputMove("v", None, 10.0, 9.0, -1.0, "1.0", "run-a", "run-b")
    assert audit.most_changed_view(move, before, after) == "2.0"
    unchanged = audit.InputMove("v", None, 10.0, 10.0, 0.0, "3.0", "run-a", "run-a")
    assert audit.most_changed_view(unchanged, before, before) is None
