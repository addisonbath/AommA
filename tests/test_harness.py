"""The loop's harness in a throwaway project: a git repository with a ledger, a protocol and one switch's source file.
Proposals registered and refused, verdicts carried to an outcome, a switch's default flipped, and a real merge of a
proposal's branch into dev. Every expected value is worked out by hand from the rules in specs/loop-protocol.md."""

import json
import subprocess
from datetime import datetime, timedelta

import pytest

from aomma.loop import harness, loopledger, proposals
from aomma.loop.loopledger import BlockStart, Change, DevVerdict, Merged, Outcome, ValVerdict

AT, C = "2026-12-08 12:00:00", "abc1234"
SCORES = ("lidar.capped_seen_cm", "laser.capped_seen_cm")
SHELL = "src/aomma/pipeline/shell.py"


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder on branch dev: a ledger with block 1 under way (depth), the protocol with floors of 1 cm, and
    pipeline/shell.py holding PHOTO_GRAVITY = False."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "protocol.json").write_text(json.dumps({
        "accept_source": "arkitscenes", "accept_on": list(SCORES), "floors_cm": {s: 1.0 for s in SCORES},
        "ours_gate_from": 3, "ours_spread_cm": {}, "reasons": {}, "smallest_loss_cm": 0.15,
        "val_noise_cm": {"depth": 0.15}}))
    (tmp_path / SHELL).parent.mkdir(parents=True)
    (tmp_path / SHELL).write_text("# the shell\nPHOTO_GRAVITY = False\nOTHER = False\n")
    loopledger.append(BlockStart(at=AT, commit=C, block=1, size=3, condition="depth", val_venues=35,
                                 dev_baseline_folders={"depth": "d", "photo": "p"},
                                 val_baseline_folders={"depth": "vd", "photo": "vp"}, loop_start=True), names=set())
    _git(tmp_path, "init", "-q", "-b", "dev")
    # The harness's own merge commits with the repo's identity. A Mac makes one up from its hostname; Linux with no
    # domain, as on CI's runners, refuses to.
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "start")
    # The throwaway project holds no splits file; nothing here names a venue.
    monkeypatch.setattr("aomma.data.arkitscenes.held_out_names", lambda splits=None: set())
    # The comparisons here are hand-made, with no arms behind them to find flips in: the flip-free comparison is the
    # full one with nothing left out, unless a test sets its own (`loop.flips` is tested on arms of its own).
    monkeypatch.setattr(harness.flips, "flip_free",
                        lambda folder, into, runs=None: {**json.loads((folder / "compare.json").read_text()), "dropped": []})
    return tmp_path


def _registration(tmp_path, pid, revives=None, switch="photo_gravity"):
    path = tmp_path / f"{pid}.json"
    path.write_text(proposals.Registration(
        id=pid, target_group="floor/behind", target_cost_cm=4.0, hypothesis="h", expected_score=SCORES[0],
        expected_gain_cm=3.0, change=Change(kind="switch", name=switch), revives=revives,
        cost=loopledger.Cost(added_s_per_venue=0.7, iteration_share=0.025, scene_mb=2.7, measured_by="lab/cost"),
    ).model_dump_json())
    return path


def test_propose_registers_into_the_block_and_refuses_what_it_must(project):
    entry = harness.propose(_registration(project, "pr1"))
    # Block 1 is under way on depth, so p1 is registered there.
    assert (entry.proposal, entry.block, entry.condition) == ("pr1", 1, "depth")
    assert (project / "loop" / "proposals" / "pr1" / "registration.json").is_file()
    with pytest.raises(SystemExit, match="registered already"):
        harness.propose(_registration(project, "pr1"))
    # A comeback of pr1, which has no outcome: refused.
    with pytest.raises(SystemExit, match="not a re-proposable rejection"):
        harness.propose(_registration(project, "pr1-again", revives="pr1"))


def test_a_comeback_of_a_reproposable_rejection_is_registered(project):
    harness.propose(_registration(project, "pr1"))
    loopledger.append(Outcome(at=AT, commit=C, proposal="pr1", result="rejected", reason="r", reproposable=True))
    entry = harness.propose(_registration(project, "pr1-again", revives="pr1"))
    assert entry.proposal == "pr1-again"


def _compare(folder, mean, low, high):
    folder.mkdir(parents=True)
    entry = {"venues_without_score": [], "venues": 18, "mean_difference_cm": mean, "low_cm": low, "high_cm": high,
             "one_sided": False, "mde_cm": 0.5, "before_cm": 20.0, "after_cm": 20.0 + mean}
    (folder / "compare.json").write_text(json.dumps({"one_sided": False,
                                                     **{f"arkitscenes/{s}": entry for s in SCORES}}))
    return folder


def test_dev_verdicts_carry_to_an_outcome(project, monkeypatch):
    # Attempt 1 rejected (depth -0.5 [-1.2, +0.2]: its interval crosses 0): no outcome, a second attempt may follow.
    # Attempt 2 rejected the same way: the budget of 2 is spent, so p1 is rejected; photo did not gain (its interval
    # crosses 0), so not re-proposable. Its audit is drawn (stubbed here: the real one builds pages from runs).
    monkeypatch.setattr(harness, "audit_drawn", lambda proposal: ["audit stub"])
    harness.propose(_registration(project, "pr1"))
    for n in (1, 2):
        loopledger.append(loopledger.Attempt(at=AT, commit=C, proposal="pr1", number=n, round_folder=f"r{n}"))
        said = harness.dev_verdict("pr1", n, {"depth": _compare(project / f"r{n}/cd", -0.5, -1.2, 0.2),
                                             "photo": _compare(project / f"r{n}/cp", 0.0, -0.3, 0.3)})
        if n == 1:
            assert said[0].startswith("dev, attempt 1: rejected") and "second attempt" in said[1]
    assert "outcome: rejected" in said[1] and "audit stub" in said
    outcome = [e for e in loopledger.read() if isinstance(e, Outcome)]
    assert [(o.result, o.reproposable) for o in outcome] == [("rejected", False)]


def test_dev_decides_on_the_flip_free_comparison_and_records_the_full_one(project, monkeypatch):
    # The full depth comparison crosses 0 (flips on a few inputs); with them left out, the gain is clear: accepted,
    # and the ledger keeps what every input would have said.
    monkeypatch.setattr(harness, "audit_drawn", lambda proposal: ["audit stub"])
    free = {"cd": _compare(project / "free/cd", -2.0, -3.0, -1.0), "cp": _compare(project / "free/cp", 0.0, -0.3, 0.3)}
    monkeypatch.setattr(harness.flips, "flip_free", lambda folder, into, runs=None: {
        **json.loads((free[folder.name] / "compare.json").read_text()), "dropped": ["v1:i1", "v2:i1"]})
    harness.propose(_registration(project, "pr1"))
    loopledger.append(loopledger.Attempt(at=AT, commit=C, proposal="pr1", number=1, round_folder="r1"))
    said = harness.dev_verdict("pr1", 1, {"depth": _compare(project / "r1/cd", -1.0, -3.0, 0.4),
                                         "photo": _compare(project / "r1/cp", 0.0, -0.3, 0.3)})
    assert said[0] == "dev, attempt 1: accepted; depth 2, photo 2 flipped inputs left out"
    assert said[1].startswith("  with every input it would be rejected")
    verdict = [e for e in loopledger.read() if isinstance(e, loopledger.DevVerdict)][-1]
    assert (verdict.accepted, verdict.full_accepted, verdict.dropped) == (True, False, {"depth": 2, "photo": 2})
    assert verdict.scores["depth"][SCORES[0]].mean_cm == -2.0 and verdict.full_scores["depth"][SCORES[0]].mean_cm == -1.0


def test_dev_accept_then_val_confirms(project, monkeypatch):
    # Depth -2.0 [-3.0, -1.0]: wholly a gain and at least the 1 cm floor; photo no loss -> dev accepts, no outcome
    # yet, val next. Val one-sided -1.5 with its high -0.5 below 0 -> confirmed -> accepted, mergeable.
    monkeypatch.setattr(harness, "audit_drawn", lambda proposal: ["audit stub"])
    harness.propose(_registration(project, "pr1"))
    loopledger.append(loopledger.Attempt(at=AT, commit=C, proposal="pr1", number=1, round_folder="r1"))
    said = harness.dev_verdict("pr1", 1, {"depth": _compare(project / "r1/cd", -2.0, -3.0, -1.0),
                                         "photo": _compare(project / "r1/cp", 0.0, -0.3, 0.3)})
    assert said[0] == "dev, attempt 1: accepted; depth 0, photo 0 flipped inputs left out" and "aomma loop-val pr1" in said[1]
    val = project / "v" / "compare"
    val.mkdir(parents=True)
    entry = {"venues_without_score": [], "venues": 31, "mean_difference_cm": -1.5, "low_cm": None, "high_cm": -0.5,
             "one_sided": True, "mde_cm": 0.5, "before_cm": 15.0, "after_cm": 13.5}
    (val / "compare.json").write_text(json.dumps({"one_sided": True, **{f"arkitscenes/{s}": entry for s in SCORES}}))
    said = harness.val_verdict("pr1", val)
    assert said[:2] == ["val: confirmed", "outcome: accepted (dev and val accepted)"]
    assert "for the user: `aomma loop-merge pr1`" in said


def test_flip_default_sets_only_the_named_switch(project):
    harness.flip_default("photo_gravity")
    assert (project / SHELL).read_text() == "# the shell\nPHOTO_GRAVITY = True\nOTHER = False\n"


def _decided(project, accepted="pr1"):
    """Block 1's three proposals decided: `accepted` with dev and val verdicts, two others rejected."""
    harness.propose(_registration(project, accepted))
    for entry in (DevVerdict(at=AT, commit=C, proposal=accepted, attempt=1, accepted=True, condition="depth",
                             scores={}),
                  ValVerdict(at=AT, commit=C, proposal=accepted, accepted=True, condition="depth", scores={}),
                  Outcome(at=AT, commit=C, proposal=accepted, result="accepted", reason="r")):
        loopledger.append(entry)
    for pid in ("rej-a", "rej-b"):
        harness.propose(_registration(project, pid))
        loopledger.append(Outcome(at=AT, commit=C, proposal=pid, result="rejected", reason="r"))


def test_merge_waits_for_the_blocks_boundary(project):
    # pr1 is accepted while the block has 1 of 3 decided: refused; with all 3 decided it may merge.
    harness.propose(_registration(project, "pr1"))
    for entry in (DevVerdict(at=AT, commit=C, proposal="pr1", attempt=1, accepted=True, condition="depth", scores={}),
                  ValVerdict(at=AT, commit=C, proposal="pr1", accepted=True, condition="depth", scores={}),
                  Outcome(at=AT, commit=C, proposal="pr1", result="accepted", reason="r")):
        loopledger.append(entry)
    with pytest.raises(SystemExit, match="once its block's proposals are all decided"):
        harness.merge("pr1")


def test_the_block_end_waits_for_its_accepted_changes_merged(project):
    _decided(project)
    _git(project, "add", "-A")
    _git(project, "commit", "-q", "-m", "ledger")
    with pytest.raises(SystemExit, match="loop-merge` pr1"):
        harness.block_end_round()


def test_merge_merges_the_branch_with_the_switch_on_and_records_it(project):
    _decided(project)
    _git(project, "checkout", "-q", "-b", "loop/pr1")
    (project / "src" / "aomma" / "pipeline" / "change.py").write_text("# the change, behind PHOTO_GRAVITY\n")
    _git(project, "add", "src")
    _git(project, "commit", "-q", "-m", "the change")
    _git(project, "checkout", "-q", "dev")
    merged = harness.merge("pr1")
    # The branch's file is on dev, the switch is on by default in the merge commit, and the ledger records it once.
    assert (project / "src" / "aomma" / "pipeline" / "change.py").is_file()
    assert "PHOTO_GRAVITY = True" in (project / SHELL).read_text()
    log = subprocess.run(["git", "-C", str(project), "log", "--format=%P", "-1"], capture_output=True, text=True)
    assert len(log.stdout.split()) == 2  # a merge commit
    assert isinstance(merged, Merged) and merged.branch == "loop/pr1"
    assert not proposals.may_merge(loopledger.read(), "pr1")
    with pytest.raises(SystemExit, match="not mergeable"):
        harness.merge("pr1")


def test_commands_run_only_from_the_main_checkout(project, tmp_path_factory, monkeypatch):
    # The main checkout passes; a subfolder of it, a worktree of it (which holds its own copy of the ledger) and a
    # folder in no repository are refused, the first two naming the main checkout.
    harness.in_project()
    monkeypatch.chdir(project / "src")
    with pytest.raises(SystemExit, match="main checkout"):
        harness.in_project()
    worktree = tmp_path_factory.mktemp("elsewhere") / "wt"
    _git(project, "worktree", "add", "-q", "-b", "loop/elsewhere", str(worktree))
    assert (worktree / "loop" / "ledger.jsonl").is_file()  # the stale copy a command there would have written
    monkeypatch.chdir(worktree)
    with pytest.raises(SystemExit, match=str(project.resolve())):
        harness.in_project()
    monkeypatch.chdir(tmp_path_factory.mktemp("no-repo"))
    with pytest.raises(SystemExit, match="not in a checkout"):
        harness.in_project()


def test_merge_refuses_a_branch_that_changes_the_loops_record(project):
    # pr1 is accepted as in the merge test, but its branch also wrote its own copy of the ledger: refused, and dev
    # is left as it was (the switch still off, no merged entry).
    _decided(project)
    _git(project, "add", "loop")
    _git(project, "commit", "-q", "-m", "the ledger so far")
    _git(project, "checkout", "-q", "-b", "loop/pr1")
    with (project / "loop" / "ledger.jsonl").open("a") as ledger:
        ledger.write("\n")
    _git(project, "commit", "-q", "-am", "a branch writing the ledger")
    _git(project, "checkout", "-q", "dev")
    with pytest.raises(SystemExit, match="loop/ledger.jsonl"):
        harness.merge("pr1")
    assert "PHOTO_GRAVITY = False" in (project / SHELL).read_text()
    assert not any(isinstance(e, Merged) for e in loopledger.read())


def _full_block(project, noise):
    """Block 1 (depth, size 3) with three decided proposals: two accepted with dev gains of 2 and 1 cm on the LiDAR's
    seen score, one rejected; val's noise on depth set to `noise` in the protocol."""
    protocol = json.loads((project / "config" / "protocol.json").read_text())
    protocol["val_noise_cm"] = {"depth": noise, "photo": None}
    (project / "config" / "protocol.json").write_text(json.dumps(protocol))
    for pid, gain, result in (("pa1", 2.0, "accepted"), ("pb1", 1.0, "accepted"), ("pc1", None, "rejected")):
        harness.propose(_registration(project, pid))
        if gain is not None:
            score = loopledger.Score(mean_cm=-gain, low_cm=-gain - 1, high_cm=-gain + 0.5, venues=18, mde_cm=0.5,
                                     one_sided=False)
            loopledger.append(DevVerdict(at=AT, commit=C, proposal=pid, attempt=1, accepted=True, condition="depth",
                                         scores={"depth": {SCORES[0]: score}}))
        loopledger.append(Outcome(at=AT, commit=C, proposal=pid, result=result, reason="r"))


def _one_sided(folder, mean, high):
    folder.mkdir(parents=True)
    entry = {"venues_without_score": [], "venues": 31, "mean_difference_cm": mean, "low_cm": None, "high_cm": high,
             "one_sided": True, "mde_cm": 0.5, "before_cm": 15.0, "after_cm": 15.0 + mean}
    (folder / "compare.json").write_text(json.dumps({"one_sided": True,
                                                     **{f"arkitscenes/{s}": entry for s in SCORES}}))


def _end_round(out, val_mean, guard_high=0.3):
    _one_sided(out / "val-change", val_mean, val_mean + 0.4)
    for name in ("block-start", "loop-start"):
        _one_sided(out / f"guard-{name}", 0.0, guard_high)


def test_the_block_end_plan_passes_the_round_checks(project):
    _full_block(project, 0.3)
    plan = project / "end.toml"
    plan.write_text(harness.blocks.end_plan(loopledger.read()))
    from aomma.ops import rounds

    loaded = rounds.load_plan(plan, project)
    ids = [s["id"] for s in loaded["step"]]
    # Val and dev, each in both conditions, built once, checked, scored; then val's change, the two guards, the verdict.
    assert ids[:4] == ["val-depth", "val-photo", "dev-depth", "dev-photo"] and ids[-1] == "verdict"
    assert ids[-4:-1] == ["val-change", "guard-block-start", "guard-loop-start"]
    assert "vd" in loaded["step"][ids.index("val-change")]["command"]  # the block's depth val baseline
    assert "vp" in loaded["step"][ids.index("guard-loop-start")]["command"]  # the loop's photo val baseline


@pytest.mark.parametrize("val_mean, guard_high, decision", [
    (-2.0, 0.3, "continue"),  # val gains 2.0, at least half of dev's summed 3.0
    (-1.0, 0.3, "stop"),  # val gains 1.0, under half of 3.0
    (-0.2, 0.3, "remeasure"),  # 0.2 inside the 0.3 noise, in a block of 3, not yet re-measured
    (0.5, 0.3, "stop"),  # val worse by 0.5, more than the 0.3 noise
    (-2.0, -0.1, "guard-failed"),  # photo's start below now by the guard's bound: photo got worse
])
def test_block_verdict_decides_as_the_stop_rule_says(project, val_mean, guard_high, decision):
    _full_block(project, 0.3)
    out = project / "end"
    _end_round(out, val_mean, guard_high)
    said = harness.block_verdict(out)
    assert said[0].startswith(f"block 1: {decision};")
    end = [e for e in loopledger.read() if isinstance(e, loopledger.BlockEnd)][-1]
    assert end.decision == decision and end.dev_gains_cm == [2.0, 1.0] and end.val_noise_cm == 0.3


def test_block_verdict_waits_for_vals_noise(project):
    _full_block(project, None)
    _end_round(project / "end", -2.0)
    with pytest.raises(SystemExit, match="not set"):
        harness.block_verdict(project / "end")


def test_an_attempt_needs_the_switch_defined_on_its_branch(project, monkeypatch):
    # pr1's change is a switch named on registration; its branch defines no such change in its switch list, so the
    # attempt is refused before any round is prepared.
    monkeypatch.setattr(harness, "_start", lambda *a: pytest.fail("no round should start"))
    harness.propose(_registration(project, "pr1", switch="brand_new_switch"))
    (project / "src" / "aomma" / "loop").mkdir(parents=True)
    (project / "src" / "aomma" / "loop" / "switches.py").write_text('CHANGES = {"photo_gravity": {}}\n')
    _git(project, "checkout", "-q", "-b", "loop/pr1")
    _git(project, "add", "src")
    _git(project, "commit", "-q", "-m", "a branch without the switch")
    _git(project, "checkout", "-q", "dev")
    with pytest.raises(SystemExit, match="defines no change 'brand_new_switch'"):
        harness.attempt("pr1")


@pytest.mark.parametrize("path, judges", [
    ("src/aomma/scoring/form.py", True),  # the form check
    ("src/aomma/scoring/endtoend.py", True),  # the score and the comparison
    ("src/aomma/loop/acceptance.py", True),  # the rule
    ("src/aomma/loop/switches.py", False),  # where a proposal adds its switch
    ("src/aomma/ops/rounds.py", True),  # runs the attempt's steps
    ("src/aomma/data/capture.py", True),  # what a run is given
    ("datasets/arkitscenes/splits.json", True),
    ("config/protocol.json", True),
    ("loop/ledger.jsonl", True),
    ("lab/with.py", True),
    ("src/aomma/stages/twin.py", False),  # the pipeline: what a proposal changes
    ("config/tunables.json", False),
    ("tests/test_twin.py", False),
])
def test_what_a_proposal_may_not_change(path, judges):
    assert harness.touches_judge(path) is judges


def test_an_attempt_is_refused_when_its_branch_changes_its_judge(project, monkeypatch):
    # pr1's branch defines its switch, as it must, but also edits the form check: refused before any round starts.
    monkeypatch.setattr(harness, "_start", lambda *a: pytest.fail("no round should start"))
    harness.propose(_registration(project, "pr1", switch="photo_gravity"))
    _git(project, "checkout", "-q", "-b", "loop/pr1")
    (project / "src" / "aomma" / "loop").mkdir(parents=True, exist_ok=True)
    (project / "src" / "aomma" / "loop" / "switches.py").write_text('CHANGES = {"photo_gravity": {}}\n')
    (project / "src" / "aomma" / "scoring").mkdir(parents=True, exist_ok=True)
    (project / "src" / "aomma" / "scoring" / "form.py").write_text("def check_run(run):\n    return True\n")
    _git(project, "add", "src")
    _git(project, "commit", "-q", "-m", "the switch, and a lenient form check")
    _git(project, "checkout", "-q", "dev")
    with pytest.raises(SystemExit, match="changes what judges it.*src/aomma/scoring/form.py"):
        harness.attempt("pr1")


def test_no_drift_needs_every_interval_to_cover_0(project):
    # Depth -0.02 [-0.05, +0.01] covers 0; photo +0.19 [-0.03, +0.60] covers 0 -> no drift. A photo of
    # +0.40 [+0.10, +0.70] does not -> drift.
    depth = _compare(project / "drift-depth", -0.02, -0.05, 0.01)
    photo = _compare(project / "drift-photo", 0.19, -0.03, 0.60)
    assert harness.no_drift([depth, photo])[0]
    moved = _compare(project / "drift-moved", 0.40, 0.10, 0.70)
    ok, lines = harness.no_drift([depth, moved])
    assert not ok and any("DRIFT" in line for line in lines)


def test_a_queued_round_waits_for_the_one_before_and_refuses_if_it_stopped(tmp_path, monkeypatch):
    # A round queued after another: while the other is unfinished it shows as paused for it; once that one ends
    # done it goes on; if that one stopped, it refuses to start.
    from aomma.ops import rounds

    other = tmp_path / "first"
    other.mkdir()
    states = iter([{"finished": None}, {"finished": 1.0, "outcome": "done"}])
    monkeypatch.setattr(rounds, "_AFTER_POLL_S", 0)
    monkeypatch.setattr(rounds.background, "alive", lambda pid: None)
    seen = []

    def save(folder, state):
        seen.append(dict(state.get("paused") or {}))
        (other / rounds.STATE).write_text(json.dumps(next(states, {"finished": 1.0, "outcome": "done"})))

    monkeypatch.setattr(rounds, "_save", save)
    (other / rounds.STATE).write_text(json.dumps({"finished": None}))
    rounds._after(tmp_path / "queued", {"after": str(other)})
    assert seen[0]["for"] == ["round first to finish"] and seen[-1] == {}
    (other / rounds.STATE).write_text(json.dumps({"finished": 1.0, "outcome": "stopped: RuntimeError()"}))
    monkeypatch.setattr(rounds, "_save", lambda folder, state: None)
    with pytest.raises(RuntimeError, match="not done"):
        rounds._after(tmp_path / "queued", {"after": str(other)})


@pytest.mark.parametrize("path, counts", [
    ("src/aomma/pipeline/shell.py", True),  # the build's own code
    ("src/aomma/loop/switches.py", True),  # switch defaults change builds
    ("src/aomma/scoring/endtoend.py", True),  # the score
    ("config/default.yaml", True),
    ("workflows/pixal3d.json", True),
    ("src/aomma/newpackage/thing.py", True),  # unknown: counts until listed
    ("src/aomma/loop/harness.py", False),
    ("src/aomma/ops/rounds.py", False),
    ("src/aomma/dashboard/dashboard.html", False),
    ("config/protocol.json", False),
    ("STATUS.md", False),
    ("tests/test_harness.py", False),
])
def test_what_a_build_reads(path, counts):
    assert harness.baseline.build_relevant(path) is counts


def _commit(project, path, text, message):
    (project / path).parent.mkdir(parents=True, exist_ok=True)
    (project / path).write_text(text)
    _git(project, "add", path)
    _git(project, "commit", "-q", "-m", message)
    return subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def test_a_branch_from_after_a_build_change_is_refused_and_tooling_changes_pass(project):
    # The baseline is at dev's first commit. A dashboard change on dev, then a branch from there: allowed (tooling).
    # A shell change on dev, then a branch from there: refused, naming the file.
    base = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    block = loopledger.read()[0]
    tooling = _commit(project, "src/aomma/dashboard/page.html", "x", "tooling")
    harness._check_baseline(block, tooling, base, {})
    build = _commit(project, SHELL, "PHOTO_GRAVITY = False\nOTHER = True\n", "a build change")
    with pytest.raises(SystemExit, match="pipeline/shell.py"):
        harness._check_baseline(block, build, base, {})


def test_the_model_servers_must_match_the_blocks(project):
    block = loopledger.read()[0].model_copy(update={"environment": {"vlm": {"qwen4": "aaa"}, "comfy": {
        "http://jai:8188": {"checkpoints": "h1"}}}})
    same = {"vlm": {"qwen4": "aaa"}, "comfy": {"http://jai:8188": {"checkpoints": "h1"}}}
    harness._check_baseline(block, "HEAD", None, same)
    with pytest.raises(SystemExit, match="checkpoints differ"):
        harness._check_baseline(block, "HEAD", None, {**same, "comfy": {"http://jai:8188": {"checkpoints": "h2"}}})


def _baseline_round(project, name, commit):
    (project / name / "score").mkdir(parents=True)
    (project / name / "round.json").write_text(json.dumps({"code": {"commit": commit}}))
    return str(project / name / "score")


def test_block_start_records_commits_and_needs_evidence_when_val_differs(project):
    # Block 1 ends first (continue) so a second block may start. Val's baseline at the first commit, dev's after a
    # shell change: refused without comparisons; given ones covering 0, recorded with them.
    loopledger.append(loopledger.BlockEnd(at=AT, commit=C, block=1, condition="depth", dev_gains_cm=[],
                                          val_change={}, val_noise_cm=0.15, ratio=0.5, guard={}, guard_passed=True,
                                          decision="continue"))
    first = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                           text=True).stdout.strip()
    later = _commit(project, SHELL, "PHOTO_GRAVITY = False\nOTHER = True\n", "a build change")
    dev = {c: _baseline_round(project, f"dev-{c}", later) for c in ("depth", "photo")}
    val = {c: _baseline_round(project, f"val-{c}", first) for c in ("depth", "photo")}
    with pytest.raises(SystemExit, match="give the comparisons"):
        harness.block_start(dev, val, 35, environment={})
    evidence = [_compare(project / "drift-d", 0.0, -0.1, 0.1), _compare(project / "drift-p", 0.1, -0.2, 0.4)]
    entry = harness.block_start(dev, val, 35, equivalent_by=evidence, environment={"vlm": {"m": "d"}})
    assert (entry.block, entry.dev_commit, entry.val_commit) == (2, later, first)
    assert entry.equivalent_by == [str(p) for p in evidence] and entry.environment == {"vlm": {"m": "d"}}


def test_a_block_starts_at_most_every_block_days(project, monkeypatch):
    protocol = json.loads((project / "config" / "protocol.json").read_text())
    (project / "config" / "protocol.json").write_text(json.dumps(protocol | {"block_days": 7}))
    loopledger.append(loopledger.BlockEnd(at=AT, commit=C, block=1, condition="depth", dev_gains_cm=[],
                                          val_change={}, val_noise_cm=0.15, ratio=0.5, guard={}, guard_passed=True,
                                          decision="continue"))
    commit = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dev = {c: _baseline_round(project, f"dev-{c}", commit) for c in ("depth", "photo")}
    val = {c: _baseline_round(project, f"val-{c}", commit) for c in ("depth", "photo")}
    started = datetime.strptime(AT, "%Y-%m-%d %H:%M:%S")
    monkeypatch.setattr(harness, "now", lambda: (started + timedelta(days=6)).strftime("%Y-%m-%d %H:%M:%S"))
    with pytest.raises(SystemExit, match="at most every 7 days"):
        harness.block_start(dev, val, 35, environment={})
    monkeypatch.setattr(harness, "now", lambda: (started + timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S"))
    assert harness.block_start(dev, val, 35, environment={}).block == 2


def test_a_dense_block_waits_for_dense_numbers_and_measure_changes_are_recorded_between_blocks(project, monkeypatch):
    with pytest.raises(SystemExit, match="between blocks"):
        harness.measure_change("conditions", "depth confirms, photo guarded", "dense alone", "3D-first")
    loopledger.append(loopledger.BlockClosed(at=AT, commit=C, block=1, reason="replaced", by="the user"))
    change = harness.measure_change("conditions", "depth confirms, photo guarded", "dense confirms, nothing guarded",
                                    "the 3D-first pipeline, one run per venue")
    assert (change.what, change.by) == ("conditions", "the user") and loopledger.read()[-1] == change
    with pytest.raises(SystemExit, match="its reason"):
        harness.measure_change("x", "a", "b", " ")
    harness.condition_change("dense", "the 3D-first pipeline")
    commit = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dev, val = ({"dense": _baseline_round(project, f"{s}-dense", commit)} for s in ("dev", "val"))
    with pytest.raises(SystemExit, match="val_noise_cm.dense"):
        harness.block_start(dev, val, 35, environment={})
    protocol = json.loads((project / "config" / "protocol.json").read_text())
    (project / "config" / "protocol.json").write_text(json.dumps(protocol | {"val_noise_cm": {"dense": 0.2}}))
    started = harness.block_start(dev, val, 35, environment={})
    assert (started.block, started.condition, started.loop_start) == (2, "dense", True)


def test_a_closed_blocks_start_does_not_hold_the_next_block_to_the_pace(project, monkeypatch):
    protocol = json.loads((project / "config" / "protocol.json").read_text())
    (project / "config" / "protocol.json").write_text(json.dumps(protocol | {"block_days": 7}))
    loopledger.append(loopledger.BlockClosed(at=AT, commit=C, block=1, reason="replaced", by="the user"))
    commit = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dev = {c: _baseline_round(project, f"dev-{c}", commit) for c in ("depth", "photo")}
    val = {c: _baseline_round(project, f"val-{c}", commit) for c in ("depth", "photo")}
    started = datetime.strptime(AT, "%Y-%m-%d %H:%M:%S")
    monkeypatch.setattr(harness, "now", lambda: (started + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"))
    assert harness.block_start(dev, val, 35, environment={}).block == 2


def test_a_dense_dev_verdict_judges_every_venue(project, monkeypatch):
    # Under dense nothing is left out for a VLM flip (the user, 10 Dec): replay keeps flips out of the build instead.
    monkeypatch.setattr(harness, "audit_drawn", lambda proposal: [])
    monkeypatch.setattr(harness.flips, "flip_free", lambda *a, **k: (_ for _ in ()).throw(AssertionError("dropped")))
    loopledger.append(loopledger.BlockClosed(at=AT, commit=C, block=1, reason="replaced", by="the user"))
    loopledger.append(loopledger.ConditionChange(at=AT, commit=C, before_block=2, old="depth", new="dense", reason="r"))
    loopledger.append(BlockStart(at=AT, commit=C, block=2, size=3, condition="dense", val_venues=35,
                                 dev_baseline_folders={"dense": "dd"}, val_baseline_folders={"dense": "vd"},
                                 loop_start=True))
    harness.propose(_registration(project, "pr1"))
    loopledger.append(loopledger.Attempt(at=AT, commit=C, proposal="pr1", number=1, round_folder="r1"))
    said = harness.dev_verdict("pr1", 1, {"dense": _compare(project / "r1/cd", -2.0, -3.0, -1.5)})
    verdict = [e for e in loopledger.read() if isinstance(e, DevVerdict)][-1]
    assert said[0].startswith("dev, attempt 1: accepted") and verdict.condition == "dense"
    assert verdict.dropped == {"dense": 0} and verdict.full_accepted is True
    assert not (project / "r1/cd-flip-free").exists()


def test_a_dev_verdict_records_how_long_its_attempt_took(project, monkeypatch):
    monkeypatch.setattr(harness, "audit_drawn", lambda proposal: [])
    harness.propose(_registration(project, "pr1"))
    loopledger.append(loopledger.Attempt(at=AT, commit=C, proposal="pr1", number=1, round_folder="r1"))
    t0 = datetime.strptime(AT, "%Y-%m-%d %H:%M:%S").timestamp()
    (project / "r1").mkdir()
    # Started at t0, then 30 min waiting for the VLM's turn: a build step of two items side by side (6 min of wall
    # time, from +30 to +36), a 20 min pause, a scoring step of 4 min, and this verdict's step, begun at +60 and still
    # running at +61. 6 + 4 + 1 = 11 min; the round's start to now would be 61.
    item = lambda start, end: {"started": t0 + start * 60, "finished": None if end is None else t0 + end * 60}  # noqa: E731
    steps = [{"id": "build", "items": [item(30, 35), item(30, 36)]}, {"id": "score", "items": [item(56, 60)]},
             {"id": "verdict", "items": [item(60, None)]}, {"id": "later", "items": [{"started": None}]}]
    (project / "r1" / "round.json").write_text(json.dumps({"started": t0, "steps": steps}))
    started = datetime.fromtimestamp(t0)
    monkeypatch.setattr(harness, "now", lambda: (started + timedelta(minutes=61)).strftime("%Y-%m-%d %H:%M:%S"))
    said = harness.dev_verdict("pr1", 1, {"depth": _compare(project / "r1/cd", -2.0, -3.0, -1.5),
                                         "photo": _compare(project / "r1/cp", 0.0, -0.3, 0.3)})
    verdict = [e for e in loopledger.read() if isinstance(e, DevVerdict)][-1]
    assert verdict.minutes == 11.0 and "the attempt took 11 min" in said[0]
