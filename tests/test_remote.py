import json

import pytest

from aomma.ops import remote, rounds


def _state(commands: list[str], held_out=None) -> dict:
    return {"folder": "lab/20261130-test", "held_out": held_out, "plan_file": "lab/test.toml",
            "plan": {"vars": {"scan": "scans/Scan-Office-1"},
                     "step": [{"id": f"s{i}", "command": c} for i, c in enumerate(commands)]}}


def test_inputs_finds_named_paths_and_their_scans(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for run in ("runs/r1", "lab/old/boxes/r2"):
        (tmp_path / run).mkdir(parents=True)
        (tmp_path / run / "run.json").write_text(json.dumps({"scan": "scans/Scan-Office-1"}))
    (tmp_path / "scans/Scan-Office-1").mkdir(parents=True)
    (tmp_path / "lab/old/match.json").write_text("{}")
    (tmp_path / "lab/20261130-test").mkdir(parents=True)
    state = _state([
        "aomma small-shape runs/r1 lab/old/boxes/r2/ --small-match=lab/old/match.json --into {out}/shape",
        "aomma small-shape {runs:s0} runs/missing {scan}",
        "aomma compare {out}/shape/results.jsonl",
    ])
    assert remote.inputs(state) == ["lab/old/boxes/r2", "lab/old/match.json", "runs/r1", "scans/Scan-Office-1"]


def test_inputs_follows_a_run_list_to_its_runs_and_their_scans(tmp_path, monkeypatch):
    # A scorer reading a run list (--runs-from) reads each run's scan too: ARKitScenes' annotations live there.
    monkeypatch.chdir(tmp_path)
    venue = "datasets/arkitscenes/data/raw/Training/1"
    (tmp_path / venue).mkdir(parents=True)
    (tmp_path / "runs/r1").mkdir(parents=True)
    (tmp_path / "runs/r1/run.json").write_text(json.dumps({"scan": venue}))
    (tmp_path / "lab/base").mkdir(parents=True)
    (tmp_path / "lab/base/depth.txt").write_text("== a log line\nruns/r1\nruns/missing\n")
    state = _state(["x --runs-from lab/base/depth.txt"])
    assert remote.inputs(state) == [venue, "lab/base/depth.txt", "runs/r1"]


def test_inputs_leaves_out_paths_inside_others(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lab/old/boxes/r2").mkdir(parents=True)
    state = _state(["x lab/old/boxes lab/old/boxes/r2"])
    assert remote.inputs(state) == ["lab/old/boxes"]


def test_a_copys_ssh_waits_as_long_as_rsync_and_a_command_gives_up_sooner(monkeypatch):
    # A Wi-Fi drop of over a minute ended two copies to jai that rsync itself would have waited out.
    called = []
    monkeypatch.setattr(remote.subprocess, "run", lambda args, **k: called.append(args) or
                        type("Done", (), {"returncode": 0, "stderr": "", "stdout": ""})())
    remote.rsync("a", "jai:b")
    ssh = called[0][called[0].index("-e") + 1]
    assert f"ServerAliveCountMax={remote.RSYNC_IDLE_S // 15}" in ssh and "ServerAliveInterval=15" in ssh
    assert "ServerAliveCountMax=4" in remote._SSH


def test_a_replay_index_named_by_its_views_file_copies_only_that_file(tmp_path, monkeypatch):
    # A score folder named whole sends its renders too (1.9 GB for the baseline's two).
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lab/base/score-dev/renders").mkdir(parents=True)
    (tmp_path / "lab/base/score-dev/views.jsonl").write_text("")
    state = _state(["uv run python lab/agreement_pairs.py replay-index {out}/replay lab/base/score-dev/views.jsonl"])
    assert remote.inputs(state) == ["lab/base/score-dev/views.jsonl"]


def test_held_out_data_is_never_copied(monkeypatch):
    monkeypatch.setattr(rounds, "held_out_scans", lambda *a: {"Scan-DiningScan-9": "DiningScan"})
    state = _state([])
    assert remote._held_out_check(state, ["runs/r1"]) == ["Scan-DiningScan-9"]
    with pytest.raises(SystemExit):
        remote._held_out_check(state, ["runs/20261126-DiningScan-005-photo"])
    # A capture check on it may take its own scan, and then its refs are not left out.
    assert remote._held_out_check(_state([], held_out="references"), ["scans/Scan-DiningScan-9"]) == []


def _round(tmp_path, name: str, code=True, running=False, host=None):
    folder = tmp_path / "lab" / name
    folder.mkdir(parents=True)
    (folder / rounds.STATE).write_text(json.dumps({"code": {"commit": "abc"} if code else None}))
    if running:
        (folder / "run.pid").write_text(str(__import__("os").getpid()))
    if host:
        (folder / remote.REMOTE).write_text(json.dumps({"host": host}))
    return folder.relative_to(tmp_path)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote, "hosts", lambda: {"jai": {}})
    monkeypatch.setattr(remote, "_free", lambda name: True)
    return tmp_path


def test_auto_takes_a_free_other_machine_first(lab):
    folder = _round(lab, "new", running=True)
    assert remote.choose(folder) == "jai"
    assert remote.machine_of(folder) == "jai"


def test_auto_takes_this_mac_when_the_other_is_busy(lab):
    _round(lab, "there", running=True, host="jai")
    folder = _round(lab, "new", running=True)
    assert remote.choose(folder) == remote.HERE
    assert not (folder / remote.REMOTE).exists()


def test_auto_takes_this_mac_when_the_other_is_not_free(lab, monkeypatch):
    monkeypatch.setattr(remote, "_free", lambda name: False)
    folder = _round(lab, "new", running=True)
    assert remote.choose(folder) == remote.HERE


def test_auto_waits_while_every_machine_is_busy(lab, monkeypatch):
    _round(lab, "here", running=True)
    other = _round(lab, "there", running=True, host="jai")
    folder = _round(lab, "new", running=True)
    waits = []

    def sleep(seconds):  # the round on jai ends while this one waits
        waits.append(seconds)
        (other / remote.REMOTE).unlink()
        (other / "run.pid").unlink()

    monkeypatch.setattr(remote.time, "sleep", sleep)
    assert remote.choose(folder) == "jai" and waits
    assert "busy" not in json.loads((folder / remote.REMOTE).read_text())["phase"]


def test_auto_keeps_working_tree_rounds_here(lab, monkeypatch):
    _round(lab, "here", running=True)
    folder = _round(lab, "new", code=False, running=True)
    monkeypatch.setattr(remote.time, "sleep", lambda s: (lab / "lab/here/run.pid").unlink())
    assert remote.choose(folder) == remote.HERE


def test_refs_are_copied_for_the_scans_a_round_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("Scan-Office-1", "Scan-Bedroom-2"):
        (tmp_path / "refs" / name).mkdir(parents=True)
    assert remote.refs_for(["runs/r1", "scans/Scan-Office-1"], ["Scan-Dining-9"]) == ["refs/Scan-Office-1"]
    # Naming no scan, all of refs/ but the held-out ones.
    assert remote.refs_for(["lab/old/match.json"], ["Scan-Dining-9"]) == ["--exclude=Scan-Dining-9", "refs"]
    # A run's references are its scan's, though the round names only the run.
    (tmp_path / "runs" / "r2").mkdir(parents=True)
    (tmp_path / "runs" / "r2" / "run.json").write_text('{"scan": "/elsewhere/scans/Scan-Bedroom-2", "shot": "005"}')
    assert remote.refs_for(["runs/r2", "scans/Scan-Office-1"], []) == ["refs/Scan-Bedroom-2", "refs/Scan-Office-1"]
    assert remote.refs_for(["runs/r2"], []) == ["refs/Scan-Bedroom-2"]


def test_copying_tries_again_once_before_failing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote, "inputs", lambda state: ["scans/Scan-Office-1"])
    monkeypatch.setattr(remote, "_held_out_check", lambda state, paths: [])
    monkeypatch.setattr(remote, "there", lambda machine, path="": "jai:aomma/")
    sent = []
    monkeypatch.setattr(remote, "rsync", lambda *a: sent.append(a))
    # Written to during the first copy, then settled: copied again, and it goes ahead.
    misses = iter([[">f+++++++++ refs/Scan-Office-1/new.png"], []])
    monkeypatch.setattr(remote, "_left_behind", lambda sources, target: next(misses))
    assert remote.copy_inputs({"name": "jai"}, {}) == ["scans/Scan-Office-1"]
    assert len(sent) == 4
    # Still changing the second time: it stops.
    monkeypatch.setattr(remote, "_left_behind", lambda sources, target: [">f+++++++++ x"])
    with pytest.raises(RuntimeError, match="twice"):
        remote.copy_inputs({"name": "jai"}, {})


def _ended_there(lab, monkeypatch, finished=True, alive=False):
    folder = _round(lab, "20261130-ended", host="jai")
    state = {"code": {"commit": "abc"}, "finished": 1.0 if finished else None, "outcome": "done, 1 failed", "steps": []}
    (folder / rounds.STATE).write_text(json.dumps(state))
    (folder / remote.REMOTE).write_text(json.dumps({"host": "jai", "started_there": 1.0, "pid_there": 7}))
    calls = {}
    monkeypatch.setattr(remote, "host", lambda name: {"name": name})
    monkeypatch.setattr(remote, "alive_there", lambda machine, f: alive)
    monkeypatch.setattr(remote, "running_rounds", lambda machine: [])
    monkeypatch.setattr(remote, "memory_free_gb", lambda machine: 100)
    monkeypatch.setattr(remote, "push_code", lambda machine, commit: calls.setdefault("pushed", commit))
    monkeypatch.setattr(remote, "copy_inputs", lambda machine, s: [])

    def start(machine, f, retry_failed=False):
        calls["start"] = {"retry_failed": retry_failed, "state": json.loads((f / rounds.STATE).read_text())}
        return 42

    monkeypatch.setattr(remote, "start", start)
    monkeypatch.setattr(remote, "watch", lambda machine, f: calls.setdefault("watched", True))
    return folder, calls


def test_retry_failed_starts_an_ended_round_there_again(lab, monkeypatch):
    folder, calls = _ended_there(lab, monkeypatch)
    remote.run_on(folder, retry_failed=True)
    assert calls["pushed"] == "abc"  # its own pinned commit, not the one checked out now
    assert calls["start"]["retry_failed"]
    # The last run's end is cleared before the state goes there, so the watcher does not stop at once.
    assert calls["start"]["state"]["finished"] is None
    assert json.loads((folder / remote.REMOTE).read_text())["pid_there"] == 42


def test_without_retry_an_ended_round_is_only_watched(lab, monkeypatch):
    folder, calls = _ended_there(lab, monkeypatch)
    remote.run_on(folder)
    assert "start" not in calls and calls["watched"]


@pytest.mark.parametrize("finished,alive", [(False, True), (True, True)])
def test_retry_failed_refuses_a_round_still_running_there(lab, monkeypatch, finished, alive):
    folder, calls = _ended_there(lab, monkeypatch, finished=finished, alive=alive)
    with pytest.raises(SystemExit):
        remote.run_on(folder, retry_failed=True)
    assert "start" not in calls


def _finished_there(lab, monkeypatch, failures: int):
    folder = _round(lab, "20261202-back", host="jai")
    state = {"finished": 1.0, "outcome": "done", "steps": [], "plan": {"then": "Read {out}/answers.txt"}}
    (folder / rounds.STATE).write_text(json.dumps(state))
    monkeypatch.setattr(remote, "mirror", lambda machine, f: state)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    tries = []

    def bring_back(machine, f, s):
        tries.append(1)
        if len(tries) <= failures:
            raise remote.Lost("Operation timed out")
        return []

    notes = []
    monkeypatch.setattr(remote, "bring_back", bring_back)
    monkeypatch.setattr(remote.background, "notify", lambda title, prompt: notes.append((title, prompt)))
    return folder, tries, notes


def test_bringing_back_tries_again_after_a_dropped_connection_and_still_notifies(lab, monkeypatch):
    folder, tries, notes = _finished_there(lab, monkeypatch, failures=2)
    remote.watch({"name": "jai"}, folder)
    assert len(tries) == 3
    assert notes == [("aomma round finished", f"Read {folder}/answers.txt")]


def test_a_round_never_brought_back_still_says_so(lab, monkeypatch):
    folder, tries, notes = _finished_there(lab, monkeypatch, failures=remote.BACK_TRIES)
    with pytest.raises(remote.Lost):
        remote.watch({"name": "jai"}, folder)
    assert notes and "--reattach" in notes[0][1] and f"Read {folder}/answers.txt" in notes[0][1]


def _never_started(lab, monkeypatch):
    """A round whose earlier try stopped before it started there, set up to be sent again."""
    folder, calls = _ended_there(lab, monkeypatch)
    (folder / remote.REMOTE).write_text(json.dumps({"host": "jai", "phase": "not started"}))
    state = json.loads((folder / rounds.STATE).read_text())
    state.update(outcome="stopped before it started on jai: Lost()")
    (folder / rounds.STATE).write_text(json.dumps(state))
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    return folder, calls


def test_a_round_sent_again_goes_there_without_the_last_tries_end(lab, monkeypatch):
    folder, calls = _never_started(lab, monkeypatch)
    remote.run_on(folder, "jai")
    assert calls["start"]["state"]["finished"] is None and calls["start"]["state"]["outcome"] is None


def test_waiting_for_its_turn_outlasts_a_lost_connection(lab, monkeypatch):
    folder, calls = _never_started(lab, monkeypatch)
    answers = iter([remote.Lost("jai: timed out"), ["lab/other"], remote.Lost("jai: timed out"), []])

    def running(machine):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(remote, "running_rounds", running)
    remote.run_on(folder, "jai")
    assert calls["start"] and calls["watched"]
    assert json.loads((folder / remote.REMOTE).read_text()).get("lost") is None


def test_a_round_that_cannot_be_sent_says_so(lab, monkeypatch):
    folder, calls = _never_started(lab, monkeypatch)
    notes = []
    monkeypatch.setattr(remote.background, "notify", lambda title, prompt: notes.append(title))
    monkeypatch.setattr(remote, "memory_free_gb", lambda machine: (_ for _ in ()).throw(RuntimeError("vm_stat failed")))
    with pytest.raises(RuntimeError):
        remote.run_on(folder, "jai")
    assert notes == ["aomma round stopped"]
    assert json.loads((folder / remote.REMOTE).read_text())["phase"] == "not started"


def _running_here(lab, name, priority=0, paused=False):
    folder = _round(lab, name, running=True)
    (folder / rounds.STATE).write_text(json.dumps({"code": {"commit": "abc"}, "started": 1.0,
                                                   "paused": {"for": ["x"], "since": 1.0} if paused else None}))
    rounds.set_priority(folder, priority)
    return folder


def test_a_higher_round_asks_the_lower_one_here_to_pause_and_takes_its_place(lab, monkeypatch):
    monkeypatch.setattr(remote, "hosts", lambda: {})
    lower = _running_here(lab, "lower")
    folder = _round(lab, "urgent", running=True)
    rounds.set_priority(folder, 1)
    waits = []

    def sleep(seconds):  # the lower round reaches the end of its step and pauses
        waits.append(json.loads((folder / remote.REMOTE).read_text())["phase"])
        state = json.loads((lower / rounds.STATE).read_text())
        (lower / rounds.STATE).write_text(json.dumps({**state, "paused": {"for": ["urgent"], "since": 2.0}}))

    monkeypatch.setattr(remote.time, "sleep", sleep)
    assert remote.choose(folder) == remote.HERE
    assert "asked lower" in waits[0]
    assert (lower / rounds.YIELD / "urgent").exists()
    # Once it ends, the lower round is let go.
    remote.release(folder)
    assert not (lower / rounds.YIELD / "urgent").exists() and not (folder / remote.ASKED).exists()


def test_a_round_of_the_same_priority_is_not_asked_to_pause(lab, monkeypatch):
    monkeypatch.setattr(remote, "hosts", lambda: {})
    lower = _running_here(lab, "same")
    folder = _round(lab, "new", running=True)
    kind, why = remote.place(remote.HERE, folder, remote.under_way(), ask=True)
    assert kind == "blocked" and "same" in why
    assert not (lower / rounds.YIELD).exists()


def test_a_higher_round_waiting_goes_before_a_lower_one(lab):
    higher = _round(lab, "higher", running=True, host="jai")
    rounds.set_priority(higher, 1)
    folder = _round(lab, "new", running=True)
    assert remote.place("jai", folder, remote.under_way(), ask=False)[0] == "blocked"
    # Even waiting for jai itself, as `--on jai` does.
    assert remote.place("jai", folder, remote.under_way(), ask=False, choosing=False)[0] == "blocked"


def test_choosing_asks_only_one_machine_and_lets_the_other_go(lab, monkeypatch):
    lower_there = _round(lab, "there", running=True, host="jai")
    (lower_there / remote.REMOTE).write_text(json.dumps({"host": "jai", "started_there": 1.0}))
    lower_here = _running_here(lab, "here")
    folder = _round(lab, "urgent", running=True)
    rounds.set_priority(folder, 1)
    sent = []
    monkeypatch.setattr(remote, "host", lambda name: {"name": name})
    monkeypatch.setattr(remote, "ssh", lambda machine, command, **k: sent.append(command) or "")

    def sleep(seconds):  # the round here pauses first (it was never asked); then the one on jai does
        state = json.loads((lower_there / rounds.STATE).read_text())
        (lower_there / rounds.STATE).write_text(json.dumps({**state, "paused": {"for": ["urgent"], "since": 2.0}}))

    monkeypatch.setattr(remote.time, "sleep", sleep)
    assert remote.choose(folder) == "jai"
    # jai is asked (the faster machine); the round here never is.
    assert any("lab/there/yield/urgent" in c for c in sent)
    assert not (lower_here / rounds.YIELD).exists()
    assert json.loads((folder / remote.ASKED).read_text()) == [["jai", "lab/there"]]


def test_a_round_on_jai_with_other_packages_is_waited_for_not_paused(lab, monkeypatch):
    lower = _round(lab, "there", running=True, host="jai")
    (lower / remote.REMOTE).write_text(json.dumps({"host": "jai", "started_there": 1.0}))
    folder = _round(lab, "urgent", running=True)
    (folder / rounds.STATE).write_text(json.dumps({"code": {"commit": "def"}}))
    rounds.set_priority(folder, 1)
    sent = []
    monkeypatch.setattr(remote, "host", lambda name: {"name": name})
    monkeypatch.setattr(remote, "ssh", lambda machine, command, **k: sent.append(command) or "")
    locks = {"abc": "lock-1", "def": "lock-2"}
    monkeypatch.setattr(remote, "_lock_at", lambda commit: locks[commit])
    kind, why = remote.place("jai", folder, remote.under_way(), ask=True)
    assert kind == "blocked" and "uv.lock differs" in why and not sent
    # The same packages: asked to pause.
    locks["def"] = "lock-1"
    assert remote.place("jai", folder, remote.under_way(), ask=True)[0] == "asked" and sent


def test_a_round_sent_again_shows_as_waiting_not_ended(lab, monkeypatch):
    folder, calls = _never_started(lab, monkeypatch)
    seen = []
    monkeypatch.setattr(remote, "running_rounds", lambda machine: seen.append(
        {k: json.loads((folder / rounds.STATE).read_text())[k] for k in ("started", "finished", "outcome")}) or [])
    remote.run_on(folder, "jai")
    assert seen[0] == {"started": None, "finished": None, "outcome": None}


# --- the VLM's turn


def _asking(lab, name, priority=0, held=False, waiting=None, plan=None, paused=False):
    """A round under way here that asks the VLM (or not, with `plan`), holding its turn or waiting for it."""
    folder = _running_here(lab, name, priority, paused)
    state = json.loads((folder / rounds.STATE).read_text())
    (folder / rounds.STATE).write_text(json.dumps({**state, "plan": plan or {"title": name}}))
    if held:
        (folder / rounds.VLM_TURN).write_text("1.0")
    if waiting is not None:
        (folder / rounds.VLM_WAITING).write_text(str(waiting))
    return folder


def test_a_round_holding_the_vlm_keeps_it_from_one_of_its_priority(lab):
    _asking(lab, "first", held=True)
    folder = _asking(lab, "second")
    assert remote.try_vlm_turn(folder) == (False, "the VLM is asked by first")
    assert (folder / rounds.VLM_WAITING).exists() and not (folder / rounds.VLM_TURN).exists()


def test_the_turn_is_taken_once_free_and_then_keeps_the_next_round_out(lab):
    first = _asking(lab, "first")
    assert remote.try_vlm_turn(first) == (True, "")
    assert (first / rounds.VLM_TURN).exists() and not (first / rounds.VLM_WAITING).exists()
    assert not remote.try_vlm_turn(_asking(lab, "second"))[0]
    remote.let_go_vlm_turn(first)
    assert not (first / rounds.VLM_TURN).exists()


def test_a_round_that_asks_nothing_neither_holds_nor_waits_for_the_turn(lab):
    _asking(lab, "fusing", held=True, plan={"no_vlm_why": "fuses only"})
    assert remote.try_vlm_turn(_asking(lab, "asking"))[0]


def test_a_higher_round_asks_the_one_holding_the_vlm_to_pause_then_takes_it(lab):
    lower = _asking(lab, "lower", held=True)
    folder = _asking(lab, "urgent", priority=1)
    assert remote.try_vlm_turn(folder) == (False, "asked lower to pause after its current step")
    assert (lower / rounds.YIELD / "urgent").exists()
    state = json.loads((lower / rounds.STATE).read_text())  # it reaches the end of its step and pauses
    (lower / rounds.STATE).write_text(json.dumps({**state, "paused": {"for": ["urgent"], "since": 2.0}}))
    assert remote.try_vlm_turn(folder) == (True, "")


def test_waiting_rounds_go_by_priority_then_in_the_order_they_came(lab):
    _asking(lab, "early", waiting=100.0)
    late = _asking(lab, "late", waiting=200.0)
    assert remote.vlm_place(late, remote.under_way(), ask=False) == ("blocked", "early waits for the VLM first (priority 0)")
    rounds.set_priority(late, 1)
    assert remote.vlm_place(late, remote.under_way(), ask=False)[0] == "free"


def test_a_round_started_on_another_machine_does_not_wait_again_there(lab, monkeypatch):
    from aomma.commands import operate

    folder = _asking(lab, "there")
    assert operate._takes_vlm_turn(folder)
    monkeypatch.setenv(remote.TURN_TAKEN, "1")
    assert not operate._takes_vlm_turn(folder)


def test_files_in_the_checkouts_way_are_removed_when_the_same_and_kept_aside_when_not():
    committed = {"lab/a/run.log": "h1", "lab/b/run.log": "h2", "src/x.py": "h3"}
    same, differ = remote.in_the_way(["lab/a/run.log", "lab/b/run.log", "lab/c/run.log"], committed,
                                     {"lab/a/run.log": "h1", "lab/b/run.log": "other"})
    assert same == ["lab/a/run.log"] and differ == ["lab/b/run.log"]  # lab/c is not the commit's: left alone


def test_a_checkout_goes_through_an_untracked_log_the_commit_tracks(tmp_path, monkeypatch):
    import subprocess

    def git(where, *args):
        return subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True, check=True).stdout

    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    git(here, "init", "-q")
    git(here, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "start")
    git(tmp_path, "clone", "-q", str(here), str(there))
    for name, text in (("same", "log\n"), ("differs", "jai's log\n")):
        (there / f"{name}.log").write_text(text)  # a round wrote them there, untracked
        (here / f"{name}.log").write_text("log\n")  # the mirror's copy, committed here
    git(here, "add", ".")
    git(here, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "logs")
    commit = git(here, "rev-parse", "HEAD").strip()
    git(there, "fetch", "-q", "origin")
    monkeypatch.setattr(remote, "CODE_ROOT", here)
    monkeypatch.setattr(remote, "ssh", lambda machine, command, timeout=120: subprocess.run(
        ["/bin/sh", "-c", command], cwd=there, capture_output=True, text=True, check=True).stdout)
    remote._clear_the_way({"name": "jai"}, commit)
    git(there, "checkout", "-q", "--detach", commit)
    assert (there / "same.log").read_text() == "log\n"
    assert (there / f"differs.log.before-{commit[:12]}").read_text() == "jai's log\n"


def test_ca1m_boxes_go_only_for_the_venues_a_round_reads_and_never_held_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "ca1m"
    for video in ("111", "222", "999"):
        (data / video).mkdir(parents=True)
    monkeypatch.setattr(remote.arkitscenes, "held_out_names", lambda: {"999"})
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "run.json").write_text('{"scan": "datasets/arkitscenes/data/raw/Training/222"}')
    (tmp_path / "lab" / "arms" / "20261210-114831-arkitscenes-111-dense").mkdir(parents=True)
    # A run's scan and the runs in a folder of arms name their venues; 333 has no boxes here, so nothing goes for it.
    assert remote.ca1m_for(["runs/r1", "lab/arms", "runs/20261210-arkitscenes-333-dense"], data) == [
        str(data / "111"), str(data / "222")]
    with pytest.raises(SystemExit, match="held-out"):
        remote.ca1m_for(["runs/20261210-114831-arkitscenes-999-dense"], data)
