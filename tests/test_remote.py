import json

import pytest

from aomma import remote, rounds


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


def test_inputs_leaves_out_paths_inside_others(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lab/old/boxes/r2").mkdir(parents=True)
    state = _state(["x lab/old/boxes lab/old/boxes/r2"])
    assert remote.inputs(state) == ["lab/old/boxes"]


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
