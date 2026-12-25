"""A round step whose processes stop doing anything is flagged as maybe stuck, here and from another machine."""

import json
import os
import subprocess
import time

import pytest

from aomma.ops import background, remote, rounds


@pytest.mark.parametrize("text, seconds", [("0:00.00", 0.0), ("0:01.25", 1.25), ("1:02:03", 3723.0),
                                           ("2-01:00:00", 2 * 86400 + 3600.0), (" 12:34.50 ", 754.5)])
def test_cpu_time_reads_ps_on_macos_and_linux(text, seconds):
    assert background.cpu_time_s(text) == pytest.approx(seconds)


def test_a_process_tree_takes_in_its_children_and_is_none_once_gone():
    parent = subprocess.Popen(["sh", "-c", "sleep 5 & sleep 5; wait"])
    try:
        for _ in range(50):
            found = background.tree_activity(parent.pid)
            if found and len(found[0]) >= 3:
                break
            time.sleep(0.05)
        pids, used = found
        assert parent.pid in pids and len(pids) >= 3 and used >= 0
    finally:
        parent.kill()
        parent.wait()
    assert background.tree_activity(parent.pid) is None
    assert os.getpid() in background.tree_activity(os.getpid())[0]


def test_quiet_counts_from_the_last_change_and_starts_again_on_one(monkeypatch):
    monkeypatch.setattr(rounds, "QUIET_S", 10)
    quiet = rounds.Quiet(0)
    assert quiet.update("a", 1) is None
    assert quiet.update("a", 10) is None
    assert quiet.update("a", 11) == 1
    assert quiet.update("b", 12) is None
    assert quiet.update("b", 22) == 12


QUIET_PLAN = """
title = "quiet round"
folder = "quiet"

[[step]]
id = "sleeps"
title = "Uses no CPU and prints nothing"
command = "python -c 'import time; time.sleep(2.5)'"

[[step]]
id = "talks"
title = "Prints all the while"
command = "python -c 'import time; [print(i, flush=True) or time.sleep(0.1) for i in range(25)]'"
"""


def test_a_quiet_step_is_flagged_and_notified_and_a_busy_one_is_not(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rounds, "QUIET_S", 0.6)
    monkeypatch.setattr(rounds, "_QUIET_POLL_S", 0.1)
    notes, flagged = [], []
    monkeypatch.setattr(background, "notify", lambda title, prompt: notes.append((title, prompt)))
    saved = rounds._save

    def save(folder, state):
        flagged.extend((step, item["quiet_since"]) for step, item in rounds.quiet_items(state))
        saved(folder, state)

    monkeypatch.setattr(rounds, "_save", save)
    (tmp_path / "plan.toml").write_text(QUIET_PLAN)
    folder = rounds.prepare(tmp_path.joinpath("plan.toml").relative_to(tmp_path), pinned=False)
    state = rounds.run(folder)

    quiet = [prompt for title, prompt in notes if title == "aomma round step quiet"]
    assert len(quiet) == 1 and "step sleeps" in quiet[0] and str(folder) in quiet[0]
    assert {step for step, _ in flagged} == {"sleeps"}
    # Once the step ends the flag goes, so the dashboard does not show a finished step as stuck.
    assert all(not item.get("quiet_since") for record in state["steps"] for item in record["items"])
    assert all(item["phase"] == "done" for record in state["steps"] for item in record["items"])


def test_the_watcher_here_tells_of_each_quiet_spell_there_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path.joinpath("lab", "r").relative_to(tmp_path)
    folder.mkdir(parents=True)

    def state(quiet_since=None, finished=None):
        item = {"id": "runs/a", "phase": "live", "quiet_since": quiet_since}
        return {"steps": [{"id": "depth", "runs": [], "items": [item]}], "finished": finished, "outcome": "done"}

    readings = iter([state(), state(100.0), state(100.0), state(), state(200.0), state(finished=1.0)])

    def mirror(machine, f):
        now = next(readings)
        (folder / rounds.STATE).write_text(json.dumps(now))
        return now

    notes = []
    monkeypatch.setattr(remote, "mirror", mirror)
    monkeypatch.setattr(remote, "alive_there", lambda machine, f: True)
    monkeypatch.setattr(remote, "bring_back", lambda machine, f, s: [])
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    monkeypatch.setattr(remote.background, "notify", lambda title, prompt: notes.append((title, prompt)))
    remote.watch({"name": "jai"}, folder)
    quiet = [prompt for title, prompt in notes if title == "aomma round step quiet"]
    assert len(quiet) == 2 and all("step depth on a" in prompt for prompt in quiet)
