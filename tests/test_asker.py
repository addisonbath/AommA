import json
import sys
import threading
import time

from aomma.vlm import asker

from aomma.ops import background, remote, rounds


def test_rounds_share_the_lock_and_an_agent_session_takes_it_alone(tmp_path):
    lock = tmp_path / "lab" / ".ollama-asker.lock"
    first, second = asker.try_hold(False, lock), asker.try_hold(False, lock)
    assert first and second
    assert asker.try_hold(True, lock) is None
    first.close()
    assert asker.try_hold(True, lock) is None  # one round still holds it
    second.close()
    agent = asker.try_hold(True, lock)
    assert agent
    assert asker.try_hold(False, lock) is None and asker.try_hold(True, lock) is None
    agent.close()
    assert asker.try_hold(False, lock)


def test_an_agent_session_waits_for_the_rounds_and_keeps_its_exit_code(tmp_path, monkeypatch, capsys):
    lock = tmp_path / ".ollama-asker.lock"
    monkeypatch.setattr(asker, "POLL_S", 0.05)
    round_hold = asker.try_hold(False, lock)
    threading.Timer(0.3, round_hold.close).start()
    started = time.time()
    code = asker.main(["--lock", str(lock), "--", sys.executable, "-c", "raise SystemExit(124)"])
    assert code == 124 and time.time() - started >= 0.25
    assert "waiting for rounds to let go" in capsys.readouterr().err


ONE_STEP = """
title = "one step"
folder = "test"

[[step]]
id = "say"
command = "python -c 'print(1)'"
"""


def test_a_round_waits_for_an_agent_session_shown_as_paused_for_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(background, "notify", lambda *a: None)
    monkeypatch.setattr(rounds, "_HOLD_POLL_S", 0.05)
    (tmp_path / "plan.toml").write_text(ONE_STEP)
    folder = rounds.prepare(tmp_path / "plan.toml", pinned=False)
    agent = asker.try_hold(True)
    seen = []

    def release():
        seen.append(json.loads((folder / rounds.STATE).read_text())["paused"])
        agent.close()

    threading.Timer(0.3, release).start()
    state = rounds.run(folder)
    assert seen[0]["for"] == [rounds._WAITING_FOR_AGENT]
    assert state["paused"] is None and state["outcome"] == "done"
    # Let go once the round has ended: an agent session can start.
    assert asker.try_hold(True)


def test_no_other_machine_is_free_for_a_round_while_an_agent_session_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote, "host", lambda name: {"name": name})
    monkeypatch.setattr(remote, "running_rounds", lambda machine: [])
    monkeypatch.setattr(remote, "memory_free_gb", lambda machine: 100.0)
    agent = asker.try_hold(True)
    assert not remote._free("jai")
    agent.close()
    assert remote._free("jai")


def test_waiting_for_a_turn_there_waits_out_an_agent_session_and_holds_the_lock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lab" / "r").mkdir(parents=True)
    (tmp_path / "lab" / "r" / rounds.STATE).write_text("{}")
    monkeypatch.setattr(remote, "under_way", lambda: [])
    monkeypatch.setattr(remote, "running_rounds", lambda machine: [])
    monkeypatch.setattr(remote, "memory_free_gb", lambda machine: 100.0)
    agent = asker.try_hold(True)
    phases = []
    monkeypatch.setattr(remote, "_note", lambda folder, **note: phases.append(note.get("phase")))
    monkeypatch.setattr(remote.time, "sleep", lambda s: agent.close())
    held = remote._wait_for_turn({"name": "jai"}, tmp_path / "lab" / "r")
    assert phases == ["waiting: an agent session is asking jai's Ollama"]
    assert held and asker.try_hold(True) is None
    held.close()
