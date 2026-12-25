import json
import subprocess

import pytest

import aomma.stages.labels as labels
from aomma.loop import switches


def _log(run, *entries):
    run.mkdir(parents=True, exist_ok=True)
    (run / "code.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))


def _entry(command, **changed):
    return {"command": command, "commit": "abc1234", "diff": None, "switches": {**switches.current(), **changed}}


def test_a_switch_is_what_the_last_command_that_reads_it_ran_with(tmp_path):
    # The void WALL_GROW_NEAR round: labels with the switch, then a plain relook labelled every pixel again.
    run = tmp_path / "run"
    _log(run, _entry("shell"), _entry("labels", **{"stages.labels.WALL_GROW_NEAR": True}), _entry("relook"), _entry("boxes"))
    assert switches.built_with(run)["stages.labels.WALL_GROW_NEAR"] == (False, "recorded")
    assert switches.check([run], ["wall_grow_near"]) == [
        "run: stages.labels.WALL_GROW_NEAR is False (recorded), the arm wants True"]
    assert switches.check([run], []) == []


def test_runs_from_another_arm_fail_a_check_at_todays_defaults(tmp_path):
    # Section 111's offline test: runs from the shell-fixes arm, taken for today's defaults.
    run = tmp_path / "run"
    _log(run, _entry("shell", **{"stages.wallconfirm.SPLIT_BY_DEPTH_WALL": True}), _entry("labels"))
    (problem,) = switches.check([run], [])
    assert "SPLIT_BY_DEPTH_WALL is True" in problem
    assert switches.check([run], ["split_pieces"]) == []


def test_a_command_that_reads_no_switch_leaves_it_as_it_was(tmp_path):
    run = tmp_path / "run"
    _log(run, _entry("labels", **{"stages.labels.WALL_GROW_NEAR": True}), _entry("boxes"), _entry("small"))
    assert switches.check([run], ["wall_grow_near"]) == []
    # And a run no shell step ever touched is not judged on the shell's switches.
    assert switches.built_with(run)["pipeline.shell.OPENINGS_DONT_PUSH_WALLS"] == (None, "never built")


def test_an_entry_from_before_switches_were_recorded_reads_its_commit(tmp_path):
    code = tmp_path / "code"
    (code / "src" / "aomma").mkdir(parents=True)
    git = ["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    (code / "src" / "aomma" / "labels.py").write_text("WALL_GROW_PLANAR = True\nOTHER = 1\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    commit = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    run = tmp_path / "run"
    _log(run, {"command": "labels", "commit": commit, "diff": None})
    found = switches.built_with(run, code)
    assert found["stages.labels.WALL_GROW_PLANAR"] == (True, f"default at {commit}")
    assert found["stages.labels.WALL_GROW_NEAR"] == (False, f"not yet in the code at {commit}")
    # What lab/with.py set in its process can't be read off the commit: a change the arm names is not taken on trust.
    problems = switches.check([run], ["wall_grow_near"], code)
    assert "run: stages.labels.WALL_GROW_NEAR can't be told" in problems[-1]
    assert any("WALL_GROW_PLANAR is True" in p for p in problems)  # that commit's default is not today's


def test_a_switch_that_moved_module_is_read_under_its_old_name(tmp_path):
    # The shell's switches were set in cli.py, and every run built then recorded them as "cli.<name>".
    run = tmp_path / "run"
    _log(run, {"command": "shell", "commit": "abc1234", "diff": None, "switches": {"cli.PHOTO_GRAVITY": True}})
    assert switches.built_with(run)["pipeline.shell.PHOTO_GRAVITY"] == (True, "recorded")


def test_a_moved_switch_is_read_off_the_file_it_was_set_in_at_an_old_commit(tmp_path):
    code = tmp_path / "code"
    (code / "src" / "aomma").mkdir(parents=True)
    git = ["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    (code / "src" / "aomma" / "cli.py").write_text("OPENINGS_DONT_PUSH_WALLS = True\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    commit = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    run = tmp_path / "run"
    _log(run, {"command": "shell", "commit": commit, "diff": None})
    found = switches.built_with(run, code)
    assert found["pipeline.shell.OPENINGS_DONT_PUSH_WALLS"] == (True, f"default at {commit}")


def test_with_sets_the_switch_and_note_code_records_it(tmp_path, monkeypatch):
    from aomma import provenance

    monkeypatch.setattr(labels, "WALL_GROW_NEAR", False)
    monkeypatch.setattr(switches, "APPLIED", [])
    switches.turn(["wall_grow_near"])
    provenance.note_code(tmp_path, "labels")
    entry = json.loads((tmp_path / "code.jsonl").read_text())
    assert entry["switches"]["stages.labels.WALL_GROW_NEAR"] is True and entry["applied"] == ["with:wall_grow_near"]
    with pytest.raises(SystemExit, match="unknown change"):
        switches.turn(["no_such_change"])


def test_every_change_names_a_switch_that_exists():
    for name, change in switches.CHANGES.items():
        assert set(change) <= set(switches.SWITCHES), name
    assert set(switches.current()) == set(switches.SWITCHES)


def test_a_capture_run_without_its_full_photo_fails_loudly(tmp_path):
    from PIL import Image

    from aomma.stages.image import full_photo

    image = Image.new("RGB", (4, 3))
    (tmp_path / "run.json").write_text(json.dumps({"source": "x.jpg"}))
    assert full_photo(tmp_path, image) is image  # a plain photo's run has none
    (tmp_path / "run.json").write_text(json.dumps({"source": "photo.jpg", "scan": "scans/S"}))
    with pytest.raises(FileNotFoundError, match="photo.jpg is missing"):
        full_photo(tmp_path, image)
    Image.new("RGB", (8, 6)).save(tmp_path / "photo.jpg")
    assert full_photo(tmp_path, image).size == (8, 6)


def test_an_arm_may_set_a_registered_number_and_it_is_recorded(monkeypatch):
    from aomma.stages import instances

    monkeypatch.setattr(switches, "APPLIED", [])
    monkeypatch.setattr(instances, "MASK_FRAMES_EVERY", 1)
    switches.set_value("stages.instances.MASK_FRAMES_EVERY=4")
    assert instances.MASK_FRAMES_EVERY == 4 and switches.APPLIED == ["with:stages.instances.MASK_FRAMES_EVERY=4"]
    with pytest.raises(SystemExit, match="not a numeric constant"):
        switches.set_value("stages.instances.NO_SUCH=2")
    with pytest.raises(SystemExit, match="takes a number"):
        switches.set_value("stages.instances.MASK_FRAMES_EVERY=many")
