import json
import time

import pytest
from PIL import Image

from aomma.dashboard import eye


def _picture(path, colour=(200, 10, 10)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), colour).save(path)
    return path


def _round(lab, name, finished, outcome="done", shots=("20261126-202458-KitchenScan-008-photo",), compare="gate 1: 9 -> 10",
           plan=None):
    folder = lab / name
    folder.mkdir(parents=True, exist_ok=True)
    for arm in ("with", "without"):
        for shot in shots:
            run = folder / arm / shot
            run.mkdir(parents=True)
            (run / "run.json").write_text("{}")
            _picture(run / "input.jpg")
            _picture(run / "render.png", (0, 200, 0))
    (folder / "compare.txt").write_text(compare)
    (folder / "round.json").write_text(json.dumps({"plan": plan or {}, "finished": finished, "outcome": outcome, "steps": []}))
    return folder


def test_ask_copies_pictures_and_waits(tmp_path):
    shot = _picture(tmp_path / "elsewhere" / "after.png")
    item = eye.ask(tmp_path / "eye", "fix", "KitchenScan 008 wall", "Is the wall right?", "the diff",
                   [{"label": "KitchenScan 008", "pictures": [{"label": "after", "path": str(shot)},
                                                              {"label": "gone", "path": str(tmp_path / "nope.png")}]}])
    [shown] = eye.items(tmp_path / "eye")
    assert shown["id"] == item and shown["verdict"] is None
    first, missing = shown["groups"][0]["pictures"]
    assert (tmp_path / "eye" / item / "pics" / first["file"]).is_file()
    assert "missing" in missing
    with pytest.raises(ValueError):
        eye.ask(tmp_path / "eye", "nonsense", "t", "q")


def test_marks_are_kept_on_the_item_and_saved_as_picture_notes(tmp_path):
    root = tmp_path / "eye"
    shots = [_picture(tmp_path / f"{n}.png") for n in range(2)]
    item = eye.ask(root, "gate", "shell or thing", "Object or room?",
                   groups=[{"label": f"instance {n}", "pictures": [{"label": "views", "path": str(p)}]}
                           for n, p in enumerate(shots)], marks=["an object", "part of the room"])
    [shown] = eye.items(root)
    assert shown["marks"] == ["an object", "part of the room"]
    files = [g["pictures"][0]["file"] for g in shown["groups"]]
    record = eye.judge(root, item, "pass", "", {files[0]: "an object", files[1]: "part of the room — a curtain"})
    assert [(n["shot"], n["note"]) for n in record["pictures"]] == [
        ("instance 0", "an object"), ("instance 1", "part of the room — a curtain")]
    with pytest.raises(ValueError):
        eye.ask(root, "gate", "too many", "q", marks=[str(n) for n in range(10)])


def test_judge_logs_and_unread_reads_once(tmp_path):
    root = tmp_path / "eye"
    item = eye.ask(root, "report", "a report", "Does it hold?")
    eye.judge(root, item, "fail", "  the wall is still behind the fridge ")
    assert eye.items(root)[0]["verdict"]["note"] == "the wall is still behind the fridge"
    [record] = eye.unread(root)
    assert record["verdict"] == "fail" and record["id"] == item
    assert eye.unread(root) == []
    with pytest.raises(ValueError):
        eye.judge(root, item, "maybe", "")
    with pytest.raises(KeyError):
        eye.judge(root, "../elsewhere", "pass", "")


def test_rounds_finished_after_the_queue_began_are_added_once(tmp_path):
    root, lab = tmp_path / "eye", tmp_path / "lab"
    lab.mkdir()
    _round(lab, "old-round", finished=1.0)
    eye.sync_rounds(root, lab)  # the queue begins now: old rounds stay out
    _round(lab, "new-round", finished=time.time() + 5)
    _round(lab, "stopped-round", finished=time.time() + 5, outcome="stopped: boom")
    eye.sync_rounds(root, lab)
    eye.sync_rounds(root, lab)
    [item] = eye.items(root)
    assert item["id"] == "round-new-round" and item["text"] == "gate 1: 9 -> 10"
    [group] = item["groups"]
    assert [p["label"] for p in group["pictures"]] == ["photo", "without: render", "with: render"]


def test_a_round_that_made_no_runs_gets_no_item_unless_its_plan_asks(tmp_path):
    root, lab = tmp_path / "eye", tmp_path / "lab"
    lab.mkdir()
    eye.sync_rounds(root, lab)
    _round(lab, "refs-only", finished=time.time() + 5, shots=(), compare="")
    _round(lab, "asked", finished=time.time() + 5, shots=(), compare="", plan={"eye": {"change": "x"}})
    eye.sync_rounds(root, lab)
    assert [item["id"] for item in eye.items(root)] == ["round-asked"]


def test_a_round_item_says_the_change_and_puts_targets_first(tmp_path):
    shots = [f"{stamp}-{shot}-photo" for stamp in ("20261126-202458", "20261127-081339")
             for shot in ("KitchenScan-008", "OfficeScan-005", "BedroomScan-005")]
    compare = ("== header\nbase  OfficeScan-005\n  wall pixels agree 0.99 -> 0.97\n"
               "draw1 KitchenScan-008\n  gate 1: wall_depth 0.39 -> pass\n\nWhole scene:\n  base: seen 85 -> 85\n")
    folder = _round(tmp_path / "lab", "r", 1.0, shots=shots, compare=compare,
                    plan={"eye": {"change": "Walls get openings.", "targets": ["KitchenScan-008"]}})
    eye.from_round(tmp_path / "eye", folder)
    [item] = eye.items(tmp_path / "eye")
    assert item["change"].startswith("Walls get openings.") and "3 shot builds" in item["change"]
    assert "KitchenScan 008" in item["question"]
    labels = [(g["label"], g["role"]) for g in item["groups"]]
    assert labels == [("KitchenScan 008 · base", "target"), ("KitchenScan 008 · draw1", "target"),
                      ("OfficeScan 005 · base", "changed: check nothing is worse")]
    assert item["groups"][1]["note"] == "gate 1: wall_depth 0.39 -> pass"


def test_notes_on_pictures_say_which_shot_and_picture(tmp_path):
    root = tmp_path / "eye"
    shot = _picture(tmp_path / "after.png")
    item = eye.ask(root, "fix", "t", "q", groups=[{"label": "KitchenScan 008 · base", "pictures": [{"label": "with: render", "path": str(shot)}]}])
    file = eye.items(root)[0]["groups"][0]["pictures"][0]["file"]
    record = eye.judge(root, item, "fail", "", {file: " arch still solid on the left ", "not-a-picture.jpg": "x", "00-09.jpg": ""})
    assert record["pictures"] == [{"file": file, "shot": "KitchenScan 008 · base", "picture": "with: render",
                                   "note": "arch still solid on the left"}]


def test_a_round_whose_item_fails_is_not_tried_on_every_poll(tmp_path, monkeypatch):
    root, lab = tmp_path / "eye", tmp_path / "lab"
    lab.mkdir()
    eye.sync_rounds(root, lab)
    _round(lab, "unfetched", finished=time.time() + 5)
    tries = []

    def failing(root, folder):
        tries.append(folder)
        raise RuntimeError("jai offline")

    monkeypatch.setattr(eye, "from_round", failing)
    monkeypatch.setattr(eye, "_FAILED", {})
    eye.sync_rounds(root, lab)
    eye.sync_rounds(root, lab)
    assert len(tries) == 1
    monkeypatch.setattr(eye, "_FAILED", {k: v - eye._RETRY_S for k, v in eye._FAILED.items()})
    eye.sync_rounds(root, lab)
    assert len(tries) == 2


def test_a_round_shows_the_label_map_tinted_by_class(tmp_path):
    import numpy as np

    folder = _round(tmp_path / "lab", "r", 1.0, plan={"eye": {"pictures": ["labels.png"]}})
    for arm in ("with", "without"):
        run = folder / arm / "20261126-202458-KitchenScan-008-photo"
        values = np.zeros((48, 64), np.uint8)
        values[:, 32:] = 1
        Image.fromarray(values).save(run / "labels.png")
        (run / "labels.json").write_text(json.dumps({"labels": [{"value": 1, "id": "back_wall", "class": "wall"}]}))
    eye.from_round(tmp_path / "eye", folder)
    [item] = eye.items(tmp_path / "eye")
    shown = [p["label"] for p in item["groups"][0]["pictures"]]
    assert shown == ["photo", "without: labels_tinted", "with: labels_tinted"]
    tinted = np.asarray(Image.open(folder / "with" / "20261126-202458-KitchenScan-008-photo" / "labels_tinted.jpg"))
    assert tinted[24, 10, 2] > 100 and tinted[24, 10, 1] < 100   # unknown: magenta
    assert tinted[24, 50, 2] > 90 and tinted[24, 50, 0] < 160     # wall: tinted blue over the red photo


def test_a_tinted_label_map_older_than_its_labels_is_drawn_again(tmp_path):
    """A copied run carries its source's labels_tinted.jpg; once the round relabels it, the picture must follow."""
    import os

    import numpy as np

    run = tmp_path / "run"
    run.mkdir()
    Image.new("RGB", (64, 48), (200, 40, 40)).save(run / "input.jpg")
    Image.fromarray(np.ones((48, 64), np.uint8)).save(run / "labels.png")
    (run / "labels.json").write_text(json.dumps({"labels": [{"value": 1, "id": "back_wall", "class": "wall"}]}))
    Image.new("RGB", (64, 48), (0, 0, 0)).save(run / "labels_tinted.jpg")
    os.utime(run / "labels_tinted.jpg", (1.0, 1.0))
    path = eye._picture_in(run, "labels_tinted.jpg")
    assert np.asarray(Image.open(path))[24, 32].max() > 50   # redrawn, not the stale black picture
    drawn = path.stat().st_mtime
    assert eye._picture_in(run, "labels_tinted.jpg").stat().st_mtime == drawn   # up to date: left alone


def test_shot_builds_named_first_lead_the_item_with_what_to_look_for(tmp_path):
    shots = [f"{stamp}-{shot}-photo" for stamp in ("20261126-202458", "20261127-081339")
             for shot in ("KitchenScan-008", "OfficeScan-005")]
    compare = "== header\nbase  OfficeScan-005\n  walls 0.9 -> 0.8\ndraw1 KitchenScan-008\n  walls 0.5 -> 0.9\n"
    folder = _round(tmp_path / "lab", "r", 1.0, shots=shots, compare=compare,
                    plan={"eye": {"targets": ["KitchenScan-008"]}})
    eye.from_round(tmp_path / "eye", folder, first=[
        {"shot": "OfficeScan 005", "build": "draw1", "look": "the corner"},
        {"shot": "OfficeScan-005", "build": "base", "look": "the poster wall"}])
    [item] = eye.items(tmp_path / "eye")
    groups = [(g["label"], g["role"]) for g in item["groups"]]
    assert groups[:3] == [("OfficeScan 005 · draw1", "look first (1)"),
                          ("OfficeScan 005 · base", "look first (2), changed: check nothing is worse"),
                          ("KitchenScan 008 · base", "target")]
    assert item["groups"][0]["note"].startswith("Look for: the corner")


def test_a_stacked_group_and_a_pictures_side_text_are_kept(tmp_path):
    import json

    from PIL import Image

    from aomma.dashboard import eye

    picture = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(picture)
    ident = eye.ask(tmp_path / "eye", "pair", "Blind pair", "Which?", groups=[
        {"label": "From above", "layout": "stack", "pictures": [{"label": "A", "path": str(picture), "side": "1  sofa"}]},
        {"label": "Plain", "pictures": [{"label": "B", "path": str(picture)}]}])
    groups = json.loads((tmp_path / "eye" / ident / "item.json").read_text())["groups"]
    assert groups[0]["layout"] == "stack" and groups[0]["pictures"][0]["side"] == "1  sofa"
    assert "layout" not in groups[1] and "side" not in groups[1]["pictures"][0]
