import json
import os

from aomma.ops import background
import pytest

from aomma.dashboard.dashboard import (
    experiment_detail, experiment_status, job_owner, list_experiments, newest_experiment, open_actions, record_action,
    record_review, unreviewed,
)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_experiments_are_listed_and_shown_whatever_they_hold_so_far(tmp_path):
    lab = tmp_path / "lab"
    # A finished experiment from before pose trials: its trials carry no "kind" and fewer measurements.
    old = lab / "20261113-213931-office"
    _write(old / "brief.txt", "RULES\n- You have 2 trials. Each one takes minutes.\n\nQUESTION\nCan the desk be made faster?\n")
    _write(old / "trials.json", json.dumps([
        {"trial": 1, "object_id": "desk", "generator": "pixal3d_image_to_glb", "settings": {"upsample_stage.target_resolution": 1024},
         "reason": "fewer voxels", "generation_seconds": 885, "outline_fit": 0.6, "colour_error": 0.06, "picture": "t1_desk.jpg"},
        {"trial": 2, "object_id": "lamp", "generator": "pixal3d_image_to_glb", "settings": {}, "reason": "r", "error": "\n\tFailed to open layer\n"},
    ]))
    _write(old / "t1_desk.jpg", "jpeg")
    _write(old / "desk_1536_vs_1024.jpg", "jpeg")
    _write(old / "report.md", "# Experiment on 20261113-095725-office\n\n## Trials\n\n## The worker's findings\n\nYes.\n<b>not html</b>\n")
    # One just started: a brief, a worker message, no trials yet, and its process still alive.
    new = lab / "20261114-090000-bedroom"
    _write(new / "brief.txt", "- You may generate 1 models with run_trial.\n- You may run 8 pose trials with pose_trial.\n\nQUESTION\nWhich pose?\n")
    _write(new / "log.jsonl", "\n".join(json.dumps(e) for e in [
        {"kind": "worker", "text": "My plan: baselines first."}, {"kind": "result", "tool": "pose_trial", "result": {}},
        {"kind": "worker", "text": "", "calls": []},
    ]) + "\n")
    _write(new / background.PID, str(os.getpid()))
    # A check run by hand, with no brief: not an experiment.
    _write(lab / "20261113-213344-hunyuan-check" / "t1_lamp.jpg", "jpeg")

    listed = list_experiments(lab)
    assert [e["name"] for e in listed] == ["20261114-090000-bedroom", "20261113-213931-office"]
    assert listed[0] | {} == {
        "name": "20261114-090000-bedroom", "question": "Which pose?", "run": None, "photo": "bedroom",
        "state": "running", "budget": {"generate": 1, "pose": 8}, "review": None, "trials": 0,
    }
    assert listed[1]["state"] == "finished" and listed[1]["run"] == "20261113-095725-office" and listed[1]["budget"] == {"generate": 2}
    assert list_experiments(tmp_path / "no-lab") == []

    detail = experiment_detail(old)
    first, second = detail["trials"]
    assert first["kind"] == "generate" and first["generation_seconds"] == 885 and first["hidden_by_wall"] is None
    assert first["picture"]["path"] == "20261113-213931-office/t1_desk.jpg"
    assert second["error"] == "Failed to open layer" and second["picture"] is None and second["outline_fit"] is None
    # Pictures not tied to a trial are shown as extras; the findings stay plain text.
    assert [p["path"] for p in detail["extras"]] == ["20261113-213931-office/desk_1536_vs_1024.jpg"]
    assert detail["findings"] == "Yes.\n<b>not html</b>"

    running = experiment_detail(new)
    assert running["trials"] == [] and running["findings"] is None and running["messages"] == ["My plan: baselines first."]
    # Its process gone and no report written: it stopped part-way.
    _write(new / background.PID, "999999")
    assert experiment_detail(new)["state"] == "stopped"


def test_an_experiment_is_told_in_a_few_lines_and_the_newest_is_found(tmp_path):
    lab = tmp_path / "lab"
    old = lab / "20261113-213931-office"
    _write(old / "brief.txt", "- You may generate 2 models with run_trial.\n\nQUESTION\nCan the desk be made faster?\n")
    _write(old / "trials.json", json.dumps([
        {"trial": 1, "kind": "run_trial", "object_id": "desk", "generator": "pixal3d", "settings": {"upsample_stage.target_resolution": 1024},
         "reason": "r", "generation_seconds": 885, "outline_fit": 0.6, "picture": "t1_desk.jpg"},
        {"trial": 2, "kind": "run_trial", "object_id": "lamp", "generator": "pixal3d", "settings": {}, "reason": "r", "error": "workflow failed"},
    ]))
    _write(old / "t1_desk.jpg", "jpeg")
    _write(old / "report.md", "# Experiment on 20261113-095725-office\n\n## The worker's findings\n\nYes, 3.5 times faster.\n")
    new = lab / "20261114-090000-bedroom"
    _write(new / "brief.txt", "- You may run 8 pose trials with pose_trial.\n\nQUESTION\nWhich pose?\n")
    _write(new / "log.jsonl", json.dumps({"kind": "worker", "text": "My plan: baselines first."}) + "\n")
    _write(new / background.PID, str(os.getpid()))

    assert newest_experiment(lab) == new
    assert experiment_status(old).splitlines() == [
        f"{old}: finished, not reviewed",
        "question: Can the desk be made faster?",
        "budget: 2 generate; trials so far: 2",
        f"  t1 generate desk with pixal3d, upsample_stage.target_resolution = 1024: generation_seconds 885, outline_fit 0.6 [{old / 't1_desk.jpg'}]",
        "  t2 generate lamp with pixal3d, no changes: failed: workflow failed",
        "findings:",
        "Yes, 3.5 times faster.",
    ]
    running = experiment_status(new)
    assert running.startswith(f"{new}: running (process {os.getpid()})")
    assert running.endswith("worker's latest message:\nMy plan: baselines first.")
    _write(new / background.PID, "999999")
    assert f"stopped without a report; see {new / background.LOG}, not reviewed" in experiment_status(new)

    # Ended experiments wait for review, oldest first, until one is recorded.
    assert unreviewed(lab).splitlines() == [
        f"{old}: finished, 2 trials. Can the desk be made faster?",
        f"{new}: stopped, 0 trials. Which pose?",
    ]
    record_review(old, "2. Can the desk be generated faster?", "Speed holds; quality was not really compared.",
                  "Follow-up on slim objects.", open=True)
    assert unreviewed(lab).splitlines() == [f"{new}: stopped, 0 trials. Which pose?"]
    assert experiment_status(old).splitlines()[0] == f"{old}: finished, reviewed, action open"
    assert experiment_status(old).endswith(
        "in 2. Can the desk be generated faster?:\n  verdict: Speed holds; quality was not really compared.\n"
        "  action: Follow-up on slim objects. (still to do)"
    )
    assert experiment_detail(old)["review"]["action"] == "Follow-up on slim objects."
    with pytest.raises(SystemExit):
        record_review(lab, "s", "v", "a", open=False)  # not an experiment

    # A decided action stays listed until what was done about it is recorded.
    assert open_actions(lab).splitlines() == [f"{old} (2. Can the desk be generated faster?): Follow-up on slim objects."]
    record_action(old, "Started the follow-up.", still_open=True)
    assert open_actions(lab).splitlines() == [f"{old} (2. Can the desk be generated faster?): Follow-up on slim objects."]
    record_action(old, "1024 made the default.")
    assert open_actions(lab) == "every reviewed experiment has been acted on"
    assert experiment_status(old).splitlines()[0] == f"{old}: finished, reviewed, acted on"
    today = experiment_detail(old)["review"]["date"]
    assert experiment_status(old).endswith(f"  acted {today}: Started the follow-up.\n  acted {today}: 1024 made the default.")
    with pytest.raises(SystemExit):
        record_action(new, "a")  # not reviewed


def test_a_queued_job_is_put_down_to_its_run_or_its_experiment_and_trial(tmp_path):
    runs, lab = tmp_path / "runs", tmp_path / "lab"
    (runs / "20261114-064019-bookshelf").mkdir(parents=True)
    (lab / "20261114-081407-office" / "20261114-081407-office-t3").mkdir(parents=True)

    assert job_owner("20261114-064019-bookshelf", runs, lab) == {"kind": "run", "name": "20261114-064019-bookshelf"}
    # The worker's own turns carry the experiment's name; a trial's jobs carry its folder's.
    assert job_owner("20261114-081407-office", runs, lab) == {"kind": "experiment", "name": "20261114-081407-office"}
    assert job_owner("20261114-081407-office-t3", runs, lab) == {"kind": "experiment", "name": "20261114-081407-office", "trial": 3}
    # A name that is neither (a one-off check, or a folder since removed) has no owner.
    assert job_owner("lab-ping", runs, lab) is None and job_owner("", runs, lab) is None
    assert job_owner("20261114-081407-office", runs, None) is None


def test_a_photo_that_is_not_a_picture_is_refused_before_anything_is_saved(tmp_path):
    import pytest

    from aomma.dashboard.dashboard import start_run

    with pytest.raises(ValueError):
        start_run(b"not a picture", tmp_path)
    assert not (tmp_path / "images").exists()


def test_a_name_given_for_a_photo_is_cleaned_up_for_its_file(tmp_path, monkeypatch):
    import io
    import subprocess

    from PIL import Image

    from aomma.dashboard import dashboard

    seen = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda arguments, **_: seen.append(arguments[-1]) or commands.append(arguments[-2]) or subprocess.CompletedProcess(arguments, 0, "  folder: runs/x-kitchen\n", ""),
    )
    commands = []
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="JPEG")
    assert dashboard.start_run(buffer.getvalue(), tmp_path, "My kitchen/../!") == "x-kitchen"
    assert seen == ["images/My-kitchen.jpg"]
    # The layout-first build steps, not `aomma run`'s single inventory and models.
    assert commands == ["staged"]
    dashboard.start_run(buffer.getvalue(), tmp_path, "My kitchen")
    assert seen[1] != seen[0]


def test_a_zipped_scan_is_unpacked_under_its_name_and_never_replaces_one(tmp_path):
    import zipfile

    import pytest

    from aomma.dashboard.dashboard import save_scan

    archive = tmp_path / "scan.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("Scan-1795028251/capture.json", "{}")
        zipped.writestr("Scan-1795028251/shots/shots.json", "[]")
        zipped.writestr("Scan-1795028251/../../outside.txt", "")
        zipped.writestr("Scan-1795028251/._capture.json", "")
        zipped.writestr("__MACOSX/Scan-1795028251/._rooms.json", "")
    scans = tmp_path / "scans"
    assert save_scan(archive, scans) == "Scan-1795028251"
    assert (scans / "Scan-1795028251" / "shots" / "shots.json").is_file()
    assert not (scans / "Scan-1795028251" / "._capture.json").exists()
    assert not (tmp_path / "outside.txt").exists()
    assert save_scan(archive, scans, "Scan-Office/../1795028251") == "Scan-Office-1795028251"
    assert save_scan(archive, scans, "Scan-Office-1795028251").startswith("Scan-Office-1795028251-")
    # Only the scans remain: the unpacking folders are gone.
    assert sorted(path.name for path in scans.iterdir())[0] == "Scan-1795028251"
    assert len(list(scans.iterdir())) == 3

    flat = tmp_path / "flat.zip"
    with zipfile.ZipFile(flat, "w") as zipped:
        zipped.writestr("capture.json", "{}")
        zipped.writestr("rooms.json", "[]")
    assert (scans / save_scan(flat, scans, "Scan-Flat-1") / "rooms.json").is_file()

    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as zipped:
        zipped.writestr("notes.txt", "")
    with pytest.raises(ValueError):
        save_scan(empty, scans)
    with pytest.raises(ValueError):
        save_scan(tmp_path / "scans" / "Scan-1795028251" / "capture.json", scans)


def test_a_round_that_has_ended_waits_for_review_like_an_experiment(tmp_path):
    lab = tmp_path / "lab"
    folder = lab / "20261120-capture-0b-noise"
    steps = [{"id": "score", "items": [{"phase": "done"}]}]
    _write(folder / "round.json", json.dumps({"title": "Noise floor", "steps": steps, "finished": 1.0, "outcome": "done"}))
    assert unreviewed(lab) == f"{folder}: round done. Noise floor"
    record_review(folder, "27. Noise floor", "Held.", "Chair to look into.", open=True)
    assert unreviewed(lab) == "every experiment that has ended has been reviewed"
    assert open_actions(lab) == f"{folder} (27. Noise floor): Chair to look into."
    record_action(folder, "Fixed.")
    # A round from before rounds were pinned ran the working tree.
    assert experiment_status(folder).splitlines()[:4] == [
        f"{folder}: round done, reviewed, acted on", "title: Noise floor", "code: working tree", "  score: done",
    ]


def test_labelled_runs_are_listed_by_round_and_one_is_shown_with_its_pictures(tmp_path):
    import numpy as np
    from PIL import Image

    from aomma.dashboard.dashboard import labels_detail, list_labelled
    from aomma.stages.labels import label_run

    run = tmp_path / "20261122-084312-KitchenScan-006-depth+roomplan"
    (run / "masks").mkdir(parents=True)
    Image.new("RGB", (64, 48)).save(run / "input.jpg")
    depth = np.full((48, 64), 2.0)
    depth[30:] = 1.0  # something a metre in front of the wall, which no mask claims: not grown into
    v, u = np.mgrid[0:48, 0:64].astype(float)
    points = np.stack([(u - 32) / 64 * depth, (v - 24) / 64 * depth, depth], axis=-1).astype(np.float32)
    np.save(run / "points.npy", points)
    (run / "survey.json").write_text(json.dumps({"walls": [{"id": "main_wall"}], "openings": [], "built_ins": []}))
    wall = np.zeros((48, 64), bool)
    wall[:30] = True
    Image.fromarray(wall).save(run / "masks" / "main_wall.png")
    (run / "run.json").write_text(json.dumps({"scan": "scans/Scan-KitchenScan-1795219255", "shot": "006", "condition": "depth+roomplan"}))
    (tmp_path / "20261121-000000-unlabelled").mkdir()  # no label map: not listed
    label_run(run)

    listed = list_labelled(tmp_path)
    assert [row["name"] for row in listed] == [run.name]
    assert listed[0]["batch"] == "20261122-084312"
    assert listed[0]["scan"] == "Scan-KitchenScan-1795219255" and listed[0]["shot"] == "006"
    assert abs(listed[0]["report"]["unknown"] - 18 / 48) < 1e-3

    detail = labels_detail(run)
    assert detail["map"]["path"] == f"{run.name}/labels.png"
    assert detail["how"]["path"] == f"{run.name}/debug/labels_settled.png"
    assert detail["labels"][0]["id"] == "main_wall" and detail["colours"]["wall"]


def test_a_round_shows_its_write_up_plan_pictures_and_step_output(tmp_path):
    from aomma.dashboard.dashboard import round_detail

    folder = tmp_path / "lab" / "20261129-shape"
    steps = [{"id": "compare", "title": "Compare", "items": [{"phase": "done", "log": "lab/20261129-shape/compare.txt"}]},
             {"id": "each", "title": "Each run", "items": [{"phase": "done", "log": "runs/r1/large.log"}]}]
    _write(folder / "round.json", json.dumps({"title": "Shape", "plan_file": "lab/shape.toml", "steps": steps}))
    _write(folder / "compare.txt", "rule holds\n")
    _write(tmp_path / "runs" / "r1" / "large.log", "a run's own log\n")
    (folder / "crops.jpg").write_bytes(b"jpg")
    _write(tmp_path / "lab" / "shape.toml", "# The question.\n#\n# The rule.\ntitle = \"Shape\"\n# not the notes\n")
    _write(tmp_path / "archive" / "photo" / "EXPERIMENTS.md", "# Notes\n## 1. Other\nnothing\n## 2. Shape\nRuns: `lab/20261129-shape/`.\n## 3. Later\nmore\n")
    detail = round_detail(folder)
    assert detail["notes"] == "The question.\n\nThe rule."
    assert [w["heading"] for w in detail["write_ups"]] == ["2. Shape"]
    assert [p["path"] for p in detail["pictures"]] == ["20261129-shape/crops.jpg"]
    # Only the logs kept in the round's folder: a per-run step's stay with its runs.
    assert [(log["file"], log["text"]) for log in detail["logs"]] == [("compare.txt", "rule holds\n")]


def test_built_scenes_are_listed_and_one_is_sent_with_its_points(tmp_path):
    import numpy as np

    from aomma.dashboard.dashboard import _SCENE_POINTS, list_scenes, scene_detail

    def scene(folder, scan):
        folder.mkdir(parents=True)
        box = {"centre": [0, 0, 0], "size": [1, 1, 1], "heading_deg": 0}
        items = [{"id": "desk", "one_view": False, "box": box, "sightings": [], "reports": []},
                 {"id": "shell", "one_view": True, "box": None, "sightings": [], "reports": []}]
        (folder / "scene.json").write_text(json.dumps({"scan": scan, "shots": {"005": "r5", "006": "r6"}, "left_out": {}, "items": items}))
        np.savez_compressed(folder / "points.npz", **{"005/desk": np.full((_SCENE_POINTS * 3, 3), 1.234, np.float32)})

    scene(tmp_path / "20261126-noise-floor" / "scene-base" / "Scan-OfficeScan-1", "Scan-OfficeScan-1")
    scene(tmp_path / "scene" / "Scan-KitchenScan-2", "Scan-KitchenScan-2")
    (tmp_path / "20261126-noise-floor" / "scene-base" / "notes").mkdir()  # no scene.json: not listed

    listed = {row["path"]: row for row in list_scenes(tmp_path)}
    office = listed["20261126-noise-floor/scene-base/Scan-OfficeScan-1"]
    assert (office["round"], office["step"], office["shots"]) == ("20261126-noise-floor", "base", ["005", "006"])
    assert (office["items"], office["many"], office["no_box"]) == (2, 1, 1)
    assert listed["scene/Scan-KitchenScan-2"]["round"] is None

    detail = scene_detail(tmp_path / "scene" / "Scan-KitchenScan-2")
    sent = detail["points_mm"]["005/desk"]
    assert len(sent) == _SCENE_POINTS * 3 and sent[0] == 1234  # a sample, flat, in mm
    assert detail["items"][0]["id"] == "desk"


def test_the_viewer_shows_the_scored_boxes_of_a_staged_build(tmp_path):
    import os

    from aomma.dashboard.dashboard import viewer_scene

    run = tmp_path / "run"
    run.mkdir()
    (run / "scene.usda").write_text("shell")
    assert viewer_scene(run) == run / "scene.usda"  # no boxes yet
    (run / "boxes.usda").write_text("boxes")
    os.utime(run / "scene.usda", (1, 1))  # the shell stage wrote it first
    assert viewer_scene(run) == run / "boxes.usda"
    assert viewer_scene(run, "built") == run / "scene.usda"
    os.utime(run / "scene.usda", None)
    os.utime(run / "boxes.usda", (1, 1))  # built on to its models after the boxes
    assert viewer_scene(run) == run / "scene.usda"
    assert viewer_scene(run, "boxes") == run / "boxes.usda"
    assert viewer_scene(run, "nonsense") == run / "scene.usda"
    (run / "twin.usda").write_text("#usda 1.0\n")  # a per-venue run's twin: its only scene
    assert viewer_scene(run) == run / "twin.usda" and viewer_scene(run, "built") == run / "scene.usda"
    assert viewer_scene(run, "nonsense") == run / "twin.usda"


def test_list_runs_shows_twins_and_hides_held_out(tmp_path, monkeypatch):
    from aomma.dashboard import dashboard

    monkeypatch.setattr(dashboard, "_held_out_names", lambda: frozenset({"99999999"}))
    photo = tmp_path / "20261201-000000-photo"
    photo.mkdir()
    (photo / "input.jpg").write_bytes(b"")
    for name in ("20261210-000001-arkitscenes-11111111-dense", "20261210-000002-arkitscenes-99999999-dense"):
        run = tmp_path / name
        run.mkdir()
        (run / "twin.usda").write_text("#usda 1.0\n")
        (run / "twin.json").write_text(json.dumps({"planes": [], "boxed": [1, 2, 3], "left_out": []}))
    (tmp_path / "20261210-000003-arkitscenes-22222222-dense").mkdir()  # not built to a twin yet
    assert dashboard.list_runs(tmp_path) == [
        {"name": "20261210-000001-arkitscenes-11111111-dense", "objects": 3},
        {"name": "20261201-000000-photo", "objects": 0},
    ]
    assert dashboard.has_scene(tmp_path / "20261210-000001-arkitscenes-11111111-dense")
    assert dashboard._held_out_run("20261210-000002-arkitscenes-99999999-dense/twin.usda")
    assert not dashboard._held_out_run("20261210-000001-arkitscenes-11111111-dense/twin.usda")


def _toy_venue_run(run):
    """A per-venue run of two instances on a 2 m floor, written through the stages' own types and file names."""
    import numpy as np

    from aomma.stages import fuse as F
    from aomma.stages import fusedshell as S
    from aomma.stages import instances as I
    from aomma.stages import meaning as M
    from aomma.stages import shape as SH
    from aomma.stages import twin as T

    run.mkdir()
    floor = np.array([[x, y, 0.0] for x in np.arange(0, 2, 0.1) for y in np.arange(0, 2, 0.1)])
    things = np.array([[0.5, 0.5, 0.3], [0.55, 0.5, 0.3], [1.5, 1.5, 0.3]])
    points = np.vstack([floor, things])
    np.save(run / F.POINTS_FILE, points.astype(np.float32))
    np.save(run / F.NORMALS_FILE, np.tile([0.0, 0.0, 1.0], (len(points), 1)).astype(np.float32))
    np.save(run / F.COUNTS_FILE, np.ones(len(points), np.int32))
    (run / F.SUMMARY_FILE).write_text(json.dumps({"frame": "run (+z up, metres)", "voxel_m": 0.02, "cells": len(points),
                                                  "points": 3 * len(points), "confidence": 2,
                                                  "frames": [{"name": "1.000", "kind": "input"}]}))
    (run / "frames" / "1.000").mkdir(parents=True)
    (run / "frames" / "1.000" / "input.jpg").write_bytes(b"")
    plane = S.Plane("floor", np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]),
                    np.ones((40, 40), bool))
    ceiling = S.Plane("ceiling", np.array([0, 0, 2.4]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                      np.array([0, 0, -1.0]), np.ones((40, 40), bool))
    found = {"floor": {"found": True, "level": 0.0}, "ceiling": {"found": True, "level": 2.4},
             "walls": {"found": 1, "kept": 0, "refused": {"short": 1, "sparse": 0}}, "seed": 0}
    (run / S.SHELL_FILE).write_text(json.dumps({"frame": "run (+z up, metres)", "cell_m": S.CELL_M,
                                                "planes": [plane.to_json(), ceiling.to_json()], "found": found}))
    np.save(run / I.CELLS_FILE, np.array([I.SHELL] * len(floor) + [0, 0, 1], np.int32))
    I.Instances("run (+z up, metres)", len(points), 3, 2, 2, [
        I.Instance(0, "chair", 2, [0.5, 0.5, 0.3], [0.5, 0.5, 0.3], [0.55, 0.5, 0.3]),
        I.Instance(1, None, 1, [1.5, 1.5, 0.3], [1.5, 1.5, 0.3], [1.5, 1.5, 0.3])]).write(run)
    M.Meanings("qwen4", 2, [M.Meaning(0, [M.Shown("1.000", 2)], "chair", "chair", 1),
                            M.Meaning(1, [M.Shown("1.000", 1)], "wall", "room", 1)]).write(run)
    (run / "asks").mkdir()
    (run / "asks" / "0000.json").write_text(json.dumps({"label": "meaning of instance 0", "image": "0000.jpg"}))
    (run / "asks" / "0000.jpg").write_bytes(b"")
    SH.Shapes("run (+z up, metres)", [SH.Box(0, 2, [0.4, 0.4, 0.8], [0.5, 0.5, 0.0], 30.0, "faces", 0.9, "floor"),
                                      SH.Box(1, 1, [0.2, 0.2, 0.2], [1.5, 1.5, 0.2], 0.0, "footprint", 0.5)]).write(run)
    T.Twin({"floor": 1, "ceiling": 1}, [0], {"called part of the room": [1]}).write(run)
    (run / T.TWIN_USD).write_text("#usda 1.0\n")
    (run / "run.json").write_text(json.dumps({"source": "toy", "condition": "dense", "commit": "abc"}))


def test_venue_page_reads_each_stage(tmp_path):
    from aomma.dashboard import venue

    run = tmp_path / "20261210-000000-arkitscenes-11111111-dense"
    _toy_venue_run(run)
    assert venue.is_venue_run(run)
    detail = venue.venue_detail(run)
    assert detail["kind"] == "venue" and len(detail["frames"]) == 1 and detail["frames"][0]["picture"]
    assert detail["shell"]["height_m"] == pytest.approx(2.4)  # floor to ceiling, as measured
    assert detail["shell"]["walls_refused"] == {"short": 1}  # reasons that refused nothing are left out
    chair, wall = detail["objects"]
    assert (chair["name"], chair["twin"], chair["box"]["stood"]) == ("chair", "boxed", "floor")
    assert chair["asked"]["path"].endswith("asks/0000.jpg") and wall["asked"] is None
    assert wall["label"] is None and wall["twin"] == "called part of the room"
    assert detail["twin"] == {"boxed": 1, "left_out": {"called part of the room": 1}}
    plan = run / venue.PLAN_FILE
    assert detail["plan"] and plan.exists()
    drawn = plan.stat().st_mtime
    venue.plan_picture(run)
    assert plan.stat().st_mtime == drawn  # not drawn again while its inputs are unchanged


def test_venue_plan_is_drawn_from_above(tmp_path):
    import numpy as np

    from aomma.dashboard import venue

    run = tmp_path / "20261210-000000-arkitscenes-11111111-dense"
    _toy_venue_run(run)
    image = np.asarray(venue.draw_plan(run))
    colours = {tuple(c) for c in image.reshape(-1, 3)}
    assert venue.PALETTE[0] in colours  # the chair's cells and its box, in its colour
    assert (243, 233, 210) in colours  # the floor built
    # x right and y up: the chair (0.5, 0.5) is drawn left of and below the wall-thing at (1.5, 1.5).
    ys, xs = np.nonzero(np.all(image == venue.PALETTE[0], axis=-1))
    ys1, xs1 = np.nonzero(np.all(image == venue.PALETTE[1], axis=-1))
    assert xs.mean() < xs1.mean() and ys.mean() > ys1.mean()


def test_a_venue_runs_reference_pose_is_the_scans_own_in_the_viewer():
    import numpy as np

    from aomma.dashboard.dashboard import BLENDER_TO_GLTF
    from aomma.data.capture import VENUE_RUN_TO_SCAN

    # The run's world is the scan's turned to +z up and Blender's export turns it back, so a pose passes unchanged.
    assert np.allclose(BLENDER_TO_GLTF @ np.linalg.inv(VENUE_RUN_TO_SCAN), np.eye(4))
    # And the export's own turn: Blender's up (+z) is glTF's up (+y), Blender's forward (+y) glTF's -z.
    assert np.allclose(BLENDER_TO_GLTF @ [0, 0, 1, 0], [0, 1, 0, 0]) and np.allclose(BLENDER_TO_GLTF @ [0, 1, 0, 0], [0, 0, -1, 0])
