"""The keyframe draw: spread along the walk, never near a reference, written once and never drawn again."""

from pathlib import Path

import numpy as np
import pytest

from aomma.data import keyframes
from aomma.data.capture import Capture, View


def _view(name: str, x: float, kind: str = "keyframe", role: str | None = None, heading: float = 0.0) -> View:
    pose = np.eye(4)
    turn = np.radians(heading)
    pose[:3, :3] = [[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]]
    pose[0, 3] = x
    return View(name=name, kind=kind, role=role, label="", camera_to_world=pose, depth_to_world=pose,
                k=np.array([[2.0, 0, 2], [0, 2, 1.5], [0, 0, 1]]), size=(4, 3), depth_size=(4, 3), image=Path("x"),
                info={"timestamp": x})


class _Walk(Capture):
    """A 10 m walk along x: a keyframe every 0.25 m, inputs at 1, 5 and 9 m, a reference at 3 m facing the same way
    as the walk (so keyframes beside it are near by pose) and one at 7 m turned round (near by pose to none)."""

    name = "walk"
    source = "arkitscenes"
    video_id = "42"

    @property
    def shots(self):
        return [_view("in1", 1.0, "shot", "input"), _view("in5", 5.0, "shot", "input"),
                _view("in9", 9.0, "shot", "input"), _view("ref3", 3.0, "shot", "reference"),
                _view("ref7", 7.0, "shot", "reference", heading=180.0)]

    @property
    def keyframes(self):
        return [_view(f"k{i:02d}", i * 0.25) for i in range(41)]

    def depth(self, view):
        return np.ones((3, 4), np.float32), np.full((3, 4), 2, np.uint8)


@pytest.fixture
def seeing(monkeypatch):
    """The seen test made a table: keyframes k26-k30 (6.5-7.5 m) see all of ref7, the rest none of anything."""
    from aomma.scoring import endtoend

    def seen(capture, ref, depth, valid, inputs):
        [frame] = inputs
        return valid.copy() if ref.name == "ref7" and frame.name in {f"k{i}" for i in range(26, 31)} else valid & False

    monkeypatch.setattr(endtoend, "seen_by_inputs", seen)


def test_spread_takes_the_nearest_unchosen_frame_to_evenly_spaced_points_of_the_walk():
    along = np.arange(11.0)  # a frame at every metre, 0-10 m
    assert keyframes.spread([0, 2, 4, 6, 8, 10], along, 2, 0.5) == [2, 8]  # targets 2.5 m and 7.5 m
    assert keyframes.spread([3, 4], along, 2, 0.5) == [3, 4]  # no more eligible than asked: all of them
    assert keyframes.spread([8, 9, 10], along, 2, 0.5) == [8, 9]  # both targets nearest 8: the second takes the next


def test_keyframes_near_a_reference_by_pose_or_by_what_they_see_are_never_given(seeing):
    rule = keyframes.KeyframeRule(count=5)
    found = keyframes.draw(_Walk(), _Walk().keyframes, rule)
    near_pose = {f"k{i:02d}" for i in range(11, 14)}  # 2.75-3.25 m: within 0.5 m (strictly) of ref3, same heading
    near_seen = {f"k{i}" for i in range(26, 31)}
    assert found["candidates"] == 41 and found["eligible"] == 41 - 3 - 5
    assert len(found["given"]) == 5 and not set(found["given"]) & (near_pose | near_seen)
    # Targets 1, 3, 5, 7 and 9 m of the walk; 3 m and 7 m fall to the nearest eligible keyframe, the earlier on a tie.
    assert found["given"] == ["k04", "k10", "k20", "k25", "k36"]
    assert found == {**keyframes.draw(_Walk(), _Walk().keyframes, rule), "made": found["made"]}


def test_the_draw_is_written_once_read_back_and_never_drawn_again(seeing, tmp_path, monkeypatch):
    from aomma.data import scanroles

    monkeypatch.setattr(scanroles, "keyframes_for_runs", lambda capture, refs: capture.keyframes)
    path = tmp_path / "keyframes.json"
    with pytest.raises(SystemExit, match="no keyframes drawn"):
        keyframes.given(_Walk(), path=path)
    entry = keyframes.assign(_Walk(), keyframes.KeyframeRule(count=5), path=path)
    assert [k.name for k in keyframes.given(_Walk(), path=path)] == entry["given"]
    monkeypatch.setattr(keyframes, "draw", lambda *a: pytest.fail("drawn again"))
    assert keyframes.assign(_Walk(), keyframes.KeyframeRule(count=5), path=path) == entry
    with pytest.raises(SystemExit, match="never drawn again"):
        keyframes.assign(_Walk(), keyframes.KeyframeRule(count=6), path=path)


def test_a_dense_run_is_given_its_input_shots_and_the_drawn_keyframes_and_nothing_else(seeing, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from aomma.data import capture, scanroles

    monkeypatch.setattr(scanroles, "keyframes_for_runs", lambda c, refs: c.keyframes)
    monkeypatch.setattr(capture, "open_capture", lambda folder: _Walk())
    monkeypatch.setattr(capture, "contents", lambda scan: SimpleNamespace(ok=True))
    monkeypatch.setattr(keyframes, "path_for", lambda c, refs=None: tmp_path / "keyframes.json")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"scan": "walk", "condition": "dense"}))
    with pytest.raises(SystemExit, match="no keyframes drawn"):
        capture.inputs(run)
    entry = keyframes.assign(_Walk(), keyframes.KeyframeRule(count=5))
    found = capture.inputs(run)
    assert [(f.name, f.kind) for f in found["frames"]] == [("in1", "input"), ("in5", "input"), ("in9", "input")] + [
        (n, "keyframe") for n in entry["given"]]
    assert "depth" not in found and "camera_to_world" not in found  # no single shot: the frames carry their own
    assert np.allclose(found["frames"][1].camera_to_world[:3, 3], [5, 0, 0])


def test_a_per_venue_run_names_no_shot_and_sits_in_its_scans_world_turned_z_up(tmp_path, monkeypatch):
    import json

    from aomma.data import capture, views

    monkeypatch.setattr(views, "open_capture", lambda folder: _Walk())
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"scan": "walk", "condition": "dense"}))
    scan, shot = views.run_scan(run)
    assert shot is None
    to_scan = views.run_to_scan(run, shot)
    # 3 m up in the run (+z) is 3 m up in the scan (+y); the run's +y is the scan's -z, as `Y_UP_TO_Z_UP` turns it.
    assert np.allclose(to_scan @ [1, 2, 3, 1], [1, 3, -2, 1])
    assert np.allclose(capture.Y_UP_TO_Z_UP @ to_scan, np.eye(4))


def test_a_venue_run_is_refused_before_its_keyframes_are_drawn(tmp_path, monkeypatch):
    from aomma.data import arkitscenes

    monkeypatch.setattr(keyframes, "path_for", lambda c, refs=None: tmp_path / "keyframes.json")
    with pytest.raises(SystemExit, match="no keyframes drawn"):
        arkitscenes.import_venue(_Walk(), tmp_path / "runs")
    with pytest.raises(SystemExit, match="per input shot"):
        arkitscenes.import_venue(_Walk(), tmp_path / "runs", condition="depth")
    assert not (tmp_path / "runs").exists()
