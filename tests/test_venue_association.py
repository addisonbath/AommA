"""The instance stage under `dense+assoc`: association frames get SAM masks in a folder of their own and are linked
with the given frames, and a `dense` run's build is unchanged."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from aomma.pipeline import venue
from aomma.stages import instances as I
from aomma.stages import masks as MK


def _frame(name: str, kind: str):
    return SimpleNamespace(name=name, kind=kind, photo=lambda: Image.new("RGB", (64, 48)))


def _stage(tmp_path, monkeypatch, given: dict, every: int = 1):
    """Runs `venue.instances` with every model and file it reads stood in for; returns what `instances.build` got."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "shell.json").write_text(json.dumps({"found": {"floor": {}}}))
    for f in given["frames"]:  # the segment step writes the given frames' photos
        (run / I.FRAMES_DIR / f.name).mkdir(parents=True)
        Image.new("RGB", (64, 48)).save(run / I.FRAMES_DIR / f.name / "input.jpg")
    monkeypatch.setattr(I, "SAM_MASKS", True)
    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", every)  # every frame read, unless a test thins them
    monkeypatch.setattr(I, "MASK_FRAMES_BY_POSE", False)
    monkeypatch.setattr(venue, "segment", lambda run_dir: 0)
    monkeypatch.setattr(venue, "inputs", lambda run_dir: given)
    monkeypatch.setattr(venue, "note_made", lambda *a, **k: None)
    monkeypatch.setattr(venue.F, "read", lambda run_dir: SimpleNamespace(points=np.zeros((3, 3)), normals=None))
    monkeypatch.setattr(venue.fusedshell, "read", lambda run_dir: [])
    monkeypatch.setattr(I, "off_shell", lambda points, planes, found: np.ones(len(points), bool))
    monkeypatch.setattr("aomma.config.load_config", lambda: SimpleNamespace(comfy=SimpleNamespace(light=["x"])))
    monkeypatch.setattr("aomma.services.comfy_client", lambda url, run_dir: None)
    asked = []

    def masks(run_dir, frames, points, comfy, frames_dir, normals=None, words=None):
        for n, f in enumerate(frames):
            stack = np.zeros((1, 48, 64), bool)
            stack[0, n, 0] = True  # each frame's mask its own, to tell them apart
            MK.FrameMasks(stack, np.zeros((1, 2), int), 1, 0.0).write(run_dir / frames_dir / f.name)
        asked.append((frames_dir, [f.name for f in frames]))
        return {"made": len(frames), "frames_made": [f.name for f in frames],
                "servers": {f.name: "main" for f in frames}, "moved": []}

    monkeypatch.setattr(MK, "build", masks)
    got = {}

    def build(fused, planes, found, frames, sam=None):
        got["frames"] = [(f.name, f.kind) for f in frames]
        got["masks"] = {name: sam[name] for name in sam}
        return np.zeros(3, np.int32), "record"

    monkeypatch.setattr(I, "build", build)
    monkeypatch.setattr(I, "write", lambda *a: None)
    monkeypatch.setattr(I, "write_held", lambda *a: [])
    venue.instances(run)
    return run, asked, got


def test_association_frames_are_masked_apart_and_linked_with_the_given_frames(tmp_path, monkeypatch):
    given = {"frames": [_frame("a", "input"), _frame("b", "keyframe")], "association": [_frame("c", "association")]}
    run, asked, got = _stage(tmp_path, monkeypatch, given)
    assert asked == [(I.FRAMES_DIR, ["a", "b"]), (I.ASSOCIATION_DIR, ["c"])]
    assert (run / I.ASSOCIATION_DIR / "c" / "input.jpg").is_file()
    assert not (run / I.FRAMES_DIR / "c").exists()  # nothing reading the given frames meets it
    assert got["frames"] == [("a", "input"), ("b", "keyframe"), ("c", "association")]
    assert got["masks"]["c"][0, 0, 0] and got["masks"]["b"][0, 1, 0]  # each frame's own masks, read from disk


def test_a_dense_run_links_its_given_frames_alone(tmp_path, monkeypatch):
    run, asked, got = _stage(tmp_path, monkeypatch, {"frames": [_frame("a", "input"), _frame("b", "keyframe")]})
    assert asked == [(I.FRAMES_DIR, ["a", "b"])]
    assert got["frames"] == [("a", "input"), ("b", "keyframe")]
    assert not (run / I.ASSOCIATION_DIR).exists()


def test_a_thinned_run_asks_masks_of_the_frames_it_reads_alone(tmp_path, monkeypatch):
    frames = [_frame(n, "keyframe") for n in ("a", "b", "c", "d", "e")]
    run, asked, got = _stage(tmp_path, monkeypatch, {"frames": frames}, every=2)
    assert asked == [(I.FRAMES_DIR, ["a", "c", "e"])]  # 1 in 2 by time; b and d never asked
    assert got["frames"] == [(n, "keyframe") for n in "abcde"]  # every frame still handed to the stage
    assert sorted(got["masks"]) == ["a", "c", "e"]
