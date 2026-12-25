"""The walk's draw: references held back where the rest of the walk also measures what they cost, every other frame
given, written once and never drawn again."""

import json
from pathlib import Path

import numpy as np
import pytest

from aomma.data import capture, walk
from aomma.data.capture import Capture, View


def _view(name: str, x: float) -> View:
    pose = np.eye(4)
    pose[0, 3] = x
    return View(name=name, kind="keyframe", role=None, label="", camera_to_world=pose, depth_to_world=pose,
                k=np.array([[2.0, 0, 2], [0, 2, 1.5], [0, 0, 1]]), size=(4, 3), depth_size=(4, 3), image=Path("x"),
                info={"timestamp": x})


class _Line(Capture):
    """Twelve frames a metre apart along x, all looking the same way, so no two are near by pose."""

    name = "line"
    source = "arkitscenes"
    video_id = "42"

    @property
    def keyframes(self):
        return [_view(f"f{i:02d}", float(i)) for i in range(12)]

    @property
    def shots(self):
        return []

    def depth(self, view):
        return np.ones((3, 4), np.float32), np.full((3, 4), 2, np.uint8)


ROOM = np.array([[x, 0, 0] for x in range(40)])


def _cells(name: str) -> np.ndarray:
    """Every frame measures the room; f03, f04 and f09 also measure cells no other frame does."""
    only = {"f03": 10, "f04": 5, "f09": 10}.get(name, 0)
    return np.r_[ROOM, np.array([[int(name[1:]), 1, k] for k in range(only)]).reshape(-1, 3)]


@pytest.fixture
def toy(monkeypatch):
    """f04 sees all of f01, and the input f06 all of f07; nothing else sees over half of anything."""
    from aomma.scoring import endtoend

    def seen(capture, ref, depth, valid, inputs):
        [frame] = inputs
        return valid.copy() if (ref.name, frame.name) in {("f01", "f04"), ("f07", "f06")} else valid & False

    monkeypatch.setattr(endtoend, "seen_by_inputs", seen)
    monkeypatch.setattr(walk, "frame_cells", lambda capture, view, cell_m: _cells(view.name))
    line = _Line()
    pool = line.keyframes
    return line, pool, [pool[0], pool[6]]


def test_references_are_held_back_where_the_walk_loses_nothing_and_every_other_frame_is_given(toy):
    line, pool, inputs = toy
    found = walk.draw(line, inputs, pool, [], walk.WalkRule(references=3))
    # f01 would take f04 (which sees it) and f04's own cells; f03 and f09 their own; f07 is seen by an input. The
    # earliest frames that cost nothing, 1 m apart: f02, f05, f08.
    assert found["references"] == ["f02", "f05", "f08"]
    assert found["inputs"] == ["f00", "f06"]
    assert found["given"] == ["f01", "f03", "f04", "f07", "f09", "f10", "f11"]
    assert found["cells_given"] == found["cells_all"] == 40 + 25


def test_a_reference_takes_the_frames_near_it_with_it(toy):
    line, pool, inputs = toy
    rule = walk.WalkRule(references=1)
    near = walk._near(line, pool, 1, np.ones((12, 12)), *walk._pose(pool), rule)
    assert [pool[i].name for i in np.nonzero(near)[0]] == ["f01", "f04"]


def test_the_walk_is_written_once_read_back_and_never_drawn_again(toy, tmp_path, monkeypatch):
    from aomma.data import arkitscenes

    line, pool, inputs = toy
    path = tmp_path / "walk.json"
    entry = walk.draw(line, inputs, pool, [], walk.WalkRule())
    path.write_text(__import__("json").dumps({"rule": __import__("dataclasses").asdict(walk.WalkRule()),
                                              "captures": {"42": entry}}))
    assert walk.roles_of("42", path) == {"f00": "input", "f06": "input"} | {r: "reference" for r in
                                                                             entry["references"]}
    line.protocol = "walk"
    assert [k.name for k in walk.given(line, path)] == entry["given"]
    with pytest.raises(SystemExit, match="never drawn again"):
        walk.assign(arkitscenes.Recording(tmp_path), walk.WalkRule(references=5), path)


def test_conditions_say_which_draw_their_runs_read():
    assert capture.protocol_of("walk") == "walk"
    assert capture.protocol_of("dense+assoc") == capture.protocol_of(None) == "drawn"
    assert "walk" in capture.PER_VENUE and "walk" in capture.SEEN_AS_DENSE


def test_venues_set_aside_are_read_by_video(tmp_path):
    path = tmp_path / "set_aside.json"
    assert walk.set_aside(path) == set()
    path.write_text('{"why": "x", "decided": "y", "videos": {"42": "train", "43": "dev"}}')
    assert walk.set_aside(path) == {"42", "43"}


def test_fixed_references_come_first_and_only_candidates_are_chosen_after(toy):
    line, pool, inputs = toy
    rule = walk.WalkRule(references=2)
    found = walk.draw(line, inputs, pool, [], rule, candidates=[pool[2], pool[3]], fixed=[pool[9]])
    # f09 is held back however much it costs (its own 10 cells), and counts as one of the two; of the candidates,
    # f02 costs nothing.
    assert found["references"] == ["f09", "f02"]
    assert "f09" not in found["given"] and "f03" in found["given"] and "f05" in found["given"]
    assert found["cells_given"] == found["cells_all"] - 10


def test_a_scans_walk_gives_its_shots_beside_its_keyframes(toy, tmp_path):
    import dataclasses
    import json

    line, pool, inputs = toy
    entry = walk.draw(line, inputs, pool, [], walk.WalkRule(references=1))
    path = tmp_path / "walk.json"
    path.write_text(json.dumps({"rule": dataclasses.asdict(walk.WalkRule()), "captures": {"scan": entry}}))

    class _Scan(Capture):
        name, source = "scan", "aommacapture"
        keyframes = pool[:6]
        shots = [dataclasses.replace(v, kind="shot") for v in pool[6:]]

    given = walk.given(_Scan(), path)
    assert [v.name for v in given] == entry["given"]
    assert {v.kind for v in given} == {"keyframe", "shot"}


def test_a_scan_opens_under_either_protocol():
    scan = capture.open_capture(Path("scans/none"), protocol="walk")
    assert isinstance(scan, capture.Scan) and scan.protocol == "walk"
    assert capture.open_capture(Path("scans/none")).protocol == "drawn"
    with pytest.raises(ValueError, match="unknown protocol"):
        capture.open_capture(Path("scans/none"), protocol="stream")


def test_a_venue_run_and_its_sam_cache_are_given_the_same_frames_less_the_shots_left_out(tmp_path, monkeypatch):
    from types import SimpleNamespace

    shot = lambda name, role: SimpleNamespace(name=name, kind="shot", role=role)  # noqa: E731
    key = lambda name: SimpleNamespace(name=name, kind="keyframe", role=None)  # noqa: E731
    whole = SimpleNamespace(name="Scan-Toy", shots=[shot("s1", "input"), shot("s2", "input"), shot("s3", "input"),
                                                     shot("s4", None)])
    monkeypatch.setattr(walk, "given", lambda capture, path=None: [key("k1"), key("k2"), shot("s4", None)])
    monkeypatch.setattr(walk, "path_for", lambda capture, refs=None: tmp_path / "walk.json")
    (tmp_path / "Scan-Toy").mkdir()
    (tmp_path / "Scan-Toy" / "pose_check.json").write_text(json.dumps({"shots": {
        "s2": {"verdict": {"ok": False, "why": "5 cm off"}}, "s1": {"verdict": {"ok": True}}}}))
    check = {"shots": {"s1": {"ok": True}, "s2": {"ok": True}, "s3": {"ok": True},
                       "s4": {"ok": False, "problems": ["blurred"]}}}
    kept, left = capture.venue_views(whole, check, tmp_path, "walk")
    assert [v.name for v in kept] == ["s1", "s3", "k1", "k2"]
    assert [(v.name, v.kind, v.why) for v in left.views] == [("s2", "input", "pose failed gate 0: 5 cm off"),
                                                            ("s4", "keyframe", "scan check: blurred")]


def test_a_scan_with_a_stream_draws_its_references_from_the_stream_and_leaves_its_keyframes_out(toy, tmp_path):
    import dataclasses

    line, pool, _ = toy
    inputs = [dataclasses.replace(pool[i], kind="shot", role="input") for i in (0, 6)]
    reference_shot = dataclasses.replace(pool[10], kind="shot", role="reference")
    streamed = [dataclasses.replace(v, kind="stream") for i, v in enumerate(pool) if i not in (0, 6, 10)]
    # Keyframes of the same moments, as the app writes them beside the stream: never in the pool.
    keyframes = [dataclasses.replace(v, name=f"k{v.name[1:]}") for v in pool]

    class _Streamed(Capture):
        name, source = "Scan-Toy-1", "aommacapture"
        shots = [*inputs, reference_shot]
        stream = streamed
        depth = _Line.depth

    _Streamed.keyframes = keyframes
    # f03 shows the board: a run must never see it, so it is in no pool.
    board = tmp_path / "Scan-Toy-1" / "board_stream.json"
    board.parent.mkdir()
    board.write_text(json.dumps({"scan": "Scan-Toy-1", "min_markers": 1, "made": "x", "frames": {"f03": 2}}))
    entry = walk.assign_scan(_Streamed(), refs=tmp_path)
    record = json.loads((tmp_path / "Scan-Toy-1" / "walk.json").read_text())
    assert record["rule"]["version"] == walk.STREAM_RULE.version == 2
    assert entry["frames"] == 11 and entry["inputs"] == ["f00", "f06"]
    stream_names = {v.name for v in streamed}
    assert entry["references"] and set(entry["references"]) <= stream_names
    assert "f03" not in entry["given"] + entry["references"]
    assert not any(n.startswith("k") for n in entry["given"] + entry["references"])
    assert "f10" in entry["given"]  # the app's reference shot is given, as the plan's pool says
    given = walk.given(_Streamed(), tmp_path / "Scan-Toy-1" / "walk.json")
    assert {v.name for v in given} == set(entry["given"]) and {v.kind for v in given} == {"stream", "shot"}


def test_a_scan_without_a_stream_keeps_the_keyframe_rule():
    class _Plain(Capture):
        name, source = "Scan-Toy-2", "aommacapture"

    assert _Plain().stream == [] and walk.STREAM_RULE != walk.WalkRule()


def test_a_stream_frame_held_back_by_the_walk_is_a_reference_shot_read_from_the_stream(tmp_path):
    import dataclasses

    from PIL import Image
    from test_capture import scan as make_scan
    from test_stream import _entry

    folder = make_scan(tmp_path, ("input", "reference"))
    (folder / "stream").mkdir()
    for n in range(3):
        Image.fromarray(np.full((4, 3), 1000 * (n + 1), np.uint16)).save(folder / "stream" / f"{n:06d}.depth.png")
        Image.fromarray(np.full((4, 3), 2, np.uint8)).save(folder / "stream" / f"{n:06d}.conf.png")
    (folder / "stream" / "stream.json").write_text(json.dumps({"video": "stream.mov", "depthScale": 0.001,
                                                               "rateHz": 10, "frames": [_entry(n) for n in range(3)]}))
    refs = tmp_path / "refs"
    (refs / folder.name).mkdir(parents=True)
    entry = {"inputs": ["000"], "references": ["stream-000001"], "given": ["001", "stream-000000", "stream-000002"],
             "filtered": []}
    (refs / folder.name / "walk.json").write_text(json.dumps({"rule": dataclasses.asdict(walk.STREAM_RULE),
                                                              "captures": {folder.name: entry}}))
    scan = capture.Scan(folder, refs, stream_cache=tmp_path / "cache")
    scan.protocol = "walk"
    roles = {v.name: (v.kind, v.role) for v in scan.shots}
    assert roles == {"000": ("shot", "input"), "001": ("shot", "given"), "stream-000001": ("shot", "reference")}
    held = scan.shot("stream-000001")
    depth, conf = scan.depth(held)
    assert np.allclose(depth, 2.0) and (conf == 2).all()  # the stream's own PNGs, frame 1
    with pytest.raises(SystemExit, match="stream-unpack"):
        scan.photo(held)
    assert [v.name for v in walk.given(scan, refs / folder.name / "walk.json")] == [
        "stream-000000", "stream-000002", "001"]
