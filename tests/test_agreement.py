"""The agreement test's blind pairs: box edges projected and hidden, the view chosen where twins differ, and the
Review tab's items blind to the arms, with the repeats held back until the first are judged and the gap has passed."""

import json
from pathlib import Path

import numpy as np
import pytest

from aomma.data.capture import VENUE_RUN_TO_SCAN, View
from aomma.dashboard import eye
from aomma.loop import agreement as A


def _view(name: str = "v1") -> View:
    """A camera at the scan's origin looking down -z (ARKit's axes), 400x300, focal 300 px."""
    k = np.array([[300.0, 0, 200], [0, 300.0, 150], [0, 0, 1]])
    return View(name, "shot", "reference", name, np.eye(4), np.eye(4), k, (400, 300), (40, 30), Path("none"), {})


def _box(x: float = 0.0, y: float = 3.0) -> tuple[np.ndarray, float, float]:
    """A 0.5 m cube in the run's world (+z up), centred at (x, y) in plan: in front of `_view`, since run +y is the
    scan's -z."""
    fp = np.array([(x - 0.25, y - 0.25), (x + 0.25, y - 0.25), (x + 0.25, y + 0.25), (x - 0.25, y + 0.25)])
    return fp, -0.25, 0.25


def test_box_has_twelve_edges_from_eight_corners():
    fp, lo, hi = _box()
    edges = A.box_edges(fp, lo, hi)
    assert len(edges) == 12
    ends = {tuple(np.round(p, 6)) for edge in edges for p in edge}
    assert len(ends) == 8


def test_edges_project_in_front_and_hide_behind_a_measured_surface():
    view = _view()
    samples = A.edge_samples({0: _box()}, view, VENUE_RUN_TO_SCAN, None)
    pixels = np.vstack([p for p, _, _ in samples])
    # The cube's centre (run (0, 3, 0)) is straight ahead, so its edges sit round the image centre.
    assert abs(pixels[:, 0].mean() - 200) < 5 and abs(pixels[:, 1].mean() - 150) < 5
    assert not any(h.any() for _, h, _ in samples)
    # A surface measured 1 m away everywhere stands in front of the whole cube (2.75-3.25 m).
    wall = np.full((30, 40), 1.0)
    hidden = A.edge_samples({0: _box()}, view, VENUE_RUN_TO_SCAN, wall)
    assert all(h.all() for _, h, _ in hidden)
    # Behind the camera: nothing drawn.
    behind = A.edge_samples({0: _box(y=-3.0)}, view, VENUE_RUN_TO_SCAN, None)
    assert sum(len(p) for p, _, _ in behind) == 0


def test_the_view_where_the_twins_differ_comes_first():
    same, other = _view("same"), _view("other")
    one = {0: _box()}
    moved = {0: _box(x=0.6)}
    a = {"same": A.edge_samples(one, same, VENUE_RUN_TO_SCAN, None),
         "other": A.edge_samples(one, other, VENUE_RUN_TO_SCAN, None)}
    b = {"same": A.edge_samples(one, same, VENUE_RUN_TO_SCAN, None),
         "other": A.edge_samples(moved, other, VENUE_RUN_TO_SCAN, None)}
    assert A.differing_views(a, b, {"same": (400, 300), "other": (400, 300)}, n=1) == ["other"]


def _round(tmp_path: Path) -> Path:
    folder = tmp_path / "20261211-agreement-variants"
    folder.mkdir()
    arm = folder / "arms" / "link_tight" / "run-x"
    first = [{"pair": "P01", "venue": "1", "a": str(arm), "b": "runs/run-x"},
             {"pair": "P02", "venue": "2", "a": "runs/run-y", "b": str(arm)}]
    repeats = [{"pair": "R01", "of": "P01", "venue": "1", "a": "runs/run-x", "b": str(arm)}]
    (folder / "pairs.json").write_text(json.dumps({"seed": 1, "first": first, "repeats": repeats}))
    return folder


def _pictures(a: Path, b: Path, into: Path) -> list[dict]:
    into.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    groups = []
    for side in ("A", "B"):
        path = into / f"plan-{side}.png"
        Image.new("RGB", (8, 8)).save(path)
        groups.append({"label": side, "pictures": [{"label": side, "path": str(path)}]})
    return groups


def test_items_name_no_arm_and_answer_with_a_b_or_same(tmp_path):
    folder, root = _round(tmp_path), tmp_path / "eye"
    made = A.post(folder, root, "first", now=0.0, pictures=_pictures)
    assert made == [A.item_id(folder, "P01"), A.item_id(folder, "P02")]
    shown = (root / made[0] / "item.json").read_text()
    # An arm's name as a word, or a path into the arms or runs, would tell the user which side is which ("baseboards"
    # in the instructions does not).
    import re

    for word in ("link_tight", "arms", "base", "runs"):
        assert not re.search(rf"\b{word}\b", shown), word
    item = json.loads(shown)
    assert item["kind"] == "pair" and item["choices"] == A.CHOICES
    assert A.post(folder, root, "first", now=0.0, pictures=_pictures) == []  # already there
    eye.judge(root, made[0], "fail", "")
    found = A.collect(folder, root)
    assert found["answers"] == {"P01": {"answer": "B", "at": found["answers"]["P01"]["at"], "note": ""}}


def test_repeats_wait_for_every_first_verdict_and_the_gap(tmp_path):
    folder, root = _round(tmp_path), tmp_path / "eye"
    made = A.post(folder, root, "first", now=0.0, pictures=_pictures)
    eye.judge(root, made[0], "pass", "")
    with pytest.raises(SystemExit, match="not judged"):
        A.post(folder, root, "repeats", pictures=_pictures)
    eye.judge(root, made[1], "unsure", "")
    last = json.loads((root / made[1] / "verdict.json").read_text())["at"]
    with pytest.raises(SystemExit, match="wait until"):
        A.post(folder, root, "repeats", now=last + 0.9 * A.REPEAT_GAP_DAYS * 86400, pictures=_pictures)
    assert A.post(folder, root, "repeats", now=last + 1.1 * A.REPEAT_GAP_DAYS * 86400, pictures=_pictures) == [A.item_id(folder, "R01")]
    eye.judge(root, A.item_id(folder, "R01"), "pass", "")
    assert A.collect(folder, root)["answers"]["R01"]["of"] == "P01"



def test_a_camera_wedge_points_where_the_camera_looks_in_the_runs_frame():
    from types import SimpleNamespace

    from aomma.data.capture import Y_UP_TO_Z_UP

    # 90 degrees across (fx = half the width), level, at the scan's origin: ARKit's -z is the run's +y.
    view = SimpleNamespace(size=(200, 100), k=np.array([[100.0, 0, 100], [0, 100, 50], [0, 0, 1]]),
                           camera_to_world=np.eye(4))
    centre, far = A.camera_wedge(view, Y_UP_TO_Z_UP, reach=2.0)
    assert np.allclose(centre, [0, 0])
    assert np.allclose(sorted(far[:, 0]), [-2, -2, 2, 2]) and np.allclose(far[:, 1], 2.0)
    # Turned to face ARKit's +x (90 degrees about +y), it looks along the run's +x.
    turn = np.array([[0.0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
    view.camera_to_world = turn
    _, far = A.camera_wedge(view, Y_UP_TO_Z_UP, reach=2.0)
    assert np.allclose(far[:, 0], 2.0)


def test_the_plan_marks_its_cameras():
    points = np.random.default_rng(0).uniform(0, 4, (500, 3))
    plain = A.plan_picture(points, {}, (0, 0, 4, 4))
    marked = A.plan_picture(points, {}, (0, 0, 4, 4), [("1", np.array([2.0, 2]), np.array([[1.0, 3.5], [3, 3.5],
                                                                                            [3, 3.5], [1, 3.5]]))])
    dark = lambda im: int((np.asarray(im).sum(axis=2) < 200).sum())  # noqa: E731
    assert dark(marked) > dark(plain)


def test_the_hull_keeps_the_outline_and_drops_inner_points():
    hull = A._hull(np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1], [1, 0]]))
    assert sorted(hull) == [(0, 0), (0, 2), (2, 0), (2, 2)]


def test_box_names_follow_the_plan_order_the_pictures_number(tmp_path):
    import json

    import numpy as np

    from aomma.loop import agreement

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    boxes = {7: (square + 5, 0.0, 1.0), 3: (square, 0.0, 1.0), 9: (square + 2, 0.0, 1.0)}
    (tmp_path / "meaning.json").write_text(json.dumps({"meanings": [
        {"instance": 7, "name": "sofa"}, {"instance": 3, "name": "lamp"}, {"instance": 9, "name": ""}]}))
    # Numbered by place (x, then y), not by instance: the lamp at the origin is 1.
    assert agreement.box_names(tmp_path, boxes) == ["lamp", "unnamed", "sofa"]
    assert agreement.legend(["lamp", "sofa"]) == "  1  lamp\n  2  sofa"
    assert agreement.legend(["lamp", "sofa"], only=[1]) == "  2  sofa"


# The replay index is a lab script, kept in the private repository only, so the public snapshot skips this test.
@pytest.mark.skipif(not Path("lab/agreement_pairs.py").exists(), reason="lab/ is not published")
def test_the_replay_index_reads_a_views_file_or_its_score_folder(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("agreement_pairs", Path("lab/agreement_pairs.py"))
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    for split, venue in (("train", "1"), ("dev", "2")):
        (tmp_path / split).mkdir()
        (tmp_path / split / "views.jsonl").write_text(json.dumps({"venue": venue, "run": f"runs/{venue}"}) + "\n")
    pairs.replay_index(tmp_path / "a", [tmp_path / "train" / "views.jsonl", tmp_path / "dev"])
    rows = [json.loads(line) for line in (tmp_path / "a" / "views.jsonl").read_text().splitlines()]
    assert rows == [{"venue": "1", "run": "runs/1"}, {"venue": "2", "run": "runs/2"}]
