"""The object measure (`scoring.objects`): hull and one-to-one matching on hand-made boxes, boxes read from a twin as
the form recognises them, and a comparison that names no venue."""

import numpy as np
import pytest

from aomma.scoring import objects
from aomma.stages import shape as SH
from aomma.stages import twin as T

pytest.importorskip("pxr")


def _upright(centre, size, bottom=0.0, height=1.0, yaw=0.0):
    return SH.footprint(centre, size, yaw), bottom, bottom + height


def test_hull_of_a_box_is_its_footprint_counter_clockwise():
    points, _ = T.box_mesh(SH.Box(1, 10, [2.0, 1.0, 0.5], [0.0, 0.0, 0.0], 30.0, "faces", 1.0))
    ring = objects.hull(points[:, :2])
    assert len(ring) == 4
    x, y = ring[:, 0], ring[:, 1]
    assert np.isclose((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2, 2.0)  # positive: counter-clockwise


def test_matching_is_one_to_one_so_a_merged_box_stands_for_one_object():
    chairs = [_upright([0, 0], [0.5, 0.5]), _upright([0.6, 0], [0.5, 0.5])]
    merged = {7: _upright([0.3, 0], [1.1, 0.5])}  # one box over both chairs: IoU about 0.45 with each
    found = objects.match(chairs, merged)
    assert len(found) == 1 and next(iter(found.values()))[0] == 7


def test_a_split_object_is_held_by_none_of_its_small_pieces():
    table = [_upright([0, 0], [2.0, 1.0])]
    pieces = {1: _upright([-0.75, 0], [0.4, 1.0]), 2: _upright([0.75, 0], [0.4, 1.0])}  # IoU 0.2 each
    assert objects.match(table, pieces) == {}


def test_the_best_overlap_is_taken_first():
    truths = [_upright([0, 0], [1.0, 1.0])]
    ours = {1: _upright([0.3, 0], [1.0, 1.0]), 2: _upright([0.05, 0], [1.0, 1.0])}
    assert objects.match(truths, ours)[0][0] == 2


def test_boxes_are_read_from_the_twin_and_skins_are_not_boxes(tmp_path):
    from pxr import Gf, Usd, UsdGeom

    path = tmp_path / T.TWIN_USD
    T.write_usd([], [SH.Box(3, 40, [0.4, 0.6, 0.8], [0.5, 0.5, 0.0], 30.0, "faces", 0.9)], path)
    stage = Usd.Stage.Open(str(path))
    UsdGeom.Xform.Define(stage, "/box_9")
    skin = UsdGeom.Mesh.Define(stage, "/box_9/Geom")
    skin.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0.3), Gf.Vec3f(0, 1, 0)])
    skin.CreateFaceVertexCountsAttr([4])
    skin.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.GetRootLayer().Save()
    found = objects.twin_boxes(path)
    assert list(found) == [3]
    footprint, bottom, top = found[3]
    assert (bottom, top) == pytest.approx((0.0, 0.8), abs=1e-6)
    assert len(footprint) == 4


def test_compare_counts_misses_and_names_no_venue(monkeypatch):
    scores = {"a1": objects.ObjectScore("a1", "v1", 4, 3, 10), "a2": objects.ObjectScore("a2", "v2", 2, 2, 5),
              "b1": objects.ObjectScore("b1", "v1", 4, 2, 8), "b2": objects.ObjectScore("b2", "v2", 2, 2, 5)}
    monkeypatch.setattr(objects, "score_run", lambda run: scores[run.name])
    got = objects.compare_runs({"v1": "a1", "v2": "a2"}, {"v1": "b1", "v2": "b2"}, seed=1)["objects"]
    assert got["missed"]["mean_difference_cm"] == pytest.approx(12.5)  # v1 missed 25% -> 50%, v2 0% -> 0%
    assert got["totals"]["before"] == {"seen": 6, "matched": 5, "boxes": 15}
    assert "v1" not in repr(got) and "v2" not in repr(got)
    assert any("objects missed" in line for line in objects.describe({"objects": got}))
