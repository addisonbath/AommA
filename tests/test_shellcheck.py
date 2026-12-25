"""The shell check's own parts on toy cases: the laser truth frozen once and fitted with the method as frozen, points
from a laser grid back on the plane that drew them, and CA-1M's structural kinds."""

from types import SimpleNamespace

import numpy as np
import pytest

from aomma.judges import shellcheck as SC
from aomma.stages import fusedshell as S


def _floor_plane():
    mask = np.ones((40, 40), bool)  # 2 m by 2 m of 5 cm cells
    return S.Plane("floor", np.array([-1.0, -1.0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                   np.array([0, 0, 1.0]), mask)


def test_the_laser_truth_is_fitted_once_with_the_method_as_frozen_then_read_back(tmp_path, monkeypatch):
    capture = SimpleNamespace(video_id="v1", shots=[], keyframes=[])
    monkeypatch.setattr(SC, "truth_path", lambda c: tmp_path / c.video_id / SC.TRUTH_FILE)
    monkeypatch.setattr(SC, "fuse", lambda parts: "fused")
    monkeypatch.setattr(S, "SIMPLEST_SHELL", True)  # as a round's arm would set them
    monkeypatch.setattr(S, "WALLS_FULL_HEIGHT", True)
    built_with = []

    def build(fused):
        built_with.append((S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT))
        return [_floor_plane()], {"floor": {"found": True, "level": 0.0}}

    monkeypatch.setattr(S, "build", build)
    planes, found = SC.laser_truth(capture)
    assert built_with == [(False, False)] and (S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT) == (True, True)
    assert (tmp_path / "v1" / SC.TRUTH_FILE).is_file()

    monkeypatch.setattr(S, "build", lambda fused: pytest.fail("a frozen truth is never fitted again"))
    again, found_again = SC.laser_truth(capture)
    assert len(again) == 1 and np.array_equal(again[0].mask, planes[0].mask) and found_again == found


def test_the_method_as_frozen_restores_the_arms_switches():
    defaults = S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT
    S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT = True, True
    try:
        with SC._method_as_frozen():
            assert (S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT) == (False, False)
        assert (S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT) == (True, True)
    finally:
        S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT = defaults


def test_laser_pixels_become_points_on_the_plane_that_drew_them():
    # A camera 1.5 m up, turned to look down and ahead; the floor drawn into a 30 x 40 grid, then each drawn pixel's
    # depth turned back into a point, which must lie on the floor.
    a = np.radians(60)
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    pose[:3, 3] = [0, -0.5, 1.5]
    k = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
    depth = S.render([_floor_plane()], pose, k, (640, 480), (30, 40))
    drawn = np.isfinite(depth)
    assert drawn.sum() > 100
    points = SC.laser_points(np.where(drawn, depth, 0.0), k, (640, 480), pose)[drawn]
    assert np.abs(points[:, 2]).max() < 1e-9
    assert (np.abs(points[:, :2]) <= 1.0 + 1e-9).all()


def _box(label, centre, half):
    return {"label": label, "centre": np.array(centre, float), "axes": np.eye(3), "half": np.array(half, float)}


def test_structural_kinds_take_door_frames_first_and_leave_off_structure_points_out():
    wall = _box("wall", [0, 0, 1.25], [2.0, 0.05, 1.25])
    door = _box("door frame", [0.5, 0, 1.0], [0.5, 0.1, 1.0])
    floor = _box("floor", [0, 1, 0], [2.0, 1.0, 0.0])
    picture = _box("picture", [-1.5, 0.06, 1.5], [0.3, 0.01, 0.2])  # set aside as lying flat
    points = np.array([[0.5, 0.0, 1.0],    # in the door frame, which stands in the wall's box
                       [-1.0, 0.0, 1.0],   # in the wall
                       [0.0, 1.0, 0.03],   # on the floor, within 5 cm of its level
                       [-1.5, 0.08, 1.5],  # on the picture lying flat on the wall: the wall's box takes it first
                       [0.0, 1.0, 0.5]])   # half a metre over the floor: off the structure
    kind = SC.structure_kind(points, [wall, door, floor, picture])
    assert [SC.KINDS[k] if k >= 0 else None for k in kind] == ["door frame", "wall", "floor", "wall", None]
