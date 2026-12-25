"""Fusing given frames into the run's world, and the shell from fused cells, on toy rooms with known answers."""

from types import SimpleNamespace

import numpy as np
import pytest

from aomma.stages import fuse as F
from aomma.stages import fusedshell as S


def _surface(origin, u, v, normal, step=0.02):
    """Points every `step` over the rectangle origin + a*u + b*v, all facing `normal`."""
    origin, u, v = (np.asarray(x, float) for x in (origin, u, v))
    a, b = np.meshgrid(np.arange(0, np.linalg.norm(u), step), np.arange(0, np.linalg.norm(v), step), indexing="ij")
    points = origin + a.reshape(-1, 1) * u / np.linalg.norm(u) + b.reshape(-1, 1) * v / np.linalg.norm(v)
    return points, np.tile(np.asarray(normal, float), (len(points), 1))


def _room(width=4.0, depth=3.0, height=2.5):
    """A box room's floor, ceiling and four walls, each facing in, at +z up."""
    parts = [_surface([0, 0, 0], [width, 0, 0], [0, depth, 0], [0, 0, 1]),
             _surface([0, 0, height], [width, 0, 0], [0, depth, 0], [0, 0, -1]),
             _surface([0, 0, 0], [0, depth, 0], [0, 0, height], [1, 0, 0]),
             _surface([width, 0, 0], [0, depth, 0], [0, 0, height], [-1, 0, 0]),
             _surface([0, 0, 0], [width, 0, 0], [0, 0, height], [0, 1, 0]),
             _surface([0, depth, 0], [width, 0, 0], [0, 0, height], [0, -1, 0])]
    return F.fuse(parts)


def test_a_box_room_gives_its_floor_ceiling_and_four_walls_where_they_stand():
    planes, found = S.build(_room())
    assert found["floor"]["level"] == pytest.approx(0, abs=0.011) and found["ceiling"]["level"] == pytest.approx(2.5, abs=0.011)
    walls = [p for p in planes if p.kind == "wall"]
    assert len(walls) == 4 and found["walls"]["kept"] == 4
    faces = sorted((tuple(np.round(w.normal, 3)), round(float(w.origin @ w.normal), 2)) for w in walls)
    # Each wall faces into the room, its face where its points lie (offset = origin . normal).
    assert faces == [((-1.0, 0.0, 0.0), -4.0), ((0.0, -1.0, 0.0), -3.0), ((0.0, 1.0, 0.0), 0.0), ((1.0, 0.0, 0.0), 0.0)]


def test_nothing_is_built_where_nothing_was_measured():
    planes, _ = S.build(_room())
    [floor] = [p for p in planes if p.kind == "floor"]
    # A camera 1.2 m up looking straight down at the floor's middle sees it 1.2 m away; past the room's edge, nothing.
    down = np.eye(4)
    down[:3, 3] = [2, 1.5, 1.2]
    k = np.array([[10.0, 0, 10], [0, 10, 10], [0, 0, 1]])
    depth = S.render([floor], down, k, (20, 20), (20, 20))
    assert depth[10, 10] == pytest.approx(1.2)
    outside = np.eye(4)
    outside[:3, 3] = [9, 9, 1.2]
    assert np.isinf(S.render([floor], outside, k, (20, 20), (20, 20))).all()


def _wall_heights(planes):
    """Each wall's built cells' lowest and highest edge, in metres up."""
    out = []
    for w in (p for p in planes if p.kind == "wall"):
        rows = np.nonzero(w.mask.any(0))[0]
        out.append((w.origin[2] + rows.min() * S.CELL_M, w.origin[2] + (rows.max() + 1) * S.CELL_M))
    return out


def test_walls_are_built_in_their_band_unless_full_height_is_on(monkeypatch):
    # Off: built only from the band's points, 15 cm clear of the floor (0) and ceiling (2.5).
    monkeypatch.setattr(S, "WALLS_FULL_HEIGHT", False)
    for low, high in _wall_heights(S.build(_room())[0]):
        assert low >= 0.10 and high <= 2.40
    # On: fitted the same, built from the floor to the ceiling where the points lie.
    monkeypatch.setattr(S, "WALLS_FULL_HEIGHT", True)
    planes, found = S.build(_room())
    assert found["walls"]["kept"] == 4
    for low, high in _wall_heights(planes):
        assert low <= 0.05 and high >= 2.45


def test_a_full_height_wall_takes_no_points_past_its_length(monkeypatch):
    monkeypatch.setattr(S, "WALLS_FULL_HEIGHT", True)
    room = _room()
    # A strip on the x = 0 wall's line, 1 m past its end (the room is 3 m deep) and under the band's bottom edge, so
    # the fit never sees it: it is not the wall's.
    past, past_n = _surface([0, 4.0, 0], [0, 0.5, 0], [0, 0, 0.12], [1, 0, 0])
    planes, _ = S.build(F.fuse([(room.points, room.normals), (past, past_n)]))
    [wall] = [p for p in planes if p.kind == "wall" and np.allclose(p.normal, [1, 0, 0]) and abs(p.origin[0]) < 0.05]
    built = np.argwhere(wall.mask)
    centres = wall.origin + np.outer(built[:, 0] + 0.5, wall.u * S.CELL_M) + np.outer(built[:, 1] + 0.5, wall.v * S.CELL_M)
    assert centres[:, 2].min() < 0.05
    assert centres[:, 1].max() < 3.05 and centres[:, 1].min() > -0.05


def test_a_floor_with_much_measured_below_it_is_refused():
    room = _room()
    total = room.counts.sum()

    def below(count):  # sideways points 50 cm under the floor: a camera saw down past it, so it is no floor
        points = np.c_[np.linspace(0.5, 3.5, count), np.full(count, 1.5), np.full(count, -0.5)]
        return F.fuse([(room.points, room.normals), (points, np.tile([1.0, 0, 0], (count, 1)))])

    floor, info = S.level_plane("floor", below(int(0.02 * total)))
    assert floor is None and info["refused"] and info["level"] == pytest.approx(0, abs=0.011)
    floor, info = S.level_plane("floor", below(int(0.005 * total)))
    assert floor is not None and 0 < info["beyond_share"] < S.BELOW_SHARE


def test_the_simplest_shell_gives_a_box_room_the_same_walls(monkeypatch):
    monkeypatch.setattr(S, "SIMPLEST_SHELL", True)
    planes, found = S.build(_room())
    walls = [p for p in planes if p.kind == "wall"]
    assert len(walls) == 4 and found["walls"]["kept"] == 4
    faces = sorted((tuple(np.round(w.normal, 3)), round(float(w.origin @ w.normal), 2)) for w in walls)
    assert faces == [((-1.0, 0.0, 0.0), -4.0), ((0.0, -1.0, 0.0), -3.0), ((0.0, 1.0, 0.0), 0.0), ((1.0, 0.0, 0.0), 0.0)]


def _room_with_cabinet():
    """The box room with a cabinet's front 60 cm out from the wall at y = 0: 2 m wide, from 0.2 to 0.9 m up, facing
    into the room, the wall measured behind it."""
    room = _room()
    front = _surface([1, 0.6, 0.2], [2, 0, 0], [0, 0, 0.7], [0, 1, 0])
    return F.fuse([(room.points, room.normals), front])


def test_a_cabinet_front_is_no_wall_today_but_a_wall_in_the_simplest_shell(monkeypatch):
    today, found = S.build(_room_with_cabinet())
    assert sum(p.kind == "wall" for p in today) == 4
    assert found["walls"]["refused"]["seen through"] + found["walls"]["found"] - found["walls"]["kept"] >= 1
    monkeypatch.setattr(S, "SIMPLEST_SHELL", True)
    simplest, found = S.build(_room_with_cabinet())
    walls = [p for p in simplest if p.kind == "wall"]
    assert len(walls) == 5 and sum(found["walls"]["refused"].values()) == 0
    [front] = [w for w in walls if abs(float(w.origin @ w.normal) - 0.6) < 0.03]
    assert tuple(np.round(front.normal, 3)) == (0.0, 1.0, 0.0)


def test_the_simplest_shell_keeps_a_floor_with_much_measured_below_it(monkeypatch):
    room = _room()
    count = int(0.02 * room.counts.sum())
    points = np.c_[np.linspace(0.5, 3.5, count), np.full(count, 1.5), np.full(count, -0.5)]
    fused = F.fuse([(room.points, room.normals), (points, np.tile([1.0, 0, 0], (count, 1)))])
    monkeypatch.setattr(S, "SIMPLEST_SHELL", True)
    floor, info = S.level_plane("floor", fused)
    assert floor is not None and info["beyond_share"] > S.BELOW_SHARE and not info.get("refused")


def test_the_shell_file_reads_back_the_same_planes(tmp_path):
    planes, found = S.build(_room())
    S.write(planes, found, tmp_path)
    again = S.read(tmp_path)
    assert [p.kind for p in again] == [p.kind for p in planes]
    for a, b in zip(again, planes):
        assert np.allclose(a.origin, b.origin) and np.array_equal(a.mask, b.mask) and np.allclose(a.normal, b.normal)
    assert (tmp_path / S.SHELL_USD).exists()


def test_frames_fuse_in_the_run_world_turned_z_up():
    # A camera at the scan's origin looking down its -z at a wall 2 m away; in the run (+z up) the scan's -z is +y.
    frame = SimpleNamespace(name="f", kind="input", camera_to_world=np.eye(4), depth=np.full((12, 16), 2.0),
                            conf=np.full((12, 16), 2), intrinsics={"fx": 16.0, "fy": 16.0, "cx": 8.0, "cy": 6.0,
                                                                   "width": 16, "height": 12})
    fused = F.fuse_frames([frame])
    assert np.allclose(fused.points[:, 1], 2.0) and np.allclose(fused.normals, [0, -1, 0], atol=1e-6)
    assert fused.counts.sum() == 12 * 16
    frame.conf = np.zeros((12, 16), int)  # nothing sure: nothing fused
    with pytest.raises(ValueError):
        F.fuse_frames([frame])
