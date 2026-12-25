import numpy as np
import pytest

from aomma.judges import shapecheck as SC
from aomma.stages import fusedshell as S
from aomma.stages import shape as SH


def box_surface(size, centre_xy, yaw_deg, bottom, step=0.02, top=True, sides=(0, 1, 2, 3)):
    """Cells on a box's upright sides (those in `sides`: -x, +x, -y, +y) and its top, with their outward normals."""
    sx, sy, sz = size
    pts, nrm = [], []
    zs = np.arange(0, sz + 1e-9, step)
    for side, (n, along, at) in enumerate([((-1, 0), sy, -sx / 2), ((1, 0), sy, sx / 2), ((0, -1), sx, -sy / 2),
                                           ((0, 1), sx, sy / 2)]):
        if side not in sides:
            continue
        for a in np.arange(-along / 2, along / 2 + 1e-9, step):
            for z in zs:
                p = (at, a) if n[1] == 0 else (a, at)
                pts.append((*p, z))
                nrm.append((*n, 0))
    if top:
        for x in np.arange(-sx / 2, sx / 2 + 1e-9, step):
            for y in np.arange(-sy / 2, sy / 2 + 1e-9, step):
                pts.append((x, y, sz))
                nrm.append((0, 0, 1))
    pts, nrm = np.array(pts, float), np.array(nrm, float)
    r = SH.axes(yaw_deg)
    pts[:, :2] = pts[:, :2] @ r + centre_xy
    nrm[:, :2] = nrm[:, :2] @ r
    pts[:, 2] += bottom
    return pts, nrm


def test_a_box_s_cells_give_back_its_heading_centre_and_size():
    pts, nrm = box_surface((1.2, 0.6, 0.8), (2.0, -1.0), 20.0, 0.0)
    box = SH.fit(0, pts, nrm)
    assert box.heading == "faces" and box.square > 0.9
    assert SH.fold_deg(box.yaw_deg - 20.0) == pytest.approx(0, abs=0.5)
    size = sorted(box.size[:2])
    assert size == pytest.approx([0.6, 1.2], abs=0.05) and box.size[2] == pytest.approx(0.8, abs=0.05)
    assert box.translate[:2] == pytest.approx([2.0, -1.0], abs=0.02)


def test_round_cells_take_the_smallest_footprint():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 2000)
    pts = np.c_[0.4 * np.cos(theta), 0.4 * np.sin(theta), rng.uniform(0, 0.7, 2000)]
    box = SH.fit(0, pts, np.c_[np.cos(theta), np.sin(theta), np.zeros(2000)])
    assert box.heading == "footprint" and box.square < SH.SQUARE_SHARE


def test_a_box_hovering_near_the_floor_is_stood_on_it_and_one_far_above_is_not():
    near = SH.Box(0, 100, [1, 1, 0.5], [0, 0, 0.06], 0.0, "faces", 1.0)
    stood = SH.stand(near, np.zeros((0, 3)), np.zeros((0, 3)), floor_z=0.0)
    assert stood.stood == "floor" and stood.translate[2] == 0.0 and stood.size[2] == pytest.approx(0.56)
    assert stood.moved_m == pytest.approx(-0.06)
    far = SH.Box(0, 100, [1, 1, 0.5], [0, 0, 0.3], 0.0, "faces", 1.0)
    assert SH.stand(far, np.zeros((0, 3)), np.zeros((0, 3)), floor_z=0.0).stood == "own"


def test_a_box_over_another_thing_stands_on_its_top_not_the_floor():
    table, table_n = box_surface((1.0, 1.0, 0.7), (0, 0), 0.0, 0.0, sides=())
    lamp = SH.Box(1, 100, [0.2, 0.2, 0.4], [0.1, 0.1, 0.75], 0.0, "faces", 1.0)
    stood = SH.stand(lamp, table, table_n, floor_z=0.0)
    assert stood.stood == "level" and stood.translate[2] == pytest.approx(0.7, abs=0.01)


def wall_at_y(y: float, facing: float, length: float = 4.0) -> S.Plane:
    """A wall along x at `y`, its face toward +y (`facing` 1) or -y (-1), 2.4 m high."""
    mask = np.ones((int(length / S.CELL_M), int(2.4 / S.CELL_M)), bool)
    return S.Plane("wall", np.array([-length / 2, y, 0.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]),
                   np.array([0, facing, 0.0]), mask)


def test_a_box_near_a_wall_is_turned_square_to_it_and_its_back_put_on_the_face():
    # A cabinet 0.6 deep whose front only was measured, 8 cm off a wall at y = 0, turned 4 deg.
    pts, nrm = box_surface((1.0, 0.5, 0.9), (0.0, 0.33), 4.0, 0.0, sides=(0, 1, 3))
    box = SH.fit(0, pts, nrm)
    backed = SH.back_to_wall(box, pts, [wall_at_y(0.0, 1.0)])
    assert backed.heading == "wall" and SH.fold_deg(backed.yaw_deg) == pytest.approx(0, abs=1e-6)
    assert backed.corners()[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    assert backed.backed_m > 0.05


def test_a_box_far_from_any_wall_or_turned_well_off_it_is_left():
    pts, nrm = box_surface((1.0, 0.5, 0.9), (0.0, 1.0), 0.0, 0.0)
    box = SH.fit(0, pts, nrm)
    assert SH.back_to_wall(box, pts, [wall_at_y(0.0, 1.0)]) == box
    pts, nrm = box_surface((1.0, 0.5, 0.9), (0.0, 0.4), 25.0, 0.0)
    box = SH.fit(0, pts, nrm)
    assert SH.back_to_wall(box, pts, [wall_at_y(0.0, 1.0)]) == box


def test_shapes_round_trip(tmp_path):
    shapes = SH.Shapes("run", [SH.Box(3, 120, [1, 2, 3], [0.5, 0.5, 0], 12.5, "faces", 0.8, "floor", -0.04, 0.02)])
    shapes.write(tmp_path)
    assert SH.Shapes.read(tmp_path) == shapes


def test_overlap_of_upright_boxes():
    a = SH.footprint((0, 0), (2, 2), 0.0)
    assert SC.overlap(a, 0, 1, a, 0, 1) == pytest.approx(1.0)
    # Shifted by half its width: a third of the union.
    assert SC.overlap(a, 0, 1, SH.footprint((1, 0), (2, 2), 0.0), 0, 1) == pytest.approx(1 / 3)
    # Half its height overlapping.
    assert SC.overlap(a, 0, 1, a, 0.5, 1.5) == pytest.approx(1 / 3)
    # The same square turned 45 deg: they share a regular octagon of area 8 (sqrt 2 - 1).
    turned = SH.footprint((0, 0), (2, 2), 45.0)
    octagon = 8 * (np.sqrt(2) - 1)
    assert SC.overlap(a, 0, 1, turned, 0, 1) == pytest.approx(octagon / (8 - octagon))
    assert SC.overlap(a, 0, 1, SH.footprint((5, 0), (2, 2), 0.0), 0, 1) == 0.0


def test_a_box_turned_a_quarter_with_its_sides_swapped_is_the_same_box():
    truth = SC.upright({"centre": np.array([1.0, 2.0, 0.5]), "axes": np.eye(3), "half": np.array([1.0, 0.25, 0.5])})
    assert truth["yaw_deg"] == 0.0 and truth["bottom"] == 0.0 and truth["top"] == 1.0
    box = SH.Box(0, 100, [0.5, 2.0, 1.0], [1.0, 2.0, 0.0], 90.0, "faces", 1.0)
    found = SC.compare(box, truth)
    assert found["iou"] == pytest.approx(1.0) and found["heading_deg"] == 0.0
    assert found["size_m"] == pytest.approx([0, 0, 0], abs=1e-9) and found["centre_plan_m"] == 0.0


def test_the_twin_leaves_out_what_was_called_part_of_the_room(tmp_path):
    from pxr import Usd, UsdGeom

    from aomma.stages import twin as T

    boxes = [SH.Box(n, 100, [1, 0.5, 0.8], [n * 2.0, 0, 0], 30.0, "faces", 1.0) for n in range(3)]
    floor = S.Plane("floor", np.array([-1.0, -1, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                    np.array([0, 0, 1.0]), np.ones((4, 4), bool))
    record = T.build([floor, wall_at_y(2.0, -1.0)], boxes, {0: "chair", 1: "room", 2: None}, tmp_path / T.TWIN_USD)
    assert record.boxed == [0, 2] and record.left_out == {"called part of the room": [1]}
    assert record.planes == {"floor": 1, "wall": 1}
    record.write(tmp_path)
    assert T.Twin.read(tmp_path) == record
    stage = Usd.Stage.Open(str(tmp_path / T.TWIN_USD))
    names = {p.GetName() for p in stage.GetPseudoRoot().GetChildren()}
    assert {"floor_1", "wall_1", "box_0", "box_2", "Camera"} == names
    corners = np.array(UsdGeom.Mesh(stage.GetPrimAtPath("/box_2/Geom")).GetPointsAttr().Get())
    assert corners.min(0) == pytest.approx([4 - 0.5 * np.cos(np.radians(30)) - 0.25 * np.sin(np.radians(30)),
                                            -(0.5 * np.sin(np.radians(30)) + 0.25 * np.cos(np.radians(30))), 0])
    assert corners[:, 2].max() == pytest.approx(0.8)


def test_a_twin_box_s_faces_all_point_out():
    from aomma.stages import twin as T

    box = SH.Box(0, 100, [1, 0.5, 0.8], [1.0, 2.0, 0.3], 70.0, "faces", 1.0)
    points, faces = T.box_mesh(box)
    middle = points.mean(0)
    for quad in np.array(faces).reshape(6, 4):
        a, b, c = points[quad[:3]]
        normal = np.cross(b - a, c - b)
        assert normal @ (points[quad].mean(0) - middle) > 0


def turned_wall(yaw_deg: float, length: float = 4.0) -> S.Plane:
    """A wall whose face points along `yaw_deg` (degrees from +x, in plan)."""
    n = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg)), 0.0])
    u = np.array([-n[1], n[0], 0.0])
    mask = np.ones((int(length / S.CELL_M), int(2.4 / S.CELL_M)), bool)
    return S.Plane("wall", np.zeros(3), u, np.array([0, 0, 1.0]), n, mask)


def test_the_room_grid_is_the_walls_direction_on_a_quarter_turn():
    # Four walls of a room turned 30 deg, facing every way: one heading, 30.
    assert SH.room_grid([turned_wall(30 + 90 * k) for k in range(4)]) == pytest.approx(30, abs=1e-6)
    # Walls at 89 and 1 deg are 2 deg apart on the quarter turn: the grid is 0, not their plain mean 45.
    assert SH.fold_deg(SH.room_grid([turned_wall(89), turned_wall(1)])) == pytest.approx(0, abs=1e-6)
    assert SH.room_grid([]) == 0.0


def test_the_simplest_box_holds_every_cell_on_the_room_grid():
    pts, nrm = box_surface((1.0, 0.5, 0.9), (2.0, 1.0), 30.0, 0.1)
    box = SH.simplest(4, pts, 30.0)
    assert box.size == pytest.approx([1.0, 0.5, 0.9], abs=1e-6)
    assert box.translate == pytest.approx([2.0, 1.0, 0.1], abs=1e-6)
    assert (box.instance, box.heading, box.stood, box.backed_m) == (4, "grid", "own", 0.0)
    # At another heading it is larger, still holding every cell.
    turned = SH.simplest(4, pts, 0.0)
    assert turned.size[0] * turned.size[1] > 0.5


def test_the_switch_boxes_every_instance_the_simplest_way(monkeypatch):
    pts, nrm = box_surface((1.0, 0.6, 0.9), (0.0, 0.4), 4.0, 0.05, sides=(0, 1, 3))
    labels = np.zeros(len(pts), np.int32)
    monkeypatch.setattr(SH, "SIMPLEST_BOX", True)
    monkeypatch.setattr(SH, "BOX_CUT", False)
    [box] = SH.build(pts, nrm, labels, [wall_at_y(0.0, 1.0)]).boxes
    assert box.heading == "grid" and box.backed_m == 0.0 and box.stood == "own"
    assert box.translate[2] == pytest.approx(0.05)


def test_the_simplest_box_is_the_default_and_the_switch_off_builds_the_fit(monkeypatch):
    pts, nrm = box_surface((1.0, 0.6, 0.9), (0.0, 0.4), 4.0, 0.05, sides=(0, 1, 3))
    labels = np.zeros(len(pts), np.int32)
    assert SH.SIMPLEST_BOX
    monkeypatch.setattr(SH, "SIMPLEST_BOX", False)
    [box] = SH.build(pts, nrm, labels, [wall_at_y(0.0, 1.0)]).boxes
    assert box.heading != "grid"


def test_with_no_step_on_the_stepped_box_is_the_simplest(monkeypatch):
    pts, nrm = box_surface((1.0, 0.6, 0.9), (0.3, 0.4), 12.0, 0.05, sides=(0, 1, 3))
    labels = np.zeros(len(pts), np.int32)
    monkeypatch.setattr(SH, "BOX_CUT", False)
    [box] = SH.build(pts, nrm, labels, [wall_at_y(0.0, 1.0)]).boxes
    assert box == SH.simplest(0, pts, SH.room_grid([wall_at_y(0.0, 1.0)]))


def test_by_default_the_simplest_box_is_cut_at_the_percentiles():
    pts, nrm = box_surface((1.0, 0.6, 0.9), (0.3, 0.4), 12.0, 0.05, sides=(0, 1, 3))
    labels = np.zeros(len(pts), np.int32)
    assert SH.SIMPLEST_BOX and SH.BOX_CUT and not SH.BOX_LESS_SCATTER
    [box] = SH.build(pts, nrm, labels, [wall_at_y(0.0, 1.0)]).boxes
    grid = SH.room_grid([wall_at_y(0.0, 1.0)])
    assert box == SH.simplest(0, pts, grid, SH.extent)
    assert box.size[0] < SH.simplest(0, pts, grid).size[0]


def test_the_scatter_is_read_behind_the_faces_only():
    rng = np.random.default_rng(0)
    wall = wall_at_y(0.0, 1.0)
    # Cells on the wall's face scattered 1.5 cm, and a thing standing 3 cm in front of it, which must not count.
    on = np.c_[rng.uniform(-1.5, 1.5, 20000), rng.normal(0, 0.015, 20000), rng.uniform(0.1, 2.0, 20000)]
    thing = np.c_[rng.uniform(-0.5, 0.5, 5000), np.full(5000, 0.03), rng.uniform(0.1, 1.0, 5000)]
    assert SH.scatter(on, [wall]) == pytest.approx(0.015, abs=0.001)
    assert SH.scatter(np.r_[on, thing], [wall]) == pytest.approx(0.015, abs=0.003)
    assert SH.scatter(on + [0, 0, 10.0], [wall]) is None


def test_less_scatter_moves_the_plan_sides_and_top_in_and_keeps_the_bottom(monkeypatch):
    rng = np.random.default_rng(1)
    pts, nrm = box_surface((1.0, 0.6, 0.9), (0.0, 1.0), 0.0, 0.05)
    wall = wall_at_y(0.0, 1.0)
    face = np.c_[rng.uniform(-1.5, 1.5, 20000), rng.normal(0, 0.02, 20000), rng.uniform(0.1, 2.0, 20000)]
    points = np.r_[pts, face]
    normals = np.r_[nrm, np.tile([0, 1.0, 0], (len(face), 1))]
    labels = np.r_[np.zeros(len(pts), np.int32), np.full(len(face), -1, np.int32)]
    monkeypatch.setattr(SH, "BOX_LESS_SCATTER", True)
    monkeypatch.setattr(SH, "BOX_CUT", False)
    shapes = SH.build(points, normals, labels, [wall])
    s = shapes.scatter_m
    assert s == pytest.approx(0.02, abs=0.002)
    [box] = shapes.boxes
    assert box.size == pytest.approx([1.0 - 2 * s, 0.6 - 2 * s, 0.9 - s], abs=1e-6)
    assert box.translate[2] == pytest.approx(0.05)


def test_each_step_alone_on_the_simplest_box(monkeypatch):
    # A cabinet turned 4 deg on a grid of 0, its front and sides measured, 8 cm off a wall, 6 cm over the floor.
    pts, nrm = box_surface((1.0, 0.5, 0.9), (0.0, 0.33), 4.0, 0.06, sides=(0, 1, 3))
    floor = S.Plane("floor", np.array([-2.0, -2.0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                    np.array([0, 0, 1.0]), np.ones((80, 80), bool))
    planes = [wall_at_y(0.0, 1.0), floor]
    labels = np.zeros(len(pts), np.int32)
    monkeypatch.setattr(SH, "BOX_CUT", False)
    base = SH.build(pts, nrm, labels, planes).boxes[0]
    assert base.heading == "grid" and base.stood == "own" and base.backed_m == 0.0
    monkeypatch.setattr(SH, "BOX_FACES", True)
    faced = SH.build(pts, nrm, labels, planes).boxes[0]
    assert faced.heading == "faces" and SH.fold_deg(faced.yaw_deg - 4.0) == pytest.approx(0, abs=0.5)
    monkeypatch.setattr(SH, "BOX_FACES", False)
    monkeypatch.setattr(SH, "BOX_CUT", True)
    cut = SH.build(pts, nrm, labels, planes).boxes[0]
    assert cut.size[0] < base.size[0] and cut.heading == "grid"
    monkeypatch.setattr(SH, "BOX_CUT", False)
    monkeypatch.setattr(SH, "BOX_BACK", True)
    backed = SH.build(pts, nrm, labels, planes).boxes[0]
    assert backed.heading == "wall" and backed.backed_m > 0
    assert (SH.footprint(backed.translate[:2], backed.size[:2], backed.yaw_deg)[:, 1].min()
            == pytest.approx(0.0, abs=1e-6))
    monkeypatch.setattr(SH, "BOX_BACK", False)
    monkeypatch.setattr(SH, "BOX_STAND", True)
    stood = SH.build(pts, nrm, labels, planes).boxes[0]
    assert stood.stood == "floor" and stood.translate[2] == pytest.approx(0.0)
    assert stood.translate[2] + stood.size[2] == pytest.approx(base.translate[2] + base.size[2])
