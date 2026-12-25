"""The twin's form check (`scoring.form`): a twin of shell planes and boxes is in form; skins, carved boxes, stray
prims and unaccounted instances are not; the verdict refuses an out-of-form arm; val's result names no venue."""

import json

import numpy as np
import pytest

from aomma.loop import acceptance
from aomma.scoring import form
from aomma.stages import fusedshell as S
from aomma.stages import shape as SH
from aomma.stages import twin as T

pytest.importorskip("pxr")


def _floor() -> S.Plane:
    mask = np.zeros((10, 8), bool)
    mask[1:9, 1:7] = True
    return S.Plane("floor", np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), mask)


def _boxes() -> list[SH.Box]:
    return [SH.Box(3, 40, [0.4, 0.6, 0.8], [0.5, 0.5, 0.0], 30.0, "faces", 0.9, "floor"),
            SH.Box(7, 10, [0.2, 0.2, 0.2], [1.5, 1.5, 0.4], 0.0, "footprint", 0.5)]


def _twin(tmp_path, boxes=None):
    path = tmp_path / T.TWIN_USD
    T.write_usd([_floor()], _boxes() if boxes is None else boxes, path)
    return path


def _add_mesh(path, name, points, counts, indices):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    UsdGeom.Xform.Define(stage, name)
    mesh = UsdGeom.Mesh.Define(stage, f"{name}/Geom")
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    stage.GetRootLayer().Save()


def test_shell_and_boxes_keep_the_form(tmp_path):
    got = form.check_stage(_twin(tmp_path), {3, 7}, {3: "boxed", 7: "boxed"})
    assert got.kept, got.broken
    assert (got.planes, got.boxes) == (1, 2)


def test_a_turned_or_tilted_cuboid_is_a_box():
    rng = np.random.default_rng(0)
    points, faces = T.box_mesh(_boxes()[0])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert form.cuboid(points @ q.T + 2.0, [4] * 6, faces) is None


def test_a_skin_under_a_box_name_is_out_of_form(tmp_path):
    # Cells of a curved surface drawn as squares, as a change drew unmasked instances: named like a box, not one.
    path = _twin(tmp_path)
    angles = np.linspace(0, np.pi / 2, 6)
    centres = np.c_[np.cos(angles), np.sin(angles), np.full(6, 1.0)]
    points = np.concatenate([c + 0.015 * np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]) for c in centres])
    _add_mesh(path, "/box_9", points, [4] * 6, list(range(24)))
    got = form.check_stage(path)
    assert not got.kept
    assert any("/box_9" in why for why in got.broken)


def test_carved_cubes_and_a_bent_box_are_out_of_form(tmp_path):
    path = _twin(tmp_path)
    one, faces = T.box_mesh(_boxes()[1])
    _add_mesh(path, "/box_11", np.r_[one, one + [0.3, 0, 0]], [4] * 12, faces + [i + 8 for i in faces])
    bent = one.copy()
    bent[6] += [0.05, 0, 0]
    _add_mesh(path, "/box_12", bent, [4] * 6, faces)
    got = form.check_stage(path)
    assert any(why.startswith("/box_11") for why in got.broken)
    assert any(why.startswith("/box_12") for why in got.broken)


def test_a_shell_plane_off_its_plane_and_a_stray_prim_are_out_of_form(tmp_path):
    path = _twin(tmp_path)
    _add_mesh(path, "/wall_5", [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0.2, 1]], [4], [0, 1, 2, 3])
    _add_mesh(path, "/skin", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [4], [0, 1, 2, 3])
    got = form.check_stage(path)
    assert any(why.startswith("/wall_5") for why in got.broken)
    assert any(why.startswith("/skin") for why in got.broken)


def test_every_instance_is_boxed_or_left_out_with_a_reason(tmp_path):
    path = _twin(tmp_path)
    assert form.check_stage(path, {3, 7, 8}, {3: "boxed", 7: "boxed", 8: "called part of the room"}).kept
    got = form.check_stage(path, {3, 7, 8}, {3: "boxed", 7: "boxed"})
    assert got.broken == ["instance 8: neither boxed nor left out with a reason"]
    assert not form.check_stage(path, {3}, {3: "boxed"}).kept  # box 7 names no instance of the run


def _run(tmp_path, name, boxes):
    run = tmp_path / "runs" / name
    run.mkdir(parents=True)
    T.write_usd([_floor()], boxes, run / T.TWIN_USD)
    T.Twin({"floor": 1}, [b.instance for b in boxes]).write(run)
    (run / "instances.json").write_text(json.dumps({"instances": [{"id": b.instance} for b in boxes]}))
    return name


def test_compare_names_dev_venues_and_counts_val_only(tmp_path):
    good = _run(tmp_path, "good", _boxes())
    bad = _run(tmp_path, "bad", _boxes())
    _add_mesh(tmp_path / "runs" / bad / T.TWIN_USD, "/skin", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [4], [0, 1, 2, 3])
    good, bad = tmp_path / "runs" / good, tmp_path / "runs" / bad
    dev = form.compare_runs({"v1": good, "v2": good}, {"v1": good, "v2": bad})["form"]
    assert dev["before"]["broken_count"] == 0 and dev["after"]["broken_count"] == 1
    assert list(dev["after"]["broken"]) == ["v2"]
    val = form.compare_runs({"v1": good}, {"v1": bad}, named=False)["form"]
    assert val["after"] == {"checked": 1, "broken_count": 1}


def test_the_verdict_refuses_an_arm_out_of_form():
    def comparison(broken: int) -> dict:
        return {"form": {"before": {"checked": 18, "broken_count": 0}, "after": {"checked": 18, "broken_count": broken}}}

    assert acceptance._form(comparison(0))[0].passed is True
    refused = acceptance._form(comparison(2))
    assert refused[0].passed is False and refused[0].gates
    assert acceptance._form({}) == []
    # Twins whose runs could not be read as scored leave the verdict undecided, never passed unchecked.
    unread = acceptance._form({"runs_unread": "not on this machine"})
    assert unread[0].passed is None and unread[0].gates



def test_an_upright_box_does_not_lean_and_a_turned_one_leans_by_its_turn():
    import numpy as np

    from aomma.scoring import form

    # A 1 m cube on the origin, then the same cube turned 3 degrees about the y axis: both are cuboids; the first
    # leans 0 degrees from +z, the second exactly 3 (worked by hand: its vertical edge is (sin 3, 0, cos 3)).
    x, y, z = np.eye(3)
    upright = np.array([0 * x, x, x + y, y, z, x + z, x + y + z, y + z])
    faces = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    c, s = np.cos(np.radians(3)), np.sin(np.radians(3))
    turned = upright @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    for corners in (upright, turned):
        assert form.cuboid(corners, [4] * 6, faces) is None
    assert form.leans(upright, faces) < 1e-6
    assert abs(form.leans(turned, faces) - 3.0) < 1e-6


def test_a_diagonal_standing_vertical_does_not_make_a_leaning_box_upright():
    import numpy as np

    from aomma.scoring import form

    # A 5 x 50 x 100 cm box (x, y, z) turned about y by atan(5/100): its x-z face diagonal from the first corner then
    # stands exactly vertical, while its edges lean 2.86 degrees (worked by hand: the tall edge is (sin t, 0, cos t)).
    sx, sy, sz = 0.05, 0.5, 1.0
    x, y, z = np.diag([sx, sy, sz])
    box = np.array([0 * x, x, x + y, y, z, x + z, x + y + z, y + z])
    t = np.arctan2(sx, sz)
    c, s = np.cos(t), np.sin(t)
    turned = box @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    faces = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    assert form.cuboid(turned, [4] * 6, faces) is None
    diagonal = turned[5] - turned[0]
    assert abs(diagonal[0]) < 1e-9 and abs(diagonal[1]) < 1e-9  # the diagonal is vertical
    assert abs(form.leans(turned, faces) - np.degrees(t)) < 1e-6
