"""The oracles (`references/oracles.py`) on toy cases whose answers are known by hand."""

import json
from pathlib import Path

import numpy as np
import pytest

from aomma.data.arkitscenes import HELD_OUT_FOLD
from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.references import oracles as O


def box(centre, half, yaw_deg=0.0):
    """A box as `judges.instancecheck.boxes` gives them: centre, axes as rows, half sizes."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return {"label": "", "centre": np.array(centre, float), "axes": np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]),
            "half": np.array(half, float)}


def test_points_take_the_smallest_box_holding_them_and_none_on_structure():
    shelf = box([0, 0, 1], [0.5, 0.5, 0.5])
    vase = box([0, 0, 1.2], [0.1, 0.1, 0.1])
    wall = box([3, 0, 1], [0.05, 2, 1])
    truth = O.Truth([shelf, vase], [wall])
    points = np.array([[0, 0, 1.2],    # in both: the vase, the smaller
                       [0.4, 0, 0.8],  # the shelf alone
                       [0.53, 0, 1],   # past the shelf, within its 5 cm grown edge: the shelf
                       [1.5, 0, 1],    # in no box
                       [2.97, 0, 1]])  # on the wall's structure (and in no object)
    assert O.label_points(points, truth).tolist() == [1, 0, 0, -1, -1]


def test_a_cell_its_own_box_holds_is_not_taken_by_a_small_box_grown_over_it():
    table = box([0, 0, 0.4], [0.6, 0.4, 0.4])
    cup = box([0, 0, 0.85], [0.05, 0.05, 0.05])
    truth = O.Truth([table, cup], [])
    points = np.array([[0.08, 0, 0.79],   # the table's top, 3 cm beside the cup: within the cup's grown box, the table's
                       [0.06, 0, 0.85],   # 1 cm off the cup's side, in no other box: the cup's scatter
                       [0, 0, 0.93],      # 3 cm above the cup, in no box that near: the cup's grown box takes it
                       [0, 0, 0.85]])     # in the cup
    assert O.label_points(points, truth).tolist() == [0, 1, 1, 1]


def test_a_point_in_an_object_but_on_structure_is_the_rooms():
    shelf = box([0, 0, 1], [0.5, 0.5, 0.5])
    wall = box([0.6, 0, 1], [0.05, 2, 1])
    assert O.label_points(np.array([[0.5, 0, 1]]), O.Truth([shelf], [wall])).tolist() == [-1]


def test_an_instance_is_an_objects_when_it_holds_half_its_cells():
    assert O.holder(np.array([2, 2, 2, -1, -1, 5])) == 2
    assert O.holder(np.array([2, 2, -1, -1, -1, 5])) == -1
    assert O.holder(np.array([-1, -1])) == -1
    assert O.holder(np.array([], int)) == -1


def test_an_instance_is_the_rooms_only_when_most_of_it_is_on_structure():
    shelf = box([0, 0, 1], [0.5, 0.5, 0.5])
    wall = box([3, 0, 1], [0.05, 2, 1])
    truth = O.Truth([shelf], [wall])
    on_wall = np.array([[3, 0, 1], [3, 0.5, 1], [0, 0, 1]])
    spanning_none = np.array([[1.5, 0, 1], [1.6, 0, 1], [3, 0, 1]])  # mostly in no box: a thing CA-1M left unboxed
    assert O.is_room(on_wall, truth)
    assert not O.is_room(spanning_none, truth)
    assert not O.is_room(np.zeros((0, 3)), truth)


def test_a_thin_object_against_a_wall_is_not_the_room():
    wall = box([0, 0, 1], [0.05, 2, 1])
    panel = box([0.1, 0, 1], [0.05, 0.5, 0.9])  # 10 cm deep, its back on the wall's face
    cells = np.array([[0.08, 0, 1], [0.09, 0.2, 1.2], [0.1, -0.2, 0.8]])  # within 5 cm of the wall, all in the panel
    assert not O.is_room(cells, O.Truth([panel], [wall]))


def test_true_box_is_upright_with_its_bottom_centre_and_turn():
    b = O.true_box(7, 120, box([1, 2, 0.5], [0.3, 0.2, 0.5], yaw_deg=30))
    assert b.instance == 7 and b.cells == 120
    assert b.size == pytest.approx([0.6, 0.4, 1.0])
    assert b.translate == pytest.approx([1, 2, 0])
    assert b.yaw_deg == pytest.approx(30)


def test_relabel_numbers_objects_and_drops_small_ones():
    labels, objects = O.relabel(np.array([4, 4, 4, 9, -1, 2, 2, 2]), min_cells=3)
    assert objects == [2, 4]
    assert labels.tolist() == [1, 1, 1, -1, -1, 0, 0, 0]


class _Frame:
    """A 10 x 10 frame looking straight down from the run's origin at a floor 1 m below (constant depth 1 m)."""

    name = "f"
    intrinsics = {"fx": 10.0, "fy": 10.0, "cx": 5.0, "cy": 5.0, "width": 10, "height": 10}
    # The run's camera pose is inv(VENUE_RUN_TO_SCAN) @ camera_to_world, so this pose is the identity in the run:
    # camera axes x right, y up, looking down -z, which is down in the run's +z-up world.
    camera_to_world = VENUE_RUN_TO_SCAN

    def upsampled_depth(self, size):
        cols, rows = size
        depth = np.ones((rows, cols))
        depth[0, 0] = np.nan  # an unsure pixel takes no label
        return depth


def test_frame_masks_label_each_objects_pixels_through_the_frames_depth():
    # A pixel (u, v) lands at x = (u + 0.5 - 5) / 10, y = -(v + 0.5 - 5) / 10 on the floor at z = -1. The box's half
    # 0.15 grown by 5 cm holds |x|, |y| <= 0.2: u and v from 3 to 6, a 4 x 4 square.
    truth = O.Truth([box([0, 0, -1], [0.15, 0.15, 0.05])], [])
    made = O.frame_masks(_Frame(), (10, 10), truth)
    assert made.masks.shape == (1, 10, 10)
    expected = np.zeros((10, 10), bool)
    expected[3:7, 3:7] = True
    assert (made.masks[0] == expected).all()
    x, y = made.points[0]
    assert 3 <= x <= 7 and 3 <= y <= 7


def test_frame_masks_with_no_object_in_view_are_empty():
    made = O.frame_masks(_Frame(), (10, 10), O.Truth([box([5, 5, 5], [0.1, 0.1, 0.1])], []))
    assert made.masks.shape == (0, 10, 10) and made.points.shape == (0, 2)


def test_a_held_out_run_is_refused(tmp_path: Path):
    run = tmp_path / HELD_OUT_FOLD / "20261219-000000-arkitscenes-1-walk"
    run.mkdir(parents=True)
    with pytest.raises(SystemExit, match="held-out"):
        O.make(run, "box")


def test_an_unknown_rung_or_an_unbuilt_run_is_refused(tmp_path: Path):
    with pytest.raises(SystemExit, match="not a rung"):
        O.make(tmp_path, "fuse")
    with pytest.raises(SystemExit, match="not built"):
        O.make(tmp_path, "shell")


def test_every_rung_says_what_it_removes():
    assert set(O._AFTER) == set(O.RUNGS)
    assert "shape.json" in O._AFTER["instances"] and "instances.json" in O._AFTER["shell"]
    assert O._AFTER["box"] == ["twin.usda", "twin.json"]
    assert O._AFTER["before-box"] == ["shape.json", "twin.usda", "twin.json"]  # the box fit makes them again
    assert O._AFTER["rebox"] == ["shape.json", "twin.usda", "twin.json"]


def test_bucketed_labels_match_testing_every_point_against_every_box():
    from aomma.judges.instancecheck import GROW_M
    from aomma.scoring.objectkey import off_structure

    rng = np.random.default_rng(0)
    objects = [box(rng.uniform(-2, 2, 3), rng.uniform(0.05, 0.8, 3), rng.uniform(0, 90)) for _ in range(12)]
    structure = [box([2.5, 0, 0], [0.05, 3, 3]), box([0, 0, -2.5], [3, 3, 0.05], 10)]
    points = rng.uniform(-3, 3, (20000, 3))
    truth = O.Truth(objects, structure)
    expected = np.full(len(points), -1)
    for reach in (O.SCATTER_M, GROW_M):
        free, found, best = expected < 0, np.full(len(points), -1), np.full(len(points), np.inf)
        for n, b in enumerate(objects):
            volume = float(np.prod(2 * b["half"]))
            local = np.abs((points - b["centre"]) @ b["axes"].T)
            take = free & (local <= b["half"] + reach).all(1) & (volume < best)
            found[take], best[take] = n, volume
        expected[free] = found[free]
    expected[~off_structure(points, structure)] = -1
    assert (O.label_points(points, truth) == expected).all()
    assert (expected >= 0).sum() > 500  # the case tests something (878 labelled)


def test_a_copy_keeps_the_runs_files_but_not_its_stage_times(tmp_path: Path):
    run = tmp_path / "20261219-095545-arkitscenes-47115161-walk"
    run.mkdir()
    (run / "twin.usda").write_text("#usda 1.0\n")
    (run / "stage_times.jsonl").write_text('{"stage": "fuse"}\n')
    copy = O.copy_run(run, "box")
    assert copy.name.endswith("-arkitscenes-47115161-walk-oracle-box")
    assert (copy / "twin.usda").exists() and not (copy / "stage_times.jsonl").exists()
    assert (run / "stage_times.jsonl").exists()


def test_rebox_keeps_the_runs_own_instances_and_meanings(tmp_path: Path, monkeypatch):
    run = tmp_path / "20261219-095545-arkitscenes-47115161-walk"
    run.mkdir()
    for name, text in (("twin.usda", "#usda 1.0\n"), ("twin.json", "{}"), ("shape.json", "{}"),
                       ("instances.json", '{"own": 1}'), ("meaning.json", '{"own": 1}')):
        (run / name).write_text(text)
    monkeypatch.setattr(O, "truth_for", lambda run_dir: O.Truth([], []))
    copy, made = O.make(run, "rebox")
    assert copy.name.endswith("-oracle-rebox")
    assert not any((copy / n).exists() for n in ("shape.json", "twin.usda", "twin.json"))
    assert (copy / "instances.json").read_text() == '{"own": 1}' and (copy / "meaning.json").exists()
    assert json.loads((copy / O.ORACLE_FILE).read_text())["rung"] == "rebox"


def test_before_instances_keeps_the_cells_shell_and_masks_and_removes_the_instances_on(tmp_path: Path, monkeypatch):
    run = tmp_path / "20261219-095545-arkitscenes-47115161-walk"
    (run / "frames" / "f1").mkdir(parents=True)
    for name in ("twin.usda", "twin.json", "shape.json", "instances.json", "instance_cells.npy", "meaning.json",
                 "fused_points.npy", "shell.json", "frames/f1/sam.npz"):
        (run / name).write_text("x")
    monkeypatch.setattr(O, "truth_for", lambda run_dir: O.Truth([], []))
    copy, _ = O.make(run, "before-instances")
    assert copy.name.endswith("-oracle-before-instances")
    gone = ("twin.usda", "twin.json", "shape.json", "instances.json", "instance_cells.npy", "meaning.json")
    assert not any((copy / n).exists() for n in gone)
    assert all((copy / n).exists() for n in ("fused_points.npy", "shell.json", "frames/f1/sam.npz"))


def test_the_meaning_rule_is_written_only_on_an_oracle_copy_with_instances(tmp_path: Path):
    with pytest.raises(SystemExit, match="not an oracle copy"):
        O.write_meanings(tmp_path)
    (tmp_path / O.ORACLE_FILE).write_text("{}")
    with pytest.raises(SystemExit, match="no instances yet"):
        O.write_meanings(tmp_path)


def test_the_meaning_rule_in_place_calls_room_what_lies_on_the_structure(tmp_path: Path, monkeypatch):
    from aomma.stages import instances as I
    from aomma.stages import meaning as M
    from aomma.stages.fuse import Fused

    points = np.r_[np.zeros((60, 3)), np.ones((60, 3))]
    cells = np.r_[np.zeros(60, np.int32), np.ones(60, np.int32)]
    record = I.Instances("run (+z up, metres)", 120, 120, 0, 2,
                         [I.Instance(n, None, 60, [n] * 3, [n] * 3, [n] * 3, []) for n in (0, 1)], "none")
    record.write(tmp_path)
    (tmp_path / O.ORACLE_FILE).write_text('{"rung": "before-instances"}')
    monkeypatch.setattr(O, "truth_for", lambda run_dir: O.Truth([], []))
    monkeypatch.setattr(O, "_cells", lambda run_dir: (Fused(points, points, np.ones(120)), cells))
    monkeypatch.setattr(O, "is_room", lambda pts, truth: bool(pts[0, 0] == 0))  # instance 0 lies on the structure
    made = O.write_meanings(tmp_path)
    kinds = [m.kind for m in M.Meanings.read(tmp_path).meanings]
    assert made == {"instances": 2, "room": 1} and kinds == ["room", "other"]
    assert json.loads((tmp_path / O.ORACLE_FILE).read_text())["meanings"] == made


def test_before_shell_keeps_the_cells_and_masks_and_needs_no_truth(tmp_path: Path, monkeypatch):
    run = tmp_path / "20261220-120000-Scan-OfficeA-1797267683-walk"  # one of our scans: no CA-1M, no laser
    (run / "frames" / "f1").mkdir(parents=True)
    for name in ("twin.usda", "twin.json", "shape.json", "instances.json", "instance_cells.npy", "meaning.json",
                 "fused_points.npy", "shell.json", "shell.usda", "frames/f1/sam.npz"):
        (run / name).write_text("x")
    monkeypatch.setattr(O, "truth_for", lambda run_dir: pytest.fail("before-shell replaces nothing with truth"))
    copy, made = O.make(run, "before-shell")
    assert copy.name.endswith("-oracle-before-shell") and made["kept"] == "the run's own fused cells and frames' masks"
    gone = ("twin.usda", "twin.json", "shape.json", "instances.json", "instance_cells.npy", "meaning.json",
            "shell.json", "shell.usda")
    assert not any((copy / n).exists() for n in gone)
    assert all((copy / n).exists() for n in ("fused_points.npy", "frames/f1/sam.npz"))


def test_before_instances_keeps_cells_shell_and_masks_drops_held_pixels_and_needs_no_truth(tmp_path: Path, monkeypatch):
    run = tmp_path / "20261220-120000-Scan-OfficeA-1797267683-walk"  # one of our scans: no CA-1M, no laser
    for f in ("f1", "f2"):
        (run / "frames" / f).mkdir(parents=True)
    for name in ("twin.usda", "twin.json", "shape.json", "instances.json", "instance_cells.npy", "meaning.json",
                 "fused_points.npy", "shell.json", "frames/f1/sam.npz", "frames/f1/held.npz", "frames/f2/held.npz"):
        (run / name).write_text("x")
    monkeypatch.setattr(O, "truth_for", lambda run_dir: pytest.fail("before-instances replaces nothing with truth"))
    copy, _ = O.make(run, "before-instances")
    gone = ("twin.usda", "shape.json", "instances.json", "instance_cells.npy", "meaning.json", "frames/f1/held.npz",
            "frames/f2/held.npz")
    assert not any((copy / n).exists() for n in gone)
    assert all((copy / n).exists() for n in ("fused_points.npy", "shell.json", "frames/f1/sam.npz"))


def test_no_meanings_call_every_instance_a_thing_without_any_truth(tmp_path: Path, monkeypatch):
    from aomma.stages import instances as I
    from aomma.stages import meaning as M

    record = I.Instances("run (+z up, metres)", 120, 120, 0, 2,
                         [I.Instance(n, None, 60, [n] * 3, [n] * 3, [n] * 3, []) for n in (0, 1)], "sam")
    record.write(tmp_path)
    (tmp_path / O.ORACLE_FILE).write_text('{"rung": "before-shell"}')
    monkeypatch.setattr(O, "truth_for", lambda run_dir: pytest.fail("no meanings need no truth"))
    made = O.write_meanings(tmp_path, none=True)
    meanings = M.Meanings.read(tmp_path).meanings
    assert [m.kind for m in meanings] == ["other", "other"] and made["room"] == 0 and made["instances"] == 2
    assert json.loads((tmp_path / O.ORACLE_FILE).read_text())["meanings"] == made


def test_a_venue_without_truth_gets_no_meanings_only_when_asked(tmp_path: Path, monkeypatch):
    from aomma.stages import instances as I
    from aomma.stages import meaning as M

    record = I.Instances("run (+z up, metres)", 120, 120, 0, 2,
                         [I.Instance(n, None, 60, [n] * 3, [n] * 3, [n] * 3, []) for n in (0, 1)], "sam")
    record.write(tmp_path)
    (tmp_path / O.ORACLE_FILE).write_text('{"rung": "before-instances"}')
    monkeypatch.setattr(O, "truth_for", lambda run_dir: None)
    with pytest.raises(SystemExit, match="no CA-1M boxes"):
        O.write_meanings(tmp_path)
    made = O.write_meanings(tmp_path, none_without_truth=True)
    assert [m.kind for m in M.Meanings.read(tmp_path).meanings] == ["other", "other"]
    assert made["room"] == 0 and "no usable CA-1M boxes" in made["rule"]


def test_mix_large_gives_large_objects_their_cells_and_keeps_the_rest():
    # Cells 0-5 are a large object (3) that the run cut into instances 7 and 8; cells 6-8 a vase (object 5) the run
    # holds in instance 8 with two of the sofa's cells; cells 9-10 the run's instance 2, in no object.
    today = np.array([7, 7, 7, 8, 8, 8, 8, 8, 8, 2, 2])
    object_of = np.array([3, 3, 3, 3, 3, 3, 5, 5, 5, -1, -1])
    labels, objects, made = O.mix_large(today, object_of, large={3}, min_cells=2)
    assert objects == [3, -1, -1]  # the large object first, then the run's instances left, in their order
    assert labels.tolist() == [0, 0, 0, 0, 0, 0, 2, 2, 2, 1, 1]
    assert (made["absorbed_whole"], made["kept"], made["cut_under_floor"]) == (1, 2, 0)
    # Absorbing what large objects held: instance 8 has half its cells in the sofa, so its vase cells go too.
    labels, objects, made = O.mix_large(today, object_of, large={3}, min_cells=2, absorb_held=True)
    assert objects == [3, -1] and labels.tolist() == [0] * 6 + [-1] * 3 + [1, 1]
    assert (made["absorbed_whole"], made["absorbed_held"], made["cells_left_in_none"]) == (1, 1, 3)
    # With a floor of 4, the vase's three cells left of instance 8 are no instance, and so are instance 2's two.
    labels, objects, made = O.mix_large(today, object_of, large={3}, min_cells=4)
    assert objects == [3] and labels.tolist() == [0] * 6 + [-1] * 5
    assert made["cut_under_floor"] == 2


def test_mix_large_leaves_a_large_object_with_too_few_cells_to_the_run():
    today = np.array([4, 4, 4])
    labels, objects, _ = O.mix_large(today, np.array([1, -1, -1]), large={1}, min_cells=2)
    assert objects == [-1] and labels.tolist() == [0, 0, 0]
