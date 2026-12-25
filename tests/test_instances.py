"""The instance stage on hand-made cases: clusters, the lifting of a frame's segment, linking by label, the votes, and
the instance check's verdicts."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np

from aomma.data.capture import upsampled_depth
from aomma.judges import instancecheck as C
from aomma.stages import instances as I


def _blob(centre, n_side: int = 8) -> np.ndarray:
    """A flat square of cells on the 2 cm grid, `n_side` a side, starting at `centre`."""
    a, b = np.mgrid[0:n_side, 0:n_side]
    return np.c_[a.ravel() * 0.02, b.ravel() * 0.02, np.zeros(n_side * n_side)] + np.asarray(centre)


def test_clusters_split_by_gap_and_drop_small():
    points = np.r_[_blob((0, 0, 1)), _blob((1, 0, 1)), _blob((3, 0, 1), 3)]  # 64, 64, 9 cells
    label = I.clusters(points)
    assert set(label[:64]) == {0} and set(label[64:128]) == {1}
    assert set(label[128:]) == {-1}  # 9 cells, under MIN_CELLS


def _segment(frame: str, label: str, cells) -> tuple[I.Segment, frozenset]:
    return I.Segment(frame, 1, label, len(cells)), frozenset(cells)


def test_link_same_label_shared_cell_other_frame_and_through():
    lifted = [
        _segment("a", "chair", {1, 2}),
        _segment("b", "chair", {2, 3}),  # shares cell 2 with a: linked
        _segment("c", "chair", {3, 9}),  # shares 3 with b: linked through
        _segment("b", "table", {1, 5}),  # shares 1 with a, another label: apart
        _segment("a", "table", {5}),  # shares 5 with the table in b: linked
        _segment("a", "chair", {9}),  # shares 9 with c: in the group, beside a chair of its own frame
    ]
    groups = I.link(lifted)
    assert groups[0] == groups[1] == groups[2] == groups[5]
    assert groups[3] == groups[4] != groups[0]


def test_link_never_within_one_frame():
    groups = I.link([_segment("a", "chair", {1, 2}), _segment("a", "chair", {2, 3})])
    assert groups[0] != groups[1]


def test_assign_votes_first_on_tie_and_falls_back_to_geometry(monkeypatch):
    monkeypatch.setattr(I, "MIN_CELLS", 1)
    monkeypatch.setattr(I, "GROW_GROUPS", False)  # the fallback to geometry, as without the grow rule
    points = np.r_[_blob((0, 0, 0), 2), _blob((1, 0, 0), 2)]  # cells 0-3 one cluster, 4-7 another
    lifted = [_segment("a", "chair", {0, 1}), _segment("b", "lamp", {1, 2}), _segment("c", "lamp", {2})]
    label = I.assign(points, lifted, groups=[0, 1, 1])
    # cell 1: one vote each, the chair's segment came first; cell 2: two lamp votes; cell 3 none: its cluster.
    assert label[0] == label[1] != label[2]
    assert label[3] not in (label[0], label[2])
    assert len(set(label[4:])) == 1 and label[4] not in (label[0], label[2], label[3])
    assert sorted(set(label)) == [0, 1, 2, 3]


def test_assign_drops_groups_under_min_cells(monkeypatch):
    monkeypatch.setattr(I, "MIN_CELLS", 3)
    monkeypatch.setattr(I, "GROW_GROUPS", False)
    points = _blob((0, 0, 0), 2)  # one cluster of 4 cells
    label = I.assign(points, [_segment("a", "cup", {0})], groups=[0])
    assert label[0] == -1  # the cup's group holds one cell
    assert (label[1:] == 0).all()  # the cluster keeps its 3


def test_lift_lands_on_the_measured_cell(monkeypatch):
    """A camera at the scan's origin looking down -z (+y up) sees a wall 2 m ahead: in the run's +z-up world the
    point straight ahead is (0, 2.01, 0); the principal point is set 10 px off the segment so its pixels land about 1 cm
    to the right and 1 cm up, inside one 2 cm cell, (0, 100, 0)."""
    monkeypatch.setattr(I, "MIN_SEGMENT_CELLS", 1)
    width = height = 40
    depth, conf = np.full((10, 10), 2.01), np.full((10, 10), 2)
    frame = SimpleNamespace(
        name="f", camera_to_world=np.eye(4),
        intrinsics={"fx": 2000.0, "fy": 2000.0, "cx": 10.0, "cy": 30.0, "width": width,
                    "height": height},
        upsampled_depth=lambda size: upsampled_depth(depth, conf, (width, height), size))
    segments = np.zeros((height, width), np.int32)
    segments[19:21, 19:21] = 7
    segments[0:2, 0:2] = 8  # a wall's segment: never lifted
    index = {(0, 100, 0): 0, (0, 99, 0): 1}
    found = I.lift(frame, segments, [{"id": 7, "label": "lamp "}, {"id": 8, "label": "wall"}], index)
    assert [(s.label, s.segment) for s, _ in found] == [("lamp", 7)]
    assert found[0][1] == {0}


def test_instances_round_trip(tmp_path):
    record = I.Instances("run (+z up, metres)", 10, 5, 1, 1, [
        I.Instance(0, "sofa", 5, [0, 0, 0], [-1, -1, 0], [1, 1, 1], [I.Segment("f", 3, "sofa", 5)])])
    record.write(tmp_path)
    assert I.Instances.read(tmp_path) == record


def test_check_verdicts():
    box = {"label": "table", "centre": np.zeros(3), "axes": np.eye(3), "half": np.array([0.2, 0.2, 0.2])}
    other = {**box, "label": "chair", "centre": np.array([1.0, 0, 0])}
    far = {**box, "label": "bed", "centre": np.array([5.0, 0, 0])}
    inside_table = _blob((-0.1, -0.1, 0), 10)  # 100 cells in the table's box
    inside_chair = _blob((0.9, -0.1, 0), 10)
    points = np.r_[inside_table, inside_chair]
    # Both in one instance: merged; each in its own: found; the bed has no cells: unseen.
    rows, loose = C.judge([box, other, far], points, np.zeros(200, int))
    assert [r["verdict"] for r in rows] == ["merged", "merged", "unseen"] and loose == 0
    rows, _ = C.judge([box, other], points, np.r_[np.zeros(100, int), np.ones(100, int)])
    assert [r["verdict"] for r in rows] == ["found", "found"]
    split = np.r_[np.resize([2, 3, 4], 100), np.ones(100, int)]  # none holds half
    rows, _ = C.judge([box], points, split)
    assert rows[0]["verdict"] == "split"


def test_grow_takes_the_nearest_label_and_leaves_unconnected_cells():
    import numpy as np

    from aomma.stages import instances as I

    # A chain 0-1-2-3-4 on the 2 cm grid, labelled at both ends, and a cell far off on its own.
    points = np.array([[0.02 * i, 0, 0] for i in range(5)] + [[5.0, 0, 0]])
    label = np.array([0, -1, -1, -1, 1, -1])
    # Cell 2 is two steps from each end: the tie goes to the side reached from the lower-numbered cell (1, from 0).
    assert I.grow(I._graph(points), label).tolist() == [0, 0, 0, 1, 1, -1]


def test_with_grow_groups_cells_no_mask_landed_on_join_the_group_they_touch(monkeypatch):
    import numpy as np

    from aomma.stages import instances as I

    monkeypatch.setattr(I, "MIN_CELLS", 3)
    monkeypatch.setattr(I, "GROW_GROUPS", False)
    # A row of 20 cells, a mask landing on the first 8 only; and 10 cells apart that no mask landed on.
    row = np.array([[0.02 * i, 0, 0] for i in range(20)])
    apart = np.array([[3 + 0.02 * i, 0, 0] for i in range(10)])
    points = np.vstack([row, apart])
    lifted = [(I.Segment("f1", 1, "", 8), frozenset(range(8)))]
    split = I.assign(points, lifted, [0])
    assert len(set(split[:20].tolist())) == 2  # the masked part and the rest: two instances
    monkeypatch.setattr(I, "GROW_GROUPS", True)
    grown = I.assign(points, lifted, [0])
    assert len(set(grown[:20].tolist())) == 1 and grown[20] != grown[0]  # one thing; the apart cells keep their own


def test_the_cell_index_answers_as_the_dict_of_keys_did():
    rng = np.random.default_rng(3)
    cells = rng.uniform(-5, 5, (5000, 3))
    cells = np.r_[cells, cells[:50] + 0.001]  # 50 keys given twice: the later number wins, as in a dict
    index = {k: n for n, k in enumerate(map(tuple, I._keys(cells)))}
    query = np.r_[rng.uniform(-6, 6, (20000, 3)), cells[::7], [[1e6, 0, 0], [0, -1e6, 3]]]  # two far past the packing
    expected = np.array([index.get(k, -1) for k in map(tuple, I._keys(query))])
    for built in (I.CellIndex.of_points(cells), I.CellIndex.from_dict(index)):
        assert (built.at(query) == expected).all()
    assert (expected >= 0).sum() > 700  # the case tests something


def test_an_empty_index_finds_nothing():
    empty = I.CellIndex.from_dict({})
    assert (empty.at(np.zeros((3, 3))) == -1).all()


def test_containers_by_products_match_the_set_walk():
    """Masks lifted from a frame's own pixels lie inside its view, as `lift_masks` and `visible_cells` make them."""
    rng = np.random.default_rng(5)
    visible, lifted = {}, []
    for f in range(12):
        view = frozenset(rng.choice(400, 150, replace=False).tolist())
        visible[f"f{f}"] = view
        pool = sorted(view)
        for m in range(int(rng.integers(0, 8))):
            start = int(rng.integers(0, len(pool) - 30))
            cells = frozenset(pool[start:start + int(rng.integers(20, 60))])
            lifted.append((I.Segment(f"f{f}", m, "", len(cells)), cells))
    fast, slow = I._containers(lifted, visible), I._containers_by_sets(lifted, visible)
    assert fast[0] == slow[0] and list(fast[0]) == list(slow[0])
    assert dict(fast[1]) == dict(slow[1])
    kinds = Counter(v if v < 0 else 0 for v in fast[0].values())
    assert kinds[0] > 20 and kinds[I.SPLIT] > 0 and kinds[I.UNCOVERED] > 0  # held, split and uncovered all occur


def test_containers_walk_the_sets_where_a_mask_leaves_its_view():
    visible = {"a": frozenset(range(30)), "b": frozenset(range(10, 40))}
    lifted = [(I.Segment("a", 0, "", 30), frozenset(range(25)) | {99}), (I.Segment("b", 0, "", 25), frozenset(range(12, 37)))]
    assert I._containers(lifted, visible) == I._containers_by_sets(lifted, visible)


def test_with_no_masks_the_instances_are_the_geometric_clusters_and_no_frame_is_read(monkeypatch):
    from aomma.stages.fuse import Fused

    monkeypatch.setattr(I, "NO_MASKS", True)
    points = np.r_[_blob((0, 0, 1)), _blob((1, 0, 1)), _blob((3, 0, 1), 3)]  # 64, 64, 9 cells
    fused = Fused(points, np.tile([0, 0, 1.0], (len(points), 1)), np.ones(len(points)))
    # No frame is read: a frame's masks or segments would raise if touched.
    cell_label, record = I.build(fused, [], {"floor": {"found": False}}, [object()], panoptic={}, sam={})
    assert (cell_label == I.clusters(points)).all() and record.masks == "none" and record.segments == 0
    assert len(record.instances) == 2


def _posed(name: str, x: float, turn_deg: float = 0.0) -> SimpleNamespace:
    """A frame at (x, 0, 0) looking down -z, turned `turn_deg` about +y."""
    a = np.radians(turn_deg)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    pose[0, 3] = x
    return SimpleNamespace(name=name, camera_to_world=pose)


def test_fewer_frames_by_time_keep_every_nth_in_capture_order_from_the_first():
    frames = [_posed(f"{i:03d}", 0.0) for i in (5, 0, 9, 1, 2, 3, 4, 6, 7, 8)]  # given out of order
    assert I.mask_frames(frames, 1, False) == [f"{i:03d}" for i in range(10)]
    assert I.mask_frames(frames, 4, False) == ["000", "004", "008"]  # ceil(10 / 4)
    assert I.mask_frames(frames, 2, False) == ["000", "002", "004", "006", "008"]


def test_fewer_frames_by_pose_keep_the_farthest_first_by_metres_and_degrees():
    # Two places 3 m apart, a slow pan at the first (0, 0.1, 0.2 m) and one more frame at the second. Half of 5 is 3:
    # the first frame, then the far one (3.1 m, 6.2 of the walk's 0.5 m), then the pan's end (0.2 m, 0.4), not its
    # middle (0.1 m, 0.2) nor the frame beside the far one (0.1 m from it, 0.2).
    frames = [_posed("a", 0.0), _posed("b", 0.1), _posed("c", 0.2), _posed("d", 3.0), _posed("e", 3.1)]
    assert I.mask_frames(frames, 2, True) == ["a", "c", "e"]
    # Turning on the spot counts as surely as walking: 90 degrees is 3 of the walk's 30, against 0.4 for 0.2 m.
    turned = [_posed("a", 0.0), _posed("b", 0.2), _posed("c", 0.0, 90.0), _posed("d", 0.1)]
    assert I.mask_frames(turned, 2, True) == ["a", "c"]


def test_with_fewer_frames_only_the_kept_frames_masks_are_read_and_the_coverage_is_counted(monkeypatch):
    from aomma.stages.fuse import Fused

    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", 2)
    monkeypatch.setattr(I, "MASK_FRAMES_BY_POSE", False)
    points = np.r_[_blob((0, 0, 1)), _blob((1, 0, 1))]
    fused = Fused(points, np.tile([0, 0, 1.0], (len(points), 1)), np.ones(len(points)))
    frames = [_posed(n, 0.0) for n in ("f0", "f1", "f2", "f3")]
    sees = {"f0": {0, 1}, "f1": {2}, "f2": {1, 3}, "f3": {4, 5}}  # cells each frame's LiDAR lands on
    lifted_from = []
    monkeypatch.setattr(I, "_pixel_cells", lambda frame, size, index: frame.name)
    monkeypatch.setattr(I, "lift_masks", lambda frame, masks, index, pixel_cell: lifted_from.append(frame.name) or [])
    monkeypatch.setattr(I, "visible_cells", lambda frame, size, index, pixel_cell=None: frozenset(sees[frame.name]))
    sam = {n: np.zeros((1, 4, 4), bool) for n in sees}
    _, record = I.build(fused, [], {"floor": {"found": False}}, frames, sam=sam)
    assert lifted_from == ["f0", "f2"] and record.mask_frames == ["f0", "f2"] and record.mask_frames_every == 2
    assert (record.cells_seen_by_any, record.cells_seen_by_read) == (6, 3)


def test_without_the_left_out_frames_masks_the_coverage_is_not_counted(monkeypatch):
    from aomma.stages.fuse import Fused

    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", 2)
    monkeypatch.setattr(I, "MASK_FRAMES_BY_POSE", False)
    points = np.r_[_blob((0, 0, 1)), _blob((1, 0, 1))]
    fused = Fused(points, np.tile([0, 0, 1.0], (len(points), 1)), np.ones(len(points)))
    frames = [_posed(n, 0.0) for n in ("f0", "f1", "f2", "f3")]
    monkeypatch.setattr(I, "_pixel_cells", lambda frame, size, index: frame.name)
    monkeypatch.setattr(I, "lift_masks", lambda frame, masks, index, pixel_cell: [])
    monkeypatch.setattr(I, "visible_cells", lambda frame, size, index, pixel_cell=None: frozenset())
    # As a run's build hands them over: only the frames read have masks, and touching another would raise.
    sam = {n: np.zeros((1, 4, 4), bool) for n in ("f0", "f2")}
    _, record = I.build(fused, [], {"floor": {"found": False}}, frames, sam=sam)
    assert record.mask_frames == ["f0", "f2"]
    assert (record.cells_seen_by_any, record.cells_seen_by_read, record.coverage_seconds) == (None, None, None)


def test_the_frames_read_are_picked_by_todays_settings(monkeypatch):
    frames = [_posed("a", 0.0), _posed("b", 0.1), _posed("c", 0.2), _posed("d", 3.0), _posed("e", 3.1)]
    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", 2)
    monkeypatch.setattr(I, "MASK_FRAMES_BY_POSE", True)
    assert I.frames_to_read(frames) == I.mask_frames(frames, 2, True) == ["a", "c", "e"]
    monkeypatch.setattr(I, "MASK_FRAMES_BY_POSE", False)
    assert I.frames_to_read(frames) == ["a", "c", "e"]  # every 2nd: the same here by chance
    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", 4)
    assert I.frames_to_read(frames) == ["a", "e"]


def test_a_record_that_read_every_frame_is_written_as_before_and_a_thinned_one_round_trips(tmp_path):
    every = I.Instances("run (+z up, metres)", 10, 5, 1, 1, [], "sam")
    every.write(tmp_path)
    written = json.loads((tmp_path / I.INSTANCES_FILE).read_text())
    assert list(written) == ["frame", "cells", "off_shell", "segments", "groups", "instances", "masks"]
    assert I.Instances.read(tmp_path) == every
    thinned = I.Instances("run (+z up, metres)", 10, 5, 1, 1, [], "sam", mask_frames=["a", "c"], mask_frames_every=2,
                          mask_frames_by_pose=True, cells_seen_by_any=6, cells_seen_by_read=3, coverage_seconds=0.1)
    thinned.write(tmp_path)
    assert I.Instances.read(tmp_path) == thinned


def _held_case(monkeypatch, pixel_cell: np.ndarray, depth: np.ndarray):
    """A frame whose pixels land on `pixel_cell` (-1 for none) with `depth` (NaN where none is sure)."""
    monkeypatch.setattr(I, "_pixel_cells", lambda frame, size, index: pixel_cell)
    return SimpleNamespace(upsampled_depth=lambda size: depth)


def test_a_mask_spilling_onto_the_floor_holds_only_its_objects_pixels(monkeypatch):
    # One row of 6 pixels: the first 3 land on cell 0 (instance 0's), the last 3 on cell 1 (the shell's).
    pixel_cell, depth = np.array([[0, 0, 0, 1, 1, 1]]), np.ones((1, 6))
    frame = _held_case(monkeypatch, pixel_cell, depth)
    masks = np.ones((1, 1, 6), bool)
    held = I.held_pixels(frame, masks, {0: [0]}, np.array([0, I.SHELL]), None)
    assert held.tolist() == [[0, 0, 0, -1, -1, -1]]


def test_a_hole_with_no_depth_stays_inside_a_mask_mostly_its_own_and_not_under_one_mostly_floor(monkeypatch):
    # Mask 0 (instance 0): 3 pixels on its own cell, 1 on the shell, 1 with no depth -> the hole is kept.
    # Mask 1 (instance 1): 1 pixel on its own cell, 3 on the shell, 1 with no depth -> the hole is not.
    nan = np.nan
    pixel_cell = np.array([[0, 0, 0, 2, -1, 1, 2, 2, 2, -1]])
    depth = np.array([[1, 1, 1, 1, nan, 1, 1, 1, 1, nan]])
    frame = _held_case(monkeypatch, pixel_cell, depth)
    masks = np.zeros((2, 1, 10), bool)
    masks[0, 0, :5] = True
    masks[1, 0, 5:] = True
    held = I.held_pixels(frame, masks, {0: [0], 1: [1]}, np.array([0, 1, I.SHELL]), None)
    assert held.tolist() == [[0, 0, 0, -1, 0, 1, -1, -1, -1, -1]]


def test_a_record_naming_its_held_pixels_round_trips(tmp_path):
    record = I.Instances("run (+z up, metres)", 10, 5, 1, 1, [], "sam", held=I.HELD_FILE)
    record.write(tmp_path)
    assert json.loads((tmp_path / I.INSTANCES_FILE).read_text())["held"] == I.HELD_FILE
    assert I.Instances.read(tmp_path) == record


def _seg(frame: str, n: int, cells) -> tuple:
    cells = frozenset(cells)
    return I.Segment(frame, n, "", len(cells)), cells


def test_the_simplest_links_a_piece_to_its_whole_keeps_neighbours_apart_and_never_links_within_a_frame():
    lifted = [_seg("a", 0, range(10)),        # a piece: the seat
              _seg("b", 0, range(40)),        # the whole chair
              _seg("a", 1, range(100, 120)),  # a neighbour, seen in a
              _seg("b", 1, range(110, 140)),  # the neighbour seen in b: shares 10, half of 20 -> not more than half
              _seg("a", 2, range(200, 220)), _seg("a", 3, range(200, 215))]  # two masks of one frame
    groups = I.link_by_overlap(lifted)
    assert groups[0] == groups[1]
    assert groups[2] != groups[3]
    assert groups[4] != groups[5]


def test_the_simplest_chains_neighbours_through_a_mask_that_spills_over_both():
    lifted = [_seg("a", 0, range(10)), _seg("b", 0, range(10, 20)), _seg("c", 0, range(20))]
    assert len(set(I.link_by_overlap(lifted))) == 1  # what today's drop of masks over several things is for


def test_sam3d_merges_neighbouring_frames_first_and_carries_an_odd_frame_up():
    # Three frames: a and b merge at the first level, c goes up alone and meets their merged groups at the second.
    lifted = [_seg("a", 0, range(10)), _seg("b", 0, range(40)), _seg("c", 0, range(25, 45)),
              _seg("a", 1, range(100, 120)), _seg("b", 1, range(110, 140))]
    groups = I.merge_bottom_up(lifted)
    assert groups[0] == groups[1] == groups[2]  # c shares 15 of its 20 cells with the merged chair
    assert groups[3] != groups[4]  # 10 of 20 shared is not more than half
    assert groups[0] == 0 and groups[3] == 1  # numbered by their first segment


def test_the_plain_linkings_grow_nothing(monkeypatch):
    monkeypatch.setattr(I, "MIN_CELLS", 3)
    monkeypatch.setattr(I, "GROW_GROUPS", True)
    row = np.array([[0.02 * i, 0, 0] for i in range(20)])
    lifted = [(I.Segment("f1", 1, "", 8), frozenset(range(8)))]
    assert len(set(I.assign(row, lifted, [0]).tolist())) == 1
    for switch in ("SIMPLEST_INSTANCES", "SAM3D_MERGE"):
        monkeypatch.setattr(I, switch, True)
        assert len(set(I.assign(row, lifted, [0]).tolist())) == 2  # the masked part and the rest's own cluster
        monkeypatch.setattr(I, switch, False)


def _steps_case(monkeypatch):
    """A row of 60 connected cells: X on 0-19, Y on 20-39, a tail on 40-59 no mask lands on. Frame a's one mask
    spills over X and Y; frames b and c hold X and Y apart."""
    from aomma.stages.fuse import Fused

    monkeypatch.setattr(I, "MIN_CELLS", 5)
    points = np.array([[0.02 * i, 0, 1] for i in range(60)])
    fused = Fused(points, np.tile([0, 0, 1.0], (60, 1)), np.ones(60))
    masks = {"a": [range(40)], "b": [range(20), range(20, 40)], "c": [range(20), range(20, 40)]}
    monkeypatch.setattr(I, "_pixel_cells", lambda frame, size, index: frame.name)
    monkeypatch.setattr(I, "lift_masks", lambda frame, m, index, pixel_cell: [
        _seg(frame.name, n, cells) for n, cells in enumerate(masks[frame.name])])
    monkeypatch.setattr(I, "visible_cells", lambda frame, size, index, pixel_cell=None: frozenset(range(60)))
    monkeypatch.setattr(I, "MASK_FRAMES_EVERY", 1)
    frames = [_posed(n, 0.0) for n in masks]
    sam = {n: np.zeros((1, 4, 4), bool) for n in masks}
    return lambda: I.build(fused, [], {"floor": {"found": False}}, frames, sam=sam)[0]


def test_each_of_todays_steps_alone_on_the_simplest_and_all_three_are_today(monkeypatch):
    build = _steps_case(monkeypatch)
    today = build()
    assert len(set(today.tolist())) == 2  # X; Y with the tail grown into it
    monkeypatch.setattr(I, "SIMPLEST_INSTANCES", True)
    alone = {}
    for step in (None, "SIMPLEST_DROP", "SIMPLEST_AGREE", "SIMPLEST_GROW"):
        if step:
            monkeypatch.setattr(I, step, True)
        alone[step] = len(set(build().tolist()))
        if step:
            monkeypatch.setattr(I, step, False)
    assert alone == {None: 2,               # a's spilling mask chains X and Y; the tail its own cluster
                     "SIMPLEST_DROP": 3,    # b and c split a's mask, so it is dropped: X, Y, the tail
                     "SIMPLEST_AGREE": 3,   # only a of the 3 frames seeing both holds them together: X, Y, the tail
                     "SIMPLEST_GROW": 1}    # still chained, and the tail grown into it
    for step in ("SIMPLEST_DROP", "SIMPLEST_AGREE", "SIMPLEST_GROW"):
        monkeypatch.setattr(I, step, True)
    assert (build() == today).all()


def test_the_simplests_steps_change_nothing_without_it(monkeypatch):
    build = _steps_case(monkeypatch)
    today = build()
    for step in ("SIMPLEST_DROP", "SIMPLEST_AGREE", "SIMPLEST_GROW"):
        monkeypatch.setattr(I, step, True)
    assert (build() == today).all()
