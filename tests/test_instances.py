"""The instance stage on hand-made cases: clusters, the lifting of a frame's segment, linking by label, the votes, and
the instance check's verdicts."""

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
