"""The object measure on CA-1M's boxes: exact IoU against random point sampling, one-to-one matching that a greedy
order gets wrong, splits, merges, and where each unmatched box is counted."""

import numpy as np

from aomma.scoring import objectkey as K
from aomma.scoring.objects import match as greedy_match


def _box(cx: float, cy: float, sx: float, sy: float, bottom: float = 0.0, top: float = 1.0, yaw: float = 0.0
         ) -> K.Upright:
    from aomma.stages import shape as SH

    return K.Upright(SH.footprint(np.array([cx, cy]), np.array([sx, sy]), yaw), bottom, top)


def _key_box(cx: float, cy: float, sx: float, sy: float, bottom: float = 0.0, top: float = 1.0) -> dict:
    """An axis-aligned box in instancecheck form (centre, axes as rows, half sizes)."""
    return {"label": "", "centre": np.array([cx, cy, (bottom + top) / 2]), "axes": np.eye(3),
            "half": np.array([sx, sy, top - bottom]) / 2}


def _inside(points: np.ndarray, box: K.Upright) -> np.ndarray:
    fp = box.footprint
    edges = np.roll(fp, -1, axis=0) - fp
    rel = points[:, None, :2] - fp[None]
    left = edges[None, :, 0] * rel[..., 1] - edges[None, :, 1] * rel[..., 0] >= 0
    return left.all(1) & (points[:, 2] >= box.bottom) & (points[:, 2] <= box.top)


def test_iou_agrees_with_random_point_sampling():
    rng = np.random.default_rng(3)
    for _ in range(20):
        a = _box(*rng.uniform(-0.5, 0.5, 2), *rng.uniform(0.3, 1.5, 2), 0.0, rng.uniform(0.5, 1.5), rng.uniform(0, 180))
        b = _box(*rng.uniform(-0.5, 0.5, 2), *rng.uniform(0.3, 1.5, 2), rng.uniform(0, 0.5), rng.uniform(0.6, 2.0),
                 rng.uniform(0, 180))
        points = rng.uniform([-2, -2, 0], [2, 2, 2], (400_000, 3))
        ina, inb = _inside(points, a), _inside(points, b)
        sampled = (ina & inb).sum() / max((ina | inb).sum(), 1)
        assert abs(K.iou(a, b) - sampled) < 0.01
    assert K.iou(_box(0, 0, 1, 1), _box(5, 5, 1, 1)) == 0.0
    assert abs(K.iou(_box(0, 0, 1, 1), _box(0, 0, 1, 1)) - 1.0) < 1e-9


def test_hungarian_finds_both_matches_where_greedy_finds_one():
    # Box X overlaps object A best (0.6) and object B less (0.33); box Y overlaps only A (0.43). Greedy gives X to A and
    # leaves B unmatched; the best assignment gives X to B and Y to A.
    a, b = _box(0.0, 0, 1.0, 1), _box(0.75, 0, 1.0, 1)
    x, y = _box(0.25, 0, 1.0, 1), _box(-0.4, 0, 1.0, 1)
    assert K.iou(a, x) > K.iou(a, y) >= 0.25 and K.iou(b, x) >= 0.25 and K.iou(b, y) < 0.25
    found = K.hungarian([a, b], [x, y])
    assert {i: k for i, (k, _) in found.items()} == {0: 1, 1: 0}
    greedy = greedy_match([(t.footprint, t.bottom, t.top) for t in (a, b)],
                          {0: (x.footprint, x.bottom, x.top), 1: (y.footprint, y.bottom, y.top)})
    assert len(greedy) == 1


def test_a_split_and_a_merge_are_counted():
    sofa = _key_box(0, 0, 2.0, 1.0)
    chair, table = _key_box(4, 0, 0.5, 0.5), _key_box(4.6, 0, 0.5, 0.5)
    halves = [_box(-0.5, 0, 1.0, 1.0), _box(0.5, 0, 1.0, 1.0)]  # the sofa in two pieces
    both = _box(4.3, 0, 1.2, 0.6)  # the chair and table in one box
    s = K.score([sofa, chair, table], [], halves + [both])
    assert s.splits == 1 and s.merges == 1
    # A sofa half matches at IoU 0.5, and the merged box still matches the chair it holds whole (0.35): at 0.25 a merge
    # keeps one of its objects, and the merge count is what shows the other lost.
    assert s.matched == 2 and s.right == 2 and s.wrong_other == 1


def test_unmatched_boxes_by_where_they_lie():
    cabinet = _key_box(0, 0, 1.0, 0.6)
    door_frame = _key_box(3, 0, 1.0, 0.1, 0.0, 2.1)
    ours = [_box(0, 0, 1.0, 0.6),  # matched
            _box(3, 0, 0.9, 0.1, 0.0, 2.0),  # a door frame boxed as a thing
            _box(8, 8, 0.5, 0.5)]  # where the key says nothing
    s = K.score([cabinet], [door_frame], ours)
    assert (s.right, s.on_structure, s.wrong_other, s.unscored) == (1, 1, 0, 1)
    assert s.unscored_boxes == [2]
    assert s.precision_pct == 50.0 and s.recall_pct == 100.0


def test_size_bands_and_totals():
    small, big = _key_box(0, 0, 0.1, 0.1, 0, 0.1), _key_box(3, 0, 1.5, 0.8)
    s = K.score([small, big], [], [_box(3, 0, 1.5, 0.8)])
    assert s.bands == [[1, 0], [0, 0], [0, 0], [1, 1]]
    t = K.totals([s, s])
    assert t["seen"] == 4 and t["matched"] == 2 and t["recall_pct"] == 50.0 and t["bands"][3] == [2, 2]
    assert "recall 50.0%" in K.describe(t)


def test_a_box_flat_on_a_wall_lies_in_the_shell_but_one_standing_off_does_not():
    wall = {"label": "wall", "centre": np.array([0.0, 2.0, 1.25]), "axes": np.eye(3), "half": np.array([3.0, 0.05, 1.25])}
    picture = {"label": "", "centre": np.array([0.5, 1.93, 1.5]), "axes": np.eye(3), "half": np.array([0.3, 0.01, 0.2])}
    shelf = {"label": "", "centre": np.array([0.5, 1.75, 1.5]), "axes": np.eye(3), "half": np.array([0.4, 0.15, 0.02])}
    rail = {"label": "", "centre": np.array([0.5, 1.80, 1.0]), "axes": np.eye(3), "half": np.array([0.3, 0.015, 0.015])}
    beyond = {"label": "", "centre": np.array([5.0, 1.93, 1.5]), "axes": np.eye(3), "half": np.array([0.3, 0.01, 0.2])}
    assert K.lies_flat(picture, [wall])
    assert not K.lies_flat(shelf, [wall])  # thin, but its thin side faces up, not the wall
    assert not K.lies_flat(rail, [wall])  # thin, but 15 cm off the wall's face
    assert not K.lies_flat(beyond, [wall])  # past the wall's end
    # Set aside as structure, a flat box is out of recall, and a twin's box on it counts as on structure.
    s = K.score([], [wall, picture], [_box(0.5, 1.93, 0.6, 0.02, 1.3, 1.7)])
    assert s.seen == 0 and s.on_structure == 1
