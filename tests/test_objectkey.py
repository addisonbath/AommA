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
    assert s.duplicates == 1  # the sofa's second half: a part past its first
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


def test_hungarian_makes_the_most_matches_there_can_be():
    # On random layouts the matching has as many pairs as a maximum bipartite matching of the pairs over the threshold
    # finds: total IoU alone can trade two weak matches for one strong one (A-X 0.9 over A-Y and B-X at 0.26 each).
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    rng = np.random.default_rng(7)
    traded = 0
    for _ in range(300):
        truths = [_box(float(rng.uniform(0, 3)), 0, float(rng.uniform(0.3, 1.5)), 1) for _ in range(rng.integers(1, 6))]
        ours = [_box(float(rng.uniform(0, 3)), 0, float(rng.uniform(0.3, 1.5)), 1) for _ in range(rng.integers(1, 6))]
        usable = np.array([[K.iou(t, o) >= K.MATCH_IOU for o in ours] for t in truths])
        most = int((maximum_bipartite_matching(csr_matrix(usable.astype(int)), perm_type="column") >= 0).sum())
        found = K.hungarian(truths, ours)
        assert len(found) == most
        assert all(v >= K.MATCH_IOU for _, v in found.values())
        overlaps = np.array([[K.iou(t, o) for o in ours] for t in truths])
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-np.where(usable, overlaps, 0.0))
        traded += sum(bool(usable[r, c]) for r, c in zip(rows, cols)) < most
    assert traded  # the layouts include cases where maximising total IoU alone matches fewer


def test_a_matched_box_inside_its_container_is_not_a_piece_of_the_container():
    # A shelf unit and a vase on it, each boxed right: the vase's box lies wholly inside the shelf's box, but it is the
    # vase's match, so the shelf has one part and no duplicate.
    shelf = _key_box(0, 0, 1.0, 0.4, 0.0, 1.8)
    vase = _key_box(0, 0, 0.15, 0.15, 1.0, 1.3)
    s = K.score([shelf, vase], [], [_box(0, 0, 1.0, 0.4, 0.0, 1.8), _box(0, 0, 0.15, 0.15, 1.0, 1.3)])
    assert s.matched == 2 and s.duplicates == 0 and s.splits == 0
    # An unmatched fragment inside the shelf is still a duplicate of it.
    s = K.score([shelf, vase], [], [_box(0, 0, 1.0, 0.4, 0.0, 1.8), _box(0, 0, 0.15, 0.15, 1.0, 1.3),
                                    _box(0.3, 0, 0.2, 0.3, 0.2, 0.5)])
    assert s.duplicates == 1


def test_a_closed_door_between_two_wall_boxes_lies_in_the_wall():
    # CA-1M's wall boxes stop at the doorway: two boxes on one line, x in [-3, -0.5] and [0.5, 3], faces at y = 1.95.
    left = {"label": "wall", "centre": np.array([-1.75, 2.0, 1.25]), "axes": np.eye(3),
            "half": np.array([1.25, 0.05, 1.25])}
    right = {"label": "wall", "centre": np.array([1.75, 2.0, 1.25]), "axes": np.eye(3),
             "half": np.array([1.25, 0.05, 1.25])}
    door = {"label": "", "centre": np.array([0.0, 1.97, 1.0]), "axes": np.eye(3), "half": np.array([0.45, 0.02, 1.0])}
    assert not K.lies_flat(door, [left])  # one wall box alone ends half a metre short of the door
    assert K.lies_flat(door, [left, right])  # the wall's face runs across its doorway
    # A wall box in another plane, 1 m behind, does not extend the face.
    behind = {"label": "wall", "centre": np.array([1.75, 3.0, 1.25]), "axes": np.eye(3),
              "half": np.array([1.25, 0.05, 1.25])}
    assert not K.lies_flat(door, [left, behind])


def test_a_mat_lies_flat_on_a_floor_with_no_thickness():
    from aomma.data import ca1m

    floor = ca1m.floor_box({"level": 0.0, "min_xy": [-2.0, -2.0], "max_xy": [2.0, 2.0]})
    mat = {"label": "", "centre": np.array([0.5, 0.5, 0.015]), "axes": np.eye(3), "half": np.array([0.6, 0.4, 0.015])}
    stool = {"label": "", "centre": np.array([0.5, 0.5, 0.25]), "axes": np.eye(3), "half": np.array([0.2, 0.2, 0.25])}
    thick = {"label": "", "centre": np.array([0.5, 0.5, 0.035]), "axes": np.eye(3), "half": np.array([0.6, 0.4, 0.035])}
    assert K.lies_flat(mat, [floor])
    assert not K.lies_flat(stool, [floor])
    assert not K.lies_flat(thick, [floor])  # boxed 7 cm, with nothing measured to say otherwise: an object


def test_cells_on_the_structure_do_not_make_an_object_seen():
    wall = {"label": "wall", "centre": np.array([0.0, 2.0, 1.25]), "axes": np.eye(3), "half": np.array([3.0, 0.05, 1.25])}
    shelf = {"label": "", "centre": np.array([0.0, 1.75, 1.0]), "axes": np.eye(3), "half": np.array([0.5, 0.2, 1.0])}
    rng = np.random.default_rng(1)
    # The wall's face behind the shelf, at y = 1.95: inside the shelf's box grown by 5 cm, but the room's.
    on_wall = np.c_[rng.uniform(-0.5, 0.5, 200), np.full(200, 1.95), rng.uniform(0.0, 2.0, 200)]
    front = np.c_[rng.uniform(-0.5, 0.5, 40), np.full(40, 1.55), rng.uniform(0.0, 2.0, 40)]
    off = K.off_structure(on_wall, [wall])
    assert not off.any()
    assert K.off_structure(front, [wall]).all()
    from aomma.judges import instancecheck as IC

    assert IC.inside(on_wall, shelf).sum() >= IC.MIN_SEEN_CELLS  # seen by the rule before
    assert IC.inside(on_wall[off], shelf).sum() == 0  # not by its own surface


def test_thickness_is_what_was_measured_where_the_box_has_slack():
    from aomma.data import ca1m

    floor = ca1m.floor_box({"level": 0.0, "min_xy": [-3.0, -3.0], "max_xy": [3.0, 3.0]})
    # A rug CA-1M boxed 7 cm thick whose surface was measured 1 cm up, with a sofa standing on it.
    rug = {"label": "", "centre": np.array([0.0, 0.0, 0.035]), "axes": np.eye(3), "half": np.array([1.0, 0.8, 0.035])}
    sofa = {"label": "", "centre": np.array([0.0, 0.5, 0.4]), "axes": np.eye(3), "half": np.array([0.9, 0.4, 0.4])}
    slipper = {"label": "", "centre": np.array([2.0, 2.0, 0.035]), "axes": np.eye(3),
               "half": np.array([0.13, 0.05, 0.035])}
    rng = np.random.default_rng(2)
    surface = np.c_[rng.uniform(-1, 1, 400), rng.uniform(-0.8, 0.8, 400), rng.uniform(0.005, 0.015, 400)]
    legs = np.c_[rng.uniform(-0.9, 0.9, 300), rng.uniform(0.1, 0.8, 300), rng.uniform(0.02, 0.10, 300)]
    shoe = np.c_[rng.uniform(1.87, 2.13, 80), rng.uniform(1.95, 2.05, 80), rng.uniform(0.0, 0.07, 80)]
    points = np.r_[surface, legs, shoe]
    objects = [rug, sofa, slipper]
    assert not K.lies_flat(rug, [floor])  # by its box alone, 7 cm
    assert K.lies_flat(rug, [floor], points, objects)  # measured 1.5 cm, the sofa's legs left out
    assert not K.lies_flat(rug, [floor], points, [rug])  # with the legs counted it measures 10 cm
    assert not K.lies_flat(slipper, [floor], points, objects)  # measured 7 cm: an object
    assert not K.lies_flat(rug, [floor], points[:20], objects)  # too little measured: the box decides
    kept, flat = K.split_flat(objects, [floor], points)
    assert flat == [rug] and kept == [sofa, slipper]


def test_contents_stay_in_the_measured_thickness():
    # A bookcase 30 cm deep against a wall, its books boxed inside it: the books are its contents, not things standing
    # on it, so it measures 30 cm deep, never flat.
    wall = {"label": "wall", "centre": np.array([0.0, 2.05, 1.25]), "axes": np.eye(3), "half": np.array([3.0, 0.05, 1.25])}
    case = {"label": "", "centre": np.array([0.0, 1.85, 1.0]), "axes": np.eye(3), "half": np.array([0.5, 0.15, 1.0])}
    books = {"label": "", "centre": np.array([0.0, 1.85, 1.0]), "axes": np.eye(3), "half": np.array([0.45, 0.14, 0.9])}
    rng = np.random.default_rng(4)
    back = np.c_[rng.uniform(-0.5, 0.5, 200), np.full(200, 1.99), rng.uniform(0, 2, 200)]
    spines = np.c_[rng.uniform(-0.45, 0.45, 300), rng.uniform(1.71, 1.75, 300), rng.uniform(0.1, 1.9, 300)]
    points = np.r_[back, spines]
    assert not K.lies_flat(case, [wall], points, [case, books])


def test_a_wall_box_top_or_bottom_is_not_a_floor():
    # A wall box standing on the floor: its bottom face is level with the floor, but it is the wall's edge, not the
    # shell's plane. A sofa beside it, measured only near its base, must not lie flat on it.
    wall = {"label": "wall", "centre": np.array([0.0, 2.05, 1.25]), "axes": np.eye(3), "half": np.array([3.0, 0.05, 1.25])}
    sofa = {"label": "", "centre": np.array([0.0, 1.5, 0.45]), "axes": np.eye(3), "half": np.array([1.0, 0.5, 0.45])}
    rng = np.random.default_rng(5)
    base = np.c_[rng.uniform(-1, 1, 100), rng.uniform(1.0, 2.0, 100), rng.uniform(-0.02, 0.02, 100)]
    assert not K.lies_flat(sofa, [wall], base, [sofa])


def test_a_jar_in_a_shelf_unit_keeps_its_own_cells():
    wall = {"label": "wall", "centre": np.array([0.0, 2.05, 1.25]), "axes": np.eye(3), "half": np.array([3.0, 0.05, 1.25])}
    unit = {"label": "", "centre": np.array([0.0, 1.8, 1.0]), "axes": np.eye(3), "half": np.array([0.5, 0.2, 1.0])}
    jar = {"label": "", "centre": np.array([0.0, 1.9, 1.0]), "axes": np.eye(3), "half": np.array([0.06, 0.05, 0.1])}
    rng = np.random.default_rng(6)
    front = np.c_[rng.uniform(-0.06, 0.06, 200), rng.uniform(1.8, 1.84, 200), rng.uniform(0.9, 1.1, 200)]
    assert not K.lies_flat(jar, [wall], front, [unit, jar])  # 11-15 cm off the wall: an object


def test_a_measurement_never_thickens_a_box_drawn_thin():
    from aomma.data import ca1m

    floor = ca1m.floor_box({"level": 0.0, "min_xy": [-3.0, -3.0], "max_xy": [3.0, 3.0]})
    rug = {"label": "", "centre": np.array([0.0, 0.0, 0.009]), "axes": np.eye(3), "half": np.array([0.5, 0.4, 0.009])}
    table = {"label": "", "centre": np.array([0.0, 0.0, 0.4]), "axes": np.eye(3), "half": np.array([0.6, 0.5, 0.4])}
    rng = np.random.default_rng(8)
    legs = np.c_[rng.uniform(-0.5, 0.5, 200), rng.uniform(-0.4, 0.4, 200), rng.uniform(0.0, 0.06, 200)]
    # The table holds the rug, so its legs count in the rug's measurement (7 cm); the rug was drawn 1.8 cm: flat.
    assert K.lies_flat(rug, [floor], legs, [rug, table])


def test_large_objects_are_counted_apart():
    # A 2 m sofa in two pieces, one merged with a 0.5 m side table; a 0.5 m chair matched; a 0.3 m lamp missed.
    sofa = _key_box(0, 0, 2.0, 1.0)
    side, chair = _key_box(1.6, 0, 0.5, 0.5, 0, 0.6), _key_box(5, 0, 0.5, 0.5, 0, 0.8)
    lamp = _key_box(8, 0, 0.3, 0.3, 0, 0.5)
    ours = [_box(-0.5, 0, 1.0, 1.0),  # the sofa's left half: matched at IoU 0.5
            # The sofa's right 55% with the side table: holds more than half of each, a merge with a large object in it.
            _box(0.875, 0, 1.95, 1.0),
            _box(5, 0, 0.5, 0.5, 0, 0.8)]  # the chair
    s = K.score([sofa, side, chair, lamp], [], ours)
    assert K.is_large(sofa) and not K.is_large(side)
    assert (s.large_seen, s.large_matched) == (1, 1)
    assert s.large_merges == s.merges == 1
    # The merged box is a part of the sofa too (more than half of it lies in the sofa's box), so the sofa is split.
    assert s.large_duplicates == s.duplicates == 1 and s.large_splits == 1
    t = K.totals([s])
    assert t["large_matched"] == 1 and t["large_duplicates_per_match"] == 1.0
    assert "large objects (1+ m): 1 of 1 matched" in K.describe(t)
