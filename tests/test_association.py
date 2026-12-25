"""The association step on hand-made cases: viewpoints, creases, the masks' votes, the contraction, and whole scenes
where the answer is known (a surface one frame cuts, a burst, a vase on a sideboard)."""

from types import SimpleNamespace

import numpy as np

from aomma.stages import association as A
from aomma.stages import instances as I


def _frame(name: str, x: float, turn_deg: float = 0.0) -> SimpleNamespace:
    """A camera at (x, 0, 2) looking down -z, turned about y by `turn_deg`."""
    t = np.radians(turn_deg)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]
    pose[:3, 3] = [x, 0, 2]
    return SimpleNamespace(name=name, camera_to_world=pose)


def test_viewpoints_pool_frames_within_both_limits():
    frames = [_frame("a", 0.0), _frame("b", 0.05), _frame("c", 1.0), _frame("d", 0.1, turn_deg=45)]
    view = A.viewpoints(frames)
    assert view["a"] == view["b"]  # 5 cm apart, same heading: one viewpoint
    assert len({view["a"], view["c"], view["d"]}) == 3  # 1 m away; 45 degrees turned


def test_creased_tells_an_inside_corner_from_an_outside_one():
    # Inside: a floor cell (normal up) beside a wall cell (normal toward the room, +x). Outside: a box's top beside its
    # side (normal -x).
    points = np.array([[0.02, 0, 0], [0, 0, 0.02], [0.02, 0, 0], [0, 0, -0.02]], float)
    normals = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 1], [-1, 0, 0]], float)
    assert A.creased(points, normals, np.array([0, 2]), np.array([1, 3])).tolist() == [True, False]


def _masks(nested: list[list[int]]) -> A.Masks:
    """Masks with only the per-frame nesting bits the votes read."""
    return A.Masks([], np.zeros(0, int), np.zeros(0, int), [], [np.array(n, np.uint64) for n in nested], [])


def test_pair_votes_one_apart_and_a_part_in_its_whole():
    # Frame 0: one mask holds both. Frame 1: two masks, not nested, one each. Frame 2: a whole holds both and a part
    # holds unit 0 alone (nested): no evidence.
    bits = np.array([[0b1, 0b01, 0b11], [0b1, 0b10, 0b01]], np.uint64)
    masks = _masks([[0b1], [0b01, 0b10], [0b11, 0b11]])
    a, b = np.array([0]), np.array([1])

    def votes(columns, nested, views):
        ones, aparts = A.pair_votes(bits[:, columns], _masks(nested), np.array(views), a, b)
        return ones.tolist(), aparts.tolist()

    assert votes([0], [[0b1]], [0]) == ([1], [0])
    assert votes([1], [[0b01, 0b10]], [0]) == ([0], [1])
    assert votes([2], [[0b11, 0b11]], [0]) == ([0], [0])
    # Frames 0 and 1 in one viewpoint tie: it says nothing; in two viewpoints, one says one and the other apart.
    assert A.pair_votes(bits[:, :2], masks, np.array([0, 0]), a, b)[0].tolist() == [0]
    assert votes([0, 1], [[0b1], [0b01, 0b10]], [0, 1]) == ([1], [1])
    # Frame 0 twice and frame 1 once in one viewpoint: its majority says one.
    twice = np.array([[0b1, 0b1, 0b01], [0b1, 0b1, 0b10]], np.uint64)
    assert A.pair_votes(twice, _masks([[0b1], [0b1], [0b01, 0b10]]), np.array([0, 0, 0]), a, b)[0].tolist() == [1]


def test_an_apart_weighs_what_the_agreement_rule_says():
    assert A.apart_weight() == I.AGREE_SHARE / (1 - I.AGREE_SHARE)
    # Nine viewpoints saying one against one saying apart hold the pair at exactly zero; ten hold it together.
    assert A.weigh(np.array([9, 10]), np.array([1, 1])).round(9).tolist() == [0.0, 1.0]


def test_contract_merges_the_heaviest_first_and_adds_weights():
    pairs = np.array([[0, 1], [1, 2], [2, 3], [0, 2]])
    root, _ = A.contract(4, pairs, np.array([2.0, -1.0, 1.0, 0.5]))
    assert root.tolist() == [0, 0, 2, 2]  # 0-1 first; then {0,1}-2 sums -0.5 and stays apart; 2-3 merges
    root, left = A.contract(3, np.array([[0, 1], [1, 2], [0, 2]]), np.array([1.0, 1.0, -1.5]))
    assert root.tolist() == [0, 0, 2] and left[0] == {2: -0.5}  # the tie to the lower pair, then 1 - 1.5


def _square(x0: float, n: int = 10) -> np.ndarray:
    """A flat square of cells on the 2 cm grid at z = 0, `n` a side, from x = `x0`."""
    a, b = np.mgrid[0:n, 0:n]
    return np.c_[x0 + a.ravel() * 0.02, b.ravel() * 0.02, np.zeros(n * n)]


def _scene(masks_by_frame: dict[str, list[range]], frames: list, points: np.ndarray, normals: np.ndarray):
    lifted = [(I.Segment(f, k, "", len(c)), frozenset(c)) for f, ms in masks_by_frame.items() for k, c in enumerate(ms)]
    visible = {f: frozenset(range(len(points))) for f in masks_by_frame}
    label, _, _ = A.cluster(points, normals, lifted, visible, frames)
    return label


def test_a_viewpoint_that_cuts_a_surface_keeps_it_two_unless_many_more_hold_it_whole():
    points = np.r_[_square(0.0), _square(0.2)]  # two halves of one flat surface, touching
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    left, right, whole = range(100), range(100, 200), range(200)
    frames = [_frame(f"f{k}", 1.0 * k) for k in range(11)]
    two_hold = {"f0": [left, right], "f1": [whole], "f2": [whole]}
    label = _scene(two_hold, frames[:3], points, normals)
    assert len(set(label.tolist())) == 2  # an apart weighs nine ones
    ten_hold = {"f0": [left, right]} | {f"f{k}": [whole] for k in range(1, 11)}
    label = _scene(ten_hold, frames, points, normals)
    assert len(set(label.tolist())) == 1 and label.min() == 0
    label = _scene({"f1": [whole]}, frames[1:2], points, normals)
    assert len(set(label.tolist())) == 1


def test_a_burst_votes_once_by_its_frames_majority():
    # Three near-identical frames, two holding the surface whole and one cutting it: one viewpoint, saying one. Counted
    # frame by frame, as the linking does, the cut alone would keep it two.
    points = np.r_[_square(0.0), _square(0.2)]
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    left, right, whole = range(100), range(100, 200), range(200)
    frames = [_frame("b1", 0.0), _frame("b2", 0.03), _frame("b3", 0.06)]
    label = _scene({"b1": [whole], "b2": [whole], "b3": [left, right]}, frames, points, normals)
    assert len(set(label.tolist())) == 1


def test_a_vase_inside_the_sideboards_mask_stays_apart_across_its_crease():
    # The sideboard's top (normal up) and the vase's side standing at its edge (normal -x): a concave crease.
    top = _square(0.0, 20)
    a, b = np.mgrid[0:20, 0:20]
    side = np.c_[np.full(400, 0.40), a.ravel() * 0.02, 0.02 + b.ravel() * 0.02]
    points = np.r_[top, side]
    normals = np.r_[np.tile([0.0, 0.0, 1.0], (400, 1)), np.tile([-1.0, 0.0, 0.0], (400, 1))]
    whole, vase = range(800), range(400, 800)
    frames = [_frame("f1", 0.0), _frame("f2", 1.0)]

    def two(label):
        return len(set(label[:400].tolist())) == 1 and len(set(label[400:].tolist())) == 1 and label[0] != label[400]

    # Each frame holds the vase in its own mask inside the sideboard's: nested, no evidence; the crease keeps them two.
    assert two(_scene({"f1": [whole, vase], "f2": [whole, vase]}, frames, points, normals))
    # One viewpoint's mask over both against the crease: a tie, so they stay two; two viewpoints' masks outweigh it.
    assert two(_scene({"f1": [whole]}, frames[:1], points, normals))
    label = _scene({"f1": [whole], "f2": [whole]}, frames, points, normals)
    assert len(set(label.tolist())) == 1


def test_pieces_that_do_not_touch_join_where_a_mask_holds_both():
    points = np.r_[_square(0.0), _square(0.5)]  # 30 cm apart: the middle hidden
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    frames = [_frame("f1", 0.0), _frame("f2", 1.0)]
    label = _scene({"f1": [range(200)], "f2": [range(100), range(100, 200)]}, frames, points, normals)
    assert len(set(label.tolist())) == 2  # one viewpoint says one, one says apart: apart weighs more
    label = _scene({"f1": [range(200)]}, frames[:1], points, normals)
    assert len(set(label.tolist())) == 1
