"""SAM masks placed by the geometry: masks round trip, prompts land inside uncovered regions and stop when covered,
cells project where the LiDAR agrees; and the instance stage links masks by agreement across views, not by label."""

import numpy as np

from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.stages import instances as I
from aomma.stages import masks as MK


def test_frame_masks_round_trip(tmp_path):
    masks = np.zeros((2, 5, 7), bool)
    masks[0, 1:3, 2:4] = True
    masks[1, 4, 6] = True
    MK.FrameMasks(masks, np.array([[2, 1], [6, 4]]), 3, 1.5).write(tmp_path)
    back = MK.FrameMasks.read(tmp_path)
    assert (back.masks == masks).all() and back.points.tolist() == [[2, 1], [6, 4]] and back.prompts == 3
    MK.FrameMasks(np.zeros((0, 5, 7), bool), np.zeros((0, 2), int), 0, 0.0).write(tmp_path)
    assert MK.FrameMasks.read(tmp_path).masks.shape == (0, 5, 7)


def _things() -> np.ndarray:
    things = np.zeros((100, 120), bool)
    things[10:40, 10:50] = True  # a large thing
    things[60:80, 70:90] = True  # a smaller one
    things[90:95, 5:10] = True  # a fringe under MIN_REGION_PX
    return things


def test_points_sit_inside_regions_largest_first():
    points = MK.next_points(_things(), 5)
    assert len(points) == 2
    (x0, y0), (x1, y1) = points
    assert 10 <= y0 < 40 and 10 <= x0 < 50 and 60 <= y1 < 80 and 70 <= x1 < 90


def test_prompting_stops_once_things_are_covered_or_unanswered():
    things = _things()
    regions, _ = __import__("scipy").ndimage.label(things)

    def sam(points):
        return [regions == regions[y, x] for x, y in points]

    found = MK.prompt_frame(things, sam)
    assert len(found.masks) == 2 and found.prompts == 2
    silent = MK.prompt_frame(things, lambda points: [None for _ in points])
    assert len(silent.masks) == 0 and silent.prompts == 2  # each region asked once, then marked done


def test_a_region_holding_two_things_is_asked_again_for_the_second():
    things = np.zeros((100, 120), bool)
    things[10:40, 10:50] = True  # a sideboard ...
    things[10:40, 50:70] = True  # ... and a vase touching it: one region of thing pixels

    def sam(points):
        out = []
        for x, y in points:
            mask = np.zeros_like(things)
            if x < 50:
                mask[10:40, 10:50] = True
            else:
                mask[10:40, 50:70] = True
            out.append(mask)
        return out

    found = MK.prompt_frame(things, sam)
    assert len(found.masks) == 2 and found.masks.any(0)[things].all()


class _Frame:
    """A camera at the run's origin with the run's axes (its pose in the scan is the run-to-scan turn), so it looks down
    the run's -z; 100x80 px, focal 100 px."""
    name = "f"
    intrinsics = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 40.0, "width": 100, "height": 80}
    camera_to_world = VENUE_RUN_TO_SCAN.copy()


def test_cells_mark_pixels_only_where_the_lidar_agrees():
    cells = np.array([[0.0, 0.0, -2.0], [0.5, 0.0, -2.0]])  # 2 m ahead: centre, and 25 px to the right
    depth = np.full((80, 100), 2.0)
    marked = MK.thing_pixels(cells, _Frame(), (100, 80), depth)
    assert marked[40, 50] and marked[40, 75] and not marked[10, 10]
    behind = MK.thing_pixels(cells, _Frame(), (100, 80), np.full((80, 100), 1.0))  # LiDAR sees a nearer surface
    assert not behind.any()


def _seg(frame: str, n: int, cells) -> tuple:
    cells = frozenset(cells)
    return (I.Segment(frame, n, "", len(cells)), cells)


def test_masks_link_by_views_and_a_mask_over_two_things_is_dropped():
    a, b = range(0, 100), range(100, 200)
    lifted = [_seg("f1", 0, a), _seg("f1", 1, b),
              _seg("f2", 0, range(0, 60)), _seg("f2", 1, b),
              _seg("f3", 0, list(a) + list(b))]  # f3 shows the two things as one mask
    visible = {"f1": frozenset(range(200)), "f2": frozenset(list(range(0, 60)) + list(b)), "f3": frozenset(range(200))}
    assert I.undersegmented(lifted, visible) == {4}
    kept = lifted[:4]
    groups = I.link_by_views(kept, visible)
    assert groups[0] == groups[2] and groups[1] == groups[3] and groups[0] != groups[1]
    # Without dropping it, the merged mask joins a and b only in f3, 1 of the 3 frames whose masks hold both: apart.
    groups = I.link_by_views(lifted, visible)
    assert groups[0] != groups[1]


def test_sam_asker_sends_one_node_and_reads_a_mask_per_point_in_order():
    import io
    import json

    from PIL import Image

    from aomma.stages.masks import sam_asker

    width, height = 8, 6
    pictures = []
    for x in (1, 5, None):  # two masks each holding a column, then an empty one
        mask = np.zeros((height, width), np.uint8)
        if x is not None:
            mask[:, x] = 255
        buffer = io.BytesIO()
        Image.fromarray(mask).save(buffer, format="PNG")
        pictures.append(buffer.getvalue())

    class Comfy:
        def run(self, workflow, label=""):
            self.workflow = workflow
            return {"out": {"images": [{"filename": str(n)} for n in range(len(pictures))]}}

        def fetch(self, file):
            return pictures[int(file["filename"])]

    comfy = Comfy()
    found = sam_asker(comfy, "frame.jpg", (width, height))([(1, 2), (5, 3), (7, 0)])
    assert json.loads(comfy.workflow["points"]["inputs"]["value"]) == [[1, 2], [5, 3], [7, 0]]
    assert comfy.workflow["segment"]["class_type"] == "AommaSAM3Points"
    assert found[0][:, 1].all() and found[0].sum() == height
    assert found[1][:, 5].all() and found[1].sum() == height
    assert found[2] is None


def test_masks_are_kept_only_when_asked_from_the_same_pixels_and_numbers(tmp_path, monkeypatch):
    # A copied run whose shell moved prompts at other pixels, and one trying another prompting number asks with other
    # numbers: each has another key, so `build` asks its masks again rather than keep the baseline's.
    from aomma.stages import masks as MK

    things = np.zeros((8, 10), bool)
    things[2:5, 3:7] = True
    key = MK.inputs_key(things)
    moved = things.copy()
    moved[6, 1] = True
    assert MK.inputs_key(things) == key and MK.inputs_key(moved) != key
    monkeypatch.setattr(MK, "MIN_REGION_PX", MK.MIN_REGION_PX + 1)
    assert MK.inputs_key(things) != key
    found = MK.FrameMasks(np.zeros((1, 8, 10), bool), np.array([[1, 2]]), 1, 0.1, key)
    found.write(tmp_path)
    assert MK.FrameMasks.read(tmp_path).key == key


def test_the_jpeg_placebo_sends_another_encoding_and_asks_again(monkeypatch):
    # Masks asked at 95 keep the key they had before the encoding was keyed; under the placebo the frame goes at 94
    # and the key differs, so a copy's masks are asked again rather than kept.
    from aomma.stages import masks as MK

    things = np.zeros((8, 10), bool)
    things[2:5, 3:7] = True
    key = MK.inputs_key(things)
    assert MK.upload_quality() == 95
    monkeypatch.setattr(MK, "PLACEBO_JPEG", True)
    assert MK.upload_quality() == 94 and MK.inputs_key(things) != key


def test_a_frames_duplicate_masks_no_longer_speak_against_their_own_link():
    # Frame f1 answered twice about one thing (masks A and A', each holding the other), frame f2 once. Kept apart, f1
    # holds each in its own mask and so speaks against linking them: 1 frame of 2 agrees, under AGREE_SHARE. Folded,
    # f1 has one segment and f2 links to it.
    thing = frozenset(range(100))
    again = frozenset(range(5, 102))
    lifted_f1 = [(I.Segment("f1", 0, "", len(thing)), thing), (I.Segment("f1", 1, "", len(again)), again)]
    lifted_f2 = [(I.Segment("f2", 0, "", len(thing)), thing)]
    visible = {"f1": thing | again, "f2": thing | again}
    apart = I.link_by_views(lifted_f1 + lifted_f2, visible)
    assert len(set(apart)) > 1
    folded = I.fold_duplicates(lifted_f1)
    assert len(folded) == 1 and folded[0][1] == thing | again
    assert len(set(I.link_by_views(folded + lifted_f2, visible))) == 1
    # A mask inside a larger one that does not hold it back stays its own.
    cushion = frozenset(range(20))
    assert len(I.fold_duplicates([(I.Segment("f1", 0, "", 100), thing), (I.Segment("f1", 1, "", 20), cushion)])) == 2


def test_a_pixel_lifted_to_the_world_projects_back_onto_itself():
    # One projection written in several places: fusion lifts pixels (`fuse.frame_points`), the instance stage finds
    # which cells a frame sees (`instances.visible_cells`), the mask stage projects cells back (`masks.thing_pixels`).
    # A turned and shifted camera, portrait intrinsics with an off-centre principal point, and a map at half the
    # intrinsics' size: any axis, scale or half-pixel slip moves the pixel off itself.
    from scipy.spatial.transform import Rotation

    from aomma.stages import fuse as F

    class Frame:
        name = "f"
        intrinsics = {"fx": 210.0, "fy": 205.0, "cx": 101.0, "cy": 133.0, "width": 192, "height": 256}
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [20, -35, 10], degrees=True).as_matrix()
        pose[:3, 3] = [0.7, -1.2, 1.5]
        camera_to_world = VENUE_RUN_TO_SCAN @ pose  # in the scan's world, as captures give it

        def __init__(self, depth):
            self.depth = depth

        def upsampled_depth(self, size):
            assert size == (self.depth.shape[1], self.depth.shape[0])
            return self.depth

    size = (96, 128)
    for u, v, d in ((10, 20, 1.3), (70, 100, 2.9), (48, 64, 0.8)):
        depth = np.full((size[1], size[0]), d)  # a wall square to the camera, every pixel measured
        frame = Frame(depth)
        i = frame.intrinsics
        k = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
        lifted, _ = F.frame_points(depth, np.ones_like(depth, bool), k, (i["width"], i["height"]), Frame.pose)
        points = lifted[[v * size[0] + u]]  # row-major, every pixel kept
        marked = MK.thing_pixels(points, frame, size, depth)
        assert marked[v, u]
        index = {tuple(key): 0 for key in I._keys(points)}
        assert I.visible_cells(frame, size, index) == frozenset({0})


def _slab(x0: float, x1: float, z: float = 0.0) -> np.ndarray:
    """Cells on a 2 cm grid filling a flat patch from x0 to x1 (metres), 20 cm deep, at height z."""
    xs = np.arange(x0, x1, 0.02)
    ys = np.arange(0.0, 0.2, 0.02)
    return np.array([[x, y, z] for x in xs for y in ys])


def _pieces(*slabs):
    """Points, normals (up), and one lifted segment per slab (frame f<n>), each its own group."""
    points = np.concatenate(slabs)
    starts = np.cumsum([0, *[len(s) for s in slabs]])
    lifted = [(I.Segment(f"f{n}", 0, "", int(starts[n + 1] - starts[n])), frozenset(range(starts[n], starts[n + 1])))
              for n in range(len(slabs))]
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return points, normals, lifted, list(range(len(slabs)))


def test_touching_pieces_no_frame_saw_together_merge_across_a_smooth_join():
    # Two halves of one flat top, each seen by its own frame only: touching along 10 cells, normals the same.
    points, normals, lifted, groups = _pieces(_slab(0.0, 0.3), _slab(0.3, 0.6))
    visible = {"f0": lifted[0][1], "f1": lifted[1][1]}
    assert len(set(I.merge_touching(points, normals, lifted, groups, visible))) == 1


def test_a_concave_crease_keeps_unseen_pieces_apart():
    # A vase standing on a sideboard: the vase's side faces sideways, the sideboard's top up, meeting in a crease.
    top = _slab(0.0, 0.4)
    side = np.array([[0.2, y, 0.02 + dz] for dz in np.arange(0.0, 0.2, 0.02) for y in np.arange(0, 0.2, 0.02)])
    points, normals, lifted, groups = _pieces(top, side)
    normals[len(top):] = [-1.0, 0.0, 0.0]  # facing away from the vase's inside, toward -x
    visible = {"f0": lifted[0][1], "f1": lifted[1][1]}
    near = np.flatnonzero(np.abs(points[: len(top), 0] - 0.2) < 0.05)  # the top's cells where the vase stands
    angle, merges = I.join_turn(points, normals, near, np.arange(len(top), len(top) + 10))
    assert angle > I.SMOOTH_DEG and not merges  # a 90 degree crease, the vase's foot below its side's normal
    assert len(set(I.merge_touching(points, normals, lifted, groups, visible))) == 2


def test_a_frame_holding_touching_pieces_in_two_masks_keeps_them_apart():
    points, normals, lifted, groups = _pieces(_slab(0.0, 0.3), _slab(0.3, 0.6))
    both = lifted[0][1] | lifted[1][1]
    # Frame f2 sees both and holds each in a mask of its own.
    lifted += [(I.Segment("f2", 0, "", len(lifted[0][1])), lifted[0][1]),
               (I.Segment("f2", 1, "", len(lifted[1][1])), lifted[1][1])]
    groups = groups + [0, 1]
    visible = {"f0": lifted[0][1], "f1": lifted[1][1], "f2": both}
    assert len(set(I.merge_touching(points, normals, lifted, groups, visible))) == 2
    # A frame seeing both inside one mask, or one mask inside the other, does not keep them apart.
    lifted[3] = (I.Segment("f2", 1, "", len(both)), both)
    assert len(set(I.merge_touching(points, normals, lifted, groups, visible))) == 1


def test_a_chain_cannot_join_what_a_frame_keeps_apart():
    # A, B, C in a row, each touching the next; frame f3 sees A and C and holds them in two masks. A and B merge
    # (most contact first), then the merged A+B against C is vetoed by f3.
    a, b, c = _slab(0.0, 0.3), _slab(0.3, 0.5), _slab(0.5, 0.8)
    points, normals, lifted, groups = _pieces(a, b, c)
    cells_a, cells_c = lifted[0][1], lifted[2][1]
    lifted += [(I.Segment("f3", 0, "", len(cells_a)), cells_a), (I.Segment("f3", 1, "", len(cells_c)), cells_c)]
    groups = groups + [0, 2]
    visible = {"f0": cells_a, "f1": lifted[1][1], "f2": cells_c, "f3": cells_a | cells_c}
    merged = I.merge_touching(points, normals, lifted, groups, visible)
    assert merged[0] == merged[1] and merged[0] != merged[2]


def test_a_frame_showing_one_piece_split_keeps_touching_pieces_apart():
    # Frame f2 sees both halves: A in one mask, B across two masks with neither holding it (SAM split it there).
    points, normals, lifted, groups = _pieces(_slab(0.0, 0.3), _slab(0.3, 0.6))
    b = sorted(lifted[1][1])
    b1, b2 = frozenset(b[: len(b) // 2]), frozenset(b[len(b) // 2:])
    lifted += [(I.Segment("f2", 0, "", len(lifted[0][1])), lifted[0][1]),
               (I.Segment("f2", 1, "", len(b1)), b1), (I.Segment("f2", 2, "", len(b2)), b2)]
    groups = groups + [0, 1, 1]
    visible = {"f0": lifted[0][1], "f1": lifted[1][1], "f2": lifted[0][1] | lifted[1][1]}
    assert len(set(I.merge_touching(points, normals, lifted, groups, visible))) == 2


def test_pieces_part_a_vase_from_the_sideboard_at_its_crease_and_keep_a_flush_door():
    a, b = np.mgrid[0:10, 0:10]
    top = np.c_[a.ravel() * 0.02, b.ravel() * 0.02, np.zeros(100)]  # the sideboard's top, facing up
    side = np.c_[np.full(100, 0.20), a.ravel() * 0.02, 0.02 + b.ravel() * 0.02]  # the vase's side, facing -x
    normals = np.r_[np.tile([0.0, 0.0, 1.0], (100, 1)), np.tile([-1.0, 0.0, 0.0], (100, 1))]
    piece = MK.pieces(np.r_[top, side], normals)
    assert len(set(piece[:100])) == 1 and len(set(piece[100:])) == 1 and piece[0] != piece[100]
    door = np.c_[0.20 + a.ravel() * 0.02, b.ravel() * 0.02, np.zeros(100)]  # flush beside the top: one surface
    piece = MK.pieces(np.r_[top, door], np.tile([0.0, 0.0, 1.0], (200, 1)))
    assert len(set(piece)) == 1


def test_inside_points_ask_each_piece_no_prompt_landed_on():
    things = np.zeros((100, 120), bool)
    things[10:40, 10:70] = True
    shown = np.full(things.shape, -1)
    shown[10:40, 10:50] = 0  # the sideboard, asked already
    shown[10:40, 50:70] = 1  # the vase inside the sideboard's mask
    shown[60:62, 0:5] = 2  # a sliver, under MIN_REGION_PX
    found = MK.inside_points(shown, things, [(20, 20)], 10)
    assert len(found) == 1 and shown[found[0][1], found[0][0]] == 1
    assert MK.inside_points(shown, things, [(20, 20), (60, 20)], 10) == []


def test_a_mask_over_two_things_is_followed_by_a_prompt_for_the_one_inside():
    things = np.zeros((100, 120), bool)
    things[10:40, 10:70] = True
    shown = np.full(things.shape, -1)
    shown[10:40, 10:50] = 0
    shown[10:40, 50:70] = 1

    def sam(points):
        out = []
        for x, y in points:
            mask = np.zeros_like(things)
            if x < 50:
                mask[10:40, 10:70] = True  # SAM takes the vase in with the sideboard
            else:
                mask[10:40, 50:70] = True
            out.append(mask)
        return out

    assert len(MK.prompt_frame(things, sam).masks) == 1  # covered at once: the vase is never asked about
    found = MK.prompt_frame(things, sam, shown)
    assert len(found.masks) == 2 and found.prompts == 2 and found.masks[1][things].sum() == 30 * 20


def test_the_second_pass_enters_the_masks_key_only_when_on(monkeypatch):
    things = np.zeros((8, 10), bool)
    things[2:5, 3:7] = True
    key = MK.inputs_key(things)
    monkeypatch.setattr(MK, "PROMPT_INSIDE", True)
    assert MK.inputs_key(things) != key


def test_a_mask_holds_together_over_one_surface_but_not_across_a_jump_in_depth():
    depth = np.full((20, 30), 2.0)
    depth[:, 15:] = 3.0  # a step back of a metre
    mask = np.zeros((20, 30), bool)
    mask[5:15, 2:12] = True
    assert MK.holds_together(mask, depth)
    mask[5:15, 12:28] = True  # now half of it lies on the far surface
    assert not MK.holds_together(mask, depth)
    depth[:, 15:] = np.nan  # unsure LiDAR says nothing either way: what is sure is one surface
    assert MK.holds_together(mask, depth)


def test_whole_keeps_the_largest_candidate_that_holds_together_off_the_shell():
    things = np.zeros((20, 30), bool)
    things[:, :20] = True  # the wall from x = 20 is shell
    depth = np.full((20, 30), 2.0)
    depth[:, 10:20] = 2.05  # the object's other part, within the LiDAR's 5%
    part = np.zeros((20, 30), bool)
    part[5:15, 2:8] = True
    thing = np.zeros((20, 30), bool)
    thing[5:15, 2:18] = True
    onto_wall = np.zeros((20, 30), bool)
    onto_wall[5:15, 2:30] = True
    elsewhere = np.zeros((20, 30), bool)
    elsewhere[0:3, 25:29] = True
    assert MK.whole((4, 10), [part, thing, onto_wall, elsewhere], things, depth) is thing
    assert MK.whole((4, 10), [part, None, onto_wall, elsewhere], things, depth) is part  # none better: SAM's own
    assert MK.whole((4, 10), [part, elsewhere, None, None], things, depth) is part  # a mask missing its point is out


def test_the_asker_reads_four_masks_a_point_and_keeps_the_chosen_one():
    import io

    from PIL import Image

    width, height = 8, 6
    pictures = []
    for x in (1, 2, 3, 4, 5, 6, 7, 0):  # a point's chosen mask and three candidates, twice
        mask = np.zeros((height, width), np.uint8)
        mask[:, x] = 255
        buffer = io.BytesIO()
        Image.fromarray(mask).save(buffer, format="PNG")
        pictures.append(buffer.getvalue())

    class Comfy:
        def run(self, workflow, label=""):
            self.workflow = workflow
            return {"out": {"images": [{"filename": str(n)} for n in range(len(pictures))]}}

        def fetch(self, file):
            return pictures[int(file["filename"])]

    comfy = Comfy()
    seen = []

    def choose(point, masks):
        seen.append((point, len(masks)))
        return masks[-1]

    found = MK.sam_asker(comfy, "frame.jpg", (width, height), choose)([(1, 2), (5, 3)])
    assert comfy.workflow["segment"]["inputs"]["candidates"] is True
    assert seen == [((1, 2), 4), ((5, 3), 4)]
    assert found[0][:, 4].all() and found[1][:, 0].all()


def test_whole_candidates_enter_the_masks_key_only_when_on(monkeypatch):
    things = np.zeros((8, 10), bool)
    things[2:5, 3:7] = True
    key = MK.inputs_key(things)
    monkeypatch.setattr(MK, "WHOLE_CANDIDATES", True)
    assert MK.inputs_key(things) != key


def _png(mask: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_word_asker_reads_each_match_with_its_noun_and_drops_empty_ones():
    width, height = 8, 6
    chair, mug, empty = (np.zeros((height, width), bool) for _ in range(3))
    chair[1:4, 1:3] = True
    mug[4:6, 5:7] = True
    pictures = [_png(chair), _png(mug), _png(empty)]
    matches = [{"word": "chair", "score": 0.9, "box": [1, 1, 3, 4]}, {"word": "mug", "score": 0.6, "box": [5, 4, 7, 6]},
               {"word": "mug", "score": 0.55, "box": [0, 0, 1, 1]}]

    class Comfy:
        def run(self, workflow, label=""):
            self.workflow = workflow
            return {"segment": {"text": [__import__("json").dumps(matches)]},
                    "out": {"images": [{"filename": str(n)} for n in range(len(pictures))]}}

        def fetch(self, file):
            return pictures[int(file["filename"])]

    comfy = Comfy()
    found = MK.word_asker(comfy, "frame.jpg", (width, height))(["chair", "mug"])
    assert comfy.workflow["segment"]["class_type"] == "AommaSAM3Words"
    assert comfy.workflow["segment"]["inputs"]["threshold"] == MK.WORD_THRESHOLD
    assert [(w, s) for _, w, s in found] == [("chair", 0.9), ("mug", 0.6)]
    assert (found[0][0] == chair).all() and (found[1][0] == mug).all()
    assert MK.word_asker(comfy, "frame.jpg", (width, height))([]) == []


def test_named_masks_follow_the_point_masks_each_at_its_innermost_sure_pixel(tmp_path):
    h, w = 10, 12
    point_mask = np.zeros((1, h, w), bool)
    point_mask[0, 0:3, 0:3] = True
    found = MK.FrameMasks(point_mask, np.array([[1, 1]]), 4, 2.0, "key")
    table = np.zeros((h, w), bool)
    table[2:9, 2:11] = True  # its middle, (6, 5), is the farthest from its edge
    depth = np.full((h, w), 1.0)
    depth[5, 6] = np.nan  # no LiDAR there: the point moves to a sure pixel as deep inside
    named = MK.named_masks(found, lambda words: [(table, words[0], 0.8)], ["table"], depth)
    assert named.masks.shape == (2, h, w) and (named.masks[0] == point_mask[0]).all() and (named.masks[1] == table).all()
    assert named.points[0].tolist() == [1, 1] and named.words == ["", "table"] and named.prompts == 4
    x, y = named.points[1]
    assert table[y, x] and np.isfinite(depth[y, x]) and min(x - 2, 10 - x, y - 2, 8 - y) == 3
    named.write(tmp_path)
    back = MK.FrameMasks.read(tmp_path)
    assert back.words == ["", "table"] and back.word_of(1) == "table" and back.key == "key"
    # No match: the point masks as they were, written as before (no words kept).
    alone = MK.named_masks(MK.FrameMasks(point_mask, np.array([[1, 1]]), 4, 2.0), lambda words: [], ["sofa"], depth)
    alone.write(tmp_path)
    assert MK.FrameMasks.read(tmp_path).words == [] and alone.word_of(0) == ""


def test_named_prompts_enter_the_masks_key_with_their_nouns_only_when_on(monkeypatch):
    things = np.zeros((8, 10), bool)
    things[2:5, 3:7] = True
    key = MK.inputs_key(things)
    assert MK.inputs_key(things, ["chair"]) == key  # off: the nouns change nothing
    monkeypatch.setattr(MK, "NAMED_PROMPTS", True)
    assert MK.inputs_key(things, ["chair"]) != key
    assert MK.inputs_key(things, ["chair"]) != MK.inputs_key(things, ["chair", "mug"])
