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
