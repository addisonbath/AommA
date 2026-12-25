from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.judges import meaningcheck
from aomma.stages import meaning as M
from aomma.stages import views as V


def _frame(name="f", width=200, height=100, at=(0.0, 0.0, 0.0)):
    """A camera at `at` in the scan's world looking down -z (+y up): in the run's +z-up world, along +y."""
    pose = np.eye(4)
    pose[:3, 3] = at
    return SimpleNamespace(name=name, camera_to_world=pose,
                           intrinsics={"fx": 100.0, "fy": 100.0, "cx": width / 2, "cy": height / 2, "width": width,
                                       "height": height})


def _run(points_scan: np.ndarray) -> np.ndarray:
    scan_to_run = np.linalg.inv(VENUE_RUN_TO_SCAN)
    return points_scan @ scan_to_run[:3, :3].T + scan_to_run[:3, 3]


def test_project_straight_ahead_and_off_axis():
    """A point 2 m ahead lands on the principal point; 0.2 m right and 0.1 m up at 2 m lands 10 px right, 5 px up."""
    frame = _frame()
    pixels, depth = V.project(_run(np.array([[0, 0, -2.0], [0.2, 0.1, -2.0]])), frame, (200, 100))
    assert np.allclose(pixels, [[100, 50], [110, 45]])
    assert np.allclose(depth, 2.0)


def test_project_scales_to_the_segmenting_size():
    pixels, _ = V.project(_run(np.array([[0.2, 0.1, -2.0]])), _frame(), (100, 50))
    assert np.allclose(pixels, [[55, 22.5]])


def test_seen_needs_the_lidar_near_the_cell():
    points = _run(np.array([[0, 0, -2.0], [0.2, 0, -2.0], [0, 0, 2.0]]))  # the last behind the camera
    lidar = np.full((100, 200), 2.0)
    lidar[:, 105:] = 1.0  # something measured in front of the second point
    assert V.seen_in(points, _frame(), (200, 100), lidar).tolist() == [True, False, False]


def test_choose_skips_a_near_copy_and_takes_another_side():
    best = V.View("a", 100, (1.0, 0.0, 0.0))
    copy = V.View("b", 90, (np.cos(np.radians(5)), np.sin(np.radians(5)), 0.0))
    side = V.View("c", 50, (0.0, 1.0, 0.0))
    assert [v.frame for v in V.choose([best, copy, side])] == ["a", "c"]
    assert [v.frame for v in V.choose([best, copy])] == ["a"]  # no near copy to fill the second place
    assert V.choose([]) == []


def test_outline_from_cells_has_no_gaps():
    """A 0.4 m square of 2 cm cells 1 m ahead spans 40 px at f=100: drawn at their size, one solid region."""
    grid = np.arange(-0.2, 0.2, 0.02) + 0.01
    x, y = np.meshgrid(grid, grid)
    cells = _run(np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.0)])
    segments = np.zeros((100, 200), np.int32)
    mask = V.outline_mask(segments, [], cells, _frame(), np.full((100, 200), 1.0))
    inside = mask[32:68, 82:118]
    assert inside.all()
    assert not mask[:25].any() and not mask[:, :75].any()


def test_outline_from_segments_is_their_pixels():
    segments = np.zeros((10, 10), np.int32)
    segments[2:4, 2:4] = 5
    segments[6:8, 6:8] = 6
    assert V.outline_mask(segments, [5], np.zeros((0, 3)), _frame(), np.zeros((10, 10))).sum() == 4


def test_crop_is_scaled_to_crop_px_and_outlined():
    photo = Image.new("RGB", (200, 100), (10, 10, 10))
    mask = np.zeros((100, 200), bool)
    mask[40:60, 90:110] = True
    out = V.crop(photo, mask)
    assert out.height == V.CROP_PX and out.width == V.CROP_PX  # a square mask with its margin: a square crop
    assert (np.asarray(out) == V.OUTLINE_RGB).all(-1).any()


def test_parse_takes_fenced_json_and_refuses_off_list():
    answer = M.parse('```json\n{"name": "white dishwasher", "kind": "dishwasher", "count": 1}\n```')
    assert (answer.name, answer.kind, answer.count) == ("white dishwasher", "dishwasher", 1)
    for bad in ('{"name": "lamp", "kind": "lamp", "count": 1}', '{"name": "cabinets", "kind": "cabinet", "count": 0}',
                "a cabinet", '{"name": "", "kind": "other", "count": 1}'):
        with pytest.raises(ValueError):
            M.parse(bad)


def test_prompt_names_every_kind():
    prompt = M.PROMPT.format(kinds=", ".join(f'"{k}"' for k in M.SCHEMA["properties"]["kind"]["enum"]))
    assert all(f'"{k}"' in prompt for k in (*M.ANNOTATED, "other", "room"))


def test_meanings_round_trip(tmp_path):
    found = M.Meanings("qwen4", 3, [M.Meaning(0, [M.Shown("f", 120)], "sofa", "sofa", 1, "{}"), M.Meaning(1, [])])
    found.write(tmp_path)
    assert M.Meanings.read(tmp_path) == found


def test_check_judges_held_objects_only():
    rows = [
        {"label": "cabinet", "verdict": "merged", "instance": 0},
        {"label": "cabinet", "verdict": "merged", "instance": 0},
        {"label": "chair", "verdict": "found", "instance": 1},
        {"label": "table", "verdict": "impure", "instance": 2},
        {"label": "sofa", "verdict": "found", "instance": 3},
        {"label": "sofa", "verdict": "split", "instance": 4},  # the instance stage's failure, not judged here
    ]
    kind = {0: "cabinet", 1: "stool", 2: "table", 3: None, 4: "sofa"}
    count = {0: 2, 1: 1, 2: 1, 3: None}
    label = {0: "cabinet", 1: "chair", 2: "desk", 3: "sofa"}
    out = meaningcheck.judge(rows, kind, count, label, Counter({"other": 2}))
    assert out["held"] == 5
    assert out["verdicts"] == {"right": 3, "wrong": 1, "unasked": 1}
    assert out["mask_label"] == {"right": 4, "wrong": 1}
    assert out["merged_counts"] == {"right": 1}
    assert out["by_label"]["chair"] == {"as stool": 1}
    assert out["in_no_box"] == {"other": 2}


def test_with_outline_held_an_instance_is_drawn_by_the_pixels_it_holds_else_by_its_masks_whole(monkeypatch):
    from aomma.stages.instances import Instance, Segment

    drawn = []
    monkeypatch.setattr(V, "views_of", lambda cells, frames, size, lidar: ["view"])
    monkeypatch.setattr(V, "choose", lambda views: [SimpleNamespace(frame="f")])
    monkeypatch.setattr(V, "crop", lambda photo, mask: drawn.append(mask.copy()))
    monkeypatch.setattr(V, "picture", lambda crops: b"png")
    masks = np.zeros((1, 2, 4), bool)
    masks[0, 0, :] = True  # its mask: the whole top row, spilling
    held = np.full((2, 4), -1)
    held[0, :2] = 5  # it holds the first two pixels
    frames = M.Frames({"f": None}, {"f": np.zeros((2, 4), int)}, {}, {"f": None}, {"f": masks}, {"f": held})
    instance = Instance(5, None, 10, [0, 0, 0], [0, 0, 0], [1, 1, 1], [Segment("f", 0, "", 10)])
    M.picture_of(instance, np.zeros((1, 3)), frames)
    monkeypatch.setattr(M, "OUTLINE_HELD", True)
    M.picture_of(instance, np.zeros((1, 3)), frames)
    held[:] = -1  # it holds nothing in the view: drawn by its masks whole
    M.picture_of(instance, np.zeros((1, 3)), frames)
    assert drawn[0].tolist() == masks[0].tolist()
    assert drawn[1].tolist() == [[True, True, False, False], [False] * 4]
    assert drawn[2].tolist() == masks[0].tolist()
