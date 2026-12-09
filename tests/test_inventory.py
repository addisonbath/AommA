import pytest

from aomma.stages import inventory
from aomma.stages.inventory import parse_inventory


def test_parse_tolerates_fences_bare_lists_and_bad_ids():
    reply = """```json
[
  {"id": "Photo Frame", "bbox_2d": [1, 2, 3, 4], "description": "a", "size_m": [0.2, 0.02, 0.25], "on": "shelf"},
  {"id": "photo-frame", "bbox_2d": [5, 6, 7, 8], "description": "b", "size_m": [0.2, 0.02, 0.25], "on": "shelf"},
  {"id": "shelf", "bbox_2d": [0, 0, 9, 9], "description": "c", "size_m": [1.5, 0.4, 0.8], "on": "floor"}
]
```"""
    inventory = parse_inventory(reply)
    assert [o.id for o in inventory.objects] == ["photo_frame", "photo_frame_2", "shelf"]
    assert inventory.objects[0].on == "shelf"
    assert inventory.objects[2].on == "floor"



def test_an_upside_down_box_is_refused_so_the_model_is_asked_again():
    # qwen4 once gave a box with y2 < y1, and drawing it crashed a run.
    with pytest.raises(ValueError, match="lantern: bbox_2d"):
        parse_inventory(_reply_ids(("picture", [60, 0, 530, 190]), ("lantern", [330, 500, 680, 140])))


def _reply_ids(*entries):
    return "[" + ",".join(
        f'{{"id": "{i}", "bbox_2d": {list(b)}, "description": "", "size_m": [0.1, 0.1, 0.1], "on": "floor"}}' for i, b in entries
    ) + "]"


def _reply(*boxes):
    return "[" + ",".join(
        f'{{"id": "thing", "bbox_2d": {list(b)}, "description": "", "size_m": [0.1, 0.1, 0.1], "on": "floor"}}' for b in boxes
    ) + "]"


def test_a_reply_wholly_on_a_0_to_1_scale_is_refused():
    # qwen4's large-items survey for one photo: three sensible boxes, every one in fractions of the image.
    with pytest.raises(ValueError, match="0-1000 scale"):
        parse_inventory(_reply([0.62, 0.02, 1.0, 0.49], [0.0, 0.3, 0.5, 0.93], [0.71, 0.44, 1.0, 1.0]))


def test_a_small_box_in_a_0_to_1000_reply_is_kept():
    # One box near the corner is not the 0-1 scale when another box shows the 0-1000 one.
    found = parse_inventory(_reply([0, 0, 1, 1], [100, 200, 300, 400])).objects
    assert [o.bbox_2d for o in found] == [(0, 0, 1, 1), (100, 200, 300, 400)]


def test_boxes_are_clamped_to_the_photo():
    found = parse_inventory(_reply([-4, 10, 1003.5, 990])).objects
    assert found[0].bbox_2d == (0.0, 10.0, 1000.0, 990.0)


def test_switched_off_boxes_are_taken_as_given(monkeypatch):
    monkeypatch.setattr(inventory, "BOXES_CHECKED", False)
    found = parse_inventory(_reply([0.33, 0.5, 0.68, 0.14])).objects
    assert found[0].bbox_2d == (0.33, 0.5, 0.68, 0.14)
