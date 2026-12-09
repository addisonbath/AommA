import json

import numpy as np
from PIL import Image

from aomma.vlm.ledger import Ledger
from aomma.stages import wallconfirm
from aomma.stages.wallconfirm import lies_level, not_upright


def _level(h=40, w=60, z=-0.8):
    """A level surface seen from above: x across, y down the image, every point at the same height."""
    ys, xs = np.mgrid[0:h, 0:w] * 0.01
    return np.dstack([xs, ys, np.full((h, w), z)])


def _upright(h=40, w=60, y=2.0):
    """A wall facing the camera: x across, z up the image, every point at the same distance."""
    zs, xs = np.mgrid[0:h, 0:w] * 0.01
    return np.dstack([xs, np.full((h, w), y), 1.5 - zs])


def test_a_level_surface_is_not_upright_and_a_wall_is():
    whole = np.ones((40, 60), bool)
    assert lies_level(whole, not_upright(_level()))
    assert not lies_level(whole, not_upright(_upright()))


def test_unmeasured_pixels_do_not_count_either_way():
    world = _upright()
    world[:30] = np.nan  # most of the piece has no depth; the measured rest is upright
    assert not lies_level(np.ones((40, 60), bool), not_upright(world))


class _NoAsking:
    def ask(self, *args, **kwargs):
        raise AssertionError("a level piece must not be asked about")


def test_on_a_level_piece_the_survey_called_wall_leaves_the_walls_unasked(tmp_path, monkeypatch):
    monkeypatch.setattr(wallconfirm, "WALLS_UPRIGHT", True)
    (tmp_path / "survey.json").write_text(json.dumps({"room_type": "room"}))
    world = _level()
    wall = np.ones(world.shape[:2], bool)
    edited = wallconfirm.confirm(tmp_path, Image.new("RGB", (60, 40)), world, np.array([0.3, 0.2, 0.0]),
                                 {"main_wall": wall}, np.zeros_like(wall), _NoAsking(), Ledger(tmp_path / "u.jsonl", 10))
    # Pieces are opened before they are judged, so a thin border stays, as it does when the VLM answers thing.
    assert edited["main_wall"].mean() < 0.05
    report = json.loads((tmp_path / "wall_confirm.json").read_text())
    assert [p["answer"] for p in report["pieces"]] == ["not upright"]
