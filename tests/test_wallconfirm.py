import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from aomma.stages import wallconfirm


class FakeVLM:
    """Gives the answers it is handed, in turn."""

    def __init__(self):
        self.asked = 0

    def ask(self, image, prompt, schema, label=""):
        self.asked += 1
        return json.dumps({"what": "x", "answer": self.answers.pop(0)}), SimpleNamespace(seconds=1.0)


class FakeLedger:
    def check_budget(self):
        pass

    def record(self, *args):
        pass


def _room(h=120, w=160):
    """A room seen from (0, 0, 1.5): a back wall at y = 4 across the view, and a cabinet face at y = 3.4 in front of
    it over the middle third, below the top third. World points per pixel, z up."""
    xs = np.linspace(-2.0, 2.0, w)
    zs = np.linspace(2.4, 0.2, h)
    world = np.zeros((h, w, 3))
    world[..., 0] = xs[None, :]
    world[..., 1] = 4.0
    world[..., 2] = zs[:, None]
    cabinet = np.zeros((h, w), bool)
    cabinet[40:, w // 3: 2 * w // 3] = True
    world[cabinet, 1] = 3.4
    return world, cabinet


def test_pieces_split_where_depth_and_the_survey_agree_and_differ():
    survey = np.zeros((100, 100), bool)
    depth = np.zeros((100, 100), bool)
    survey[:, :60] = True
    depth[:, 40:] = True
    parts = sorted(part for part, _ in wallconfirm.pieces(survey, depth))
    assert parts == ["both", "depth_only", "survey_only"]


def test_a_piece_crossing_from_one_depth_wall_to_another_is_split_in_two():
    """A cabinet's side and the wall beside it, joined by a strip, one piece; given the depth wall each lies on, two."""
    survey = np.zeros((100, 100), bool)
    survey[:, 10:90] = True
    depth = survey.copy()
    which = np.full((100, 100), -1)
    which[:, 10:40] = 1
    which[:, 40:90] = 0
    assert len(wallconfirm.pieces(survey, depth)) == 1
    split = wallconfirm.pieces(survey, depth, which)
    assert len(split) == 2
    assert {int(np.unique(which[m])[0]) for _, m in split} == {0, 1}


def test_a_piece_called_a_thing_leaves_the_walls_and_one_depth_proposed_joins_its_wall(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "debug").mkdir(parents=True)
    (run / "survey.json").write_text(json.dumps({"room_type": "kitchen"}))
    world, cabinet = _room()
    h, w = cabinet.shape
    # The survey's wall box took in the cabinet's face and stopped short of the wall's right end.
    survey_wall = np.zeros((h, w), bool)
    survey_wall[:, : 2 * w // 3] = True
    # Depth's walls are given, so that the test is of the pieces and the edits, not of the line fit.
    which = np.full((h, w), -1)
    which[~cabinet] = 0
    monkeypatch.setattr(wallconfirm, "depth_walls", lambda world, eye, held: (which, ["the back wall"]))
    vlm = FakeVLM()
    # In `pieces` order: both (the wall above and beside the cabinet), depth only (the right end), survey only (the
    # cabinet's face).
    vlm.answers = ["wall", "wall", "thing"]
    held = np.zeros((h, w), bool)
    photo = Image.new("RGB", (w, h))

    edited = wallconfirm.confirm(run, photo, world, np.array([0.0, 0.0, 1.5]), {"back_wall": survey_wall}, held, vlm, FakeLedger())

    assert vlm.asked == 3
    # Each piece is cleaned (a morphological opening) before it is asked about, so a rim of 2 px stays.
    assert (edited["back_wall"] & cabinet).sum() < 0.1 * cabinet.sum()
    assert edited["back_wall"][:, -20:].mean() > 0.8  # the right end joined the back wall (less its cleaned rim)
    report = json.loads((run / "wall_confirm.json").read_text())
    assert [p["done"] for p in report["pieces"]] == ["nothing", "added to back_wall", "taken out of the walls"]
    assert (run / "masks" / "wall_confirm" / "rejected.png").exists()
    assert (run / "masks" / "wall_confirm" / "added_back_wall.png").exists()

    # Built again with the same masks, the answers are reused, not asked for again.
    vlm.asked = 0
    wallconfirm.confirm(run, photo, world, np.array([0.0, 0.0, 1.5]), {"back_wall": survey_wall}, held, vlm, FakeLedger())
    assert vlm.asked == 0


def test_depth_finds_the_back_wall_behind_a_cabinet():
    world, cabinet = _room()
    held = np.zeros(cabinet.shape, bool)
    which, walls = wallconfirm.depth_walls(world, np.array([0.0, 0.0, 1.5]), held)
    assert len(walls) == 1
    assert (which[~cabinet] == 0).mean() > 0.9
    assert (which[cabinet] == -1).mean() > 0.9


def test_a_spent_budget_stops_the_confirm_before_it_asks(tmp_path):
    import pytest

    from aomma.vlm.ledger import BudgetExceeded, Ledger

    ledger = Ledger(tmp_path / "usage.jsonl", 0)
    vlm = FakeVLM()
    with pytest.raises(BudgetExceeded):
        wallconfirm.ask(vlm, ledger, Image.new("RGB", (16, 12)), np.ones((12, 16), bool), "kitchen")
    assert vlm.asked == 0
