"""Failure groups: cells computed by hand on toy views, summing to the scorer's own capped mean."""

import json

import numpy as np
import pytest

from aomma.scoring import failures
from aomma.scoring.endtoend import _errors, reduce_render


def _view():
    """Eight pixels at 2 m: a wall drawn 1 cm off (close), 20 cm near (front), 30 cm far (behind), a box 80 cm far
    (behind, capped at 50), and two unbuilt (capped at 50 each); two pixels not trusted."""
    reference = np.full((1, 8), 2.0)
    rendered = np.array([[2.01, 1.80, 2.30, 2.80, np.inf, np.inf, 9.0, 9.0]])
    ids = np.array([[1, 1, 1, 2, 0, 0, 1, 1]])
    where = np.array([[True] * 6 + [False] * 2])
    return rendered, reference, where, ids, ["wall_1", "table"], {"wall_1": "wall", "table": "large"}


def test_cells_by_hand():
    rendered, reference, where, ids, names, kinds = _view()
    found = failures.cells(rendered, reference, where, ids, names, kinds)
    # Six trusted pixels: each cell is its errors' sum over 6, in cm.
    assert found == pytest.approx({"wall/close": 1 / 6, "wall/front": 20 / 6, "wall/behind": 30 / 6,
                                   "large/behind": 50 / 6, "none/unbuilt": 100 / 6})


def test_cells_sum_to_the_capped_mean():
    rng = np.random.default_rng(7)
    reference = rng.uniform(1, 5, (40, 50))
    rendered = reference + rng.normal(0, 0.3, reference.shape)
    rendered[rng.random(reference.shape) < 0.2] = np.inf
    ids = rng.integers(1, 4, reference.shape)
    where = rng.random(reference.shape) < 0.7
    found = failures.cells(rendered, reference, where, ids, ["a", "b", "c"], {"a": "wall", "b": "floor"})
    assert sum(found.values()) == pytest.approx(_errors(rendered, reference, where)[0])
    assert any(name.startswith("other/") for name in found)  # "c" is named by no file of the run


def test_reduce_ids_follows_the_scored_depth():
    # One 2x2 block: three pixels of part 1 at 2 m and one of part 2 at 3 m; the reduced depth is the median, 2 m.
    rendered = np.array([[2.0, 2.0], [2.0, 3.0]])
    ids = np.array([[1, 1], [1, 2]])
    reduced = reduce_render(rendered)
    assert failures.reduce_ids(ids, rendered, reduced).tolist() == [[1]]
    # All four unbuilt: nothing drew the cell.
    empty = np.full((2, 2), np.inf)
    assert failures.reduce_ids(np.zeros((2, 2), int), empty, reduce_render(empty)).tolist() == [[0]]


def test_part_kinds_from_the_run(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps([{"id": "floor", "class": "floor"}, {"id": "sink", "class": "builtin"}]))
    (tmp_path / "walls.json").write_text(json.dumps([{"id": "wall_1"}]))
    assert failures.part_kinds(tmp_path) == {"floor": "floor", "sink": "builtin", "wall_1": "wall"}


def test_groups_average_by_venue_and_sum_to_the_headline():
    rows = [{"venue": "a", "run": "r1", "cells_seen_cm": {"wall/behind": 4.0, "none/unbuilt": 2.0}},
            {"venue": "a", "run": "r1", "cells_seen_cm": {"wall/behind": 2.0}},
            {"venue": "b", "run": "r2", "cells_seen_cm": {"none/unbuilt": 6.0}},
            {"venue": "b", "run": "r2", "cells_seen_cm": None}]  # an unscored view counts nowhere
    ranked = failures.groups(rows)
    # Venue a: wall 3, unbuilt 1 (6 total over 2 views -> 4); venue b: unbuilt 6. Means over venues: unbuilt 3.5,
    # wall 1.5; the headline is (4 + 6) / 2 = 5.
    assert [(g["cell"], g["cost_cm"], g["venues"]) for g in ranked] == [("none/unbuilt", 3.5, 2), ("wall/behind", 1.5, 1)]
    assert sum(g["cost_cm"] for g in ranked) == pytest.approx(5.0)


def test_part_kinds_of_a_twin_name_its_planes_and_its_boxes_by_their_masks(tmp_path):
    from aomma.stages import instances as I
    from aomma.stages import twin as T

    T.Twin({"floor": 1, "wall": 2}, [0, 1], {"called part of the room": [2]}).write(tmp_path)
    found = [I.Instance(n, label, 60, [0, 0, 0], [0, 0, 0], [1, 1, 1]) for n, label in enumerate(["sofa", None, "wall"])]
    I.Instances("run", 1000, 500, 3, 3, found).write(tmp_path)
    (tmp_path / "walls.json").write_text(json.dumps([{"id": "ignored"}]))
    assert failures.part_kinds(tmp_path) == {"floor_1": "floor", "wall_1": "wall", "wall_2": "wall",
                                             "box_0": "box", "box_1": "box-no-mask"}
