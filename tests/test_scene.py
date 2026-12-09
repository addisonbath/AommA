"""`aomma scene` (PLAN-multi-shot.md): items matched across shots by what the shots see, not by their names."""

from pathlib import Path

import numpy as np

from aomma.data.capture import View
from aomma.pipeline.scene import Shot, cross_looks, match, scene_items

SIZE = (160, 120)


def face(centre, normal_axis, sign, half=0.25, step=0.02):
    """Points on one face of an axis-aligned cube (ARKit world, +y up)."""
    ticks = np.arange(-half, half + 1e-9, step)
    u, v = np.meshgrid(ticks, ticks)
    p = np.zeros((u.size, 3))
    others = [a for a in range(3) if a != normal_axis]
    p[:, others[0]], p[:, others[1]] = u.ravel(), v.ravel()
    p[:, normal_axis] = sign * half
    return p + centre


def cube_seen_from(centre, faces):
    return np.concatenate([face(centre, axis, sign) for axis, sign in faces])


def view(name, eye, target):
    """A camera at `eye` looking at `target` (ARKit axes: x right, y up, looking down -z)."""
    eye, target = np.array(eye, float), np.array(target, float)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, up, back, eye
    k = np.array([[100.0, 0, SIZE[0] / 2], [0, 100.0, SIZE[1] / 2], [0, 0, 1]])
    return View(name, "shot", "input", name, pose, pose, k, SIZE, SIZE, Path(f"{name}.jpg"), {})


def shot(name, eye, target, things):
    """A shot whose label map and LiDAR are painted from `things`: (points, value, id, class), nearest first wins."""
    v = view(name, eye, target)
    labels = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    depth = np.full((SIZE[1], SIZE[0]), np.inf)
    names = {}
    for points, value, item, kind in things:
        names[value] = (item, kind)
        pixels, d = v.project(points)
        x, y = pixels[:, 0].astype(int), pixels[:, 1].astype(int)
        inside = (d > 0) & (x >= 0) & (y >= 0) & (x < SIZE[0]) & (y < SIZE[1])
        for xi, yi, di in zip(x[inside], y[inside], d[inside]):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = yi + dy, xi + dx
                    if 0 <= yy < SIZE[1] and 0 <= xx < SIZE[0] and di < depth[yy, xx]:
                        depth[yy, xx], labels[yy, xx] = di, value

    def depth_at(pixels):
        x, y = pixels[:, 0].astype(int), pixels[:, 1].astype(int)
        ok = np.isfinite(pixels).all(1) & (x >= 0) & (y >= 0) & (x < SIZE[0]) & (y < SIZE[1])
        out = np.full(len(pixels), np.nan)
        out[ok] = depth[y[ok], x[ok]]
        return np.where(np.isfinite(out), out, np.nan)

    return Shot(name, Path(name), v, labels, names, depth_at)


def sighting(shot_name, item, points, kind="large"):
    return {"shot": shot_name, "id": item, "class": kind, "points": points, "run_box": None, "on": "floor"}


def scene(sightings, shots):
    looks = cross_looks(sightings, {s.name: s for s in shots})
    return scene_items(sightings, match(sightings, looks), looks)


CUBE = np.array([0.0, 0.25, 0.0])
FRONT_TOP = [(2, 1), (1, 1)]  # +z face and top
SIDE_TOP = [(0, 1), (1, 1)]  # +x face and top


def test_one_item_seen_from_two_sides_is_one_scene_item_whose_box_takes_in_both_sides():
    a_points, b_points = cube_seen_from(CUBE, FRONT_TOP), cube_seen_from(CUBE, SIDE_TOP)
    a = shot("005", [0, 1.2, 2.0], CUBE, [(a_points, 1, "desk", "large")])
    b = shot("006", [2.0, 1.2, 0], CUBE, [(b_points, 1, "table", "large")])
    items = scene([sighting("005", "desk", a_points), sighting("006", "table", b_points)], [a, b])
    assert len(items) == 1
    item = items[0]
    assert item["shots"] == 2 and not item["one_view"]
    # Each shot alone sees one vertical face; together the box spans the cube on both plan axes.
    assert min(item["box"]["size"][0], item["box"]["size"][2]) > 0.45
    # Differently named by the two shots, joined all the same; the names are only reported.
    assert any(r["kind"] == "names_differ" for r in item["reports"])


def test_two_items_close_together_stay_two():
    left, right = CUBE + [-0.38, 0, 0], CUBE + [0.38, 0, 0]  # 26 cm apart
    a_left, a_right = cube_seen_from(left, FRONT_TOP), cube_seen_from(right, FRONT_TOP)
    a = shot("005", [0, 1.2, 2.0], CUBE, [(a_left, 1, "chair", "large"), (a_right, 2, "chair_2", "large")])
    b = shot("006", [0, 1.2, 2.2], CUBE, [(a_left, 1, "chair", "large"), (a_right, 2, "chair_2", "large")])
    items = scene([sighting("005", "chair", a_left), sighting("005", "chair_2", a_right),
                   sighting("006", "chair", a_left), sighting("006", "chair_2", a_right)], [a, b])
    assert sorted(i["shots"] for i in items) == [2, 2]


def test_an_item_hidden_from_a_shot_gets_no_report_from_it():
    points = cube_seen_from(CUBE, FRONT_TOP)
    wall_in_front = face(CUBE + [0, 0, 0.8], 2, 1, half=1.0)
    a = shot("005", [0, 1.2, 2.0], CUBE, [(points, 1, "crate", "large")])
    b = shot("006", [0, 1.2, 2.0], CUBE, [(wall_in_front, 1, "front_wall", "wall")])
    items = scene([sighting("005", "crate", points)], [a, b])
    assert items[0]["one_view"] and items[0]["reports"] == []


def test_an_item_another_shot_sees_but_labels_as_wall_is_reported_unlisted_there():
    points = cube_seen_from(CUBE, FRONT_TOP)
    a = shot("005", [0, 1.2, 2.0], CUBE, [(points, 1, "crate", "large")])
    b = shot("006", [0.3, 1.2, 2.0], CUBE, [(points, 1, "back_wall", "wall")])
    items = scene([sighting("005", "crate", points)], [a, b])
    assert [r["kind"] for r in items[0]["reports"]] == ["unlisted"]
    assert items[0]["reports"][0]["shot"] == "006" and items[0]["reports"][0]["as"] == "wall"


def test_a_small_thing_another_shot_doesnt_list_never_takes_a_large_item_from_its_own_sighting():
    # Living3's noise draw: 006's owl sits on its shelf; 004 lists no owl, so the owl lands wholly on 004's bookshelf
    # (0.96), more wholly than 006's shelf does (0.85, the books 004 lists taking the rest).
    none = np.zeros((0, 3))
    sightings = [sighting("004", "bookshelf", none), sighting("006", "low_shelf", none),
                 sighting("006", "toy_owl", none, kind="small")]
    looks = [
        {"sighting": 0, "shot": "006", "seen": 734, "labels": {"low_shelf": 551, "toy_owl": 44}},
        {"sighting": 1, "shot": "004", "seen": 1036, "labels": {"bookshelf": 881}},
        {"sighting": 2, "shot": "004", "seen": 54, "labels": {"bookshelf": 52}},
    ]
    groups = sorted(sorted(sightings[k]["id"] for k in g) for g in match(sightings, looks))
    assert groups == [["bookshelf", "low_shelf"], ["toy_owl"]]


def test_two_items_of_one_shot_are_never_joined_into_one():
    points = cube_seen_from(CUBE, FRONT_TOP)
    sightings = [sighting("005", "desk", points), sighting("005", "desk_drawers", points)]
    a = shot("005", [0, 1.2, 2.0], CUBE, [(points, 1, "desk", "large")])
    items = scene(sightings, [a])
    assert len(items) == 2
