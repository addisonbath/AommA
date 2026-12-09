"""Squaring a built run up after the fact (`aomma square-up`): walls cut at a corner, built-ins turned to the room's
grid and set against their walls, and box-shaped large items lined up with them.

The shell and `pose` now do this as they build; the command is for runs built before they did. `square_built_ins` is
shared with the shell's build.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.layout import Placement, SceneLayout
from aomma.pipeline.checks import depth_check
from aomma.pipeline.placement import line_up_items, rest_objects
from aomma.pipeline.room_assets import write_wall_asset
from aomma.pipeline.runfiles import asset_color, compose_and_render, load_points, own_points_of, update_pose, wall_faces
from aomma.stages.inventory import Inventory
from aomma.stages.pose import Wall
from aomma.stages.proxy import Proxy, exclusive_masks
from aomma.stages.score import BUILT_IN_EDGE, draw_wireframes
from aomma.stages.shell import Survey
from aomma.stages.square import BUILT_IN_KEEP_M, box_error_m, chamfered_corners, room_grid_deg, square_built_in
from aomma.stages.world import to_world
from aomma.usd.assets import write_proxy_box


def square_up(run_dir: Path) -> dict:
    """Square a staged run's built-ins with its walls, and its large items with each other; saves square_up.json.

    For a run built before the shell and `pose` did it: walls cut at a corner first (see `chamfered_corners`),
    then the built-ins (see `square_built_ins`), then the box-shaped large items (see `line_up_items`).
    Then the scene is rendered and its depth checked.
    """
    image = Image.open(run_dir / "input.jpg")
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    camera, eye = scene.camera, scene.camera.matrix[:3, 3]
    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    proxies = {p["id"]: Proxy(**p) for p in json.loads((run_dir / "proxies.json").read_text())}
    occlusions = json.loads((run_dir / "occlusion.json").read_text())
    world = to_world(load_points(run_dir), camera.matrix)
    grid = room_grid_deg([Proxy(**w) for w in json.loads((run_dir / "walls.json").read_text())])
    placed = {o.name: o for o in scene.objects}
    # What changed, step by step, for square_up.json.
    record: dict = {"grid_deg": grid, "walls": {}, "built_ins": {}, "items": {}}

    # Walls first: a wall cutting a corner at 45 degrees, where the wall pixels show one (see `chamfered_corners`).
    saved_walls = {w["id"]: w for w in json.loads((run_dir / "walls.json").read_text())}
    wall_masks = [run_dir / "masks" / f"{o.id}.png" for o in survey.walls if (run_dir / "masks" / f"{o.id}.png").exists()]
    if wall_masks and len(saved_walls) >= 2:
        built_area = np.any([np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0 for o in survey.built_ins
                             if (run_dir / "masks" / f"{o.id}.png").exists()] or [np.zeros(image.size[::-1], dtype=bool)], axis=0)
        floor = np.asarray(Image.open(run_dir / "floor.png")) > 0
        wall_pixels = np.any([np.asarray(Image.open(path)) > 0 for path in wall_masks], axis=0) & ~built_area & ~floor
        if (run_dir / "ceiling.png").exists():
            wall_pixels &= ~(np.asarray(Image.open(run_dir / "ceiling.png")) > 0)
        # The bare walls' points more than 15 cm above the floor, the same cut the shell's build makes.
        seen = own_points_of(world, wall_pixels)
        seen = seen[seen[:, 2] > 0.15]
        walls, added = chamfered_corners([Proxy(**w) for w in saved_walls.values()], seen, eye)
        # A new wall takes the paint of the larger wall it was cut from, by their lengths before any change.
        before = dict(saved_walls)
        for wall in walls:
            if wall in added or wall.model_dump() != Proxy(**saved_walls[wall.id]).model_dump():
                like = before.get(wall.id) or max(
                    (w for w in before.values() if Proxy(**w).color == wall.color), key=lambda w: w["size"][0],
                    default=max(before.values(), key=lambda w: w["size"][0]),
                )
                color = asset_color(run_dir / "assets" / f"{like['id']}.usda")
                board = like.get("baseboard")
                write_wall_asset(run_dir, wall, color, board, eye)
                saved_walls[wall.id] = wall.model_dump() | {"baseboard": board}
                # A moved wall is moved in the layout; a new one is added to it.
                if wall.id in placed:
                    placed[wall.id].translate, placed[wall.id].rotate_xyz_deg = wall.translate, (0.0, 0.0, wall.yaw_deg)
                else:
                    placement = Placement(name=wall.id, asset=f"./assets/{wall.id}.usda", translate=wall.translate,
                                          rotate_xyz_deg=(0.0, 0.0, wall.yaw_deg))
                    scene.objects.append(placement)
                    placed[wall.id] = placement
                record["walls"][wall.id] = {"length_m": round(wall.size[0], 2), "yaw_deg": round(wall.yaw_deg, 1), "added": wall in added}
                print(f"{wall.id}: " + ("a wall cutting the corner, " if wall in added else "now ") + f"{wall.size[0]:.2f} m long", flush=True)
        (run_dir / "walls.json").write_text(json.dumps(list(saved_walls.values()), indent=2))
    faces = wall_faces(run_dir, camera)

    # Then the built-ins, onto the walls as they now stand. A built-in is rewritten only when its squared box is kept.
    built_masks = {
        o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0
        for o in survey.built_ins if o.id in proxies and (run_dir / "masks" / f"{o.id}.png").exists()
    }
    photo = np.asarray(image.convert("RGB"))
    if grid is not None:
        record["built_ins"] = square_built_ins(proxies, survey, built_masks, world, faces, grid, eye)
    for oid, found in record["built_ins"].items():
        if found["kept"]:
            after = proxies[oid]
            # Its colour is the median of its pixels, taken from sRGB to linear (gamma 2.2) for the renderer.
            color = tuple(float(c) for c in (np.median(photo[built_masks[oid]], axis=0) / 255) ** 2.2)
            write_proxy_box(run_dir / "assets" / f"{oid}.usda", after.size, color, after.footprint)
            placed[oid].translate, placed[oid].rotate_xyz_deg = after.translate, (0.0, 0.0, after.yaw_deg)
    (run_dir / "proxies.json").write_text(json.dumps([p.model_dump() for p in proxies.values()], indent=2))

    # Then the box-shaped large items, lined up with their neighbours and the built-ins; a move is kept only if it
    # costs little of the item's outline fit (`ITEM_KEEP_FIT_DROP`).
    record["items"] = line_up_items(run_dir, scene, proxies, set(built_masks), image, faces, occlusions)
    for oid, found in record["items"].items():
        if found["kept"]:
            update_pose(run_dir, oid, placed[oid], found["fit"][1], found["hidden_by_wall"])

    # Whatever rests on a moved built-in or item is set on it again.
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    rest_objects(run_dir, scene, inventory, {oid: p.model_dump() for oid, p in proxies.items()})
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    draw_wireframes(image, [proxies[oid] for oid in built_masks], camera, BUILT_IN_EDGE).save(run_dir / "debug" / "layout.jpg")
    # Rendered, and the whole scene's depth checked, so the change can be judged against the photo.
    compose_and_render(run_dir, scene)
    checked = depth_check(run_dir)
    record["depth_check"] = {"agree": checked["agree"], "objects": checked["objects"]}
    (run_dir / "square_up.json").write_text(json.dumps(record, indent=2))
    print(f"-> {run_dir}/square_up.json, debug/compare.jpg")
    return record


def square_built_ins(
    proxies: dict[str, Proxy], survey: Survey, built_masks: dict[str, np.ndarray], world: np.ndarray,
    faces: list[Wall], grid: float, eye: np.ndarray,
) -> dict:
    """Turn the built-ins onto the room's grid (see `square_built_in`), replacing each kept one in `proxies`.

    A built-in and what rests on it (a counter on its cabinets, a sink in the counter) are squared or put back
    together, kept only if their depth points (`world`, per pixel) lie no further from their boxes, on median
    and weighted by points, than `BUILT_IN_KEEP_M` more than before: the kitchen's back counter fitted the grid
    better alone, its cabinets worse, and squared apart they disagreed. Returns what was tried, by id.
    """
    resting = {o.id: o.on for o in survey.built_ins}

    def base(oid: str) -> str:
        seen_ids = set()
        while resting.get(oid) in built_masks and oid not in seen_ids:
            seen_ids.add(oid)
            oid = resting[oid]
        return oid

    trials: dict[str, list] = {}
    for oid, mask in exclusive_masks(built_masks).items():
        # A built-in whose mask a smaller one covers entirely was given no box: KitchenScan 007's island base and
        # counter were surveyed with one box and segmented to one mask.
        if oid not in proxies:
            continue
        listed = next(o for o in survey.built_ins if o.id == oid)
        seen = own_points_of(world, mask)
        before = proxies[oid]
        squared = square_built_in(before, seen, grid, faces, min(listed.size_m[0], listed.size_m[1]), eye)
        after = before if squared is None else squared
        trials.setdefault(base(oid), []).append((oid, before, after, len(seen), box_error_m(before, seen), box_error_m(after, seen)))
    record = {}
    for members in trials.values():
        if all(after is before for _, before, after, *_ in members):
            continue
        count = sum(m[3] for m in members) or 1
        error_before = sum(m[3] * m[4] for m in members) / count
        error_after = sum(m[3] * m[5] for m in members) / count
        kept = error_after <= error_before + BUILT_IN_KEEP_M
        for oid, before, after, _, own_before, own_after in members:
            if after is before:
                continue
            record[oid] = {
                "turned_deg": round(after.yaw_deg - before.yaw_deg, 1), "error_m": [round(own_before, 3), round(own_after, 3)],
                "with": [m[0] for m in members], "together_error_m": [round(error_before, 3), round(error_after, 3)],
                "size": [round(v, 2) for v in after.size], "corner": after.footprint is not None, "kept": kept,
            }
            print(
                f"{oid}: turned {after.yaw_deg - before.yaw_deg:+.1f} deg onto the room's grid, depth points off its box "
                f"{own_before:.3f} -> {own_after:.3f} m" + (f" (with {', '.join(m[0] for m in members if m[0] != oid)}: "
                f"{error_before:.3f} -> {error_after:.3f} m)" if len(members) > 1 else "") + ("" if kept else ", put back"),
                flush=True,
            )
            if kept:
                proxies[oid] = after
    return record
