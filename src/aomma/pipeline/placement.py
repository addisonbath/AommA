"""Posing each modelled item in the room: fitting it to its mask and depth, setting it on what it
rests on, and holding it inside the shell's walls.

A model's pose is the step most likely to go wrong without anyone noticing (an item floating, sunk in a wall, turned
the wrong way), so the facts it was placed from are kept (`placement_facts`) and every pose records how well it fits
its outline.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.layout import Camera, Placement, SceneLayout, Vec3
from aomma.pipeline.runfiles import (
    compose_and_render,
    in_front_mask,
    load_points,
    overrides,
    placed_models,
    update_pose,
    wall_faces,
)
from aomma.stages.flat import FlatArt
from aomma.stages.inventory import Inventory
from aomma.stages.labels import floor_placed
from aomma.stages.large import (
    CUT_SIZE_WEIGHT,
    OFF_DEPTH_RATIO,
    REPOSE_DEPTH_WEIGHT,
    REPOSE_SIZE_WEIGHT,
    REPOSE_TURN_WITHIN_DEG,
    REPOSE_WALL_WEIGHT,
    SQUARE_WITHIN_DEG,
    SQUARED_MAX_STRETCH,
    UNDO_FIT_DROP,
    LargeSurvey,
    ShellMoves,
    cut_by_frame,
    distance_ratio,
    hold_to_shell,
    seen_turn_deg,
    settle_on_support,
    share_past_walls,
    square_to_built_in,
)
from aomma.stages.pose import (
    _MAX_STRETCH,
    FLOOR,
    Pose,
    PoseSettings,
    Wall,
    behind_walls,
    euler_xyz_deg,
    fit_to_box,
    hidden_by_walls,
    in_box,
    lowest,
    matrix_from_euler_xyz_deg,
    outline_fit,
    placed_points,
    pull_forward,
    reseat_on_floor,
    rotation_z,
    solve_occluded_pose,
    solve_pose,
    view_rotation,
)
from aomma.stages.proxy import Proxy
from aomma.stages.room import wall_face
from aomma.stages.score import project, silhouette
from aomma.stages.shell import Survey
from aomma.stages.square import ITEM_KEEP_FIT_DROP, SQUARE_SHARE, Footprint, line_up, squareness
from aomma.stages.support import rest_on
from aomma.stages.world import to_world
from aomma.usd.assets import write_reshaped_asset
from aomma.usd.sample import sample_surface, surface_facets

# A pose fitting the outline worse than this is no pose (see `pose`). The garage's right slipper, posed from
# a mask of scraps, got 0.00; the lowest of 200 other poses was a pillow at 0.09.
MIN_PLACED_FIT = 0.05


def pose(run_dir: Path, object_ids: list[str], settings: PoseSettings | None = None) -> None:
    """Solve rotation, scale and position for generated assets and re-render (milestone M4).

    Without `settings`, each object is posed with the defaults changed by its
    own "pose" override, if the review has set one (see agent.py).
    """
    chosen = overrides(run_dir)
    image = Image.open(run_dir / "input.jpg")
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    points = load_points(run_dir)
    on = {o.id: o.on for o in inventory.objects}
    occlusions = json.loads((run_dir / "occlusion.json").read_text())
    proxies = {p["id"]: p for p in json.loads((run_dir / "proxies.json").read_text())}
    walls, eye = wall_faces(run_dir, scene.camera), scene.camera.matrix[:3, 3]
    # A staged run has a shell to hold models to: the floor at 0 and the built-ins' tops.
    staged = (run_dir / "survey.json").exists()
    # With the floor out of view there is none to hold to (`labels.floor_placed`).
    supports = {"floor": 0.0} if floor_placed(run_dir) else {}
    if staged:
        built = {o.id for o in Survey.model_validate_json((run_dir / "survey.json").read_text()).built_ins}
        supports |= {oid: p["translate"][2] + p["size"][2] for oid, p in proxies.items() if oid in built}
    # Measured distance along the camera's axis per pixel, for the hidden objects' search.
    distances = -points[..., 2]
    estimated = {o.id: max(o.size_m) for o in inventory.objects}
    listed = {o.id: tuple(o.size_m) for o in inventory.objects}
    # Default to every object in the scene that has a generated asset.
    def usdc(object_id: str) -> Path:
        return run_dir / "assets" / object_id / f"{object_id}.usdc"

    in_scene = {o.name for o in scene.objects}
    ids = object_ids or [o.id for o in inventory.objects if usdc(o.id).exists() and o.id in in_scene]
    # Small items' gate 4 boxes (`aomma boxes`, `aomma small-models`): each such model is also tried stretched into its box.
    boxes_path = run_dir / "boxes.json"
    small_boxes = {b["proxy"]["id"]: Proxy(**b["proxy"]) for b in json.loads(boxes_path.read_text())["boxes"]
                   if b["kind"] == "small"} if boxes_path.exists() else {}

    poses = []
    # How each object's outline is judged: its mask, and the window and things in front of it, if any.
    judged: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
    given = settings
    # Each object is placed by the first of three ways that fits it: a flat picture as fitted when it was built; a
    # repaired model of a partly hidden object, from its box; or a whole model, solved against its outline. The
    # corrections after that (pulled out of a wall, reseated, held to the shell, fitted into its box) follow in order.
    for object_id in ids:
        settings = given or PoseSettings(**chosen.get(object_id, {}).get("pose", {}))
        trim = settings.contact == "trim"
        mask = np.asarray(Image.open(run_dir / "masks" / f"{object_id}.png")) > 0
        if object_id in proxies and cut_by_frame(mask, proxies[object_id]["size"], listed[object_id]):
            # The box measured for it is cut by the photo's edge: sized from its listed size, not stretched onto the box.
            settings = settings.model_copy(update={"fit_box": False, "size_weight": max(settings.size_weight, CUT_SIZE_WEIGHT)})
            print(f"{object_id}: cut by the photo's edge, so not stretched onto its measured box", flush=True)
        flat = run_dir / "assets" / object_id / "flat.json"
        asset = f"./{usdc(object_id).relative_to(run_dir)}"
        if flat.exists():
            # A slab painted from the photo was fitted to the wall when it was built.
            art = FlatArt.model_validate_json(flat.read_text())
            solved = Pose(
                id=object_id, translate=art.translate, rotate_xyz_deg=(0.0, 0.0, art.yaw_deg),
                scale=max(art.size), iou=art.iou, color_error=0.0,
            )
        else:
            samples, colors = sample_surface(usdc(object_id), 60000)
            facets = surface_facets(usdc(object_id))
            depth = float(np.nanmedian(-points[mask][:, 2]))
            judged[object_id] = (mask, None, None)
            if (run_dir / "assets" / object_id / "repaired").exists():
                # A complete model of a partly hidden object: place it from its proxy
                # box, judged only where the things in front of it leave it visible.
                hidden_by = occlusions[object_id]["occluders"]
                in_front = in_front_mask(run_dir, hidden_by, mask.shape)
                proxy = Proxy(**proxies[object_id])
                outline = silhouette(proxy, scene.camera)
                judged[object_id] = (mask, outline, in_front)
                facing = rotation_z(settings.turn_deg) @ view_rotation(mask, scene.camera)
                solved = solve_occluded_pose(
                    object_id, samples, colors, mask, in_front, outline, image, scene.camera,
                    start_scale=max(proxy.size), start_base=proxy.translate,
                    guesses=(facing,), facing=facing, facets=facets,
                    walls=walls, wall_weight=settings.wall_weight, trim=trim,
                    distances=distances, depth_weight=settings.depth_weight,
                    expected_size=estimated[object_id], size_weight=settings.size_weight,
                )
                if settings.pull_forward:
                    # Compared with the stretch where it will stand: brought out of the wall, not buried in it.
                    solved = pull_forward(solved, samples, walls, eye)
                # The redrawn picture gives the look; the depth map's box gives the proportions.
                fitted = fit_to_box(
                    solved, samples, colors, proxy.size, proxy.translate, proxy.yaw_deg,
                    mask, in_front, outline, image, scene.camera, facets, walls, eye,
                ) if settings.fit_box else None
                if fitted is not None:
                    solved, reshape = fitted
                    asset = f"./assets/{object_id}/{object_id}_fitted.usda"
                    write_reshaped_asset(run_dir / asset, run_dir / "assets" / object_id / f"{object_id}.usdc", reshape.tolist())
            else:
                # What it rests on is the solver's contact: the floor, a built-in's top, the wall it hangs on, or none.
                if on[object_id] == "floor" and "floor" in supports:
                    contact = FLOOR
                elif staged and on[object_id] in supports:
                    contact = (np.array([0.0, 0.0, 1.0]), supports[on[object_id]])
                elif on[object_id] == "wall":
                    # Hang it on the wall whose surface its box is nearest.
                    contact = nearest_wall(run_dir, object_id, scene.camera)
                else:
                    contact = None
                facing = rotation_z(settings.turn_deg) @ view_rotation(mask, scene.camera)
                solved = solve_pose(
                    object_id, samples, colors, mask, image, scene.camera, depth, contact,
                    guesses=(facing,), facing=facing,
                    settle=on[object_id] != "wall", facets=facets, trim=trim,
                )
        # The corrections, each only where it applies and the object's settings allow it.
        if settings.pull_forward and asset.endswith(".usdc") and not flat.exists():
            solved = pull_forward(solved, samples, walls, eye)
        # Reseated only on a floor the photo shows (`labels.floor_placed`).
        if settings.reseat != "none" and on[object_id] == "floor" and asset.endswith(".usdc") and not flat.exists() and floor_placed(run_dir):
            solved, asset = _reseat(
                run_dir, object_id, solved, asset, samples, colors, settings.reseat, mask, image, scene.camera, occlusions, proxies
            )
        if staged and settings.hold_to_shell and on[object_id] in supports and not flat.exists():
            box = Proxy(**proxies[object_id]) if settings.fit_box and asset.endswith(".usdc") and object_id in proxies else None
            solved, reshape = _hold_to_shell(
                run_dir, solved, asset, judged.get(object_id, (mask, None, None)), image, scene.camera, walls,
                supports[on[object_id]], trim, estimated[object_id], points, settings.turn_deg, box,
                [Proxy(**proxies[oid]) for oid in built if oid in proxies], listed[object_id],
            )
            if reshape is not None:
                write_reshaped_asset(run_dir / f"assets/{object_id}/{object_id}_fitted.usda", usdc(object_id), reshape.tolist())
                asset = f"./assets/{object_id}/{object_id}_fitted.usda"
        if object_id in small_boxes and not flat.exists():
            solved, asset = _small_in_box(run_dir, solved, asset, small_boxes[object_id], samples, colors,
                                          judged[object_id], image, scene.camera, walls, eye)
        # The pose goes into the layout; the model replaces the box the item stood as.
        placement = next(o for o in scene.objects if o.name == object_id)
        placement.asset = asset
        placement.translate, placement.rotate_xyz_deg, placement.scale = solved.translate, solved.rotate_xyz_deg, solved.scale
        # No pose found that covers the object's outline at all: the model would stand somewhere arbitrary, at
        # any size, in front of other things. It is kept out of the scene until a fix gives it a pose.
        # One that stands beyond the walls is in another room, seen through a doorway. One whose moves the
        # shell's check undid stands where the wall or its model is wrong.
        moved = solved.shell_moves or {}
        placement.left_out = solved.iou < MIN_PLACED_FIT or bool(moved.get("beyond_walls") or moved.get("wall_or_model_wrong"))
        poses.append(solved)

    if staged:
        # Box-shaped large items lined up with their neighbours and the built-ins (see `line_up_items`).
        lined = line_up_items(run_dir, scene, {oid: Proxy(**p) for oid, p in proxies.items()}, built, image, walls, occlusions)
        placements = {o.name: o for o in scene.objects}
        for oid, found in lined.items():
            if not found["kept"]:
                continue
            index = next((i for i, solved in enumerate(poses) if solved.id == oid), None)
            if index is None:
                update_pose(run_dir, oid, placements[oid], found["fit"][1], found["hidden_by_wall"])
                continue
            poses[index] = poses[index].model_copy(update={
                "translate": placements[oid].translate, "rotate_xyz_deg": placements[oid].rotate_xyz_deg, "iou": found["fit"][1],
            })

    # Now every support is posed, stand what rests on each on it.
    rest_objects(run_dir, scene, inventory, proxies, {p.id: p.translate for p in poses})

    # The solvers judge a model's outline with no walls in the way, but a model a wall stands in front of
    # does not show: judge it again as the camera sees it, so its fit says so (a desk behind the wall
    # "fitted" at 0.84 while the render showed only wall).
    placements = {o.name: o for o in scene.objects}
    for index, solved in enumerate(poses):
        if solved.id in judged:
            placement = placements[solved.id]
            samples, colors = sample_surface(run_dir / placement.asset, 20000)
            world = placement.scale * samples @ matrix_from_euler_xyz_deg(placement.rotate_xyz_deg).T + np.array(placement.translate)
            hidden = behind_walls(world, walls, eye)
            if hidden.any():
                mask, frame, occluders = judged[solved.id]
                iou, color_error = (0.0, 1.0) if hidden.all() else outline_fit(
                    world[~hidden], colors[~hidden], mask, image, scene.camera, frame, occluders
                )
                poses[index] = solved = solved.model_copy(update={
                    "iou": round(float(iou), 3), "color_error": round(float(color_error), 3),
                    "hidden_by_wall": round(float(hidden.mean()), 2),
                })
        print(
            f"{solved.id}: silhouette IoU {solved.iou:.2f}, colour error {solved.color_error:.2f}, "
            f"longest side {solved.scale:.2f} m" + (f", {solved.hidden_by_wall:.0%} behind a wall" if solved.hidden_by_wall else "")
            + (", left out of the scene" if placements[solved.id].left_out else ""),
            flush=True,
        )

    # Keep poses solved earlier for other objects.
    poses_path = run_dir / "poses.json"
    saved = {p["id"]: p for p in json.loads(poses_path.read_text())} if poses_path.exists() else {}
    saved.update({p.id: p.model_dump() for p in poses})
    poses_path.write_text(json.dumps(list(saved.values()), indent=2))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    compose_and_render(run_dir, scene)
    print(f"-> {run_dir}/scene.usda, debug/compare.jpg")


def _hold_to_shell(
    run_dir: Path,
    solved: Pose,
    asset: str,
    judged: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
    image: Image.Image,
    camera: Camera,
    walls: list[Wall],
    support_top: float,
    trim: bool,
    expected_size: float,
    points: np.ndarray,
    turn_deg: float = 0.0,
    box: Proxy | None = None,
    built_ins: list[Proxy] = (),
    listed: tuple[float, float, float] | None = None,
) -> tuple[Pose, np.ndarray | None]:
    """Hold a solved model to the room's shell (see `hold_to_shell`), and judge its outline again where it now stands.

    `points` is the depth map's camera-frame points per pixel. A model standing far past a wall while the item's
    own points do not was placed at the wrong distance: it is posed again, upright, held to the depth map, to
    `expected_size` and to the walls, starting from where the points put the item with the side the generator
    painted from the photo turned to the camera (turned by `turn_deg`, as `PoseSettings.turn_deg`), and then
    held again. With a `box`, the box the depth map measured for the item, the model is then stretched onto it
    where that fits its outline better (see `fit_to_box`): generated from the photo, a model cannot see the
    object's depth (the kitchen's fridge came out 1.61 m deep, listed 0.7, and stuck out towards the camera).
    Where one of `built_ins` stands over the item, the box is first squared to that built-in's outline (see
    `square_to_built_in`, with `listed`, the item's listed size), and the model may be stretched further onto it.
    If the moves lose more than `UNDO_FIT_DROP` of the fit it was solved with, they are undone and the model
    marked `wall_or_model_wrong`. Returns the
    pose and the stretch, if any (see `fit_to_box`).
    """
    samples, colors = sample_surface(run_dir / asset, 20000)
    facets = surface_facets(run_dir / asset)
    eye = camera.matrix[:3, 3]
    mask, frame, occluders = judged
    seen = to_world(points[mask], camera.matrix)
    seen = seen[np.isfinite(seen).all(axis=1)]
    # Squared to the walls only if the photo does not show it standing at an angle.
    seen_turn = seen_turn_deg(to_world(points, camera.matrix), mask, walls)
    square = seen_turn is None or abs(seen_turn) <= SQUARE_WITHIN_DEG

    def seen_fit(pose: Pose) -> tuple[float, float]:
        world = placed_points(pose, samples)
        hidden = behind_walls(world, walls, eye)
        return (0.0, 1.0) if hidden.all() else outline_fit(world[~hidden], colors[~hidden], mask, image, camera, frame, occluders)

    def hold(pose: Pose, **options) -> list[tuple[Pose, ShellMoves]]:
        # Where it was moved back to a wall, also as it stands without that move: each is finished (stretched onto
        # its box) and the better fit kept, as the stretch itself is. The bookshelf stands a few centimetres off its
        # wall, and backing it onto the wall cost 0.09 of fit; another model fitted its box only from the wall (0.76).
        backed, moves = hold_to_shell(pose, samples, facets, walls, support_top, trim, square=square, **options)
        if not moves.backed_m or moves.far_past or moves.beyond_walls:
            return [(backed, moves)]
        unbacked, kept = hold_to_shell(pose, samples, facets, walls, support_top, trim, square=square, back=False, **options)
        return [(backed, moves), (unbacked, kept.model_copy(update={"not_backed_m": moves.backed_m}))]

    # First held to the shell from where the solve put it; far past a wall, it is posed again below.
    candidates = hold(solved, seen=seen)
    far_past = candidates[0][1].far_past

    def repose(held: Pose) -> Pose:
        """Posed again, upright, held to the depth map, its listed size and the walls."""
        # The generator paints the photo onto the side it builds facing the photo's view: that side is turned to
        # the camera, as the search's start, rather than the heading the outline chose.
        # The camera's pitch is in that rotation; only its heading is taken, onto the upright the solve found.
        facing = rotation_z(turn_deg) @ view_rotation(mask, camera)
        heading = euler_xyz_deg(facing)[2] - held.rotate_xyz_deg[2]
        upright = rotation_z(heading) @ matrix_from_euler_xyz_deg(held.rotate_xyz_deg)
        middle = np.median(seen, axis=0)
        return solve_occluded_pose(
            solved.id, samples, colors, mask, np.zeros_like(mask) if occluders is None else occluders, frame, image, camera,
            start_scale=expected_size, start_base=(float(middle[0]), float(middle[1]), support_top),
            guesses=(upright,), facets=facets, walls=walls, wall_weight=REPOSE_WALL_WEIGHT, trim=trim,
            distances=-points[..., 2], depth_weight=REPOSE_DEPTH_WEIGHT,
            expected_size=expected_size, size_weight=REPOSE_SIZE_WEIGHT, facing=facing,
            turn_within_deg=REPOSE_TURN_WITHIN_DEG,
        )

    if far_past:
        # Held again without `seen`, so what is left past a wall is pushed out.
        candidates = [(p, m.model_copy(update={"far_past": True, "reposed": True})) for p, m in hold(repose(candidates[0][0]))]

    # The box it may be stretched onto, squared first to the outline of a built-in standing over it.
    squared = None
    if box is not None and listed is not None and not candidates[0][1].beyond_walls:
        squared = square_to_built_in(box, to_world(points, camera.matrix), mask, built_ins, listed, eye)
        if squared is not None:
            box = squared[0]

    def finish(held: Pose, moves: ShellMoves) -> tuple[Pose, ShellMoves, np.ndarray | None, float, float]:
        """Stretched onto its box where that fits its outline better; returns the pose, moves, stretch and fit."""
        iou, color_error = seen_fit(held)
        reshape = None
        if box is None or moves.beyond_walls:
            return held, moves, reshape, iou, color_error
        moves = moves.model_copy(update={"squared_to": squared[1] if squared is not None else None})
        fitted = fit_to_box(
            held, samples, colors, box.size, box.translate, box.yaw_deg,
            mask, np.zeros_like(mask) if occluders is None else occluders, frame, image, camera, facets, walls, eye,
            max_stretch=SQUARED_MAX_STRETCH if squared is not None else _MAX_STRETCH,
        )
        if fitted is not None:
            (held, reshape), iou, color_error = fitted, fitted[0].iou, fitted[0].color_error
            moves.fitted_to_box = True
            # The stretch stands the model on the box's bottom by its very lowest point; settled again by its
            # lowest surface, as above, so that a thin base does not lift it (the kitchen's fridge, 6 cm).
            shaped = samples if reshape is None else samples @ reshape[:3, :3].T + reshape[:3, 3]
            held, rise = settle_on_support(held, shaped, support_top, trim)
            if abs(rise) > 0.005:
                moves.settled_m = round(moves.settled_m + rise, 3)
                world = placed_points(held, shaped)
                hidden = behind_walls(world, walls, eye)
                iou, color_error = (0.0, 1.0) if hidden.all() else outline_fit(
                    world[~hidden], colors[~hidden], mask, image, camera, frame, occluders
                )
        return held, moves, reshape, iou, color_error

    # The first (moved back) wins a tie.
    done = max((finish(*c) for c in candidates), key=lambda d: d[3])

    def depth_ratio(finished: tuple) -> float | None:
        held, _, reshape = finished[:3]
        shaped = samples if reshape is None else samples @ reshape[:3, :3].T + reshape[:3, 3]
        visible = mask if occluders is None else mask & ~occluders
        return distance_ratio(placed_points(held, shaped), visible, -points[..., 2], camera.matrix, camera.focal_px)

    # Finished (stretched onto its box), a model on the floor at the wrong distance is posed again the same way, and
    # kept so only if that brings it nearer the depth map's distance. Judged before the stretch, OfficeScan 006's desk
    # read 1.10 where it finished at 1.04, and was moved from where it stood right.
    ratio = depth_ratio(done) if not far_past and support_top == 0.0 else None
    if ratio is not None and abs(np.log(ratio)) > np.log(OFF_DEPTH_RATIO):
        flagged = [(p, m.model_copy(update={"reposed": True, "off_depth": round(ratio, 3)})) for p, m in hold(repose(done[0]))]
        again = max((finish(*c) for c in flagged), key=lambda d: d[3])
        if abs(np.log(depth_ratio(again) or ratio)) < abs(np.log(ratio)):
            done = again
        else:
            done = (done[0], done[1].model_copy(update={"off_depth": round(ratio, 3)}), *done[2:])
    held, moves, reshape, iou, color_error = done
    moved_fit = iou
    # Every move is undone if together they cost too much of the fit the solve found: then the wall or the model is
    # wrong, not the pose, and the item is left out (`pose` reads `wall_or_model_wrong`).
    if solved.iou - iou > UNDO_FIT_DROP:
        held, moves, reshape = solved, moves.model_copy(update={"wall_or_model_wrong": True, "fitted_to_box": False}), None
        iou, color_error = solved.iou, solved.color_error
    print(
        f"{solved.id}: held to the shell (settled {moves.settled_m:+.2f} m, turned {moves.turned_deg:+.0f} deg, "
        f"out of walls {moves.cleared_m:.2f} m, back to a wall {moves.backed_m:.2f} m"
        + (f", not {moves.not_backed_m:.2f} m back, fitting better off it" if moves.not_backed_m else "") + "): "
        f"fit {solved.iou:.2f} -> {iou:.2f}" + (", stands beyond the walls" if moves.beyond_walls else "")
        + (f", at {moves.off_depth:.2f} of the depth map's distance" if moves.off_depth else "")
        + (", posed again, held to the depth map" if moves.reposed else "")
        + (f", box squared to {moves.squared_to}" if moves.squared_to else "")
        + (", stretched onto its measured box" if moves.fitted_to_box else "")
        + (f", undone (moved, fit {moved_fit:.2f}) and left out: the wall or the model is wrong" if moves.wall_or_model_wrong else ""),
        flush=True,
    )
    return held.model_copy(update={
        "iou": round(float(iou), 3), "color_error": round(float(color_error), 3), "shell_moves": moves.model_dump(),
    }), reshape


def _reseat(
    run_dir: Path,
    object_id: str,
    solved: Pose,
    asset: str,
    samples: np.ndarray,
    colors: np.ndarray,
    mode: str,
    mask: np.ndarray,
    image: Image.Image,
    camera: Camera,
    occlusions: dict,
    proxies: dict[str, dict],
) -> tuple[Pose, str]:
    """Stand a floor-standing model that floats back on the floor (see `reseat_on_floor`); returns its pose and asset."""
    reseated = reseat_on_floor(solved, samples, mode)
    if reseated is None:
        return solved, asset
    pose, reshape = reseated
    shaped = samples if reshape is None else samples @ reshape[:3, :3].T + reshape[:3, 3]
    # The solvers score a pose each in their own way. The change re-seating makes is
    # measured here, judging both placements alike, and carried over to the solver's score.
    hidden_by = occlusions[object_id]["occluders"]
    in_front = in_front_mask(run_dir, hidden_by, mask.shape)
    frame = silhouette(Proxy(**proxies[object_id]), camera)
    before = outline_fit(placed_points(solved, samples), colors, mask, image, camera, frame, in_front)
    after = outline_fit(placed_points(pose, shaped), colors, mask, image, camera, frame, in_front)
    pose = pose.model_copy(update={
        "iou": round(solved.iou + after[0] - before[0], 3),
        "color_error": round(solved.color_error + after[1] - before[1], 3),
    })
    if reshape is not None:
        # Named like the models fitted to their boxes, so everything that reads those reads this.
        source = run_dir / asset
        reshaped = source.with_name(f"{object_id}_fitted.usda")
        write_reshaped_asset(reshaped, source, reshape.tolist())
        asset = f"./{reshaped.relative_to(run_dir)}"
    return pose, asset


def _small_in_box(
    run_dir: Path, solved: Pose, asset: str, box: Proxy, samples: np.ndarray, colors: np.ndarray,
    judged: tuple[np.ndarray, np.ndarray | None, np.ndarray | None], image: Image.Image, camera: Camera,
    walls: list[Wall], eye: np.ndarray,
) -> tuple[Pose, str]:
    """A small item's model as the photo posed it, or stretched into its gate 4 `box` (`stages.pose.in_box`), whichever
    fits the photo's outline better as it will stand: the photo's pose stood at the box's bottom, as `rest_objects`
    stands it. Either alone lost: the photo's pose kept models generated too thick or turned onto a side, and stood
    at their level they lost their outline (OfficeScan 007's notebook 0.09); in the box, well-shaped models lost theirs
    (the fish figure 0.92 -> 0.31). The better of the two: median 0.56 -> 0.69 on the office's 51 models.
    Returns the pose and its asset."""
    mask, frame, occluders = judged

    def seen(world: np.ndarray, cols: np.ndarray) -> tuple[float, float]:
        hidden = behind_walls(world, walls, eye)
        return (0.0, 1.0) if hidden.all() else outline_fit(world[~hidden], cols[~hidden], mask, image, camera, frame, occluders)

    own, own_colors = sample_surface(run_dir / asset, 20000)
    world = solved.scale * own @ matrix_from_euler_xyz_deg(solved.rotate_xyz_deg).T + np.array(solved.translate)
    world[:, 2] += box.translate[2] - world[:, 2].min()
    moves = dict(solved.shell_moves or {})
    # A pose the shell's check leaves out of the scene (`pose`: beyond the walls, or its moves undone) is no candidate.
    photo = 0.0 if moves.get("beyond_walls") or moves.get("wall_or_model_wrong") else seen(world, own_colors)[0]
    pick = np.random.default_rng(0).choice(len(samples), min(len(samples), 20000), replace=False)
    # The asset's side the photo's pose stood up (its rotation's inverse on the world's up), kept up in the box.
    up = matrix_from_euler_xyz_deg(solved.rotate_xyz_deg).T @ np.array([0.0, 0.0, 1.0])
    boxed, reshape = in_box(solved.id, samples[pick], colors[pick], box.size, box.translate, box.yaw_deg, seen,
                            up if asset.endswith(".usdc") else None)
    if boxed.iou <= photo:
        print(f"{solved.id}: the photo's pose kept, {photo:.2f} stood at its level (in its box {boxed.iou:.2f})", flush=True)
        return solved.model_copy(update={"shell_moves": moves | {"in_box_fit": boxed.iou, "photo_fit": round(photo, 3)}}), asset
    print(f"{solved.id}: stretched into its gate 4 box, {boxed.iou:.2f} (the photo's pose stood at its level {photo:.2f})", flush=True)
    fitted = f"./assets/{solved.id}/{solved.id}_fitted.usda"
    write_reshaped_asset(run_dir / fitted, run_dir / "assets" / solved.id / f"{solved.id}.usdc", reshape.tolist())
    return boxed.model_copy(update={"shell_moves": {"in_box": True, "photo_fit": round(photo, 3)}}), fitted


def rest_objects(
    run_dir: Path, scene: SceneLayout, inventory: Inventory, proxies: dict[str, dict],
    solved: dict[str, Vec3] | None = None,
) -> None:
    """Stand every object that rests on another object on it, supports first.

    Runs over the whole scene each time: moving a shelf should take its books
    along. Each object is rested from where it was solved (poses.json, or
    `solved` for poses not saved yet), not from where the last rest left it:
    otherwise every rest adds its small move to the last, and over many
    re-poses of the shelf a book climbs onto the shelf above.

    A small item with a gate 4 box (`boxes.json`, `aomma small-models`) is stood at its box's bottom instead: the
    support's level the depth shows (`stages.boxes.stand_on`), not its support's model, whose surface can be
    centimetres off (OfficeScan's cabinets 4-5 cm short dropped a 7 cm shell off its outline, 0.95 -> 0.16).
    It is not nudged inside the support model's edges either.
    """
    on = {o.id: o.on for o in inventory.objects}
    boxes_path = run_dir / "boxes.json"
    standing = {b["proxy"]["id"]: b["proxy"]["translate"][2] for b in json.loads(boxes_path.read_text())["boxes"]
                if b["kind"] == "small"} if boxes_path.exists() else {}
    placed = {o.name: o for o in scene.objects}
    poses_path = run_dir / "poses.json"
    start = {p["id"]: tuple(p["translate"]) for p in json.loads(poses_path.read_text())} if poses_path.exists() else {}
    start |= solved or {}

    def depth(object_id: str) -> int:
        chain = 0
        while on.get(object_id) in on and chain < len(on):
            object_id, chain = on[object_id], chain + 1
        return chain

    def world(placement: Placement) -> tuple[np.ndarray, np.ndarray]:
        """Rotation and offset taking the placement's asset into the world, with its scale folded in."""
        return placement.scale * matrix_from_euler_xyz_deg(placement.rotate_xyz_deg), np.array(placement.translate)

    for object_id in sorted((i for i in on if on[i] in placed and i in placed), key=depth):
        resting, support = placed[object_id], placed[on[object_id]]
        if not (resting.asset.endswith(".usdc") or "_fitted" in resting.asset) or (run_dir / "assets" / object_id / "flat.json").exists():
            continue  # still a box, or wall art
        if object_id in standing:
            if object_id in start:
                resting.translate = tuple(float(v) for v in start[object_id])
            turn, offset = world(resting)
            bottom = (sample_surface(run_dir / resting.asset, 5000)[0] @ turn.T + offset)[:, 2].min()
            resting.translate = (*resting.translate[:2], float(resting.translate[2] + standing[object_id] - bottom))
            continue
        if not (support.asset.endswith(".usdc") or "_fitted" in support.asset):
            continue
        if object_id in start:
            resting.translate = tuple(float(v) for v in start[object_id])
        turn, offset = world(support)
        normals, areas, centres = surface_facets(run_dir / support.asset)
        facets = (normals @ (turn / support.scale).T, areas * support.scale**2, centres @ turn.T + offset)
        turn, offset = world(resting)
        points = sample_surface(run_dir / resting.asset, 5000)[0] @ turn.T + offset
        move = rest_on(points.min(axis=0), points.max(axis=0), facets, proxies[on[object_id]]["yaw_deg"])
        resting.translate = tuple(float(v) for v in np.array(resting.translate) + move)


def line_up_items(
    run_dir: Path, scene: SceneLayout, proxies: dict[str, Proxy], built: set[str], image: Image.Image,
    faces: list[Wall], occlusions: dict,
) -> dict:
    """Line up a staged run's box-shaped large items with their neighbours, built-ins included (see `line_up`).

    Each move is kept only if it loses no more than `ITEM_KEEP_FIT_DROP` of the item's outline fit as the
    camera sees it past the walls, and puts no more of it past a wall; a kept one is moved in `scene`.
    Returns what was tried, by id, with the fit before and after and the share behind a wall.
    """
    camera, eye = scene.camera, scene.camera.matrix[:3, 3]
    placed = {o.name: o for o in scene.objects}
    large = LargeSurvey.model_validate_json((run_dir / "large_survey.json").read_text()) if (run_dir / "large_survey.json").exists() else None
    footprints, models = [], {}
    for oid in [o.id for o in large.objects] if large else []:
        placement = placed.get(oid)
        # Only items placed as their own model: one not yet posed still stands as its box from the list (in the
        # large stage, the stool's while the fridge was posed first).
        if placement is None or placement.left_out or Path(placement.asset).parent.name != oid:
            continue
        rotation = matrix_from_euler_xyz_deg(placement.rotate_xyz_deg)
        normals, areas, _ = surface_facets(run_dir / placement.asset)
        heading, share = squareness(normals @ rotation.T, areas)
        if share < SQUARE_SHARE:
            continue
        samples, colors = sample_surface(run_dir / placement.asset, 20000)
        models[oid] = (samples, colors)
        at = placement.scale * samples @ rotation.T + np.array(placement.translate)
        axes = np.array([[np.cos(np.radians(heading)), np.sin(np.radians(heading))], [-np.sin(np.radians(heading)), np.cos(np.radians(heading))]])
        low, high = np.percentile(at[:, :2] @ axes.T, [1, 99], axis=0)
        footprints.append(Footprint(
            id=oid, heading_deg=heading, centre=(low + high) / 2 @ axes, size=high - low,
            z=tuple(float(v) for v in np.percentile(at[:, 2], [1, 99])), steadiness=share,
        ))
    if footprints:
        footprints += [
            Footprint(id=oid, heading_deg=p.yaw_deg, centre=np.array(p.translate[:2]), size=np.array(p.size[:2]),
                      z=(p.translate[2], p.translate[2] + p.size[2]), fixed=True, steadiness=float(p.size[0] * p.size[1]))
            for oid, p in proxies.items() if oid in built
        ]
    record = {}
    for footprint in line_up(footprints, eye):
        if footprint.fixed or (abs(footprint.turn_deg) < 0.5 and np.abs(footprint.shift).max() < 0.01):
            continue
        oid, placement = footprint.id, placed[footprint.id]
        samples, colors = models[oid]
        mask = np.asarray(Image.open(run_dir / "masks" / f"{oid}.png")) > 0
        frame = occluders = None
        if (run_dir / "assets" / oid / "repaired").exists():
            frame = silhouette(proxies[oid], camera)
            occluders = in_front_mask(run_dir, occlusions[oid]["occluders"], mask.shape)

        def judged(translate, rotate) -> tuple[float, float, float]:
            at = placement.scale * samples @ matrix_from_euler_xyz_deg(rotate).T + np.array(translate)
            hidden = behind_walls(at, faces, eye)
            fit = 0.0 if hidden.all() else outline_fit(at[~hidden], colors[~hidden], mask, image, camera, frame, occluders)[0]
            return float(fit), share_past_walls(at, faces), float(hidden.mean())

        spin = rotation_z(footprint.turn_deg)
        centre = np.array([*footprint.centre, 0.0])
        translate = centre + spin @ (np.array(placement.translate) - centre) + np.array([*footprint.shift, 0.0])
        rotate = euler_xyz_deg(spin @ matrix_from_euler_xyz_deg(placement.rotate_xyz_deg))
        (fit_before, past_before, _), (fit_after, past_after, hidden) = judged(placement.translate, placement.rotate_xyz_deg), judged(translate, rotate)
        kept = fit_after >= fit_before - ITEM_KEEP_FIT_DROP and past_after <= past_before + 0.02
        record[oid] = {
            "turned_deg": round(footprint.turn_deg, 1), "moved_m": [round(float(v), 3) for v in footprint.shift],
            "fit": [round(fit_before, 3), round(fit_after, 3)], "hidden_by_wall": round(hidden, 2), "kept": kept,
        }
        print(
            f"{oid}: turned {footprint.turn_deg:+.1f} deg and moved {np.linalg.norm(footprint.shift):.2f} m to line up with "
            f"its neighbours, fit {fit_before:.2f} -> {fit_after:.2f}" + ("" if kept else ", put back"), flush=True,
        )
        if kept:
            placement.translate, placement.rotate_xyz_deg = tuple(float(v) for v in translate), rotate
    return record


def nearest_wall(run_dir: Path, object_id: str, camera: Camera) -> tuple[np.ndarray, float] | None:
    """The wall an object's proxy box is nearest, as a plane (normal into the room, offset)."""
    proxies = {p["id"]: p for p in json.loads((run_dir / "proxies.json").read_text())}
    centre = np.array(proxies[object_id]["translate"])
    planes = []
    for wall in json.loads((run_dir / "walls.json").read_text()):
        origin, _, normal = wall_face(Proxy(**wall), camera.matrix[:3, 3])
        planes.append((normal, float(normal @ origin)))
    return min(planes, key=lambda plane: abs(plane[0] @ centre - plane[1]), default=None)


def placement_facts(run_dir: Path, object_id: str) -> dict:
    """How an object's model sits in the scene now: its fit to the photo, and whether it is where a thing can be.

    `hidden_by_wall` is the share of the model that a wall stands in front of,
    seen from the photo's camera, and `off_floor_m` how far its lowest surface
    is above the floor (below, if negative), not counting a stray spike below
    it (see `lowest`). `distance_vs_photo` is how far from the camera its
    visible surface is, over where the depth map puts the object (1 is right,
    below 1 too near), and `size_vs_estimate` its size over the size the VLM
    estimated for the object. `inside_other` is the largest share of its volume
    (or the other's, if smaller) that another model also fills, and
    `inside_which` that model.
    """
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    placement = next(o for o in scene.objects if o.name == object_id)
    solved = {p["id"]: p for p in json.loads((run_dir / "poses.json").read_text())}[object_id]
    points, _ = sample_surface(run_dir / placement.asset, 20000)
    world = placement.scale * points @ matrix_from_euler_xyz_deg(placement.rotate_xyz_deg).T + np.array(placement.translate)
    estimated = next(o for o in Inventory.model_validate_json((run_dir / "inventory.json").read_text()).objects if o.id == object_id).size_m
    return {
        "outline_fit": round(solved["iou"], 2),
        "colour_error": round(solved["color_error"], 2),
        "hidden_by_wall": round(hidden_by_walls(world, wall_faces(run_dir, scene.camera), scene.camera.matrix[:3, 3]), 2),
        "off_floor_m": round(lowest(world[:, 2], trim=True), 2),
        "longest_side_m": round(placement.scale, 2),
        "distance_vs_photo": _distance_vs_photo(run_dir, object_id, world, scene.camera),
        "size_vs_estimate": round(placement.scale / max(estimated), 2),
        **_inside_other(run_dir, scene, object_id),
    }


def _inside_other(run_dir: Path, scene: SceneLayout, object_id: str) -> dict:
    """How much of an object's model another model also fills, at most, and which (see stages/collision.py)."""
    from aomma.stages.collision import VOXEL, Solid

    placed = placed_models(run_dir, scene, 20000)
    if object_id not in placed:
        return {"inside_other": None, "inside_which": None}
    mine = Solid(placed.pop(object_id))
    worst, which = 0.0, None
    for other_id, world in placed.items():
        # Only models whose boxes meet can share a voxel; skip the rest cheaply.
        low, high = np.floor(world.min(axis=0) / VOXEL), np.floor(world.max(axis=0) / VOXEL)
        if np.any(high < mine.origin) or np.any(low > mine.origin + mine.grid.shape):
            continue
        other = Solid(world)
        smaller = min(mine.volume, other.volume)
        share = mine.overlap(other) / smaller if smaller else 0.0
        if share > worst:
            worst, which = share, other_id
    return {"inside_other": round(worst, 2), "inside_which": which if worst > 0 else None}


def _distance_vs_photo(run_dir: Path, object_id: str, world: np.ndarray, camera: Camera) -> float | None:
    """Median, over the object's visible pixels the model covers, of the model's distance there over the depth map's."""
    mask = np.asarray(Image.open(run_dir / "masks" / f"{object_id}.png")) > 0
    occluders = json.loads((run_dir / "occlusion.json").read_text()).get(object_id, {}).get("occluders", [])
    visible = mask & ~in_front_mask(run_dir, occluders, mask.shape)
    measured = -load_points(run_dir)[..., 2]
    pixels, depth = project(world, camera)
    height, width = mask.shape
    inside = (pixels >= 0).all(axis=1) & (pixels[:, 0] < width) & (pixels[:, 1] < height) & (depth > 0)
    columns, rows, depth = pixels[inside, 0].astype(int), pixels[inside, 1].astype(int), depth[inside]
    # The nearest point on each pixel is the surface the camera sees.
    order = np.argsort(depth)
    _, first = np.unique((rows * width + columns)[order], return_index=True)
    rows, columns, depth = rows[order][first], columns[order][first], depth[order][first]
    judged = visible[rows, columns] & np.isfinite(measured[rows, columns]) & (measured[rows, columns] > 0)
    if judged.sum() < 10:
        return None
    return round(float(np.median(depth[judged] / measured[rows[judged], columns[judged]])), 2)
