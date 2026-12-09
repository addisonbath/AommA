"""The single-photo commands from before the staged run: list a photo's objects (`perceive`), lay them
out (`layout`), split an entry that holds several things (`split`), and the hand-made demo scene.

The path a photo took before the staged run (chapter 1); kept for the commands and lab scripts that still use it.
The staged run (`pipeline.staged`) is the main path.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.backends.comfy import ComfyClient
from aomma.config import load_config
from aomma.layout import Camera, Placement, SceneLayout
from aomma.pipeline.placement import pose
from aomma.pipeline.room_assets import build_room
from aomma.pipeline.runfiles import compose_and_render, load_points, overrides, save_points, usable_masks
from aomma.provenance import note_source
from aomma.render.blender import render
from aomma.services import comfy_client, vlm_for
from aomma.stages.depth import draw_depth, estimate_points
from aomma.stages.image import Intrinsics, load_working_image, to_jpeg
from aomma.stages.inventory import SPLIT_UP_TO, Inventory, draw_inventory, split_entry, take_inventory
from aomma.stages.occlusion import find_occlusions
from aomma.stages.pose import hidden_by_walls
from aomma.stages.proxy import depth_scale_correction, exclusive_masks, fit_proxies
from aomma.stages.room import fit_walls, wall_face
from aomma.stages.score import draw_wireframes, score_layout
from aomma.stages.segment import (
    MIN_BOX_IOU,
    MIN_FILL,
    MaskInfo,
    box_fills,
    describe_mask,
    draw_masks,
    judge_second_look,
    segment,
    segment_floor,
)
from aomma.stages.world import fit_camera_to_world, to_world
from aomma.usd.assets import write_proxy_box
from aomma.usd.compose import compose_scene
from aomma.vlm.ledger import Ledger

# An object must cover at least this share of the photo to be worth an entry of its own.
MIN_OBJECT_SHARE = 0.002
# name -> (size in meters, colour, translate, rotation about Z in degrees)
_DEMO_OBJECTS = {
    "ground": ((4.0, 4.0, 0.02), (0.45, 0.45, 0.45), (0.0, 0.0, -0.02), 0.0),
    "table": ((1.2, 0.6, 0.75), (0.55, 0.35, 0.2), (0.0, 0.0, 0.0), 0.0),
    "mug": ((0.08, 0.08, 0.10), (0.8, 0.2, 0.2), (-0.3, 0.05, 0.75), 0.0),
    "lamp": ((0.15, 0.15, 0.40), (0.9, 0.8, 0.3), (0.35, -0.05, 0.75), 30.0),
}


def perceive(image_path: Path, run_dir: Path, config_path: Path, vlm_name: str | None) -> None:
    """Run the perception stages on a photo: inventory, masks, depth, camera."""
    config = load_config(config_path)
    vlm = vlm_for(config, vlm_name, run_dir)
    (run_dir / "debug").mkdir(parents=True, exist_ok=True)
    ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)

    image, intrinsics = load_working_image(image_path, config.image_max_side)
    image.save(run_dir / "input.jpg", quality=90)
    note_source(run_dir, image_path)

    inventory, raw = take_inventory(image, vlm, ledger)
    (run_dir / "debug" / "inventory_raw.txt").write_text(raw)
    # A few things listed as one entry get an entry each, if each is big enough to
    # be worth a model; a large packed mass, or a huddle of tiny things, stays whole.
    for lumped in [obj.id for obj in inventory.objects if 1 < obj.count <= SPLIT_UP_TO and _box_share(obj) / obj.count >= MIN_OBJECT_SHARE]:
        split_entry(image, inventory, lumped, vlm, ledger)
    (run_dir / "inventory.json").write_text(inventory.model_dump_json(indent=2))
    draw_inventory(image, inventory).save(run_dir / "debug" / "inventory.jpg")

    comfy = comfy_client(config.comfy.light[0], run_dir)
    image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")

    masks, infos = segment(comfy, image_name, image.size, inventory)
    # A box the masks leave mostly uncovered holds something they missed: look at it again, once.
    doubtful = [oid for oid, fill in box_fills(inventory, masks).items() if fill < MIN_FILL]
    if doubtful:
        _relist(image, inventory, doubtful, vlm, ledger, comfy, image_name, masks, infos)
        (run_dir / "inventory.json").write_text(inventory.model_dump_json(indent=2))
        draw_inventory(image, inventory).save(run_dir / "debug" / "inventory.jpg")
    for oid, fill in box_fills(inventory, masks).items():
        infos[oid].fill = fill
    (run_dir / "masks").mkdir(exist_ok=True)
    for oid, mask in masks.items():
        Image.fromarray(mask).save(run_dir / "masks" / f"{oid}.png")
    (run_dir / "masks.json").write_text(
        json.dumps({oid: info.model_dump() for oid, info in infos.items()}, indent=2)
    )
    draw_masks(image, masks).save(run_dir / "debug" / "masks.jpg")
    Image.fromarray(segment_floor(comfy, image_name, image.size)).save(run_dir / "floor.png")

    # A focal length from EXIF is trusted; otherwise MoGe estimates the FOV.
    known_fov = intrinsics.fov_x_deg if intrinsics.source == "exif" else None
    points, fov = estimate_points(comfy, image_name, image.size, known_fov)
    if known_fov is None:
        intrinsics = intrinsics.with_fov_x(fov, "moge")
    points = save_points(run_dir, points)
    (run_dir / "camera.json").write_text(intrinsics.model_dump_json(indent=2))
    draw_depth(points).save(run_dir / "debug" / "depth.jpg")

    for entry in ledger.entries():
        print(
            f"{entry['stage']}: {entry['model']} {entry['input_tokens']} in / "
            f"{entry['output_tokens']} out, {entry['seconds']}s"
            + ("" if entry["billed"] else " (local, not billed)")
        )
    weak = [oid for oid, info in infos.items() if info.box_iou < MIN_BOX_IOU or info.fill < MIN_FILL]
    print(f"{len(inventory.objects)} objects, {len(weak)} with a doubtful mask: {', '.join(weak) or '-'}")
    print(f"camera: {intrinsics.fov_x_deg:.1f} deg horizontal FOV ({intrinsics.source}) -> {run_dir}")


def layout(run_dir: Path) -> None:
    """Build, render and score a proxy-box scene from a perceived run (milestone M2)."""
    image = Image.open(run_dir / "input.jpg")
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    intrinsics = Intrinsics.model_validate_json((run_dir / "camera.json").read_text())
    points = np.load(run_dir / "points.npy")
    floor = np.asarray(Image.open(run_dir / "floor.png")) > 0
    masks, unusable = usable_masks(run_dir, inventory)

    def fit(points: np.ndarray) -> tuple[np.ndarray, list]:
        camera_to_world = fit_camera_to_world(points, floor, np.any(list(masks.values()), axis=0))
        # Fit each box to the object's own pixels, but score it against the whole
        # mask: a shelf's box should cover the shelf including what stands on it.
        proxies = fit_proxies(
            image, to_world(points, camera_to_world), exclusive_masks(masks), inventory, camera_to_world[:3, 3]
        )
        return camera_to_world, proxies

    # Fit once to measure the objects, correct the depth map's overall scale
    # from their expected sizes, then fit again at the corrected scale.
    depth_scale = depth_scale_correction(fit(points)[1], inventory)
    (run_dir / "world.json").write_text(json.dumps({"depth_scale": depth_scale}))
    camera_to_world, proxies = fit(load_points(run_dir))
    camera = Camera(
        camera_to_world=tuple(camera_to_world.flatten()),
        focal_length_mm=intrinsics.focal_length_mm,
        sensor_width_mm=intrinsics.sensor_width_mm,
        width=intrinsics.width,
        height=intrinsics.height,
    )

    points_world = to_world(load_points(run_dir), camera_to_world)
    camera_position = camera_to_world[:3, 3]

    # Walls: whatever is neither an object nor the floor, well clear of the ground.
    occupied = np.any(list(masks.values()), axis=0)
    with np.errstate(invalid="ignore"):
        background = ~occupied & ~floor & (points_world[..., 2] > 0.15)
        shown = points_world[occupied & np.isfinite(points_world).all(axis=-1)]
    walls = fit_walls(image, points_world, background, camera_position, in_front=shown)
    objects = build_room(run_dir, image, points_world, camera, walls, ~occupied, ~occupied & ~floor)
    # The photo shows every object, so no wall may hide one; what still is hidden is seen through an opening.
    faces = [(*wall_face(wall, camera_position), wall.size[2]) for wall in walls]
    for object_id, mask in masks.items():
        seen = points_world[mask & np.isfinite(points_world).all(axis=-1)]
        if len(seen) and (share := hidden_by_walls(seen, faces, camera_position)) >= 0.2:
            print(f"{object_id}: {share:.0%} of what the photo shows of it is behind a wall (seen through an opening?)", flush=True)

    dropped = {oid for oid, entry in overrides(run_dir).items() if entry.get("drop")}
    for proxy in proxies:
        if proxy.id in dropped:
            continue  # the review judged that nothing real is there
        write_proxy_box(run_dir / "assets" / f"{proxy.id}.usda", proxy.size, proxy.color)
        placement = Placement(
            name=proxy.id,
            asset=f"./assets/{proxy.id}.usda",
            translate=proxy.translate,
            rotate_xyz_deg=(0.0, 0.0, proxy.yaw_deg),
        )
        # Keep a generated model if there is one; `aomma pose` then refines its placement.
        if (run_dir / "assets" / proxy.id / f"{proxy.id}.usdc").exists():
            placement.asset = f"./assets/{proxy.id}/{proxy.id}.usdc"
            placement.scale = max(proxy.size)
        objects.append(placement)
    scene = SceneLayout(camera=camera, objects=objects)

    occlusions = find_occlusions(exclusive_masks(masks), load_points(run_dir), inventory)
    (run_dir / "occlusion.json").write_text(
        json.dumps({oid: found.model_dump() for oid, found in occlusions.items()}, indent=2)
    )
    scores = score_layout(proxies, masks, camera)
    (run_dir / "proxies.json").write_text(json.dumps([p.model_dump() for p in proxies], indent=2))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2))
    draw_wireframes(image, proxies, camera).save(run_dir / "debug" / "layout.jpg")

    compose_and_render(run_dir, scene)

    skipped = [o.id for o in inventory.objects if o.id not in scores and o.id not in unusable]
    print(f"depth scale x{depth_scale:.2f}, camera {camera_to_world[2, 3]:.2f} m above the floor")
    print(f"{len(proxies)} proxies, mean silhouette IoU {np.mean(list(scores.values())):.2f}, {len(walls)} walls")
    if skipped:
        print(f"skipped (no 3D points): {', '.join(skipped)}")
    if unusable:
        print(f"skipped (mask nowhere near its box): {', '.join(unusable)}")
    print(f"-> {run_dir}/scene.usda, debug/layout.jpg, debug/compare.jpg")


def split(run_dir: Path, object_ids: list[str], config_path: Path, vlm_name: str | None) -> list[str]:
    """Look again at suspect inventory entries: split each into its parts, or group the parts under one mask.

    With no ids, every entry whose box the masks leave mostly uncovered is
    looked at. The layout is then rebuilt and the existing models placed
    again; new and regrouped objects still need models (`aomma assets`), and
    their ids are returned.
    """
    config = load_config(config_path)
    image = Image.open(run_dir / "input.jpg")
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0 for o in inventory.objects}
    infos = {oid: MaskInfo(**info) for oid, info in json.loads((run_dir / "masks.json").read_text()).items()}
    fills = box_fills(inventory, masks)
    ids = object_ids or [oid for oid, fill in fills.items() if fill < MIN_FILL]
    if not ids:
        print("every box is at least " + f"{MIN_FILL:.0%} covered by masks; nothing to look at again")
        return []
    for oid in ids:
        print(f"{oid}: box {fills[oid]:.0%} covered")

    comfy = comfy_client(config.comfy.light[0], run_dir)
    image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
    replaced = _relist(
        image, inventory, ids, vlm_for(config, vlm_name, run_dir),
        Ledger(run_dir / "usage.jsonl", config.max_billed_tokens), comfy, image_name, masks, infos,
    )
    for oid, fill in box_fills(inventory, masks).items():
        infos[oid].fill = fill

    kept = {o.id for o in inventory.objects}
    for old, (done, _) in replaced.items():
        if old not in kept:
            (run_dir / "masks" / f"{old}.png").unlink(missing_ok=True)
        # The model of an entry that was replaced, or whose mask changed, is set aside, not deleted.
        if done != "kept" and (run_dir / "assets" / old).is_dir():
            (run_dir / "assets_replaced").mkdir(exist_ok=True)
            (run_dir / "assets" / old).rename(run_dir / "assets_replaced" / old)
    for oid in kept:
        Image.fromarray(masks[oid]).save(run_dir / "masks" / f"{oid}.png")
    (run_dir / "inventory.json").write_text(inventory.model_dump_json(indent=2))
    (run_dir / "masks.json").write_text(json.dumps({oid: infos[oid].model_dump() for oid in infos if oid in kept}, indent=2))
    draw_inventory(image, inventory).save(run_dir / "debug" / "inventory.jpg")
    draw_masks(image, {oid: masks[oid] for oid in kept}).save(run_dir / "debug" / "masks.jpg")
    poses_path = run_dir / "poses.json"
    if poses_path.exists():
        poses_path.write_text(json.dumps([p for p in json.loads(poses_path.read_text()) if p["id"] in kept], indent=2))

    new = []
    for old, (done, entries) in replaced.items():
        print(f"{old}: {done} -> " + ", ".join(f"{oid} (box {infos[oid].fill:.0%} covered)" for oid in entries))
        new += entries if done != "kept" else []
    layout(run_dir)
    pose(run_dir, [])
    if new:
        print(f"next: aomma assets {run_dir} {' '.join(new)}")
    return new


def demo(run_dir: Path) -> None:
    """Build and render a hand-authored proxy scene (milestone M0)."""
    objects = []
    for name, (size, color, translate, yaw) in _DEMO_OBJECTS.items():
        write_proxy_box(run_dir / "assets" / f"{name}.usda", size, color)
        objects.append(
            Placement(
                name=name,
                asset=f"./assets/{name}.usda",
                translate=translate,
                rotate_xyz_deg=(0.0, 0.0, yaw),
            )
        )
    layout = SceneLayout(
        camera=Camera.looking_at((2.2, -2.4, 1.5), (0.0, 0.0, 0.6)),
        objects=objects,
    )

    (run_dir / "layout.json").write_text(layout.model_dump_json(indent=2))
    compose_scene(layout, run_dir / "scene.usda")
    render(run_dir / "scene.usda", run_dir / "render.png", layout.camera.width, layout.camera.height)
    print(f"Wrote {run_dir}/scene.usda and render.png")


def _box_share(obj) -> float:
    """Share of the photo an inventory entry's box covers."""
    x1, y1, x2, y2 = obj.bbox_2d
    return max(x2 - x1, 0) * max(y2 - y1, 0) / 1e6


def _relist(
    image: Image.Image,
    inventory: Inventory,
    object_ids: list[str],
    vlm,
    ledger: Ledger,
    comfy: ComfyClient,
    image_name: str,
    masks: dict[str, np.ndarray],
    infos: dict[str, MaskInfo],
) -> dict[str, tuple[str, list[str]]]:
    """Look again at each of `object_ids` and split it, group it, or leave it alone.

    The VLM lists again what the entry covers, from a close-up, and each thing
    it lists is segmented. Then:
    - split: every part's mask fills its own box, so each becomes an entry;
    - group: the parts do not separate cleanly, so the entry stays one object
      whose mask is everything found in its box;
    - keep: neither covers the box better than before, so nothing changes.

    `inventory`, `masks` and `infos` are updated in place. Returns, for each
    entry, what was done and the ids now standing for it.
    """
    outcome = {}
    for object_id in object_ids:
        entry = next(obj for obj in inventory.objects if obj.id == object_id)
        # Try the new listing on a copy, so a worse one can be dropped.
        relisted = inventory.model_copy(deep=True)
        parts = split_entry(image, relisted, object_id, vlm, ledger)
        part_masks, part_infos = segment(comfy, image_name, image.size, Inventory(objects=parts))
        done, together = judge_second_look(inventory, masks, object_id, relisted, part_masks)
        if done in ("split", "redrawn"):
            inventory.objects = relisted.objects
            masks.pop(object_id)
            infos.pop(object_id)
            masks.update(part_masks)
            infos.update(part_infos)
            outcome[object_id] = (done, [part.id for part in parts])
            continue
        if done == "grouped":
            masks[object_id] = together
            infos[object_id] = describe_mask(entry.bbox_2d, together, infos[object_id].prompt)
            entry.count = max(entry.count, len(parts))
        outcome[object_id] = (done, [object_id])
    return outcome
