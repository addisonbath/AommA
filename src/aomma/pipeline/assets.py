"""Making each item's 3D model: cropping it from the photo, repairing what hides it, generating the
model on a ComfyUI server, or building a flat picture straight from the photo.

Model generation is the slowest step (a bulky object's model has taken 55 minutes), so each model is cached by what
it was made from (`stages.asset.model_key`: the workflow, the crop, its field of view and the attempt), and each item
can be made again alone (`aomma asset`).
"""

import functools
import json
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.backends.comfy import ComfyClient
from aomma.config import Config, load_config
from aomma.layout import SceneLayout
from aomma.ops.batch import BatchProgress
from aomma.pipeline.placement import nearest_wall, pose
from aomma.pipeline.runfiles import compose_and_render, listed_small, overrides
from aomma.provenance import run_source
from aomma.render.blender import glb_to_usd
from aomma.services import QUEUE, comfy_client
from aomma.stages.asset import (
    MODEL_CACHE,
    cached_model,
    crop_background,
    crop_object,
    generate_model,
    in_object_crop,
    model_key,
)
from aomma.stages.flat import fit_flat_art, flat_art_texture, frame_normal_map, is_flat_art
from aomma.stages.image import Intrinsics, load_source
from aomma.stages.inventory import Inventory
from aomma.stages.large import BOTTOM_SHORT, below_mask, bottom_short, contents_id, cut_below_frame
from aomma.stages.proxy import Proxy
from aomma.stages.repair import (
    REPAIR_THRESHOLD,
    context_crop,
    crop_fov_deg,
    extend_below,
    fill_contents,
    in_crop,
    is_light,
    repair_object,
    where_it_can_be,
)
from aomma.usd.assets import write_picture_slab


def asset(run_dir: Path, object_id: str, config_path: Path) -> None:
    """Generate a real 3D model for one object and swap it in for its proxy box (milestone M3)."""
    config = load_config(config_path)
    # Flat wall art is painted from the photo instead of generated.
    if not _build_flat_art(run_dir, object_id):
        _generate_asset(run_dir, object_id, config, comfy_client(config.comfy.heavy[0], run_dir, heavy=True))
    compose_and_render(run_dir, _place_asset(run_dir, object_id))


def assets(run_dir: Path, object_ids: list[str], config_path: Path) -> None:
    """Generate and place a model for every object in a run, largest first.

    One object generates at a time on each heavy ComfyUI server. The scene is
    re-rendered as each finishes, and a failure on one object does not stop the
    rest. Existing models are reused.
    """
    config = load_config(config_path)
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    # Every object with a box, less those the review dropped, the largest mask first.
    chosen = overrides(run_dir)
    placed = {p["id"] for p in json.loads((run_dir / "proxies.json").read_text())} - {i for i, o in chosen.items() if o.get("drop")}
    area = {
        o.id: int((np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0).sum()) for o in inventory.objects
    }
    ids = sorted([i for i in (object_ids or area) if i in placed], key=lambda i: -area[i])

    # Each worker borrows a server for one object, so a server never has two of our jobs.
    idle: queue.Queue[ComfyClient] = queue.Queue()
    for url in config.comfy.heavy:
        idle.put(comfy_client(url, run_dir, heavy=True))

    progress = BatchProgress(run_dir, ids)

    # Flat wall art is painted from the photo in a moment, with no model to generate.
    failed = []
    total = len(ids)
    for object_id in list(ids):
        try:
            if not _build_flat_art(run_dir, object_id):
                continue
            progress.set(object_id, "placing")
            _place_asset(run_dir, object_id)
            pose(run_dir, [object_id])
            progress.set(object_id, "done")
        except Exception as error:
            failed.append(object_id)
            progress.set(object_id, "failed")
            print(f"{object_id}: FAILED: {error}", flush=True)
        ids.remove(object_id)

    # Take every model's place in the queue now, so the whole batch is in line
    # (and on show) from the start, not one object at a time.
    tickets = {object_id: QUEUE.enqueue("3d", f"3D model {run_dir.name}_{object_id}", run_dir.name) for object_id in ids}

    def generate(object_id: str) -> None:
        comfy = idle.get()
        progress.set(object_id, "generating")
        try:
            _generate_asset(run_dir, object_id, config, comfy, tickets[object_id])
        finally:
            # A place not used (the model already existed, or something failed first) is given up.
            QUEUE.cancel(tickets[object_id])
            idle.put(comfy)

    with ThreadPoolExecutor(max_workers=len(config.comfy.heavy)) as pool:
        jobs = {pool.submit(generate, object_id): object_id for object_id in ids}
        # Placing and posing edit shared files, so they happen here, one at a time.
        for number, job in enumerate(as_completed(jobs), start=total - len(ids) + 1):
            object_id = jobs[job]
            print(f"[{number}/{total}] {object_id}", flush=True)
            try:
                job.result()
                progress.set(object_id, "placing")
                _place_asset(run_dir, object_id)
                pose(run_dir, [object_id])
                progress.set(object_id, "done")
            except Exception as error:
                failed.append(object_id)
                progress.set(object_id, "failed")
                print(f"{object_id}: FAILED: {error}", flush=True)
    print(f"done: {total - len(failed)} of {total} objects placed" + (f"; failed: {', '.join(failed)}" if failed else ""))


def _generate_asset(run_dir: Path, object_id: str, config: Config, comfy: ComfyClient, ticket: int | None = None) -> None:
    """Crop one object, generate its model on `comfy` and convert it to USD.

    Writes only this object's own files, so several can run at once. `ticket`
    is a place in the job queue taken earlier for the model.
    """
    source = load_source(run_source(run_dir))
    mask = np.asarray(Image.open(run_dir / "masks" / f"{object_id}.png")) > 0
    asset_dir = run_dir / "assets" / object_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    glb_path = asset_dir / f"{object_id}.glb"
    # Generation takes many minutes, so an existing model is reused; delete it to regenerate.
    if not glb_path.exists():
        override = overrides(run_dir).get(object_id, {})
        # A run imported with a seed offset draws every model from other seeds (a second draw of the same shot).
        attempt = override.get("attempt", 0) + json.loads((run_dir / "run.json").read_text()).get("seed_offset", 0)
        occlusion = json.loads((run_dir / "occlusion.json").read_text())[object_id]
        (asset_dir / "repaired").unlink(missing_ok=True)
        background = crop_background(config.image_to_3d_workflow)
        inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
        entry = next(o for o in inventory.objects if o.id == object_id)
        # The mask stopping well short of the box's bottom is a hidden bottom, whatever hides it.
        bottom_hidden = entry.on == "floor" and bottom_short(mask, entry.bbox_2d) > BOTTOM_SHORT
        # Or the photo's bottom edge cuts it off, which its box shows reaching below the frame.
        corners = _box_corners_px(run_dir, object_id, mask.shape) if entry.on == "floor" else None
        cut_rows = cut_below_frame(mask, corners) if corners is not None else 0
        # The picture the model is generated from, made one of three ways: redrawn whole when too much of the object
        # is hidden; its contents filled in when things stand inside it; or cropped from the photo as seen.
        if occlusion["hidden_edge"] >= REPAIR_THRESHOLD or bottom_hidden or cut_rows or override.get("repair"):
            # Too much of the object is hidden to model it as seen: redraw it whole first.
            holds_things = contents_id(object_id) in occlusion["occluders"] or any(
                o.on == object_id for o in inventory.objects + listed_small(run_dir) if o.id in occlusion["occluders"]
            )
            beyond = None
            if cut_rows:
                # The redraw is given the photo carried down to the box's foot, black there, to draw what the edge cuts.
                source, mask, beyond = extend_below(source, mask, cut_rows, corners)
                print(f"{object_id}: the photo's edge cuts its lower {cut_rows} px off; redrawn down to the floor", flush=True)
            context, context_side = context_crop(source, mask)
            redraw = functools.partial(
                repair_object, comfy_client(config.comfy.light[0], run_dir), config.repair_workflow, context,
                entry.description, holds_things, f"{run_dir.name}_{object_id}", seed=1 + attempt, to_floor=beyond is not None,
            )
            picture, subject = redraw()
            # The matting cannot tell a light object from the white backdrop, so a light one is drawn again on black.
            if is_light(picture, in_crop(mask, mask, picture.width)):
                picture, subject = redraw(backdrop="black")
            occluders = [_taller(np.asarray(Image.open(run_dir / "masks" / f"{oid}.png")) > 0, mask.shape[0])
                         for oid in occlusion["occluders"]]
            if bottom_hidden:
                occluders.append(below_mask(mask, entry.bbox_2d))
            if beyond is not None:
                occluders.append(beyond)
            # The redraw may only add the object where the photo leaves room for it: on its own mask, or behind
            # what hid it.
            subject &= in_crop(where_it_can_be(mask, occluders), mask, picture.width)
            before_after = Image.new("RGB", (context.width * 2, context.height))
            before_after.paste(context, (0, 0))
            before_after.paste(picture, (context.width, 0))
            before_after.save(run_dir / "debug" / f"repair_{object_id}.jpg")
            crop, side = crop_object(picture, subject, background=background)
            # The redrawn picture covers the same view as the context crop.
            side = side * context_side / picture.width
            (asset_dir / "repaired").touch()
        elif contents_id(object_id) in occlusion["occluders"]:
            # Things stand inside it (stage 3's), cut out of its crop: the holes are filled before it is modelled.
            holes = np.asarray(Image.open(run_dir / "masks" / f"{contents_id(object_id)}.png")) > 0
            cutout, side = crop_object(source, mask, background=background)
            outline = mask | holes
            picture, subject = fill_contents(
                comfy_client(config.comfy.light[0], run_dir), config.repair_workflow, cutout,
                in_object_crop(holes, outline, source.size), in_object_crop(outline, outline, source.size),
                entry.description, f"{run_dir.name}_{object_id}", seed=1 + attempt,
            )
            before_after = Image.new("RGB", (cutout.width * 2, cutout.height))
            before_after.paste(cutout, (0, 0))
            before_after.paste(picture, (cutout.width, 0))
            before_after.save(run_dir / "debug" / f"repair_{object_id}.jpg")
            crop, filled_side = crop_object(picture, subject, background=background)
            # The filled picture covers the same view as the cut-out.
            side = filled_side * side / picture.width
            # Modelled from a redrawn picture: posed from its box, judged only where nothing stands in front.
            (asset_dir / "repaired").touch()
        else:
            crop, side = crop_object(source, mask, background=background)
        crop.save(run_dir / "debug" / f"crop_{object_id}.jpg")
        # The crop is a narrow slice of the photo's view: its field of view follows
        # from how many source pixels it spans and the focal length in those pixels.
        intrinsics = Intrinsics.model_validate_json((run_dir / "camera.json").read_text())
        focal_px = intrinsics.focal_length_mm / intrinsics.sensor_width_mm * source.width
        fov = crop_fov_deg(side, focal_px)
        # A model made before from the same crop is taken from the cache; a new one waits for the server's memory.
        key = model_key(config.image_to_3d_workflow, crop, fov, attempt)
        from_cache = cached_model(key) is not None
        if not from_cache:
            comfy.wait_for_memory(config.min_free_memory_gb)
        glb_path.write_bytes(
            generate_model(comfy, config.image_to_3d_workflow, crop, fov, f"{run_dir.name}_{object_id}", attempt, ticket)
        )
        (asset_dir / "model.json").write_text(json.dumps({"model_key": key, "from_cache": from_cache}) + "\n")
        if from_cache:
            print(f"{object_id}: model {key} taken from {MODEL_CACHE}", flush=True)
    # The scene is composed in USD, so the generator's GLB is converted (through Blender).
    glb_to_usd(glb_path, asset_dir / f"{object_id}.usdc")
    print(f"{object_id}: {glb_path.stat().st_size / 1e6:.1f} MB model -> {asset_dir}", flush=True)


def _box_corners_px(run_dir: Path, object_id: str, shape: tuple[int, int]) -> np.ndarray | None:
    """An item's box's 8 corners as pixel positions (x, y) in a mask of `shape`, which may lie past the photo's
    edges; None for an item with no box, or one reaching behind the camera."""
    from aomma.stages.forms import project_px
    from aomma.stages.score import box_corners

    proxies = [Proxy(**p) for p in json.loads((run_dir / "proxies.json").read_text()) if p["id"] == object_id]
    if not proxies:
        return None
    camera = SceneLayout.model_validate_json((run_dir / "layout.json").read_text()).camera
    corners = box_corners(proxies[0])
    if (((corners - camera.matrix[:3, 3]) @ camera.matrix[:3, :3])[:, 2] >= 0).any():
        return None
    return project_px(camera, corners) * np.array([shape[1] / camera.width, shape[0] / camera.height])


def _taller(mask: np.ndarray, height: int) -> np.ndarray:
    """`mask` with empty rows added below to `height` (see `repair.extend_below`)."""
    return np.pad(mask, ((0, height - mask.shape[0]), (0, 0))) if height > mask.shape[0] else mask


def _build_flat_art(run_dir: Path, object_id: str) -> bool:
    """Build a flat wall object (picture, poster) as a slab painted from the photo.

    Returns False, having done nothing, for any other kind of object. The slab's
    place on the wall follows from its mask, so it is saved here for `pose` to use.
    """
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    obj = next(o for o in inventory.objects if o.id == object_id)
    camera = SceneLayout.model_validate_json((run_dir / "layout.json").read_text()).camera
    wanted = is_flat_art(obj) or overrides(run_dir).get(object_id, {}).get("flat")
    wall = nearest_wall(run_dir, object_id, camera) if wanted else None
    if wall is None:
        return False
    mask = np.asarray(Image.open(run_dir / "masks" / f"{object_id}.png")) > 0
    art = fit_flat_art(mask, camera, wall, min(obj.size_m), Image.open(run_dir / "input.jpg"))
    source = load_source(run_source(run_dir))
    asset_dir = run_dir / "assets" / object_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    texture = flat_art_texture(source, art, camera)
    texture.save(asset_dir / f"{object_id}.png")
    # A frame found in the picture is raised with a normal map; without one the slab stays smooth.
    normal_path = asset_dir / f"{object_id}_normal.png"
    normal_map = frame_normal_map(texture)
    if normal_map is not None:
        normal_map.save(normal_path)
    else:
        normal_path.unlink(missing_ok=True)
    # Like every asset, the slab's longest side is 1 m; its placement scales it back up.
    longest = max(art.size)
    write_picture_slab(
        asset_dir / f"{object_id}.usdc", tuple(side / longest for side in art.size), asset_dir / f"{object_id}.png",
        normal_path if normal_map is not None else None,
    )
    (asset_dir / "flat.json").write_text(art.model_dump_json(indent=2))
    print(
        f"{object_id}: flat, {art.size[0]:.2f} x {art.size[2]:.2f} m, painted from the photo, "
        f"{'raised frame' if normal_map is not None else 'no frame found'} -> {asset_dir}",
        flush=True,
    )
    return True


def _place_asset(run_dir: Path, object_id: str) -> SceneLayout:
    """Swap an object's generated model into the layout in place of its proxy box."""
    # The asset's longest side is 1 m, so scaling by the proxy's longest side
    # gives it the right size. `pose` then solves its orientation and position.
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    proxies = {p["id"]: p for p in json.loads((run_dir / "proxies.json").read_text())}
    placement = next(o for o in scene.objects if o.name == object_id)
    placement.asset = f"./assets/{object_id}/{object_id}.usdc"
    placement.scale = max(proxies[object_id]["size"])
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    return scene
