"""The first stage of a staged run: survey the photo and build only the room's shell (floor, walls,
built-ins), then measure how well it stands where the photo shows it.

Everything later is placed inside the shell, so its walls and floor are built only from what was measured: no
floor placed out of view, no scale assumed from standard heights. The switches here are recorded with every run
(`switches.SWITCHES`).
"""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.backends.comfy import ComfyClient
from aomma.config import Config, load_config
from aomma.layout import Camera, Placement, SceneLayout
from aomma.pipeline.checks import depth_check
from aomma.pipeline.room_assets import build_room
from aomma.pipeline.runfiles import compose_and_render, is_metric, load_points, save_points, wall_faces
from aomma.pipeline.squareup import square_built_ins
from aomma.provenance import run_source
from aomma.services import comfy_client, vlm_for
from aomma.stages import world as world_module
from aomma.stages.depth import LIDAR_SURE, draw_depth, estimate_points, lidar_pixels, lidar_points
from aomma.stages.floor import Drawer, FloorSurvey, draw_texture, take_floor_survey
from aomma.stages.image import Intrinsics, load_working_image, to_jpeg
from aomma.stages.inventory import Inventory, draw_inventory
from aomma.stages.large import LargeSurvey
from aomma.stages.pose import hidden_by_walls
from aomma.stages.proxy import Proxy, exclusive_masks, fit_proxies
from aomma.stages.room import (
    built_in_ends,
    cut_openings,
    fit_walls,
    merge_walls,
    reach_frame,
    tidy_walls,
    wall_behind,
    wall_face,
)
from aomma.stages.score import BUILT_IN_EDGE, draw_wireframes
from aomma.stages.segment import (
    MIN_FILL,
    MIN_USABLE_BOX_IOU,
    MaskInfo,
    box_fills,
    describe_mask,
    draw_masks,
    segment,
    segment_floor,
    segment_surface,
)
from aomma.stages.shell import Survey, floor_from_heights, scale_from_heights, take_survey, wall_agreement
from aomma.stages.square import chamfered_corners, room_grid_deg
from aomma.stages.world import camera_over_floor, facing, fit_floor, surface_normals, to_world
from aomma.usd.assets import write_proxy_box
from aomma.vlm.ledger import Ledger

# A wall segmented from its own box need only be this tall: a backsplash may be all that shows of it.
_OWN_WALL_MIN_HEIGHT_M = 0.25
# A built-in's pixels inside one of the survey's openings don't set a wall back: they are what the opening shows,
# behind the wall. On by default since its milestone round (BedroomScan 005: wall_depth 0.31 -> 1.0, nothing else
# moved, passed by eye).
OPENINGS_DONT_PUSH_WALLS = True
# The depth map scaled from the tops of counters, base cabinets and doors at their standard heights. Off by default:
# a scale is measured (the LiDAR) or left as the depth model gives it, never assumed from what heights things usually
# have. MoGe's depth is within 2-3% of the LiDAR (median) on the development runs either way, while on KitchenNew 014
# the tops disagreed (a tall pantry listed as base cabinets, cabinet doors as doors) and the scale swung 0.84, 1.32
# and 1.04 across builds, 27% off the LiDAR at worst against 4% as measured.
SCALE_FROM_HEIGHTS = False
# A photo run takes the world's up from the phone's gravity, as a depth run takes it from its pose, so only the
# floor's height is left to find. Without it a run with no floor in view assumed a level camera: 10 of the 54 dev
# photo runs had their up more than 10 degrees off ARKit's gravity (7 over 30, up to 86), and those 7 scored 34.6 cm
# seen against 19.7 for the rest; on one, a book on a level surface seen from above became a wall, and qwen4's
# answer about it moved the input's score by 12-30 cm between builds. Off until judged in a round
# (`lab/with.py photo_gravity`).
PHOTO_GRAVITY = False
# A wall whose mask is less than this share its own (not a built-in's, an opening's or floor) is placed behind its built-ins, or
# without them is not fitted.
_OWN_WALL_MIN_SHARE = 0.1
# A ceiling pixel stands at least this high; OfficeScan 007's ceiling is 2.56 m up. Starting value.
_CEILING_MIN_M = 2.0


def shell(run_dir: Path, config_path: Path, vlm_name: str | None) -> None:
    """The first stage of a staged run: survey the photo, then build the room alone (floor, walls, built-ins) and measure it.

    A run surveyed before is only built again, from the same survey, masks
    and depth, so a change to the building can be compared on equal terms.
    """
    # The surveys run once each: every later build of the shell reads what they wrote. camera.json is the room
    # survey's last file, so its absence means the survey never finished.
    if not (run_dir / "camera.json").exists():
        if not _survey_room(run_dir, config_path, vlm_name):
            return
    config = load_config(config_path)
    if not (run_dir / "floor_survey.json").exists():
        _survey_floor(run_dir, config, vlm_name)
    if not (run_dir / "faces.json").exists():
        _built_in_faces(run_dir, config, vlm_name)

    # Building needs the light ComfyUI server too: floor textures are drawn and walls segmented again from points.
    comfy = comfy_client(config.comfy.light[0], run_dir)

    def draw(crop: Image.Image, material: str, name: str, grained: bool) -> Image.Image:
        return draw_texture(comfy, config.floor_texture_workflow, crop, material, f"{run_dir.name}_{name}", grained)

    build_shell(run_dir, draw, comfy, wall_confirm_with(run_dir, config, vlm_name))


def wall_confirm_with(run_dir: Path, config, vlm_name: str | None) -> tuple | None:
    """The VLM and ledger the shell's wall confirm asks with, or None when the switch is off. Every shell build takes
    it, the large stage's rebuild too, or the rebuild would take the confirm's edits out again."""
    from aomma.stages import wallconfirm

    if not wallconfirm.WALL_CONFIRM:
        return None
    return vlm_for(config, vlm_name, run_dir), Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)


def _survey_room(run_dir: Path, config_path: Path, vlm_name: str | None) -> bool:
    """Survey the photo and segment and measure what the room is built of; False if it is not indoors.

    Writes survey.json, masks/ and masks.json (each wall, built-in and
    opening), floor.png, ceiling.png, points.npy and camera.json; masks/wall_text.png if no
    wall could be segmented from its box.
    """
    config = load_config(config_path)
    vlm = vlm_for(config, vlm_name, run_dir)
    (run_dir / "debug").mkdir(parents=True, exist_ok=True)
    ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
    # The stages work on this upright, downscaled copy (input.jpg); only crops for models and painted sheets go
    # back to the original.
    image, intrinsics = load_working_image(run_source(run_dir), config.image_max_side)
    image.save(run_dir / "input.jpg", quality=90)

    # One VLM question: is this indoors, what room, and the box of each wall, built-in and opening.
    survey, raw = take_survey(image, vlm, ledger)
    (run_dir / "debug" / "survey_raw.txt").write_text(raw)
    (run_dir / "survey.json").write_text(survey.model_dump_json(indent=2))
    print(
        f"{'indoors' if survey.indoor else 'outdoors'}, {survey.room_type}; "
        f"walls: {', '.join(o.id for o in survey.walls) or '-'}; built in: {', '.join(o.id for o in survey.built_ins) or '-'}; "
        f"openings: {', '.join(o.id for o in survey.openings) or '-'}",
        flush=True,
    )
    for object_id, missing in survey.incomplete.items():
        print(f"left out {object_id}: the survey reply has no {', '.join(missing)} for it", flush=True)
    if not survey.indoor:
        print("not indoors: a staged run builds rooms only, so it stops here")
        return False
    everything = Inventory(objects=survey.walls + survey.built_ins + survey.openings)
    draw_inventory(image, everything).save(run_dir / "debug" / "inventory.jpg")

    comfy = comfy_client(config.comfy.light[0], run_dir)
    image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
    # Each wall is segmented from its own box, as objects are: one text prompt for "wall" found only the most striking.
    masks, infos = segment(comfy, image_name, image.size, everything) if everything.objects else ({}, {})
    for oid, fill in box_fills(everything, masks).items():
        infos[oid].fill = fill
    (run_dir / "masks").mkdir(exist_ok=True)
    for oid, mask in masks.items():
        Image.fromarray(mask).save(run_dir / "masks" / f"{oid}.png")
    (run_dir / "masks.json").write_text(json.dumps({oid: info.model_dump() for oid, info in infos.items()}, indent=2))
    # The floor and ceiling have no boxes: each is segmented from a text prompt over the whole photo.
    floor = segment_floor(comfy, image_name, image.size)
    Image.fromarray(floor).save(run_dir / "floor.png")
    Image.fromarray(segment_surface(comfy, image_name, image.size, "ceiling")).save(run_dir / "ceiling.png")
    usable = {oid for oid, info in infos.items() if info.box_iou >= MIN_USABLE_BOX_IOU}
    if not any(o.id in usable for o in survey.walls):
        print("no wall found from its box: falling back to one text prompt for \"wall\"", flush=True)
        Image.fromarray(segment_surface(comfy, image_name, image.size, "wall")).save(run_dir / "masks" / "wall_text.png")

    # Depth for every pixel (MoGe). The field of view comes from the photo's EXIF when it has one; otherwise the depth
    # model's own estimate is taken for it.
    known_fov = intrinsics.fov_x_deg if intrinsics.source == "exif" else None
    points, fov = estimate_points(comfy, image_name, image.size, known_fov)
    if known_fov is None:
        intrinsics = intrinsics.with_fov_x(fov, "moge")
    points = save_points(run_dir, points)
    (run_dir / "camera.json").write_text(intrinsics.model_dump_json(indent=2))
    draw_depth(points).save(run_dir / "debug" / "depth.jpg")
    return True


def _survey_floor(run_dir: Path, config: Config, vlm_name: str | None) -> None:
    """Survey the floor's materials and segment each from its box; writes floor_survey.json and masks/floor_<id>.png.

    Its own question, after the room's survey, so that a run surveyed before
    floors were told apart gets one without being surveyed again.
    """
    vlm = vlm_for(config, vlm_name, run_dir)
    ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
    image = Image.open(run_dir / "input.jpg")
    survey, raw = take_floor_survey(image, vlm, ledger)
    (run_dir / "debug" / "floor_survey_raw.txt").write_text(raw)
    print(f"floor: {', '.join(f'{f.id} ({survey.kinds[f.id]}: {f.description})' for f in survey.floors) or '-'}", flush=True)
    if survey.floors:
        comfy = comfy_client(config.comfy.light[0], run_dir)
        image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
        masks, infos = segment(comfy, image_name, image.size, Inventory(objects=survey.floors))
        for oid, mask in masks.items():
            Image.fromarray(mask).save(run_dir / "masks" / f"floor_{oid}.png")
        survey.box_iou = {oid: info.box_iou for oid, info in infos.items()}
    (run_dir / "floor_survey.json").write_text(survey.model_dump_json(indent=2))


def _built_in_faces(run_dir: Path, config: Config, vlm_name: str | None) -> None:
    """Look again, face by face, at each built-in whose mask covers less than half its box (`stages.faces`); keep the
    faces if the built-in's mask and its faces together cover more of its box.

    The masks as first segmented are kept in masks/from_box/ and every look starts from there. Writes faces.json (for
    each built-in looked at: its faces, its box's cover before and after, and whether the faces were taken) and
    masks/faces/<built-in>__<face>.png, and updates the built-in's mask and its entry in masks.json.
    """
    from aomma.stages.faces import as_inventory, from_faces, list_faces

    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    infos = {oid: MaskInfo.model_validate(info) for oid, info in json.loads((run_dir / "masks.json").read_text()).items()}
    kept = run_dir / "masks" / "from_box"
    everything = Inventory(objects=survey.walls + survey.built_ins + survey.openings)

    def first(oid: str) -> np.ndarray:
        path = kept / f"{oid}.png" if (kept / f"{oid}.png").exists() else run_dir / "masks" / f"{oid}.png"
        return np.asarray(Image.open(path)) > 0

    masks = {o.id: first(o.id) for o in everything.objects if o.id in infos and (run_dir / "masks" / f"{o.id}.png").exists()}
    # A built-in is doubtful when its mask is near its box but fills too little of it (`MIN_FILL`): the mask may
    # have caught only a part of it.
    fills = box_fills(everything, masks)
    doubtful = [o for o in survey.built_ins if o.id in masks and infos[o.id].box_iou >= MIN_USABLE_BOX_IOU
                and fills[o.id] < MIN_FILL]
    found: dict[str, dict] = {}
    if doubtful:
        vlm = vlm_for(config, vlm_name, run_dir)
        ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
        image = Image.open(run_dir / "input.jpg").convert("RGB")
        comfy = comfy_client(config.comfy.light[0], run_dir)
        image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
        (run_dir / "masks" / "faces").mkdir(parents=True, exist_ok=True)
        kept.mkdir(parents=True, exist_ok=True)
        for entry in doubtful:
            faces, raw = list_faces(image, entry, vlm, ledger)
            record = {"faces": [f.model_dump() for f in faces], "fill_before": fills[entry.id], "fill_after": fills[entry.id],
                      "taken": False, "raw": raw}
            if faces:
                # Segment each face on its own, then join them to the first mask; kept only if the box is covered more.
                listed = as_inventory(entry, faces)
                face_masks, _ = segment(comfy, image_name, image.size, listed)
                for oid, mask in face_masks.items():
                    Image.fromarray(mask).save(run_dir / "masks" / "faces" / f"{oid}.png")
                together = from_faces(masks[entry.id], listed, face_masks)
                after = box_fills(everything, masks | {entry.id: together})[entry.id]
                record["fill_after"] = after
                if after > fills[entry.id]:
                    # The first mask is saved once, so a later look starts from it, not from this one.
                    if not (kept / f"{entry.id}.png").exists():
                        Image.fromarray(masks[entry.id]).save(kept / f"{entry.id}.png")
                    masks[entry.id] = together
                    Image.fromarray(together).save(run_dir / "masks" / f"{entry.id}.png")
                    infos[entry.id] = describe_mask(entry.bbox_2d, together, "faces")
                    record["taken"] = True
            found[entry.id] = record
            print(f"{entry.id}: {len(faces)} faces ({', '.join(f.id for f in faces) or '-'}); box covered "
                  f"{record['fill_before']:.2f} -> {record['fill_after']:.2f}" + ("" if record["taken"] else ", not taken"), flush=True)
        for oid, fill in box_fills(everything, masks).items():
            if oid in infos:
                infos[oid].fill = fill
        (run_dir / "masks.json").write_text(json.dumps({oid: info.model_dump() for oid, info in infos.items()}, indent=2))
    (run_dir / "faces.json").write_text(json.dumps(found, indent=2))


def build_shell(run_dir: Path, draw: Drawer | None = None, comfy: ComfyClient | None = None, confirm_with: tuple | None = None) -> None:
    """Build the room from a surveyed run: floor, walls and built-ins; then measure it.

    The depth map is scaled from the standard heights of counters and doors; with none of them, or when its
    depth is fitted to the LiDAR, it is left as measured.

    Writes wall.png, inventory.json (the built-ins, the run's first objects),
    world.json, walls.json, proxies.json, layout.json and the render; and
    shell.json, which says how well the walls stand where the photo shows wall
    (see `wall_agreement`), how much of each built-in a wall hides, and the
    depth check of the whole shell.

    With `comfy`, the walls are segmented again from points on their bare surface once the
    room's up is known (`_walls_from_points`). With `confirm_with` (a VLM and its ledger, when
    `wallconfirm.WALL_CONFIRM`), the wall masks are checked against depth's walls piece by piece (`stages.wallconfirm`).
    """
    # A run rebuilt from its survey may come without its debug pictures (a round's copy leaves them out).
    (run_dir / "debug").mkdir(parents=True, exist_ok=True)
    image = Image.open(run_dir / "input.jpg")
    intrinsics = Intrinsics.model_validate_json((run_dir / "camera.json").read_text())
    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    infos = json.loads((run_dir / "masks.json").read_text())
    floor = np.asarray(Image.open(run_dir / "floor.png")) > 0
    points = np.load(run_dir / "points.npy")

    # A mask nowhere near its box is not of the thing: it neither builds nor scales anything.
    usable = {
        oid: np.asarray(Image.open(run_dir / "masks" / f"{oid}.png")) > 0
        for oid, info in infos.items() if info["box_iou"] >= MIN_USABLE_BOX_IOU
    }
    wall_masks = {o.id: usable[o.id] for o in survey.walls if o.id in usable}
    if not wall_masks:
        wall_masks = {"wall": np.asarray(Image.open(run_dir / "masks" / "wall_text.png")) > 0}
    # A wall's box takes in what hangs on it, so its mask does too: every built-in is built, and its pixels
    # are not the wall's. (The kitchen's wall cabinets were once dropped as "mostly wall".)
    built_masks = {o.id: usable[o.id] for o in survey.built_ins if o.id in usable}
    built = Inventory(objects=[o for o in survey.built_ins if o.id in built_masks])
    (run_dir / "inventory.json").write_text(built.model_dump_json(indent=2))

    measurable = built_masks | {o.id: usable[o.id] for o in survey.openings if o.id in usable}
    structure = np.any(list(measurable.values()), axis=0) if measurable else np.zeros(image.size[::-1], dtype=bool)
    scaled = Inventory(objects=[o for o in survey.built_ins + survey.openings if o.id in measurable])

    # With the capture's pose the floor's tilt is given, and with its LiDAR the floor's height is measured.
    known = known_floor(run_dir, floor, points)

    floor_seen = {}

    def fit(points: np.ndarray) -> tuple[np.ndarray, list[Proxy], list[str]]:
        """The camera over the floor, the built-ins' and openings' boxes, and what placed the floor if it is out of view."""
        found = fit_floor(points, floor, structure, **known)
        floor_seen["seen"] = bool(found.seen)
        camera_to_world = found.camera_to_world

        def boxes(camera_to_world: np.ndarray) -> list[Proxy]:
            world = to_world(points, camera_to_world)
            return fit_proxies(image, world, exclusive_masks(measurable), scaled, camera_to_world[:3, 3],
                               found.seen or not world_module.NO_FLOOR_OUT_OF_VIEW) if measurable else []

        proxies = boxes(camera_to_world)
        # A floor out of view is a guess, often a counter's top: the tops of counters, whose heights vary little,
        # say where it is instead.
        if not found.seen and not world_module.NO_FLOOR_OUT_OF_VIEW and (placed := floor_from_heights(survey, proxies, float(camera_to_world[2, 3]))) is not None:
            drop, used = placed
            camera_to_world = camera_over_floor(camera_to_world[2, :3], float(camera_to_world[2, 3]) + drop)
            return camera_to_world, boxes(camera_to_world), used
        return camera_to_world, proxies, []

    # The depth map's overall scale comes from the tops of counters and doors, whose heights vary little;
    # with none of them, it is left as measured. A run given the LiDAR has its depth measured already.
    raw_camera, measured, floor_by = fit(points)
    if floor_by:
        print(f"floor: out of view, placed from the tops of {', '.join(floor_by)}", flush=True)
    if is_metric(run_dir):
        depth_scale, scaled_by, how = 1.0, [], "none: the depth is fitted to the LiDAR"
    elif not SCALE_FROM_HEIGHTS:
        depth_scale, scaled_by, how = 1.0, [], "left as measured (no scale from standard heights)"
    elif floor_by:
        # Those tops are at their standard heights by construction, so they say nothing of the scale.
        depth_scale, scaled_by, how = 1.0, [], "the floor placed from the tops of standard height: left as measured"
    else:
        depth_scale, scaled_by, how = scale_from_heights(survey, measured, float(raw_camera[2, 3]))
    world = {"depth_scale": depth_scale, "scaled_by": scaled_by, "how": how, "floor_by": floor_by}
    # Written before the fit below, which reads the depth scale back from it (`load_points`).
    (run_dir / "world.json").write_text(json.dumps(world))
    camera_to_world, _, _ = fit(load_points(run_dir))
    # Whether the floor was seen, so that the label map gives floor.png's pixels to the floor only then: with the floor
    # out of view the segmenter's "floor" is something else (KitchenScan 011's backsplash, 0.8% of its photo).
    # With the floor out of view and none placed (`stages.world.NO_FLOOR_OUT_OF_VIEW`), z = 0 is the frame's origin only:
    # later stages read `floor_placed` before taking it as the floor (`labels.floor_placed`).
    placed = floor_seen["seen"] or not world_module.NO_FLOOR_OUT_OF_VIEW
    (run_dir / "world.json").write_text(json.dumps(world | {"floor_seen": floor_seen["seen"], "floor_placed": placed}))
    if not placed:
        print(f"floor: out of view, none placed; the frame's origin {world_module.BELOW_SEEN_M:.2f} m under the lowest point seen", flush=True)
    # And the walls are fitted from it only then: KitchenScan 011's floor.png held 99% of its wall masks, its
    # backsplash, and taken out of them it left both walls unfitted ("shows little but its openings"), the room with none.
    floor = shell_floor(floor, floor_seen["seen"])
    camera = Camera(
        camera_to_world=tuple(camera_to_world.flatten()),
        focal_length_mm=intrinsics.focal_length_mm,
        sensor_width_mm=intrinsics.sensor_width_mm,
        width=intrinsics.width,
        height=intrinsics.height,
    )
    points_world = to_world(load_points(run_dir), camera_to_world)
    eye = camera_to_world[:3, 3]
    valid = np.isfinite(points_world).all(axis=-1)
    # The world's Z in the camera frame is the camera-to-world's third row.
    clean_ceiling(run_dir, camera_to_world[2, :3])
    if comfy is not None:
        _walls_from_points(run_dir, camera_to_world[2, :3], comfy)
        wall_masks = {oid: np.asarray(Image.open(run_dir / "masks" / f"{oid}.png")) > 0 for oid in wall_masks
                      if (run_dir / "masks" / f"{oid}.png").exists()} or wall_masks

    if (run_dir / "ceiling.png").exists():
        # A wall's box reaches the ceiling, and so does its mask: a fifth of the kitchen's back wall was ceiling.
        # The ceiling's mask is only taken where it stands high: OfficeScan 005's took in the yellow walls
        # (0.3-1.9 m up), and cut 93% of the poster wall's mask away, leaving the notch beside it to be fitted.
        with np.errstate(invalid="ignore"):
            # With no floor placed, height over it means nothing: the camera's own height stands in (the ceiling is above it).
            ceiling_min = _CEILING_MIN_M if placed else float(eye[2])
            ceiling_pixels = (np.asarray(Image.open(run_dir / "ceiling.png")) > 0) & (points_world[..., 2] > ceiling_min)
        wall_masks = {oid: mask & ~ceiling_pixels for oid, mask in wall_masks.items()}
    # A survey wall lying wholly between the wall behind a built-in and that built-in's front is the built-in's end
    # panel (KitchenScan 010's tall cabinet): not built as a wall; the label map gives its
    # pixels to the built-in.
    from aomma.stages.labels import SAME_DEPTH_M

    ends = built_in_ends(wall_masks, built_masks, points_world, SAME_DEPTH_M) if survey.walls else {}
    if len(ends) < len(wall_masks):
        for oid, built_id in ends.items():
            print(f"{oid}: the end of {built_id}, not a wall (it lies between the wall behind {built_id} and its front)", flush=True)
        wall_masks = {oid: mask for oid, mask in wall_masks.items() if oid not in ends}
    else:
        ends = {}
    from aomma.stages import wallconfirm

    if confirm_with is None or not wall_masks:
        # Nothing to confirm: an earlier build's edits would otherwise stay for the label map to take.
        wallconfirm.clear(run_dir)
    else:
        held = floor.copy()
        if (run_dir / "ceiling.png").exists():
            held |= ceiling_pixels
        for o in survey.openings:
            if o.id in usable:
                held |= usable[o.id]
        wall_masks = wallconfirm.confirm(run_dir, image, points_world, eye, wall_masks, held, *confirm_with)
    wall = np.any(list(wall_masks.values()), axis=0)
    Image.fromarray(wall).save(run_dir / "wall.png")
    ceiling = {"CEILING": ceiling_pixels} if (run_dir / "ceiling.png").exists() else {}
    draw_masks(image, built_masks | {o.id: usable[o.id] for o in survey.openings if o.id in usable} | {"FLOOR": floor} | ceiling | {
        f"WALL {oid}": mask for oid, mask in wall_masks.items()
    }).save(run_dir / "debug" / "masks.jpg")

    # Built-ins: a box each, fitted before the walls, since a wall they cover entirely stands behind them.
    proxies = fit_proxies(image, points_world, exclusive_masks(built_masks), built, eye, placed) if built_masks else []

    # Walls: one fitted to each wall's own pixels, set back behind the built-ins in front of it, then made
    # to agree with each other, longest first. The text prompt's one mask may hold several walls.
    built_area = np.any(list(built_masks.values()), axis=0) if built_masks else np.zeros_like(structure)
    # What an opening shows stands behind its wall (a window's glass and blinds, what is past a doorway): OfficeScan
    # 005's window-side wall, its mask 88% window, was fitted 9 cm behind the wall it is part of.
    opening_area = np.any([usable[o.id] for o in survey.openings if o.id in usable], axis=0) if any(
        o.id in usable for o in survey.openings) else np.zeros_like(structure)
    # Walls of one paint segment as one: the office's back-wall mask took in all of the left wall, and its
    # one fitted wall was the left wall's. The smaller mask keeps the pixels both claim.
    walls = []
    for oid, mask in exclusive_masks(wall_masks).items():
        with np.errstate(invalid="ignore"):
            background = mask & ~built_area & ~opening_area & ~floor & (points_world[..., 2] > 0.15)
        # A wall that shows little but what is built against it stands behind the largest of those: the
        # kitchen's wall over the fridge kept a sliver above its cabinets, fitted as a slab seen edge on.
        covering = [p for p in proxies if (built_masks[p.id] & mask).sum() > 0.5 * built_masks[p.id].sum()]
        if survey.walls and covering and background.sum() < _OWN_WALL_MIN_SHARE * mask.sum():
            largest = max(covering, key=lambda p: int((built_masks[p.id] & mask).sum()))
            print(f"{oid}: shows little but {largest.id}, so placed behind it", flush=True)
            walls.append(wall_behind(largest, eye))
            continue
        # A wall that shows little but an opening says nothing of where it stands: Office 002's back wall was its
        # window but for 578 pixels of frame, which fitted a 0.6 m wall across the corner.
        if survey.walls and background.sum() < _OWN_WALL_MIN_SHARE * mask.sum():
            print(f"{oid}: shows little but its openings, so not fitted", flush=True)
            continue
        # A built-in's pixels inside an opening are what the opening shows, behind the wall: they say nothing of where
        # its face is (BedroomScan 005: a window named both a built-in and an opening, its glass 0-13 cm behind the
        # face, set the wall 16 cm back).
        pushers = {p.id: built_masks[p.id] & valid & (~opening_area if OPENINGS_DONT_PUSH_WALLS else True) for p in proxies}
        walls += fit_walls(
            image, points_world, background, eye, in_front=[points_world[pushers[p.id]] for p in proxies],
            **({"max_walls": 1, "min_height": _OWN_WALL_MIN_HEIGHT_M} if survey.walls else {}), tidy=False,
        )
    # Two survey walls on one line (one wall named twice) are one.
    walls = sorted(merge_walls(walls), key=lambda w: -w.size[0])
    walls = tidy_walls([w.model_copy(update={"id": f"wall_{n}"}) for n, w in enumerate(walls, start=1)])
    # Squared up (see `stages.square`): a wall cutting a corner at 45 degrees where the wall pixels show one,
    # then the built-ins turned onto the walls' grid, backed to their wall, a corner cabinet given its outline.
    with np.errstate(invalid="ignore"):
        seen = points_world[wall & ~built_area & ~floor & valid]
    walls, added = chamfered_corners(walls, seen[seen[:, 2] > 0.15], eye)
    for corner_wall in added:
        print(f"{corner_wall.id}: a wall cutting the corner, {corner_wall.size[0]:.2f} m long", flush=True)
    # A wall the photo shows running off its side edge carries on past the frame.
    reached = reach_frame(walls, wall & ~built_area & ~floor, points_world, camera)
    for before, after in zip(walls, reached):
        if after.size[0] != before.size[0]:
            print(f"{after.id}: carried past the photo's edge, {before.size[0]:.2f} -> {after.size[0]:.2f} m", flush=True)
    walls = reached
    # A door, doorway or window is cut through its wall, which carries on past it: the photo shows it as an opening.
    openings = {
        o.id: (usable[o.id], o.size_m[0], survey.kinds.get(o.id) == "window")
        for o in survey.openings if survey.kinds.get(o.id) in ("door", "doorway", "window") and o.id in usable
    }
    cut = cut_openings(walls, openings, wall & ~built_area & ~floor, points_world, camera)
    for before, after in zip(walls, cut):
        for opening in after.openings[len(before.openings):]:
            width = float(np.linalg.norm(np.subtract(*opening.ends)))
            print(f"{after.id}: {opening.id} cut through it, {width:.2f} m wide, {opening.bottom:.2f}-{opening.top:.2f} m high; "
                  f"{before.size[0]:.2f} -> {after.size[0]:.2f} m long", flush=True)
    walls = cut
    # What the photo shows behind a wall is seen through an opening in it (an arch, a doorway the survey did not list).
    from aomma.stages import room as room_stage

    through = room_stage.seen_through(walls, points_world, camera, wall & ~built_area & ~floor, image)
    for before, after in zip(walls, through):
        for opening in after.openings[len(before.openings):]:
            width = float(np.linalg.norm(np.subtract(*opening.ends)))
            print(f"{after.id}: something seen behind it, so {opening.id} cut through it, {width:.2f} m wide, "
                  f"{opening.bottom:.2f}-{opening.top:.2f} m high", flush=True)
    walls = through
    # Each wall given its thickness, standard or measured from an edge the photo shows (`room.WALL_THICKNESS`).
    thick = room_stage.wall_thicknesses(walls, points_world, camera, wall & ~built_area & ~floor)
    for before, after in zip(walls, thick):
        if after.size[1] != before.size[1]:
            print(f"{after.id}: drawn {after.size[1] * 100:.1f} cm thick ({room_stage.WALL_THICKNESS})", flush=True)
    walls = thick
    # The built-ins turned onto the room's grid (the longest wall's direction) and backed to their wall.
    grid = room_grid_deg(walls)
    if grid is not None and proxies:
        squared = {proxy.id: proxy for proxy in proxies}
        square_built_ins(squared, survey, built_masks, points_world, [(*wall_face(w, eye), w.size[2]) for w in walls], grid, eye)
        proxies = list(squared.values())
    # The floor's materials, each from its own mask, and the walls and floor as scene assets (`build_room`).
    floor_survey = FloorSurvey.model_validate_json((run_dir / "floor_survey.json").read_text()) if (run_dir / "floor_survey.json").exists() else None
    floor_masks = {
        f.id: np.asarray(Image.open(run_dir / "masks" / f"floor_{f.id}.png")) > 0
        for f in (floor_survey.floors if floor_survey else []) if floor_survey.box_iou.get(f.id, 0) >= MIN_USABLE_BOX_IOU
    }
    objects = build_room(
        run_dir, image, points_world, camera, walls, ~built_area, wall & ~built_area & ~floor, floor_survey, floor_masks, draw,
        wall_masks,
    )

    # Built-ins are of their typical colour, not painted from the photo: what stands on a counter
    # is placed on it later, not painted into it.
    photo = np.asarray(image.convert("RGB"))
    for proxy in proxies:
        color = tuple(float(c) for c in (np.median(photo[built_masks[proxy.id]], axis=0) / 255) ** 2.2)
        write_proxy_box(run_dir / "assets" / f"{proxy.id}.usda", proxy.size, color, proxy.footprint)
        objects.append(Placement(
            name=proxy.id, asset=f"./assets/{proxy.id}.usda", translate=proxy.translate, rotate_xyz_deg=(0.0, 0.0, proxy.yaw_deg),
        ))
    # The shell's layout, which every later stage adds its items to.
    scene = SceneLayout(camera=camera, objects=objects)
    (run_dir / "proxies.json").write_text(json.dumps([p.model_dump() for p in proxies], indent=2))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    draw_wireframes(image, proxies, camera, BUILT_IN_EDGE).save(run_dir / "debug" / "layout.jpg")
    compose_and_render(run_dir, scene)

    # Measure the shell against the photo: how many wall pixels a built wall stands at, how much of each built-in a
    # wall hides, and the whole scene's depth check. These go to shell.json, which the shell's judge and rounds read.
    faces = wall_faces(run_dir, camera)
    agreement = wall_agreement(points_world[wall & ~built_area & valid], faces, eye)
    hidden = {
        oid: round(hidden_by_walls(points_world[mask & valid], faces, eye), 3)
        for oid, mask in built_masks.items() if (mask & valid).any()
    }
    print(f"depth scale x{depth_scale:.2f} ({how}), camera {camera_to_world[2, 3]:.2f} m above " + ("the floor" if placed else "the frame's origin (no floor in view)"))
    print(f"{len(walls)} walls, {len(proxies)} built-ins", flush=True)
    if agreement:
        print(
            f"wall pixels: {agreement['agree']:.0%} agree with a wall, {agreement['too_near']:.0%} have a wall in front, "
            f"{agreement['too_far']:.0%} a wall behind, {agreement['missed']:.0%} no wall at all"
        )
    for oid, share in hidden.items():
        if share >= 0.05:
            print(f"{oid}: {share:.0%} of it is behind a wall")
    checked = depth_check(run_dir)
    (run_dir / "shell.json").write_text(json.dumps(
        {"walls": len(walls), "built_ins": len(proxies), "built_in_ends": ends, "depth_scale": depth_scale, "wall_pixels": agreement,
         "built_ins_behind_walls": hidden, "depth_check": {"agree": checked["agree"], "room": checked["room"], "objects": checked["objects"]}},
        indent=2,
    ))
    print(f"-> {run_dir}/shell.json, debug/compare.jpg, debug/masks.jpg")


def known_floor(run_dir: Path, floor: np.ndarray, points: np.ndarray) -> dict:
    """What the run's condition says of its floor, as `fit_floor` takes it: the world's up in the camera
    frame, from the pose, or for a photo run from the phone's gravity (`PHOTO_GRAVITY`); and with the LiDAR, its sure
    points on the `floor` mask and all of them.
    Only the mask's pixels whose surfaces face up in `points`, the photo's point map, count (`stages.world.facing`):
    KitchenScan 011's mask was its backsplash, whose LiDAR points put the camera 0.25 m off the floor."""
    from aomma.data.capture import inputs

    given = inputs(run_dir)
    if "camera_to_world" not in given:
        return {"up": given["up"]} if PHOTO_GRAVITY and "up" in given else {}
    known = {"up": np.linalg.inv(given["camera_to_world"])[:3, 1]}
    if "depth" in given:
        floor = floor & facing(surface_normals(points), known["up"] / np.linalg.norm(known["up"]))
        sure = given["conf"] == LIDAR_SURE
        v, u = lidar_pixels(given["depth"].shape, floor.shape)
        points = lidar_points(given["depth"], given["intrinsics"])
        known["measured"] = (points[sure & floor[v][:, u]], points[sure])
    return known


def shell_floor(floor: np.ndarray, seen: bool) -> np.ndarray:
    """The floor's pixels the shell takes out of the walls and the rest: the segmenter's floor.png if the shell saw the
    floor, else none (out of view, its "floor" is something else, as `labels.floor_seen` has it)."""
    return floor if seen else np.zeros_like(floor)


def clean_ceiling(run_dir: Path, up: np.ndarray) -> None:
    """Keep only the segmenter's ceiling pixels that can be a ceiling (`stages.ceiling.ceiling_pixels`): ceiling.png is
    rewritten from ceiling_raw.png, which keeps the segmenter's mask as it came. `up` is the world's up in the camera
    frame."""
    from aomma.stages.ceiling import ceiling_pixels

    path, raw = run_dir / "ceiling.png", run_dir / "ceiling_raw.png"
    if not path.exists():
        return
    if not raw.exists():
        shutil.copyfile(path, raw)
    mask = np.asarray(Image.open(raw)) > 0
    kept = ceiling_pixels(mask, load_points(run_dir), up)
    Image.fromarray(kept).save(path)
    if mask.any():
        print(f"ceiling: kept {kept.sum() / mask.sum():.0%} of the segmenter's mask (the rest faces sideways or is below the eye)", flush=True)


def _walls_from_points(run_dir: Path, up: np.ndarray, comfy: ComfyClient) -> None:
    """Segment each wall again from points on its bare surface, chosen from the scene (`stages.wallpoints`), and
    write its mask as what the points found plus what its box found outside every listed thing's box. The box-prompted
    masks are kept in masks/from_box/ and always start from there, so a rebuild gives the same walls. The listed things
    are the survey's built-ins and openings and, once stage 2 has listed them, the large items. `up` is the world's up
    in the camera frame."""
    from aomma.stages.segment import segment_points
    from aomma.stages.wallpoints import scene_points, wall_mask

    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    things = survey.built_ins + survey.openings
    if (run_dir / "large_survey.json").exists():
        things += LargeSurvey.model_validate_json((run_dir / "large_survey.json").read_text()).objects
    image = Image.open(run_dir / "input.jpg").convert("RGB")
    size = image.size
    kept = run_dir / "masks" / "from_box"
    kept.mkdir(parents=True, exist_ok=True)
    walls = [w for w in survey.walls if (kept / f"{w.id}.png").exists() or (run_dir / "masks" / f"{w.id}.png").exists()]
    for wall in walls:
        if not (kept / f"{wall.id}.png").exists():
            shutil.copyfile(run_dir / "masks" / f"{wall.id}.png", kept / f"{wall.id}.png")
    if not walls:
        return
    chosen = scene_points(walls, things, load_points(run_dir), up, size)
    boxes = {w.id: tuple(v * s / 1000 for v, s in zip(w.bbox_2d, (size[0], size[1], size[0], size[1]))) for w in walls}
    image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
    found = segment_points(comfy, image_name, size, chosen, boxes)
    infos = json.loads((run_dir / "masks.json").read_text())
    held = np.zeros((size[1], size[0]), bool)
    for thing in things:
        if (run_dir / "masks" / f"{thing.id}.png").exists():
            held |= np.asarray(Image.open(run_dir / "masks" / f"{thing.id}.png")) > 0
    for wall in walls:
        from_box = np.asarray(Image.open(kept / f"{wall.id}.png")) > 0
        Image.fromarray(wall_mask(found.get(wall.id), from_box, things, size, held)).save(run_dir / "masks" / f"{wall.id}.png")
        if wall.id in infos:
            infos[wall.id]["points"] = [list(p) for p in chosen[wall.id]]
    (run_dir / "masks.json").write_text(json.dumps(infos, indent=2))
    print("walls from points on their bare surface: " + ", ".join(f"{w.id} {len(chosen[w.id])}" for w in walls), flush=True)
