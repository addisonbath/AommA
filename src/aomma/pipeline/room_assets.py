"""The room's own pieces as scene assets: walls, floor, ceiling and the built-ins' boxes, from the
fitted geometry, with the wall feet that the label map reads.

Both the photo layout and the shell build the room this way, so it is kept in one module they share.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.config import DEFAULT_CONFIG, load_config
from aomma.layout import Camera, Placement, SceneLayout
from aomma.pipeline.checks import depth_check
from aomma.pipeline.runfiles import asset_color, compose_and_render, load_points
from aomma.services import comfy_client
from aomma.stages.ceiling import THICKNESS_M as CEILING_THICKNESS_M
from aomma.stages.ceiling import Ceiling, build_ceiling
from aomma.stages.floor import Drawer, FloorSurvey, floor_regions
from aomma.stages.image import to_jpeg
from aomma.stages.labels import floor_placed
from aomma.stages.proxy import Proxy
from aomma.stages.room import (
    BASEBOARD_THICKNESS_M,
    WALL_REACH_M,
    find_baseboard,
    glaze,
    opening_spans,
    room_baseboards,
    surface_texture,
    wall_face,
    wall_foot_pixels,
    wall_surface_offset,
    wall_surface_pixels,
)
from aomma.stages.segment import MIN_USABLE_BOX_IOU, draw_masks, segment_surface
from aomma.stages.shell import Survey
from aomma.stages.world import to_world
from aomma.usd.assets import write_floor, write_wall

# A pixel shows the floor if its point is within this distance of the floor plane, in meters.
_ON_FLOOR_M = 0.03


def build_room(
    run_dir: Path,
    image: Image.Image,
    points_world: np.ndarray,
    camera: Camera,
    walls: list[Proxy],
    free: np.ndarray,
    wall_pixels: np.ndarray,
    floor_survey: FloorSurvey | None = None,
    floor_masks: dict[str, np.ndarray] | None = None,
    draw: Drawer | None = None,
    wall_masks: dict[str, np.ndarray] | None = None,
) -> list[Placement]:
    """The floor and the `walls` as placements; the walls are also saved to walls.json, the floor to floors.json.

    Walls are not painted from the photo, which would paint in the shadows and
    the edges of what stands against them: those things are placed in front.
    Each wall's colour is the median of the `wall_pixels` that show it. The
    floor is the `free` pixels (no object or built-in) whose points lie on the
    floor plane: a segmenter asked for "floor" took the bedroom's rug in the
    next room, through a doorway, for all of it. With a `floor_survey` and its
    `floor_masks`, the floor's materials are told apart and each drawn as a
    texture with `draw` (see `stages.floor`); without, it is one colour.

    With the survey's `wall_masks`, the pixels at each wall's foot (`wall_foot_pixels`) are written to
    masks/wall_foot/<wall>.png for the survey wall whose mask holds most of the fitted wall's own pixels: the
    segmenter's wall mask stops at the baseboard, and the label map adds these to it.
    """
    camera_position = camera.matrix[:3, 3]
    assets_dir = run_dir / "assets"
    assets_dir.mkdir(exist_ok=True)
    objects: list[Placement] = []

    # With the floor out of view none is built: z = 0 is the frame's origin only (`labels.floor_placed`).
    placed = floor_placed(run_dir)
    with np.errstate(invalid="ignore"):
        floor_pixels = free & (np.abs(points_world[..., 2]) < _ON_FLOOR_M) & placed
    regions = floor_regions(run_dir, image, points_world, camera, walls, floor_pixels, floor_survey, floor_masks or {}, draw) if placed else []
    for region in regions:
        # Placed untransformed: the slab's corners are in the world frame.
        name = "floor" if region.kind == "floor" else f"floor_{region.id}"
        write_floor(
            assets_dir / f"{name}.usda", region.polygon, region.top_m, 0.02 if region.kind == "floor" else region.top_m,
            region.color, Path(region.texture) if region.texture else None, region.tile_m or 1.0, region.angle_deg,
        )
        objects.append(Placement(name=name, asset=f"./assets/{name}.usda"))
    (run_dir / "floors.json").write_text(json.dumps([region.model_dump() for region in regions], indent=2))

    ceiling = find_ceiling(run_dir, image, points_world, camera, walls)
    if ceiling is not None:
        # The walls stand from the floor to the ceiling.
        walls = [wall.model_copy(update={"size": (wall.size[0], wall.size[1], ceiling.height_m)}) for wall in walls]
        objects.append(Placement(name="ceiling", asset="./assets/ceiling.usda"))

    # Each wall's colour, and the baseboard it shows if any, from its own pixels.
    colors, sightings = {}, {}
    for wall in walls:
        origin, across, _ = wall_face(wall, camera_position)
        # The face stands behind the wall's layer of points, so the whole layer counts towards its colour.
        _, colors[wall.id] = surface_texture(
            image, points_world, camera, origin, across, np.array([0.0, 0.0, wall.size[2]]), allowed=wall_pixels, reach=WALL_REACH_M,
        )
        sightings[wall.id] = find_baseboard(
            image, points_world, wall, camera_position, free & ~floor_pixels, wall_pixels, colors[wall.id]
        )
    # A wall's foot out of view shows no baseboard, and none is carried to it from another wall.
    baseboards = room_baseboards(sightings) if placed else {wall.id: None for wall in walls}
    if wall_masks is not None:
        save_wall_feet(run_dir, points_world, walls, camera_position, free, wall_pixels, wall_masks)
    # Each wall written as an asset: its windows given panes (and frames where seen), and its baseboard on the side
    # that faces the room.
    saved = []
    for wall in walls:
        baseboard = baseboards[wall.id]
        color = colors[wall.id]
        wall = glaze(wall, image, points_world, camera)
        for opening in wall.openings:
            if opening.window:
                frame = f"a frame {opening.frame_width * 100:.0f} cm wide, its edge {opening.frame_out * 100:+.0f} cm out" if opening.frame else "no frame"
                print(f"{wall.id}: {opening.id} glazed, {frame}", flush=True)
        _, _, normal = wall_face(wall, camera_position)
        yaw = np.radians(wall.yaw_deg)
        # Which of the slab's faces (+Y or -Y in its own frame) faces the camera's side, the room.
        room_side = 1.0 if normal @ np.array([-np.sin(yaw), np.cos(yaw), 0.0]) > 0 else -1.0
        write_wall(
            assets_dir / f"{wall.id}.usda", wall.size, tuple(float(c) for c in color),
            (baseboard.height, BASEBOARD_THICKNESS_M, baseboard.color) if baseboard else None, room_side, opening_spans(wall),
        )
        saved.append(wall.model_dump() | {"baseboard": baseboard.model_dump() if baseboard else None})
        if baseboard:
            seen = sightings[wall.id].baseboard
            print(f"{wall.id}: baseboard {baseboard.height * 100:.0f} cm high" + ("" if seen == baseboard else ", as seen best on another wall"), flush=True)
        objects.append(
            Placement(
                name=wall.id,
                asset=f"./assets/{wall.id}.usda",
                translate=wall.translate,
                rotate_xyz_deg=(0.0, 0.0, wall.yaw_deg),
            )
        )
    (run_dir / "walls.json").write_text(json.dumps(saved, indent=2))
    return objects


def save_wall_feet(
    run_dir: Path, points_world: np.ndarray, walls: list[Proxy], eye: np.ndarray, free: np.ndarray, wall_pixels: np.ndarray,
    wall_masks: dict[str, np.ndarray],
) -> None:
    """Write masks/wall_foot/<survey wall>.png: the pixels at each fitted wall's foot (`wall_foot_pixels`), given to the
    survey wall whose mask holds most of that fitted wall's own pixels (those on its surface).

    Also masks/wall_surface/<survey wall>.png: the wall pixels that lie on one fitted wall's surface and clearly off
    every other's (`SAME_DEPTH_M` further), given to the same survey wall. The survey's masks follow the paint, not the
    walls: OfficeScan 005's `back_wall` was a patch of the same wall as `left_wall`, and `left_wall` ran round the
    corner onto the right wall, while the shell fitted two walls. The label map gives each such pixel to the survey wall
    of the fitted wall it lies on. Where two walls meet, or a wall steps, a pixel near both is left to its own mask."""
    from aomma.stages.labels import SAME_DEPTH_M

    folders = {"foot": run_dir / "masks" / "wall_foot", "surface": run_dir / "masks" / "wall_surface"}
    for folder in folders.values():
        shutil.rmtree(folder, ignore_errors=True)
    offsets = [wall_surface_offset(points_world, wall, eye, wall_pixels, wall_pixels) for wall in walls]
    shown: dict[str, dict[str, np.ndarray]] = {"foot": {}, "surface": {}}
    for i, wall in enumerate(walls):
        pixels = wall_foot_pixels(points_world, wall, eye, free, wall_pixels)
        own = wall_surface_pixels(points_world, wall, eye, wall_pixels, wall_pixels)
        owner = max(wall_masks, key=lambda oid: int((wall_masks[oid] & own).sum()), default=None)
        if owner is None or not (wall_masks[owner] & own).any():
            continue
        others = np.min([o for j, o in enumerate(offsets) if j != i], axis=0) if len(walls) > 1 else np.inf
        clearly = own & (offsets[i] + SAME_DEPTH_M <= others)
        for kind, found in (("foot", pixels), ("surface", clearly)):
            if found.any():
                shown[kind][owner] = shown[kind].get(owner, np.zeros_like(found)) | found
    for kind, by_wall in shown.items():
        if by_wall:
            folders[kind].mkdir(parents=True)
        for oid, pixels in by_wall.items():
            Image.fromarray(pixels).save(folders[kind] / f"{oid}.png")
            print(f"{oid}: {kind} {int(pixels.sum())} px", flush=True)


def find_ceiling(run_dir: Path, image: Image.Image, points_world: np.ndarray, camera: Camera, walls: list[Proxy]) -> Ceiling | None:
    """The ceiling from ceiling.png, if the run has one and enough of it shows; written to ceiling.json and assets/ceiling.usda."""
    path = run_dir / "ceiling.png"
    if not path.exists():
        return None
    mask = np.asarray(Image.open(path)) > 0
    photo = np.asarray(image.convert("RGB"))
    placed = floor_placed(run_dir)
    with np.errstate(invalid="ignore"):
        floor = (np.asarray(Image.open(run_dir / "floor.png")) > 0) & (np.abs(points_world[..., 2]) < _ON_FLOOR_M) & placed
    floor_seen = points_world[floor][:, :2]
    ceiling = build_ceiling(
        points_world[mask], photo[mask], walls, camera.matrix[:3, 3], floor_seen[np.isfinite(floor_seen).all(axis=1)], mask.size,
        above=None if placed else float(camera.matrix[2, 3]),
    )
    if ceiling is None:
        print("ceiling: too little of it shows to build", flush=True)
        (run_dir / "ceiling.json").unlink(missing_ok=True)
        return None
    write_floor(
        run_dir / "assets" / "ceiling.usda", ceiling.polygon, ceiling.height_m + CEILING_THICKNESS_M, CEILING_THICKNESS_M,
        ceiling.color, from_below=True,
    )
    (run_dir / "ceiling.json").write_text(ceiling.model_dump_json(indent=2))
    print(f"ceiling: {ceiling.height_m:.2f} m up, from {ceiling.points} points; bounded by {', '.join(ceiling.bounded_by) or 'no wall'}", flush=True)
    return ceiling


def add_ceiling(run_dir: Path, config_path: Path = DEFAULT_CONFIG) -> Ceiling | None:
    """Give a finished staged run a ceiling: segment it if the run has no ceiling.png, build it, stand the walls up to it, render.

    For runs surveyed before the ceiling was segmented; a new run builds it with its shell.
    """
    image = Image.open(run_dir / "input.jpg")
    if not (run_dir / "ceiling.png").exists():
        config = load_config(config_path)
        comfy = comfy_client(config.comfy.light[0], run_dir)
        image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
        Image.fromarray(segment_surface(comfy, image_name, image.size, "ceiling")).save(run_dir / "ceiling.png")
    _draw_shell_masks(run_dir, image)

    # Built from the walls as saved; any earlier ceiling is taken out of the layout first.
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    camera, eye = scene.camera, scene.camera.matrix[:3, 3]
    saved = json.loads((run_dir / "walls.json").read_text())
    walls = [Proxy(**w) for w in saved]
    ceiling = find_ceiling(run_dir, image, to_world(load_points(run_dir), camera.matrix), camera, walls)
    scene.objects = [o for o in scene.objects if o.name != "ceiling"]
    if ceiling is not None:
        placed = {o.name: o for o in scene.objects}
        # Every wall is stood up to the ceiling and its asset written again, keeping its paint and baseboard.
        for entry in saved:
            entry["size"][2] = ceiling.height_m
            wall = Proxy(**entry)
            if wall.id in placed:
                write_wall_asset(run_dir, wall, asset_color(run_dir / "assets" / f"{wall.id}.usda"), entry.get("baseboard"), eye)
        (run_dir / "walls.json").write_text(json.dumps(saved, indent=2))
        scene.objects.append(Placement(name="ceiling", asset="./assets/ceiling.usda"))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    compose_and_render(run_dir, scene)
    depth_check(run_dir)
    return ceiling


def write_wall_asset(run_dir: Path, wall: Proxy, color: tuple[float, float, float], board: dict | None, eye: np.ndarray) -> None:
    """Write a wall's slab asset as `build_room` does, with its baseboard (`board`, as walls.json has it) on the room's side."""
    _, _, normal = wall_face(wall, eye)
    yaw = np.radians(wall.yaw_deg)
    room_side = 1.0 if normal @ np.array([-np.sin(yaw), np.cos(yaw), 0.0]) > 0 else -1.0
    write_wall(
        run_dir / "assets" / f"{wall.id}.usda", wall.size, color,
        (board["height"], BASEBOARD_THICKNESS_M, tuple(board["color"])) if board else None, room_side, opening_spans(wall),
    )


def _draw_shell_masks(run_dir: Path, image: Image.Image) -> None:
    """Draw debug/masks.jpg, the dashboard's Masks picture, as the shell does: built-ins, openings, floor, ceiling, walls."""
    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    infos = json.loads((run_dir / "masks.json").read_text())
    usable = {
        oid: np.asarray(Image.open(run_dir / "masks" / f"{oid}.png")) > 0
        for oid, info in infos.items() if info["box_iou"] >= MIN_USABLE_BOX_IOU and (run_dir / "masks" / f"{oid}.png").exists()
    }
    wall_masks = {o.id: usable[o.id] for o in survey.walls if o.id in usable}
    if not wall_masks and (run_dir / "masks" / "wall_text.png").exists():
        wall_masks = {"wall": np.asarray(Image.open(run_dir / "masks" / "wall_text.png")) > 0}
    shown = {o.id: usable[o.id] for o in survey.built_ins + survey.openings if o.id in usable}
    shown["FLOOR"] = np.asarray(Image.open(run_dir / "floor.png")) > 0
    if (run_dir / "ceiling.png").exists():
        shown["CEILING"] = np.asarray(Image.open(run_dir / "ceiling.png")) > 0
    draw_masks(image, shown | {f"WALL {oid}": mask for oid, mask in wall_masks.items()}).save(run_dir / "debug" / "masks.jpg")
