"""Reading and writing the files every stage of a run shares: the depth points, the masks, the
user's overrides, the scene layout and its render.

Kept apart from the stages so that each of them reads a run's files the same way (the depth scale applied once, the
same masks judged usable), and a change to a file's shape is made in one place.
"""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.data.capture import inputs
from aomma.layout import Camera, Placement, SceneLayout
from aomma.provenance import note_made
from aomma.render.blender import render
from aomma.stages.depth import fit_to_lidar
from aomma.stages.inventory import Inventory, InventoryObject
from aomma.stages.pose import Wall, matrix_from_euler_xyz_deg
from aomma.stages.proxy import Proxy
from aomma.stages.room import sight_face
from aomma.stages.segment import MIN_USABLE_BOX_IOU
from aomma.usd.compose import compose_scene
from aomma.usd.sample import sample_surface


def overrides(run_dir: Path) -> dict[str, dict]:
    """Per-object departures from the pipeline's own choices, set by the review (see agent.py).

    {object id: {"attempt": n, "repair": true, "flat": true, "drop": true,
                 "pose": {pose setting: value}}}
    """
    path = run_dir / "overrides.json"
    return json.loads(path.read_text()) if path.exists() else {}


def set_override(run_dir: Path, object_id: str, **changes) -> None:
    """Record overrides for one object; a value of None removes that override."""
    saved = overrides(run_dir)
    entry = saved.setdefault(object_id, {})
    for key, value in changes.items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value
    (run_dir / "overrides.json").write_text(json.dumps(saved, indent=2))


def compose_and_render(run_dir: Path, scene: SceneLayout) -> None:
    """Write scene.usda, render it, and save the photo-vs-render comparison."""
    camera = scene.camera
    compose_scene(scene, run_dir / "scene.usda")
    render(run_dir / "scene.usda", run_dir / "render.png", camera.width, camera.height)
    compare = Image.new("RGB", (camera.width * 2, camera.height))
    compare.paste(Image.open(run_dir / "input.jpg"), (0, 0))
    compare.paste(Image.open(run_dir / "render.png").convert("RGB"), (camera.width, 0))
    compare.save(run_dir / "debug" / "compare.jpg")


def save_points(run_dir: Path, points: np.ndarray) -> np.ndarray:
    """Save MoGe's point map as points.npy, fitted to the shot's LiDAR when the run's condition gives it one; returns what was saved.

    The fitted run keeps MoGe's own as points_moge.npy, and provenance.json says which points.npy is.
    """
    given = inputs(run_dir)
    if "depth" not in given:
        np.save(run_dir / "points.npy", points)
        note_made(run_dir, "points.npy", "moge")
        return points
    np.save(run_dir / "points_moge.npy", points)
    note_made(run_dir, "points_moge.npy", "moge")
    points, fit = fit_to_lidar(points, given["depth"], given["conf"])
    np.save(run_dir / "points.npy", points)
    note_made(run_dir, "points.npy", "lidar_aligned(moge)", inputs=["points_moge.npy", "depth", "conf"], **fit)
    print(f"depth fitted to the LiDAR: x{fit['scale']:.3f} {fit['shift_m']:+.3f} m, median error {fit['median_error_m'] * 100:.1f} cm "
          f"over {fit['pixels']} of {fit['of']} sure pixels", flush=True)
    return points


def is_metric(run_dir: Path) -> bool:
    """Whether the run's depth is measured (its condition gives it the LiDAR), so it is not to be rescaled."""
    return "depth" in inputs(run_dir)


def load_points(run_dir: Path) -> np.ndarray:
    """The camera-frame point map, with the layout's depth-scale correction if there is one."""
    points = np.load(run_dir / "points.npy")
    world = run_dir / "world.json"
    return points * json.loads(world.read_text())["depth_scale"] if world.exists() else points


def usable_masks(run_dir: Path, inventory: Inventory) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every object's mask, and which were emptied because they lie nowhere near the object's box.

    Such a mask is not of the object, so the object is left out of the scene,
    and its scraps are left to the objects they belong to.
    """
    masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0 for o in inventory.objects}
    infos = json.loads((run_dir / "masks.json").read_text())
    unusable = [oid for oid in masks if oid in infos and infos[oid]["box_iou"] < MIN_USABLE_BOX_IOU]
    for oid in unusable:
        masks[oid] = np.zeros_like(masks[oid])
    return masks, unusable


def listed_small(run_dir: Path, exclude: set[str] = frozenset()) -> list[InventoryObject]:
    """The small items small_survey.json lists that have a mask, leaving out `exclude`; none before gate 3."""
    path = run_dir / "small_survey.json"
    if not path.exists():
        return []
    listed = [InventoryObject(**o) for o in json.loads(path.read_text())["objects"]]
    return [o for o in listed if o.id not in exclude and (run_dir / "masks" / f"{o.id}.png").exists()]


def wall_faces(run_dir: Path, camera: Camera) -> list[Wall]:
    """The room-facing face of each wall the layout found, for the pose solver."""
    path = run_dir / "walls.json"
    faces = []
    for wall in json.loads(path.read_text()) if path.exists() else []:
        faces.append(sight_face(Proxy(**wall), camera.matrix[:3, 3]))
    return faces


def own_points_of(world: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The world points of a mask's pixels that the depth map knows."""
    found = world[mask]
    return found[np.isfinite(found).all(axis=1)]


def asset_color(path: Path) -> tuple[float, float, float]:
    """The first diffuse colour in a USD asset (a wall's paint); grey if it has none."""
    found = re.search(r"diffuseColor = \(([^)]*)\)", path.read_text()) if path.exists() else None
    return tuple(float(v) for v in found.group(1).split(",")) if found else (0.6, 0.6, 0.6)


def update_pose(run_dir: Path, object_id: str, placement: Placement, fit: float, hidden: float) -> None:
    """Carry a moved placement, and its fit as now judged, into poses.json."""
    path = run_dir / "poses.json"
    poses = json.loads(path.read_text())
    for saved in poses:
        if saved["id"] == object_id:
            saved.update({
                "translate": list(placement.translate), "rotate_xyz_deg": list(placement.rotate_xyz_deg),
                "iou": round(fit, 3), "hidden_by_wall": round(hidden, 2),
            })
    path.write_text(json.dumps(poses, indent=2))


def in_front_mask(run_dir: Path, occluders: list[str], shape: tuple[int, int]) -> np.ndarray:
    """Where any of `occluders` stands in front of an object, as one mask; nowhere if there are none.

    An object can be redrawn whole with nothing in front of it: the review asks
    for that when a model comes out badly shaped.
    """
    in_front = np.zeros(shape, dtype=bool)
    for occluder in occluders:
        in_front |= np.asarray(Image.open(run_dir / "masks" / f"{occluder}.png")) > 0
    return in_front


def placed_models(run_dir: Path, scene: SceneLayout, samples: int) -> dict[str, np.ndarray]:
    """Surface samples of every generated model in the scene, where it is placed, by object id.

    Flat pictures painted from the photo, walls and the floor are left out:
    they are not models that can pass through one another.
    """
    placed = {}
    for placement in scene.objects:
        is_model = placement.asset.endswith(".usdc") or "_fitted" in placement.asset
        if not is_model or placement.left_out or (run_dir / "assets" / placement.name / "flat.json").exists():
            continue
        points, _ = sample_surface(run_dir / placement.asset, samples)
        placed[placement.name] = placement.scale * points @ matrix_from_euler_xyz_deg(placement.rotate_xyz_deg).T + np.array(placement.translate)
    return placed
