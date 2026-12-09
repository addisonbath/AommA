"""Small items' 3D reference from many views: the scan's keyframes beside its reference shots.

`aomma small-shape` judges a small model by the item's surface as the reference shots' LiDAR measured it (`refitems.lift`
of each reference shot's mask). That is too thin to judge shape: most items are seen by one reference
shot, from one side, and most of their points are medium-confidence LiDAR. Each scan also holds ARKit keyframes (photo,
LiDAR depth, confidence, pose), reference data the run never sees. For each of the scan's small reference items
(`refs/<scan>/small_items.json`: its id, description, box and sightings, unchanged), this builds a second reference:

- **views**: the keyframes whose LiDAR sees the item's box: most of its surface samples in frame, most of them not
  behind the keyframe's depth (by more than the box's own depth), most of those pixels with depth ARKit gives at all
  (medium or sure), and the box at least `MIN_BOX_PX` across. Up to `MAX_VIEWS` are kept for the spread of their directions onto the item: each next the
  one most turned from those already kept, the item's reference shots counted as kept from the start.
- **masks**: SAM 3 prompted with the box's projection (`stages.segment`: the box, then the item's name and description
  where the box prompt does badly). A keyframe's mask is kept when its lifted points share surface with another view
  of the item (`refitems.shared`, either way: its reference shots', another keyframe's, or the old reference's) and
  their median lies inside the item's box grown by half its largest side (the box comes from the old, noisy points);
  else it is dropped and listed with the reason.
- **points**: medium and sure LiDAR, from each kept view's mask eroded as `lift` erodes, the reference shots' masks
  included. Then checks across the views: a point two other views' sure LiDAR saw past by more than `NEAR_M` (empty
  space by them; one view alone is not enough, since a ray grazing the item's outline sees past its edge) is dropped, as small-shape's overreach judges a shape; a medium point is kept only where another
  view's points come within `NEAR_M` (confirmed: medium noise of a few centimetres at 2-3 m does not land in the same
  place twice; some surfaces, OfficeScan's books, are never sure from any keyframe); and where two or more views kept
  points, a sure point no other view's points come within `NEAR_M` of is dropped too (the wall behind one mask's edge).
  An item left with under `MIN_POINTS` keeps its old reference (`refitems.lift`, medium unconfirmed) and is listed as
  thin.

Writes refs/<scan>/small_views/: views.json (per item: views kept and dropped, points by view and by check, the old
reference's count, thin), <view>/<item>.png (masks), points/<item>.npy. `small_shape --reference views` reads them.
Masks wrong by eye are listed in by_eye.json (see `BY_EYE`) and left out when an item is built again.
refitems.py, and so gates 3-5's measures, are not changed.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from aomma.data.capture import LIDAR_SURE, REFS, Scan, View
from aomma.references.refitems import _ERODE_SHARE, lift, shared

FOLDER = "small_views"
# Masks found wrong by eye on the sheets: {"<item>": {"views": {"<view>": "why"}}} drops those views' masks, and
# {"<item>": {"item": "why"}} keeps the item's old reference.
BY_EYE = "by_eye.json"
MAX_VIEWS = 8
# Of the box's surface samples: in frame, not hidden, and of those pixels with any depth ARKit gives (medium or sure).
IN_FRAME, SEEN, MEASURED = 0.75, 0.5, 0.5
# The box's projection, at its longer side, in the keyframe's image pixels: smaller says nothing of its shape.
MIN_BOX_PX = 40
GROW_M = 0.05
NEAR_M = 0.03
MIN_POINTS = 20
# Box surface samples along each edge of each face.
BOX_GRID = 7


def box_corners_axes(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The item's reference box (refitems.box: heading about +y from world +x; size along, up, across): its centre,
    its three axes (rows) and half extents."""
    turn = np.radians(item["heading_deg"])
    along = np.array([np.cos(turn), 0.0, -np.sin(turn)])
    across = np.array([np.sin(turn), 0.0, np.cos(turn)])
    up = np.array([0.0, 1.0, 0.0])
    return np.array(item["centre"]), np.stack([along, up, across]), np.array(item["size"]) / 2


def box_surface(item: dict, grow: float = 0.0) -> np.ndarray:
    """Points over the surface of the item's box (grown by `grow` on every side), in the scan's world."""
    centre, axes, half = box_corners_axes(item)
    half = half + grow
    grid = np.linspace(-1, 1, BOX_GRID)
    a, b = np.meshgrid(grid, grid)
    faces = []
    for k in range(3):
        for sign in (-1, 1):
            local = np.zeros((a.size, 3))
            others = [i for i in range(3) if i != k]
            local[:, k] = sign
            local[:, others[0]], local[:, others[1]] = a.ravel(), b.ravel()
            faces.append(local)
    local = np.concatenate(faces) * half
    return centre + local @ axes


def inside_box(points: np.ndarray, item: dict, grow: float) -> np.ndarray:
    centre, axes, half = box_corners_axes(item)
    local = (points - centre) @ axes.T
    return np.all(np.abs(local) <= half + grow, axis=1)


def _depth_lookup(depth: np.ndarray, conf: np.ndarray, view: View, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-pixel depth and ARKit's confidence at image `pixels`, and which are in frame."""
    rows, cols = depth.shape
    col = np.floor(pixels[:, 0] * cols / view.size[0]).astype(int)
    row = np.floor(pixels[:, 1] * rows / view.size[1]).astype(int)
    inside = np.isfinite(pixels).all(axis=1) & (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    d, c = np.full(len(pixels), np.nan), np.zeros(len(pixels), int)
    d[inside], c[inside] = depth[row[inside], col[inside]], conf[row[inside], col[inside]]
    return d, c, inside


def sees(scan: Scan, view: View, item: dict) -> dict | None:
    """Whether `view` sees the item's box well enough to segment and lift it; its projected box (image pixels) if so."""
    samples = box_surface(item)
    pixels, distance = view.project(samples)
    depth, conf = scan.depth(view)
    d, confidence, inside = _depth_lookup(depth, conf, view, pixels)
    inside &= distance > 0.1
    if inside.mean() < IN_FRAME:
        return None
    # Hidden: something measured nearer than the box's sample by more than the box's own depth (its front hides its back).
    hidden = d[inside] < distance[inside] - (2 * max(item["size"]) + NEAR_M)
    seen = ~hidden
    if seen.mean() < SEEN or (confidence[inside][seen] >= 1).mean() < MEASURED:
        return None
    x0, y0 = pixels[inside].min(axis=0)
    x1, y1 = pixels[inside].max(axis=0)
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(view.size[0]), x1), min(float(view.size[1]), y1)
    if max(x1 - x0, y1 - y0) < MIN_BOX_PX:
        return None
    return {"box_px": [x0, y0, x1, y1], "distance_m": float(np.median(distance[inside]))}


def direction(view: View, item: dict) -> np.ndarray:
    towards = np.array(item["centre"]) - view.camera_to_world[:3, 3]
    return towards / np.linalg.norm(towards)


def spread(candidates: list[tuple[View, dict]], kept_directions: list[np.ndarray], item: dict, limit: int) -> list[tuple[View, dict]]:
    """Up to `limit` candidates, each next the one most turned from every direction kept so far."""
    chosen, directions, left = [], list(kept_directions), list(candidates)
    while left and len(chosen) < limit:
        if directions:
            best = min(left, key=lambda c: max(float(direction(c[0], item) @ d) for d in directions))
        else:
            best = min(left, key=lambda c: c[1]["distance_m"])  # the nearest first, with nothing to spread from
        chosen.append(best)
        directions.append(direction(best[0], item))
        left.remove(best)
    return chosen


def lift_sure(scan: Scan, view: View, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`refitems.lift` (medium and sure), and which of the points are sure."""
    eroded = binary_erosion(mask, iterations=max(1, round(max(mask.shape) * _ERODE_SHARE)))
    points, pixels = scan.lidar_world(view, 1)
    conf = scan.depth(view)[1]
    rows, cols = conf.shape
    y = ((pixels[:, 0] + 0.5) * mask.shape[0] / rows).astype(int)
    x = ((pixels[:, 1] + 0.5) * mask.shape[1] / cols).astype(int)
    keep = eroded[y, x]
    return points[keep], conf[pixels[keep, 0], pixels[keep, 1]] == LIDAR_SURE


def seen_past(scan: Scan, view: View, points: np.ndarray) -> np.ndarray:
    """Which points `view`'s sure LiDAR saw past by more than `NEAR_M` (the nearest of the four depths round each, as
    small-shape's `Looked.judge`, so an item's edge never counts)."""
    from aomma.judges.smallshape import Looked

    _, past = Looked(scan, view).judge(points)
    return past


def segment_views(comfy, scan: Scan, item: dict, views: list[tuple[View, dict]], image_max_side: int) -> dict[str, np.ndarray]:
    """SAM 3 masks of the item in each view, prompted with its projected box (image size of the working image)."""
    from aomma.stages.image import load_working_image, to_jpeg
    from aomma.stages.inventory import Inventory, InventoryObject
    from aomma.stages.segment import segment

    masks = {}
    for view, seen in views:
        image, _ = load_working_image(view.image, image_max_side)
        x0, y0, x1, y1 = seen["box_px"]
        box = (1000 * x0 / view.size[0], 1000 * y0 / view.size[1], 1000 * x1 / view.size[0], 1000 * y1 / view.size[1])
        obj = InventoryObject(id=item["id"], bbox_2d=box, description=item.get("description", item["id"]),
                              size_m=tuple(item["size"]), on="")
        name = comfy.upload_image(to_jpeg(image), f"aomma_refviews_{scan.name}_{view.name}_{item['id']}.jpg")
        found, _ = segment(comfy, name, image.size, Inventory(objects=[obj]))
        masks[view.name] = found[item["id"]]
    return masks


def reference_views(scan: Scan, config_path: Path, refs: Path = REFS, only: list[str] | None = None) -> dict:
    """Build refs/<scan>/small_views/ for every small reference item (or those in `only`); returns views.json's data."""
    from aomma.cli import comfy_client, load_config
    from aomma.scoring.scoring import small_reference

    config = load_config(config_path)
    folder = refs / scan.name / FOLDER
    (folder / "points").mkdir(parents=True, exist_ok=True)
    comfy = comfy_client(config.comfy.light[0], refs / scan.name)
    shots = {v.name: v for v in scan.shots if v.depth_size}
    keyframes = [v for v in scan.keyframes if v.depth_size]
    record_path = folder / "views.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"scan": str(scan.folder), "items": {}}
    by_eye = json.loads((folder / BY_EYE).read_text()) if (folder / BY_EYE).exists() else {}
    for item in small_reference(scan.name, refs):
        if only and item["id"] not in only:
            continue
        print(f"== {item['id']}", flush=True)
        # The item's own sightings: its reference shots' masks, as small_items.json names them.
        own_masks, old_points = {}, []
        for shot, sighting in item["shots"].items():
            path = refs / scan.name / shot / "small" / "masks" / f"{sighting}.png"
            if shot in shots and path.exists():
                own_masks[shot] = np.asarray(Image.open(path).convert("L")) > 127
                old_points.append(lift(scan, shots[shot], own_masks[shot]))
        old = np.concatenate(old_points) if old_points else np.zeros((0, 3))
        looked = by_eye.get(item["id"], {})
        if looked.get("item"):
            # Wrong as an item by eye (a group overlapping other items): its old reference, as a thin item's.
            entry = {"reference_shots": list(own_masks), "candidates": 0, "kept": [], "dropped": {}, "old_points": len(old),
                     "points_by_view": {}, "views_with_points": 0, "thin": True, "by_eye": looked["item"],
                     "points": int(len(old))}
            np.save(folder / "points" / f"{item['id']}.npy", old)
            record["items"][item["id"]] = entry
            record_path.write_text(json.dumps(record, indent=1))
            print(f"  left out by eye ({looked['item']}): the old reference kept", flush=True)
            continue
        candidates = [(v, seen) for v in keyframes if (seen := sees(scan, v, item))]
        chosen = spread(candidates, [direction(shots[s], item) for s in own_masks], item, MAX_VIEWS)
        # Masks wrong by eye are dropped with no other view in their place, so every mask used has been looked at.
        wrong = looked.get("views", {})
        chosen = [(v, seen) for v, seen in chosen if v.name not in wrong]
        masks = segment_views(comfy, scan, item, chosen, config.image_max_side) if chosen else {}
        entry = {"reference_shots": list(own_masks), "candidates": len(candidates), "kept": [],
                 "dropped": {name: f"by eye: {why}" for name, why in wrong.items()}, "old_points": len(old)}
        by_view: dict[str, np.ndarray] = {}
        sure_of: dict[str, np.ndarray] = {}
        for shot, mask in own_masks.items():
            by_view[shot], sure_of[shot] = lift_sure(scan, shots[shot], mask)
        lifted = {}
        for view, seen in chosen:
            mask = masks[view.name]
            (folder / view.name).mkdir(exist_ok=True)
            Image.fromarray(mask).save(folder / view.name / f"{item['id']}.png")
            lifted[view.name] = lift_sure(scan, view, mask)
        # A keyframe's mask is the item when its points share surface with another view of it (its reference shots'
        # or another keyframe's): a mask on a neighbour would need the same mistake from another side. Not only with
        # the old sighting: one shot's medium points (the books at 2.5 m) are too noisy to test against.
        grow = max(GROW_M, max(item["size"]) / 2)
        for name, (points, sure) in lifted.items():
            others = [p for n, (p, _) in lifted.items() if n != name] + [by_view[s] for s in own_masks] + [old]
            others = np.concatenate([p for p in others if len(p)]) if any(len(p) for p in others) else np.zeros((0, 3))
            if len(points) < MIN_POINTS:
                entry["dropped"][name] = f"{len(points)} LiDAR points"
            elif max(shared(points, others), shared(others, points)) < 0.1:
                entry["dropped"][name] = "shares no surface with any other view of the item"
            elif not inside_box(np.median(points, axis=0)[None], item, grow)[0]:
                entry["dropped"][name] = "its points' median more than half its size outside the item's box"
            else:
                by_view[name], sure_of[name] = points, sure
                entry["kept"].append(name)
        # Checks across the views.
        views_by_name = {**shots, **{v.name: v for v in keyframes}}
        kept_points, counts = [], {}
        for name, points in by_view.items():
            if not len(points):
                continue
            others = [n for n in by_view if n != name]
            seen_through = np.zeros(len(points), int)
            for other in others:
                seen_through += seen_past(scan, views_by_name[other], points)
            # Two views, not one: one view's ray grazing the item's outline (a LiDAR pixel is ~1.3 cm at 2.5 m) sees
            # past its edge points though they are the item (keyframe poses agree: an item's views lie within ~1 cm).
            past = seen_through >= 2
            alone = np.ones(len(points), bool)
            others_points = [by_view[n] for n in others if len(by_view[n])]
            if others_points:
                distance, _ = cKDTree(np.concatenate(others_points)).query(points)
                alone = distance > NEAR_M
            sure = sure_of[name]
            # Medium must be confirmed by another view; sure only where there is another view to disagree.
            unconfirmed = alone & (~sure | bool(others_points))
            keep = ~past & ~unconfirmed
            counts[name] = {"points": int(len(points)), "sure": int(sure.sum()), "seen_past": int(past.sum()),
                            "unconfirmed": int((unconfirmed & ~past).sum()), "kept": int(keep.sum()),
                            "kept_sure": int((keep & sure).sum())}
            kept_points.append(points[keep])
        points = np.concatenate(kept_points) if kept_points else np.zeros((0, 3))
        entry["points_by_view"] = counts
        entry["views_with_points"] = sum(c["kept"] >= MIN_POINTS for c in counts.values())
        entry["thin"] = len(points) < MIN_POINTS
        if entry["thin"]:
            points = old
        entry["points"] = int(len(points))
        np.save(folder / "points" / f"{item['id']}.npy", points)
        record["items"][item["id"]] = entry
        print(f"  {len(candidates)} keyframes see it; kept {len(entry['kept'])} of {len(chosen)} masked "
              f"({', '.join(f'{k}: {v}' for k, v in entry['dropped'].items()) or 'none dropped'}); "
              f"{entry['points']} points from {entry['views_with_points']} views"
              + (" -- thin, the old reference kept" if entry["thin"] else f" (old reference {len(old)}, medium included)"),
              flush=True)
        record_path.write_text(json.dumps(record, indent=1))
    return record


def views_points(scan_name: str, item_id: str, refs: Path = REFS) -> np.ndarray | None:
    """The views reference's points for an item, or None if it has not been built."""
    path = refs / scan_name / FOLDER / "points" / f"{item_id}.npy"
    return np.load(path) if path.exists() else None


def sheets(scan: Scan, into: Path, refs: Path = REFS) -> list[Path]:
    """One sheet per item: each view's crop round the item with its mask tinted (reference shots and kept keyframes
    green-edged, dropped keyframes red-edged), to look at."""
    from aomma.scoring.scoring import small_reference

    folder = refs / scan.name / FOLDER
    record = json.loads((folder / "views.json").read_text())
    views = {v.name: v for v in [*scan.shots, *scan.keyframes]}
    into.mkdir(parents=True, exist_ok=True)
    made = []
    for item in small_reference(scan.name, refs):
        entry = record["items"].get(item["id"])
        if entry is None:
            continue
        tiles = []
        names = [(s, "shot") for s in entry["reference_shots"]] + [(k, "kept") for k in entry["kept"]] + \
                [(k, "dropped") for k in entry["dropped"]]
        for name, kind in names:
            view = views[name]
            if kind == "shot":
                path = refs / scan.name / name / "small" / "masks" / f"{item['shots'][name]}.png"
            else:
                path = folder / name / f"{item['id']}.png"
            if not path.exists():
                continue
            image = Image.open(view.image).convert("RGB")
            mask = Image.open(path).convert("L").resize(image.size)
            tint = Image.new("RGB", image.size, (255, 0, 160))
            image = Image.composite(Image.blend(image, tint, 0.45), image, mask)
            m = np.asarray(mask) > 127
            if m.any():
                rows, cols = np.nonzero(m)
                pad = max(40, int(0.4 * max(np.ptp(rows), np.ptp(cols))))
                box = (max(0, cols.min() - pad), max(0, rows.min() - pad), min(image.width, cols.max() + pad), min(image.height, rows.max() + pad))
                image = image.crop(box)
            image.thumbnail((360, 360))
            tile = Image.new("RGB", (370, 400), {"shot": (40, 160, 60), "kept": (40, 160, 60), "dropped": (200, 40, 40)}[kind])
            tile.paste(image, (5, 5))
            ImageDraw.Draw(tile).text((8, 372), f"{name} {kind}" + (f": {entry['dropped'][name]}"[:44] if kind == "dropped" else ""), fill=(255, 255, 255))
            tiles.append(tile)
        if not tiles:
            continue
        per_row = 5
        sheet = Image.new("RGB", (370 * min(per_row, len(tiles)), 400 * ((len(tiles) + per_row - 1) // per_row) + 30), (30, 30, 30))
        for k, tile in enumerate(tiles):
            sheet.paste(tile, (370 * (k % per_row), 30 + 400 * (k // per_row)))
        ImageDraw.Draw(sheet).text((8, 8), f"{scan.name} {item['id']}: {item.get('description', '')} -- {entry['points']} points "
                                            f"from {entry['views_with_points']} views" + (" (thin: old reference)" if entry["thin"] else ""),
                                   fill=(255, 255, 255))
        path = into / f"{scan.name.split('-')[1]}-{item['id']}.jpg"
        sheet.save(path, quality=85)
        made.append(path)
    return made
