"""`aomma small-shape`: each small item's 3D shape against the scan's own measurement of it, as placed and with an
oracle pose, both ways: does the shape reach what was measured, and does it fill space the scan saw empty.

**The measurement** of each of gate 3's reference small items (`refs/<scan>/small_items.json`) is its surface as the
reference shots' LiDAR saw it: each shot's mask of it lifted into the scan's world (`refitems.lift`). **The shape** is
the run item matched to it (one match per shot shared by every scene, `aomma small-match`), a generated model or a
gate 4 box alike, as surface points where the run placed it, in the scan's world. Two shares, at `NEAR_M`:

- **coverage**: of the item's measured points, the share within `NEAR_M` of the shape's surface. Too small, the wrong
  form, or out of place, and it falls.
- **overreach**: of the shape's surface points that a reference shot's LiDAR could judge (in its frame, sure), the
  share lying more than `NEAR_M` in front of what that LiDAR measured there (the nearest of the four depths round the
  point, so an item's edge never counts): the camera saw past them, so the shape fills space the scan shows empty. The
  air a box adds round a guitar or a plant, or a model too big, and it rises.
- **fit**: the two in one, 2 c (1 - o) / (c + 1 - o), high only when both are good.

**As placed** is what the pipeline delivers. **Moved** keeps the pose stage's turn, stand and size and only moves the
shape onto the measurement (a few steps closing on the measured points): what its position alone costs. **Oracle pose** gives every shape the same freedom: turned about the up
axis (`YAWS`), stood on any of its six sides (`UPS`), scaled uniformly (`SCALES` of its size as placed, then
`FINE_SCALES`), and moved to fit the measurement (its centre on the reference item's, then a few steps closing on
the measured points); the best fit kept. It says how good the shape is with the pose stage's errors left out, and
the pose it needed says what those errors are (turn, stand, scale, move). The oracle pose is the reference's: it is
reported, never written back, and never used to choose anything the pipeline makes.

Rows ("small_shape", added to <into>/results.jsonl) carry "placed_*", "moved_*" and "oracle_*" coverage, overreach
and fit, "moved_by_m" (the move "moved" made), and
"turn_deg", "stood_deg", "scale", "moved_m".
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from aomma.data.capture import LIDAR_SURE, REFS, Scan, View, _manifest, to_frame
from aomma.layout import SceneLayout
from aomma.references.refitems import lift
from aomma.scoring.scoring import code_of, small_names, small_reference
from aomma.data.views import run_scan, run_to_scan

# Near enough to count as the same surface: a few LiDAR pixels at a metre or two, and ARKit's depth noise.
NEAR_M = 0.03
YAWS = 24  # every 15 degrees
SCALES = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8)
FINE_SCALES = (0.85, 0.92, 1.0, 1.08, 1.17)
# Surface points of the shape: all of them to judge, fewer while searching.
SAMPLES, SEARCH_SAMPLES = 20000, 4000
# Measured points of the item kept, at most.
MEASURED_MAX = 3000
# The oracle search keeps this many of its coarse poses to refine.
KEEP = 8


def _rotation(axis: str, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# The six ways an item can stand, in the scan's world (+y up): as placed, on its back or front, on either side, upside down.
UPS = [np.eye(3), _rotation("x", 90), _rotation("x", -90), _rotation("z", 90), _rotation("z", -90), _rotation("x", 180)]


def sample_asset(path: Path, count: int, seed: int = 0) -> np.ndarray:
    """Points spread evenly over an asset's surface in its own frame: any polygon mesh (a gate 4 box has quads)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    rng = np.random.default_rng(seed)
    triangles = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        to_asset = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        vertices = np.array(mesh.GetPointsAttr().Get()) @ to_asset[:3, :3] + to_asset[3, :3]
        indices, start = np.array(mesh.GetFaceVertexIndicesAttr().Get()), 0
        for n in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[start : start + n]
            triangles += [vertices[[face[0], face[k], face[k + 1]]] for k in range(1, n - 1)]
            start += n
    corners = np.array(triangles)
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    chosen = rng.choice(len(corners), size=count, p=areas / areas.sum())
    root, other = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - root, root * (1 - other), root * other], axis=1)
    return np.einsum("nk,nkd->nd", weights, corners[chosen])


def placed_points(run_dir: Path, name: str, count: int = SAMPLES) -> np.ndarray | None:
    """The item's surface where the run placed it (`layout.json`, model or box alike), in the run's world."""
    from aomma.stages.pose import matrix_from_euler_xyz_deg

    layout = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    placement = next((o for o in layout.objects if o.name == name and not o.left_out), None)
    if placement is None:
        return None
    points = sample_asset(run_dir / placement.asset, count)
    return placement.scale * points @ matrix_from_euler_xyz_deg(placement.rotate_xyz_deg).T + np.array(placement.translate)


class Looked:
    """One reference shot's LiDAR, to ask of any world point whether the camera saw past it."""

    def __init__(self, scan: Scan, view: View):
        self.view = view
        self.depth, conf = scan.depth(view)
        self.sure = conf == LIDAR_SURE

    def judge(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each point: whether this LiDAR can judge it (in frame, its four neighbouring depths sure), and whether it
        lies more than `NEAR_M` in front of the nearest of them (seen past: empty space)."""
        pixels, distance = self.view.project(points)
        rows, cols = self.depth.shape
        x = pixels[:, 0] * cols / self.view.size[0] - 0.5
        y = pixels[:, 1] * rows / self.view.size[1] - 0.5
        inside = (distance > 0) & np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= cols - 1) & (y <= rows - 1)
        judged, past = np.zeros(len(points), bool), np.zeros(len(points), bool)
        x0, y0 = np.minimum(x[inside].astype(int), cols - 2), np.minimum(y[inside].astype(int), rows - 2)
        corners = [(y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)]
        sure = np.all([self.sure[r, c] for r, c in corners], axis=0)
        nearest = np.min([self.depth[r, c] for r, c in corners], axis=0)
        index = np.flatnonzero(inside)
        judged[index] = sure
        past[index] = sure & (distance[inside] < nearest - NEAR_M)
        return judged, past


def measured_points(scan: Scan, item: dict, views: dict[str, View], refs: Path) -> np.ndarray:
    """The item's surface as the reference shots' LiDAR saw it, each shot's mask lifted into the scan's world."""
    found = []
    for shot, sighting in item["shots"].items():
        path = refs / scan.name / shot / "small" / "masks" / f"{sighting}.png"
        if shot in views and path.exists():
            found.append(lift(scan, views[shot], np.asarray(Image.open(path).convert("L")) > 127))
    points = np.concatenate(found) if found else np.zeros((0, 3))
    if len(points) > MEASURED_MAX:
        points = points[np.random.default_rng(0).choice(len(points), MEASURED_MAX, replace=False)]
    return points


def reference_points(scan: Scan, item: dict, views: dict[str, View], refs: Path, reference: str = "shots") -> np.ndarray:
    """The item's measured surface: its reference shots' LiDAR (`measured_points`), or with `reference="views"` the
    many-view reference `aomma ref-views` built (refviews.py), at most `MEASURED_MAX` points either way."""
    if reference == "shots":
        return measured_points(scan, item, views, refs)
    from aomma.references.refviews import views_points

    points = views_points(scan.name, item["id"], refs)
    if points is None:
        raise SystemExit(f"{scan.name}: no views reference for {item['id']}; run `aomma ref-views {scan.folder}` first")
    if len(points) > MEASURED_MAX:
        points = points[np.random.default_rng(0).choice(len(points), MEASURED_MAX, replace=False)]
    return points


def fit_shares(shape: np.ndarray, tree: cKDTree, measured: np.ndarray, looked: list[Looked],
               rotation: np.ndarray, scale: float, move: np.ndarray) -> dict:
    """Coverage, overreach and fit of a shape whose centred surface points (`tree` over them) are posed as
    `move + scale * points @ rotation.T`; `shape` is posed points to judge for overreach (all of them, or fewer)."""
    distance, _ = tree.query((measured - move) @ rotation / scale)
    coverage = float(np.mean(distance * scale <= NEAR_M)) if len(measured) else 0.0
    judged, past = np.zeros(len(shape), bool), np.zeros(len(shape), bool)
    for one in looked:
        j, p = one.judge(shape)
        judged |= j
        past |= p
    overreach = float(past.sum() / judged.sum()) if judged.any() else 0.0
    fit = 2 * coverage * (1 - overreach) / (coverage + 1 - overreach) if coverage + 1 - overreach > 0 else 0.0
    return {"coverage": round(coverage, 3), "overreach": round(overreach, 3), "fit": round(fit, 3)}


def closed(tree: cKDTree, local: np.ndarray, measured: np.ndarray, rotation: np.ndarray, scale: float, move: np.ndarray,
           steps: int = 4) -> np.ndarray:
    """`move` brought onto the measurement: each step moves the shape by the mean gap from the measured points to
    their nearest shape points."""
    for _ in range(steps):
        _, nearest = tree.query((measured - move) @ rotation / scale)
        move = move - np.mean(move + scale * local[nearest] @ rotation.T - measured, axis=0)
    return move


def oracle(local: np.ndarray, measured: np.ndarray, looked: list[Looked], start: np.ndarray) -> tuple[dict, np.ndarray, float, np.ndarray]:
    """The turn, stand, scale and move of `local` (centred surface points) that fit the measurement best."""
    tree = cKDTree(local)
    few = local[np.random.default_rng(1).choice(len(local), min(SEARCH_SAMPLES, len(local)), replace=False)]

    def shares(rotation: np.ndarray, scale: float, move: np.ndarray, all_points: bool = False) -> dict:
        posed = move + scale * (local if all_points else few) @ rotation.T
        return fit_shares(posed, tree, measured, looked, rotation, scale, move)

    turns = [_rotation("y", 360 * k / YAWS) @ up for up in UPS for k in range(YAWS)]
    coarse = sorted(((shares(r, s, start)["fit"], i, s) for i, r in enumerate(turns) for s in SCALES), reverse=True)[:KEEP]
    best = None
    for _, i, s in coarse:
        for f in FINE_SCALES:
            move = closed(tree, local, measured, turns[i], s * f, start)
            found = shares(turns[i], s * f, move)
            if best is None or found["fit"] > best[0]["fit"]:
                best = (found, turns[i], s * f, move)
    _, rotation, scale, move = best
    return shares(rotation, scale, move, all_points=True), rotation, scale, move


def small_shape_run(run_dir: Path, match: dict[str, dict[str, str]], label: str, refs: Path = REFS,
                    reference: str = "shots") -> list[dict]:
    scan, shot = run_scan(run_dir)
    manifest = _manifest(run_dir)
    run_to_world = run_to_scan(run_dir, shot)
    shared = match.get(f"{scan.name}/{shot.name}", {})
    candidates = small_names(run_dir)
    views = {v.name: v for v in scan.shots if v.role == "reference" and v.depth_size}
    looked = [Looked(scan, v) for v in views.values()]
    base = {"run": str(run_dir), "label": label, "scan": scan.name, "shot": shot.name, "measure": "small_shape",
            "seed_offset": manifest.get("seed_offset", 0), "reference": reference, **code_of(run_dir)}
    rows = []
    for item in small_reference(scan.name, refs):
        name = shared.get(item["id"])
        if name not in candidates:
            continue
        measured = reference_points(scan, item, views, refs, reference)
        points = placed_points(run_dir, name)
        if len(measured) < 20 or points is None:
            continue
        placed = to_frame(points, run_to_world)
        centre = placed.mean(axis=0)
        local = placed - centre
        tree = cKDTree(local)
        as_placed = fit_shares(placed, tree, measured, looked, np.eye(3), 1.0, centre)
        # Moving is kept only where it fits better: the closing steps can drift off a thin item.
        onto = closed(tree, local, measured, np.eye(3), 1.0, centre)
        moved = fit_shares(onto + local, tree, measured, looked, np.eye(3), 1.0, onto)
        if moved["fit"] < as_placed["fit"]:
            onto, moved = centre, as_placed
        # The oracle starts from the reference item's centre: its box round the measured points.
        found, rotation, scale, move = oracle(local, measured, looked, np.array(item["centre"]))
        # The oracle is at least as good as the pose stage's own turn and size, moved: the search may miss it.
        if found["fit"] < moved["fit"]:
            found, rotation, scale, move = moved, np.eye(3), 1.0, onto
        up = rotation @ np.array([0.0, 1.0, 0.0])
        forward = rotation @ np.array([1.0, 0.0, 0.0])
        rows.append({**base, "item": item["id"], "model": name, "measured_points": len(measured),
                     **{f"placed_{k}": v for k, v in as_placed.items()}, **{f"moved_{k}": v for k, v in moved.items()},
                     "moved_by_m": round(float(np.linalg.norm(onto - centre)), 3), **{f"oracle_{k}": v for k, v in found.items()},
                     "turn_deg": round(abs(float(np.degrees(np.arctan2(-forward[2], forward[0])))), 1),
                     "stood_deg": round(float(np.degrees(np.arccos(np.clip(up[1], -1, 1)))), 1),
                     "scale": round(float(scale), 3), "moved_m": round(float(np.linalg.norm(move - centre)), 3)})
    return rows


def small_shape(run_dirs: list[Path], match_file: Path, out: Path, label: str, refs: Path = REFS,
                reference: str = "shots") -> Path:
    """Score each run's small items' 3D shape, as placed and with an oracle pose, adding rows to out/results.jsonl."""
    match = json.loads(match_file.read_text())
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    for run_dir in run_dirs:
        rows = small_shape_run(run_dir, match, label, refs, reference)
        with results.open("a") as f:
            for row in rows:
                f.write(json.dumps(row | {"scored": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}) + "\n")
        print(f"== {run_dir}: {len(rows)} small items", flush=True)
        if rows:
            def mean(key: str) -> float:
                return float(np.mean([r[key] for r in rows]))

            print(f"  as placed: coverage {mean('placed_coverage'):.2f}, overreach {mean('placed_overreach'):.2f}, fit "
                  f"{mean('placed_fit'):.2f}; moved: fit {mean('moved_fit'):.2f}, by {np.median([r['moved_by_m'] for r in rows]):.2f} m "
                  f"median; oracle pose: coverage {mean('oracle_coverage'):.2f}, overreach "
                  f"{mean('oracle_overreach'):.2f}, fit {mean('oracle_fit'):.2f}; scale {np.median([r['scale'] for r in rows]):.2f} "
                  f"median, moved {np.median([r['moved_m'] for r in rows]):.2f} m median, stood on another side "
                  f"{sum(r['stood_deg'] > 45 for r in rows)} of {len(rows)}", flush=True)
    return results
