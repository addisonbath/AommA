"""A room's shell (floor, ceiling, walls) from the fused depth of every frame a run was given.

From one photo, today's shell guesses most of the room; from the 3 inputs and 20 keyframes fused, this method found
the floor within 5 cm in 16 of 18 dev venues and the ceiling in 13, drew 0.38 of the laser's shell against 0.19, and
built none of today's large false surfaces (walls through rooms, floors on raised surfaces)
(`lab/20261209-multiview-shell/report.md`, arm D-).

A shell is a list of `Plane`s: a flat rectangle cut into 5 cm cells, built only in the cells where fused points lie.
Nothing is built where no frame measured. Floor and ceiling are the lowest and highest dense bands of level cells;
walls are lines through sideways cells, each judged by its own line and refused where the frames saw through it.
Everything is in the run's world: +z up, metres (`stages.fuse`).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from aomma.stages.fuse import Fused

# A plane's cells: fine enough to follow a doorway's edge, coarse enough that the LiDAR's 2 cm spacing at a few
# metres fills them.
CELL_M = 0.05
# Level (facing up or down) and sideways: within 20 degrees, as the single-photo shell's world model takes them.
FACING_DEG = 20.0
# The floor (ceiling) is the lowest (highest) 2 cm band of level points holding 1% of them; its level is their
# weighted median within 3 cm of that band. A cell weighs the points in it, so sparse noise under a floor counts as
# little as it was measured.
BAND_M = 0.02
BAND_SHARE = 0.01
ON_LEVEL_M = 0.03
# Below a floor (above a ceiling) nothing should be measured: more than 1% of the points over 10 cm beyond it and
# the level is not the floor (a raised surface was taken for it), so none is built. The floor check, unchanged
# from the single-photo shell's rule; with several views no floor came near it (largest share 0.18%).
BELOW_M = 0.10
BELOW_SHARE = 0.01
# Walls are fitted between this far over the floor and under the ceiling, clear of skirting and cornices.
CLEAR_M = 0.15
# Where no ceiling is found the walls are fitted up to this, the single-photo shell's assumed room height. It limits
# only which points are looked at; no ceiling is built from it.
ROOM_HEIGHT_M = 2.4
# Wall lines, as the single-photo shell fits them: points within 4 cm of a line are on it; a found line clears 25 cm
# either side; a wall must rise at least half a metre; 400 random pairs per search.
INLIER_M = 0.04
LAYER_M = 0.25
MIN_HEIGHT_M = 0.5
TRIALS = 400
# A wall is judged by its own line, since once a whole room's points compete a share of all sideways points misses
# plain walls and fits lines across rooms: its points' longest run along the line (gaps up to a doorway's width, 1 m)
# is at least half a metre, with points in at least half of its 10 cm stretches. The search stops at 12 walls, 40
# tries, or when the best line left holds under 100 cells (about 0.04 m2 at 2 cm).
MIN_CELLS = 100
MAX_WALLS = 12
MAX_TRIES = 40
BIN_M = 0.10
MIN_LENGTH_M = 0.5
MIN_FILLED = 0.5
GAP_M = 1.0
# A wall is seen through, so no wall, when more points were measured over 30 cm behind it (within its length and
# height) than lie on it: a camera looked past where it would stand. A found line's points are cleared only 30 cm
# past its ends, so a wall in line with it elsewhere is not erased with it.
SEEN_PAST_M = 0.30
SEEN_PAST_RATIO = 1.0
CLEAR_PAST_M = 0.30
# A wall with a parallel wall 10 cm to 1.5 m behind it over half its length is the side of a thing standing in front.
PARALLEL_DEG = 5.0
BEHIND_MIN_M = 0.10
BEHIND_MAX_M = 1.5
OVERLAP = 0.5
# The wall search is seeded; the seed is written with the shell.
SEED = 0
# Off: a wall is built only where its fitting band's points lie (floor +15 cm to ceiling -15 cm), as fitted. On: it
# is still fitted in that band, then built from every sideways point within `INLIER_M` of its line and along its
# length, from the floor to the ceiling, which is still only what was measured. Off, 42-49% of the true walls' cells
# within 15 cm of the floor or ceiling are left to the instance stage, against 12-19% at mid-height
# (lab/20261215-pipeline-review, the shell agent), and the strips they form are boxed as objects or called part of the
# room. Counted offline on the dense+assoc train rooms, the full-height walls take 3% of the off-shell cells and most
# of 49 instances, 23 of them boxed; taking only those boxes out moves boxes on structure 39 to 35 and no matched
# object (lab/20261218-wall-height). On by default: on the shell bench, with every instance boxed and against walls
# in their band, it took boxes on structure 340 to 268 over the 21 keyed venues (-44 on the 14 dev ones, p 0.002),
# matched no fewer objects (-2 on dev, p 0.383 for a fall) and gave 4.10 cm better seen depth on dev [-6.59, -1.96],
# better on all 16 dev venues; against the simplest shell -3.72 cm [-6.61, -1.23] and +24 matched. False shell rose
# 0.024 to 0.025 on dev against the band (lab/20261221-shell-bench).
WALLS_FULL_HEIGHT = True
# On: the stage's simplest version, the floor and ceiling from the height histogram and walls by plain line fits, for
# today's four rules to be judged against. No floor (ceiling) is refused for what lies beyond it (`BELOW_SHARE`); every
# line the search finds with `MIN_CELLS` cells is a wall, built where its points in the band lie along the whole line,
# with no run, length, fill or height judged (`MIN_LENGTH_M`, `MIN_FILLED`, `MIN_HEIGHT_M`), no frames' look past it
# (`SEEN_PAST_M`) and no parallel wall behind it (`PARALLEL_DEG`). The search's caps (`MAX_WALLS`, `MAX_TRIES`) stay:
# they bound its cost, not what it judges a wall. On the 9 train shells the four rules refused 75 lines and dropped 3
# walls (lab/20261221-shell-diagnosis). Together, on 16 dev venues, they cost 2 of the laser's 129 walls, halved false
# shell (0.045 to 0.024) and matched 26 more objects (p 0.004), at no change in seen depth or boxes on structure: the
# simplest version's extra walls are mostly not walls and take things' cells (lab/20261221-shell-bench).
SIMPLEST_SHELL = False

SHELL_FILE = "shell.json"
SHELL_USD = "shell.usda"


@dataclass
class Plane:
    """A flat rectangle cut into `CELL_M` cells, built where `mask` is true."""

    kind: str  # "floor", "ceiling" or "wall"
    origin: np.ndarray  # the corner of cell (0, 0)
    u: np.ndarray  # unit axis along the mask's rows
    v: np.ndarray  # unit axis along the mask's columns
    normal: np.ndarray  # unit, facing the room
    mask: np.ndarray  # (rows, cols) bool

    def to_json(self) -> dict:
        rows, cols = np.nonzero(self.mask)
        return {"kind": self.kind, "origin": self.origin.tolist(), "u": self.u.tolist(), "v": self.v.tolist(),
                "normal": self.normal.tolist(), "shape": list(self.mask.shape),
                "built": np.c_[rows, cols].tolist()}

    @classmethod
    def from_json(cls, entry: dict) -> "Plane":
        mask = np.zeros(entry["shape"], bool)
        built = np.array(entry["built"], int).reshape(-1, 2)
        mask[built[:, 0], built[:, 1]] = True
        return cls(entry["kind"], *(np.array(entry[k], float) for k in ("origin", "u", "v", "normal")), mask)

    def transformed(self, matrix: np.ndarray) -> "Plane":
        """The same plane moved by a rigid 4x4 `matrix` (into the scan's world, say)."""
        r, t = matrix[:3, :3], matrix[:3, 3]
        return Plane(self.kind, r @ self.origin + t, r @ self.u, r @ self.v, r @ self.normal, self.mask)


def _band(heights: np.ndarray, weights: np.ndarray, lowest: bool) -> float | None:
    """The level of the lowest (or highest) `BAND_M` band holding `BAND_SHARE` of the weight: the weighted median of
    the heights within `ON_LEVEL_M` of it. None with under 100 points."""
    if weights.sum() < 100:
        return None
    h = heights if lowest else -heights
    # Enough edges to reach past the highest point, at least two (all the points at one height still make a band).
    edges = h.min() + BAND_M * np.arange(int((h.max() - h.min()) // BAND_M) + 2)
    counts, _ = np.histogram(h, edges, weights=weights)
    dense = np.flatnonzero(counts >= BAND_SHARE * weights.sum())
    if not len(dense):
        return None
    near = (h >= edges[dense[0]] - ON_LEVEL_M) & (h <= edges[dense[0] + 1] + ON_LEVEL_M)
    order = np.argsort(h[near])
    cum = np.cumsum(weights[near][order])
    level = float(h[near][order][np.searchsorted(cum, cum[-1] / 2)])
    return level if lowest else -level


def _mask_from(coords: np.ndarray, closing: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The cells of `coords` (N, 2, metres along u and v), closed over gaps of `closing` cells: the first cell's
    index and the mask."""
    cells = np.floor(coords / CELL_M).astype(int)
    lo = cells.min(0) - closing
    shape = cells.max(0) - lo + 1 + closing
    mask = np.zeros(shape, bool)
    mask[cells[:, 0] - lo[0], cells[:, 1] - lo[1]] = True
    if closing:
        mask = ndimage.binary_closing(mask, np.ones((2 * closing + 1, 2 * closing + 1)), border_value=0)
    return lo, mask


def level_plane(kind: str, fused: Fused) -> tuple[Plane | None, dict]:
    """The floor (the lowest band of up-facing cells) or ceiling (the highest of down-facing), built where seen, and
    what was found: its level, the share of points beyond it, how tightly its points lie, or why none was built."""
    floor = kind == "floor"
    up = np.cos(np.radians(FACING_DEG))
    facing = fused.normals[:, 2] > up if floor else fused.normals[:, 2] < -up
    z = fused.points[:, 2]
    level = _band(z[facing], fused.counts[facing].astype(float), lowest=floor)
    info: dict = {"found": level is not None}
    if level is None:
        return None, info
    w = fused.counts.astype(float)
    beyond = float((w * (z < level - BELOW_M)).sum() / w.sum() if floor else (w * (z > level + BELOW_M)).sum() / w.sum())
    info |= {"level": level, "beyond_share": beyond}
    if beyond > BELOW_SHARE and not SIMPLEST_SHELL:
        info["refused"] = True
        return None, info
    on = facing & (np.abs(z - level) <= ON_LEVEL_M)
    info["spread_m"] = float(np.median(np.abs(z[facing & (np.abs(z - level) <= 0.10)] - level)))
    lo, mask = _mask_from(fused.points[on][:, :2])
    u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    origin = lo[0] * CELL_M * u + lo[1] * CELL_M * v + np.array([0, 0, level])
    normal = np.array([0, 0, 1.0]) if floor else np.array([0, 0, -1.0])
    return Plane(kind, origin, u, v, normal, mask), info


def walls(fused: Fused, floor_z: float | None, ceiling_z: float | None, seed: int = SEED) -> tuple[list[Plane], dict]:
    """Walls: lines found one at a time through sideways cells by seeded random pairs, each kept only if its own run
    of points is long and full enough and the frames did not see through it; a wall with a parallel one behind it is
    a thing's side. Each faces the side its cells' normals face, at its points' median, built where they lie."""
    z = fused.points[:, 2]
    bottom = (floor_z if floor_z is not None else float(np.percentile(z, 1))) + CLEAR_M
    top = (ceiling_z - CLEAR_M) if ceiling_z is not None else bottom - CLEAR_M + ROOM_HEIGHT_M - CLEAR_M
    level = np.sin(np.radians(FACING_DEG))
    side = (np.abs(fused.normals[:, 2]) < level) & (z > bottom) & (z < top)
    pts, nrm = fused.points[side], fused.normals[side]
    plan = pts[:, :2]
    every_plan = fused.points[:, :2]
    every_between = (z > bottom) & (z < top)
    rng = np.random.default_rng(seed)
    found, refused, tries = [], {"short": 0, "sparse": 0, "seen through": 0, "low": 0}, 0
    while len(plan) >= 2 and len(found) < MAX_WALLS and tries < MAX_TRIES:
        tries += 1
        best = np.zeros(len(plan), bool)
        for _ in range(TRIALS):
            a, b = plan[rng.choice(len(plan), 2, replace=False)]
            along = b - a
            if np.linalg.norm(along) < 0.2:
                continue
            normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
            inliers = np.abs((plan - a) @ normal) < INLIER_M
            if inliers.sum() > best.sum():
                best = inliers
        if best.sum() < MIN_CELLS:
            break
        centre = plan[best].mean(0)
        along = np.linalg.svd(plan[best] - centre, full_matrices=False)[2][0]
        normal = np.array([-along[1], along[0]])
        if (nrm[best][:, :2] @ normal).mean() < 0:
            normal = -normal
        ahead = (plan - centre) @ normal
        span = (plan - centre) @ along
        on = np.abs(ahead) < INLIER_M
        if SIMPLEST_SHELL:
            # The whole line is the wall: no run, no verdict.
            if on.sum() < 3:
                plan, pts, nrm = plan[~best], pts[~best], nrm[~best]
                continue
            lo, hi = float(span[on].min()), float(span[on].max())
            face = float(np.median(ahead[on]))
            found.append((centre + normal * face, along, normal, pts[on], _full_height(
                fused, centre, along, normal, lo, hi, floor_z, ceiling_z, level) if WALLS_FULL_HEIGHT else pts[on]))
            clear = (np.abs(ahead) < LAYER_M) & (span >= lo - CLEAR_PAST_M) & (span <= hi + CLEAR_PAST_M)
            plan, pts, nrm = plan[~clear], pts[~clear], nrm[~clear]
            continue
        stretches = np.floor(span[on] / BIN_M).astype(int)
        bins = np.unique(stretches)
        runs = np.split(bins, np.flatnonzero(np.diff(bins) > GAP_M / BIN_M) + 1)
        run = max(runs, key=lambda r: ((stretches >= r[0]) & (stretches <= r[-1])).sum())
        lo, hi = run[0] * BIN_M, (run[-1] + 1) * BIN_M
        within = (span >= lo) & (span <= hi)
        on &= within
        verdict = None
        if hi - lo < MIN_LENGTH_M:
            verdict = "short"
        elif len(run) < MIN_FILLED * (run[-1] - run[0] + 1):
            verdict = "sparse"
        elif on.sum() < 3 or np.percentile(pts[on, 2], 99) - np.percentile(pts[on, 2], 1) < MIN_HEIGHT_M:
            verdict = "low"
        else:
            face = float(np.median(ahead[on]))
            ahead_all = (every_plan - centre) @ normal - face
            span_all = (every_plan - centre) @ along
            past = every_between & (ahead_all < -SEEN_PAST_M) & (span_all >= lo) & (span_all <= hi)
            if past.sum() > SEEN_PAST_RATIO * on.sum():
                verdict = "seen through"
            else:
                found.append((centre + normal * face, along, normal, pts[on], _full_height(
                    fused, centre, along, normal, lo, hi, floor_z, ceiling_z, level) if WALLS_FULL_HEIGHT else pts[on]))
        if verdict:
            refused[verdict] += 1
        clear = (np.abs(ahead) < LAYER_M) & (span >= lo - CLEAR_PAST_M) & (span <= hi + CLEAR_PAST_M)
        clear |= best & ~within if verdict else np.zeros_like(clear)
        plan, pts, nrm = plan[~clear], pts[~clear], nrm[~clear]
    keep = []
    for i, (c, a, n, p, built) in enumerate(found):
        span_i = (p[:, :2] - c) @ a
        thing = False
        if SIMPLEST_SHELL:
            keep.append((c, a, n, p, built))
            continue
        for j, (c2, a2, _, p2, _) in enumerate(found):
            if i == j or abs(a @ a2) < np.cos(np.radians(PARALLEL_DEG)):
                continue
            behind = (c2 - c) @ n
            if not -BEHIND_MAX_M < behind < -BEHIND_MIN_M:
                continue
            span_j = (p2[:, :2] - c) @ a
            lo, hi = max(span_i.min(), span_j.min()), min(span_i.max(), span_j.max())
            if hi - lo >= OVERLAP * (span_i.max() - span_i.min()):
                thing = True
                break
        if not thing:
            keep.append((c, a, n, p, built))
    planes = []
    for c, a, n, _, built in keep:
        u = np.array([a[0], a[1], 0.0])
        v = np.array([0, 0, 1.0])
        base = np.array([c[0], c[1], 0.0])
        lo, mask = _mask_from(np.c_[(built - base) @ u, built[:, 2]])
        planes.append(Plane("wall", base + lo[0] * CELL_M * u + lo[1] * CELL_M * v, u, v, np.array([n[0], n[1], 0.0]),
                            mask))
    spread = [float(np.median(np.abs((p[:, :2] - c) @ n))) for c, _, n, p, _ in keep]
    return planes, {"found": len(found), "kept": len(keep), "refused": refused,
                    "spread_m": float(np.median(spread)) if spread else None}


def _full_height(fused: Fused, centre: np.ndarray, along: np.ndarray, normal: np.ndarray, lo: float, hi: float,
                 floor_z: float | None, ceiling_z: float | None, level: float) -> np.ndarray:
    """The points a wall fitted in its band is built from when `WALLS_FULL_HEIGHT` is on: every sideways point on its
    line (within `INLIER_M`, as its band's points were taken) and along its found length, between the floor and the
    ceiling where they were found; past an unfound one, as far as points were measured."""
    z = fused.points[:, 2]
    plan = fused.points[:, :2] - centre
    span = plan @ along
    keep = (np.abs(fused.normals[:, 2]) < level) & (np.abs(plan @ normal) < INLIER_M) & (span >= lo) & (span <= hi)
    if floor_z is not None:
        keep &= z >= floor_z
    if ceiling_z is not None:
        keep &= z <= ceiling_z
    return fused.points[keep]


def build(fused: Fused, seed: int = SEED) -> tuple[list[Plane], dict]:
    """The shell's planes from fused cells, and what was found and refused on the way."""
    floor, floor_info = level_plane("floor", fused)
    ceiling, ceiling_info = level_plane("ceiling", fused)
    wall_planes, wall_info = walls(fused, floor_info.get("level") if floor else None,
                                   ceiling_info.get("level") if ceiling else None, seed)
    planes = [p for p in (floor, ceiling) if p is not None] + wall_planes
    return planes, {"floor": floor_info, "ceiling": ceiling_info, "walls": wall_info, "seed": seed}


def render(planes: list[Plane], camera_to_world: np.ndarray, k: np.ndarray, size: tuple[int, int],
           grid: tuple[int, int]) -> np.ndarray:
    """Depth along the camera's axis (camera x right, y up, looking down -z) on a (rows, cols) `grid`, inf where no
    plane is built: the planes and camera in one world. `k` is at the image's `size` (width, height)."""
    rows, cols = grid
    k = k.astype(float).copy()
    k[0] *= cols / size[0]
    k[1] *= rows / size[1]
    vv, uu = np.mgrid[0:rows, 0:cols]
    camera = np.stack([(uu + 0.5 - k[0, 2]) / k[0, 0], -(vv + 0.5 - k[1, 2]) / k[1, 1], -np.ones_like(uu, float)], -1)
    rays = camera.reshape(-1, 3) @ camera_to_world[:3, :3].T  # each 1 deep along the camera's axis
    eye = camera_to_world[:3, 3]
    best = np.full(len(rays), np.inf)
    for p in planes:
        facing = rays @ p.normal
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((p.origin - eye) @ p.normal) / facing
        hit = np.isfinite(t) & (t > 0) & (t < best)
        if not hit.any():
            continue
        q = eye + t[hit, None] * rays[hit] - p.origin
        a = np.floor(q @ p.u / CELL_M).astype(int)
        b = np.floor(q @ p.v / CELL_M).astype(int)
        inside = (a >= 0) & (b >= 0) & (a < p.mask.shape[0]) & (b < p.mask.shape[1])
        built = np.zeros(len(a), bool)
        built[inside] = p.mask[a[inside], b[inside]]
        index = np.flatnonzero(hit)[built]
        best[index] = t[index]
    return best.reshape(rows, cols)


def write(planes: list[Plane], info: dict, run_dir: Path) -> None:
    """`shell.json` (the planes and what was found) and `shell.usda` (each plane's built cells as a mesh, one top-level
    prim per plane so a render can tell them apart) in the run folder."""
    (run_dir / SHELL_FILE).write_text(json.dumps({"frame": "run (+z up, metres)", "cell_m": CELL_M,
                                                  "planes": [p.to_json() for p in planes], "found": info}) + "\n")
    write_usd(planes, run_dir / SHELL_USD)


def read(run_dir: Path) -> list[Plane]:
    return [Plane.from_json(p) for p in json.loads((run_dir / SHELL_FILE).read_text())["planes"]]


def write_usd(planes: list[Plane], path: Path) -> None:
    """The planes' built cells as quads, each plane a mesh under its own top-level Xform; a camera, which the depth
    renderer needs to find, though every render poses its own."""
    from pxr import UsdGeom

    from aomma.usd.assets import new_stage

    path.unlink(missing_ok=True)
    stage = new_stage(path)
    define_planes(stage, planes)
    UsdGeom.Camera.Define(stage, "/Camera")
    stage.GetRootLayer().Save()


def define_planes(stage, planes: list[Plane]) -> None:
    """Each plane's built cells as quads in `stage`, a mesh under its own top-level Xform (`floor_1`, `wall_2`, ...)."""
    from pxr import Gf, UsdGeom

    names: dict[str, int] = {}
    for plane in planes:
        names[plane.kind] = names.get(plane.kind, 0) + 1
        name = f"{plane.kind}_{names[plane.kind]}"
        UsdGeom.Xform.Define(stage, f"/{name}")
        rows, cols = np.nonzero(plane.mask)
        corners = []
        for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
            corners.append(plane.origin + ((rows + da) * CELL_M)[:, None] * plane.u
                           + ((cols + db) * CELL_M)[:, None] * plane.v)
        points = np.stack(corners, 1).reshape(-1, 3)
        # Wound so the quad's face points along the plane's normal, into the room.
        order = [0, 1, 2, 3] if np.cross(plane.u, plane.v) @ plane.normal > 0 else [0, 3, 2, 1]
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}/Geom")
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
        mesh.CreateFaceVertexCountsAttr([4] * len(rows))
        mesh.CreateFaceVertexIndicesAttr([4 * i + j for i in range(len(rows)) for j in order])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
