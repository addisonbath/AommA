"""Each instance's shape: an upright box fitted to its own fused cells, stood on what is measured under it.

The first end-to-end twin is the shell and one box per instance (generated models come later), so a box has to say
where a thing is, how big, and which way it faces, from the cells the given frames measured (`stages.fuse`). Many
frames see a thing from several sides, so its box is fitted to its own cells in 3D with no size guessed: the one-photo
pipeline padded a box's unseen depth out to the VLM's estimate (`stages.proxy`), which this does not need.

- **Heading:** a box-shaped thing's upright faces agree on a direction (`square.squareness`, on the cells' normals);
  a thing whose faces do not agree (a round table, a heap of clutter) takes the heading of its smallest footprint, as
  `stages.proxy` fits one.
- **Extent:** its cells' 2nd and 98th percentiles along the box's axes and up: a few cells scatter off any surface.
- **Standing:** the instance stage leaves out cells just over the floor, and a thing's underside is seldom seen, so
  its bottom is put on the highest level measured under it (the floor, or another thing's top) when that lies within
  `support.MAX_NUDGE_M` below; further, one of the two is badly placed, and moving it would hide that.
- **Against a wall:** a thing's back against a wall is not seen; a box whose side stands within `BACK_TO_WALL_M` of a
  wall's face, square to it, is turned onto the wall and its back put on the face.

The box is fitted here, in the gravity frame, never by a library's 3D oriented-box routine: Open3D 0.20.0's, run on
a perfectly upright 2 x 1 x 0.5 m box, returned it tilted 2.8 degrees, 18% too tall, its x axis pointing down. With
up known, an upright box is a heading, a rectangle in plan and a height range, each with axes named in this code.

Those four steps make the fit. By default each box is instead the rebuild's simplest version (`SIMPLEST_BOX`): the
smallest box on the room's grid, with its extent cut at the percentiles (`BOX_CUT`), the one step that earned its place.
Each other step, and the sides less the measured scatter, can be added back to it alone (`BOX_*`), so that each is
judged on what it adds.

Frames are the run's +z-up world, metres. Every instance is boxed, whatever it was called: which go into the twin
(not those the meaning stage called part of the room) is the twin's choice.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from aomma.stages import fusedshell as S
from aomma.stages.proxy import min_area_yaw
from aomma.stages.square import SQUARE_SHARE, fold_deg, squareness
from aomma.stages.support import MAX_NUDGE_M

SHAPE_FILE = "shape.json"

# The share of cells cut off each end of the box's extent, along each axis: a few cells scatter off any surface.
CUT = (2, 98)
# An up-facing cell's normal lies within this of straight up: the floor's own limit (`fusedshell.FACING_DEG`).
LEVEL_DEG = 20.0
# A level under a thing is this many up-facing cells within `LEVEL_BAND_M` of each other: 0.004 m2 at 2 cm, more
# than the strays a frame's edge leaves.
LEVEL_CELLS = 10
LEVEL_BAND_M = 0.02
# A box's side is put against a wall's face when it stands this near it, in front or behind: the built-in limit of the
# one-photo pipeline (`square.BACK_TO_WALL_M`), where the kitchen's base cabinets stood up to 12 cm off.
BACK_TO_WALL_M = 0.15
# A box is turned onto a wall it backs onto when its side is this near square to it already.
WALL_WITHIN_DEG = 10.0

# Whether each box is the rebuild's simplest version: the smallest box on the room's grid, its heading the walls', its
# extent its cells' least to greatest, neither backed to a wall nor stood (`simplest`). A stage is kept only when it
# beats its simplest version, and on true instances the fit above (heading from faces, percentile cut, backing,
# standing) matched no more objects: dev 318 against 324 at IoU 0.25, p 0.67 (lab/20261220-box-bench). It was 2.4 cm
# better on seen depth, which the next candidates must win back on this base. Off, the fit above is built.
SIMPLEST_BOX = True

# Steps that may be added to the simplest version, each alone first, each kept only when it earns its place on the
# end measures: more objects matched, or better seen depth with no fewer matched. Each was a step of the fit above, or
# is a candidate of its own. They act only with `SIMPLEST_BOX` on.
# The heading from the cells' upright faces where they agree (`square.SQUARE_SHARE`), else the room's grid.
BOX_FACES = False
# The extent cut at the cells' `CUT` percentiles in place of their least and greatest. On, the one step kept: on the
# control's own instances, whose cells may hold a neighbour's strays, it matched 23 more objects on dev (p 0.016),
# halved merges a matched object (0.96 to 0.45) and was 6.3 cm better on seen depth, level with true boxes
# (lab/20261220-box-kept). With the scatter step as well it matched 40 fewer (the same round).
BOX_CUT = True
# The four plan sides and the top moved in by the run's own measured scatter (`scatter`); the bottom kept, since the
# instance stage leaves out cells just over the floor and the lowest cell is seldom past a thing's true bottom. Off: on
# the control's own instances it matched 22 fewer objects over 21 venues (p 0.011) for 0.8 cm (lab/20261220-box-kept).
BOX_LESS_SCATTER = False
# Its side put on a measured wall's face when it stands within `BACK_TO_WALL_M` of it (`back_to_wall`): a box may grow
# to a measured surface it was not seen to touch. Off: on true instances it moved 467 of 853 boxes, changed seen depth
# by under 0.1 cm and raised merges (lab/20261220-175315-box-steps).
BOX_BACK = False
# Its bottom put on the measured level under it (`stand`), the same rule. Off: it moved 386 boxes and changed seen
# depth by under 0.1 cm (the same round).
BOX_STAND = False

# The cells this near a plane's face are read for the scatter: past the LiDAR's 1-1.5 cm, short of most things' depth.
NEAR_FACE_M = 0.06
# One standard deviation of a normal spread, as the percentile below its median.
ONE_SIGMA_PCT = 15.87


@dataclass
class Box:
    """An instance's box: `size` along its own x, y, z; `translate` its bottom centre; `yaw_deg` its x axis's turn
    from the world's x about +z (as `proxy.Proxy`). `heading` says what set the turn (faces, footprint or wall),
    `stood` what its bottom was put on (floor, level or own), `moved_m` how far (+ up), `backed_m` how far its back was
    moved to meet a wall (+ grown)."""

    instance: int
    cells: int
    size: list[float]
    translate: list[float]
    yaw_deg: float
    heading: str
    square: float
    stood: str = "own"
    moved_m: float = 0.0
    backed_m: float = 0.0

    def corners(self) -> np.ndarray:
        """Its footprint's four corners in plan (world x, y), counter-clockwise."""
        return footprint(self.translate[:2], self.size[:2], self.yaw_deg)


@dataclass
class Shapes:
    """Every instance's box; `scatter_m` is the run's measured scatter where a step used it (`scatter`)."""

    frame: str
    boxes: list[Box] = field(default_factory=list)
    scatter_m: float | None = None

    def write(self, run_dir: Path) -> None:
        (run_dir / SHAPE_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "Shapes":
        data = json.loads((run_dir / SHAPE_FILE).read_text())
        return cls(data["frame"], [Box(**b) for b in data["boxes"]], data.get("scatter_m"))


def axes(yaw_deg: float) -> np.ndarray:
    """The box's x and y axes in plan, as rows."""
    yaw = np.radians(yaw_deg)
    return np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])


def footprint(centre, size, yaw_deg: float) -> np.ndarray:
    hx, hy = size[0] / 2, size[1] / 2
    return np.array([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]) @ axes(yaw_deg) + np.asarray(centre)


def extent(points: np.ndarray, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Centre and size in plan at heading `yaw_deg`, and bottom and top, from `points`' percentiles."""
    ax = axes(yaw_deg)
    lo, hi = np.percentile(points[:, :2] @ ax.T, CUT, axis=0)
    bottom, top = np.percentile(points[:, 2], CUT)
    return (lo + hi) / 2 @ ax, hi - lo, float(bottom), float(top)


def bounds(points: np.ndarray, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Centre and size in plan at heading `yaw_deg`, and bottom and top, from `points`' least and greatest."""
    ax = axes(yaw_deg)
    plan = points[:, :2] @ ax.T
    lo, hi = plan.min(0), plan.max(0)
    return (lo + hi) / 2 @ ax, hi - lo, float(points[:, 2].min()), float(points[:, 2].max())


def less(measure, by_m: float):
    """`measure` (`extent` or `bounds`) with the four plan sides and the top moved in by `by_m`, never under 1 cm."""
    def measured(points: np.ndarray, yaw_deg: float):
        centre, size, bottom, top = measure(points, yaw_deg)
        return centre, np.maximum(size - 2 * by_m, 0.01), bottom, max(top - by_m, bottom + 0.01)
    return measured


def scatter(points: np.ndarray, planes: list[S.Plane]) -> float | None:
    """The run's cells' scatter about the shell's planes (m): read on the side behind each face, where no thing can
    stand, as the median signed distance less its `ONE_SIGMA_PCT` percentile, of the cells within `NEAR_FACE_M` of a
    face and inside its built mask. On the box bench's train runs it was 1.6-2.1 cm (lab/box_c2_train.py). None with
    no such cells."""
    found = []
    for plane in planes:
        d = (points - plane.origin) @ plane.normal
        a = np.floor((points - plane.origin) @ plane.u / S.CELL_M).astype(int)
        b = np.floor((points - plane.origin) @ plane.v / S.CELL_M).astype(int)
        ok = (np.abs(d) < NEAR_FACE_M) & (a >= 0) & (b >= 0) & (a < plane.mask.shape[0]) & (b < plane.mask.shape[1])
        ok[ok] = plane.mask[a[ok], b[ok]]
        found.append(d[ok])
    d = np.concatenate(found) if found else np.zeros(0)
    if not len(d):
        return None
    return float(np.median(d) - np.percentile(d, ONE_SIGMA_PCT))


def heading(points: np.ndarray, normals: np.ndarray) -> tuple[float, str, float]:
    """The box's heading (degrees), what set it, and how box-shaped the cells' upright faces are (0-1)."""
    turn, share = squareness(normals, np.ones(len(normals)))
    if share >= SQUARE_SHARE:
        return turn, "faces", share
    return float(np.degrees(min_area_yaw(points[:, :2])[3])), "footprint", share


def fit(instance: int, points: np.ndarray, normals: np.ndarray) -> Box:
    """An upright box fitted to one instance's cells, before it is stood or backed."""
    yaw, how, share = heading(points, normals)
    centre, size, bottom, top = extent(points, yaw)
    return Box(instance, len(points), [float(size[0]), float(size[1]), max(top - bottom, 0.01)],
               [float(centre[0]), float(centre[1]), bottom], float(yaw), how, round(share, 3))


def _within(points_xy: np.ndarray, box: Box) -> np.ndarray:
    local = (points_xy - np.asarray(box.translate[:2])) @ axes(box.yaw_deg).T
    return (np.abs(local) <= np.asarray(box.size[:2]) / 2).all(1)


def level_under(box: Box, points: np.ndarray, normals: np.ndarray, floor_z: float | None) -> float | None:
    """The highest level measured under the box's footprint within `MAX_NUDGE_M` below its bottom: a band of
    `LEVEL_CELLS` up-facing cells among `points` (others' cells, not its own), or the floor's level."""
    bottom = box.translate[2]
    found = [floor_z] if floor_z is not None and 0 <= bottom - floor_z <= MAX_NUDGE_M else []
    up = normals[:, 2] > np.cos(np.radians(LEVEL_DEG))
    z = points[:, 2]
    near = up & (z <= bottom) & (z >= bottom - MAX_NUDGE_M)
    heights = np.sort(z[near][_within(points[near][:, :2], box)])[::-1]
    for h in heights:
        if ((heights <= h) & (heights >= h - LEVEL_BAND_M)).sum() >= LEVEL_CELLS:
            found.append(float(np.median(heights[(heights <= h) & (heights >= h - LEVEL_BAND_M)])))
            break
    return max(found) if found else None


def stand(box: Box, points: np.ndarray, normals: np.ndarray, floor_z: float | None) -> Box:
    """The box with its bottom put on the level under it (`level_under`), its top kept."""
    level = level_under(box, points, normals, floor_z)
    if level is None:
        return box
    x, y, bottom = box.translate
    top = bottom + box.size[2]
    on_floor = floor_z is not None and abs(level - floor_z) < 1e-9
    return Box(**{**asdict(box), "translate": [x, y, level], "size": [*box.size[:2], top - level],
                  "stood": "floor" if on_floor else "level", "moved_m": round(level - bottom, 4)})


def wall_span(wall: S.Plane) -> tuple[float, float]:
    """A wall's built extent along its own `u`, from its origin."""
    rows = np.nonzero(wall.mask.any(1))[0]
    return float(rows.min() * S.CELL_M), float((rows.max() + 1) * S.CELL_M)


def back_to_wall(box: Box, points: np.ndarray, walls: list[S.Plane], measure=extent) -> Box:
    """The box turned onto the wall whose face one of its sides stands within `BACK_TO_WALL_M` of, square to it
    within `WALL_WITHIN_DEG`, and refitted at that heading by `measure` (`extent`, or the simplest version's), its side
    then put on the face; the nearest such wall."""
    best = None
    for wall in walls:
        n = wall.normal[:2] / np.linalg.norm(wall.normal[:2])
        turn = fold_deg(float(np.degrees(np.arctan2(n[1], n[0]))) - box.yaw_deg)
        if abs(turn) > WALL_WITHIN_DEG:
            continue
        lo, hi = wall_span(wall)
        along = (np.asarray(box.translate[:2]) - wall.origin[:2]) @ wall.u[:2]
        if not lo <= along <= hi:
            continue
        # How far the box's back (its side nearest the wall) stands in front of the face (- behind it).
        gap = float(((box.corners() - wall.origin[:2]) @ n).min())
        if abs(gap) <= BACK_TO_WALL_M and (best is None or abs(gap) < abs(best[0])):
            best = (gap, turn, n)
    if best is None:
        return box
    _, turn, n = best
    yaw = box.yaw_deg + turn
    centre, size, _, _ = measure(points, yaw)
    turned = Box(**{**asdict(box), "translate": [float(centre[0]), float(centre[1]), box.translate[2]],
                    "size": [float(size[0]), float(size[1]), box.size[2]], "yaw_deg": float(yaw), "heading": "wall"})
    # The wall nearest after the turn: its face is where the back goes.
    wall = min((w for w in walls if abs(w.normal[:2] @ n) > np.cos(np.radians(1))),
               key=lambda w: abs(((turned.corners() - w.origin[:2]) @ n).min()))
    gap = float(((turned.corners() - wall.origin[:2]) @ n).min())
    ax = axes(yaw)
    side = int(np.argmax(np.abs(ax @ n)))
    grown = np.asarray(turned.size[:2], float)
    grown[side] += gap
    centre = np.asarray(turned.translate[:2]) - n * gap / 2
    return Box(**{**asdict(turned), "translate": [float(centre[0]), float(centre[1]), turned.translate[2]],
                  "size": [float(grown[0]), float(grown[1]), turned.size[2]], "backed_m": round(gap, 4)})


def room_grid(walls: list[S.Plane]) -> float:
    """The room's grid as a heading in [0, 90) degrees: its walls' directions folded onto a quarter turn and averaged
    round that circle, each weighted by its built area; 0 with no wall."""
    if not walls:
        return 0.0
    turns = np.radians([4 * (np.degrees(np.arctan2(w.normal[1], w.normal[0])) % 90) for w in walls])
    weights = np.array([max(1, int(w.mask.sum())) for w in walls], float)
    return float(np.degrees(np.arctan2(weights @ np.sin(turns), weights @ np.cos(turns))) / 4) % 90


def simplest(instance: int, points: np.ndarray, yaw_deg: float, measure=bounds, how: str = "grid",
             square: float = 0.0) -> Box:
    """The smallest box at heading `yaw_deg` holding every one of `points`; with another `measure`, its extent."""
    centre, size, bottom, top = measure(points, yaw_deg)
    return Box(instance, len(points), [float(size[0]), float(size[1]), max(top - bottom, 0.01)],
               [float(centre[0]), float(centre[1]), bottom], float(yaw_deg), how, square)


def stepped(instance: int, points: np.ndarray, normals: np.ndarray, grid: float, measure,
            walls: list[S.Plane]) -> Box:
    """The simplest version with the steps switched on before standing: its heading (`BOX_FACES`), its extent by
    `measure` (`BOX_CUT`, `BOX_LESS_SCATTER`), then backed onto a wall (`BOX_BACK`)."""
    yaw, how, square = grid, "grid", 0.0
    if BOX_FACES:
        turn, share = squareness(normals, np.ones(len(normals)))
        if share >= SQUARE_SHARE:
            yaw, how, square = turn, "faces", round(share, 3)
    box = simplest(instance, points, yaw, measure, how, square)
    return back_to_wall(box, points, walls, measure) if BOX_BACK else box


def build(points: np.ndarray, normals: np.ndarray, cell_label: np.ndarray, planes: list[S.Plane]) -> Shapes:
    """Every instance's box from the run's fused cells (`points`, `normals`), each cell's instance (`cell_label`, as
    `instances.CELLS_FILE` holds them) and the shell's `planes`."""
    floor = next((p for p in planes if p.kind == "floor"), None)
    floor_z = float(floor.origin[2]) if floor is not None else None
    walls = [p for p in planes if p.kind == "wall"]
    grid = room_grid(walls)
    shapes = Shapes("run (+z up, metres)")
    measure = extent if BOX_CUT else bounds
    if SIMPLEST_BOX and BOX_LESS_SCATTER:
        shapes.scatter_m = scatter(points, planes)
        if shapes.scatter_m is not None:
            measure = less(measure, shapes.scatter_m)
    for n in range(int(cell_label.max()) + 1 if len(cell_label) else 0):
        mine = cell_label == n
        if not mine.any():
            continue
        if SIMPLEST_BOX:
            box = stepped(n, points[mine], normals[mine], grid, measure, walls)
            if BOX_STAND:
                box = stand(box, points[~mine], normals[~mine], floor_z)
            shapes.boxes.append(box)
            continue
        box = fit(n, points[mine], normals[mine])
        box = back_to_wall(box, points[mine], walls)
        box = stand(box, points[~mine], normals[~mine], floor_z)
        shapes.boxes.append(box)
    return shapes
