"""The shell check: how well a per-venue run's shell (`stages.fusedshell`) matches the room's, judged against the laser.

The end-to-end score judges the whole twin; this judges the shell alone, so the first stage of the 3D-first pipeline
can be built and improved before any object is. Two truths, neither ever an input:

- **The laser truth:** the shell method fitted to Apple's laser depth (`highres_depth`) from up to 120 of the video's
  frames, the references among them. It is fitted once per capture, with the method as it stood when the truth was
  frozen (`stages.fusedshell` at its defaults, its candidate switches off), and kept beside the video
  (`TRUTH_FILE`): fitted again at every check, a change to the shell method would change its own truth.
- **CA-1M's structure:** its wall, floor, ceiling and door frame boxes, the laser's floor and the boxes lying flat in
  the shell's plane, as the object key reads them (`references.oracles.truth_for`). It owes nothing to our method,
  but it is a box list, and boxes floors and ceilings in only some venues. Where CA-1M has no usable fit, none.

Beside them, the method fitted to the 6 references' own LiDAR, as the phone's sensor would see the room at its best;
the LiDAR reads about 2 cm short of the laser in every dev venue, so part of any near miss is the sensor
(`lab/20261209-multiview-shell/report.md`).

Per venue, over the references' laser grids (`endtoend.laser_grid`):
- coverage: of the pixels where the laser truth's shell lies within 5 cm of the laser, the share the shell draws
  within 5 cm;
- coverage of what was seen: the same over the pixels whose laser point lies within 5 cm of a cell the given frames'
  sure LiDAR measured (`objectkey.seen_points`). A shell is built only where measured, and the walk holds frames back
  near the references: on train 24.6 of the 34 points the shell missed were unseen (lab/20261221-shell-diagnosis);
- structure: of the pixels whose laser point lies on CA-1M's structure (within `objectkey.FLAT_M` of a structural box,
  the object key's own rule: the floor under a chair is the room's), the share the shell draws within 5 cm, by kind
  (wall, floor, ceiling, door frame, lying flat);
- false shell: of all valid laser pixels, the share where the shell stands over 5 cm in front of the laser;
- floor and ceiling: the shell's level minus the laser truth's, "missing" where the truth has one and the shell none;
- walls: each laser truth wall's signed offset to the nearest shell wall within 10 degrees and 0.5 m (+ where the
  truth's face stands in front of the shell's), NaN where none is.
ARKitScenes only: our scans have no laser.
"""

import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.scoring.endtoend import laser_grid, lidar_valid
from aomma.stages import fusedshell as S
from aomma.stages.fuse import frame_points, fuse

# A pixel is on a shell, or drawn right, within this of the laser: the score's own seen limit.
WITHIN_M = 0.05
# Truth from up to this many of the video's frames, evenly through it: enough to see every wall the walk saw.
LASER_FRAMES = 120
# A shell wall matches a truth wall within this angle and distance.
MATCH_DEG = 10.0
MATCH_M = 0.5
# The laser truth, once fitted, kept beside the video's other derived files.
TRUTH_FILE = "laser_shell.json"
# CA-1M's structural kinds as reported, and the order a pixel in several boxes takes its kind in: a door frame stands
# in its wall's box, and a floor box meets the walls' bottoms.
KINDS = ("door frame", "floor", "ceiling", "wall", "lying flat")


def _in_run(view) -> np.ndarray:
    return np.linalg.inv(VENUE_RUN_TO_SCAN) @ view.camera_to_world


@contextmanager
def _method_as_frozen():
    """The shell method as the laser truth was frozen with, whatever a round's arm or today's defaults set: today's rules,
    walls in their fitting band (`WALLS_FULL_HEIGHT` off, as it was when the truths were frozen), so a truth fitted
    later matches the ones already kept."""
    saved = S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT
    S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT = False, False
    try:
        yield
    finally:
        S.SIMPLEST_SHELL, S.WALLS_FULL_HEIGHT = saved


def truth_path(capture) -> Path:
    from aomma.data.arkitscenes import DERIVED

    return DERIVED / capture.video_id / TRUTH_FILE


def laser_truth(capture) -> tuple[list[S.Plane], dict]:
    """The laser truth's shell in the run's world: read where frozen, else fitted (`fit_laser_truth`) and frozen."""
    path = truth_path(capture)
    if path.is_file():
        saved = json.loads(path.read_text())
        return [S.Plane.from_json(p) for p in saved["planes"]], saved["found"]
    planes, found = fit_laser_truth(capture)
    from aomma.provenance import code_version

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "frame": "run (+z up, metres)", "cell_m": S.CELL_M, "planes": [p.to_json() for p in planes], "found": found,
        "method": "stages.fusedshell at its defaults, SIMPLEST_SHELL and WALLS_FULL_HEIGHT off",
        "laser_frames": LASER_FRAMES, "code": code_version(path.parent), "frozen": str(date.today())}) + "\n")
    return planes, found


def fit_laser_truth(capture) -> tuple[list[S.Plane], dict]:
    """The shell method fitted to Apple's laser depth from up to `LASER_FRAMES` frames, in the run's world."""
    wide = sorted((v for v in capture.shots + capture.keyframes if not v.info.get("lidar_only")),
                  key=lambda v: v.info["timestamp"])
    wide = [wide[i] for i in np.linspace(0, len(wide) - 1, min(LASER_FRAMES, len(wide))).round().astype(int)]
    parts = []
    for view in wide:
        laser = capture.laser_depth(view)
        if laser is None:
            continue
        grid, valid = laser_grid(laser)
        parts.append(frame_points(grid, valid & np.isfinite(grid) & (grid > 0), view.k, view.size, _in_run(view), 2))
    with _method_as_frozen():
        return S.build(fuse(parts))


def lidar_version(capture) -> tuple[list[S.Plane], dict]:
    """The shell method fitted to the reference views' own LiDAR, in the run's world."""
    parts = []
    for ref in (s for s in capture.shots if s.role == "reference"):
        depth, conf = capture.depth(ref)
        parts.append(frame_points(depth, lidar_valid(depth, conf), ref.k, ref.size, _in_run(ref)))
    return S.build(fuse(parts))


def laser_points(grid: np.ndarray, k: np.ndarray, size: tuple[int, int], pose: np.ndarray) -> np.ndarray:
    """Every pixel of a laser grid as a point in the run's world (rows, cols, 3), by the same camera `S.render` draws
    with (x right, y up, looking down -z; depth along the camera's axis)."""
    rows, cols = grid.shape
    k = k.astype(float).copy()
    k[0] *= cols / size[0]
    k[1] *= rows / size[1]
    vv, uu = np.mgrid[0:rows, 0:cols]
    camera = np.stack([(uu + 0.5 - k[0, 2]) / k[0, 0] * grid, -(vv + 0.5 - k[1, 2]) / k[1, 1] * grid, -grid], -1)
    return camera @ pose[:3, :3].T + pose[:3, 3]


def structure_kind(points: np.ndarray, structure: list[dict]) -> np.ndarray:
    """Each point's structural kind (an index into `KINDS`), -1 where it lies off the structure: farther than
    `objectkey.FLAT_M` outside every structural box, as the object key judges it (`objectkey.off_structure`). An
    object's box does not take a point from the structure: the laser sees the floor under a table inside the table's
    box (on 42445784, every floor pixel one reference sees)."""
    from aomma.scoring.objectkey import FLAT_M

    kind = np.full(len(points), -1)
    for n, name in enumerate(KINDS):
        for box in structure:
            label = box["label"].lower().replace(" ", "").replace("_", "")
            known = {"doorframe": "door frame", "floor": "floor", "ceiling": "ceiling", "wall": "wall"}
            if known.get(label, "lying flat") != name:
                continue
            local = (points - box["centre"]) @ box["axes"].T
            kind[(kind < 0) & (np.abs(local) <= box["half"] + FLAT_M).all(1)] = n
    return kind


def judge(planes: list[S.Plane], truth: list[S.Plane], capture, seen: cKDTree | None = None,
          ca1m=None) -> dict:
    """Coverage of the laser truth's shell, of what of it was seen (where `seen`, the given frames' cells, is given)
    and of CA-1M's structure (where `ca1m`, `references.oracles.Truth`, is given), and false shell, over the
    references' laser grids."""
    covered = on_shell = false = valid_pixels = seen_on = seen_covered = 0
    by_kind = {k: [0, 0] for k in KINDS}
    for ref in (s for s in capture.shots if s.role == "reference"):
        laser = capture.laser_depth(ref)
        if laser is None:
            continue
        grid, valid = laser_grid(laser)
        valid = valid & np.isfinite(grid) & (grid > 0)
        pose = _in_run(ref)
        truth_depth = S.render(truth, pose, ref.k, ref.size, grid.shape)
        drawn = S.render(planes, pose, ref.k, ref.size, grid.shape)
        on = valid & (np.abs(truth_depth - grid) <= WITHIN_M)
        right = valid & (np.abs(drawn - grid) <= WITHIN_M)
        on_shell += on.sum()
        covered += (on & right).sum()
        valid_pixels += valid.sum()
        false += (valid & (drawn < grid - WITHIN_M)).sum()
        if seen is None and ca1m is None:
            continue
        points = laser_points(np.where(valid, grid, 0.0), ref.k, ref.size, pose)
        if seen is not None:
            near, _ = seen.query(points[on], distance_upper_bound=WITHIN_M)
            was_seen = np.isfinite(near)
            seen_on += was_seen.sum()
            seen_covered += (was_seen & right[on]).sum()
        if ca1m is not None:
            kind = structure_kind(points[valid], ca1m.structure)
            for n, name in enumerate(KINDS):
                mine = kind == n
                by_kind[name][0] += int(mine.sum())
                by_kind[name][1] += int((mine & right[valid]).sum())
    out = {"coverage": float(covered / max(on_shell, 1)), "false_shell": float(false / max(valid_pixels, 1)),
           "truth_shell_pixels": int(on_shell)}
    if seen is not None:
        out |= {"coverage_seen": float(seen_covered / max(seen_on, 1)), "seen_shell_pixels": int(seen_on)}
    if ca1m is not None:
        pixels = sum(v[0] for v in by_kind.values())
        out |= {"structure_drawn": float(sum(v[1] for v in by_kind.values()) / max(pixels, 1)),
                "structure_pixels": int(pixels),
                "structure": {k: {"pixels": v[0], "drawn": v[1]} for k, v in by_kind.items() if v[0]}}
    return out


def match_walls(planes: list[S.Plane], truth: list[S.Plane]) -> list[float]:
    """Each truth wall's signed offset (metres) to its nearest matching shell wall, NaN where none matches."""
    out = []
    shell_walls = [p for p in planes if p.kind == "wall"]
    for wall in (p for p in truth if p.kind == "wall"):
        cells = np.argwhere(wall.mask)
        centre = (wall.origin + (cells[:, 0].mean() + 0.5) * S.CELL_M * wall.u
                  + (cells[:, 1].mean() + 0.5) * S.CELL_M * wall.v)
        best = np.nan
        for other in shell_walls:
            if other.normal @ wall.normal < np.cos(np.radians(MATCH_DEG)):
                continue
            gap = (centre - other.origin) @ other.normal
            if abs(gap) < MATCH_M and (np.isnan(best) or abs(gap) < abs(best)):
                best = float(gap)
        out.append(best)
    return out


def level_error(found: dict, truth: dict, kind: str) -> float | str | None:
    """The shell's floor (ceiling) level minus the truth's; "missing" where only the truth has one; None where the
    truth has none."""
    if not truth[kind].get("found") or truth[kind].get("refused"):
        return None
    if not found.get(kind, {}).get("found") or found[kind].get("refused"):
        return "missing"
    return found[kind]["level"] - truth[kind]["level"]


def check(run_dir: Path) -> dict:
    """The run's shell against the laser truth, with the LiDAR's version judged the same way beside it."""
    from aomma.data.views import run_scan

    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        raise SystemExit(f"{run_dir}: the shell check needs a laser; {capture.name} has none")
    from aomma.references.oracles import truth_for
    from aomma.scoring.objectkey import seen_points

    planes = S.read(run_dir)
    found = json.loads((run_dir / S.SHELL_FILE).read_text())["found"]
    truth, truth_found = laser_truth(capture)
    with _method_as_frozen():
        lidar, lidar_found = lidar_version(capture)
    seen = cKDTree(seen_points(run_dir))
    ca1m = truth_for(run_dir)
    row = {"run": run_dir.name, "venue": capture.video_id, "truth_walls": sum(p.kind == "wall" for p in truth)}
    for name, (arm, arm_found) in {"shell": (planes, found), "lidar_version": (lidar, lidar_found)}.items():
        offsets = match_walls(arm, truth)
        matched = [o for o in offsets if not np.isnan(o)]
        row[name] = judge(arm, truth, capture, seen, ca1m) | {
            "floor_error_m": level_error(arm_found, truth_found, "floor"),
            "ceiling_error_m": level_error(arm_found, truth_found, "ceiling"),
            "walls_matched": len(matched), "wall_offset_median_m": float(np.median(matched)) if matched else None}
    return row
