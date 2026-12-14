"""The shell check: how well a per-venue run's shell (`stages.fusedshell`) matches the room's, judged against the laser.

The end-to-end score judges the whole twin; this judges the shell alone, so the first stage of the 3D-first pipeline
can be built and improved before any object is. The truth is the same shell method fitted to Apple's laser depth
(`highres_depth`) from up to 120 of the video's frames, the references among them: truth is never an input. Beside
it, the method fitted to the 6 references' own LiDAR, as the phone's sensor would see the room at its best; the LiDAR
reads about 2 cm short of the laser in every dev venue, so part of any near miss is the sensor
(`lab/20261209-multiview-shell/report.md`).

Per venue, over the references' laser grids (`endtoend.laser_grid`):
- coverage: of the pixels where the laser truth's shell lies within 5 cm of the laser, the share the shell draws
  within 5 cm;
- false shell: of all valid laser pixels, the share where the shell stands over 5 cm in front of the laser;
- floor and ceiling: the shell's level minus the truth's, "missing" where the truth has one and the shell none;
- walls: each truth wall's signed offset to the nearest shell wall within 10 degrees and 0.5 m (+ where the truth's
  face stands in front of the shell's), NaN where none is.
ARKitScenes only: our scans have no laser.
"""

import json
from pathlib import Path

import numpy as np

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


def _in_run(view) -> np.ndarray:
    return np.linalg.inv(VENUE_RUN_TO_SCAN) @ view.camera_to_world


def laser_truth(capture) -> tuple[list[S.Plane], dict]:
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
    return S.build(fuse(parts))


def lidar_version(capture) -> tuple[list[S.Plane], dict]:
    """The shell method fitted to the reference views' own LiDAR, in the run's world."""
    parts = []
    for ref in (s for s in capture.shots if s.role == "reference"):
        depth, conf = capture.depth(ref)
        parts.append(frame_points(depth, lidar_valid(depth, conf), ref.k, ref.size, _in_run(ref)))
    return S.build(fuse(parts))


def judge(planes: list[S.Plane], truth: list[S.Plane], capture) -> dict:
    """Coverage of the truth's shell and false shell over the references' laser grids."""
    covered = on_shell = false = valid_pixels = 0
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
        on_shell += on.sum()
        covered += (on & (np.abs(drawn - grid) <= WITHIN_M)).sum()
        valid_pixels += valid.sum()
        false += (valid & (drawn < grid - WITHIN_M)).sum()
    return {"coverage": float(covered / max(on_shell, 1)), "false_shell": float(false / max(valid_pixels, 1)),
            "truth_shell_pixels": int(on_shell)}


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
    planes = S.read(run_dir)
    found = json.loads((run_dir / S.SHELL_FILE).read_text())["found"]
    truth, truth_found = laser_truth(capture)
    lidar, lidar_found = lidar_version(capture)
    row = {"run": run_dir.name, "venue": capture.video_id, "truth_walls": sum(p.kind == "wall" for p in truth)}
    for name, (arm, arm_found) in {"shell": (planes, found), "lidar_version": (lidar, lidar_found)}.items():
        offsets = match_walls(arm, truth)
        matched = [o for o in offsets if not np.isnan(o)]
        row[name] = judge(arm, truth, capture) | {
            "floor_error_m": level_error(arm_found, truth_found, "floor"),
            "ceiling_error_m": level_error(arm_found, truth_found, "ceiling"),
            "walls_matched": len(matched), "wall_offset_median_m": float(np.median(matched)) if matched else None}
    return row
