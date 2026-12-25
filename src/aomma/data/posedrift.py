"""`aomma pose-drift`: how far ARKit's own camera poses disagree with each other across a recording, measured with the
laser's depth, to decide whether refining poses could matter.

A run is built in one frame per room, so one rigid error of the whole track costs nothing; what costs is the track
disagreeing with itself (drift, a jump after relocalising). ARKitScenes ships ARKit's on-device poses
(`lowres_wide.traj`) and, per high-resolution frame, the laser scan rendered at a pose Apple refined against the laser
(`highres_depth`); the refined poses themselves are not shipped. So each frame's laser depth is placed by ARKit's pose,
and the frame is aligned (point-to-plane ICP) to the laser depth of the frames taken more than `GAP_S` apart from it,
placed the same way. Were ARKit's poses right, every frame's laser surface would already lie on the others'; how far
the frame must move is its pose's disagreement with the rest of the track. Reported as the lateral error at the
frame's median depth: how far the alignment moves the point the camera looks at there, which is what a pose error
does to a surface built from that frame.

The rest of the track is itself placed by ARKit's poses, so this measures disagreement with a consensus, a lower bound
on each pose's error against the laser; an error shared by the whole track is not seen, as it should not be.
Frames close in time are left out of the consensus: they share the frame's drift and would hide it.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Frames closer than this in time share most of a frame's drift (ARKit drifts slowly between relocalisations): 3 s
# is about a metre of walking, past which a frame sees the room from elsewhere.
GAP_S = 3.0
# Every n-th pixel of the 1920x1440 laser depth: 160x120 points a frame, enough to fit six numbers.
PIXEL_STEP = 12
# ICP's pairing distances, coarse to fine: past 10 cm a pair is a different surface; at 3 cm the fit has settled.
REACHES_M = (0.10, 0.05, 0.03)
ITERATIONS = 10
# Neighbours for a point's normal, within its own frame's grid of points.
NORMAL_NEIGHBOURS = 8
# Fewer paired points than this and ICP stops (a frame looking at one wall).
MIN_PAIRS = 500
# A frame whose points mostly find no other frame's surface within the last reach saw what the rest of the track did
# not, and its fit is not trusted: on 44358471 a frame pairing 2,700 of its 19,000 points moved 16 cm, its neighbours
# under 3 cm.
MIN_PAIRED_SHARE = 0.5


@dataclass
class FrameDrift:
    name: str
    time_s: float
    median_depth_m: float
    lateral_cm: float  # how far the alignment moves the point at the median depth on the optical axis
    shift_cm: float  # the camera centre's move
    turn_deg: float
    pairs: int


def camera_points(depth: np.ndarray, k: np.ndarray, step: int = PIXEL_STEP) -> np.ndarray:
    """Depth (metres, 0 where none) as points in the camera's frame (x right, y up, looking down -z)."""
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    d = depth[v, u]
    keep = d > 0
    u, v, d = u[keep], v[keep], d[keep]
    return np.stack([(u - k[0, 2]) / k[0, 0] * d, -(v - k[1, 2]) / k[1, 1] * d, -d], axis=1)


def normals(points: np.ndarray, neighbours: int = NORMAL_NEIGHBOURS) -> np.ndarray:
    """Each point's surface normal, from its nearest neighbours (direction unsigned)."""
    _, index = cKDTree(points).query(points, neighbours)
    near = points[index] - points[index].mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(np.einsum("nki,nkj->nij", near, near))
    return vt[:, 2, :]


def _rotation(omega: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(omega)
    if angle < 1e-12:
        return np.eye(3)
    a = omega / angle
    skew = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def align(source: np.ndarray, target: np.ndarray, target_normals: np.ndarray,
          tree: cKDTree | None = None) -> tuple[np.ndarray, int]:
    """The rigid move (4x4, world frame) laying `source` on `target` by point-to-plane ICP, and how many pairs the last
    step used; identity with 0 pairs if too few pair."""
    tree = tree or cKDTree(target)
    move, pairs = np.eye(4), 0
    for reach in REACHES_M:
        for _ in range(ITERATIONS):
            moved = source @ move[:3, :3].T + move[:3, 3]
            distance, index = tree.query(moved, distance_upper_bound=reach)
            near = np.isfinite(distance)
            pairs = int(near.sum())
            if pairs < MIN_PAIRS:
                return np.eye(4), pairs
            p, q, n = moved[near], target[index[near]], target_normals[index[near]]
            a = np.hstack([np.cross(p, n), n])
            b = np.einsum("ij,ij->i", q - p, n)
            x = np.linalg.lstsq(a, b, rcond=None)[0]
            step = np.eye(4)
            step[:3, :3], step[:3, 3] = _rotation(x[:3]), x[3:]
            move = step @ move
            if np.linalg.norm(x) < 1e-5:
                break
    return move, pairs


def drift(frames: list[tuple[str, float, np.ndarray, np.ndarray]], gap_s: float = GAP_S) -> list[FrameDrift]:
    """Each frame's disagreement with the frames more than `gap_s` from it. A frame is (name, time in seconds,
    camera-frame points, camera-to-world 4x4)."""
    world, frame_normals = [], []
    for _, _, points, pose in frames:
        placed = points @ pose[:3, :3].T + pose[:3, 3]
        world.append(placed)
        frame_normals.append(normals(placed))
    times = np.array([t for _, t, _, _ in frames])
    found = []
    for i, (name, time_s, points, pose) in enumerate(frames):
        others = [j for j in range(len(frames)) if abs(times[j] - time_s) > gap_s]
        if not others or len(points) < MIN_PAIRS:
            continue
        target = np.concatenate([world[j] for j in others])
        move, pairs = align(world[i], target, np.concatenate([frame_normals[j] for j in others]))
        if pairs < max(MIN_PAIRS, MIN_PAIRED_SHARE * len(points)):
            continue
        depth = float(np.median(-points[:, 2]))
        looked_at = pose[:3, :3] @ np.array([0, 0, -depth]) + pose[:3, 3]
        lateral = np.linalg.norm(move[:3, :3] @ looked_at + move[:3, 3] - looked_at)
        centre = pose[:3, 3]
        turn = np.degrees(np.arccos(np.clip((np.trace(move[:3, :3]) - 1) / 2, -1, 1)))
        found.append(FrameDrift(name, float(time_s), round(depth, 3), round(100 * float(lateral), 2),
                                round(100 * float(np.linalg.norm(move[:3, :3] @ centre + move[:3, 3] - centre)), 2),
                                round(float(turn), 3), pairs))
    return found


def recording_drift(recording, every: int = 1) -> list[FrameDrift]:
    """`drift` over every `every`-th high-resolution frame of an ARKitScenes recording that has laser depth."""
    frames = []
    for view in recording.keyframes[::every] + [v for v in recording.shots if not v.info.get("lidar_only")]:
        depth = recording.laser_depth(view)
        if depth is not None:
            frames.append((view.name, view.info["timestamp"], camera_points(depth, view.k), view.depth_to_world))
    frames.sort(key=lambda f: f[1])
    return drift(frames)


def summary(found: list[FrameDrift]) -> dict:
    """A recording's frames in a few numbers: the median and 90th percentile lateral error, and the worst frame."""
    lateral = np.array([f.lateral_cm for f in found])
    if not len(lateral):
        return {"frames": 0}
    worst = max(found, key=lambda f: f.lateral_cm)
    return {"frames": len(found), "lateral_median_cm": round(float(np.median(lateral)), 2),
            "lateral_p90_cm": round(float(np.percentile(lateral, 90)), 2),
            "median_depth_m": round(float(np.median([f.median_depth_m for f in found])), 2),
            "worst": {"name": worst.name, "lateral_cm": worst.lateral_cm}}


def write(recording, into: Path, every: int = 1) -> dict:
    """Measure `recording` and write `<into>/<video>.json` (every frame and the summary); return the summary."""
    found = recording_drift(recording, every)
    into.mkdir(parents=True, exist_ok=True)
    result = {"video": recording.video_id, "gap_s": GAP_S, "pixel_step": PIXEL_STEP, **summary(found),
              "frames_found": [asdict(f) for f in found]}
    (into / f"{recording.video_id}.json").write_text(json.dumps(result, indent=1) + "\n")
    return {k: v for k, v in result.items() if k != "frames_found"}
