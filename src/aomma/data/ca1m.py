"""CA-1M's object boxes for our ARKitScenes venues: a fuller answer key for the object measure.

ARKitScenes annotates 17 kinds of furniture, about 6 seen objects a room on our dev venues, so a twin that misses a
lamp, a side table or a bin is never marked down for it. CA-1M (Apple, "Cubify Anything", arXiv 2412.04458) annotated
the same captures again, exhaustively and without classes, on the venue's laser scan: about 125 boxes a capture. It
covers 16 of our 18 dev videos and 8 of our 10 train videos.

What is kept of each capture, from Apple's archive (about 350 MB at full frame rate, read once as a stream and not
stored): the world set of boxes (`world.gt/instances.json`, in the laser scanner's frame; it includes structural
boxes, wall, floor, ceiling and door_frame) and each frame's registered camera pose in that frame (`gt/RT.json`).
Images and depth are dropped. The data are CC BY-NC-ND 4.0: used here to score, never redistributed or published.

The laser frame is put in the run's world (ARKitScenes' own +z-up world, the one its annotations and trajectory use)
from the camera centres alone: the same frames' centres in both frames, by a rigid least-squares fit. A centre does
not depend on either side's camera axes, so the fit needs no convention; how well the rotations then agree, up to one
fixed turn between the two camera conventions, checks it.

Dev and train venues are fetched anywhere. Of the held-out venues only val's, and only on the machine that holds
held-out data (`data.arkitscenes.may_fetch`), to confirm on val (the user, 11 December); test and the reserve are
refused by name before anything is downloaded. Nothing here prints a held-out video's id.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

DATA = Path("datasets/ca1m/data")
BASE_URL = "https://ml-site.cdn-apple.com/datasets/ca1m"
LIST_URL = "https://raw.githubusercontent.com/apple/ml-cubifyanything/main/data/{split}.txt"
LICENCE = "CC BY-NC-ND 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-nc-nd/4.0/"
SPLITS = ("train", "val")
# Boxes CA-1M labels as part of the room itself: kept in the file, left out of the objects. These are the four labels
# its README names, compared with case, spaces and underscores removed (`is_structural`): its boxes spell one label
# several ways ("door frame" 27, "door_frame" 25 and "doorframe" 5 boxes on our train and dev captures), and every
# spelling is the room's.
STRUCTURAL = frozenset({"wall", "floor", "ceiling", "doorframe"})
WORLD_FILE = "world_instances.json"
POSES_FILE = "poses.json"
MANIFEST_FILE = "manifest.json"
ALIGNMENT_FILE = "alignment.json"
# The laser's floor for a capture (`laser_floor`), fitted once and kept beside its boxes.
FLOOR_FILE = "laser_floor.json"
# Archive members kept: `<video>/<timestamp ns>.gt/rt...` (a frame's pose) and `<video>/world.gt/instances...`.
_MEMBER = re.compile(r"^(\d+)/(world|\d+)\.gt/(rt|instances)(\.\w+)?$", re.IGNORECASE)
# A centre-fit residual this large means the two trajectories do not describe the same motion: ARKit drifts a few
# centimetres over a capture and the registration is Apple's, so a correct fit sits well under it.
FIT_LIMIT_M = 0.10


@dataclass
class Manifest:
    """Where a capture's kept files came from."""

    video: str
    split: str
    url: str
    licence: str
    licence_url: str
    fetched: str
    archive_sha256: str
    archive_bytes: int
    frames: int
    boxes: int


@dataclass
class Alignment:
    """The laser frame in the run's world, and how well the frames' camera centres agree under it."""

    video: str
    laser_to_run: list[list[float]]  # 4x4, row-major
    frames: int  # frames whose centre was in both trajectories
    median_m: float  # centre residuals after the fit
    p90_m: float
    rotation_spread_deg: float  # median turn of each frame's camera-convention offset from their mean
    ok: bool = field(default=False)


def listed(split: str, path: Path) -> dict[str, str]:
    """Video id -> archive URL from CA-1M's published list for `split` (a local copy of `LIST_URL`)."""
    found = {}
    for line in path.read_text().splitlines():
        m = re.search(r"ca1m-\w+-(\d+)\.tar", line)
        if m:
            found[m.group(1)] = line.strip()
    return found


def read_archive(stream, video: str) -> tuple[list[dict], dict[str, list[list[float]]], str, int]:
    """The world boxes and the frames' poses from a CA-1M archive read as a stream, with the archive's SHA-256 and size.
    Every other member is skipped unread."""

    class Hashing:
        def __init__(self, raw):
            self.raw, self.hash, self.bytes = raw, hashlib.sha256(), 0

        def read(self, n: int = -1) -> bytes:
            chunk = self.raw.read(n)
            self.hash.update(chunk)
            self.bytes += len(chunk)
            return chunk

    hashing = Hashing(stream)
    world, poses = None, {}
    with tarfile.open(fileobj=hashing, mode="r|") as archive:
        for member in archive:
            m = _MEMBER.match(member.name)
            if not (m and member.isfile()) or m.group(1) != video:
                continue
            data = archive.extractfile(member).read()
            if m.group(2).lower() == "world" and m.group(3).lower() == "instances":
                world = json.loads(data)
            elif m.group(3).lower() == "rt":
                poses[m.group(2)] = np.array(json.loads(data), float).reshape(4, 4).tolist()
    while hashing.read(1 << 20):  # the rest of the stream, so the digest is the whole archive's
        pass
    if world is None:
        raise ValueError("no world.gt/instances in the archive")
    return world, poses, hashing.hash.hexdigest(), hashing.bytes


def fetch(video: str, lists: dict[str, Path], into: Path = DATA) -> Manifest:
    """Fetch one capture's world boxes and poses into `into/<video>/`; refused for a held-out video, and skipped if
    already there."""
    from aomma.data import arkitscenes as K

    if K.is_held_out(video):
        splits = K.load()
        visit = next((v for v, venue in splits.venues.items() if video in venue.videos), None)
        if not K.may_fetch(splits.role_of(visit) if visit else None):
            raise SystemExit("a held-out video this machine may not fetch: refused")
    out = into / video
    if (out / MANIFEST_FILE).is_file():
        return Manifest(**json.loads((out / MANIFEST_FILE).read_text()))
    split, url = next(((s, listed(s, p)[video]) for s, p in lists.items() if video in listed(s, p)), (None, None))
    if url is None:
        raise SystemExit("the video is not in CA-1M" if K.is_held_out(video) else f"{video} is not in CA-1M")
    process = subprocess.Popen(["curl", "-sfL", "--retry", "3", url], stdout=subprocess.PIPE)
    try:
        world, poses, digest, size = read_archive(process.stdout, video)
    finally:
        process.stdout.close()
        if process.wait() != 0:
            raise SystemExit("a held-out video's download failed" if K.is_held_out(video)
                             else f"{video}: download failed ({url})")
    out.mkdir(parents=True, exist_ok=True)
    (out / WORLD_FILE).write_text(json.dumps(world) + "\n")
    (out / POSES_FILE).write_text(json.dumps(poses) + "\n")
    manifest = Manifest(video, split, url, LICENCE, LICENCE_URL, str(date.today()), digest, size, len(poses), len(world))
    (out / MANIFEST_FILE).write_text(json.dumps(asdict(manifest), indent=1) + "\n")
    return manifest


def rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rotation and shift (4x4) that best put `source` points on `target` (Kabsch, no scale: both in metres)."""
    a, b = source - source.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ flip @ u.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, target.mean(0) - source.mean(0) @ rotation.T
    return out


def _turn_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


def align(video: str, laser_poses: dict[str, list], trajectory: Path) -> Alignment:
    """Fit the laser frame into the run's world from the frames' camera centres. `trajectory` is ARKitScenes'
    `lowres_wide.traj` for the video (seconds, axis-angle and shift of world-to-camera, in the run's world)."""
    rows = np.loadtxt(trajectory, ndmin=2)
    times = rows[:, 0]
    from scipy.spatial.transform import Rotation, Slerp

    to_camera = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
    centres = -np.einsum("nji,nj->ni", to_camera, rows[:, 4:7])  # -R^T t
    turns = Slerp(times, Rotation.from_matrix(np.transpose(to_camera, (0, 2, 1))))
    stamps = sorted(laser_poses, key=int)
    t = np.array([int(s) / 1e9 for s in stamps])
    inside = (t >= times[0]) & (t <= times[-1])
    if inside.sum() < 10:
        raise ValueError(f"only {int(inside.sum())} CA-1M frames fall within the ARKit trajectory")
    t = t[inside]
    laser = np.array([laser_poses[s] for s, keep in zip(stamps, inside) if keep])
    run = np.c_[[np.interp(t, times, centres[:, k]) for k in range(3)]].T
    transform = rigid_fit(laser[:, :3, 3], run)
    residual = np.linalg.norm(laser[:, :3, 3] @ transform[:3, :3].T + transform[:3, 3] - run, axis=1)
    # Each frame's offset between the two camera conventions; for a right fit it is one fixed turn.
    offsets = np.einsum("nji,njk->nik", transform[:3, :3] @ laser[:, :3, :3], turns(t).as_matrix())
    u, _, vt = np.linalg.svd(offsets.sum(0))
    mean = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    spread = float(np.median([_turn_deg(mean.T @ o) for o in offsets]))
    median = float(np.median(residual))
    return Alignment(video, transform.tolist(), int(inside.sum()), round(median, 4),
                     round(float(np.percentile(residual, 90)), 4), round(spread, 2), median < FIT_LIMIT_M)


def corners(box: dict) -> np.ndarray:
    """A CA-1M box's 8 corners in its own frame: position + R (columns the box's axes) times +-scale/2 (full sizes)."""
    signs = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    return (signs * np.asarray(box["scale"], float)) @ np.asarray(box["R"], float).reshape(3, 3).T \
        + np.asarray(box["position"], float)


def is_structural(category: str | None) -> bool:
    """Whether a CA-1M category names part of the room (`STRUCTURAL`), however it is spelled."""
    return _norm(category or "") in STRUCTURAL


def boxes_in_run(world: list[dict], laser_to_run: np.ndarray, structural: bool = False) -> list[dict]:
    """CA-1M's boxes in the run's world, as `judges.instancecheck.boxes` gives ARKitScenes' (label, centre, axes as
    rows, half sizes); the structural ones only if asked."""
    rotation, shift = laser_to_run[:3, :3], laser_to_run[:3, 3]
    found = []
    for box in world:
        if is_structural(box.get("category")) != structural:
            continue
        axes = (rotation @ np.asarray(box["R"], float).reshape(3, 3)).T
        found.append({"label": box.get("category", ""), "centre": rotation @ np.asarray(box["position"], float) + shift,
                      "axes": axes, "half": np.asarray(box["scale"], float) / 2, "id": box.get("id")})
    return found


def load(video: str, into: Path = DATA) -> tuple[list[dict], Alignment] | None:
    """A fetched and aligned capture's object boxes in the run's world and its alignment; None if not fetched."""
    out = into / video
    if not (out / ALIGNMENT_FILE).is_file():
        return None
    alignment = Alignment(**json.loads((out / ALIGNMENT_FILE).read_text()))
    world = json.loads((out / WORLD_FILE).read_text())
    return boxes_in_run(world, np.array(alignment.laser_to_run)), alignment


def structure(video: str, alignment: Alignment, capture=None, into: Path = DATA) -> list[dict]:
    """A fetched capture's structural boxes (wall, floor, ceiling, door frame) in the run's world. Given the capture,
    the laser's floor (`laser_floor`) is added beside them, so that what lies flat on the floor, or is measured only
    there, is the room's wherever the laser saw floor: CA-1M boxes the floor in only some captures, and in some only
    part of it (a runner past the end of its floor box)."""
    world = json.loads((into / video / WORLD_FILE).read_text())
    found = boxes_in_run(world, np.array(alignment.laser_to_run), structural=True)
    if capture is not None:
        floor = laser_floor(capture, into)
        if floor is not None:
            found.append(floor_box(floor))
    return found


def _norm(category: str) -> str:
    return category.lower().replace(" ", "").replace("_", "")


def laser_floor(capture, into: Path = DATA) -> dict | None:
    """The floor the shell method finds in Apple's laser depth (`judges.shellcheck.laser_truth`, the shell check's
    truth, never a run's), as its level and the plan extent of its built cells in the run's world; None where it finds
    no floor. Fitted once per capture and kept in `FLOOR_FILE` beside CA-1M's boxes: the laser, not the phone, so a
    run's sensor errors and its shell cannot move what the measure counts as floor."""
    path = into / capture.video_id / FLOOR_FILE
    if path.is_file():
        return json.loads(path.read_text())["floor"]
    from aomma.judges.shellcheck import LASER_FRAMES, laser_truth
    from aomma.stages.fusedshell import CELL_M

    planes, info = laser_truth(capture)
    plane = next((p for p in planes if p.kind == "floor"), None)
    floor = None
    if plane is not None and plane.mask.any():
        rows, cols = np.nonzero(plane.mask)
        cells = plane.origin + np.outer(rows + 0.5, plane.u * CELL_M) + np.outer(cols + 0.5, plane.v * CELL_M)
        low, high = cells[:, :2].min(0) - CELL_M / 2, cells[:, :2].max(0) + CELL_M / 2
        floor = {"level": float(info["floor"]["level"]), "min_xy": low.round(4).tolist(),
                 "max_xy": high.round(4).tolist()}
    path.write_text(json.dumps({"floor": floor, "source": "judges.shellcheck.laser_truth",
                                "frames_at_most": LASER_FRAMES}, indent=1) + "\n")
    return floor


def floor_box(floor: dict) -> dict:
    """`laser_floor`'s floor as a structural box (instancecheck form) with no thickness: its top face at the level,
    over the plan extent of the floor the laser saw."""
    low, high = np.array(floor["min_xy"], float), np.array(floor["max_xy"], float)
    return {"label": "floor", "centre": np.array([*(low + high) / 2, floor["level"]]), "axes": np.eye(3),
            "half": np.array([*(high - low) / 2, 0.0]), "id": "laser floor"}


def list_files(into: Path = DATA) -> dict[str, Path]:
    """CA-1M's published archive lists, fetched once into `into`'s parent."""
    found = {}
    for split in SPLITS:
        path = into.parent / f"{split}.txt"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(path), LIST_URL.format(split=split)], check=True)
        found[split] = path
    return found


def fetch_run(run_dir: Path, into: Path = DATA) -> Alignment | None:
    """Fetch and align the capture a per-venue ARKitScenes run was built from; None if CA-1M does not have it."""
    from aomma.data.views import run_scan

    capture, _ = run_scan(run_dir)
    lists = list_files(into)
    if not any(capture.video_id in listed(s, p) for s, p in lists.items()):
        return None
    fetch(capture.video_id, lists, into)
    out = into / capture.video_id
    alignment = align(capture.video_id, json.loads((out / POSES_FILE).read_text()), capture.folder / "lowres_wide.traj")
    (out / ALIGNMENT_FILE).write_text(json.dumps(asdict(alignment), indent=1) + "\n")
    return alignment


# An ARKitScenes box counts as found in CA-1M at this overlap over union: the object measure's own threshold. Two
# annotations of one thing by different people on different meshes differ by more than our boxes' 10-20 cm sides do
# from either, so 0.5 is reported beside it as the stricter agreement.
AGREE_IOU = (0.25, 0.5)


def check_run(run_dir: Path, into: Path = DATA) -> dict | None:
    """For one run's venue: how many objects each answer key holds and how many the run's inputs saw (the object
    measure's seen rule), and how many of ARKitScenes' boxes CA-1M also has, at each of `AGREE_IOU`. None if CA-1M's
    capture is not fetched."""
    from aomma.data.views import run_scan
    from aomma.judges import instancecheck as IC
    from aomma.judges import shapecheck as SC
    from aomma.stages import fuse as F
    from aomma.stages import shape as SH

    capture, _ = run_scan(run_dir)
    loaded = load(capture.video_id, into)
    if loaded is None:
        return None
    theirs, alignment = loaded
    ours = IC.boxes(capture)
    points = F.read(run_dir).points

    def seen(boxes: list[dict]) -> int:
        return sum(int(IC.inside(points, b).sum()) >= IC.MIN_SEEN_CELLS for b in boxes)

    def upright(box: dict) -> tuple:
        u = SC.upright(box)
        return SH.footprint(u["centre"], u["size"], u["yaw_deg"]), u["bottom"], u["top"]

    others = [upright(b) for b in theirs]
    best = [max((SC.overlap(*upright(b), *o) for o in others), default=0.0) for b in ours]
    return {"video": capture.video_id, "fit_median_cm": round(100 * alignment.median_m, 1),
            "fit_p90_cm": round(100 * alignment.p90_m, 1), "rotation_spread_deg": alignment.rotation_spread_deg,
            "fit_ok": alignment.ok, "arkitscenes": len(ours), "arkitscenes_seen": seen(ours), "ca1m": len(theirs),
            "ca1m_seen": seen(theirs),
            **{f"found_at_{t}": sum(b >= t for b in best) for t in AGREE_IOU},
            "median_best_iou": round(float(np.median(best)), 3) if best else None}
