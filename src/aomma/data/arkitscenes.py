"""ARKitScenes as chapter 2's development and held-out data: its venues, and the splits they are drawn into.

The unit is the venue (ARKitScenes' `visit_id`): one visit to one room, usually walked three times (three videos).
Two videos of one room on both sides of a split would let a change fitted to the room pass as general, so splits are
drawn by venue, never by video.

Splits are fixed before any venue is looked at and never redrawn. Each venue's place in its fold is set by a hash of
the seed and its id, not by a random generator, so the order is the same on any machine and library version. Train
and dev come from Apple's Training fold; val, test and the reserve from its Validation fold, so results on
Validation stay comparable with published ones (Apple ships no test fold; ours is ours). A split's working size is a
prefix of its order, so growing a split later adds venues and never moves one.

Only venues with laser-scanner point clouds and high-resolution frames (`is_in_upsampling`) are eligible: the laser is
the scale truth and the independent reference.
"""

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from aomma.data.capture import Capture, Contents, Mesh, View

DATA = Path("datasets/arkitscenes")
METADATA = DATA / "metadata.csv"
SPLITS = DATA / "splits.json"
# Per video, which frames are shots and their roles: `{"rule": RoleRule, "frozen": bool, "videos": {video_id:
# {timestamp: "input" | "reference"}}}`. Provisional until step 3 has measured how many inputs a venue gets; frozen
# then, and never rewritten.
SHOT_ROLES = DATA / "shot_roles.json"
# Per video, the laser-registration audit's verdict (`{video_id: {"passed": bool, ...}}`): until a video passes, its
# poses do not count as final.
POSE_AUDIT = DATA / "pose_audit.json"
BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
# Apple's own index files, which the code reads but this repository does not redistribute: each is downloaded from
# Apple's server the first time it is needed, to the path and with the SHA-256 `MANIFEST.json` records, so the copy
# read is byte for byte the one the splits were drawn from (`load` checks the metadata's digest too).
MANIFEST = DATA / "MANIFEST.json"
APPLE_FILES = ("metadata.csv", "laser_scanner_point_clouds_mapping.csv")


def _download(url: str, target: Path) -> None:
    import subprocess

    subprocess.run(["curl", "-sf", "--retry", "3", "-o", str(target), url], check=True)


def apple_file(path: Path) -> Path:
    """`path`, fetched from Apple's server first if it is one of `APPLE_FILES` and not on disk yet; refused, and the
    download removed, if it does not match the SHA-256 the manifest records."""
    if path.exists() or path.name not in APPLE_FILES or path.parent != MANIFEST.parent:
        return path
    manifest = json.loads(MANIFEST.read_text())
    url = f"{manifest['data_url']}/{manifest['files'][path.name]}"
    print(f"fetching {path.name} from Apple ({url}), under ARKitScenes' licence: {manifest['license_url']}",
          flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    _download(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["sha256"][path.name]:
        path.unlink()
        raise SystemExit(f"{url} is not the file the splits were drawn from (SHA-256 {digest})")
    return path

# Apple's fold, then the roles its venues are dealt into, in turn, by their place in the order. Training: one in three
# to dev, so dev can grow to about a third of the fold if the measured detectable effect needs it. Validation: val,
# test and reserve alike, since there are only about a hundred eligible venues to share.
DEAL = {"Training": ("dev", "train", "train"), "Validation": ("val", "test", "reserve")}
HELD_OUT = ("val", "test", "reserve")
# Every held-out venue comes from this fold (DEAL), so a path through it is held out whatever its venue.
HELD_OUT_FOLD = "Validation"
# The held-out role that may be fetched and built, and only on the machine that holds held-out data
# (`config.holds_held_out`): val, which confirms each change. Test and the reserve are never fetched by this code.
FETCHABLE_HELD_OUT = ("val",)
_RUN_VIDEO = re.compile(r"arkitscenes-(\d+)-")


@dataclass
class Venue:
    visit_id: str
    fold: str
    videos: list[str]
    sky_direction: list[str]  # per video: which way the stored frames' top points ("Up", "Left", ...)


@dataclass
class Splits:
    seed: int
    metadata_sha256: str
    # Each role's venues, in the order they are taken: a split of size n is the first n.
    roles: dict[str, list[str]]
    venues: dict[str, Venue]
    excluded: dict[str, str] = field(default_factory=dict)  # visit_id -> why

    def role_of(self, visit_id: str) -> str | None:
        return next((role for role, ids in self.roles.items() if visit_id in ids), None)

    def take(self, role: str, n: int) -> list[str]:
        """The first `n` venues of `role`; asking for more than there are is an error, not a silent shortfall."""
        ids = self.roles[role]
        if n > len(ids):
            raise ValueError(f"{role} has {len(ids)} venues, {n} asked")
        return ids[:n]


def held_out_names(splits: "Splits | None" = None) -> set[str]:
    """Every held-out venue's visit id and video ids: matched by name only, never opened."""
    splits = splits or load()
    names: set[str] = set()
    for role in HELD_OUT:
        for visit_id in splits.roles[role]:
            names.add(visit_id)
            names.update(splits.venues[visit_id].videos)
    return names


def is_held_out(text: str, names: set[str] | None = None) -> bool:
    """Whether a path or run name is held-out ARKitScenes data: under Apple's Validation fold, a run made from a
    held-out video (`...-arkitscenes-<video>-...`), or a path with a held-out visit or video id as a whole part.
    Whole parts only: a run's time stamp or shot time could match a 6-digit visit id by chance."""
    if f"/{HELD_OUT_FOLD}/" in f"/{text}/":
        return True
    names = held_out_names() if names is None else names
    if any(video in names for video in _RUN_VIDEO.findall(text)):
        return True
    return any(part in names for part in text.split("/"))


def may_fetch(role: str | None) -> bool:
    """Whether this machine may fetch a venue of `role`: any development role; val only where held-out data lives."""
    if role is None:
        return False
    if role not in HELD_OUT:
        return True
    from aomma.config import load_config

    return role in FETCHABLE_HELD_OUT and load_config().holds_held_out


def _rank(seed: int, visit_id: str) -> str:
    return hashlib.sha256(f"{seed}:{visit_id}".encode()).hexdigest()


def venues(metadata: Path = METADATA) -> tuple[dict[str, Venue], dict[str, str]]:
    """Eligible venues from ARKitScenes' raw metadata.csv, and the ones left out with the reason."""
    by_visit: dict[str, list[dict]] = {}
    for row in csv.DictReader(apple_file(metadata).open()):
        by_visit.setdefault(row["visit_id"], []).append(row)
    found, excluded = {}, {}
    for visit_id, rows in sorted(by_visit.items()):
        folds = {r["fold"] for r in rows}
        usable = [r for r in rows if r["has_laser_scanner_point_clouds"] == "True" and r["is_in_upsampling"] == "True"]
        if visit_id in ("", "NA"):
            excluded[visit_id or "(none)"] = f"no visit id ({len(rows)} videos)"
        elif len(folds) > 1:
            excluded[visit_id] = f"videos in both of Apple's folds ({', '.join(sorted(folds))})"
        elif not usable:
            excluded[visit_id] = "no video with both laser point clouds and high-resolution frames"
        else:
            found[visit_id] = Venue(visit_id, folds.pop(), [r["video_id"] for r in usable],
                                    [r["sky_direction"] for r in usable])
    return found, excluded


def draw(seed: int, metadata: Path = METADATA) -> Splits:
    found, excluded = venues(metadata)
    roles: dict[str, list[str]] = {role: [] for deal in DEAL.values() for role in deal}
    for fold, deal in DEAL.items():
        order = sorted((v for v in found.values() if v.fold == fold), key=lambda v: _rank(seed, v.visit_id))
        for i, venue in enumerate(order):
            roles[deal[i % len(deal)]].append(venue.visit_id)
    digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    return Splits(seed, digest, roles, found, excluded)


def save(splits: Splits, path: Path = SPLITS) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: splits are drawn once and never redrawn")
    path.write_text(json.dumps(asdict(splits), indent=1) + "\n")


def load(path: Path = SPLITS, metadata: Path = METADATA) -> Splits:
    """The frozen splits; refused if the metadata they were drawn from has changed since."""
    data = json.loads(path.read_text())
    digest = hashlib.sha256(apple_file(metadata).read_bytes()).hexdigest()
    if digest != data["metadata_sha256"]:
        raise SystemExit(f"{metadata} changed since the splits were drawn")
    data["venues"] = {k: Venue(**v) for k, v in data["venues"].items()}
    return Splits(**data)


# ---- One recording, read into the shared interface ------------------------------------------------------------------

# ARKitScenes' world is +z up, and its cameras use OpenCV's axes (x right, y down, looking along +z). Checked on video
# 44358471: LiDAR through the inverted `.traj` with OpenCV axes lands 1-2 cm (median) from the recording's own mesh;
# ARKit's camera axes or the uninverted pose land 12-300 cm off, and the mesh's floor and ceiling lie across z.
OPENCV_TO_ARKIT_CAMERA = np.diag([1.0, -1, -1, 1])


def _z_up_to_y_up() -> np.ndarray:
    from aomma.data.capture import Y_UP_TO_Z_UP

    return np.linalg.inv(Y_UP_TO_Z_UP)


def _stamp(path: Path) -> str:
    """"46549.082" from "44358471_46549.082.png"."""
    return path.stem.split("_", 1)[1]


# Clockwise quarter turns that make a video's frames upright, by ARKitScenes' `sky_direction` (where the sky is in the
# stored frame). Checked on three dev venues: "Left" frames have world up along the camera's -x (0.79 of it on
# average), "Down" frames along its -y.
UPRIGHT_TURNS = {"Up": 0, "Left": 1, "Down": 2, "Right": 3}
# A camera turned with its image one quarter clockwise: its new x is its old y, its new y its old -x.
_QUARTER = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def _turn_k(k: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Intrinsics and (width, height) of an image turned one quarter clockwise: pixel (u, v) goes to (height - v, u)."""
    width, height = size
    turned = np.array([[k[1, 1], 0, height - k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1]])
    return turned, (height, width)


def upright(array: np.ndarray, turns: int) -> np.ndarray:
    """An image, depth or confidence map turned `turns` quarters clockwise."""
    return np.rot90(array, k=-turns).copy()


class Recording(Capture):
    """One ARKitScenes video (`<data>/raw/<fold>/<video_id>/`), turned into ARKit's conventions: a +y-up world and
    cameras looking down -z, as our own scans are. Frames are turned upright (`sky`), image, depth, confidence,
    laser depth, intrinsics and pose together, so a photo and the data a run is given agree.

    Its views are the `wide` frames (1920x1440), each posed from the 10 Hz `.traj` track at its own timestamp, with the
    LiDAR depth taken at the same timestamp. Frames outside the track get no pose and are left out. `roles` names the
    frames that are shots (`"input"` or `"reference"`); the rest are keyframes.

    `filtered_views` are the LiDAR frames (256x192, `lowres_wide_intrinsics`) from moments the high-resolution set
    filtered out (`FILTERED_GAP_S`): no colour image is kept for them, only pose, intrinsics and depth, so they can only
    be references, never inputs. Those with the role `"filtered"` are shots too; the rest are not views at all. Its poses are ARKit's at capture time,
    not corrected into a final map as contract 0.7's are, so they count as final only once the venue has passed the
    laser-registration audit (`audited`).
    """

    source = "arkitscenes"

    def __init__(self, folder: Path, roles: dict[str, str] | None = None, audited: bool = False, sky: str = "Up"):
        self.folder = Path(folder)
        self.sky = sky
        self.turns = UPRIGHT_TURNS[sky]
        self.video_id = self.folder.name
        self.name = f"arkitscenes-{self.video_id}"
        self.roles = roles or {}
        self.audited = audited

    @cached_property
    def _track(self):
        from scipy.spatial.transform import Rotation, Slerp

        rows = np.loadtxt(self.folder / "lowres_wide.traj", ndmin=2)
        world_to_camera = np.tile(np.eye(4), (len(rows), 1, 1))
        world_to_camera[:, :3, :3] = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
        world_to_camera[:, :3, 3] = rows[:, 4:7]
        camera_to_world = np.linalg.inv(world_to_camera)
        return rows[:, 0], Slerp(rows[:, 0], Rotation.from_matrix(camera_to_world[:, :3, :3])), camera_to_world[:, :3, 3]

    def pose(self, timestamp: float) -> np.ndarray | None:
        """Camera-to-world at `timestamp` in ARKit's conventions, interpolated along the track; None outside it."""
        times, rotations, positions = self._track
        if not times[0] <= timestamp <= times[-1]:
            return None
        cv = np.eye(4)
        cv[:3, :3] = rotations([timestamp]).as_matrix()[0]
        cv[:3, 3] = [np.interp(timestamp, times, positions[:, k]) for k in range(3)]
        return _z_up_to_y_up() @ cv @ OPENCV_TO_ARKIT_CAMERA

    @cached_property
    def _views(self) -> list[View]:
        views = []
        for image in sorted((self.folder / "wide").glob("*.png")):
            stamp = _stamp(image)
            camera_to_world = self.pose(float(stamp))
            if camera_to_world is None:
                continue
            width, height, fx, fy, cx, cy = np.loadtxt(self.folder / "wide_intrinsics" / f"{image.stem}.pincam")
            k, size = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), (int(width), int(height))
            depth = self.folder / "lowres_depth" / image.name
            depth_size = Image.open(depth).size if depth.exists() else None
            for _ in range(self.turns):
                k, size = _turn_k(k, size)
                camera_to_world = camera_to_world @ _QUARTER
                depth_size = (depth_size[1], depth_size[0]) if depth_size else None
            role = self.roles.get(stamp)
            views.append(View(
                name=stamp, kind="shot" if role else "keyframe", role=role, label="",
                camera_to_world=camera_to_world, depth_to_world=camera_to_world, k=k, size=size,
                depth_size=depth_size, image=image, info={"timestamp": float(stamp), "sky": self.sky},
            ))
        return views

    @cached_property
    def filtered_views(self) -> list[View]:
        """The LiDAR frames from filtered moments, posed and upright; empty without `lowres_wide_intrinsics`."""
        intrinsics = self.folder / "lowres_wide_intrinsics"
        if not intrinsics.exists():
            return []
        frames = sorted((self.folder / "lowres_depth").glob("*.png"), key=lambda p: float(_stamp(p)))
        wide = sorted(float(_stamp(p)) for p in (self.folder / "wide").glob("*.png"))
        views = []
        for frame, out in zip(frames, _filtered([float(_stamp(p)) for p in frames], wide)):
            stamp = _stamp(frame)
            pincam = intrinsics / f"{frame.stem}.pincam"
            camera_to_world = self.pose(float(stamp)) if out else None
            if camera_to_world is None or not pincam.exists():
                continue
            width, height, fx, fy, cx, cy = np.loadtxt(pincam)
            k, size = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), (int(width), int(height))
            for _ in range(self.turns):
                k, size = _turn_k(k, size)
                camera_to_world = camera_to_world @ _QUARTER
            role = self.roles.get(stamp)
            views.append(View(
                name=stamp, kind="shot" if role else "keyframe", role=role, label="",
                camera_to_world=camera_to_world, depth_to_world=camera_to_world, k=k, size=size, depth_size=size,
                image=frame, info={"timestamp": float(stamp), "sky": self.sky, "lidar_only": True},
            ))
        return views

    @property
    def shots(self) -> list[View]:  # type: ignore[override]
        wide = [v for v in self._views if v.kind == "shot"]
        if not any(r == "filtered" for r in self.roles.values()):
            return wide
        return wide + [v for v in self.filtered_views if v.kind == "shot"]

    @property
    def keyframes(self) -> list[View]:  # type: ignore[override]
        return [v for v in self._views if v.kind == "keyframe"]

    def depth(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """The LiDAR depth (metres; stored as millimetres) and ARKit's confidence (0-2) at the view's timestamp."""
        if view.depth_size is None:
            raise ValueError(f"{self.name} {view.name} has no depth")
        name = view.image.name
        depth = np.asarray(Image.open(self.folder / "lowres_depth" / name), np.float32) / 1000
        conf = np.asarray(Image.open(self.folder / "confidence" / name), np.uint8)
        return upright(depth, self.turns), upright(conf, self.turns)

    def laser_depth(self, view: View) -> np.ndarray | None:
        """The laser depth Apple projected into the view's frame (metres, 0 where none), upright; None if it has none."""
        path = self.folder / "highres_depth" / view.image.name
        if not path.exists():
            return None
        return upright(np.asarray(Image.open(path), np.float64) / 1000, self.turns)

    def photo(self, view: View) -> Image.Image:
        """The view's colour image, upright. A LiDAR-only view has none."""
        if view.info.get("lidar_only"):
            raise ValueError(f"{self.name} {view.name} is a LiDAR frame from a filtered moment: it has no photo")
        return Image.fromarray(upright(np.asarray(Image.open(view.image).convert("RGB")), self.turns))

    @cached_property
    def surface(self) -> Mesh:  # type: ignore[override]
        """The recording's ARKit mesh (`<video>_3dod_mesh.ply`), in ARKit's axes. It carries no per-face class or
        coverage."""
        vertices, faces = read_ply(self.folder / f"{self.video_id}_3dod_mesh.ply")
        return Mesh(vertices @ _z_up_to_y_up()[:3, :3].T, faces)


def open_recording(folder: Path, roles_file: Path | None = None, audit_file: Path | None = None,
                   protocol: str = "drawn") -> Recording:
    """A recording with its frozen shot roles and its audit verdict, where these exist yet, under `protocol`
    (`capture.PROTOCOLS`): "drawn" reads the shot roles and the 23-frame audit, "walk" the walk's draw and its own
    audit (`data.walk`)."""
    video = Path(folder).name
    if protocol == "walk":
        from aomma.data import walk

        roles = walk.roles_of(video, roles_file)
        audit_file = audit_file or walk.AUDIT
    elif protocol == "drawn":
        roles_file = roles_file or SHOT_ROLES
        roles = json.loads(roles_file.read_text())["videos"].get(video, {}) if roles_file.exists() else {}
        audit_file = audit_file or POSE_AUDIT
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    audit = json.loads(audit_file.read_text()).get(video, {}) if audit_file.exists() else {}
    recording = Recording(folder, roles=roles, audited=bool(audit.get("passed")), sky=sky_of(video))
    recording.protocol = protocol
    return recording


def sky_of(video: str, metadata: Path | None = None) -> str:
    """Where the sky is in a video's stored frames, from ARKitScenes' metadata ("Up" when it does not say)."""
    for row in csv.DictReader(apple_file(metadata or METADATA).open()):
        if row["video_id"] == video:
            return row["sky_direction"] if row["sky_direction"] in UPRIGHT_TURNS else "Up"
    return "Up"


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N, 3) and triangles (F, 3) of a binary little-endian PLY whose vertices start with float x, y, z and
    whose faces are `list uchar int` triangles, as ARKitScenes writes them."""
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: not a binary little-endian PLY")
    sizes = {"float": "<f4", "uchar": "u1", "int": "<i4", "uint": "<u4", "double": "<f8"}
    counts, vertex_fields, element = {}, [], None
    for line in header:
        parts = line.split()
        if parts[:1] == ["element"]:
            element = parts[1]
            counts[element] = int(parts[2])
        elif parts[:1] == ["property"] and element == "vertex":
            vertex_fields.append((parts[2], sizes[parts[1]]))
        elif parts[:1] == ["property"] and element == "face" and parts[1:4] != ["list", "uchar", "int"]:
            raise ValueError(f"{path}: faces are not `list uchar int`")
    if [name for name, _ in vertex_fields[:3]] != ["x", "y", "z"]:
        raise ValueError(f"{path}: vertices do not start with x, y, z")
    vertices = np.frombuffer(raw, dtype=vertex_fields, count=counts["vertex"], offset=end)
    offset = end + vertices.nbytes
    faces = np.frombuffer(raw, dtype=[("n", "u1"), ("i", "<i4", 3)], count=counts.get("face", 0), offset=offset)
    if np.any(faces["n"] != 3):
        raise ValueError(f"{path}: faces that are not triangles")
    return np.c_[vertices["x"], vertices["y"], vertices["z"]].astype(float), faces["i"].astype(np.int64)


def contents(recording: Recording) -> Contents:
    """What a recording holds, in the terms our scans are judged by."""
    surface = recording.surface
    return Contents(
        source=recording.source, version="arkitscenes",
        keyframes_with_depth=sum(1 for v in recording.keyframes if v.depth_size),
        input_shots=sum(1 for s in recording.shots if s.role == "input"),
        reference_shots=sum(1 for s in recording.shots if s.role == "reference"),
        final_poses=recording.audited, mesh_faces=len(surface.faces),
        mesh_classified=False, mesh_coverage=False,
    )


# A given frame's pose passes the audit when its sure LiDAR and Apple's laser depth at the same pose agree within this
# (median over the frame): the score's own limit for a point to be seen (`endtoend.SEEN_WITHIN_M`), so a frame that
# passes would see the laser's surface where it is. Dev's given frames measured 1.2-3.3 cm (median per video), the
# worst frame 4.4 cm.
POSE_AUDIT_LIMIT_M = 0.05
# Fewer laser cells than this compared and the frame cannot be judged; the video then fails.
POSE_AUDIT_MIN_CELLS = 200


def audit_poses(recording: Recording, frames: list[View]) -> dict:
    """Whether the poses of the frames a run is given can be taken as final: each frame's sure LiDAR against Apple's
    laser depth projected at that frame's pose, on the score's laser grid. A drifted pose puts the laser's surface
    where the LiDAR did not see it.

    Apple kept a high-resolution frame only where laser and LiDAR agreed, so this rules out a badly posed frame but
    not drift along the walk between frames; that shows in the fused shell's check against the laser."""
    from aomma.scoring.endtoend import laser_grid

    worst, unjudged = 0.0, 0
    for frame in frames:
        laser = recording.laser_depth(frame)
        if laser is None:
            unjudged += 1
            continue
        grid, valid = laser_grid(laser)
        rows, cols = grid.shape
        v, u = np.nonzero(valid)
        pixels = np.c_[(u + 0.5) * frame.size[0] / cols, (v + 0.5) * frame.size[1] / rows]
        off = recording.depth_at(frame, pixels, sure=True) - grid[v, u]
        off = off[np.isfinite(off)]
        if len(off) < POSE_AUDIT_MIN_CELLS:
            unjudged += 1
            continue
        worst = max(worst, float(np.median(np.abs(off))))
    return {"passed": unjudged == 0 and worst <= POSE_AUDIT_LIMIT_M, "frames": len(frames), "unjudged": unjudged,
            "worst_frame_cm": round(worst * 100, 2), "limit_cm": POSE_AUDIT_LIMIT_M * 100}


def write_audit(recording: Recording, frames: list[View], path: Path | None = None) -> dict:
    """Audit the recording's given frames (`audit_poses`) and write the verdict to `POSE_AUDIT`, replacing any older
    one for the video: the verdict follows the frames, which are frozen."""
    from datetime import date

    path = path or POSE_AUDIT
    record = json.loads(path.read_text()) if path.exists() else {}
    verdict = audit_poses(recording, frames) | {"made": str(date.today())}
    record[recording.video_id] = verdict
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return verdict


# A LiDAR frame with no kept `wide` frame within this is from a moment the high-resolution set filtered out. Half a
# second is about one step of a slow walk: closer than that, the kept frame sees nearly the same view.
FILTERED_GAP_S = 0.5


def _filtered(low: list[float], wide: list[float]) -> list[bool]:
    """For each LiDAR timestamp in `low` (sorted), whether no `wide` timestamp (sorted) lies within `FILTERED_GAP_S`."""
    near = np.searchsorted(wide, low) if wide else np.zeros(len(low), int)
    return [not any(abs(t - wide[j]) <= FILTERED_GAP_S for j in (i - 1, i) if 0 <= j < len(wide))
            for t, i in zip(low, near)]


def frame_inventory(folder: Path) -> dict:
    """What a video holds unfiltered against what the high-resolution set kept.

    ARKitScenes keeps a `wide` frame (with its laser `highres_depth`) only where the laser and the LiDAR agree, so a
    score on those frames alone is graded where the two sensors agree, likely leaving out glass, dark surfaces and
    dropout. Every frame has LiDAR (`lowres_depth`, 60 fps); this says how much of the walk the kept frames cover, so
    the frames left out are reported, never silently absent.
    """
    folder = Path(folder)
    low = sorted(float(_stamp(p)) for p in (folder / "lowres_depth").glob("*.png"))
    wide = sorted(float(_stamp(p)) for p in (folder / "wide").glob("*.png"))
    laser = {_stamp(p) for p in (folder / "highres_depth").glob("*.png")} if (folder / "highres_depth").exists() else set()
    track = np.loadtxt(folder / "lowres_wide.traj", ndmin=2)[:, 0]
    covered = len(low) - sum(_filtered(low, wide))
    gaps = np.diff([low[0], *wide, low[-1]]) if wide and low else np.array([])
    return {
        "video_id": folder.name,
        "lidar_frames": len(low),
        "seconds": round(low[-1] - low[0], 1) if low else 0.0,
        "wide_frames": len(wide),
        "wide_with_laser": sum(1 for t in wide if f"{t:.3f}" in laser),
        "wide_in_pose_track": sum(1 for t in wide if track[0] <= t <= track[-1]),
        "lidar_frames_near_a_wide_frame": round(covered / len(low), 3) if low else 0.0,
        "longest_gap_without_a_wide_frame_s": round(float(gaps.max()), 1) if gaps.size else None,
    }


@dataclass(frozen=True)
class RoleRule:
    """How a video's frames are dealt into input and reference shots. Written with the roles it made; the counts are
    measured in step 3 (what the pass time allows against what the multi-shot stages need), then frozen."""

    inputs: int
    references: int
    seed: int
    # A reference must stand at least this far from every input, in position or in heading, or it is close to a view
    # the run was given and says little about views it was not.
    apart_m: float = 0.5
    apart_deg: float = 30.0
    # References from moments the high-resolution set filtered out (LiDAR frames only), added to the `references`:
    # scored apart, as a diagnostic, never for acceptance (`specs/score.md`, "Filtered moments").
    filtered: int = 0


def _path_positions(views: list[View]) -> np.ndarray:
    """How far along the walk each view is, in metres of camera path."""
    centres = np.array([v.camera_to_world[:3, 3] for v in views])
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]


def spread_from(view: View, taken: list[View], apart_m: float, apart_deg: float) -> float:
    """How far `view` is from its nearest taken view, position and heading each in units of their "apart" limit:
    turning on the spot gives new views as surely as walking."""
    return min(max(metres / apart_m, degrees / apart_deg) for metres, degrees in (view.distance_to(t) for t in taken))


def farthest_first(candidates: list[View], count: int, taken: list[View], apart_m: float, apart_deg: float
                   ) -> list[View]:
    """Up to `count` of `candidates`, each the one farthest (`spread_from`) from the views taken so far."""
    chosen: list[View] = []
    candidates = list(candidates)
    while candidates and len(chosen) < count:
        best = max(candidates, key=lambda v: spread_from(v, taken + chosen, apart_m, apart_deg))
        chosen.append(best)
        candidates.remove(best)
    return chosen


def choose_roles(recording: Recording, rule: RoleRule) -> dict[str, str]:
    """Which of a recording's frames are inputs and which references, by `rule`; frames with no depth are never shots.

    Inputs are spread evenly along the walk's path, from a seeded start, so a pause does not bunch them. References
    are the frames apart from every input, picked farthest-first so they spread. They are not required to show what
    the inputs saw: the score is reported both over the whole view and over what an input saw (`specs/score.md`).
    Fewer references than asked are returned when fewer qualify; the caller reports it. Then `rule.filtered` more,
    by the same rule, from the LiDAR frames of filtered moments, with role `"filtered"`: drawn after the others, so
    they leave the inputs and references exactly as a rule without them draws.
    """
    views = [v for v in recording.keyframes + recording.shots if v.depth_size]
    views.sort(key=lambda v: v.info["timestamp"])
    if len(views) < rule.inputs:
        raise ValueError(f"{recording.name}: {len(views)} frames with depth, {rule.inputs} inputs asked")
    along = _path_positions(views)
    offset = int(_rank(rule.seed, recording.video_id)[:8], 16) / 16**8
    targets = (np.arange(rule.inputs) + offset) * along[-1] / rule.inputs
    chosen: list[int] = []
    for target in targets:
        order = np.argsort(np.abs(along - target))
        chosen.append(next(int(i) for i in order if int(i) not in chosen))
    inputs = [views[i] for i in chosen]

    def apart(v: View) -> bool:
        return all(metres >= rule.apart_m or degrees >= rule.apart_deg
                   for metres, degrees in (v.distance_to(i) for i in inputs))

    candidates = [v for v in views if v not in inputs and apart(v)]
    references = farthest_first(candidates, rule.references, inputs, rule.apart_m, rule.apart_deg)
    filtered = farthest_first([v for v in recording.filtered_views if apart(v)], rule.filtered, inputs + references,
                              rule.apart_m, rule.apart_deg)
    return ({v.name: "input" for v in inputs} | {v.name: "reference" for v in references}
            | {v.name: "filtered" for v in filtered})


# ---- Fetching ---------------------------------------------------------------------------------------------------

DOWNLOADS = DATA / "data"
# What a scored video needs: LiDAR and its confidence, the `wide` frames with their intrinsics and laser depth, the
# pose track, the mesh, and the LiDAR frames' own intrinsics (a few hundred kB) so filtered moments can be reference
# views. The 256x192 `lowres_wide` colour is left out: nothing reads it, and it is a third of a video. The 3D
# annotations (labelled oriented boxes of furniture-sized things, about 10 kB) are object-level truth for judging the
# VLM's answers; like the laser, truth only, never given to a run.
VIDEO_ASSETS = ("lowres_depth.zip", "confidence.zip", "wide.zip", "wide_intrinsics.zip", "highres_depth.zip",
                "lowres_wide.traj", "{video}_3dod_mesh.ply", "lowres_wide_intrinsics.zip", "{video}_3dod_annotation.json")


def video_folder(venue: Venue, video: str, root: Path = DOWNLOADS) -> Path:
    fold = "Validation" if venue.fold == "Validation" else "Training"
    return root / "raw" / fold / video


def fetch_video(splits: Splits, visit_id: str, root: Path = DOWNLOADS) -> Path:
    """Download a venue's first eligible video into `root`, unzipped, with `fetched.json` (urls, bytes, date). A video
    fetched before an asset was added to `VIDEO_ASSETS` gets only that asset, and the record says when.

    Refuses test and reserve venues, and val except on the machine that holds held-out data (`may_fetch`).
    """
    import subprocess
    import zipfile
    from datetime import date

    role = splits.role_of(visit_id)
    if not may_fetch(role):
        raise SystemExit(f"venue {visit_id} is {role or 'not in the splits'}: not fetched here")
    venue = splits.venues[visit_id]
    video = venue.videos[0]
    folder = video_folder(venue, video, root)
    record = folder / "fetched.json"
    done = json.loads(record.read_text()) if record.exists() else None
    wanted = [a.format(video=video) for a in VIDEO_ASSETS]
    if done and all(name in done["files"] for name in wanted):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    fold = "Validation" if venue.fold == "Validation" else "Training"
    files = {}
    for name in wanted:
        if done and name in done["files"]:
            continue
        url = f"{BASE_URL}/raw/{fold}/{video}/{name}"
        target = folder / name
        subprocess.run(["curl", "-sf", "--retry", "3", "-o", str(target), url], check=True)
        files[name] = {"url": url, "bytes": target.stat().st_size}
        if name.endswith(".zip"):
            with zipfile.ZipFile(target) as archive:
                archive.extractall(folder)
            target.unlink()
    if done:
        for name in files:
            files[name]["fetched"] = str(date.today())
        done["files"] |= files
    record.write_text(json.dumps(done or {"visit_id": visit_id, "video_id": video, "role": role,
                                          "fetched": str(date.today()), "files": files}, indent=1) + "\n")
    return folder


def fetch(role: str, budget_gb: float, root: Path = DOWNLOADS, splits: Splits | None = None) -> list[Path]:
    """Fetch `role`'s venues in their frozen order until about `budget_gb` is on disk (counting what is already
    there); a split's working set is always a prefix of its order, so nothing is skipped."""
    splits = splits or load()
    if not may_fetch(role):
        raise SystemExit(f"{role} is held out: not fetched here")
    fetched = []
    for visit_id in splits.roles[role]:
        used = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9 if root.exists() else 0.0
        venue = splits.venues[visit_id]
        if not (video_folder(venue, venue.videos[0], root) / "fetched.json").exists() and used >= budget_gb:
            break
        folder = fetch_video(splits, visit_id, root)
        fetched.append(folder)
        print(f"{role} {visit_id}: {folder} ({used:.1f} GB before)", flush=True)
    return fetched


# ---- The laser point clouds ----------------------------------------------------------------------------------------

CLOUDS = DOWNLOADS / "laser_scanner_point_clouds"
_CLOUD_POINT = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                         ("alpha", "u1"), ("quality", "<f8"), ("radius", "<f8")])


def cloud_ids(visit_id: str) -> list[str]:
    """The laser scans Apple lists for a venue (`laser_scanner_point_clouds_mapping.csv`)."""
    with open(apple_file(DATA / "laser_scanner_point_clouds_mapping.csv")) as f:
        return sorted(r["laser_scanner_point_clouds_id"] for r in csv.DictReader(f) if r["visit_id"] == visit_id)


def fetch_clouds(splits: Splits, visit_id: str, root: Path = CLOUDS) -> Path:
    """Download a venue's laser scans (each `.ply` with its `_pose.txt`) into `root/<visit>`, with `fetched.json`.
    About 1.9 GB a scan: kept whole only for the audit's sample; elsewhere projected and deleted (`cloud_reference`).

    Refuses held-out venues as `fetch_video` does."""
    import subprocess
    from datetime import date

    role = splits.role_of(visit_id)
    if not may_fetch(role):
        raise SystemExit(f"venue {visit_id} is {role or 'not in the splits'}: not fetched here")
    folder = root / visit_id
    record = folder / "fetched.json"
    # Scans are deleted once projected; a later projection (into views drawn since) fetches them again.
    if record.exists() and any(folder.glob("*.ply")):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for scan in cloud_ids(visit_id):
        for name in (f"{scan}.ply", f"{scan}_pose.txt"):
            url = f"{BASE_URL}/raw/laser_scanner_point_clouds/{visit_id}/{name}"
            subprocess.run(["curl", "-sf", "--retry", "3", "-o", str(folder / name), url], check=True)
            files[name] = {"url": url, "bytes": (folder / name).stat().st_size}
    if not files:
        raise SystemExit(f"venue {visit_id} has no laser scans listed")
    record.write_text(json.dumps({"visit_id": visit_id, "role": role, "fetched": str(date.today()), "files": files},
                                 indent=1) + "\n")
    return folder


def read_cloud(ply: Path, every: int = 1, posed: bool = True) -> np.ndarray:
    """A laser scan's points (N, 3), +z up, every `every`-th point: as stored (`posed=False`), or taken through its
    `_pose.txt` (`posed=True`).

    The pose is a 4x4 written row-vector style (translation in the last row); taken through it, a point is
    `(x - t) R^T`. Which reading puts a scan in its venue's shared frame differs between venues: 466906's scans
    overlap only so read (as stored they sit 92 m apart in height), while 455339's and 464795's overlap only as stored
    (88% and 45-75% of each pair within 10 cm, against about 30%, the floors alone, so read). `scan_readings` decides
    per scan, from the scans themselves.
    """
    head = ply.open("rb").read(4096)
    end = head.index(b"end_header\n") + len(b"end_header\n")
    lines = head[:end].decode("ascii").splitlines()
    count = int(next(line for line in lines if line.startswith("element vertex")).split()[-1])
    names = [line.split()[-1] for line in lines if line.startswith("property") and "list" not in line]
    if names != list(_CLOUD_POINT.names):
        raise ValueError(f"{ply}: properties {names}, expected {list(_CLOUD_POINT.names)}")
    points = np.memmap(ply, dtype=_CLOUD_POINT, mode="r", offset=end, shape=(count,))[::every]
    xyz = np.c_[points["x"], points["y"], points["z"]]
    if not posed:
        return xyz
    pose = np.loadtxt(ply.with_name(f"{ply.stem}_pose.txt"), delimiter=",")
    return (xyz - pose[3, :3]) @ pose[:3, :3].T


def _voxel(points: np.ndarray, size: float) -> np.ndarray:
    keys = np.floor(points / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def _turn_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Above-floor points only, between these heights over the floor (its 2nd height percentile): walls and furniture,
# which pin a scan's position and heading. Floors alone match whenever heights do (about 30% of points on 466906).
ABOVE_FLOOR_M = (0.3, 2.0)
# Two scans overlap where a point of one has a point of the other this near (a sparse sample, so wider than the
# laser's own noise).
SCAN_OVERLAP_M = 0.10


def _above_floor(points: np.ndarray) -> np.ndarray:
    floor = np.percentile(points[:, 2], 2)
    return points[(points[:, 2] > floor + ABOVE_FLOOR_M[0]) & (points[:, 2] < floor + ABOVE_FLOOR_M[1])]


def scan_readings(scans: list[Path], every: int = 20) -> dict[str, dict]:
    """For each of a venue's laser scans, whether it is read through its pose (`read_cloud`'s `posed`): the readings,
    over every combination, under which the scans' walls and furniture overlap most (mean over pairs of the share of
    one's points within `SCAN_OVERLAP_M` of the other's). Ties go to the pose, the documented reading; a lone scan
    is read through its pose (registration absorbs any turn about up and shift). Returns `{scan: {"posed", "overlap"}}`.
    """
    from itertools import product

    from scipy.spatial import cKDTree

    if len(scans) == 1:
        return {scans[0].stem: {"posed": True, "overlap": None}}
    clouds = {(i, posed): _voxel(_above_floor(read_cloud(s, every, posed)), 0.05)
              for i, s in enumerate(scans) for posed in (True, False)}
    trees = {key: cKDTree(c) for key, c in clouds.items()}
    pair: dict = {}
    for (i, a), (j, b) in product(clouds, clouds):
        if i < j:
            d1, _ = trees[(j, b)].query(clouds[(i, a)])
            d2, _ = trees[(i, a)].query(clouds[(j, b)])
            pair[(i, a, j, b)] = (np.mean(d1 < SCAN_OVERLAP_M) + np.mean(d2 < SCAN_OVERLAP_M)) / 2
    best, best_score = None, -1.0
    for combo in product((True, False), repeat=len(scans)):  # True first: ties keep the pose
        score = float(np.mean([pair[(i, combo[i], j, combo[j])] for i in range(len(scans)) for j in range(i + 1, len(scans))]))
        if score > best_score + 1e-9:
            best, best_score = combo, score
    return {s.stem: {"posed": bool(best[i]), "overlap": round(best_score, 3)} for i, s in enumerate(scans)}


# The registration's plan view: cells this wide, headings tried this far apart.
PLAN_CELL_M = 0.10
PLAN_STEP_DEG = 5
# ICP's reaches, coarse to fine: a pair further apart than the reach is not a match.
ICP_REACHES_M = (0.5, 0.2, 0.1, 0.05)


def _plan(points: np.ndarray, origin: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    ij = np.floor((points[:, :2] - origin) / PLAN_CELL_M).astype(int)
    keep = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    out = np.zeros(shape, np.float32)
    out[ij[keep, 0], ij[keep, 1]] = 1
    return out


def register_laser(laser: np.ndarray, mesh: np.ndarray) -> dict:
    """The turn about up and the shift that put the laser frame on ARKitScenes' (both +z up, gravity-aligned).

    The laser sees far more than the phone did (on 437448, 23-53 m across against the mesh's 9 m, through windows and
    doors), so the mesh is fitted into the laser, not the reverse: heights by the floors (2nd percentiles); for each
    heading, every `PLAN_STEP_DEG`, the shift that best lays the mesh's walls and furniture over the laser's in plan
    view (cross-correlation on `PLAN_CELL_M` cells); then point-to-point ICP from the mesh into the laser at the
    reaches `ICP_REACHES_M`. Independent of Apple's own projection (`highres_depth`), so the two can check each other.

    Returns the 4x4 laser-to-ARKitScenes transform, the share of mesh points within 5 cm of the laser and their median
    distance (the measure of the fit: every surface the phone saw, the laser saw too), and the plan view's score.
    """
    from scipy.signal import fftconvolve
    from scipy.spatial import cKDTree

    target = _voxel(laser, 0.03)
    tree = cKDTree(target)
    source = _voxel(mesh, 0.03)
    rise = np.percentile(target[:, 2], 2) - np.percentile(source[:, 2], 2)
    lo, hi = np.percentile(target[:, :2], 0.5, axis=0), np.percentile(target[:, :2], 99.5, axis=0)
    laser_plan = _plan(_above_floor(target), lo, tuple(np.ceil((hi - lo) / PLAN_CELL_M).astype(int) + 1))
    walls = _above_floor(source)
    best = None
    for degrees in range(0, 360, PLAN_STEP_DEG):
        turned = walls @ _turn_z(np.radians(degrees)).T
        corner = turned[:, :2].min(0)
        shape = tuple(np.ceil((turned[:, :2].max(0) - corner) / PLAN_CELL_M).astype(int) + 1)
        mesh_plan = _plan(turned, corner, shape)
        match = fftconvolve(laser_plan, mesh_plan[::-1, ::-1], mode="full")
        at = np.unravel_index(np.argmax(match), match.shape)
        score = float(match[at] / mesh_plan.sum())
        if best is None or score > best[0]:
            offset = (np.array(at) - (np.array(shape) - 1)) * PLAN_CELL_M + lo - corner
            best = (score, np.radians(degrees), np.r_[offset, rise])
    plan_score, yaw, shift = best
    for reach in ICP_REACHES_M:
        for _ in range(20):
            distance, index = tree.query(source @ _turn_z(yaw).T + shift)
            near = distance < reach
            if near.sum() < 100:
                break
            src, dst = source[near], target[index[near]]
            a, b = src[:, :2] - src[:, :2].mean(0), dst[:, :2] - dst[:, :2].mean(0)
            h = a.T @ b
            yaw = float(np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]))
            shift = dst.mean(0) - src.mean(0) @ _turn_z(yaw).T
    distance, _ = tree.query(source @ _turn_z(yaw).T + shift)
    mesh_to_laser = np.eye(4)
    mesh_to_laser[:3, :3], mesh_to_laser[:3, 3] = _turn_z(yaw), shift
    return {"laser_to_arkitscenes": np.linalg.inv(mesh_to_laser).tolist(),
            "within_5cm": round(float(np.mean(distance < 0.05)), 4), "median_m": round(float(np.median(distance)), 4),
            "plan_score": round(plan_score, 3)}


def project_points(points: np.ndarray, view: View, grid: tuple[int, int]) -> np.ndarray:
    """Points (in ARKit's world, as the view) as a depth map on `grid` (width, height): each cell the nearest point
    landing in it, inf where none. A sparse cloud lets far points show through gaps between near ones, so callers
    compare only where the other reference also has depth."""
    pixels, depth = view.project(points)
    width, height = grid
    u = np.floor(pixels[:, 0] * width / view.size[0]).astype(int)
    v = np.floor(pixels[:, 1] * height / view.size[1]).astype(int)
    keep = (depth > 0.1) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    out = np.full((height, width), np.inf)
    np.minimum.at(out, (v[keep], u[keep]), depth[keep])
    return out


def assign_roles(folders: list[Path], rule: RoleRule, path: Path | None = None, redraw: bool = False) -> dict:
    """Choose shot roles by `rule` for each video in `folders` that has none yet, and write them, provisional, to
    `SHOT_ROLES`, leaving every video already there as it is: val's videos are added beside dev's without moving
    dev's inputs and references. A different rule redraws every video named (`redraw`), only while not frozen; a
    frozen file only ever gains videos, by its own rule."""
    path = path or SHOT_ROLES
    record = json.loads(path.read_text()) if path.exists() else {"rule": asdict(rule), "frozen": False, "videos": {}}
    if record["rule"] != asdict(rule):
        if record.get("frozen"):
            raise SystemExit(f"{path} is frozen with rule {record['rule']}: shot roles are never redrawn")
        if not redraw:
            raise SystemExit(f"{path} was drawn with rule {record['rule']}; a new rule redraws only with redraw")
        record = {"rule": asdict(rule), "frozen": False, "videos": {}}
    for folder in folders:
        recording = Recording(folder, sky=sky_of(Path(folder).name))
        if recording.video_id not in record["videos"]:
            record["videos"][recording.video_id] = choose_roles(recording, rule)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record


def import_recording(recording: Recording, runs: Path = Path("runs"), condition: str = "photo",
                     seed_offset: int = 0) -> list[Path]:
    """A run folder for each of the recording's input shots: the upright frame as `photo.jpg`, carrying its
    35mm-equivalent focal length as a phone photo does, and `run.json` naming the recording, the frame and the
    condition. The run gets the rest only through `capture.inputs`."""
    from datetime import datetime

    from aomma.data.capture import CONDITIONS, focal_35mm
    from aomma.provenance import note_source

    if condition not in CONDITIONS:
        raise SystemExit(f"unknown condition {condition!r}")
    shots = [s for s in recording.shots if s.role == "input"]
    if not shots:
        raise SystemExit(f"{recording.name} has no input shots: assign roles first")
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    made = []
    for shot in shots:
        run_dir = runs / f"{stamp}-arkitscenes-{recording.video_id}-{shot.name}-{condition}"
        run_dir.mkdir(parents=True)
        photo = recording.photo(shot)
        exif = Image.Exif()
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = round(focal_35mm(shot.k[0, 0], *shot.size))
        photo.save(run_dir / "photo.jpg", quality=95, exif=exif)
        note_source(run_dir, run_dir / "photo.jpg", scan=str(recording.folder), shot=shot.name, condition=condition,
                    dataset="arkitscenes", **({"seed_offset": seed_offset} if seed_offset else {}))
        made.append(run_dir)
    return made


def import_venue(recording: Recording, runs: Path = Path("runs"), condition: str = "dense") -> Path:
    """One run for the whole recording under a per-venue condition (`capture.PER_VENUE`): `run.json` names the
    recording and the condition, no shot and no photo; the run gets its frames only through `capture.inputs`.
    Refused until the recording's keyframes are drawn and its poses pass the audit, which `inputs` would refuse
    later anyway."""
    from aomma.data.capture import CONDITIONS, PER_VENUE, start_venue_run
    from aomma.data.keyframes import association, given

    if condition not in PER_VENUE:
        raise SystemExit(f"{condition!r} is a run per input shot: import_recording")
    given(recording)
    if "association" in CONDITIONS[condition]:
        association(recording)
    return start_venue_run(recording, runs, condition, f"arkitscenes-{recording.video_id}", "arkitscenes")


DERIVED = DOWNLOADS / "derived"
# A projected laser cell is kept only if it is within this of the nearest depth in its neighbourhood: a sparse cloud
# lets far points show through gaps between near ones, and those cells would score a right scene wrong.
SHOW_THROUGH_M = 0.05
SHOW_THROUGH_WINDOW = 5


def without_show_through(depth: np.ndarray) -> np.ndarray:
    """A projected depth map with the cells that show through a nearer surface set to inf."""
    from scipy.ndimage import minimum_filter

    nearest = minimum_filter(depth, size=SHOW_THROUGH_WINDOW, mode="nearest")
    return np.where(depth <= nearest + SHOW_THROUGH_M, depth, np.inf)


def cloud_reference(recording: Recording, clouds: Path, views: list[View], every: int = 2) -> dict:
    """The second laser reference for a recording: its venue's laser scans, registered by us to the ARKit trajectory
    (`register_laser`), projected into each of `views` on the laser grid, show-through removed. Writes
    `<derived>/<video>/registration.json` and `cloud_depth/<view>.npy` (metres, inf where none; float32), and returns
    the registration. The scans themselves can then be deleted: what is kept carries their ids and the date."""
    from datetime import date

    from aomma.data.capture import Y_UP_TO_Z_UP

    scans = sorted(clouds.glob("*.ply"))
    if not scans:
        raise SystemExit(f"no laser scans in {clouds}")
    readings = scan_readings(scans)
    laser = np.concatenate([read_cloud(s, every, readings[s.stem]["posed"]) for s in scans])
    found = register_laser(laser[::25], recording.surface.vertices @ Y_UP_TO_Z_UP[:3, :3].T)
    found["readings"] = readings
    to_world = np.linalg.inv(Y_UP_TO_Z_UP) @ np.array(found["laser_to_arkitscenes"])  # laser frame -> ARKit's y-up
    points = laser @ to_world[:3, :3].T + to_world[:3, 3]
    out = DERIVED / recording.video_id
    (out / "cloud_depth").mkdir(parents=True, exist_ok=True)
    for view in views:
        grid = (LASER_GRID_SIDE[0], LASER_GRID_SIDE[1]) if view.size[0] >= view.size[1] else (LASER_GRID_SIDE[1], LASER_GRID_SIDE[0])
        depth = without_show_through(project_points(points, view, grid))
        np.save(out / "cloud_depth" / f"{view.name}.npy", depth.astype(np.float32))
    found |= {"scans": [s.stem for s in scans], "every": every, "fetched": str(date.fromtimestamp(scans[0].stat().st_mtime)),
              "made": str(date.today()), "views": [v.name for v in views]}
    (out / "registration.json").write_text(json.dumps(found, indent=1) + "\n")
    return found


CLOUD_FLAGGED = DATA / "cloud-flagged.json"


@dataclass(frozen=True)
class CloudFlag:
    """A venue whose cloud reference disagrees with Apple's beyond what the audit showed, held back until investigated."""
    visit: str
    video: str
    measured: str
    todo: str


def cloud_flags(path: Path = CLOUD_FLAGGED) -> dict[str, CloudFlag]:
    """The flagged venues by visit id (`cloud-flagged.json`); empty if the file is absent."""
    if not path.exists():
        return {}
    return {f["visit"]: CloudFlag(**f) for f in json.loads(path.read_text())["venues"]}


def cloud_depth(video_id: str, view_name: str, derived: Path = DERIVED,
                flags_path: Path = CLOUD_FLAGGED) -> np.ndarray | None:
    """The cloud reference's depth for one view (metres, inf where none), or None where there is none or its venue is
    flagged: a flagged venue's reference disagrees with Apple's by up to 1.5 m on some frames, so it is never served."""
    if any(f.video == video_id for f in cloud_flags(flags_path).values()):
        return None
    path = derived / video_id / "cloud_depth" / f"{view_name}.npy"
    return np.load(path) if path.exists() else None


# The laser grid, landscape (width, height); a portrait frame's is the other way round.
LASER_GRID_SIDE = (480, 360)
