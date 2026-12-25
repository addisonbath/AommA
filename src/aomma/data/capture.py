"""Turn an AommACapture scan into runs: one per input shot, seeded with the photo alone, or under a per-venue
condition (`PER_VENUE`) one for the whole scan.

What the capture measured for each shot, input or reference, goes to
`refs/<scan>/<shot>/`, out of the runs, for scorers only.
`reference.json` holds it in that shot's camera frame (ARKit axes, as in
`points.npy`: x right, y up, looking down -z): RoomPlan's floor, walls, doors,
windows, openings and objects; the camera's height above the floor; the
intrinsics; and the LiDAR depth (`reference_depth.npy`, metres, with ARKit's
confidence in `reference_conf.npy`). A reference shot gets no run. From contract 0.10 the app leaves the roles to us: `scanroles` chooses them.

A run takes capture data only through `inputs`, and only what its condition allows.

Two sources share one interface (`Capture`), in ARKit's conventions whatever the source: our own scans (`Scan`, an
AommACapture folder) and ARKitScenes' recordings (`arkitscenes.Recording`), turned into ARKit's axes as they are read.
Chapter 2 reads a scan only for what it holds (`contents`), never by its version alone.
"""

import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from aomma.provenance import note_source
from aomma.stages.image import _FULL_FRAME_DIAGONAL_MM

# RoomPlan's kinds of surface and object, as keyed in rooms.json.
KINDS = ("floors", "walls", "doors", "windows", "openings", "objects")

REFS = Path("refs")
# ARKit's confidence in a LiDAR depth it is sure of.
LIDAR_SURE = 2
REFERENCE_FILES = ("reference.json", "reference_depth.npy", "reference_conf.npy")

# What each condition may give a run. Only those with
# a loader in `inputs` can be run so far.
CONDITIONS = {
    # A phone records gravity with every photo, so a photo run may know which way is down (the user, 6 Dec): the
    # world's up in the camera's axes, and nothing else of the pose (no position, no heading).
    "photo": ("gravity",),
    "depth": ("depth", "pose"),
    "shots": ("shots", "depth", "pose"),
    "dense": ("shots", "depth", "pose", "keyframes"),
    # `dense`, and more frames of the same walk for the instance stage to match masks across views (`association`,
    # `data.keyframes.association`): never fused, never shown to the VLM, never in the seen set or the score. Whether
    # a phone app should record the whole walk depends on what these frames are worth.
    "dense+assoc": ("shots", "depth", "pose", "keyframes", "association"),
    # Chapter 2's input ladder: `photo`, `depth`, then the fused mesh, then everything the scan holds.
    "depth+mesh": ("depth", "pose", "mesh"),
    "scan": ("shots", "depth", "pose", "keyframes", "mesh"),
    # The whole walk but a reserve chosen to cost the run little (`data.walk`): the inputs and every frame near no
    # reference, all fused. Its references and given frames come from the walk's own draw, not the shot roles'.
    "walk": ("shots", "depth", "pose", "keyframes"),
}

# Conditions whose run is the whole venue, given every frame the condition allows, rather than one shot: a venue gets
# one run, its manifest names no shot, and its world is the scan's turned +z up (`VENUE_RUN_TO_SCAN`).
PER_VENUE = ("dense", "dense+assoc", "scan", "walk")
# Per-venue conditions whose seen set (`specs/score.md`) is the input shots and the given keyframes: what was fused.
# Association frames give no measurement of their own, so `dense+assoc` is scored as `dense` is.
SEEN_AS_DENSE = ("dense", "dense+assoc", "walk")
# Which draw of references and given frames a condition reads: "drawn", the shot roles and 20 drawn keyframes
# (`data.keyframes`), or "walk" (`data.walk`). A capture opened for a run carries its protocol, so every scorer that
# asks it for its references or its given frames gets the run's own.
PROTOCOLS = {"walk": "walk"}


def protocol_of(condition: str | None) -> str:
    """The draw a condition's runs are given and scored by (`PROTOCOLS`); "drawn" unless it says otherwise."""
    return PROTOCOLS.get(condition or "", "drawn")

# The contract version from which a scan's poses are in ARKit's final world map. Before it shots sat several
# centimetres apart (Living3 006: 6.2 cm), enough to score right runs wrong at held-back views.
FINAL_POSES_FROM = (0, 7)


def _matrix(values: list[float]) -> np.ndarray:
    """A 4x4 transform from ARKit's column-major list."""
    return np.array(values, float).reshape(4, 4).T


# ARKit's world (+y up) turned to the runs' (+z up): x stays, ARKit's -z is +y.
Y_UP_TO_Z_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
# A per-venue run's world in its scan's: the same place, turned back to +y up. Fixed, since no camera anchors it.
VENUE_RUN_TO_SCAN = np.linalg.inv(Y_UP_TO_Z_UP)


@dataclass
class View:
    """One camera of a scan, a shot or a keyframe, in the scan's world (ARKit's: +y up, metres).

    Camera axes are ARKit's, as in `points.npy`: x right, y up, looking down -z.
    """

    name: str
    kind: str  # "shot", "keyframe", or "stream" (a frame of a scan's dense stream)
    role: str | None  # a shot's "input" or "reference"; None for a keyframe
    label: str
    camera_to_world: np.ndarray
    # The pose of the frame the LiDAR depth came from, which may differ from the image's.
    depth_to_world: np.ndarray
    k: np.ndarray  # 3x3, in pixels of the image
    size: tuple[int, int]  # the image's (width, height)
    depth_size: tuple[int, int] | None  # the LiDAR map's (width, height); None if it has none
    image: Path
    info: dict = field(repr=False)

    @property
    def intrinsics(self) -> dict:
        """fx, fy, cx, cy at the image's width x height, as `inputs` hands them out."""
        return {"fx": self.k[0, 0], "fy": self.k[1, 1], "cx": self.k[0, 2], "cy": self.k[1, 2],
                "width": self.size[0], "height": self.size[1]}

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) as image pixels (N, 2; x across, y down, 0.5 the first pixel's centre) and their depth along the
        camera's axis (N; positive in front)."""
        camera = to_frame(points, np.linalg.inv(self.camera_to_world))
        depth = -camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.c_[self.k[0, 0] * camera[:, 0] / depth + self.k[0, 2], -self.k[1, 1] * camera[:, 1] / depth + self.k[1, 2]]
        return pixels, depth

    def distance_to(self, other: "View") -> tuple[float, float]:
        """How far this camera is from `other`: metres between them, and degrees between the ways they look."""
        apart = float(np.linalg.norm(self.camera_to_world[:3, 3] - other.camera_to_world[:3, 3]))
        cos = float(np.clip(-self.camera_to_world[:3, 2] @ -other.camera_to_world[:3, 2], -1, 1))
        return apart, math.degrees(math.acos(cos))


def to_frame(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """(..., 3) points moved by a 4x4 transform."""
    return points @ transform[:3, :3].T + transform[:3, 3]


@dataclass
class Mesh:
    """A scan's fused mesh in its world (ARKit's axes, metres): triangles, with per-face class and coverage where the
    source has them (`SurfaceClass` numbering of the scan contract; coverage 0 never measured to 1 well measured)."""

    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (F, 3) indices into vertices
    classification: np.ndarray | None = None  # (F,)
    coverage: np.ndarray | None = None  # (F,)


class Capture:
    """What every source gives, in ARKit's conventions: views (shots with roles, keyframes), their LiDAR depth, the
    fused mesh. Sources supply `shots`, `keyframes`, `depth` and `surface`; the rest is shared.

    For scorers and checks, never for stages: a run gets capture data only through `inputs`.
    """

    name: str
    source: str  # "aommacapture" or "arkitscenes"
    # Which draw its roles and given frames come from (`PROTOCOLS`); set by `open_capture`.
    protocol: str = "drawn"

    @property
    def shots(self) -> list[View]:
        raise NotImplementedError

    @property
    def keyframes(self) -> list[View]:
        raise NotImplementedError

    @property
    def stream(self) -> list[View]:
        """The frames of a dense stream (one of our scans from contract 0.12); none for other sources."""
        return []

    @property
    def surface(self) -> Mesh:
        raise NotImplementedError

    def depth(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def shot(self, name: str) -> View:
        [found] = [s for s in self.shots if s.name == name]
        return found

    def view(self, name: str) -> View:
        """A shot or keyframe by name: an ARKitScenes run's input is a frame, a shot only once roles are frozen."""
        [found] = [v for v in self.shots + self.keyframes if v.name == name]
        return found

    @property
    def mesh(self) -> np.ndarray:
        """The mesh's vertices (N, 3), in the scan's world."""
        return self.surface.vertices

    def lidar_world(self, view: View, confidence: int = LIDAR_SURE) -> tuple[np.ndarray, np.ndarray]:
        """The view's LiDAR as world points (N, 3), each from its pixel's centre and moved by the depth frame's pose, and
        which pixels they are (N, 2: row, column). Only those of ARKit's `confidence` or more (by default, those it is sure of)."""
        depth, conf = self.depth(view)
        keep = np.isfinite(depth) & (depth > 0) & (conf >= confidence)
        rows, cols = np.nonzero(keep)
        width, height = view.size
        x = ((cols + 0.5) * width / depth.shape[1] - view.k[0, 2]) / view.k[0, 0]
        y = -((rows + 0.5) * height / depth.shape[0] - view.k[1, 2]) / view.k[1, 1]
        d = depth[keep]
        return to_frame(np.stack([x * d, y * d, -d], -1), view.depth_to_world), np.c_[rows, cols]

    def depth_at(self, view: View, pixels: np.ndarray, sure: bool = True) -> np.ndarray:
        """The LiDAR's depth at image `pixels` (N, 2, as `View.project` gives them), interpolated between the map's pixel
        centres; NaN outside the image, and with `sure`, where any of the four it is taken from is unsure."""
        depth, conf = self.depth(view)
        return depth_at(depth, conf, view.size, pixels, sure)

    def upsampled_depth(self, view: View, size: tuple[int, int] | None = None, sure: bool = True) -> np.ndarray:
        """The LiDAR's depth as a (height, width) map at `size` (the image's by default), interpolated as `depth_at` does."""
        depth, conf = self.depth(view)
        return upsampled_depth(depth, conf, view.size, size, sure)


def depth_at(depth: np.ndarray, conf: np.ndarray, image_size: tuple[int, int], pixels: np.ndarray,
             sure: bool = True) -> np.ndarray:
    """A LiDAR map's depth at image `pixels` (N, 2, in an image of `image_size`, width x height), interpolated between
    the map's pixel centres; NaN outside the image, and with `sure`, where any of the four it is taken from is unsure."""
    rows, cols = depth.shape
    x = pixels[:, 0] * cols / image_size[0] - 0.5
    y = pixels[:, 1] * rows / image_size[1] - 0.5
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= cols - 1) & (y <= rows - 1)
    out = np.full(len(pixels), np.nan)
    x, y = x[inside], y[inside]
    x0, y0 = np.minimum(x.astype(int), cols - 2), np.minimum(y.astype(int), rows - 2)
    fx, fy = x - x0, y - y0
    corners = [(y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)]
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    value = sum(w * depth[r, c] for w, (r, c) in zip(weights, corners))
    if sure:
        unsure = np.any([conf[r, c] != LIDAR_SURE for r, c in corners], axis=0)
        value = np.where(unsure, np.nan, value)
    out[inside] = value
    return out


def upsampled_depth(depth: np.ndarray, conf: np.ndarray, image_size: tuple[int, int],
                    size: tuple[int, int] | None = None, sure: bool = True) -> np.ndarray:
    """A LiDAR map's depth as a (height, width) map at `size` (the image's, `image_size`, by default), interpolated as
    `depth_at` does."""
    width, height = size or image_size
    v, u = np.mgrid[0:height, 0:width]
    pixels = np.c_[(u.ravel() + 0.5) * image_size[0] / width, (v.ravel() + 0.5) * image_size[1] / height]
    return depth_at(depth, conf, image_size, pixels, sure).reshape(height, width)


class Scan(Capture):
    """A whole AommACapture scan in its world frame: the shots with their roles, the keyframes, RoomPlan's room and the
    LiDAR mesh, each read when first asked for (scan-contract.md in AommACapture)."""

    source = "aommacapture"

    def __init__(self, folder: Path, refs: Path = REFS, stream_cache: Path | None = None):
        from aomma.data.stream import CACHE

        self.folder = Path(folder)
        self.name = self.folder.name
        # Where the roles we chose for its "auto" shots are (`scanroles`), beside the scan's references.
        self.refs = Path(refs)
        # Where its stream's video is unpacked into frames (`data.stream.unpack`).
        self.stream_cache = Path(stream_cache) if stream_cache is not None else CACHE

    @cached_property
    def capture(self) -> dict:
        path = self.folder / "capture.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @cached_property
    def shots(self) -> list[View]:  # type: ignore[override]
        """Every shot; one from before the app wrote roles is an input. One whose role the app left to us (contract
        0.10, "auto") has the role chosen for it (`scanroles`), or stays "auto", neither input nor reference, until
        one is chosen."""
        from aomma.data.scanroles import AUTO, roles_path

        entries = json.loads((self.folder / "shots" / "shots.json").read_text())
        path = roles_path(self.name, self.refs)
        chosen = json.loads(path.read_text())["shots"] if path.exists() else {}
        entries = [e | {"role": chosen[e["name"]]["role"], "appRole": AUTO}
                   if e.get("role") == AUTO and e["name"] in chosen else e for e in entries]
        if self.protocol == "walk":
            # Under the walk its draw says which shots are references; the rest are given, or used for neither.
            from aomma.data import walk

            entry = walk.entry_of(self.name, walk.path_for(self, self.refs))
            if entry is None:
                raise SystemExit(f"{self.name}: its walk is not drawn yet (`aomma walk-draw --scan`)")
            role = {n: "input" for n in entry["inputs"]} | {n: "given" for n in entry["given"]} \
                | {n: "reference" for n in entry["references"]}
            entries = [e | {"role": role.get(e["name"], "unused"), "shotRole": e.get("role")} for e in entries]
            # A stream frame the draw held back is a reference shot, so the scorers find it among the shots; its photo
            # and depth stay the stream's (`photo`, `depth`).
            held = set(entry["references"])
            streamed = [self._view(v.info | {"role": "reference"}, "shot", v.image.parent)
                        for v in self.stream if v.name in held]
            return [self._view(s, "shot", self.folder / "shots") for s in entries] + streamed
        return [self._view(s, "shot", self.folder / "shots") for s in entries]

    @cached_property
    def keyframes(self) -> list[View]:  # type: ignore[override]
        path = self.folder / "frames" / "frames.json"
        return [self._view(f, "keyframe", path.parent) for f in json.loads(path.read_text())] if path.exists() else []

    @cached_property
    def stream_meta(self) -> dict:
        """`stream/stream.json` (contract 0.12), or empty for a scan without a stream."""
        path = self.folder / "stream" / "stream.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @cached_property
    def stream(self) -> list[View]:
        """The dense stream's frames (contract 0.12), kind "stream", in the order taken; empty for a scan without one.
        Named `stream-<nnnnnn>`, apart from the keyframes. Each photo is the frame unpacked from the video
        (`data.stream.unpack`, made once); depth and confidence are the frame's PNGs (`depth`)."""
        from aomma.data.stream import folder_of, frame_name

        frames = folder_of(self.name, self.stream_cache)
        views = []
        for entry in self.stream_meta.get("frames", []):
            name = frame_name(entry)
            view = self._view(entry | {"name": name, "streamName": entry["name"]}, "stream", frames)
            views.append(view)
        return views

    @cached_property
    def room(self) -> dict:
        """RoomPlan's room, as rooms.json has it; a scan of several rooms is refused. From contract 0.8 there is no
        RoomPlan pass and no rooms.json: such a scan's room is empty."""
        if not (self.folder / "rooms.json").exists():
            return {}
        rooms = json.loads((self.folder / "rooms.json").read_text())
        if len(rooms) != 1:
            raise SystemExit(f"{self.folder} has {len(rooms)} rooms; one is handled")
        return rooms[0]

    def photo(self, view: View) -> Image.Image:
        """The view's colour image, as the app wrote it: its intrinsics and pose are the image's own, so it needs no
        turning (an ARKitScenes venue's does). A stream frame's is the frame unpacked from the video, upright and in
        sRGB as the keyframes' are; refused until the scan's stream is unpacked."""
        if "streamName" in view.info and not view.image.exists():
            raise SystemExit(f"{self.name}: its stream is not unpacked yet (`aomma stream-unpack {self.folder}`)")
        return Image.open(view.image).convert("RGB")

    @cached_property
    def diagnostics(self) -> dict:
        path = self.folder / "diagnostics.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @cached_property
    def surface(self) -> Mesh:  # type: ignore[override]
        """The LiDAR mesh (`mesh.usda`), its chunks joined, with each face's class and coverage where written."""
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(self.folder / "mesh.usda"))
        vertices, faces, classes, coverage = [], [], [], []
        offset = 0
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.array(mesh.GetPointsAttr().Get(), float).reshape(-1, 3)
            matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get() or [], int)
            if counts.size and np.any(counts != 3):
                raise ValueError(f"{self.name}: {prim.GetPath()} has faces that are not triangles")
            indices = np.array(mesh.GetFaceVertexIndicesAttr().Get() or [], int).reshape(-1, 3)
            primvars = UsdGeom.PrimvarsAPI(prim)
            for name, into in (("aomma:classification", classes), ("aomma:coverage", coverage)):
                primvar = primvars.GetPrimvar(name)
                into.append(np.array(primvar.Get(), float) if primvar and primvar.Get() is not None else None)
            vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
            faces.append(indices + offset)
            offset += len(points)

        def joined(parts: list) -> np.ndarray | None:
            return np.concatenate(parts) if parts and all(p is not None for p in parts) else None

        classification = joined(classes)
        return Mesh(np.concatenate(vertices) if vertices else np.zeros((0, 3)),
                    np.concatenate(faces) if faces else np.zeros((0, 3), int),
                    None if classification is None else classification.astype(int), joined(coverage))

    @staticmethod
    def _view(entry: dict, kind: str, folder: Path) -> View:
        camera_to_world = _matrix(entry["transform"])
        return View(
            name=entry["name"], kind=kind, role=entry.get("role", "input") if kind == "shot" else None,
            label=entry.get("label", ""), camera_to_world=camera_to_world,
            depth_to_world=_matrix(entry["depthTransform"]) if "depthTransform" in entry else camera_to_world,
            k=np.array(entry["intrinsics"], float).reshape(3, 3).T, size=tuple(entry["imageSize"]),
            depth_size=tuple(entry["depthSize"]) if entry.get("depthSize") else None,
            image=folder / f"{entry['name']}.jpg", info=entry,
        )

    def depth(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """The view's LiDAR depth (metres, along the camera's axis) and ARKit's confidence in it (0-2), at the map's own size."""
        if view.depth_size is None:
            raise ValueError(f"{self.name} {view.kind} {view.name} has no depth")
        width, height = view.depth_size
        if "streamName" in view.info:  # a stream frame, or one held back as a reference shot under the walk
            # The stream's maps are PNGs, upright: depth in units of `depthScale` (millimetres), 0 where none.
            stem = self.folder / "stream" / view.info["streamName"]
            depth = np.asarray(Image.open(f"{stem}.depth.png"), np.float32) * self.stream_meta["depthScale"]
            conf = np.asarray(Image.open(f"{stem}.conf.png"), np.uint8)
            if depth.shape != (height, width) or conf.shape != (height, width):
                raise ValueError(f"{self.name} {view.name}: maps of {depth.shape}, its entry says {height}x{width}")
            return depth, conf
        stem = view.image.with_suffix("")
        depth = np.fromfile(f"{stem}.depth", "<f4").reshape(height, width)
        conf = np.fromfile(f"{stem}.conf", "u1").reshape(height, width)
        return depth, conf


@dataclass
class Contents:
    """What a scan holds that chapter 2 relies on. A scan is judged by these, not by its version alone."""

    source: str
    version: str
    keyframes_with_depth: int
    input_shots: int
    reference_shots: int
    final_poses: bool  # every pose in the session's final world map (contract 0.7's anchors)
    mesh_faces: int
    mesh_classified: bool
    mesh_coverage: bool
    # Frames of the dense stream with depth (contract 0.12); 0 for a source or scan without one.
    stream_with_depth: int = 0

    @property
    def missing(self) -> list[str]:
        gaps = []
        if not self.keyframes_with_depth:
            gaps.append("keyframes with depth")
        if not self.final_poses:
            gaps.append("poses in the final world map")
        if not self.mesh_faces:
            gaps.append("a mesh")
        if not self.input_shots:
            gaps.append("input shots")
        if not self.reference_shots:
            gaps.append("reference shots")
        return gaps

    @property
    def ok(self) -> bool:
        return not self.missing


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def open_capture(folder: Path, protocol: str = "drawn") -> Capture:
    """The capture in `folder`, whichever source made it: an ARKitScenes video (it has a `lowres_wide.traj`) or an
    AommACapture scan, with its roles and given frames from `protocol`'s draw (`PROTOCOLS`)."""
    folder = Path(folder)
    if (folder / "lowres_wide.traj").exists():
        from aomma.data.arkitscenes import open_recording

        return open_recording(folder, protocol=protocol)
    if protocol not in ("drawn", "walk"):
        raise ValueError(f"unknown protocol {protocol!r}")
    scan = Scan(folder)
    scan.protocol = protocol
    return scan


def open_run_capture(run_dir: Path) -> Capture:
    """The capture a run was made from, opened under the run's condition's protocol (`protocol_of`)."""
    manifest = _manifest(run_dir)
    return open_capture(Path(manifest["scan"]), protocol_of(manifest.get("condition")))


def contents(scan: Capture) -> Contents:
    """What a capture holds, read from its files. For an AommACapture scan, final poses need contract 0.7 and every
    pose corrected by its anchor: a pose ARKit never corrected may sit centimetres off the others."""
    from aomma.data.scanapi import scan_manifest

    if scan.source == "arkitscenes":
        from aomma.data.arkitscenes import contents as recording_contents

        return recording_contents(scan)

    version = scan_manifest(scan.folder)["contractVersion"]
    views = scan.shots + scan.keyframes + scan.stream
    final = _version(version) >= FINAL_POSES_FROM and all(v.info.get("poseSource") == "anchor" for v in views)
    try:
        surface = scan.surface
    except Exception:  # noqa: BLE001 - no mesh, or one USD can't read: either way the scan has none to give
        surface = Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))
    return Contents(
        source=scan.source, version=version,
        keyframes_with_depth=sum(1 for k in scan.keyframes if k.depth_size),
        input_shots=sum(1 for s in scan.shots if s.role == "input"),
        reference_shots=sum(1 for s in scan.shots if s.role == "reference"),
        final_poses=final, mesh_faces=len(surface.faces),
        mesh_classified=surface.classification is not None, mesh_coverage=surface.coverage is not None,
        stream_with_depth=sum(1 for v in scan.stream if v.depth_size),
    )


# What a condition needs beyond the shot itself: one that reads the mesh or the other views needs a scan whose
# contents pass, or it would build on poses that disagree with the mesh.
NEEDS_CONTENTS = ("mesh", "keyframes", "shots")


def _in_camera(element: dict, world_to_camera: np.ndarray) -> dict:
    """A RoomPlan surface or object moved into the camera frame, transform written row-major."""
    transform = world_to_camera @ _matrix(element["transform"])
    out = {
        "id": element["identifier"],
        "category": next(iter(element["category"])),
        "attributes": element.get("attributes", {}),
        "parent": element.get("parentIdentifier"),
        "confidence": next(iter(element["confidence"])),
        "dimensions": element["dimensions"],
        "transform": transform.round(5).tolist(),
    }
    if element.get("polygonCorners"):
        corners = np.c_[np.array(element["polygonCorners"], float), np.ones(len(element["polygonCorners"]))]
        out["polygon"] = (transform @ corners.T).T[:, :3].round(4).tolist()
    return out


def focal_35mm(fx: float, width: int, height: int) -> float:
    """The 35mm-equivalent focal length of a camera with focal length `fx` pixels on a `width` x `height` image."""
    return fx * _FULL_FRAME_DIAGONAL_MM / math.hypot(width, height)


def reference(shot: dict, room: dict) -> dict:
    """What the capture measured for one shot, in its camera frame."""
    camera_to_world = _matrix(shot["transform"])
    world_to_camera = np.linalg.inv(camera_to_world)
    width, height = shot["imageSize"]
    k = np.array(shot["intrinsics"], float).reshape(3, 3).T
    floor_y = _matrix(room["floors"][0]["transform"])[1, 3] if room.get("floors") else None
    depth_width, depth_height = shot["depthSize"]
    return {
        "shot": shot["name"],
        "label": shot.get("label", ""),
        "role": shot.get("role", "input"),
        "high_resolution": shot.get("highResolution"),
        "depth_gap_s": round(shot["timestamp"] - shot.get("depthTimestamp", shot["timestamp"]), 4),
        "intrinsics": {
            "width": width, "height": height,
            "fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2],
            "fov_x_deg": math.degrees(2 * math.atan(width / (2 * k[0, 0]))),
            "focal_35mm": focal_35mm(k[0, 0], width, height),
        },
        "camera_height_m": None if floor_y is None else camera_to_world[1, 3] - floor_y,
        # World up (ARKit +Y) as seen from the camera; the floor's normal.
        "up": world_to_camera[:3, 1].round(5).tolist(),
        "camera_to_world": camera_to_world.round(6).tolist(),
        "depth": {"file": "reference_depth.npy", "confidence": "reference_conf.npy",
                  "width": depth_width, "height": depth_height,
                  "scale": [depth_width / width, depth_height / height]},
        **{kind: [_in_camera(e, world_to_camera) for e in room.get(kind, [])] for kind in KINDS},
    }


def _room_name(scan: Path) -> str:
    """"Office" from "Scan-Office-1795028251"; else the folder's name."""
    parts = scan.name.split("-")
    return "-".join(parts[1:-1]) if len(parts) > 2 and parts[0] == "Scan" and parts[-1].isdigit() else scan.name


LEFT_OUT_FILE = "left_out.json"


@dataclass
class LeftOutView:
    """A frame a per-venue run is not given, and why."""

    name: str
    kind: str  # "input" or "keyframe", as `GivenFrame.kind`
    why: str


@dataclass
class LeftOut:
    """The frames a per-venue run of one of our scans leaves out (`left_out.json` in the run): a view whose pose failed
    gate 0, or an input shot that failed the scan check, would hand the stages a frame that disagrees with the rest.
    Written at import; `inputs` reads it back and never gives these frames."""

    views: list[LeftOutView] = field(default_factory=list)

    def write(self, run_dir: Path) -> None:
        (run_dir / LEFT_OUT_FILE).write_text(json.dumps({"views": [asdict(v) for v in self.views]}, indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "LeftOut":
        path = run_dir / LEFT_OUT_FILE
        if not path.exists():
            return cls()
        return cls([LeftOutView(**v) for v in json.loads(path.read_text())["views"]])

    def names(self, kind: str) -> set[str]:
        return {v.name for v in self.views if v.kind == kind}


def start_venue_run(capture: Capture, runs: Path, condition: str, name: str, dataset: str) -> Path:
    """A per-venue run's folder, `<stamp>-<name>-<condition>`, with its manifest: the capture and the condition, no
    shot and no photo. Refused unless the capture holds what such a run relies on (`contents`), which `inputs` would
    refuse later anyway. Both sources' venue imports start their run here."""
    if condition not in PER_VENUE:
        raise SystemExit(f"{condition!r} is a run per input shot, not per venue")
    held = contents(capture)
    if not held.ok:
        raise SystemExit(f"{capture.name} lacks {', '.join(held.missing)}: no {condition} run")
    run_dir = runs / f"{datetime.now():%Y%m%d-%H%M%S}-{name}-{condition}"
    run_dir.mkdir(parents=True)
    note_source(run_dir, capture.folder, scan=str(capture.folder), condition=condition, dataset=dataset)
    return run_dir


def _checked_scan(scan: Path, refs: Path) -> tuple[Scan, dict]:
    """The scan with its shot roles chosen and its board's keyframes found (each once, then read back), and its check
    (`scancheck`); a scan that fails the check is refused. Every shot's reference is written under `refs`."""
    from aomma.data.scanapi import scan_manifest
    from aomma.data.scancheck import check_scan, describe, usable
    from aomma.data.scanroles import assign, board_keyframes, needs_roles

    try:
        scan_manifest(scan)
    except ValueError as error:
        raise SystemExit(f"{scan.name}: {error}; no runs made") from None
    whole = Scan(scan, refs)
    if needs_roles(whole):
        assign(whole, refs)
        whole = Scan(scan, refs)
    board_keyframes(whole, refs)
    check = check_scan(whole, refs)
    print("\n".join(describe(check)))
    if not usable(check):
        raise SystemExit(f"{scan.name} failed its check (refs/{scan.name}/scan_check.json): no runs made")
    room = whole.room
    for view in whole.shots:
        ref = reference(view.info, room)
        ref["scan"] = str(scan)
        ref_dir = refs / scan.name / view.name
        ref_dir.mkdir(parents=True, exist_ok=True)
        depth, conf = whole.depth(view)
        np.save(ref_dir / "reference_depth.npy", depth)
        np.save(ref_dir / "reference_conf.npy", conf)
        (ref_dir / "reference.json").write_text(json.dumps(ref, indent=2))
    return whole, check


def venue_views(whole: Scan, check: dict, refs: Path, condition: str) -> tuple[list[View], LeftOut]:
    """The views a per-venue run of the scan is given (its input shots, then its drawn keyframes, or under `walk` the
    walk's given frames), and those left out, each with why: a shot that failed the scan check (`check`) or whose pose
    failed gate 0. The import makes its run from these, and `aomma sam-cache --scan` asks SAM of the same frames, so
    that the frames whose masks are read are picked from one list. The draw must be made first."""
    from aomma.data.keyframes import given
    from aomma.data.scancheck import pose_failures

    if condition == "walk":
        from aomma.data import walk

        given_views = walk.given(whole, walk.path_for(whole, refs))
    else:
        given_views = given(whole, refs)
    pose_off = pose_failures(whole.name, refs)
    left = LeftOut()
    kept = []
    for kind, views in (("input", [s for s in whole.shots if s.role == "input"]), ("keyframe", given_views)):
        for view in views:
            # A shot is checked whatever it is given as: under the walk, shots are given beside the keyframes.
            shot_check = check["shots"].get(view.name) if view.kind == "shot" else None
            if shot_check is not None and not shot_check["ok"]:
                left.views.append(LeftOutView(view.name, kind, "scan check: " + "; ".join(shot_check["problems"])))
            elif view.kind == "shot" and view.name in pose_off:
                left.views.append(LeftOutView(view.name, kind, f"pose failed gate 0: {pose_off[view.name]}"))
            else:
                kept.append(view)
    return kept, left


def _import_venue(whole: Scan, check: dict, runs: Path, refs: Path, condition: str) -> Path:
    """One run for the whole scan under a per-venue condition. Its keyframes are drawn once and frozen
    (`keyframes.assign`), or under `walk` its walk (`walk.assign_scan`). A shot given to the run (an input, or under
    the walk any shot it gives) that failed the scan check or whose pose failed gate 0 is left out and named in its
    `left_out.json`; a run left with no frame is refused. Gate 0 judges shots only (`posecheck.check_poses`), so no
    keyframe has a verdict to leave it out by; the draw already keeps out keyframes showing the board."""
    from aomma.data.keyframes import assign

    if condition == "walk":
        from aomma.data import walk

        walk.assign_scan(whole, refs=refs)
    else:
        assign(whole, refs=refs)
    given, left = venue_views(whole, check, refs, condition)
    if not given:
        raise SystemExit(f"{whole.name}: every frame is left out ({len(left.views)}): no {condition} run")
    run_dir = start_venue_run(whole, runs, condition, whole.name, "aommacapture")
    left.write(run_dir)
    for view in left.views:
        print(f"{whole.name} {view.kind} {view.name} left out: {view.why}", flush=True)
    return run_dir


def import_capture(scan: Path, runs: Path = Path("runs"), refs: Path = REFS, seed_offset: int = 0,
                   condition: str = "photo") -> list[Path]:
    """Make a run folder for each input shot in `scan`, holding the photo and run.json, and every shot's reference under `refs`.

    A `seed_offset` other than 0 moves every model's seeds in the runs, for a second draw of the same shots. The
    `condition` (one of `CONDITIONS`) is written in each run.json; the run gets what it allows only through `inputs`.
    A run that is not `photo` is named with its condition, so the ladder's columns of one shot stay apart. A per-venue
    condition (`PER_VENUE`) makes one run for the whole scan instead (`_import_venue`).

    Shots from scans older than the shot roles count as input shots. Shots whose role the app left to us (contract
    0.10) get roles chosen once by `scanroles` (the board's shots and a seeded draw held back). The scan is checked first (`scancheck`):
    a scan that fails it gets no runs, and nor does an input shot that fails it. A shot whose pose failed gate 0 still
    gets its run when the condition gives no pose (a photo run); it is only noted, since its scores against the
    references are not to be trusted. Under a condition that gives the pose, the shot gets no run: the pose would be
    handed to the stages as measured.
    """
    if condition not in CONDITIONS:
        raise SystemExit(f"unknown condition {condition!r}")
    whole, check = _checked_scan(scan, refs)
    if condition in PER_VENUE:
        return [_import_venue(whole, check, runs, refs, condition)]
    from aomma.data.scancheck import pose_failures

    pose_off = pose_failures(scan.name, refs)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    made = []
    for view in whole.shots:
        shot = view.info
        if view.role != "input" or not check["shots"][shot["name"]]["ok"]:
            continue
        if shot["name"] in pose_off:
            if "pose" in CONDITIONS[condition]:
                print(f"{scan.name} {shot['name']} pose off (gate 0), and {condition!r} gives the pose: no run: "
                      f"{pose_off[shot['name']]}", flush=True)
                continue
            print(f"{scan.name} {shot['name']} pose off (gate 0; its scores are not to be trusted): {pose_off[shot['name']]}", flush=True)

        name = "-".join(filter(None, [_room_name(scan), shot["name"], shot.get("label", "").replace(" ", "_"),
                                      None if condition == "photo" else condition]))
        run_dir = runs / f"{stamp}-{name}"
        run_dir.mkdir(parents=True)
        # A phone photo carries its 35mm-equivalent focal length, a whole number of mm. Stills from
        # before the app wrote it get it added; later ones are copied as they are.
        still = scan / "shots" / f"{shot['name']}.jpg"
        photo = Image.open(still)
        exif = photo.getexif()
        if ExifTags.Base.FocalLengthIn35mmFilm in exif.get_ifd(ExifTags.IFD.Exif):
            shutil.copyfile(still, run_dir / "photo.jpg")
        else:
            exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = round(focal_35mm(view.k[0, 0], *view.size))
            photo.save(run_dir / "photo.jpg", quality=95, exif=exif)
        note_source(run_dir, run_dir / "photo.jpg", scan=str(scan), shot=shot["name"], condition=condition,
                    **({"seed_offset": seed_offset} if seed_offset else {}))
        made.append(run_dir)
    return made


@dataclass
class GivenFrame:
    """One frame a run is given under a condition with `shots` or `keyframes`: what the phone measured at that
    moment, in ARKit's world (+y up), and its photo on demand."""

    name: str
    kind: str  # "input" (an input shot) or "keyframe" (a drawn keyframe)
    camera_to_world: np.ndarray  # 4x4
    intrinsics: dict  # fx, fy, cx, cy at the photo's width x height, as `View.intrinsics`
    depth: np.ndarray  # metres, at the depth map's size
    conf: np.ndarray  # ARKit's confidence, 0-2
    _capture: "Capture"
    _view: View

    @property
    def size(self) -> tuple[int, int]:
        """The photo's (width, height), which `intrinsics` are given at."""
        return self.intrinsics["width"], self.intrinsics["height"]

    def upsampled_depth(self, size: tuple[int, int] | None = None, sure: bool = True) -> np.ndarray:
        """The frame's LiDAR depth as a (height, width) map at `size` (the photo's by default), as
        `Capture.upsampled_depth` gives it."""
        return upsampled_depth(self.depth, self.conf, self.size, size, sure)

    def photo(self):
        """The frame's colour image, upright (PIL)."""
        from PIL import Image

        return self._capture.photo(self._view) if hasattr(self._capture, "photo") else Image.open(self._view.image)


def _given(scan: "Capture", views: list[View], kind: str) -> list[GivenFrame]:
    found = []
    for view in views:
        depth, conf = scan.depth(view)
        found.append(GivenFrame(view.name, kind, view.camera_to_world, view.intrinsics, depth, conf, scan, view))
    return found


def _manifest(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    return json.loads(path.read_text()) if path.exists() else {}


def reference_dir(run_dir: Path, refs: Path = REFS) -> Path | None:
    """Where the references for `run_dir`'s shot are: under `refs`, or beside the run for one made before they moved; None if it has none."""
    manifest = _manifest(run_dir)
    if "scan" in manifest and (refs / Path(manifest["scan"]).name / manifest["shot"] / "reference.json").exists():
        return refs / Path(manifest["scan"]).name / manifest["shot"]
    return run_dir if (run_dir / "reference.json").exists() else None


def inputs(run_dir: Path) -> dict:
    """The capture data `run_dir`'s condition lets it use.

    `gravity`: `up`, the world's up (ARKit's +y) in the camera's axes, a unit vector: what the phone's motion sensors
    give with a photo.

    `depth`: the shot's LiDAR depth (metres) and ARKit confidence, at the depth map's size.
    `pose`: `camera_to_world` (4x4, ARKit's world, +y up) and `intrinsics` (fx, fy, cx, cy at the photo's width x height).
    `mesh`: `mesh`, the scan's fused mesh (`Mesh`, ARKit's world), only from a scan whose `contents` pass.
    `shots`, `keyframes`: `frames`, a `GivenFrame` per input shot of the scan and, with `keyframes`, per keyframe drawn
    for it (`data.keyframes`, frozen; refused if none is drawn yet). The per-shot keys above come only from a run
    made from one shot.
    `association`: `association`, a `GivenFrame` (kind "association") per frame of the capture's association draw
    (`data.keyframes.association`, frozen; refused if none is drawn yet), for matching masks across views only. They
    are never in `frames`, which every stage that fuses, asks the VLM or scores reads.
    """
    manifest = _manifest(run_dir)
    condition = manifest.get("condition", "photo")
    if condition not in CONDITIONS:
        raise SystemExit(f"{run_dir}: unknown condition {condition!r}")
    allowed = CONDITIONS[condition]
    if not allowed:
        return {}
    missing = set(allowed) - {"depth", "pose", "mesh", "gravity", "shots", "keyframes", "association"}
    if missing:
        raise SystemExit(f"{run_dir}: condition {condition!r} needs {', '.join(sorted(missing))}, which is not built yet")
    scan = open_capture(Path(manifest["scan"]), protocol_of(condition))
    if set(allowed) & set(NEEDS_CONTENTS):
        held = contents(scan)
        if not held.ok:
            raise SystemExit(f"{run_dir}: condition {condition!r} needs a scan with {', '.join(held.missing)}; "
                             f"{scan.name} (contract {held.version}) lacks them")
    found: dict = {}
    # Frames the import left out (a pose that failed gate 0, a shot that failed the scan check) are never given.
    left = LeftOut.read(run_dir)
    if "shots" in allowed:
        out = left.names("input")
        found["frames"] = _given(scan, [s for s in scan.shots if s.role == "input" and s.name not in out], "input")
    if "keyframes" in allowed:
        # Only the frozen draw, which never holds a keyframe showing the marker board or one near a reference.
        from aomma.data.keyframes import given

        out = left.names("keyframe")
        found["frames"] = found.get("frames", []) + _given(scan, [k for k in given(scan) if k.name not in out],
                                                           "keyframe")
    if "association" in allowed:
        from aomma.data.keyframes import association

        # A keyframe the import left out (its pose failed a gate) is left out here too.
        out = left.names("keyframe") | left.names("association")
        found["association"] = _given(scan, [k for k in association(scan) if k.name not in out], "association")
    if "mesh" in allowed:
        found["mesh"] = scan.surface
    if "shot" not in manifest:
        return found
    shot = scan.view(manifest["shot"])
    if "depth" in allowed:
        found["depth"], found["conf"] = scan.depth(shot)
    if "gravity" in allowed:
        up = np.linalg.inv(shot.camera_to_world)[:3, :3] @ np.array([0.0, 1.0, 0.0])
        found["up"] = up / np.linalg.norm(up)
    if "pose" in allowed:
        found["camera_to_world"] = shot.camera_to_world
        found["intrinsics"] = shot.intrinsics
    return found


def move_references(run_dirs: list[Path], refs: Path = REFS, apply: bool = False) -> list[str]:
    """Move references kept beside runs (from before `refs`) to `refs/<scan>/<shot>/`, noting the scan and shot in each run.json.

    Copies of one shot's run hold the same references; a copy whose differ from what `refs`
    already has is left as it is and reported. Says what it did, or with `apply` off, would do.
    """
    said = []
    for run_dir in run_dirs:
        if not (run_dir / "reference.json").exists():
            continue
        ref = json.loads((run_dir / "reference.json").read_text())
        target = refs / Path(ref["scan"]).name / ref["shot"]
        if (target / "reference.json").exists():
            same = all((run_dir / f).read_bytes() == (target / f).read_bytes() for f in REFERENCE_FILES)
            if not same:
                said.append(f"{run_dir}: differs from {target}; left as it is")
                continue
            said.append(f"{run_dir}: same as {target}; removed from the run")
        else:
            said.append(f"{run_dir} -> {target}")
        if not apply:
            continue
        target.mkdir(parents=True, exist_ok=True)
        for f in REFERENCE_FILES:
            if not (target / f).exists():
                shutil.copyfile(run_dir / f, target / f)
        manifest = _manifest(run_dir)
        manifest.setdefault("scan", ref["scan"])
        manifest.setdefault("shot", ref["shot"])
        manifest.setdefault("condition", "photo")
        (run_dir / "run.json").write_text(json.dumps(manifest))
        for f in REFERENCE_FILES:
            (run_dir / f).unlink()
    return said
