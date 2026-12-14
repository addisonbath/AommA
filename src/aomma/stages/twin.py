"""The twin a per-venue run builds: its shell's built cells and one box per thing, as the scene the end-to-end score
renders (`twin.usda`, `aomma e2e-score2 --scene twin.usda`).

The first end-to-end baseline is boxes, not generated models, so the twin is what the
earlier stages measured and nothing more: the shell's planes where cells were built (`stages.fusedshell`), and each
instance's box (`stages.shape`). An instance the meaning stage called part of the room (`room`: a stretch of wall,
a doorway, a beam the shell did not build) is left out: it is shell, and a box standing for it would be a thing where
there is none. Every other instance goes in, named or not, merged or not: it was measured.

With `ROOM_ONLY_IF_FLAT`, the meaning stage's `room` drops an instance only if its cells lie flat (within `FLAT_M`
across their best-fitting plane): a surface is the shell's, but an instance that stands out of any one plane is a thing
in the room whatever it is called. On the train rooms, 50 of 548 seen objects were lost to `room`
(lab/20261211-object-causes), among them real objects (a toilet-roll stand on 44358418).

The scene is +z up, metres, in the run's world, as every file the run holds.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from aomma.stages import fusedshell as S
from aomma.stages import shape as SH

TWIN_USD = "twin.usda"
TWIN_FILE = "twin.json"
# The kind (`stages.meaning`) that marks an instance as part of the room, not a thing in it.
ROOM = "room"
# Whether `room` drops only instances that lie flat; off until compared on the train rooms.
ROOM_ONLY_IF_FLAT = False
# An instance lies flat when its cells spread less than this across their best-fitting plane (between their 5th and
# 95th percentiles, so a few stray cells do not thicken it): the object measure's own limit for lying in the shell's
# plane (`scoring.objectkey.FLAT_M`), two 2 cm cells and the LiDAR's scatter.
FLAT_M = 0.05


@dataclass
class Twin:
    """What a twin holds: the shell's planes by kind, the instances boxed, and those left out, with why."""

    planes: dict[str, int]
    boxed: list[int] = field(default_factory=list)
    left_out: dict[str, list[int]] = field(default_factory=dict)
    # Instances called part of the room but boxed, as they do not lie flat (`ROOM_ONLY_IF_FLAT`).
    room_kept: list[int] = field(default_factory=list)

    def write(self, run_dir: Path) -> None:
        (run_dir / TWIN_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "Twin":
        return cls(**json.loads((run_dir / TWIN_FILE).read_text()))


def thickness(points: np.ndarray, cell_label: np.ndarray) -> dict[int, float]:
    """Each instance's spread across its cells' best-fitting plane (metres, 5th to 95th percentile)."""
    found = {}
    for instance in np.unique(cell_label[cell_label >= 0]):
        mine = points[cell_label == instance]
        if len(mine) < 3:
            found[int(instance)] = 0.0
            continue
        centred = mine - mine.mean(0)
        normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
        along = centred @ normal
        found[int(instance)] = float(np.percentile(along, 95) - np.percentile(along, 5))
    return found


def choose(boxes: list[SH.Box], kind_of: dict[int, str | None], thick: dict[int, float] | None = None
           ) -> tuple[list[SH.Box], dict[str, list[int]], list[int]]:
    """The boxes that go into the twin, the instances left out by reason, and those called part of the room but kept
    because they do not lie flat (given `thick`, each instance's `thickness`)."""
    kept, left, room_kept = [], {}, []
    for box in boxes:
        if kind_of.get(box.instance) == ROOM:
            if thick is not None and thick.get(box.instance, 0.0) >= FLAT_M:
                kept.append(box)
                room_kept.append(box.instance)
            else:
                left.setdefault("called part of the room", []).append(box.instance)
        else:
            kept.append(box)
    return kept, left, room_kept


def box_mesh(box: SH.Box) -> tuple[np.ndarray, list[int]]:
    """A box's eight corners in the world (bottom ring, then top, counter-clockwise in plan) and its six faces as
    quads indexing them, wound to face out."""
    ring = box.corners()
    bottom, top = box.translate[2], box.translate[2] + box.size[2]
    points = np.r_[np.c_[ring, np.full(4, bottom)], np.c_[ring, np.full(4, top)]]
    faces = [0, 3, 2, 1, 4, 5, 6, 7]
    for i in range(4):
        j = (i + 1) % 4
        faces += [i, j, 4 + j, 4 + i]
    return points, faces


def write_usd(planes: list[S.Plane], boxes: list[SH.Box], path: Path) -> None:
    """The twin as one scene: the planes as the shell's own scene draws them, each box a mesh under `/box_<instance>`,
    and a camera, which the depth renderer needs to find, though every render poses its own."""
    from pxr import Gf, UsdGeom

    from aomma.usd.assets import new_stage

    path.unlink(missing_ok=True)
    stage = new_stage(path)
    S.define_planes(stage, planes)
    for box in boxes:
        UsdGeom.Xform.Define(stage, f"/box_{box.instance}")
        points, faces = box_mesh(box)
        mesh = UsdGeom.Mesh.Define(stage, f"/box_{box.instance}/Geom")
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdGeom.Camera.Define(stage, "/Camera")
    stage.GetRootLayer().Save()


def build(planes: list[S.Plane], boxes: list[SH.Box], kind_of: dict[int, str | None], path: Path,
          thick: dict[int, float] | None = None) -> Twin:
    """The twin from the shell's `planes`, the instances' `boxes` and their kinds, written to `path`; its record.
    With `thick` (each instance's `thickness`), only flat instances called part of the room are left out."""
    kept, left, room_kept = choose(boxes, kind_of, thick)
    write_usd(planes, kept, path)
    kinds: dict[str, int] = {}
    for p in planes:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    return Twin(kinds, [b.instance for b in kept], left, room_kept)
