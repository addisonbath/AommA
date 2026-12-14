"""The twin's form, checked: a per-venue twin holds the shell's planes and one box per instance, and nothing else.

The form was decided before the loop ran on twins (`specs/score.md`, "The twin's form"): the shell's built cells, and
each thing in the room as one box, where a model goes later. The depth scores cannot see the form. A skin of small
squares drawn where the sensors measured a thing scores closer than a box around it, so changes that turned objects
into skins gained 3-8 cm seen depth on dev and val and still made the twin worse by eye. Those skins were written under
the same prim names a box uses (`/box_<instance>`), so the check reads the geometry, not the names:

- a shell plane (`/<kind>_<n>/Geom`, kind floor, ceiling or wall) is a mesh of quads whose points all lie on one plane;
- a box (`/box_<n>/Geom`) is a closed mesh of six flat rectangles on eight corners: a cuboid, any size or turn;
- `/Camera` is the camera the depth renderer needs;
- anything else is outside the form.

Each box names an instance of the run once, and every instance of the run is boxed or left out with a reason in
`twin.json`. Whether a left-out instance should have been boxed is not the form's question: that is the object
measure's, against the room.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SHELL_KINDS = ("floor", "ceiling", "wall")
# How far a point may sit off where the form puts it (metres). USD stores points as 32-bit floats, good to about 1e-6
# m at a room's 10 m; a skin's cells are 2 cm apart. 1 mm is far above the first and far below the second.
TOLERANCE_M = 0.001
# How far from square a corner may be (the cosine of its angle). Box corners are written exactly square, to float
# precision (about 1e-6 on a 1 m edge); a skin's squares turn by tens of degrees.
SQUARE_COS = 1e-3
# Reasons kept per venue: one is enough to refuse; a few say what kind of break it is.
REASONS_KEPT = 5

_PLANE = re.compile(r"^/(" + "|".join(SHELL_KINDS) + r")_\d+$")
_BOX = re.compile(r"^/box_(\d+)$")


@dataclass
class Form:
    """One twin's form: whether it keeps it, why not, and what it holds."""

    kept: bool
    broken: list[str] = field(default_factory=list)
    planes: int = 0
    boxes: int = 0
    left_out: dict[str, int] = field(default_factory=dict)


def flat(points: np.ndarray) -> float:
    """The farthest any point lies from the plane fitted through them all (metres)."""
    centred = points - points.mean(0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    return float(np.abs(centred @ normal).max())


def cuboid(points: np.ndarray, counts: list[int], indices: list[int]) -> str | None:
    """Why a mesh is not a cuboid, or None if it is: eight corners, six faces of four, each face a flat rectangle,
    every edge shared by two faces (closed). Six rectangles closing on eight corners meet three at each corner, square
    to each other, so the shape is a box."""
    if len(points) != 8 or counts != [4] * 6 or len(indices) != 24:
        return f"{len(points)} points and {len(counts)} faces, not a box's 8 and 6"
    faces = [indices[4 * i:4 * i + 4] for i in range(6)]
    if any(len(set(f)) != 4 for f in faces) or set(indices) != set(range(8)):
        return "faces do not use the 8 corners as a box's do"
    edges: dict[frozenset, int] = {}
    for f in faces:
        q = points[f]
        if flat(q) > TOLERANCE_M:
            return "a face is not flat"
        for i in range(4):
            a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
            u, v = a - b, c - b
            lengths = np.linalg.norm(u) * np.linalg.norm(v)
            if lengths < TOLERANCE_M ** 2 or abs(u @ v) / lengths > SQUARE_COS:
                return "a face is not a rectangle"
            key = frozenset((f[i], f[(i + 1) % 4]))
            edges[key] = edges.get(key, 0) + 1
    if len(edges) != 12 or set(edges.values()) != {2}:
        return "the faces do not close"
    return None


def check_stage(path: Path, instances: set[int] | None = None, accounted: dict[int, str] | None = None) -> Form:
    """The form of the twin at `path`. With `instances` (the run's instance ids), each box must name one of them; with
    `accounted` too (instance -> "boxed" or a left-out reason, from `twin.json`), every instance must be in it."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    broken: list[str] = []
    planes = 0
    boxed: set[int] = set()
    for prim in stage.Traverse():
        name = str(prim.GetPath())
        parent = name.rsplit("/", 1)[0] or "/"
        if name == "/Camera" and prim.IsA(UsdGeom.Camera):
            continue
        if parent == "/" and (_PLANE.match(name) or _BOX.match(name)) and prim.GetTypeName() == "Xform":
            continue
        if not (name.endswith("/Geom") and (_PLANE.match(parent) or _BOX.match(parent)) and prim.IsA(UsdGeom.Mesh)):
            broken.append(f"{name}: a {prim.GetTypeName() or 'typeless'} prim the form has no place for")
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        if _PLANE.match(parent):
            planes += 1
            if not len(points) or set(counts) != {4}:
                broken.append(f"{parent}: not quads")
            elif (off := flat(points)) > TOLERANCE_M:
                broken.append(f"{parent}: points {off * 100:.1f} cm off one plane")
            continue
        instance = int(_BOX.match(parent).group(1))
        boxed.add(instance)
        if why := cuboid(points, counts, indices):
            broken.append(f"{parent}: {why}")
        if instances is not None and instance not in instances:
            broken.append(f"{parent}: no instance {instance} in the run")
    left: dict[str, int] = {}
    if accounted is not None and instances is not None:
        for instance in sorted(instances):
            why = accounted.get(instance)
            if why is None:
                broken.append(f"instance {instance}: neither boxed nor left out with a reason")
            elif why == "boxed" and instance not in boxed:
                broken.append(f"instance {instance}: recorded boxed, but the scene has no box for it")
            elif why != "boxed":
                left[why] = left.get(why, 0) + 1
                if instance in boxed:
                    broken.append(f"instance {instance}: left out ({why}), but the scene boxes it")
    return Form(not broken, broken, planes, len(boxed), left)


def check_run(run_dir: Path) -> Form:
    """The form of a per-venue run's twin (`twin.usda`), against its instances (`instances.json`) and its record
    (`twin.json`)."""
    from aomma.stages import instances as I
    from aomma.stages import twin as T

    usd = run_dir / T.TWIN_USD
    if not usd.is_file():
        return Form(False, [f"no {T.TWIN_USD}"])
    ids = None
    if (run_dir / I.INSTANCES_FILE).is_file():
        ids = {i["id"] for i in json.loads((run_dir / I.INSTANCES_FILE).read_text())["instances"]}
    accounted = None
    if (run_dir / T.TWIN_FILE).is_file():
        record = json.loads((run_dir / T.TWIN_FILE).read_text())
        accounted = {i: "boxed" for i in record.get("boxed", [])}
        for why, left in record.get("left_out", {}).items():
            accounted.update({i: why for i in left})
    return check_stage(usd, ids, accounted)


def compare_runs(before: dict[str, str], after: dict[str, str], named: bool = True, runs: Path = Path("runs")) -> dict:
    """The form of both arms' twins (venue -> run), for a comparison: `{"form": {...}}`. A venue is broken when its
    twin is out of form; any broken venue in the after arm refuses the change (`loop.acceptance`). With `named` False
    (val, whose venues are held out) only the count of broken venues is kept, never which or why."""
    result = {}
    for arm, by_venue in (("before", before), ("after", after)):
        forms = {venue: check_run(runs / run) for venue, run in sorted(by_venue.items())}
        broken = {v: f.broken[:REASONS_KEPT] for v, f in forms.items() if not f.kept}
        result[arm] = {"checked": len(forms), "broken_count": len(broken), **({"broken": broken} if named else {})}
    return {"form": result}


def describe(comparison: dict) -> list[str]:
    """The form's lines for a printed comparison, or none if the comparison has no twins."""
    form = comparison.get("form")
    if not form:
        return []
    lines = []
    for arm in ("before", "after"):
        entry = form[arm]
        if not entry["broken_count"]:
            lines.append(f"twin form, {arm}: kept on all {entry['checked']} venues")
            continue
        lines.append(f"twin form, {arm}: BROKEN on {entry['broken_count']} of {entry['checked']} venues")
        for venue, reasons in entry.get("broken", {}).items():
            lines.append(f"  {venue}: {reasons[0]}" + (f" (and {len(reasons) - 1} more)" if len(reasons) > 1 else ""))
    return lines


def write(form: Form, path: Path) -> None:
    path.write_text(json.dumps(asdict(form), indent=1) + "\n")
