"""The shape check: how well a per-venue run's boxes (`stages.shape`) match ARKitScenes' annotated boxes.

Each annotated object the instance check (`judges.instancecheck`) counts as held by one instance (found, merged or
impure) is judged by that instance's box:
- **overlap:** the two boxes' intersection over their union, in 3D;
- **centre:** how far apart their centres are, in plan and up;
- **heading:** how far their turns differ, folded onto a quarter turn (a box turned a quarter is the same box with its
  sides swapped);
- **size:** each side's difference, ours less the annotation's, sides matched by the heading.
A merged instance's box holds several objects, so it is judged and tallied apart from found ones; an impure one's
holds more than its object. The annotations' boxes are drawn by hand on the mesh, upright, and taken as they are
(not grown as the instance check grows them to hold scattered cells).

Split and missed objects are the instance stage's failures, judged there, and not here. ARKitScenes only.
"""

from pathlib import Path

import numpy as np

from aomma.judges import instancecheck as IC
from aomma.judges.meaningcheck import HELD
from aomma.stages import fuse as F
from aomma.stages import instances as I
from aomma.stages import shape as SH
from aomma.stages.square import fold_deg


def upright(box: dict) -> dict:
    """An annotated box (`instancecheck.boxes`) as an upright one: plan centre, sizes along its two level axes, its
    heading in degrees, bottom and top. Its most nearly vertical axis is taken as up."""
    up = int(np.argmax(np.abs(box["axes"][:, 2])))
    level = [i for i in range(3) if i != up]
    first = box["axes"][level[0]]
    return {"centre": box["centre"][:2], "size": 2 * box["half"][level], "yaw_deg": float(np.degrees(np.arctan2(first[1], first[0]))),
            "bottom": float(box["centre"][2] - box["half"][up]), "top": float(box["centre"][2] + box["half"][up])}


def _clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """The part of convex polygon `subject` inside convex polygon `clipper`, both counter-clockwise (Sutherland-Hodgman)."""
    out = subject
    for a, b in zip(clipper, np.roll(clipper, -1, axis=0)):
        if not len(out):
            break
        edge = b - a
        side = lambda p: edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])  # noqa: E731
        kept = []
        for p, q in zip(out, np.roll(out, -1, axis=0)):
            sp, sq = side(p), side(q)
            if sp >= 0:
                kept.append(p)
            if sp * sq < 0:
                kept.append(p + (q - p) * sp / (sp - sq))
        out = np.array(kept)
    return out


def _area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return float(abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2)


def overlap(a: np.ndarray, a_low: float, a_high: float, b: np.ndarray, b_low: float, b_high: float) -> float:
    """Intersection over union of two upright boxes: footprints `a`, `b` (corners, counter-clockwise), bottoms, tops."""
    height = max(0.0, min(a_high, b_high) - max(a_low, b_low))
    both = _area(_clip(a, b)) * height
    union = _area(a) * (a_high - a_low) + _area(b) * (b_high - b_low) - both
    return both / union if union > 0 else 0.0


def compare(box: SH.Box, truth: dict) -> dict:
    """One box against one upright annotated box (`upright`)."""
    turn = (box.yaw_deg - truth["yaw_deg"]) % 180
    size = np.array(box.size[:2])
    if 45 <= turn < 135:
        size = size[::-1]
    bottom, top = box.translate[2], box.translate[2] + box.size[2]
    ours = box.corners()
    theirs = SH.footprint(truth["centre"], truth["size"], truth["yaw_deg"])
    return {
        "iou": round(overlap(ours, bottom, top, theirs, truth["bottom"], truth["top"]), 3),
        "centre_plan_m": round(float(np.linalg.norm(np.array(box.translate[:2]) - truth["centre"])), 3),
        "centre_up_m": round((bottom + top) / 2 - (truth["bottom"] + truth["top"]) / 2, 3),
        "heading_deg": round(abs(fold_deg(box.yaw_deg - truth["yaw_deg"])), 1),
        "size_m": [round(float(d), 3) for d in (*(size - truth["size"]), (top - bottom) - (truth["top"] - truth["bottom"]))],
        "bottom_m": round(bottom - truth["bottom"], 3),
    }


def judge(rows: list[dict], truth: list[dict], boxes: dict[int, SH.Box]) -> list[dict]:
    """Each held object's comparison, from the instance check's `rows` and annotated boxes (`truth`, in the same
    order) and the run's boxes by instance."""
    judged = []
    for row, box in zip(rows, truth):
        if row["verdict"] not in HELD or row["instance"] not in boxes:
            continue
        judged.append({"label": row["label"], "verdict": row["verdict"], "instance": row["instance"],
                       **compare(boxes[row["instance"]], upright(box))})
    return judged


def check(run_dir: Path) -> dict:
    """The run's boxes against the venue's annotated boxes."""
    from aomma.data.views import run_scan

    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        raise SystemExit(f"{run_dir}: the shape check needs annotated boxes; {capture.name} has none")
    cell_label = np.load(run_dir / I.CELLS_FILE)
    off = cell_label != I.SHELL
    truth = IC.boxes(capture)
    rows, _ = IC.judge(truth, F.read(run_dir).points[off], cell_label[off])
    boxes = {b.instance: b for b in SH.Shapes.read(run_dir).boxes}
    return {"run": run_dir.name, "venue": capture.video_id, "objects": judge(rows, truth, boxes)}
