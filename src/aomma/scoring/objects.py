"""The object measure: how many of the room's objects a twin holds as boxes, judged against ARKitScenes' annotations
by place alone.

The depth scores judge how close the twin's surfaces are; they cannot say whether each thing in the room is one box
you can select, move or replace, which is what a twin is for (`specs/score.md`, "The twin's form"). This says it.

- **Recall** (judged against the room): of the annotated objects the run's inputs saw, the share matched by a box of
  the twin. Matching is one to one, by 3D overlap over union of at least `MATCH_IOU`, greedily from the best overlap:
  a box over several merged objects stands for one of them at most, and an object split into small boxes is matched by
  none that overlaps it enough. So merges and splits both lower it.
- **Precision** (reported, never judged): of the twin's boxes, the share matched. ARKitScenes annotates 17 kinds of
  furniture-sized things, so a box on a real but unannotated thing (a bin, a lamp, a plant) counts as unmatched.

Annotations give where things are, never what they are: the kind is ignored. Their labels are wrong now and then
(an armchair labelled sofa, a chest labelled cabinet), and the meaning stage's VLM named the annotated objects right
more often than the panoptic labels did (57 of 70 against 49, lab/20261210-train-meaning). The boxes are read from
`twin.usda` itself, as `scoring.form` recognises them, never from records a change writes.

The measure is trusted only as far as it agrees with the user's eye: it is reported beside the depth scores, not
judged, until a check against by-eye verdicts says it may be (`specs/loop-protocol.md`).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Overlap over union a box needs with an annotated box to stand for it: 0.25, the threshold of the 3D detection results
# ARKitScenes and ScanNet report (AP at 0.25). Our boxes' sides were commonly 10-20 cm off an annotation's on dev
# (`aomma shape-check`), which still clears it on furniture-sized things.
MATCH_IOU = 0.25
# An annotated object counts as seen when the instance check would count it (`judges.instancecheck`: at least
# `MIN_SEEN_CELLS` cells in its box grown by `GROW_M`), but over all the run's fused cells, not only those off the
# shell: the fusion is the same in both arms of a change that leaves it alone, so the seen objects are too, while a
# change to the shell would move the off-shell cells and with them what is counted.


@dataclass
class ObjectScore:
    """One run's twin against its venue's annotated objects."""

    run: str
    venue: str
    seen: int  # annotated objects the inputs saw
    matched: int  # of them, matched one to one by a box
    boxes: int  # the twin's boxes
    rows: list[dict] = field(default_factory=list)  # per seen object: its box's IoU, or none

    @property
    def recall_pct(self) -> float | None:
        return 100.0 * self.matched / self.seen if self.seen else None

    @property
    def missed_pct(self) -> float | None:
        """100 less recall: compared between arms so that, as with every depth score, negative is better."""
        return 100.0 - self.recall_pct if self.seen else None


def hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of 2D `points`, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) < 3:
        return np.array(pts, float)

    def turn(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], float)


def twin_boxes(path: Path) -> dict[int, tuple[np.ndarray, float, float]]:
    """The twin's boxes as `scoring.form` recognises them (cuboids under `/box_<n>`): instance -> its footprint
    (counter-clockwise, in plan), bottom and top. A box turned off upright is taken by its plan hull and height span."""
    from pxr import Usd, UsdGeom

    from aomma.scoring import form

    found = {}
    stage = Usd.Stage.Open(str(path))  # held: a stage dropped mid-traversal expires its prims
    for prim in stage.Traverse():
        name = str(prim.GetPath())
        parent = name.rsplit("/", 1)[0]
        matched = form._BOX.match(parent)
        if not (name.endswith("/Geom") and matched and prim.IsA(UsdGeom.Mesh)):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
        if form.cuboid(points, list(mesh.GetFaceVertexCountsAttr().Get() or []),
                       list(mesh.GetFaceVertexIndicesAttr().Get() or [])) is None:
            found[int(matched.group(1))] = (hull(points[:, :2]), float(points[:, 2].min()), float(points[:, 2].max()))
    return found


def match(truths: list[tuple[np.ndarray, float, float]], ours: dict[int, tuple[np.ndarray, float, float]]
          ) -> dict[int, tuple[int, float]]:
    """One-to-one matches of annotated boxes (by index) to ours (by instance): annotated -> (instance, IoU), greedily
    from the largest overlap, each at least `MATCH_IOU`."""
    from aomma.judges import shapecheck as SC

    pairs = []
    for i, t in enumerate(truths):
        for instance, b in ours.items():
            iou = SC.overlap(t[0], t[1], t[2], b[0], b[1], b[2])
            if iou >= MATCH_IOU:
                pairs.append((iou, i, instance))
    taken_truth, taken_ours, out = set(), set(), {}
    for iou, i, instance in sorted(pairs, reverse=True):
        if i not in taken_truth and instance not in taken_ours:
            out[i] = (instance, iou)
            taken_truth.add(i)
            taken_ours.add(instance)
    return out


def score_run(run_dir: Path) -> ObjectScore | None:
    """The run's twin against its venue's annotated objects; None for a scan without annotations (not ARKitScenes) or
    a run without a twin."""
    from aomma.data.views import run_scan
    from aomma.judges import instancecheck as IC
    from aomma.judges import shapecheck as SC
    from aomma.stages import fuse as F
    from aomma.stages import shape as SH
    from aomma.stages import twin as T

    if not (run_dir / T.TWIN_USD).is_file():
        return None
    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        return None
    points = F.read(run_dir).points
    seen = [t for t in IC.boxes(capture) if int(IC.inside(points, t).sum()) >= IC.MIN_SEEN_CELLS]
    truths = []
    for t in seen:
        u = SC.upright(t)
        truths.append((SH.footprint(u["centre"], u["size"], u["yaw_deg"]), u["bottom"], u["top"]))
    ours = twin_boxes(run_dir / T.TWIN_USD)
    found = match(truths, ours)
    rows = [{"label": t["label"], "box": found[i][0] if i in found else None,
             "iou": round(found[i][1], 3) if i in found else None} for i, t in enumerate(seen)]
    return ObjectScore(run_dir.name, capture.video_id, len(seen), len(found), len(ours), rows)


def compare_runs(before: dict[str, str], after: dict[str, str], seed: int, one_sided: bool = False,
                 runs: Path = Path("runs")) -> dict:
    """The object measure for two arms (venue -> run): `{"objects": {...}}`. The share of seen objects missed (100 less
    recall) is compared per venue as a depth score is (after minus before, bootstrapped over venues; percentage
    points, negative is better); the counts behind recall and precision are summed. Aggregates only, so val's
    comparison names no venue."""
    from aomma.scoring.endtoend import compare

    venues = sorted(set(before) & set(after))
    scores = [{v: score_run(runs / arm[v]) for v in venues} for arm in (before, after)]
    both = [v for v in venues if all(s[v] is not None and s[v].seen for s in scores)]
    if not both:
        return {}
    a = {v: scores[0][v].missed_pct for v in both}
    b = {v: scores[1][v].missed_pct for v in both}
    totals = {arm: {"seen": sum(s[v].seen for v in both), "matched": sum(s[v].matched for v in both),
                    "boxes": sum(s[v].boxes for v in both)} for arm, s in zip(("before", "after"), scores)}
    return {"objects": {"missed": {**compare(a, b, seed, one_sided).__dict__,
                                   "before_pct": float(np.mean(list(a.values()))),
                                   "after_pct": float(np.mean(list(b.values()))), "venues_scored": len(both)},
                        "totals": totals}}


def describe(comparison: dict) -> list[str]:
    """The object measure's lines for a printed comparison (aggregates only), or none."""
    objects = comparison.get("objects")
    if not objects:
        return []
    m, t = objects["missed"], objects["totals"]
    interval = (f"80% one-sided upper {m['high_cm']:+.1f}" if m["one_sided"]
                else f"95% [{m['low_cm']:+.1f}, {m['high_cm']:+.1f}]")

    def share(part: int, whole: int) -> str:
        return f"{100 * part / whole:.0f}%" if whole else "-"

    before, after = t["before"], t["after"]
    return [f"objects missed (reported): {m['before_pct']:.1f}% -> {m['after_pct']:.1f}% of the annotated objects seen "
            f"have no box standing for them (held {before['matched']} -> {after['matched']} of {before['seen']}), "
            f"difference {m['mean_difference_cm']:+.1f} points, {interval} over {m['venues_scored']} venues",
            f"objects, precision (reported): {share(before['matched'], before['boxes'])} -> "
            f"{share(after['matched'], after['boxes'])} of the twin's boxes stand for an annotated object "
            f"({before['boxes']} -> {after['boxes']} boxes; unannotated things count against it)"]
