"""The object measure on CA-1M's boxes: how many of the room's objects the twin holds as boxes of their own, how many it
splits or merges, and how many of its boxes stand for nothing.

`scoring.objects` judges against ARKitScenes' annotations: 17 kinds of furniture, about 5 seen objects a dev room, so a
missing lamp or side table is never marked down, and a box on a door frame or a wall costs nothing. CA-1M annotated the
same captures exhaustively and without classes (about 50 seen objects a dev room; `data.ca1m`), including the room's
structure, so this measure sees both missing boxes and wrong ones. The user agreed every rule below on 11 December
(after the blind-pair review found many objects with no box and judged pairs mostly on wrong boxes).

- **Recall** (the measure's headline): of CA-1M's objects the run's inputs saw (`scoring.objects`' seen rule), the share
  matched one to one by a twin's box at 3D IoU `MATCH_IOU` or more. One to one by the Hungarian method: the assignment
  that maximises total overlap among pairs over the threshold, so one wide box cannot take the best partner of two
  objects. Every object counts, however small; recall by size band (`SIZE_BANDS_M`) is reported beside it. Reported
  too: recall at `STRICT_IOU` and the matched pairs' mean IoU (how well found boxes fit, apart from how many are found).
- **Splits and merges**, counted. A box is part of an object when more than `PART_OF` of the box lies inside it (the
  larger such overlap if two). An object with two or more parts is a split; a box holding more than `PART_OF` of each
  of two or more objects is a merge.
- **Precision over annotated space.** A box counts only where CA-1M's boxes, objects and structure, cover more than
  `ANNOTATED` of it: matched is right; otherwise mostly in structure (wall, floor, ceiling, door frame) or anywhere else
  annotated is wrong. A box outside annotated space is unscored, and its rows are kept for the user's by-eye sample.

CA-1M's granularity is taken as ours: where it boxes a vanity or a cabinet run as one, so does the answer. One written
convention is applied to it, because it boxes far finer than a person judges a room: a box lying flat in the shell's
plane (`lies_flat`: a socket, a switch, a recessed light, a baseboard, a picture flush on a wall) is the shell's, as the
twin's form makes it, so it counts as structure, not as an object (17% of dev's seen boxes). CA-1M's boxes carry no
names, so the convention is geometric, never a rule per kind. CA-1M is CC BY-NC-ND: these scores are internal per venue, published only as aggregates. Reported, not
judged, until the agreement test says it agrees with the user (`specs/loop-protocol.md`).

Frames: the run's world, +z up, metres; boxes upright, as `judges.shapecheck.upright` reads them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aomma.scoring.objects import MATCH_IOU

# The stricter match reported beside recall: half the union, where the research on 3D detection reports its second AP.
STRICT_IOU = 0.5
# More than half a box inside an object makes the box part of it: half is the least that names one object uniquely
# for a box that does not overlap two objects' cores (Star PQ's part-of rule, arXiv 2611.27913, on segments).
PART_OF = 0.5
# More than half a box covered by annotated boxes puts it in annotated space: the same half, so a box is scored by the
# key only where the key says most of what is there.
ANNOTATED = 0.5
# Size bands for reporting only (longest side, metres); they change no number above. Under 0.15 m is about the size
# of the smallest thing a 2 cm grid shows as a patch; 1 m separates furniture from what stands on it.
SIZE_BANDS_M = (0.15, 0.3, 1.0)
# A box lies flat in the shell's plane when it is thinner than this and its thin side lies within this of a wall's,
# floor's or ceiling's face: the measure's own limit for being on a surface (`scoring.objects`' seen rule, two 2 cm cells
# and the LiDAR's centimetre or so of scatter). Faces are matched when their directions agree within `FLAT_FACING`.
FLAT_M = 0.05
FLAT_FACING = 0.95


@dataclass
class Upright:
    """An upright box: its footprint's corners (counter-clockwise, plan), bottom and top."""

    footprint: np.ndarray
    bottom: float
    top: float

    @property
    def volume(self) -> float:
        from aomma.judges import shapecheck as SC

        return SC._area(self.footprint) * max(0.0, self.top - self.bottom)


def upright(box: dict) -> Upright:
    """A box in `judges.instancecheck.boxes`' form (centre, axes as rows, half sizes) as an upright one."""
    from aomma.judges import shapecheck as SC
    from aomma.stages import shape as SH

    u = SC.upright(box)
    return Upright(SH.footprint(u["centre"], u["size"], u["yaw_deg"]), u["bottom"], u["top"])


def intersection(a: Upright, b: Upright) -> float:
    """The volume two upright boxes share."""
    from aomma.judges import shapecheck as SC

    height = min(a.top, b.top) - max(a.bottom, b.bottom)
    return SC._area(SC._clip(a.footprint, b.footprint)) * height if height > 0 else 0.0


def iou(a: Upright, b: Upright) -> float:
    shared = intersection(a, b)
    union = a.volume + b.volume - shared
    return shared / union if union > 0 else 0.0


def hungarian(truths: list[Upright], ours: list[Upright], threshold: float = MATCH_IOU) -> dict[int, tuple[int, float]]:
    """One-to-one matches, object -> (box, IoU), maximising total IoU among pairs at `threshold` or more."""
    from scipy.optimize import linear_sum_assignment

    if not truths or not ours:
        return {}
    overlaps = np.array([[iou(t, o) for o in ours] for t in truths])
    usable = np.where(overlaps >= threshold, overlaps, 0.0)
    rows, cols = linear_sum_assignment(-usable)
    return {int(r): (int(c), float(overlaps[r, c])) for r, c in zip(rows, cols) if overlaps[r, c] >= threshold}


def parts(truths: list[Upright], ours: list[Upright]) -> dict[int, int]:
    """Box -> the object it is part of (more than `PART_OF` of the box inside it; the larger overlap if two)."""
    found = {}
    for k, box in enumerate(ours):
        if box.volume <= 0:
            continue
        inside = [(intersection(t, box) / box.volume, i) for i, t in enumerate(truths)]
        share, i = max(inside, default=(0.0, -1))
        if share > PART_OF:
            found[k] = i
    return found


def merges(truths: list[Upright], ours: list[Upright]) -> list[int]:
    """The boxes that hold more than `PART_OF` of each of two or more objects."""
    return [k for k, box in enumerate(ours)
            if sum(1 for t in truths if t.volume > 0 and intersection(t, box) / t.volume > PART_OF) >= 2]


def covered(box: Upright, annotated: list[Upright]) -> float:
    """The share of `box` that annotated boxes cover, their overlaps with one another counted once each (an upper bound
    where annotated boxes overlap inside the box), at most 1."""
    if box.volume <= 0:
        return 0.0
    return min(1.0, sum(intersection(box, a) for a in annotated) / box.volume)


def lies_flat(box: dict, structure: list[dict]) -> bool:
    """Whether a box (instancecheck form) lies flat in the shell's plane: thinner than `FLAT_M`, its thin side within
    `FLAT_M` of a structural box's face that points the same way, and within that face's extent."""
    thin = int(np.argmin(box["half"]))
    if 2 * box["half"][thin] >= FLAT_M:
        return False
    normal = box["axes"][thin]
    for wall in structure:
        facing = np.abs(wall["axes"] @ normal)
        j = int(np.argmax(facing))
        if facing[j] < FLAT_FACING:
            continue
        offset = (box["centre"] - wall["centre"]) @ wall["axes"].T
        gap = abs(offset[j]) - wall["half"][j]
        across = np.delete(np.abs(offset) - wall["half"], j)
        if abs(gap) <= FLAT_M + box["half"][thin] and (across <= FLAT_M).all():
            return True
    return False


def band(longest: float) -> int:
    return sum(longest >= edge for edge in SIZE_BANDS_M)


@dataclass
class KeyScore:
    """One run's twin against CA-1M's boxes for its venue."""

    run: str
    venue: str
    seen: int
    matched: int
    matched_strict: int
    mean_iou: float | None
    splits: int
    merges: int
    boxes: int
    right: int  # matched boxes
    on_structure: int  # unmatched, in annotated space, mostly inside structure
    wrong_other: int  # unmatched, elsewhere in annotated space
    unscored: int  # outside annotated space: for the by-eye sample
    bands: list[list[int]] = field(default_factory=list)  # per size band: [seen, matched]
    unscored_boxes: list[int] = field(default_factory=list)  # indices into the twin's boxes, in twin_boxes' order

    @property
    def recall_pct(self) -> float | None:
        return 100.0 * self.matched / self.seen if self.seen else None

    @property
    def precision_pct(self) -> float | None:
        scored = self.right + self.on_structure + self.wrong_other
        return 100.0 * self.right / scored if scored else None


def score(seen: list[dict], structure: list[dict], ours: list[Upright], run: str = "", venue: str = "") -> KeyScore:
    """The measure for one venue: `seen` are the key's objects the inputs saw and `structure` its structural boxes
    (instancecheck form, run's world), `ours` the twin's boxes."""
    truths = [upright(b) for b in seen]
    walls = [upright(b) for b in structure]
    found = hungarian(truths, ours)
    linked = parts(truths, ours)
    per_object: dict[int, int] = {}
    for i in linked.values():
        per_object[i] = per_object.get(i, 0) + 1
    matched_boxes = {k for k, _ in found.values()}
    on_structure = wrong_other = 0
    unscored = []
    for k, box in enumerate(ours):
        if k in matched_boxes:
            continue
        objects_share, structure_share = covered(box, truths), covered(box, walls)
        if min(1.0, objects_share + structure_share) <= ANNOTATED:
            unscored.append(k)
        elif structure_share > objects_share:
            on_structure += 1
        else:
            wrong_other += 1
    bands = [[0, 0] for _ in range(len(SIZE_BANDS_M) + 1)]
    for i, box in enumerate(seen):
        b = band(float(2 * np.max(box["half"])))
        bands[b][0] += 1
        bands[b][1] += i in found
    ious = [v for _, v in found.values()]
    return KeyScore(run, venue, len(seen), len(found), sum(v >= STRICT_IOU for v in ious),
                    round(float(np.mean(ious)), 3) if ious else None,
                    sum(n >= 2 for n in per_object.values()), len(merges(truths, ours)), len(ours),
                    len(matched_boxes), on_structure, wrong_other, len(unscored), bands, unscored)


def score_run(run_dir: Path) -> KeyScore | None:
    """The run's twin against CA-1M's boxes for its venue; None without a twin or without CA-1M's boxes for it."""
    from aomma.data import ca1m
    from aomma.data.views import run_scan
    from aomma.judges import instancecheck as IC
    from aomma.scoring.objects import twin_boxes
    from aomma.stages import fuse as F
    from aomma.stages import twin as T

    if not (run_dir / T.TWIN_USD).is_file():
        return None
    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        return None
    loaded = ca1m.load(capture.video_id)
    if loaded is None:
        return None
    objects, alignment = loaded
    structure = ca1m.structure(capture.video_id, alignment)
    flat = [b for b in objects if lies_flat(b, structure)]
    objects = [b for b in objects if not any(b is f for f in flat)]
    points = F.read(run_dir).points
    seen = [b for b in objects if int(IC.inside(points, b).sum()) >= IC.MIN_SEEN_CELLS]
    structure = structure + flat
    ours = [Upright(*b) for b in twin_boxes(run_dir / T.TWIN_USD).values()]
    return score(seen, structure, ours, run_dir.name, capture.video_id)


def totals(scores: list[KeyScore]) -> dict:
    """Sums over venues, and recall and precision from the sums (aggregates only: safe for held-out runs)."""
    keys = ("seen", "matched", "matched_strict", "splits", "merges", "boxes", "right", "on_structure", "wrong_other",
            "unscored")
    out = {k: sum(getattr(s, k) for s in scores) for k in keys}
    out["bands"] = [[sum(s.bands[b][j] for s in scores) for j in (0, 1)] for b in range(len(SIZE_BANDS_M) + 1)]
    out["venues"] = len(scores)
    scored = out["right"] + out["on_structure"] + out["wrong_other"]
    out["recall_pct"] = round(100 * out["matched"] / out["seen"], 1) if out["seen"] else None
    out["precision_pct"] = round(100 * out["right"] / scored, 1) if scored else None
    return out


def describe(t: dict) -> str:
    """One paragraph of totals."""
    edges = (0.0, *SIZE_BANDS_M)
    bands = ", ".join(f"{lo:g}+ m {m}/{s}" for lo, (s, m) in zip(edges, t["bands"]))
    return (f"{t['venues']} venues: recall {t['recall_pct']}% ({t['matched']} of {t['seen']} seen objects at IoU "
            f"{MATCH_IOU}; {t['matched_strict']} at {STRICT_IOU}); by size {bands}; splits {t['splits']}, merges "
            f"{t['merges']}; precision {t['precision_pct']}% over annotated space ({t['right']} right, "
            f"{t['on_structure']} on structure, {t['wrong_other']} other wrong; {t['unscored']} of {t['boxes']} boxes "
            f"unscored)")
