"""The object measure on CA-1M's boxes: how many of the room's objects the twin holds as boxes of their own, how many it
splits or merges, and how many of its boxes stand for nothing.

`scoring.objects` judges against ARKitScenes' annotations: 17 kinds of furniture, about 5 seen objects a dev room, so a
missing lamp or side table is never marked down, and a box on a door frame or a wall costs nothing. CA-1M annotated the
same captures exhaustively and without classes (about 50 seen objects a dev room; `data.ca1m`), including the room's
structure, so this measure sees both missing boxes and wrong ones. The user agreed every rule below on 11 December
(after the blind-pair review found many objects with no box and judged pairs mostly on wrong boxes).

- **Recall** (the measure's headline): of CA-1M's objects the run's inputs saw on their own surface (`seen_points`,
  less the cells on the room's structure: `off_structure`), the share matched one
  to one by a twin's box at 3D IoU `MATCH_IOU` or more. One to one by the Hungarian method: the most pairs over the
  threshold, then the most total overlap among them, so one wide box cannot take the best partner of two objects. Every object counts, however small; recall by size band (`SIZE_BANDS_M`) is reported beside it. Reported
  too: recall at `STRICT_IOU` and the matched pairs' mean IoU (how well found boxes fit, apart from how many are found).
- **Splits and merges**, counted. A box is part of an object when more than `PART_OF` of the box lies inside it (the
  larger such overlap if two), except that a box matched to an object is part of that object alone: the right box of
  a vase on a shelf is not also a piece of the shelf. An object with two or more parts is a split; a box holding more than `PART_OF` of each
  of two or more objects is a merge. Each part past an object's first is a **duplicate**: the same thing boxed again.
  Duplicates per matched object, merges per matched object and boxes lying on structure are guarded: a change may not
  raise any of them beyond the noise pair's spread (the user, 15 December), since recall alone rises with every box
  added, and a merge that lowers duplicates by fusing objects would otherwise pass.
- **Precision over annotated space.** A box counts only where CA-1M's boxes, objects and structure, cover more than
  `ANNOTATED` of it: matched is right; otherwise mostly in structure (wall, floor, ceiling, door frame) or anywhere else
  annotated is wrong. A box outside annotated space is unscored, and its rows are kept for the user's by-eye sample.

CA-1M's granularity is taken as ours: where it boxes a vanity or a cabinet run as one, so does the answer. One written
convention is applied to it, because it boxes far finer than a person judges a room: a box lying flat in the shell's
plane (`lies_flat`: a socket, a switch, a recessed light, a baseboard, a picture flush on a wall) is the shell's, as the
twin's form makes it, so it counts as structure, not as an object (17% of dev's seen boxes). The shell's plane is
CA-1M's walls, floors and ceilings, each wall's face continued across the gaps between coplanar walls (its wall boxes
stop at doorways, and a closed door lies in its wall's plane), and the laser's floor beside
CA-1M's (`data.ca1m.laser_floor`). A box's thickness is what the scorer's cells measured of it where enough were, since CA-1M
draws boxes with slack (`measured_thickness`). The convention is geometric, never a rule per kind; CA-1M's names are read only to tell
its structural boxes (`data.ca1m.is_structural`). CA-1M is CC BY-NC-ND: these scores are internal per venue, published only as aggregates. Reported, not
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
# An object is large when its box's longest side is at least this: 1 m separates furniture from what stands on it. The
# instance stage is judged on large objects first, since they hold most of its pieces (231 of 341 duplicates on train,
# lab/20261222-instances-bench/pieces), so the key also counts their matches, duplicates and merges apart.
LARGE_M = 1.0
# Size bands for reporting only (longest side, metres); they change no number above. Under 0.15 m is about the size
# of the smallest thing a 2 cm grid shows as a patch; the last band is the large objects.
SIZE_BANDS_M = (0.15, 0.3, LARGE_M)
# A box lies flat in the shell's plane when it is thinner than this and its thin side lies within this of a wall's,
# floor's or ceiling's face: the measure's own limit for being on a surface (`scoring.objects`' seen rule, two 2 cm cells
# and the LiDAR's centimetre or so of scatter). Faces are matched when their directions agree within `FLAT_FACING`.
FLAT_M = 0.05
FLAT_FACING = 0.95
# Which objects the inputs saw is the scorer's own, never the run's: the given frames' sure LiDAR (frozen per venue by
# `data.keyframes`) fused afresh in cells of this size, the size the pipeline fuses at today, so today's runs keep the
# same seen objects. Read from the run's own cells, a change that fused less would drop hard, barely seen objects from
# the denominator and raise its recall without finding anything more.
SEEN_VOXEL_M = 0.02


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
    """One-to-one matches, object -> (box, IoU): as many pairs at `threshold` or more as can be made, and among those
    matchings the one with the most total IoU. Maximising total IoU alone can match fewer: IoUs A-X 0.9, A-Y 0.26 and
    B-X 0.26 give A-X alone (0.9) over A-Y with B-X (0.52), and recall counts one object found where two can be. Each
    usable pair weighs one more than the most pairs there can be, plus its IoU, so a further pair always outweighs any
    gain in IoU."""
    from scipy.optimize import linear_sum_assignment

    if not truths or not ours:
        return {}
    overlaps = np.array([[iou(t, o) for o in ours] for t in truths])
    usable = np.where(overlaps >= threshold, min(len(truths), len(ours)) + 1 + overlaps, 0.0)
    rows, cols = linear_sum_assignment(-usable)
    return {int(r): (int(c), float(overlaps[r, c])) for r, c in zip(rows, cols) if overlaps[r, c] >= threshold}


def parts(truths: list[Upright], ours: list[Upright], matched: dict[int, tuple[int, float]] | None = None
          ) -> dict[int, int]:
    """Box -> the object it is part of (more than `PART_OF` of the box inside it; the larger overlap if two). A box
    in `matched` (`hungarian`'s object -> (box, IoU)) is part of its own object only: a box that rightly matches the
    vase on a shelf lies mostly inside the shelf's box too, and counting it as a piece of the shelf made a right box
    a duplicate (20 of the 203 duplicates on the c9352b1 train baseline, lab/20261215-pipeline-review)."""
    found = {k: i for i, (k, _) in (matched or {}).items()}
    for k, box in enumerate(ours):
        if box.volume <= 0 or k in found:
            continue
        inside = [(intersection(t, box) / box.volume, i) for i, t in enumerate(truths)]
        share, i = max(inside, default=(0.0, -1))
        if share > PART_OF:
            found[k] = i
    return found


def merges(truths: list[Upright], ours: list[Upright]) -> list[int]:
    """The boxes that hold more than `PART_OF` of each of two or more objects."""
    return [k for k, box in enumerate(ours) if len(merged_objects(truths, box)) >= 2]


def covered(box: Upright, annotated: list[Upright]) -> float:
    """The share of `box` that annotated boxes cover, their overlaps with one another counted once each (an upper bound
    where annotated boxes overlap inside the box), at most 1."""
    if box.volume <= 0:
        return 0.0
    return min(1.0, sum(intersection(box, a) for a in annotated) / box.volume)


def corners(box: dict) -> np.ndarray:
    """A box's 8 corners (instancecheck form: centre, axes as rows, half sizes)."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return box["centre"] + (signs * box["half"]) @ box["axes"]


def within_span(point: np.ndarray, wall: dict, j: int, side: float, structure: list[dict]) -> bool:
    """Whether `point` lies within `FLAT_M` of the span of `wall`'s face across its axis `j` on `side` (+1 or -1),
    that face continued over every structural box's face in the same plane (its plane's normal, its thinnest axis,
    facing within `FLAT_FACING`, the planes within `FLAT_M`), the gaps between them included. CA-1M's wall boxes stop at doorways, so a closed door, which lies in
    its wall's plane, would otherwise lie past the end of every wall box."""
    normal = wall["axes"][j]
    plane = float(wall["centre"] @ normal) + side * wall["half"][j]
    along = np.delete(wall["axes"], j, axis=0)
    span = corners(wall) @ along.T
    low, high = span.min(0), span.max(0)
    for other in structure:
        if other is wall:
            continue
        k = int(np.argmin(other["half"]))
        centre = float(other["centre"] @ normal)
        if abs(other["axes"][k] @ normal) < FLAT_FACING or \
                min(abs(centre + s * other["half"][k] - plane) for s in (-1, 1)) > FLAT_M:
            continue
        theirs = corners(other) @ along.T
        low, high = np.minimum(low, theirs.min(0)), np.maximum(high, theirs.max(0))
    where = point @ along.T
    return bool(((where >= low - FLAT_M) & (where <= high + FLAT_M)).all())


def measured_thickness(box: dict, wall: dict, j: int, side: float, points: np.ndarray, others: list[dict]
                       ) -> float | None:
    """How far what was measured of a box stands off the face of `wall` across its axis `j` on `side`: the
    `stages.shape.CUT` upper percentile of the distances from that face of the cells in the box (grown by
    `instancecheck.GROW_M`), leaving out the cells of anything standing on it; None where fewer than
    `instancecheck.MIN_SEEN_CELLS` such cells were measured. CA-1M draws its boxes by hand with slack, floor coverings
    4-9 cm thick, so a 1 cm rug's box fails a 5 cm limit that the rug itself meets. A sofa standing on the rug puts its
    legs in the rug's grown box; its box reaches past the rug's and does not hold it, so its cells are left out. A box
    holding more than `PART_OF` of this one (a shelf unit around a jar) is its container, and its contents (books in a
    bookcase) reach no further than it: neither is left out."""
    from aomma.judges import instancecheck as IC
    from aomma.stages.shape import CUT

    normal = side * wall["axes"][j]
    face = float(wall["centre"] @ normal) + wall["half"][j]
    reach = float((corners(box) @ normal).max()) - face + IC.GROW_M
    mine = upright(box)
    cells = points[IC.inside(points, box)]
    for other in others:
        if not len(cells) or other is box or float((corners(other) @ normal).max()) - face <= reach:
            continue
        if mine.volume > 0 and intersection(mine, upright(other)) / mine.volume > PART_OF:
            continue  # it holds this box (a shelf unit around a jar): this box's cells are its own, not the holder's
        cells = cells[~(np.abs((cells - other["centre"]) @ other["axes"].T) <= other["half"]).all(1)]
    if len(cells) < IC.MIN_SEEN_CELLS:
        return None
    return float(np.percentile(cells @ normal - face, CUT[1]))


def lies_flat(box: dict, structure: list[dict], points: np.ndarray | None = None, others: list[dict] = ()) -> bool:
    """Whether a box (instancecheck form) lies flat in the shell's plane: its thin side within `FLAT_M` of the
    face of a structural box's plane (the face across that box's thinnest axis, never a wall box's top or bottom)
    that points the same way, within that face's span (`within_span`), and thinner than `FLAT_M`. Given the scorer's
    cells and the other objects' boxes, its thickness is what was measured of it (`measured_thickness`) wherever
    enough was; otherwise its box's."""
    thin = int(np.argmin(box["half"]))
    normal = box["axes"][thin]
    for wall in structure:
        j = int(np.argmin(wall["half"]))
        if abs(wall["axes"][j] @ normal) < FLAT_FACING:
            continue
        offset = (box["centre"] - wall["centre"]) @ wall["axes"].T
        # Its near side no more than `FLAT_M` off the face, or sunk into the structure's box by up to as much (CA-1M
        # draws a picture or a window partly inside a wall box's thickness).
        gap = abs(offset[j]) - wall["half"][j]
        side = 1.0 if offset[j] >= 0 else -1.0
        if abs(gap) > FLAT_M + box["half"][thin] or not within_span(box["centre"], wall, j, side, structure):
            continue
        # Slack only ever thickens a drawn box, so a measurement may thin a box but never thicken one: a rug drawn
        # 2 cm thick stays flat though the legs of a table holding it stand in its grown box.
        thickness = 2 * float(box["half"][thin])
        if points is not None:
            measured = measured_thickness(box, wall, j, side, points, others)
            thickness = thickness if measured is None else min(thickness, measured)
        if thickness < FLAT_M:
            return True
    return False


def split_flat(objects: list[dict], structure: list[dict], points: np.ndarray | None = None
               ) -> tuple[list[dict], list[dict]]:
    """The key's objects, and apart the boxes lying flat in the shell's plane (`lies_flat`, read against the
    scorer's cells where given), which count as structure."""
    flat = [b for b in objects if lies_flat(b, structure, points, objects)]
    return [b for b in objects if not any(b is f for f in flat)], flat


def off_structure(points: np.ndarray, structure: list[dict]) -> np.ndarray:
    """Which points lie off the room's structure: farther than `FLAT_M` outside every structural box (and the flat
    boxes set aside as structure). The cells of the wall behind a shelf and of the floor under a chair are the room's,
    not the object's; counted as the object's, 20% of the c9352b1 train baseline's seen objects were seen only through
    them (lab/20261215-pipeline-review). The structure is CA-1M's and the laser's, never the run's, so a change to the
    shell cannot move what is counted."""
    off = np.ones(len(points), bool)
    for box in structure:
        local = (points - box["centre"]) @ box["axes"].T
        off &= ~(np.abs(local) <= box["half"] + FLAT_M).all(1)
    return off


def band(longest: float) -> int:
    return sum(longest >= edge for edge in SIZE_BANDS_M)


def is_large(box: dict) -> bool:
    """Whether an annotated object (instancecheck form) is large: its longest side at least `LARGE_M`."""
    return float(2 * np.max(box["half"])) >= LARGE_M


def merged_objects(truths: list[Upright], box: Upright) -> list[int]:
    """The objects a box holds more than `PART_OF` of (a merge when two or more)."""
    return [i for i, t in enumerate(truths) if t.volume > 0 and intersection(t, box) / t.volume > PART_OF]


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
    duplicates: int = 0  # parts past each object's first
    # The same counts over the large objects alone (longest side at least `LARGE_M`): a merge is large when one of the
    # objects it holds more than `PART_OF` of is.
    large_seen: int = 0
    large_matched: int = 0
    large_splits: int = 0
    large_merges: int = 0
    large_duplicates: int = 0

    @property
    def duplicates_per_match(self) -> float | None:
        return self.duplicates / self.matched if self.matched else None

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
    linked = parts(truths, ours, found)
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
    large = {i for i, box in enumerate(seen) if is_large(box)}
    merged = [merged_objects(truths, box) for box in ours]
    return KeyScore(run, venue, len(seen), len(found), sum(v >= STRICT_IOU for v in ious),
                    round(float(np.mean(ious)), 3) if ious else None,
                    sum(n >= 2 for n in per_object.values()), sum(len(m) >= 2 for m in merged), len(ours),
                    len(matched_boxes), on_structure, wrong_other, len(unscored), bands, unscored,
                    sum(n - 1 for n in per_object.values()),
                    len(large), sum(i in large for i in found),
                    sum(n >= 2 for i, n in per_object.items() if i in large),
                    sum(len(m) >= 2 and bool(large.intersection(m)) for m in merged),
                    sum(n - 1 for i, n in per_object.items() if i in large))


def seen_points(run_dir: Path) -> np.ndarray:
    """The cells (run's world, +z up) of the run's given frames' sure LiDAR, fused at `SEEN_VOXEL_M` whatever the
    run's own fusion did: what the inputs measured, the same for every run of the venue under its condition."""
    from aomma.data.capture import LIDAR_SURE, VENUE_RUN_TO_SCAN, inputs
    from aomma.stages import fuse as F

    scan_to_run = np.linalg.inv(VENUE_RUN_TO_SCAN)
    parts = []
    for frame in inputs(run_dir).get("frames") or []:
        i = frame.intrinsics
        k = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
        valid = (frame.conf >= LIDAR_SURE) & np.isfinite(frame.depth) & (frame.depth > 0)
        parts.append(F.frame_points(frame.depth, valid, k, (i["width"], i["height"]),
                                    scan_to_run @ frame.camera_to_world))
    if not parts:
        raise SystemExit(f"{run_dir}: its condition gives no frames, so no object can count as seen")
    return F.fuse(parts, SEEN_VOXEL_M).points


def score_run(run_dir: Path) -> KeyScore | None:
    """The run's twin against CA-1M's boxes for its venue; None without a twin, without CA-1M's boxes for it, or where
    their fit into the run's world was refused (`data.ca1m.Alignment.ok`): boxes placed by a refused fit would mark
    right boxes wrong."""
    from aomma.data import ca1m
    from aomma.data.views import run_scan
    from aomma.judges import instancecheck as IC
    from aomma.scoring.objects import twin_boxes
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
    if not alignment.ok:
        return None
    structure = ca1m.structure(capture.video_id, alignment, capture)
    points = seen_points(run_dir)
    objects, flat = split_flat(objects, structure, points)
    structure = structure + flat
    own = points[off_structure(points, structure)]
    seen = [b for b in objects if int(IC.inside(own, b).sum()) >= IC.MIN_SEEN_CELLS]
    ours = [Upright(*b) for b in twin_boxes(run_dir / T.TWIN_USD).values()]
    return score(seen, structure, ours, run_dir.name, capture.video_id)


def totals(scores: list[KeyScore]) -> dict:
    """Sums over venues, and recall and precision from the sums (aggregates only: safe for held-out runs)."""
    keys = ("seen", "matched", "matched_strict", "splits", "merges", "duplicates", "boxes", "right", "on_structure",
            "wrong_other", "unscored", "large_seen", "large_matched", "large_splits", "large_merges",
            "large_duplicates")
    out = {k: sum(getattr(s, k) for s in scores) for k in keys}
    out["bands"] = [[sum(s.bands[b][j] for s in scores) for j in (0, 1)] for b in range(len(SIZE_BANDS_M) + 1)]
    out["venues"] = len(scores)
    scored = out["right"] + out["on_structure"] + out["wrong_other"]
    out["recall_pct"] = round(100 * out["matched"] / out["seen"], 1) if out["seen"] else None
    out["precision_pct"] = round(100 * out["right"] / scored, 1) if scored else None
    out["duplicates_per_match"] = round(out["duplicates"] / out["matched"], 3) if out["matched"] else None
    out["merges_per_match"] = round(out["merges"] / out["matched"], 3) if out["matched"] else None
    m = out["large_matched"]
    out["large_duplicates_per_match"] = round(out["large_duplicates"] / m, 3) if m else None
    out["large_merges_per_match"] = round(out["large_merges"] / m, 3) if m else None
    return out


def describe(t: dict) -> str:
    """One paragraph of totals."""
    edges = (0.0, *SIZE_BANDS_M)
    bands = ", ".join(f"{lo:g}+ m {m}/{s}" for lo, (s, m) in zip(edges, t["bands"]))
    return (f"{t['venues']} venues: recall {t['recall_pct']}% ({t['matched']} of {t['seen']} seen objects at IoU "
            f"{MATCH_IOU}; {t['matched_strict']} at {STRICT_IOU}); by size {bands}; splits {t['splits']}, merges "
            f"{t['merges']} ({t['merges_per_match']} a matched object); duplicates {t['duplicates']} ({t['duplicates_per_match']} a matched object); precision {t['precision_pct']}% over annotated space ({t['right']} right, "
            f"{t['on_structure']} on structure, {t['wrong_other']} other wrong; {t['unscored']} of {t['boxes']} boxes "
            f"unscored); large objects ({LARGE_M:g}+ m): {t['large_matched']} of {t['large_seen']} matched, splits "
            f"{t['large_splits']}, merges {t['large_merges']} ({t['large_merges_per_match']} a matched one), duplicates "
            f"{t['large_duplicates']} ({t['large_duplicates_per_match']} a matched one)")
