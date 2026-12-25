"""Object instances in 3D: what stands inside a per-venue run's shell, split into separate things.

An object is found once, in 3D, however many photos show it, so that later stages ask about it and fit it once. Two
sources, measured against ARKitScenes' annotated boxes on the 18 dev venues (`lab/20261209-instances/report.md`):

- **Geometry alone** groups the fused cells off the shell into connected clusters. It merges what touches: 56 of 102
  seen objects shared a cluster (a row of kitchen cabinets, a sofa and its table), and the laser truth's shell in
  place of the run's did not undo it.
- **Each frame's masks**, lifted onto the cells, separate them. Every given frame's panoptic segments
  (`backends/panoptic.py`) are lifted through that frame's own LiDAR onto the cells they land on; segments from
  different frames that carry the same label and share a cell are one thing. Two views see different sides of a
  thing, so their cells overlap little by union: linked by overlap (IoU 0.3, or half the smaller in the larger) a
  thing stays split (41 and 37 of 102), linked by label it is found most often (62 found, 20 split, 14 merged).

Each cell goes to the linked group whose segments landed on it in the most frames; a cell no segment landed on keeps
its geometric cluster (with `GROW_GROUPS`, it joins the nearest group it is connected to, and only cells connected to
none keep their cluster). Too small a group or cluster is no instance. Every number below was set before the first look
ran and not searched; its reason is given beside it.

With `SAM_MASKS`, the segments are SAM 3.1's masks (`stages.masks`), carrying no label, and segments are linked by
agreement across views instead of by label (`link_by_views`, after MaskClustering, arXiv 2401.07745): two masks are
one thing when, of the frames that see both, nearly all show them inside one mask. No label drops a segment or decides
a link. Masks one frame shows as one thing but several other frames split are dropped first (`undersegmented`): a
mask spanning a table and the chair before it. Only some frames' masks are read (`frames_to_read`: 1 in 4, spread by
camera pose), and SAM is asked of only those; the rest still give their cells to the fusion.

With `CLUSTER_PATCHES` as well, linking, the undersegmented drop, the cell vote, grow and the 3D merge give way to one
weighing (`stages.association`): the off-shell cells cut into small patches, clustered by every viewpoint's masks
(frames standing together vote once) and the shape of each join together.

With `NO_MASKS`, no frame's segments are read: the instances are the geometric clusters alone, the stage's simplest
version, against which the masks must earn their cost (SAM is by far the costliest step of a build).

The frames are the run's given frames and, under `dense+assoc`, its association frames (`capture.inputs`): masks from
both are lifted onto the same fused cells and linked together; the association frames add views, never cells.

Frames are the run's +z-up world (`data.capture.VENUE_RUN_TO_SCAN`), metres.
"""

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.stages import fusedshell as S
from aomma.stages.fuse import VOXEL_M, Fused

# A cell within this of a built shell cell is the shell's: the score's own seen limit.
OFF_SHELL_M = 0.05
# A cell must stand this far over the floor's level to be a thing's: the LiDAR scatters 1-1.5 cm on a flat floor.
ABOVE_FLOOR_M = 0.03
# Cells closer than this are one surface: neighbours on the 2 cm grid, diagonals included.
LINK_M = 0.045
# An instance holds at least this many cells: 0.02 m2 of surface at 2 cm, below which a cluster is mostly a fragment.
MIN_CELLS = 50
# A frame's segment counts once it lands on this many off-shell cells: fewer is a sliver at the frame's edge or a
# mask that bled onto the shell.
MIN_SEGMENT_CELLS = 20
# Segments the panoptic model labels as the shell, or as something flat on it, are not lifted: the shell is built
# from geometry (`stages.fusedshell`), and its openings and coverings are later stages' questions.
SHELL_LABELS = frozenset({"wall", "floor", "ceiling", "door", "windowpane", "curtain", "rug", "screen door", "light"})

# Whether the segments are SAM 3.1's masks, linked by agreement across views, rather than Mask2Former's labelled
# segments. On the 8 scored train rooms SAM's found more objects (CA-1M recall 14.4% to 19.7%, objects lost to merging
# 192 to 150) at the cost of duplicate boxes (precision 33.6% to 25.0%; lab/20261212-204933-sam-instances), and the
# user's eye preferred it on 5 of 10 blind pairs to 3, and on OfficeA (lab/20261214-officea-pairs).
SAM_MASKS = True
# Whether the instances are the off-shell cells' connected clusters alone, with no frame's masks or segments read: the
# stage's simplest version. Off until SAM's masks, which cost 31.5 h of server time for the control's 25 venues, are
# judged against it on copies of the control's runs.
NO_MASKS = False
# Whether SAM's masks are linked the plainest way, the stage's simplest version given them: every pair of masks from
# different frames linked when they share more than `OVERLAP_SHARE` of the smaller's cells, the links followed through
# (`link_by_overlap`); no mask dropped as spanning several things, and no growing (a cell no mask landed on keeps its
# geometric cluster). The masks bench judged SAM's masks and today's linking together against geometry alone (+177
# matched on dev, lab/20261220-masks-bench), never the linking apart; this is what today's drop, agreement across views
# and growing are judged against.
SIMPLEST_INSTANCES = False
# Today's three steps, each added alone to the simplest version (read only with `SIMPLEST_INSTANCES`), so each is
# judged by what it adds, as box fit's steps were. Together they are today's stage: the simplest with all three gives
# today's instances cell for cell. Today's stage beat the simplest on dev by +69 matched objects and -10.82 cm of seen
# depth, merging 16 of 188 seen objects against 51 and boxing no cluster no mask landed on (35 boxes over 2 m3 in the
# simplest; lab/20261222-instances-bench), so the three steps earned their place together but not yet apart.
# `SIMPLEST_DROP`: masks that more than `SPLIT_SHARE` of the other frames split are dropped before linking
# (`undersegmented`).
SIMPLEST_DROP = False
# `SIMPLEST_AGREE`: masks linked by agreement across views (`link_by_views`) in place of shared cells.
SIMPLEST_AGREE = False
# `SIMPLEST_GROW`: a cell no mask landed on joins the nearest group it is connected to (`grow`), as `GROW_GROUPS`.
SIMPLEST_GROW = False
# Whether SAM's masks are linked as SAM3D (arXiv 2306.03908) links them, the plainest published lifter: the same rule as
# `SIMPLEST_INSTANCES`, but merged bottom-up over the read frames in capture order, each frame with the next, then the
# merged groups pairwise, until one is left (`merge_bottom_up`); no drop and no growing either. Neighbouring frames
# mostly see the same side of a thing, and each level compares merged groups rather than every mask with every mask, so
# it chains less through a mask that spills onto a neighbour.
SAM3D_MERGE = False
# Two masks (or merged groups) are one thing when they share more than this share of the smaller's cells: SAM3D's
# published bidirectional merging (its delta, 0.5, checked against the paper), and one of the two overlap rules measured
# when this stage was first built on panoptic segments (lab/20261209-instances: 37 of 102 seen objects left split).
OVERLAP_SHARE = 0.5
# How many given frames there are for each one whose SAM masks are read (1: every frame). A frame left out is as if SAM
# had never been asked of it: its masks are not lifted and it casts no vote on linking; the fused cells and the shell
# still come from every frame. `aomma sam-cache` asks SAM only of the frames read (`frames_to_read`). SAM costs about
# 25 s of server time a frame (lab/20261220-masks-bench). On 14 dev venues, 1 frame in 4 by pose loses nothing against
# every frame: a 5% fall in matched objects ruled out (p 0.009; +33 matched), seen depth -1.64 cm [-6.25, +1.91], no
# guard refused, for a quarter of SAM's time; 1 in 8 did not rule out the fall (p 0.21; lab/20261221-masks-frames).
MASK_FRAMES_EVERY = 4
# Whether the frames whose masks are read are picked farthest-first by camera pose (metres apart and degrees between
# their views, in the walk's own units, `data.walk.WalkRule.apart_m` and `apart_deg`) rather than every Nth in capture
# order: the same count either way. Thinning in time keeps too much of a slow pan and can drop a spot the camera passed
# in two or three frames; by pose, a fast sweep keeps more frames than a slow one. At 1 in 4 both lost nothing on dev;
# by pose with more margin (p 0.009 against 0.020 for a 5% fall), more matched (+33 against +20) and fewer off-shell
# cells seen by no frame read (median 32.8% against 35.4%; lab/20261221-masks-frames).
MASK_FRAMES_BY_POSE = True
# Whether a cell no segment landed on joins the group of the nearest voted cell it is connected to (through cells
# within `LINK_M`), before any geometric cluster is made: off-shell cells touching no group keep their cluster. Where
# masks cover only part of a thing (a frame sees one side), the rest otherwise became an instance of its own: 130 of
# the 222 objects SAM's instances split on the train rooms (lab/20261213-sam-splits). With it the train rooms' recall
# rose 19.7% to 22.1% and merges fell 154 to 104, though leftover cells often join a neighbour's group (spill 52 to
# 148; lab/20261213-grow-groups); the user's eye preferred it on 5 of 10 blind pairs to 1, and on OfficeA.
GROW_GROUPS = True
# Whether two masks of one frame that each hold the other (`CONTAIN_SHARE` of each other's cells) are folded into one
# segment before linking. SAM is asked again until a frame's thing pixels are covered and often answers with the same
# thing again, so on 3 train runs 129 pairs of a frame's masks overlapped at IoU over 0.9. Kept apart, the frame that
# made them holds each in its own mask and so speaks against linking them, and one dissent needs about ten agreeing
# frames to outvote at `AGREE_SHARE` 0.9: of 144 same-frame pairs sharing over 80% of their cells, 76 were linked.
FOLD_FRAME_DUPLICATES = False
# Whether linked groups that touch in 3D are merged after linking, before `assign` and grow (`merge_touching`). Linking
# needs frames that see both pieces: 145 of 506 extra pieces had no frame seeing both them and their object's main
# piece, so they stay apart however much they touch (duplicates per matched object: base 0.90, sam 1.74, grow 1.68 on
# the train rooms). A frame that sees both and holds them in different masks, or shows either split, vetoes the merge.
MERGE_3D = False
# Whether SAM's masks are associated by one clustering of small 3D patches (`stages.association`) in place of linking,
# the undersegmented drop, the cell vote, grow and the 3D merge (`GROW_GROUPS`, `MERGE_3D` and `FOLD_FRAME_DUPLICATES`
# are then not read). Of the 203 duplicate boxes on the train rooms, 183 were fragments a median 2% of their object's
# volume, cut by one frame's masks that ten agreeing frames were needed to outvote, by near-identical frames of a burst
# voting apart, or grown from cells no mask held (lab/20261215-pipeline-review, agent 4). Off: tried offline on the
# train rooms it lost 29 of 138 matched objects to merges in both weightings (lab/20261217-cluster-patches/report.md):
# across a real boundary between touching objects, today's masks hold both sides together on about half the patch
# pairs and separate them on under a fifth, so a weighing of them merges; to be tried again on better masks.
CLUSTER_PATCHES = False
# Two groups touch when this many pairs of their voted cells lie within `LINK_M`: an edge about 10 cm long at 2 cm
# cells, so a corner or a stray cell is not contact (the value the user's eye test of unseen pairs drew them with).
MERGE_CONTACT = 5
# Two touching groups no frame sees both of merge only across a smooth or convex join: their contact cells' normals
# turn less than this, or the join bulges out ((n_a - n_b) . (x_a - x_b) > 0, as LCCP reads convexity). Set before the
# user's marks on 30 such train pairs, which agreed with this rule on 16 of 24 deciding pairs and with never merging
# on 8-10 (lab/20261215-unseen-pairs/report.md): a concave crease is mostly two things, or a thing against the wall.
SMOOTH_DEG = 20.0
# A frame sees a segment when its LiDAR lands on this share of the segment's cells (MaskClustering's released ScanNet
# value, 0.3: a thing seen from the side shows a third of its cells or less to any one frame).
VISIBLE_SHARE = 0.3
# A frame's mask holds a segment when it covers this share of the segment's cells that frame sees (MaskClustering's
# released ScanNet value; its AP is flat over 0.7-0.9).
CONTAIN_SHARE = 0.8
# Two segments are one thing when this share of the frames seeing both show them inside one mask (MaskClustering's
# released ScanNet value; the least flat of its numbers, 0.8-1.0 moved its AP by about 1).
AGREE_SHARE = 0.9
# A segment is dropped as spanning several things when more than this share of the other frames seeing it split it
# across masks (MaskClustering's released ScanNet value; its AP is flat over 0.2-0.4).
SPLIT_SHARE = 0.3

INSTANCES_FILE = "instances.json"
# int32, one per fused cell: its instance; -1 off the shell but in none (too small), -2 the shell's or under the floor.
CELLS_FILE = "instance_cells.npy"
IN_NONE, SHELL = -1, -2
FRAMES_DIR = "frames"  # <run>/frames/<frame>/input.jpg and panoptic.npz, as `backends/panoptic.py` reads a run
# <run>/association/<frame>/input.jpg and sam.npz: the frames a `dense+assoc` run is given for matching masks only,
# apart from the given frames so that nothing reading those (the meaning stage, the dashboard) meets them.
ASSOCIATION_DIR = "association"
PANOPTIC_FILE = "panoptic.npz"
# Each read frame's pixels the instances hold (`held_pixels`), beside the frame's masks.
HELD_FILE = "held.npz"
# The size a frame is segmented at: 1024 px on its long side, as a run's input.jpg, the size Mask2Former was checked at.
SEGMENT_LONG_PX = 1024


@dataclass
class Segment:
    """One frame's panoptic segment, lifted: which frame, its id in that frame's panoptic.npz, its label, and how many
    off-shell cells it landed on."""

    frame: str
    segment: int
    label: str
    cells: int


@dataclass
class Instance:
    """One thing found in 3D. `label` is the segment label carried by most of its segments' cells (None when no
    segment landed on it: geometry alone); `low` and `high` bound its cells (run's world, metres); `segments` are the
    frames' segments most of whose cells it holds, the views that show it."""

    id: int
    label: str | None
    cells: int
    centre: list[float]
    low: list[float]
    high: list[float]
    segments: list[Segment] = field(default_factory=list)


# Fields left out of instances.json at their defaults, so a run that uses neither writes the file it wrote before they
# existed: the thinning's (`MASK_FRAMES_EVERY` 1: every frame read, nothing to record) and the held pixels' file.
_THINNING_DEFAULTS = {"mask_frames": None, "mask_frames_every": 1, "mask_frames_by_pose": False,
                      "cells_seen_by_any": None, "cells_seen_by_read": None, "coverage_seconds": None,
                      "held": None}


@dataclass
class Instances:
    """A run's instances, with counts of what made them."""

    frame: str
    cells: int  # fused cells in the run
    off_shell: int  # of them off the shell and above the floor
    segments: int  # frames' segments lifted
    groups: int  # groups the segments linked into
    instances: list[Instance]
    # What the segments were: "panoptic" (Mask2Former's, linked by label), "sam" (SAM 3.1's, linked by views), or
    # "none" (`NO_MASKS`: geometry alone).
    masks: str = "panoptic"
    # With SAM's masks and only some frames read: the frames whose masks were read (`mask_frames`), by the settings they
    # were picked with. None where every frame was read.
    mask_frames: list[str] | None = None
    mask_frames_every: int = 1
    mask_frames_by_pose: bool = False
    # Where only some frames' masks were read: the off-shell cells any given frame's sure LiDAR lands on, those a frame
    # whose masks were read lands on, and the seconds counting them took (not part of making the instances).
    cells_seen_by_any: int | None = None
    cells_seen_by_read: int | None = None
    coverage_seconds: float | None = None
    # Where each read frame's pixels the instances hold were written (`HELD_FILE` in the frame's folder, `held_pixels`);
    # None where they were not (geometry alone, panoptic segments, or a run made before they were kept).
    held: str | None = None

    def write(self, run_dir: Path) -> None:
        # The thinning's fields are left out where they hold their defaults, so a run that reads every frame writes the
        # file it wrote before they existed, byte for byte.
        data = {k: v for k, v in asdict(self).items()
                if not (k in _THINNING_DEFAULTS and v == _THINNING_DEFAULTS[k])}
        (run_dir / INSTANCES_FILE).write_text(json.dumps(data, indent=1) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> "Instances":
        data = json.loads((run_dir / INSTANCES_FILE).read_text())
        found = [Instance(**{**i, "segments": [Segment(**s) for s in i["segments"]]}) for i in data.pop("instances")]
        return cls(**data, instances=found)


def on_shell(points: np.ndarray, planes: list[S.Plane]) -> np.ndarray:
    """Which points lie within `OFF_SHELL_M` of a plane's built cells (the cell they fall in, or one next to it)."""
    hit = np.zeros(len(points), bool)
    for p in planes:
        q = points - p.origin
        near = np.abs(q @ p.normal) <= OFF_SHELL_M
        a = np.floor(q @ p.u / S.CELL_M).astype(int)
        b = np.floor(q @ p.v / S.CELL_M).astype(int)
        grown = ndimage.binary_dilation(p.mask)
        inside = near & (a >= 0) & (b >= 0) & (a < grown.shape[0]) & (b < grown.shape[1])
        built = np.zeros(len(points), bool)
        built[inside] = grown[a[inside], b[inside]]
        hit |= built
    return hit


def off_shell(points: np.ndarray, planes: list[S.Plane], found: dict) -> np.ndarray:
    """Which fused cells are things' to split: off every built shell cell and, where a floor was found, above it."""
    off = ~on_shell(points, planes)
    floor = found["floor"]
    if floor.get("found") and not floor.get("refused"):
        off &= points[:, 2] > floor["level"] + ABOVE_FLOOR_M
    return off


def _graph(points: np.ndarray):
    """The cells as a graph: an edge between every two within `LINK_M` (one surface), both ways, as a CSR matrix."""
    pairs = cKDTree(points).query_pairs(LINK_M, output_type="ndarray")
    rows, cols = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(points), len(points))).tocsr()


def clusters(points: np.ndarray) -> np.ndarray:
    """Each point's connected cluster (cells within `LINK_M`), numbered from 0; -1 for clusters under `MIN_CELLS`."""
    _, label = connected_components(_graph(points), directed=False)
    keep = np.bincount(label)[label] >= MIN_CELLS
    out = np.full(len(points), -1)
    _, out[keep] = np.unique(label[keep], return_inverse=True)
    return out


def _keys(points: np.ndarray) -> np.ndarray:
    """Each point's fusion cell (`stages.fuse` keys its cells the same way)."""
    return np.floor(points / VOXEL_M).astype(np.int64)


def _packed(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each key packed into one int64, and which keys were in range to be packed: `CellIndex.BITS` to a number,
    offset to be positive. 2^20 cells of 2 cm is 21 km either way, far past any venue; a point farther out lands on no
    cell. A layout, not a tunable: no result depends on it."""
    bits = CellIndex.BITS
    offset = 1 << (bits - 1)
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    fits = (np.abs(keys) < offset).all(1)
    k = np.where(fits[:, None], keys, 0) + offset
    return (k[:, 0] << (2 * bits)) | (k[:, 1] << bits) | k[:, 2], fits


class CellIndex:
    """The off-shell cells by key, sorted for lookup: a frame's pixels are matched to cells by one sorted search. Looked
    up one pixel at a time in a dict of key tuples, the lifting took 59 of the instance stage's 84 s on 44358471's
    67 frames (lab/20261219-control-walk), in Python, on one core."""

    BITS = 21  # each of a key's three numbers, packed into one int64

    def __init__(self, keys: np.ndarray, values: np.ndarray):
        packed, fits = _packed(keys)
        packed, values = packed[fits], np.asarray(values, np.int64)[fits]
        order = np.argsort(packed, kind="stable")
        packed, values = packed[order], values[order]
        # A key given twice keeps its last value, as a dict built in that order does.
        last = np.r_[packed[1:] != packed[:-1], True] if len(packed) else np.zeros(0, bool)
        self.keys, self.values = packed[last], values[last]

    @classmethod
    def of_points(cls, points: np.ndarray) -> "CellIndex":
        """Each point's cell to its number in `points`."""
        return cls(_keys(points), np.arange(len(points)))

    @classmethod
    def from_dict(cls, index: dict[tuple, int]) -> "CellIndex":
        """From a dict of key tuples to numbers, as earlier code built them."""
        keys = np.array(list(index), np.int64).reshape(-1, 3)
        return cls(keys, np.fromiter(index.values(), np.int64, len(index)))

    def at(self, points: np.ndarray) -> np.ndarray:
        """Each point's cell number, -1 where its cell is not in the index."""
        found = np.full(len(points), -1, np.int64)
        if not len(points) or not len(self.keys):
            return found
        packed, fits = _packed(_keys(points))
        where = np.minimum(np.searchsorted(self.keys, packed), len(self.keys) - 1)
        hit = fits & (self.keys[where] == packed)
        found[hit] = self.values[where[hit]]
        return found


def _as_index(index) -> CellIndex:
    return index if isinstance(index, CellIndex) else CellIndex.from_dict(index)


def _cells(pixel_cell: np.ndarray) -> frozenset:
    """The cells some of these pixels landed on (`CellIndex.at`'s numbers, -1 for none)."""
    return frozenset(np.unique(pixel_cell[pixel_cell >= 0]).tolist())


def _pixel_cells(frame, size: tuple[int, int], index: CellIndex) -> np.ndarray:
    """(rows, cols): the off-shell cell each pixel's sure LiDAR lands on at `size` (width, height), -1 for none."""
    cols, rows = size
    depth = frame.upsampled_depth((cols, rows))
    i = frame.intrinsics
    fx, fy = i["fx"] * cols / i["width"], i["fy"] * rows / i["height"]
    cx, cy = i["cx"] * cols / i["width"], i["cy"] * rows / i["height"]
    v, u = np.mgrid[0:rows, 0:cols]
    sure = np.isfinite(depth)
    d = depth[sure]
    camera = np.stack([(u[sure] + 0.5 - cx) / fx * d, -(v[sure] + 0.5 - cy) / fy * d, -d], -1)
    pose = np.linalg.inv(VENUE_RUN_TO_SCAN) @ frame.camera_to_world
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    found = np.full((rows, cols), -1, np.int64)
    found[sure] = index.at(world)
    return found


def lift(frame, segments: np.ndarray, info: list[dict], index: CellIndex | dict[tuple, int]
         ) -> list[tuple[Segment, frozenset]]:
    """A frame's segments (not the shell's) lifted through its own sure LiDAR onto the off-shell cells (`index`: cell
    key to off-shell number), each with the cells it landed on; those under `MIN_SEGMENT_CELLS` are dropped."""
    rows, cols = segments.shape
    pixel_cell = _pixel_cells(frame, (cols, rows), _as_index(index))
    found = []
    for s in info:
        label = s["label"].strip()
        if label in SHELL_LABELS:
            continue
        cells = _cells(pixel_cell[segments == s["id"]])
        if len(cells) >= MIN_SEGMENT_CELLS:
            found.append((Segment(frame.name, int(s["id"]), label, len(cells)), cells))
    return found


def visible_cells(frame, size: tuple[int, int], index: CellIndex | dict[tuple, int],
                  pixel_cell: np.ndarray | None = None) -> frozenset:
    """The off-shell cells (`index`) a frame's sure LiDAR lands on, at the segmenting `size` (width, height); given
    `pixel_cell` (`_pixel_cells` at that size), read from it."""
    return _cells(_pixel_cells(frame, size, _as_index(index)) if pixel_cell is None else pixel_cell)


def lift_masks(frame, masks: np.ndarray, index: CellIndex | dict[tuple, int], pixel_cell: np.ndarray | None = None
               ) -> list[tuple[Segment, frozenset]]:
    """A frame's SAM masks ((N, H, W) booleans) lifted through its own sure LiDAR onto the off-shell cells, as `lift`
    lifts panoptic segments, with no label; those under `MIN_SEGMENT_CELLS` are dropped. `pixel_cell` as for
    `visible_cells`."""
    if not len(masks):
        return []
    rows, cols = masks.shape[1:]
    if pixel_cell is None:
        pixel_cell = _pixel_cells(frame, (cols, rows), _as_index(index))
    found = []
    for n, mask in enumerate(masks):
        cells = _cells(pixel_cell[mask])
        if len(cells) >= MIN_SEGMENT_CELLS:
            found.append((Segment(frame.name, n, "", len(cells)), cells))
    return fold_duplicates(found) if FOLD_FRAME_DUPLICATES else found


def fold_duplicates(found: list[tuple[Segment, frozenset]]) -> list[tuple[Segment, frozenset]]:
    """One frame's lifted masks with each pair that holds one another (`CONTAIN_SHARE` of each other's cells, the
    linker's own rule for a mask holding a segment) made one segment: the first mask's, with both masks' cells. A
    mask inside a larger one that does not hold it back (a cushion on a sofa) stays its own."""
    kept: list[tuple[Segment, frozenset]] = []
    for segment, cells in found:
        for i, (first, held) in enumerate(kept):
            common = len(cells & held)
            if common >= CONTAIN_SHARE * len(cells) and common >= CONTAIN_SHARE * len(held):
                union = held | cells
                kept[i] = (Segment(first.frame, first.segment, first.label, len(union)), union)
                break
        else:
            kept.append((segment, cells))
    return kept


# A segment's state in a frame that sees it, beside the number of the mask holding it: masks cover its cells there but
# no one mask holds them (evidence it is not one thing with each), or no mask covers them (SAM was not asked: no
# evidence either way).
SPLIT, UNCOVERED = -2, -1


def _containers(lifted: list[tuple[Segment, frozenset]], visible: dict[str, frozenset]
                ) -> tuple[dict[tuple[int, str], int], dict[int, set[str]]]:
    """For each segment, the frames that see it (`VISIBLE_SHARE`) and, in each, the mask holding it
    (`CONTAIN_SHARE` of the cells that frame sees; the largest such overlap, the first of equals), else `SPLIT` where
    the frame's masks together cover that share, else `UNCOVERED`.

    Counted with sparse products rather than set by set: every segment against every frame is quadratic in the frames,
    160 of the instance stage's 220 s on 47333603's 651 frames. A frame's masks are lifted from the same pixels as what
    it sees, so their cells lie inside its view, and the cells of the view a mask holds are the cells the two segments
    share. Where a mask's cells were not inside its frame's view, the sets are intersected as they stand."""
    if any(cells - visible.get(segment.frame, frozenset()) for segment, cells in lifted):
        return _containers_by_sets(lifted, visible)
    from scipy.sparse import csr_matrix

    frames = list(visible)
    n_cells = 1 + max([max(c) for _, c in lifted if c] + [max(v) for v in visible.values() if v] + [0])

    def rows(sets: list[frozenset]):
        lengths = [len(c) for c in sets]
        cols = np.fromiter((x for c in sets for x in c), np.int64, sum(lengths))
        indptr = np.r_[0, np.cumsum(lengths)]
        return csr_matrix((np.ones(len(cols), np.int32), cols, indptr), shape=(len(sets), n_cells))

    segs = rows([c for _, c in lifted])
    size = np.diff(segs.indptr)
    shown = (segs @ rows([visible[f] for f in frames]).T).tocsc()  # (segment, frame): cells of it the frame sees
    by_frame: dict[str, list[int]] = defaultdict(list)
    for n, (segment, _) in enumerate(lifted):
        by_frame[segment.frame].append(n)
    found: dict[tuple[int, int], int] = {}
    for j, frame in enumerate(frames):
        lo, hi = shown.indptr[j], shown.indptr[j + 1]
        n_shown, counts = shown.indices[lo:hi], shown.data[lo:hi]
        keep = counts >= VISIBLE_SHARE * size[n_shown]
        n_shown, counts = n_shown[keep], counts[keep]
        if not len(n_shown):
            continue
        masks = by_frame.get(frame, [])
        if masks:
            common = (segs[n_shown] @ segs[masks].T).toarray()  # (seen segment, frame's mask): cells both hold
            union = (segs[n_shown] @ rows([frozenset().union(*(lifted[m][1] for m in masks))]).T).toarray()[:, 0]
        for k, n in enumerate(n_shown.tolist()):
            best = UNCOVERED
            if masks:
                held = common[k] >= CONTAIN_SHARE * counts[k]
                if held.any():
                    best = masks[int(np.argmax(np.where(held, common[k], -1)))]
                elif union[k] >= CONTAIN_SHARE * counts[k]:
                    best = SPLIT
            found[(n, j)] = best
    container, seen_by = {}, defaultdict(set)
    for (n, j) in sorted(found):  # segment by segment, frames in `visible`'s order, as the sets were walked
        seen_by[n].add(frames[j])
        container[(n, frames[j])] = found[(n, j)]
    return container, seen_by


def _containers_by_sets(lifted: list[tuple[Segment, frozenset]], visible: dict[str, frozenset]
                        ) -> tuple[dict[tuple[int, str], int], dict[int, set[str]]]:
    """`_containers` set by set, for masks whose cells are not inside their frame's view."""
    by_frame: dict[str, list[int]] = defaultdict(list)
    for n, (segment, _) in enumerate(lifted):
        by_frame[segment.frame].append(n)
    container, seen_by = {}, defaultdict(set)
    for n, (_, cells) in enumerate(lifted):
        for frame, view in visible.items():
            shown = cells & view
            if len(shown) < VISIBLE_SHARE * len(cells):
                continue
            seen_by[n].add(frame)
            best, best_overlap, union = UNCOVERED, 0, set()
            for m in by_frame.get(frame, []):
                common = shown & lifted[m][1]
                union |= common
                if len(common) >= CONTAIN_SHARE * len(shown) and len(common) > best_overlap:
                    best, best_overlap = m, len(common)
            if best == UNCOVERED and len(union) >= CONTAIN_SHARE * len(shown):
                best = SPLIT
            container[(n, frame)] = best
    return container, seen_by


def undersegmented(lifted: list[tuple[Segment, frozenset]], visible: dict[str, frozenset]) -> set[int]:
    """The segments that more than `SPLIT_SHARE` of the other frames with masks on them show `SPLIT`: one mask over
    several things."""
    container, seen_by = _containers(lifted, visible)
    dropped = set()
    for n, (segment, _) in enumerate(lifted):
        spoken = [container[(n, f)] for f in seen_by[n] if f != segment.frame and container[(n, f)] != UNCOVERED]
        if spoken and sum(1 for c in spoken if c == SPLIT) > SPLIT_SHARE * len(spoken):
            dropped.add(n)
    return dropped


def link_by_views(lifted: list[tuple[Segment, frozenset]], visible: dict[str, frozenset]) -> list[int]:
    """Each segment's group, by agreement across views and no label: two segments are linked when, of the frames
    whose masks cover both, at least `AGREE_SHARE` hold them in one mask; pairs more frames speak to are linked first
    and the links followed through. A frame whose masks hold one in a mask and split the other, or split both, speaks
    against the pair; a frame where no mask covers one of them says nothing either way (SAM was not asked there).
    Groups numbered by their first segment."""
    container, _ = _containers(lifted, visible)
    held_in: dict[int, set[str]] = defaultdict(set)
    for (n, frame), m in container.items():
        if m != UNCOVERED:
            held_in[n].add(frame)
    support: Counter = Counter()
    for frame in visible:
        held: dict[int, list[int]] = defaultdict(list)
        for n in range(len(lifted)):
            m = container.get((n, frame), -1)
            if m >= 0:
                held[m].append(n)
        for members in held.values():
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    support[(a, b)] += 1
    pairs = []
    for (a, b), agree in support.items():
        both = len(held_in[a] & held_in[b])
        if both and agree >= AGREE_SHARE * both:
            pairs.append((-both, a, b))
    parent = list(range(len(lifted)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, a, b in sorted(pairs):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = [root(n) for n in range(len(lifted))]
    number = {r: g for g, r in enumerate(sorted(set(roots)))}
    return [number[r] for r in roots]


def _incidence(cell_sets: list[frozenset], n_cells: int):
    """A (sets, cells) sparse 0/1 matrix: row i marks set i's cells."""
    rows = np.repeat(np.arange(len(cell_sets)), [len(c) for c in cell_sets])
    cols = np.fromiter((c for s in cell_sets for c in s), np.int64, int(rows.size))
    return coo_matrix((np.ones(rows.size, np.int32), (rows, cols)), shape=(len(cell_sets), n_cells)).tocsr()


def _overlapping(a: list[frozenset], b: list[frozenset], n_cells: int) -> list[tuple[int, int]]:
    """The pairs (i in `a`, j in `b`) sharing more than `OVERLAP_SHARE` of the smaller's cells."""
    if not a or not b:
        return []
    shared = (_incidence(a, n_cells) @ _incidence(b, n_cells).T).tocoo()
    size_a, size_b = np.array([len(s) for s in a]), np.array([len(s) for s in b])
    keep = shared.data > OVERLAP_SHARE * np.minimum(size_a[shared.row], size_b[shared.col])
    return list(zip(shared.row[keep].tolist(), shared.col[keep].tolist()))


def _numbered(parent: list[int]) -> list[int]:
    """Union-find roots as groups numbered by their first segment."""
    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = [root(n) for n in range(len(parent))]
    number: dict[int, int] = {}
    for r in roots:
        number.setdefault(r, len(number))
    return [number[r] for r in roots]


def _join(parent: list[int], a: int, b: int) -> None:
    while parent[a] != a:
        a = parent[a]
    while parent[b] != b:
        b = parent[b]
    if a != b:
        parent[max(a, b)] = min(a, b)


def link_by_overlap(lifted: list[tuple[Segment, frozenset]]) -> list[int]:
    """Each segment's group, the plainest way (`SIMPLEST_INSTANCES`): every pair of segments from different frames that
    share more than `OVERLAP_SHARE` of the smaller's cells is linked, and the links followed through. Groups numbered by
    their first segment."""
    cells = [c for _, c in lifted]
    n_cells = max((max(c) for c in cells if c), default=-1) + 1
    parent = list(range(len(lifted)))
    frames = [s.frame for s, _ in lifted]
    for i, j in _overlapping(cells, cells, n_cells):
        if i < j and frames[i] != frames[j]:
            _join(parent, i, j)
    return _numbered(parent)


def merge_bottom_up(lifted: list[tuple[Segment, frozenset]]) -> list[int]:
    """Each segment's group as SAM3D merges (`SAM3D_MERGE`): the frames in capture order (by name), each a block of its
    segments; neighbouring blocks merged pairwise, level by level, until one is left (an odd block out goes up as it
    is). Merging two blocks links each group of one to each group of the other sharing more than `OVERLAP_SHARE` of the
    smaller's cells, follows the links through, and gives each merged group the union of its cells. Groups numbered by
    their first segment."""
    cells = [c for _, c in lifted]
    n_cells = max((max(c) for c in cells if c), default=-1) + 1
    parent = list(range(len(lifted)))
    by_frame: dict[str, list[int]] = defaultdict(list)
    for n, (segment, _) in enumerate(lifted):
        by_frame[segment.frame].append(n)
    # A block is a list of groups, each (its segments, its cells).
    blocks = [[([n], cells[n]) for n in by_frame[f]] for f in sorted(by_frame)]
    while len(blocks) > 1:
        merged = []
        for k in range(0, len(blocks) - 1, 2):
            a, b = blocks[k], blocks[k + 1]
            local = list(range(len(a) + len(b)))
            for i, j in _overlapping([g[1] for g in a], [g[1] for g in b], n_cells):
                _join(local, i, len(a) + j)
            groups: dict[int, tuple[list[int], set]] = {}
            for x, (members, held) in enumerate(a + b):
                root = x
                while local[root] != root:
                    root = local[root]
                into = groups.setdefault(root, ([], set()))
                into[0].extend(members)
                into[1].update(held)
            for members, _ in groups.values():
                for m in members[1:]:
                    _join(parent, members[0], m)
            merged.append([(members, frozenset(held)) for members, held in groups.values()])
        if len(blocks) % 2:
            merged.append(blocks[-1])
        blocks = merged
    return _numbered(parent)


def link(lifted: list[tuple[Segment, frozenset]]) -> list[int]:
    """Each segment's group: segments from different frames with the same label and a shared cell are one thing,
    and the links are followed through (one group may span many frames). Groups numbered by their first segment."""
    parent = list(range(len(lifted)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_cell = defaultdict(list)
    for n, (_, cells) in enumerate(lifted):
        for cell in cells:
            by_cell[cell].append(n)
    for members in by_cell.values():
        for a in members:
            for b in members:
                sa, sb = lifted[a][0], lifted[b][0]
                if a < b and sa.frame != sb.frame and sa.label == sb.label:
                    ra, rb = root(a), root(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    roots = [root(n) for n in range(len(lifted))]
    number = {r: g for g, r in enumerate(sorted(set(roots)))}
    return [number[r] for r in roots]


def voted(n_points: int, lifted: list[tuple[Segment, frozenset]], groups: list[int]) -> np.ndarray:
    """Each cell's group by its segments' votes, as `assign` gives it before clusters and grow; -1 where none landed."""
    votes: dict[int, Counter] = defaultdict(Counter)
    for (_, cells), group in zip(lifted, groups):
        for cell in cells:
            votes[cell][group] += 1
    label = np.full(n_points, -1)
    for cell, count in votes.items():
        label[cell] = count.most_common(1)[0][0]
    return label


def join_turn(points: np.ndarray, normals: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, bool]:
    """How far the normals of two contact sides (cell indices `a`, `b`) turn from each other (degrees), and whether the
    join is smooth or convex (`SMOOTH_DEG`; convex when (n_a - n_b) . (x_a - x_b) > 0)."""
    na, nb = normals[a].mean(0), normals[b].mean(0)
    na, nb = na / (np.linalg.norm(na) + 1e-12), nb / (np.linalg.norm(nb) + 1e-12)
    angle = float(np.degrees(np.arccos(np.clip(na @ nb, -1.0, 1.0))))
    return angle, angle < SMOOTH_DEG or bool((na - nb) @ (points[a].mean(0) - points[b].mean(0)) > 0)


def _held_by(cells: frozenset, view: frozenset, masks: list[frozenset]) -> int | None:
    """The mask (index into `masks`) holding `CONTAIN_SHARE` of the cells a frame sees of `cells`, the largest such;
    else `SPLIT` where the frame's masks together cover that share, else None (the frame says nothing)."""
    shown = cells & view
    best, overlap, union = None, 0, set()
    for m, mask in enumerate(masks):
        common = shown & mask
        union |= common
        if len(common) >= CONTAIN_SHARE * len(shown) and len(common) > overlap:
            best, overlap = m, len(common)
    if best is None and len(union) >= CONTAIN_SHARE * len(shown):
        return SPLIT
    return best


def _verdict(a: frozenset, b: frozenset, visible: dict[str, frozenset], masks: dict[str, list[frozenset]]) -> str:
    """What the frames that see both (`VISIBLE_SHARE` of each) say of two touching groups: "apart" when one holds
    them in two masks of which neither holds the other, or shows either split across masks (evidence it is not one
    thing with the other); else "one" when one holds both in one mask; else "silent" (no frame sees both, or none
    that does has a mask on them). A part inside its whole is not evidence of two things."""
    agreed = False
    for frame, view in visible.items():
        if len(a & view) < VISIBLE_SHARE * len(a) or len(b & view) < VISIBLE_SHARE * len(b):
            continue
        frame_masks = masks.get(frame, [])
        ma, mb = _held_by(a, view, frame_masks), _held_by(b, view, frame_masks)
        if ma == SPLIT or mb == SPLIT:
            return "apart"
        if ma is None or mb is None:
            continue
        if ma == mb:
            agreed = True
            continue
        x, y = frame_masks[ma], frame_masks[mb]
        common = len(x & y)
        if common < CONTAIN_SHARE * len(x) and common < CONTAIN_SHARE * len(y):
            return "apart"
        agreed = True
    return "one" if agreed else "silent"


def merge_touching(points: np.ndarray, normals: np.ndarray, lifted: list[tuple[Segment, frozenset]],
                   groups: list[int], visible: dict[str, frozenset]) -> list[int]:
    """The groups after merging those that touch in 3D (`MERGE_CONTACT` pairs of voted cells within `LINK_M`). A frame
    that sees both and holds them in two masks, or shows either split, keeps them apart; one that holds both in one
    mask merges them; where no frame speaks (none sees both, or none that does has a mask on them) they merge only
    across a smooth or convex join (`SMOOTH_DEG`), the rule the user's eye set for pieces no frame saw together. Pairs merge most contact first, and every test is made
    again on the merged groups' cells, so a chain cannot join what a frame keeps apart. Each segment's new group: the
    lowest of those merged."""
    label = voted(len(points), lifted, groups)
    cells = {g: frozenset(np.flatnonzero(label == g).tolist()) for g in set(label.tolist()) if g >= 0}
    masks: dict[str, list[frozenset]] = defaultdict(list)
    for segment, segment_cells in lifted:
        masks[segment.frame].append(segment_cells)
    on = np.flatnonzero(label >= 0)
    if len(on) < 2:
        return list(groups)
    pairs = cKDTree(points[on]).query_pairs(LINK_M, output_type="ndarray")
    i, j = on[pairs[:, 0]], on[pairs[:, 1]]
    across = label[i] != label[j]
    contact: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)  # (a, b) -> (a's cell, b's cell)
    for x, y in zip(i[across].tolist(), j[across].tolist()):
        if label[x] > label[y]:
            x, y = y, x
        contact[(int(label[x]), int(label[y]))].append((x, y))
    parent = {g: g for g in cells}

    def root(g: int) -> int:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    members = {g: {g} for g in cells}
    for (a, b), touching in sorted(contact.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(touching) < MERGE_CONTACT:
            break
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        ca = frozenset().union(*(cells[g] for g in members[ra]))
        cb = frozenset().union(*(cells[g] for g in members[rb]))
        verdict = _verdict(ca, cb, visible, masks)
        if verdict == "apart":
            continue
        if verdict == "silent":
            side_a = np.unique([x for x, _ in touching])
            side_b = np.unique([y for _, y in touching])
            if not join_turn(points, normals, side_a, side_b)[1]:
                continue
        low, high = min(ra, rb), max(ra, rb)
        parent[high] = low
        members[low] |= members.pop(high)
    return [root(g) if g in parent else g for g in groups]


def assign(points: np.ndarray, lifted: list[tuple[Segment, frozenset]], groups: list[int]) -> np.ndarray:
    """Each off-shell cell's instance: the group whose segments landed on it in the most frames (a tie to the group
    whose segment came first in `lifted`, frames in name order), else its geometric cluster; groups and clusters under `MIN_CELLS` dropped, the rest numbered from 0 in
    that order (groups first)."""
    votes: dict[int, Counter] = defaultdict(Counter)
    for (_, cells), group in zip(lifted, groups):
        for cell in cells:
            votes[cell][group] += 1
    n_groups = max(groups) + 1 if groups else 0
    geometric = clusters(points)
    label = np.where(geometric >= 0, geometric + n_groups, -1)
    for cell, count in votes.items():
        label[cell] = count.most_common(1)[0][0]  # a tie goes to the group that landed on it first
    # The plain linkings grow nothing, unless the simplest is given growing as its one step.
    plain = SAM3D_MERGE or (SIMPLEST_INSTANCES and not SIMPLEST_GROW)
    if GROW_GROUPS and votes and not plain:
        voted = np.full(len(points), -1)
        for cell in votes:
            voted[cell] = label[cell]
        grown = grow(_graph(points), voted)
        label = np.where((voted < 0) & (grown >= 0), grown, label)
    sizes = np.bincount(label[label >= 0], minlength=1)
    label[(label >= 0) & (sizes[np.maximum(label, 0)] < MIN_CELLS)] = -1
    out = np.full(len(points), -1)
    _, out[label >= 0] = np.unique(label[label >= 0], return_inverse=True)
    return out


def grow(graph, label: np.ndarray) -> np.ndarray:
    """Every cell connected to a labelled one (`label` >= 0) takes the label of the nearest, counted in graph steps,
    all labels growing a step at a time; a cell two labels reach in the same step takes the lower-numbered cell's.
    Cells connected to no labelled cell stay -1."""
    out = label.copy()
    frontier = np.flatnonzero(out >= 0)
    while frontier.size:
        rows, cols = graph[frontier].nonzero()
        fresh = out[cols] < 0
        rows, cols = rows[fresh], cols[fresh]
        if not cols.size:
            break
        reached, first = np.unique(cols, return_index=True)  # rows run in frontier order: the lowest cell first
        out[reached] = out[frontier[rows[first]]]
        frontier = reached
    return out


def describe(points: np.ndarray, label: np.ndarray, lifted: list[tuple[Segment, frozenset]]) -> list[Instance]:
    """Each instance's record: its extent, the segments most of whose cells it holds, and its label by their cells."""
    owned: dict[int, list[Segment]] = defaultdict(list)
    for segment, cells in lifted:
        held = Counter(int(label[c]) for c in cells if label[c] >= 0)
        if held:
            instance, count = held.most_common(1)[0]
            if count * 2 > len(cells):
                owned[instance].append(segment)
    found = []
    for n in range(int(label.max()) + 1 if len(label) else 0):
        mine = points[label == n]
        names = Counter()
        for s in owned[n]:
            names[s.label] += s.cells
        found.append(Instance(n, min(names, key=lambda k: (-names[k], k)) if names else None, len(mine),
                              [round(float(x), 4) for x in mine.mean(0)], [round(float(x), 4) for x in mine.min(0)],
                              [round(float(x), 4) for x in mine.max(0)], owned[n]))
    return found


def mask_frames(frames: list, every: int, by_pose: bool) -> list[str]:
    """The names of the frames whose masks are read: all of them when `every` is 1, else ceil(n / every) of the n
    frames, in capture order (by name, as the stage reads them). By time, every `every`th from the first. By pose,
    farthest-first from the first: each next frame the one whose nearest kept frame is farthest, in the larger of metres
    apart over the walk's `apart_m` and degrees between the ways they look over its `apart_deg`
    (`data.arkitscenes.spread_from`); ties go to the earlier frame."""
    ordered = sorted(frames, key=lambda f: f.name)
    if every <= 1:
        return [f.name for f in ordered]
    if not by_pose:
        return [f.name for f in ordered[::every]]
    from aomma.data.walk import WalkRule

    rule = WalkRule()
    count = -(-len(ordered) // every)
    position = np.array([np.asarray(f.camera_to_world, float)[:3, 3] for f in ordered])
    look = np.array([-np.asarray(f.camera_to_world, float)[:3, 2] for f in ordered])

    def apart(i: int) -> np.ndarray:
        metres = np.linalg.norm(position - position[i], axis=1)
        degrees = np.degrees(np.arccos(np.clip(look @ look[i], -1, 1)))
        return np.maximum(metres / rule.apart_m, degrees / rule.apart_deg)

    chosen = [0]
    nearest = apart(0)
    nearest[0] = -np.inf
    while len(chosen) < count:
        best = int(np.argmax(nearest))
        chosen.append(best)
        nearest = np.minimum(nearest, apart(best))
        nearest[chosen] = -np.inf
    return [ordered[i].name for i in sorted(chosen)]


def frames_to_read(frames: list) -> list[str]:
    """The names of the frames whose SAM masks are read, by today's settings (`MASK_FRAMES_EVERY`,
    `MASK_FRAMES_BY_POSE`): the one rule for the instance stage and for `aomma sam-cache`, which asks SAM of these
    frames only. `frames` are the run's given frames, or the capture's views it will give (each with `name` and
    `camera_to_world`); a pick depends only on their names and poses, so both see the same frames."""
    return mask_frames(frames, MASK_FRAMES_EVERY, MASK_FRAMES_BY_POSE)


def build(fused: Fused, planes: list[S.Plane], found: dict, frames: list, panoptic: dict | None = None,
          sam: dict | None = None) -> tuple[np.ndarray, Instances]:
    """The run's instances from its fused cells, its shell (`planes`, and `found` from shell.json) and its given
    frames (`capture.GivenFrame`) with either their panoptic segments (`panoptic`: frame name to (segments, info)),
    linked by label, or their SAM masks (`sam`: frame name to (N, H, W) booleans), linked by views; with `NO_MASKS`,
    neither is read and the instances are the geometric clusters. Returns each fused cell's instance (`IN_NONE` or
    `SHELL` where it has none, as `CELLS_FILE` holds them) and the record."""
    off = off_shell(fused.points, planes, found)
    points = fused.points[off]
    index = CellIndex.of_points(points)
    lifted = []
    label = None
    if NO_MASKS:
        sam = panoptic = None
    read, coverage = None, (None, None, None)
    if sam is not None:
        read = frames_to_read(frames)
        kept = set(read)
        unread = [f for f in frames if f.name not in kept]
        frames = [f for f in frames if f.name in kept]
        visible = {}
        for frame in sorted(frames, key=lambda f: f.name):
            masks = sam[frame.name]
            size = (masks.shape[2], masks.shape[1])
            pixel_cell = _pixel_cells(frame, size, index)  # once a frame, for its masks and what it sees
            lifted += lift_masks(frame, masks, index, pixel_cell)
            visible[frame.name] = visible_cells(frame, size, index, pixel_cell)
        # Counted only where the caller hands over the masks of the frames left out as well (the fewer-frames round's
        # build did): a run's build has none for them, and counting would take longer than the stage itself (169 s
        # against 91 s over 21 venues at 1 frame in 4; lab/20261221-masks-frames).
        if unread and all(f.name in sam for f in unread):
            coverage = _coverage(unread, visible, sam, index)
    if sam is not None and CLUSTER_PATCHES:
        from aomma.stages import association

        label, n_groups, made = association.cluster(points, fused.normals[off], lifted, visible, frames)
        print(f"association: {made}", flush=True)
    elif sam is not None and SAM3D_MERGE:
        groups = merge_bottom_up(lifted)  # no drop of masks over several things
    elif sam is not None and SIMPLEST_INSTANCES:
        if SIMPLEST_DROP:
            dropped = undersegmented(lifted, visible)
            lifted = [x for n, x in enumerate(lifted) if n not in dropped]
        groups = link_by_views(lifted, visible) if SIMPLEST_AGREE else link_by_overlap(lifted)
    elif sam is not None:
        dropped = undersegmented(lifted, visible)
        lifted = [x for n, x in enumerate(lifted) if n not in dropped]
        groups = link_by_views(lifted, visible)
        if MERGE_3D:
            groups = merge_touching(points, fused.normals[off], lifted, groups, visible)
    elif NO_MASKS:
        groups = []  # every cell keeps its geometric cluster (`assign`)
    else:
        for frame in sorted(frames, key=lambda f: f.name):
            segments, info = panoptic[frame.name]
            lifted += lift(frame, segments, info, index)
        groups = link(lifted)
    if label is None:
        label = assign(points, lifted, groups)
        n_groups = len(set(groups))
    cell_label = np.full(len(fused.points), SHELL, np.int32)
    cell_label[off] = label
    record = Instances("run (+z up, metres)", len(fused.points), int(off.sum()), len(lifted), n_groups,
                       describe(points, label, lifted),
                       "none" if NO_MASKS else "sam" if sam is not None else "panoptic",
                       mask_frames=read if read is not None and MASK_FRAMES_EVERY > 1 else None,
                       mask_frames_every=MASK_FRAMES_EVERY if read is not None else 1,
                       mask_frames_by_pose=bool(MASK_FRAMES_BY_POSE) if read is not None else False,
                       cells_seen_by_any=coverage[0], cells_seen_by_read=coverage[1], coverage_seconds=coverage[2])
    return cell_label, record


def _coverage(unread: list, visible: dict, sam, index: CellIndex) -> tuple[int, int, float]:
    """How many off-shell cells any given frame sees, how many a frame whose masks were read sees (`visible`, by the
    frames read), and the seconds the frames left out took to count: a thinned run's coverage, timed apart so the
    stage's own seconds stay comparable with a run that reads every frame."""
    import time

    start = time.perf_counter()
    by_read = frozenset().union(*visible.values())
    by_any = set(by_read)
    for frame in unread:
        masks = sam[frame.name]
        by_any |= visible_cells(frame, (masks.shape[2], masks.shape[1]), index)
    return len(by_any), len(by_read), round(time.perf_counter() - start, 3)


def read_panoptic(folder: Path) -> tuple[np.ndarray, list[dict]]:
    """A frame's panoptic segments (one id per pixel) and their info, as `backends/panoptic.py` saved them."""
    saved = np.load(folder / PANOPTIC_FILE, allow_pickle=False)
    return saved["segments"], json.loads(str(saved["info"]))["segments"]


def held_pixels(frame, masks: np.ndarray, segments: dict[int, list[int]], cell_label: np.ndarray,
                index: CellIndex) -> np.ndarray:
    """One frame's pixels each instance holds, at its masks' size: an (H, W) int32 image of instance ids, -1 where no
    instance holds the pixel. An instance's record lists the masks most of whose cells it holds, whole, though it keeps
    only some of their cells: on OfficeA 48% of what those masks outline lands on the shell's cells, and 27-68% a venue
    on the ARKitScenes train venues (lab/20261220-officea-walk), so drawing them whole shows the VLM what the instance
    does not hold. Here an instance holds:

    - the pixels of its masks (`segments`: instance id to its mask numbers in this frame) whose sure LiDAR lands on one
      of its own cells (`cell_label`, every fused cell's instance; `index` over every fused cell);
    - the pixels of one of its masks with no sure depth (dark, glossy, thin or far: 21% of OfficeA's outlines), where
      most (over half) of that mask's pixels with sure depth land on its own cells. Dropping them all would cut thin
      and dark parts out of every outline; keeping them under a mask that is mostly another's would keep the spill.

    A pixel with depth lands on one cell, so it has one instance; a pixel with no depth under two instances' masks goes
    to the lower-numbered instance."""
    rows, cols = masks.shape[1:]
    pixel_cell = _pixel_cells(frame, (cols, rows), index)
    sure = np.isfinite(frame.upsampled_depth((cols, rows)))
    owner = np.where(pixel_cell >= 0, cell_label[np.maximum(pixel_cell, 0)], IN_NONE)
    held = np.full((rows, cols), -1, np.int32)
    for instance in sorted(segments):
        held[masks[segments[instance]].any(0) & (owner == instance)] = instance
    for instance in sorted(segments):
        for n in segments[instance]:
            measured = masks[n] & sure
            if measured.any() and (owner[measured] == instance).mean() > 0.5:
                held[masks[n] & ~sure & (held < 0)] = instance
    return held


def write_held(run_dir: Path, folders: dict[str, Path], frames: list, masks, cell_label: np.ndarray,
               record: Instances) -> list[str]:
    """Each read frame's `held_pixels` as `HELD_FILE` in its folder (`folders`: frame name to folder; `masks`: frame
    name to its (N, H, W) masks), for the frames any instance has a mask in; the record then names the file. Returns
    the files written, relative to the run."""
    from aomma.stages import fuse as F

    index = CellIndex.of_points(F.read(run_dir).points)
    by_frame: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for instance in record.instances:
        for s in instance.segments:
            by_frame[s.frame][instance.id].append(s.segment)
    given = {f.name: f for f in frames}
    written = []
    for name in sorted(by_frame):
        held = held_pixels(given[name], masks[name], by_frame[name], cell_label, index)
        np.savez_compressed(folders[name] / HELD_FILE, held=held)
        written.append(str((folders[name] / HELD_FILE).relative_to(run_dir)))
    record.held = HELD_FILE
    return written


def read_held(folder: Path) -> np.ndarray:
    """A frame's pixels the instances hold, as `write_held` wrote them."""
    return np.load(folder / HELD_FILE, allow_pickle=False)["held"]


def write(cell_label: np.ndarray, record: Instances, run_dir: Path) -> None:
    np.save(run_dir / CELLS_FILE, cell_label.astype(np.int32))
    record.write(run_dir)
