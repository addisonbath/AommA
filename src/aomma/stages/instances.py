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
mask spanning a table and the chair before it.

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
# Whether a cell no segment landed on joins the group of the nearest voted cell it is connected to (through cells
# within `LINK_M`), before any geometric cluster is made: off-shell cells touching no group keep their cluster. Where
# masks cover only part of a thing (a frame sees one side), the rest otherwise became an instance of its own: 130 of
# the 222 objects SAM's instances split on the train rooms (lab/20261213-sam-splits). With it the train rooms' recall
# rose 19.7% to 22.1% and merges fell 154 to 104, though leftover cells often join a neighbour's group (spill 52 to
# 148; lab/20261213-grow-groups); the user's eye preferred it on 5 of 10 blind pairs to 1, and on OfficeA.
GROW_GROUPS = True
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
PANOPTIC_FILE = "panoptic.npz"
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


@dataclass
class Instances:
    """A run's instances, with counts of what made them."""

    frame: str
    cells: int  # fused cells in the run
    off_shell: int  # of them off the shell and above the floor
    segments: int  # frames' segments lifted
    groups: int  # groups the segments linked into
    instances: list[Instance]
    # What the segments were: "panoptic" (Mask2Former's, linked by label) or "sam" (SAM 3.1's, linked by views).
    masks: str = "panoptic"

    def write(self, run_dir: Path) -> None:
        (run_dir / INSTANCES_FILE).write_text(json.dumps(asdict(self), indent=1) + "\n")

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


def lift(frame, segments: np.ndarray, info: list[dict], index: dict[tuple, int]) -> list[tuple[Segment, frozenset]]:
    """A frame's segments (not the shell's) lifted through its own sure LiDAR onto the off-shell cells (`index`: cell
    key to off-shell number), each with the cells it landed on; those under `MIN_SEGMENT_CELLS` are dropped."""
    rows, cols = segments.shape
    depth = frame.upsampled_depth((cols, rows))
    i = frame.intrinsics
    fx, fy = i["fx"] * cols / i["width"], i["fy"] * rows / i["height"]
    cx, cy = i["cx"] * cols / i["width"], i["cy"] * rows / i["height"]
    v, u = np.mgrid[0:rows, 0:cols]
    camera = np.stack([(u + 0.5 - cx) / fx * depth, -(v + 0.5 - cy) / fy * depth, -depth], -1)
    pose = np.linalg.inv(VENUE_RUN_TO_SCAN) @ frame.camera_to_world
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    found = []
    for s in info:
        label = s["label"].strip()
        if label in SHELL_LABELS:
            continue
        mask = (segments == s["id"]) & np.isfinite(depth)
        if not mask.any():
            continue
        cells = frozenset(index[k] for k in map(tuple, _keys(world[mask])) if k in index)
        if len(cells) >= MIN_SEGMENT_CELLS:
            found.append((Segment(frame.name, int(s["id"]), label, len(cells)), cells))
    return found


def visible_cells(frame, size: tuple[int, int], index: dict[tuple, int]) -> frozenset:
    """The off-shell cells (`index`) a frame's sure LiDAR lands on, at the segmenting `size` (width, height)."""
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
    return frozenset(index[k] for k in map(tuple, _keys(world)) if k in index)


def lift_masks(frame, masks: np.ndarray, index: dict[tuple, int]) -> list[tuple[Segment, frozenset]]:
    """A frame's SAM masks ((N, H, W) booleans) lifted through its own sure LiDAR onto the off-shell cells, as `lift`
    lifts panoptic segments, with no label; those under `MIN_SEGMENT_CELLS` are dropped."""
    if not len(masks):
        return []
    rows, cols = masks.shape[1:]
    depth = frame.upsampled_depth((cols, rows))
    i = frame.intrinsics
    fx, fy = i["fx"] * cols / i["width"], i["fy"] * rows / i["height"]
    cx, cy = i["cx"] * cols / i["width"], i["cy"] * rows / i["height"]
    v, u = np.mgrid[0:rows, 0:cols]
    camera = np.stack([(u + 0.5 - cx) / fx * depth, -(v + 0.5 - cy) / fy * depth, -depth], -1)
    pose = np.linalg.inv(VENUE_RUN_TO_SCAN) @ frame.camera_to_world
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    found = []
    for n, mask in enumerate(masks):
        mask = mask & np.isfinite(depth)
        cells = frozenset(index[k] for k in map(tuple, _keys(world[mask])) if k in index)
        if len(cells) >= MIN_SEGMENT_CELLS:
            found.append((Segment(frame.name, n, "", len(cells)), cells))
    return found


# A segment's state in a frame that sees it, beside the number of the mask holding it: masks cover its cells there but
# no one mask holds them (evidence it is not one thing with each), or no mask covers them (SAM was not asked: no
# evidence either way).
SPLIT, UNCOVERED = -2, -1


def _containers(lifted: list[tuple[Segment, frozenset]], visible: dict[str, frozenset]
                ) -> tuple[dict[tuple[int, str], int], dict[int, set[str]]]:
    """For each segment, the frames that see it (`VISIBLE_SHARE`) and, in each, the mask holding it
    (`CONTAIN_SHARE` of the cells that frame sees; the largest such overlap), else `SPLIT` where the frame's masks
    together cover that share, else `UNCOVERED`."""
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
    if GROW_GROUPS and votes:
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


def build(fused: Fused, planes: list[S.Plane], found: dict, frames: list, panoptic: dict | None = None,
          sam: dict | None = None) -> tuple[np.ndarray, Instances]:
    """The run's instances from its fused cells, its shell (`planes`, and `found` from shell.json) and its given
    frames (`capture.GivenFrame`) with either their panoptic segments (`panoptic`: frame name to (segments, info)),
    linked by label, or their SAM masks (`sam`: frame name to (N, H, W) booleans), linked by views. Returns each fused
    cell's instance (`IN_NONE` or `SHELL` where it has none, as `CELLS_FILE` holds them) and the record."""
    off = off_shell(fused.points, planes, found)
    points = fused.points[off]
    index = {k: n for n, k in enumerate(map(tuple, _keys(points)))}
    lifted = []
    if sam is not None:
        visible = {}
        for frame in sorted(frames, key=lambda f: f.name):
            masks = sam[frame.name]
            lifted += lift_masks(frame, masks, index)
            visible[frame.name] = visible_cells(frame, (masks.shape[2], masks.shape[1]), index)
        dropped = undersegmented(lifted, visible)
        lifted = [x for n, x in enumerate(lifted) if n not in dropped]
        groups = link_by_views(lifted, visible)
    else:
        for frame in sorted(frames, key=lambda f: f.name):
            segments, info = panoptic[frame.name]
            lifted += lift(frame, segments, info, index)
        groups = link(lifted)
    label = assign(points, lifted, groups)
    cell_label = np.full(len(fused.points), SHELL, np.int32)
    cell_label[off] = label
    record = Instances("run (+z up, metres)", len(fused.points), int(off.sum()), len(lifted), len(set(groups)),
                       describe(points, label, lifted), "sam" if sam is not None else "panoptic")
    return cell_label, record


def read_panoptic(folder: Path) -> tuple[np.ndarray, list[dict]]:
    """A frame's panoptic segments (one id per pixel) and their info, as `backends/panoptic.py` saved them."""
    saved = np.load(folder / PANOPTIC_FILE, allow_pickle=False)
    return saved["segments"], json.loads(str(saved["info"]))["segments"]


def write(cell_label: np.ndarray, record: Instances, run_dir: Path) -> None:
    np.save(run_dir / CELLS_FILE, cell_label.astype(np.int32))
    record.write(run_dir)
