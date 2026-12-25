"""One association step for the instance stage: the off-shell cells cut into small patches, and the patches clustered
by every viewpoint's masks and the shape of each join, weighed together.

The chain it stands in for (link masks by views, drop undersegmented masks, give each cell to the group most masks put
it in, grow, fold, merge) weighs each kind of evidence alone, with a veto or a threshold. On the 8 scored train rooms
its main error was fragments: 183 of 203 duplicate boxes were pieces a median 2% of their object's box volume
(lab/20261215-pipeline-review, agent 4). They came from:

- one frame's masks cutting an object into side-by-side parts (SAM gives one mask per prompt, often a part), a veto
  that at `instances.AGREE_SHARE` 0.9 takes about ten agreeing frames to outvote (67 of the 183);
- near-identical frames of one burst cutting it differently, each counted as a vote of its own (40): a run's 23
  frames are a median of about 6 viewpoints;
- cells no mask held, grown into whichever group reached them first (33), and pieces no frame saw together (29).

So here frames that stand together (`VIEWPOINT_M`, `VIEWPOINT_DEG`) are one viewpoint and speak once, by the majority
of their frames, and every decision is one weighing over the whole room: correlation clustering by greedy additive edge
contraction over 3D patches, as the training-free lifters that take 3D segments as units and masks as votes do (SAI3D,
Open3DIS, MV3DIS). A viewpoint that separates two patches weighs far more than one that holds them together: SAM's
masks often take in a neighbour (`apart_weight`).

1. Patches (`patches`): the off-shell cells grown from seeds `PATCH_M` apart over the cell graph (`instances.LINK_M`),
   never across a concave crease or between two disjoint masks of any frame.
2. Mask votes (`pair_votes`): for two units (patches, or clusters of them) and a frame that sees both, "one" where the
   masks holding either are the same masks, "apart" where no mask holds both and two that are not one inside the other
   hold them, else nothing. A part inside its whole (a vase inside the sideboard's mask, a door inside the cabinet's)
   is evidence neither way, as `instances._verdict` reads it. A viewpoint votes by its frames' majority.
3. Join votes (`join_votes`): two touching patches across a smooth or convex join +1, across a concave crease -1
   (`instances.join_turn`, the rule the user's eye set for pieces no frame saw together).
4. Clustering (`cluster`): each touching pair of patches weighs `VIEW_WEIGHT` for each viewpoint saying one,
   `apart_weight()` against for each saying apart, and `JOIN_WEIGHT` for or against by its join; the two clusters
   joined by the largest summed weight merge first, their weights adding, until none is positive (`contract`). Then
   clusters that do not touch but some mask holds together (a thing seen in two pieces, its middle hidden) are weighed
   by the viewpoints alone and merged while positive (`join_apart`).

Clusters under `instances.MIN_CELLS` are no instance. Cells are the off-shell cells (`instances.off_shell`), in the
run's world (+z up), metres.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from aomma.stages import instances as I

# Patches grow from seeds this far apart (one per cube of this side that holds cells): about 10 cm across, 25 cells of
# a flat surface at 2 cm, half the smallest instance (`instances.MIN_CELLS`), so a crease the normals miss or a mask
# edge no frame drew joins at most half an instance's worth of one thing to another.
PATCH_M = 0.10
# Frames this close in both position and heading are one viewpoint and vote once: shot roles' "apart"
# (`data.scanroles.RoleRule`). Keyframes come in bursts 0.1 s apart, and a run's 23 frames are a median of about 6
# viewpoints at these limits (lab/20261215-pipeline-review, agent 4).
VIEWPOINT_M = 0.5
VIEWPOINT_DEG = 30.0
# A viewpoint saying one weighs this, and a join's shape as much as one viewpoint (the pipeline review's design, "a
# viewpoint's word equals one join"; lab/20261215-pipeline-review, agent 4). Measured on the 8 train rooms'
# touching patch pairs against CA-1M's boxes (lab/20261217-cluster-patches/vote-reliability.txt), a smooth or convex
# join is as much evidence of one thing as a viewpoint saying one (log-likelihood ratio +0.23 each), a concave crease
# about three times as much against (-0.74). Set by the design's reason, not fitted.
VIEW_WEIGHT = 1.0
JOIN_WEIGHT = 1.0


def apart_weight() -> float:
    """What a viewpoint saying apart weighs against one saying one: `instances.AGREE_SHARE` / (1 - it), 9 at 0.9, so
    the masks hold a pair together exactly when MaskClustering's agreement rule (the linking's own) would link it,
    counted by viewpoints instead of frames. Measured on the train rooms (lab/20261217-cluster-patches/
    vote-reliability.txt): of the viewpoints that speak on a pair, 94% say one within one object but 75% still say one
    across two, while apart is 6% within and 25% across, so an apart carries about 6.5 times a one's evidence."""
    return I.AGREE_SHARE / (1.0 - I.AGREE_SHARE)


@dataclass
class Masks:
    """Every frame's lifted masks, as the votes read them: each mask's frame (index into `frames`), its bit within that
    frame (masks of one frame are numbered from 0, at most 64), its cells (indices into the off-shell cells), and for
    each frame the masks nested with each of its masks (one holding `instances.CONTAIN_SHARE` of the other, itself
    included) as bits."""

    frames: list[str]
    frame: np.ndarray  # (M,) int
    bit: np.ndarray  # (M,) int
    cells: list[np.ndarray]
    nested: list[np.ndarray]  # per frame, (masks in it,) uint64
    visible: list[np.ndarray]  # per frame, the off-shell cells its LiDAR lands on

    @classmethod
    def of(cls, lifted: list[tuple[I.Segment, frozenset]], visible: dict[str, frozenset]) -> "Masks":
        frames = sorted(visible)
        where = {name: n for n, name in enumerate(frames)}
        frame, bit, cells = [], [], []
        count: dict[int, int] = defaultdict(int)
        for segment, segment_cells in lifted:
            f = where[segment.frame]
            if count[f] >= 64:
                raise ValueError(f"frame {segment.frame}: over 64 masks, more than a frame's bits hold "
                                 f"(masks.MAX_PROMPTS keeps a frame under it)")
            frame.append(f)
            bit.append(count[f])
            count[f] += 1
            cells.append(np.fromiter(sorted(segment_cells), int, len(segment_cells)))
        frame, bit = np.array(frame, int), np.array(bit, int)
        nested = []
        for f in range(len(frames)):
            mine = np.flatnonzero(frame == f)
            bits = np.zeros(len(mine), np.uint64)
            if len(mine):
                rows = np.concatenate([cells[m] for m in mine])
                cols = np.repeat(np.arange(len(mine)), [len(cells[m]) for m in mine])
                member = coo_matrix((np.ones(len(rows), np.int64), (rows, cols))).tocsc()
                common = (member.T @ member).toarray()
                sizes = np.diag(common)
                inside = (common >= I.CONTAIN_SHARE * sizes[:, None]) | (common >= I.CONTAIN_SHARE * sizes[None, :])
                bits = (inside.astype(np.uint64) << np.arange(len(mine), dtype=np.uint64)).sum(1, dtype=np.uint64)
            nested.append(bits)
        seen = [np.fromiter(sorted(visible[name]), int, len(visible[name])) for name in frames]
        return cls(frames, frame, bit, cells, nested, seen)


def viewpoints(frames: list) -> dict[str, int]:
    """Each frame's viewpoint: frames in name order, each joining the first viewpoint whose first frame is within both
    `VIEWPOINT_M` and `VIEWPOINT_DEG` of it, else starting one. `frames` carry `name` and `camera_to_world` (4x4; the
    camera looks down its -z)."""
    anchors: list[tuple[np.ndarray, np.ndarray]] = []
    found = {}
    for frame in sorted(frames, key=lambda f: f.name):
        pose = np.asarray(frame.camera_to_world, float)
        position, look = pose[:3, 3], -pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        for n, (p, k) in enumerate(anchors):
            degrees = np.degrees(np.arccos(np.clip(look @ k, -1.0, 1.0)))
            if np.linalg.norm(position - p) < VIEWPOINT_M and degrees < VIEWPOINT_DEG:
                found[frame.name] = n
                break
        else:
            found[frame.name] = len(anchors)
            anchors.append((position, look))
    return found


def creased(points: np.ndarray, normals: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Whether each cell pair (`i`, `j`) meets at a concave crease: normals turning `instances.SMOOTH_DEG` or more and
    the join folding in ((n_i - n_j) . (x_i - x_j) <= 0), as `instances.join_turn` reads a join."""
    turned = np.einsum("ij,ij->i", normals[i], normals[j]) <= np.cos(np.radians(I.SMOOTH_DEG))
    convex = np.einsum("ij,ij->i", normals[i] - normals[j], points[i] - points[j]) > 0
    return turned & ~convex


def _cell_bits(n: int, masks: Masks, f: int) -> np.ndarray:
    """Each cell's masks in frame `f`, as bits."""
    bits = np.zeros(n, np.uint64)
    for m in np.flatnonzero(masks.frame == f):
        bits[masks.cells[m]] |= np.uint64(1) << np.uint64(masks.bit[m])
    return bits


def _seeds(points: np.ndarray, free: np.ndarray) -> np.ndarray:
    """One seed among the `free` cells in each cube of side `PATCH_M` holding any: the one nearest the cube's centre
    (ties to the lower index)."""
    keys = np.floor(points[free] / PATCH_M).astype(np.int64)
    off = np.linalg.norm(points[free] - (keys + 0.5) * PATCH_M, axis=1)
    order = np.lexsort((free, off, keys[:, 2], keys[:, 1], keys[:, 0]))
    first = np.r_[True, np.any(np.diff(keys[order], axis=0) != 0, axis=1)]
    return free[order[first]]


def patches(points: np.ndarray, normals: np.ndarray, masks: Masks) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's patch, numbered from 0, and the cell graph's edges ((E, 2), cells within `instances.LINK_M`). Patches
    grow from seeds (`_seeds`) a graph step at a time (`instances.grow`), never along an edge that is a concave crease
    (`creased`) or joins two cells some frame holds in masks with none in common; cells no seed reached are seeded
    again, until every cell has a patch."""
    edges = cKDTree(points).query_pairs(I.LINK_M, output_type="ndarray").reshape(-1, 2)
    i, j = edges[:, 0], edges[:, 1]
    keep = ~creased(points, normals, i, j)
    for f in range(len(masks.frames)):
        bits = _cell_bits(len(points), masks, f)
        bi, bj = bits[i], bits[j]
        keep &= ~((bi != 0) & (bj != 0) & ((bi & bj) == 0))
    rows, cols = np.r_[i[keep], j[keep]], np.r_[j[keep], i[keep]]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(points), len(points))).tocsr()
    label = np.full(len(points), -1)
    while (label < 0).any():
        seeds = _seeds(points, np.flatnonzero(label < 0))
        label[seeds] = label.max() + 1 + np.arange(len(seeds))
        label = I.grow(graph, label)
    return label, edges


def _sums(unit: np.ndarray, n_units: int, masks: Masks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per unit: its cells, the cells each frame sees of it ((units, frames)), and the cells each mask holds of it
    ((units, masks)). All add up when units merge."""
    size = np.bincount(unit, minlength=n_units)
    seen = np.stack([np.bincount(unit[v], minlength=n_units) for v in masks.visible], 1) if masks.visible else \
        np.zeros((n_units, 0), int)
    held = np.stack([np.bincount(unit[c], minlength=n_units) for c in masks.cells], 1) if masks.cells else \
        np.zeros((n_units, 0), int)
    return size, seen, held


def held_by(size: np.ndarray, seen: np.ndarray, held: np.ndarray, masks: Masks) -> np.ndarray:
    """Whether each mask holds each unit ((units, masks) booleans): the mask's frame sees `instances.VISIBLE_SHARE` of
    the unit's cells, and the mask holds `instances.CONTAIN_SHARE` of those it sees."""
    frame_seen = seen[:, masks.frame]
    sees = (frame_seen > 0) & (frame_seen >= I.VISIBLE_SHARE * size[:, None])
    return sees & (held >= I.CONTAIN_SHARE * frame_seen) & (held > 0)


def holds(size: np.ndarray, seen: np.ndarray, held: np.ndarray, masks: Masks) -> np.ndarray:
    """For each unit and frame, the masks holding it (`held_by`) as bits ((units, frames) uint64)."""
    out = np.zeros(seen.shape, np.uint64)
    if not len(masks.frame):
        return out
    hold = held_by(size, seen, held, masks)
    weights = np.left_shift(np.uint64(1), masks.bit.astype(np.uint64))
    for f in range(seen.shape[1]):
        mine = np.flatnonzero(masks.frame == f)
        if len(mine):
            out[:, f] = (hold[:, mine].astype(np.uint64) * weights[mine]).sum(1, dtype=np.uint64)
    return out


def pair_votes(bits: np.ndarray, masks: Masks, view_of_frame: np.ndarray, a: np.ndarray, b: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """The viewpoints' votes on each pair of units (`a[k]`, `b[k]`; `bits` from `holds`): how many viewpoints say one
    (their frames say "one" more often than "apart") and how many say apart (the reverse); a tie, or no frame
    speaking, says nothing. A frame that holds both in masks says "one" where the masks holding each are the same,
    "apart" where no mask holds both and two masks not nested in one another hold them, and nothing otherwise."""
    n_views = int(view_of_frame.max()) + 1 if len(view_of_frame) else 0
    tally = np.zeros((len(a), max(n_views, 1)), int)
    for f in range(bits.shape[1]):
        x, y = bits[a, f], bits[b, f]
        live = np.flatnonzero((x != 0) & (y != 0))
        if not len(live):
            continue
        x, y = x[live], y[live]
        one = x == y
        alone = (x & y) == 0
        apart = np.zeros(len(live), bool)
        for k, nest in enumerate(masks.nested[f]):
            apart |= alone & ((x >> np.uint64(k)) & np.uint64(1)).astype(bool) & ((y & ~nest) != 0)
        tally[live, view_of_frame[f]] += one.astype(int) - apart.astype(int)
    return (tally > 0).sum(1), (tally < 0).sum(1)


def weigh(ones: np.ndarray, aparts: np.ndarray) -> np.ndarray:
    """The masks' weight on each pair: `VIEW_WEIGHT` for each viewpoint saying one, `apart_weight()` against for each
    saying apart."""
    return VIEW_WEIGHT * ones - VIEW_WEIGHT * apart_weight() * aparts


def join_votes(points: np.ndarray, normals: np.ndarray, pair: np.ndarray, side_a: np.ndarray, side_b: np.ndarray,
               n_pairs: int) -> np.ndarray:
    """Each touching pair's join, +1 smooth or convex, -1 a concave crease (`instances.join_turn`), from its contact
    cells: `pair[k]` is the pair of the k-th contact edge, `side_a[k]` and `side_b[k]` its cells on each side. Each
    side's cells count once."""

    def mean(values: np.ndarray, cells: np.ndarray) -> np.ndarray:
        unique = np.unique(np.c_[pair, cells], axis=0)
        sums = np.stack([np.bincount(unique[:, 0], values[unique[:, 1], d], n_pairs) for d in range(3)], 1)
        counts = np.bincount(unique[:, 0], minlength=n_pairs)[:, None]
        return sums / np.maximum(counts, 1)

    na, nb = mean(normals, side_a), mean(normals, side_b)
    na /= np.linalg.norm(na, axis=1, keepdims=True) + 1e-12
    nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
    angle = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", na, nb), -1.0, 1.0)))
    convex = np.einsum("ij,ij->i", na - nb, mean(points, side_a) - mean(points, side_b)) > 0
    return np.where((angle < I.SMOOTH_DEG) | convex, 1, -1)


def contract(n: int, pairs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, dict[int, dict[int, float]]]:
    """Greedy additive edge contraction: of the nodes `0..n-1` and weighted edges (`pairs` (E, 2), `weights` (E,)),
    the two clusters whose edges between them sum highest merge, their edges to every other cluster adding, until no
    sum is positive; ties go to the lower-numbered pair. Returns each node's cluster (the lowest node in it) and the
    edges left between clusters."""
    edges: list[dict[int, float]] = [dict() for _ in range(n)]
    for (p, q), w in zip(pairs.tolist(), weights.tolist()):
        if p != q:
            edges[p][q] = edges[p].get(q, 0.0) + w
            edges[q][p] = edges[q].get(p, 0.0) + w
    heap = [(-w, p, q) for p in range(n) for q, w in edges[p].items() if p < q and w > 0]
    heapq.heapify(heap)
    parent = np.arange(n)
    while heap:
        w, p, q = heapq.heappop(heap)
        if parent[p] != p or parent[q] != q or edges[p].get(q) != -w:
            continue
        keep, gone = min(p, q), max(p, q)
        for c, wc in edges[gone].items():
            if c == keep:
                continue
            del edges[c][gone]
            total = edges[keep].get(c, 0.0) + wc
            edges[keep][c] = edges[c][keep] = total
            if total > 0:
                heapq.heappush(heap, (-total, min(keep, c), max(keep, c)))
        edges[keep].pop(gone, None)
        edges[gone] = {}
        parent[gone] = keep
    for node in range(n):
        root = node
        while parent[root] != root:
            root = parent[root]
        parent[node] = root
    return parent, {p: edges[p] for p in range(n) if parent[p] == p}


def join_apart(root: np.ndarray, touching: dict[int, dict[int, float]], size: np.ndarray, seen: np.ndarray,
               held: np.ndarray, masks: Masks, view_of_frame: np.ndarray) -> np.ndarray:
    """Clusters that do not touch but some mask holds together, at least one of the two an instance's size
    (`instances.MIN_CELLS`: the scraps the contraction left are not stitched to one another), merged in rounds. Each
    round takes the viewpoints' votes on every such pair, on the clusters as they stand, and merges the pairs whose
    votes sum positive, the largest first (ties to the lower-numbered pair), each cluster once a round; until no sum
    is positive. `root` maps each patch to its cluster; `size`, `seen` and `held` are per patch (`_sums`)."""
    root = root.copy()
    near = {c: set(t) for c, t in touching.items()}
    while True:
        ids, inverse = np.unique(root, return_inverse=True)
        member = coo_matrix((np.ones(len(root), np.int64), (inverse, np.arange(len(root)))),
                            shape=(len(ids), len(root))).tocsr()
        s, v, h = member @ size, member @ seen, member @ held
        hold = held_by(s, v, h, masks)
        big = s >= I.MIN_CELLS
        candidates = set()
        for m in range(hold.shape[1]):
            members = np.flatnonzero(hold[:, m])
            for x in members[big[members]]:
                for y in members:
                    if x != y and ids[y] not in near[ids[x]]:
                        candidates.add((min(x, y), max(x, y)))
        if not candidates:
            return root
        pairs = np.array(sorted(candidates))
        votes = weigh(*pair_votes(holds(s, v, h, masks), masks, view_of_frame, pairs[:, 0], pairs[:, 1]))
        merged = False
        used: set[int] = set()
        for k in sorted(np.flatnonzero(votes > 0), key=lambda k: (-votes[k], pairs[k][0], pairs[k][1])):
            x, y = int(pairs[k][0]), int(pairs[k][1])
            if x in used or y in used:
                continue
            used |= {x, y}
            keep, gone = int(ids[x]), int(ids[y])
            root[root == gone] = keep
            near[keep] = (near[keep] | near.pop(gone)) - {keep, gone}
            for c in near:
                if gone in near[c]:
                    near[c] = (near[c] - {gone}) | {keep}
            merged = True
        if not merged:
            return root


def cluster(points: np.ndarray, normals: np.ndarray, lifted: list[tuple[I.Segment, frozenset]],
            visible: dict[str, frozenset], frames: list) -> tuple[np.ndarray, int, dict]:
    """Each off-shell cell's instance (numbered from 0 by its first patch; -1 in none, its cluster under
    `instances.MIN_CELLS`), the number of clusters before small ones are dropped, and counts of what made them.
    `lifted` and `visible` are as `instances.build` makes them; `frames` give the viewpoints."""
    masks = Masks.of(lifted, visible)
    view = viewpoints(frames)
    view_of_frame = np.array([view[name] for name in masks.frames], int)
    patch, edges = patches(points, normals, masks)
    n = int(patch.max()) + 1 if len(patch) else 0
    size, seen, held = _sums(patch, n, masks)
    a, b = patch[edges[:, 0]], patch[edges[:, 1]]
    across = a != b
    lo, hi = np.minimum(a, b)[across], np.maximum(a, b)[across]
    cells_lo = np.where(a[across] < b[across], edges[across, 0], edges[across, 1])
    cells_hi = np.where(a[across] < b[across], edges[across, 1], edges[across, 0])
    pairs, which = np.unique(np.c_[lo, hi], axis=0, return_inverse=True)
    pairs, which = pairs.reshape(-1, 2), which.ravel()
    bits = holds(size, seen, held, masks)
    ones, aparts = pair_votes(bits, masks, view_of_frame, pairs[:, 0], pairs[:, 1]) if len(pairs) else \
        (np.zeros(0, int), np.zeros(0, int))
    joins = join_votes(points, normals, which, cells_lo, cells_hi, len(pairs)) if len(pairs) else np.zeros(0, int)
    root, touching = contract(n, pairs, weigh(ones, aparts) + JOIN_WEIGHT * joins)
    merged_by_views = len(touching)
    root = join_apart(root, touching, size, seen, held, masks, view_of_frame)
    group = root[patch]
    clusters = np.unique(group)
    sizes = np.bincount(group, minlength=n)
    kept = clusters[sizes[clusters] >= I.MIN_CELLS]
    number = np.full(n, -1)
    number[kept] = np.arange(len(kept))
    stats = {"patches": n, "touching pairs": len(pairs), "viewpoints": int(view_of_frame.max()) + 1 if len(
        view_of_frame) else 0, "pairs the masks spoke on": int(((ones > 0) | (aparts > 0)).sum()),
        "clusters by touch": merged_by_views, "clusters": len(clusters), "kept": len(kept)}
    return number[group], len(clusters), stats
