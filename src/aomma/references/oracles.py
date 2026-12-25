"""The oracles: truth put in place of one stage of a per-venue run, so the end measures show what that stage costs.

A run's stages read their inputs from the run folder and write their outputs there (`pipeline.venue`), so an oracle is
a copy of a built run with one stage's files replaced by the truth and the files after it removed; `aomma venue-twin`
then rebuilds the rest with the pipeline's own code. A rung's gain over the run it was copied from is that stage's
share of the error, and the gain of all of them together is all there is to win with planes and upright boxes. An
oracle run is an instrument: it is never a candidate and never a baseline (its `oracle.json` says so).

The truths are the scorers' own, never the run's:
- **Objects:** CA-1M's boxes in the run's world (`data.ca1m`), less the boxes lying flat in the shell's plane, which
  the object key counts as structure (`scoring.objectkey.split_flat`). A point is an object's when the object's own
  box holds it within `SCATTER_M`, or, held by no box that near, when the box grown by `judges.instancecheck.GROW_M`
  holds it; and when it lies off the structure (`objectkey.off_structure`: the wall behind a shelf is the room's).
  Where boxes nest (a vase on a shelf) the smaller box takes the point, as a person would say the vase holds it.
- **The shell:** the shell method fitted to Apple's laser depth (`judges.shellcheck.laser_truth`).

The rungs, each replacing one stage (`RUNGS`):
- `box`: each instance's box becomes the box of the object holding most of its cells, when that object holds at least
  `HALF` of them; otherwise its fitted box stays. Instances split or merged stay so, so the instances' errors still show.
- `meaning`: an instance is `room` when at least `HALF` of its cells lie on the structure and in no object's box, and
  `other` otherwise. The twin reads the meaning stage only to leave out `room` (`stages.twin`), and the meaning
  stage's question is whether the outline holds part of the room. An instance spanning two objects, or lying where
  CA-1M boxed nothing, is a thing, not the room: on 47669901's control run, calling those `room` too left out 15
  instances and lost 6 matched objects.
- `instances`: each off-shell cell labelled with its object; an object with fewer than `instances.MIN_CELLS` cells, and
  cells in no object, left out, as the instance stage leaves out what it cannot hold.
- `large-instances`: true instances for the large objects alone (longest side at least `objectkey.LARGE_M`, 1 m), and
  the run's own instances for every other cell: each off-shell cell of a large object goes to that object's instance;
  the run's instances keep what is left, and one left under `instances.MIN_CELLS` cells is no instance. A thing on a
  sideboard keeps the run's labels, since the smaller box takes its own cells. It prices getting large things right
  and shows whether the small ones suffer, before any stage is built for them.
- `masks`: each given frame's pixels lifted through the frame's own sure LiDAR, as the instance stage lifts SAM's
  masks (`instances.lift_masks`), and labelled with their object: one mask per object, so occlusion is the frame's own.
  The instance stage then runs on them unchanged.
- `shell`: the laser's shell.
- `all`: the shell, instances, boxes and meanings together (with true instances the masks no longer matter).
- `before-box`: the same with the boxes left out, so box fit runs on everything before it true: the bench a box fit
  is judged on before the stages ahead of it are rebuilt. Its ceiling is the `all` rung.
- `rebox`: nothing replaced, the run's own instances and meanings kept and its boxes left out, so a box fit that won
  on true instances is built again on today's impure ones, whose cells span two objects or leave part of one out. A
  candidate can win on the bench and lose here. Not truth, but kept with the rungs so its copies are made, named and
  refused the same way.
- `before-instances`: nothing replaced, the run's own fused cells, shell and frames' masks kept and its instances and
  everything after them left out, so the instance stage is built again on the masks under test (the masks bench: no
  masks, SAM's, or, with the `masks` rung, true ones). Not truth either.
- `before-shell`: nothing replaced, the run's own fused cells and frames' masks kept and its shell and everything after
  it left out, so the shell is built again by the shell under test and the instances on it (the shell bench). Under
  the walk the masks are asked of each frame alone, so they stay valid whatever the shell. Not truth either.

The meaning rung's rule can also be written in place (`write_meanings`) on an oracle copy whose instances were built
after it was copied, so that a bench's arms are left out of the room alike and nothing asks the VLM; or, with `none`,
no meanings at all: every instance a thing and boxed, the meaning stage's simplest version.

ARKitScenes only, train and dev only: our scans have no laser and no CA-1M boxes, and a held-out venue is refused by
name. A venue whose CA-1M fit was refused (`ca1m.Alignment.ok`) takes only the `shell` rung. The copies that replace
nothing (`before-shell`, `before-instances`, `rebox`) need no truth; of them, `before-shell` and `before-instances` are
also made of our own scans' runs, and no meanings (`write_meanings` with `none`) are written on them, so a bench can
report our scans beside ARKitScenes.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aomma.ops.stagetimes import STAGE_TIMES_FILE
from aomma.provenance import note_made

RUNGS = ("box", "meaning", "instances", "large-instances", "masks", "shell", "all", "before-box", "rebox",
         "before-instances", "before-shell")
# The copies that replace nothing with truth, so need none.
NO_TRUTH = ("shell", "before-shell", "before-instances")
# The share of an instance's cells one object must hold for the instance to be that object's: the instance check's own
# rule for an instance holding an object (`judges.instancecheck.HALF`).
HALF = 0.5
# What each rung writes, and what comes after it and is removed so `venue-twin` makes it again. `usage.jsonl` and
# `asks/` go with the meanings, so a rung's VLM cost and replies are its own.
_TWIN = ["twin.usda", "twin.json"]
_MEANING = ["meaning.json", "usage.jsonl", "asks"]
# Each read frame's pixels the instances held (`instances.HELD_FILE`): gone with the instances that made them, or a
# copy whose instances are built again would keep a frame's stale file where no instance has a mask now.
_HELD = "frames/*/held.npz"
_AFTER = {
    "box": _TWIN,
    "meaning": _TWIN,
    "instances": _MEANING + ["shape.json"] + _TWIN,
    "large-instances": [_HELD] + _MEANING + ["shape.json"] + _TWIN,
    "masks": _MEANING + ["shape.json"] + _TWIN,
    "shell": ["instances.json", "instance_cells.npy", _HELD] + _MEANING + ["shape.json"] + _TWIN,
    "all": _TWIN,
    "before-box": ["shape.json"] + _TWIN,
    "rebox": ["shape.json"] + _TWIN,
    "before-instances": ["instances.json", "instance_cells.npy", _HELD] + _MEANING + ["shape.json"] + _TWIN,
    "before-shell": ["shell.json", "shell.usda", "instances.json", "instance_cells.npy", _HELD] + _MEANING
    + ["shape.json"] + _TWIN,
}
ORACLE_FILE = "oracle.json"


@dataclass
class Truth:
    """A venue's objects and structure in the run's world, each a box as `judges.instancecheck.boxes` gives them
    (centre, axes as rows, half sizes)."""

    objects: list[dict]
    structure: list[dict]


def truth_for(run_dir: Path) -> Truth | None:
    """The run's venue's objects and structure from CA-1M, split as the object key splits them; None without CA-1M's
    boxes for it or where their fit into the run's world was refused."""
    from aomma.data import ca1m
    from aomma.data.views import run_scan
    from aomma.scoring import objectkey as OK

    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        return None
    loaded = ca1m.load(capture.video_id)
    if loaded is None or not loaded[1].ok:
        return None
    objects, alignment = loaded
    structure = ca1m.structure(capture.video_id, alignment, capture)
    objects, flat = OK.split_flat(objects, structure, OK.seen_points(run_dir))
    return Truth(objects, structure + flat)


class _Buckets:
    """Points sorted into `BUCKET_M` cubes, so a box is tested against the points near it alone: a frame's 800,000
    pixels against a hundred object boxes and sixty structural ones otherwise take seconds a frame."""

    def __init__(self, points: np.ndarray):
        keys = np.floor(points / BUCKET_M).astype(np.int64)
        self.keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        self.order = np.argsort(inverse.ravel(), kind="stable")
        self.starts = np.r_[0, np.cumsum(np.bincount(inverse.ravel(), minlength=len(self.keys)))]

    def near(self, box: dict, grow: float) -> np.ndarray:
        """The indices of the points that may lie within `grow` of the box: those in cubes its reach touches."""
        reach = float(np.linalg.norm(np.asarray(box["half"], float) + grow))
        low = np.floor((box["centre"] - reach) / BUCKET_M)
        high = np.floor((box["centre"] + reach) / BUCKET_M)
        hit = np.flatnonzero(((self.keys >= low) & (self.keys <= high)).all(1))
        if not len(hit):
            return np.zeros(0, np.int64)
        return np.concatenate([self.order[self.starts[b]:self.starts[b + 1]] for b in hit])


# The cube the points are sorted into before boxes are tested against them: about a box's size, so a box touches a few.
BUCKET_M = 0.5
# How far outside its own box a cell is still an object's before any box grown to `GROW_M` may take it: one fused cell
# (`stages.fuse.VOXEL_M`), past the 1-1.5 cm the LiDAR's cells scatter about a surface. Grown boxes alone, smallest
# first, gave a small object the cells of what it stood on or against: a median 51% of the cells of a true instance
# under 0.3 m lay more than 2 cm outside its own box, and its fitted box matched 18% of the time against 63% where
# its cells were its own (lab/20261219-oracle-ladder).
SCATTER_M = 0.02


def _within(points: np.ndarray, box: dict, reach: float) -> np.ndarray:
    """Which points lie in `box` grown by `reach` on every side."""
    local = (points - box["centre"]) @ np.asarray(box["axes"], float).T
    return (np.abs(local) <= np.asarray(box["half"], float) + reach).all(1)


def label_points(points: np.ndarray, truth: Truth) -> np.ndarray:
    """Each point's object (an index into `truth.objects`), -1 where it lies in no object's grown box or on the
    structure. Boxes reaching `SCATTER_M` take their points first, the smallest where several do; only the points
    none of them holds may then go to a box grown by `GROW_M`, again the smallest."""
    from aomma.judges.instancecheck import GROW_M
    from aomma.scoring.objectkey import FLAT_M, off_structure

    label = np.full(len(points), -1, np.int64)
    if not len(points):
        return label
    buckets = _Buckets(points)
    for reach in (SCATTER_M, GROW_M):
        free = label < 0
        found = np.full(len(points), -1, np.int64)
        best = np.full(len(points), np.inf)
        for n, box in enumerate(truth.objects):
            near = buckets.near(box, reach)
            near = near[free[near]]
            if not len(near):
                continue
            volume = float(np.prod(2 * np.asarray(box["half"], float)))
            take = near[_within(points[near], box, reach) & (volume < best[near])]
            found[take], best[take] = n, volume
        label[free] = found[free]
    # The structure, box by box over the points near each, as `objectkey.off_structure` judges all of them at once.
    for box in truth.structure:
        near = buckets.near(box, FLAT_M)
        near = near[label[near] >= 0]
        if len(near):
            label[near[~off_structure(points[near], [box])]] = -1
    return label


def holder(object_of_cells: np.ndarray) -> int:
    """The object holding at least `HALF` of an instance's cells (given each cell's object, -1 for none), or -1."""
    if not len(object_of_cells):
        return -1
    values, counts = np.unique(object_of_cells, return_counts=True)
    top = int(np.argmax(np.where(values >= 0, counts, -1)))
    return int(values[top]) if values[top] >= 0 and counts[top] >= HALF * len(object_of_cells) else -1


def is_room(points: np.ndarray, truth: Truth) -> bool:
    """Whether an instance with these cells is part of the room: at least `HALF` of them on the structure and in no
    object's grown box. A cell in an object's box counts for the object even within `objectkey.FLAT_M` of a wall: on
    47669901's control run, three matched objects 10 cm deep against a wall had every cell in their box and most of them
    that near the wall."""
    from aomma.judges.instancecheck import inside
    from aomma.scoring.objectkey import off_structure

    if not len(points):
        return False
    in_object = np.zeros(len(points), bool)
    for box in truth.objects:
        in_object |= inside(points, box)
    return float((~off_structure(points, truth.structure) & ~in_object).mean()) >= HALF


def true_box(instance: int, cells: int, box: dict):
    """An object's box as the shape stage's `Box` for `instance`: upright, bottom centre, turned as the box is."""
    from aomma.judges.shapecheck import upright
    from aomma.stages import shape as SH

    u = upright(box)
    return SH.Box(instance, cells, [float(s) for s in u["size"]] + [u["top"] - u["bottom"]],
                  [float(u["centre"][0]), float(u["centre"][1]), u["bottom"]], u["yaw_deg"], "oracle", 1.0)


def relabel(object_of: np.ndarray, min_cells: int) -> tuple[np.ndarray, list[int]]:
    """Cell labels numbered 0.. by object, with objects under `min_cells` cells and cells in none set to -1 (the
    instance stage's `IN_NONE`); returns the labels and, per new label, the object it is."""
    out = np.full(len(object_of), -1, np.int32)
    kept = [int(v) for v, c in zip(*np.unique(object_of[object_of >= 0], return_counts=True)) if c >= min_cells]
    for new, old in enumerate(kept):
        out[object_of == old] = new
    return out, kept


def instances_from_truth(fused, planes, found: dict, truth: Truth):
    """The true instances: (cell labels as `instances.CELLS_FILE` holds them, the `Instances` record, per instance its
    object)."""
    from aomma.stages import instances as I

    off = I.off_shell(fused.points, planes, found)
    points = fused.points[off]
    label, objects = relabel(label_points(points, truth), I.MIN_CELLS)
    cell_label = np.full(len(fused.points), I.SHELL, np.int32)
    cell_label[off] = label
    record = I.Instances("run (+z up, metres)", len(fused.points), int(off.sum()), 0, len(objects),
                         I.describe(points, label, []), "oracle")
    return cell_label, record, objects


def frame_masks(frame, size: tuple[int, int], truth: Truth):
    """One given frame's true masks at `size` (width, height): its pixels lifted through its own sure LiDAR, as
    `instances.lift_masks` lifts SAM's, and grouped by object, one mask per object seen; each mask's point is its
    innermost pixel, as a named mask's is (`masks.inner_point`)."""
    from scipy import ndimage

    from aomma.data.capture import VENUE_RUN_TO_SCAN
    from aomma.stages import masks as MK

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
    label = np.full((rows, cols), -1, np.int64)
    label[sure] = label_points(world, truth)
    masks, points = [], []
    for n in np.unique(label[label >= 0]):
        mask = label == n
        rows_in, cols_in = np.nonzero(mask)
        top, left = rows_in.min(), cols_in.min()
        crop = np.pad(mask[top:rows_in.max() + 1, left:cols_in.max() + 1], 1)
        inner = ndimage.distance_transform_edt(crop)
        y, x = np.unravel_index(int(np.argmax(inner)), crop.shape)
        masks.append(mask)
        points.append((left + x - 1 + 0.5, top + y - 1 + 0.5))
    stack = np.array(masks, bool) if masks else np.zeros((0, rows, cols), bool)
    return MK.FrameMasks(stack, np.array(points, float).reshape(-1, 2), 0, 0.0, "oracle")


def copy_run(run_dir: Path, rung: str) -> Path:
    """A copy of the run beside it, named for the rung (an APFS clone where the disk has it, so it costs no space until
    a file changes)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = run_dir.name.split("-", 2)[2] if run_dir.name.count("-") >= 2 else run_dir.name
    target = run_dir.parent / f"{stamp}-{name}-oracle-{rung}"
    n = 1
    while target.exists():
        target = run_dir.parent / f"{stamp}-{name}-oracle-{rung}-{n}"
        n += 1
    cloned = subprocess.run(["cp", "-cR", str(run_dir), str(target)], capture_output=True)
    if cloned.returncode != 0:
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(run_dir, target)
    # The stage times are the baseline's: the copy's own begin with the stages rebuilt in it.
    (target / STAGE_TIMES_FILE).unlink(missing_ok=True)
    return target


def _remove(run_dir: Path, names: list[str]) -> None:
    for name in names:
        for path in sorted(run_dir.glob(name)) if "*" in name else [run_dir / name]:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)


def _cells(run_dir: Path):
    from aomma.stages import fuse as F
    from aomma.stages import instances as I

    return F.read(run_dir), np.load(run_dir / I.CELLS_FILE)


def _write_box(run_dir: Path, truth: Truth) -> dict:
    from aomma.stages import shape as SH

    fused, cell_label = _cells(run_dir)
    shapes = SH.Shapes.read(run_dir)
    replaced = 0
    for n, box in enumerate(shapes.boxes):
        mine = cell_label == box.instance
        held = holder(label_points(fused.points[mine], truth))
        if held >= 0:
            shapes.boxes[n] = true_box(box.instance, box.cells, truth.objects[held])
            replaced += 1
    shapes.write(run_dir)
    note_made(run_dir, SH.SHAPE_FILE, "oracle-box", inputs=[SH.SHAPE_FILE, "instance_cells.npy", "CA-1M boxes"])
    return {"boxes": len(shapes.boxes), "replaced": replaced}


def _write_meaning(run_dir: Path, truth: Truth) -> dict:
    from aomma.stages import meaning as M
    from aomma.stages.twin import ROOM

    fused, cell_label = _cells(run_dir)
    meanings = M.Meanings.read(run_dir)
    rooms = 0
    for m in meanings.meanings:
        room = is_room(fused.points[cell_label == m.instance], truth)
        m.kind = ROOM if room else "other"
        m.name, m.count, m.reply = "oracle", 1, ""
        rooms += room
    meanings.write(run_dir)
    note_made(run_dir, M.MEANING_FILE, "oracle-meaning", inputs=[M.MEANING_FILE, "instance_cells.npy", "CA-1M boxes"])
    return {"instances": len(meanings.meanings), "room": int(rooms)}


def _write_instances(run_dir: Path, truth: Truth) -> tuple[dict, list[int]]:
    from aomma.stages import fuse as F
    from aomma.stages import fusedshell
    from aomma.stages import instances as I

    found = json.loads((run_dir / fusedshell.SHELL_FILE).read_text())["found"]
    cell_label, record, objects = instances_from_truth(F.read(run_dir), fusedshell.read(run_dir), found, truth)
    I.write(cell_label, record, run_dir)
    for file in (I.INSTANCES_FILE, I.CELLS_FILE):
        note_made(run_dir, file, "oracle-instances", inputs=[F.POINTS_FILE, fusedshell.SHELL_FILE, "CA-1M boxes"])
    return {"instances": len(objects), "objects": len(truth.objects)}, objects


def mix_large(today: np.ndarray, object_of: np.ndarray, large: set[int], min_cells: int, absorb_held: bool = False
              ) -> tuple[np.ndarray, list[int], dict]:
    """The `large-instances` rung's labels for the off-shell cells: `today` their instances in the run (-1 for none),
    `object_of` their objects (`label_points`, -1 for none), `large` the large objects' indices. Each large object with
    at least `min_cells` cells becomes an instance of its own; the run's instances keep the cells left, and one left
    under `min_cells` is no instance. With `absorb_held`, a run's instance that a large object held (at least `HALF`
    of its cells in large objects, `holder`'s rule) keeps nothing either: it was that object's piece, and what it held
    outside the object, spill onto a wall or the floor, would stand as a box of its own that a stage getting the object
    right would not make. Without it, those leftovers stay, as a vase merged into a sideboard's piece does; the two
    bound the prize. Returns the labels (numbered 0.., large objects first, -1 for none), per label the object it is
    (-1 for one of the run's), and counts of what moved."""
    out = np.full(len(today), -1, np.int32)
    taken = np.zeros(len(today), bool)
    objects: list[int] = []
    for n in sorted(large):
        mine = object_of == n
        if int(mine.sum()) >= min_cells:
            out[mine] = len(objects)
            objects.append(n)
            taken |= mine
    before = [int(v) for v in np.unique(today[today >= 0])]
    counts = {"whole": 0, "held": 0, "cut_under_floor": 0, "kept": 0}
    for old in before:
        whole = today == old
        mine = whole & ~taken
        if not mine.any():
            counts["whole"] += 1
        elif absorb_held and int((whole & taken).sum()) >= HALF * int(whole.sum()):
            counts["held"] += 1
        elif int(mine.sum()) < min_cells:
            counts["cut_under_floor"] += 1
        else:
            out[mine] = len(objects)
            objects.append(-1)
            counts["kept"] += 1
    return out, objects, {"large": sum(o >= 0 for o in objects), "run_instances": len(before),
                          "absorbed_whole": counts["whole"], "absorbed_held": counts["held"],
                          "cut_under_floor": counts["cut_under_floor"], "kept": counts["kept"],
                          "cells_to_large": int(taken.sum()),
                          "cells_to_large_from_none": int((taken & (today < 0)).sum()),
                          "cells_left_in_none": int(((out < 0) & (today >= 0)).sum()), "absorb_held": absorb_held}


def _write_large_instances(run_dir: Path, truth: Truth, absorb_held: bool = False) -> dict:
    from aomma.scoring.objectkey import LARGE_M, is_large
    from aomma.stages import fuse as F
    from aomma.stages import instances as I

    fused, cell_label = _cells(run_dir)
    off = cell_label != I.SHELL
    large = {n for n, box in enumerate(truth.objects) if is_large(box)}
    label, objects, made = mix_large(cell_label[off], label_points(fused.points[off], truth), large, I.MIN_CELLS,
                                     absorb_held)
    out = np.full(len(fused.points), I.SHELL, np.int32)
    out[off] = label
    record = I.Instances("run (+z up, metres)", len(fused.points), int(off.sum()), 0, len(objects),
                         I.describe(fused.points[off], label, []), "oracle")
    I.write(out, record, run_dir)
    for file in (I.INSTANCES_FILE, I.CELLS_FILE):
        note_made(run_dir, file, "oracle-large-instances",
                  inputs=[F.POINTS_FILE, I.CELLS_FILE + " (the run's)", "CA-1M boxes"])
    return {**made, "large_m": LARGE_M}


def _write_masks(run_dir: Path, truth: Truth) -> dict:
    """True masks for every given frame, then the instance stage over them, as `pipeline.venue.instances` runs it
    (which would copy the kept SAM masks back over them under `walk`)."""
    from PIL import Image

    from aomma.data.capture import inputs
    from aomma.pipeline.venue import _MasksOnDisk
    from aomma.stages import fuse as F
    from aomma.stages import fusedshell
    from aomma.stages import instances as I
    from aomma.stages import masks as MK

    frames = inputs(run_dir).get("frames") or []
    folders, total = {}, 0
    for frame in frames:
        folder = run_dir / I.FRAMES_DIR / frame.name
        size = Image.open(folder / "input.jpg").size
        made = frame_masks(frame, size, truth)
        made.write(folder)
        note_made(run_dir, f"{I.FRAMES_DIR}/{frame.name}/{MK.SAM_FILE}", "oracle-masks",
                  inputs=[f"{I.FRAMES_DIR}/{frame.name}/input.jpg", f"frame {frame.name}", "CA-1M boxes"])
        folders[frame.name] = folder
        total += len(made.masks)
    found = json.loads((run_dir / fusedshell.SHELL_FILE).read_text())["found"]
    cell_label, record = I.build(F.read(run_dir), fusedshell.read(run_dir), found, frames, sam=_MasksOnDisk(folders))
    I.write(cell_label, record, run_dir)
    for file in (I.INSTANCES_FILE, I.CELLS_FILE):
        note_made(run_dir, file, "instances", inputs=[F.POINTS_FILE, fusedshell.SHELL_FILE,
                                                      f"{I.FRAMES_DIR}/*/{MK.SAM_FILE} (oracle)"])
    return {"frames": len(frames), "masks": total, "instances": len(record.instances)}


def _write_shell(run_dir: Path) -> dict:
    from aomma.data.views import run_scan
    from aomma.judges.shellcheck import laser_truth
    from aomma.stages import fusedshell

    capture, _ = run_scan(run_dir)
    planes, info = laser_truth(capture)
    fusedshell.write(planes, info, run_dir)
    for file in (fusedshell.SHELL_FILE, fusedshell.SHELL_USD):
        note_made(run_dir, file, "oracle-shell", inputs=["Apple's laser depth (highres_depth)"])
    return {"planes": len(planes), "kinds": sorted({p.kind for p in planes})}


def _write_all(run_dir: Path, truth: Truth, boxes_too: bool = True) -> dict:
    """The shell, instances, boxes and meanings all true; only the twin is left to build. Without `boxes_too`, the
    boxes are left for the box fit to make."""
    from aomma.stages import meaning as M
    from aomma.stages import shape as SH

    shell = _write_shell(run_dir)
    made, objects = _write_instances(run_dir, truth)
    from aomma.stages import instances as I

    record = I.Instances.read(run_dir)
    boxes = [true_box(inst.id, inst.cells, truth.objects[objects[inst.id]]) for inst in record.instances]
    if boxes_too:
        SH.Shapes("run (+z up, metres)", boxes).write(run_dir)
        note_made(run_dir, SH.SHAPE_FILE, "oracle-box", inputs=["instances.json (oracle)", "CA-1M boxes"])
    vlm = M.Meanings.read(run_dir).vlm if (run_dir / M.MEANING_FILE).exists() else "oracle"
    meanings = M.Meanings(vlm, 0, [M.Meaning(inst.id, [], "oracle", "other", 1, "") for inst in record.instances])
    meanings.write(run_dir)
    note_made(run_dir, M.MEANING_FILE, "oracle-meaning", inputs=["instances.json (oracle)", "CA-1M boxes"])
    return {"shell": shell, "instances": made, "boxes": len(boxes) if boxes_too else 0}


def make(run_dir: Path, rung: str, absorb_held: bool = False) -> tuple[Path, dict]:
    """A copy of the built `run_dir` with `rung`'s stage replaced by the truth and what follows removed. Returns the copy
    and what was written. `absorb_held` is the `large-instances` rung's (`mix_large`). Refused for a held-out venue, a run not built to its twin, or a venue with no usable truth."""
    from aomma.services import any_held_out

    if rung not in RUNGS:
        raise SystemExit(f"{rung!r} is not a rung; one of {', '.join(RUNGS)}")
    if any_held_out([run_dir]):
        raise SystemExit(f"{run_dir}: a held-out venue takes no oracle")
    if not (run_dir / "twin.usda").is_file():
        raise SystemExit(f"{run_dir}: not built to its twin; an oracle is copied from a built run")
    truth = None if rung in NO_TRUTH else truth_for(run_dir)
    if rung not in NO_TRUTH and truth is None:
        raise SystemExit(f"{run_dir}: no CA-1M boxes for its venue, or their fit was refused; it takes the shell rung only")
    target = copy_run(run_dir, rung)
    try:
        _remove(target, _AFTER[rung])
        if rung == "box":
            made = _write_box(target, truth)
        elif rung == "meaning":
            made = _write_meaning(target, truth)
        elif rung == "instances":
            made = _write_instances(target, truth)[0]
        elif rung == "large-instances":
            made = _write_large_instances(target, truth, absorb_held)
        elif rung == "masks":
            made = _write_masks(target, truth)
        elif rung == "shell":
            made = _write_shell(target)
        elif rung == "all":
            made = _write_all(target, truth)
        elif rung == "before-box":
            made = _write_all(target, truth, boxes_too=False)
        elif rung == "rebox":
            made = {"kept": "the run's own shell, instances and meanings"}
        elif rung == "before-shell":
            made = {"kept": "the run's own fused cells and frames' masks"}
        else:
            made = {"kept": "the run's own fused cells, shell and frames' masks"}
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    record = {"rung": rung, "copied_from": str(run_dir), "made": made, "removed": _AFTER[rung],
              "note": "an oracle run: an instrument, never a candidate or a baseline"}
    (target / ORACLE_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return target, made


def write_meanings(run_dir: Path, none: bool = False, none_without_truth: bool = False) -> dict:
    """The meaning rung's rule written in place on an oracle copy whose instances were built after it was copied: each
    instance `room` when at least `HALF` of its cells lie on the structure and in no object's box, else `other`. With
    `none`, no meanings: every instance `other`, so the twin boxes them all and needs no truth (the shell bench, where
    the rule, read from CA-1M's structure, would leave out as room the very cells a shell failed to claim). With
    `none_without_truth`, a run whose venue has no usable CA-1M boxes gets no meanings instead of failing: a bench's
    arms keep the same venues, and their twins are still built without asking the VLM; such a venue has no key either,
    so it never enters the lines judged on objects. Refused on a run that is not an oracle copy (a real run's meanings
    are the VLM's), or with no instances yet."""
    from aomma.stages import instances as I
    from aomma.stages import meaning as M
    from aomma.stages.twin import ROOM

    if not (run_dir / ORACLE_FILE).is_file():
        raise SystemExit(f"{run_dir}: not an oracle copy; the meaning rule is written only on one")
    if not (run_dir / I.INSTANCES_FILE).is_file():
        raise SystemExit(f"{run_dir}: no instances yet; build them first (venue-instances)")
    instances = I.Instances.read(run_dir).instances
    truth = None if none else truth_for(run_dir)
    if truth is None and not none and not none_without_truth:
        raise SystemExit(f"{run_dir}: no CA-1M boxes for its venue, or their fit was refused")
    if truth is None:
        meanings = [M.Meaning(inst.id, [], "none", "other", 1, "") for inst in instances]
        M.Meanings("none", 0, meanings).write(run_dir)
        note_made(run_dir, M.MEANING_FILE, "no-meanings", inputs=["instances.json"])
        rule = "none: every instance a thing" + ("" if none else " (no usable CA-1M boxes for its venue)")
        made = {"instances": len(meanings), "room": 0, "rule": rule}
    else:
        fused, cell_label = _cells(run_dir)
        meanings, rooms = [], 0
        for inst in instances:
            room = is_room(fused.points[cell_label == inst.id], truth)
            meanings.append(M.Meaning(inst.id, [], "oracle", ROOM if room else "other", 1, ""))
            rooms += room
        M.Meanings("oracle", 0, meanings).write(run_dir)
        note_made(run_dir, M.MEANING_FILE, "oracle-meaning", inputs=["instance_cells.npy", "CA-1M boxes"])
        made = {"instances": len(meanings), "room": int(rooms)}
    record = json.loads((run_dir / ORACLE_FILE).read_text())
    record["meanings"] = made
    (run_dir / ORACLE_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return made
