"""The instance check: how well a per-venue run's instances (`stages.instances`) find the things in the room, judged
against ARKitScenes' annotated boxes.

The end-to-end score judges the whole twin; this judges the split into things alone, so the instance stage can be
built and improved before anything is named or shaped. The truth is each annotated object's oriented box
(`*_3dod_annotation.json`, `obbAligned`, in the mesh's +z-up world, which is the per-venue run's), grown by `GROW_M`.
The annotations cover 17 furniture classes: clutter and unannotated furniture are counted, not judged.

Over the run's fused cells off the shell (`instance_cells.npy`, every value but `instances.SHELL`):
- an object is **seen** when at least `MIN_SEEN_CELLS` of them fall in its box (the given frames measured it);
- a seen object is **found** when one instance holds at least half of those cells (recall) and at least half of that
  instance's cells lie in the box (purity); **merged** when that instance holds half of another seen object too;
  **impure** when it holds the object but lies mostly outside it; **split** when no instance holds half and several
  hold some; **missed** when none does.
ARKitScenes only: our scans have no annotations.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from aomma.stages import fuse as F
from aomma.stages import instances as I

# An annotated box is grown by this each way: its edges are drawn by hand on the mesh, and the LiDAR's cells scatter
# 1-1.5 cm about a surface.
GROW_M = 0.05
# An object is seen when this many off-shell cells fall in its box: 0.012 m2 of surface at 2 cm, enough to be told
# from stray cells.
MIN_SEEN_CELLS = 30
HALF = 0.5
VERDICTS = ("found", "merged", "impure", "split", "missed", "unseen")


def boxes(capture) -> list[dict]:
    """The capture's annotated objects: label, centre, axes (rows) and half sizes, in the run's world."""
    path = capture.folder / f"{capture.video_id}_3dod_annotation.json"
    found = []
    for entry in json.loads(path.read_text())["data"]:
        obb = entry["segments"]["obbAligned"]
        found.append({"label": entry["label"], "centre": np.array(obb["centroid"], float),
                      "axes": np.array(obb["normalizedAxes"], float).reshape(3, 3),
                      "half": np.array(obb["axesLengths"], float) / 2})
    return found


def inside(points: np.ndarray, box: dict) -> np.ndarray:
    local = (points - box["centre"]) @ box["axes"].T
    return (np.abs(local) <= box["half"] + GROW_M).all(1)


def judge(truth: list[dict], points: np.ndarray, label: np.ndarray) -> tuple[list[dict], int]:
    """Each annotated object's verdict against the instances `label` makes of the off-shell `points` (-1: in none),
    and how many instances hold no cell of any annotated box."""
    holdings, claimed = [], Counter()
    for box in truth:
        mine = inside(points, box)
        seen = int(mine.sum())
        counts = Counter(label[mine & (label >= 0)].tolist())
        best, held = counts.most_common(1)[0] if counts else (-1, 0)
        size = int((label == best).sum()) if best >= 0 else 0
        purity = float((mine & (label == best)).sum() / size) if size else 0.0
        recall = held / seen if seen else 0.0
        holdings.append((box, seen, recall, purity, counts, best))
        if seen >= MIN_SEEN_CELLS and recall >= HALF:
            claimed[best] += 1
    rows = []
    for box, seen, recall, purity, counts, best in holdings:
        if seen < MIN_SEEN_CELLS:
            verdict = "unseen"
        elif recall >= HALF and claimed[best] > 1:
            verdict = "merged"
        elif recall >= HALF and purity >= HALF:
            verdict = "found"
        elif recall >= HALF:
            verdict = "impure"
        else:
            verdict = "split" if len(counts) > 1 else "missed"
        rows.append({"label": box["label"], "seen_cells": seen, "verdict": verdict, "recall": round(recall, 3),
                     "purity": round(purity, 3), "pieces": len(counts), "instance": int(best)})
    in_any = np.zeros(len(points), bool)
    for box in truth:
        in_any |= inside(points, box)
    boxed = set(np.unique(label[(label >= 0) & in_any]).tolist())
    return rows, len(set(np.unique(label[label >= 0]).tolist()) - boxed)


def check(run_dir: Path) -> dict:
    """The run's instances against the venue's annotated boxes: a verdict per object and their counts."""
    from aomma.data.views import run_scan

    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        raise SystemExit(f"{run_dir}: the instance check needs annotated boxes; {capture.name} has none")
    cell_label = np.load(run_dir / I.CELLS_FILE)
    off = cell_label != I.SHELL
    points = F.read(run_dir).points[off]
    label = cell_label[off]
    rows, loose = judge(boxes(capture), points, label)
    tally = Counter(r["verdict"] for r in rows)
    return {"run": run_dir.name, "venue": capture.video_id, "objects": rows,
            "counts": {v: tally.get(v, 0) for v in VERDICTS}, "instances": int(label.max() + 1) if len(label) else 0,
            "instances_in_no_box": loose}
