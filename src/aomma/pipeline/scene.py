"""`aomma scene`: a scan's input shots as one scene, since one shot cannot see an item's far sides.

Each input shot's run (one round, one commit) is put in the scan's world by its shot's ARKit pose
(`views.run_to_scan`); nothing is registered. A shot whose pose failed gate 0 (`scancheck.pose_failures`) is left out
of the scene; its own run stands.

**Sightings**: each item a run labels (`labels.png`: large, small or built-in) with its LiDAR points in the world
(`refitems.lift`) and its gate 4 box (`boxes.json`, `judgeboxes.world_box`).

**Matching**, from geometry and the label maps only. A VLM's kind label is reported and decides nothing (no
`refitems._KIND_GROUPS`):
- *Cross-projection*: a sighting's points are projected into each other shot. A point is seen there where that shot's
  LiDAR depth agrees within `refshell.ON_M`; where the LiDAR is nearer, it is hidden and says nothing. Of the seen
  points, more than half on one item of that shot joins the two; more than half on the shell or on no label is
  `unlisted` there; else, with two or more of that shot's items among them, `split`.
- *Shared surfaces*, only where neither shot sees enough of the other's points: either's points lie on the other's
  (`refitems.shared`, at least `_SHARED_SHARE`), as the reference items are merged. Surface alone would join a flat
  thing to what it lies on (OfficeScan 005's photo frame to the desk, first try 26 November).
Links are joined in the pipeline's order (built-ins, then large items, then small), most agreeing first within each,
never so that one shot would see the item twice (`refitems.merge`'s rule).

**Boxes**: a scene item's box is `refitems.box` on every sighting's points, made as the references are. Beside it, each
sighting's `alone` box (`refitems.box` on its points only, the same rule from one view) and its run's gate 4 box, so a
judge can tell what the views add from what the box rule changes. Standing on a support is not applied here; each
shot's support (`boxes.json` `on`) is reported, and where they differ, so is that.

Writes `<out>/<scan>/scene.json`, and `points.npz` (each sighting's points) for the dashboard.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.data.capture import REFS, Scan, View
from aomma.data.scancheck import pose_failures
from aomma.data.views import run_scan, run_to_scan
from aomma.judges.judgeboxes import world_box
from aomma.references.refitems import _SHARED_SHARE, box, lift, shared
from aomma.references.refshell import ON_M

ITEM_CLASSES = ("large", "small", "builtin")
# The pipeline's order: built-ins come with the shell, then the large items, then the small.
STAGE_ORDER = ("builtin", "large", "small")
# Fewer seen points than this in another shot say nothing of what that shot labels there (gate 4's `MIN_PIXELS`).
MIN_SEEN = 20
# A box from fewer points than this says nothing (`refitems._MIN_POINTS`).
MIN_POINTS = 30


@dataclass
class Shot:
    """One input shot's run in the scan's world."""

    name: str
    run: Path
    view: View
    labels: np.ndarray  # the run's label map (`labels.png`)
    names: dict[int, tuple[str, str]]  # label value -> (id, class)
    depth_at: object = field(repr=False)  # image pixels (N, 2) -> LiDAR depth (N), NaN where none

    def look(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For world `points`: which this shot sees (in its frame, its LiDAR agreeing within `ON_M`), and the label
        value at each (0 where not seen)."""
        pixels, depth = self.view.project(points)
        lidar = self.depth_at(pixels)
        seen = np.isfinite(lidar) & (depth > 0) & (np.abs(lidar - depth) <= ON_M)
        values = np.zeros(len(points), self.labels.dtype)
        rows, cols = self.labels.shape
        x = (pixels[seen, 0] * cols / self.view.size[0]).astype(int).clip(0, cols - 1)
        y = (pixels[seen, 1] * rows / self.view.size[1]).astype(int).clip(0, rows - 1)
        values[seen] = self.labels[y, x]
        return seen, values


def load_shot(run_dir: Path) -> tuple[Scan, Shot]:
    scan, view = run_scan(run_dir)
    labels = np.asarray(Image.open(run_dir / "labels.png"))
    names = {e["value"]: (e["id"], e["class"]) for e in json.loads((run_dir / "labels.json").read_text())["labels"]}
    return scan, Shot(view.name, run_dir, view, labels, names, lambda pixels: scan.depth_at(view, pixels, sure=False))


def sightings_of(scan: Scan, shot: Shot) -> list[dict]:
    """Every item the run labels, with its world points, its gate 4 box and its support."""
    boxes = {}
    if (shot.run / "boxes.json").exists():
        boxes = {b["proxy"]["id"]: b for b in json.loads((shot.run / "boxes.json").read_text())["boxes"]}
    built = {p["id"]: p for p in json.loads((shot.run / "proxies.json").read_text())} if (shot.run / "proxies.json").exists() else {}
    to_world = run_to_scan(shot.run, shot.view)
    found = []
    for value, (name, kind) in shot.names.items():
        if kind not in ITEM_CLASSES:
            continue
        points = lift(scan, shot.view, shot.labels == value)
        run_box = boxes.get(name, {}).get("proxy") or built.get(name)
        found.append({
            "shot": shot.name, "id": name, "class": kind, "value": value, "points": points,
            "run_box": world_box(run_box, to_world) if run_box else None,
            "on": boxes.get(name, {}).get("on"),
        })
    return found


def cross_looks(sightings: list[dict], shots: dict[str, Shot]) -> list[dict]:
    """Each sighting's points as each other shot sees them: `link` (that shot's item), `unlisted` or `split`."""
    looks = []
    for i, s in enumerate(sightings):
        for name, other in shots.items():
            if name == s["shot"] or not len(s["points"]):
                continue
            seen, values = other.look(s["points"])
            n = int(seen.sum())
            if n < MIN_SEEN:
                continue
            counts = Counter(values[seen].tolist())
            top, top_n = counts.most_common(1)[0]
            top_name, top_class = other.names.get(top, ("", "none"))
            items = [v for v in counts if other.names.get(v, ("", ""))[1] in ITEM_CLASSES]
            look = {"sighting": i, "shot": name, "seen": n,
                    "labels": {other.names.get(v, ("none", ""))[0]: c for v, c in counts.most_common()}}
            if top_n * 2 > n and top_class in ITEM_CLASSES:
                look["link"] = top_name
            elif top_n * 2 > n:
                look["unlisted"] = top_class
            elif len(items) >= 2:
                look["split"] = [other.names[v][0] for v in items]
            looks.append(look)
    return looks


def stage(a: dict, b: dict) -> int:
    """A pair's place in the pipeline's order: the later stage of its two sightings."""
    return max(STAGE_ORDER.index(a["class"]), STAGE_ORDER.index(b["class"]))


def match(sightings: list[dict], looks: list[dict]) -> list[list[int]]:
    """Sightings joined into items, never with one shot seeing the item twice.

    Two sightings from shots S and T are one item when more than half of either's points that the other shot sees lie
    on the other (cross-projection). Only when neither shot sees enough of the other's points does shared surface decide
    (`refitems.shared`). Surface alone joins too much: a paper stack's points all lie within 5 cm of the desk under it.
    Pairs are joined in the pipeline's order, by the later stage of the two: built-ins (built with the shell) first,
    then large items, then small; the most agreeing first within each. A small thing a shot doesn't list lands wholly on
    what it sits on there, so by agreement alone it outranks that item's own sighting: Living3's noise draw had 006's
    toy owl (0.96 of 54 seen points) take 004's bookshelf from 006's shelf (0.85 of 1036), and the noise-floor
    OfficeScan's photo frame took its desk the same way."""
    seen_in = {(look["sighting"], look["shot"]): look for look in looks}
    pairs = []
    for i, a in enumerate(sightings):
        for j in range(i + 1, len(sightings)):
            b = sightings[j]
            if a["shot"] == b["shot"]:
                continue
            ab, ba = seen_in.get((i, b["shot"])), seen_in.get((j, a["shot"]))
            if ab or ba:
                share = max(ab["labels"].get(b["id"], 0) / ab["seen"] if ab else 0.0,
                            ba["labels"].get(a["id"], 0) / ba["seen"] if ba else 0.0)
                if share > 0.5:
                    pairs.append((stage(a, b), 1.0 + share, i, j))
                continue
            share = max(shared(a["points"], b["points"]), shared(b["points"], a["points"]))
            if share >= _SHARED_SHARE:
                pairs.append((stage(a, b), share, i, j))
    item_of = list(range(len(sightings)))
    for _, _, i, j in sorted(pairs, key=lambda p: (p[0], -p[1])):
        a, b = item_of[i], item_of[j]
        if a == b:
            continue
        if {sightings[k]["shot"] for k, n in enumerate(item_of) if n == a} & {sightings[k]["shot"] for k, n in enumerate(item_of) if n == b}:
            continue
        item_of = [a if n == b else n for n in item_of]
    return [[k for k, n in enumerate(item_of) if n == m] for m in dict.fromkeys(item_of)]


def scene_items(sightings: list[dict], groups: list[list[int]], looks: list[dict]) -> list[dict]:
    items, taken = [], set()
    for group in groups:
        members = [sightings[k] for k in group]
        name = Counter(s["id"] for s in members).most_common(1)[0][0]
        base, number = name, 2
        while name in taken:
            name, number = f"{base}_{number}", number + 1
        taken.add(name)
        points = np.concatenate([s["points"] for s in members])
        shots = {s["shot"] for s in members}
        reports = []
        for look in looks:
            if look["sighting"] not in group or look["shot"] in shots:
                continue
            if "unlisted" in look:
                reports.append({"kind": "unlisted", "shot": look["shot"], "as": look["unlisted"], "seen": look["seen"]})
            elif "split" in look:
                reports.append({"kind": "split", "shot": look["shot"], "into": look["split"], "seen": look["seen"]})
            elif "link" in look:
                # Linked by its pixels but not joined: the shot's item is already part of another scene item.
                reports.append({"kind": "claimed_elsewhere", "shot": look["shot"], "by": look["link"], "seen": look["seen"]})
        if len({s["class"] for s in members}) > 1:
            reports.append({"kind": "classes_differ", "by_shot": {s["shot"]: s["class"] for s in members}})
        if len({s["id"] for s in members}) > 1:
            reports.append({"kind": "names_differ", "by_shot": {s["shot"]: s["id"] for s in members}})
        supports = {s["shot"]: s["on"] for s in members if s["on"]}
        if len(set(supports.values())) > 1:
            reports.append({"kind": "supports_differ", "by_shot": supports})
        item = {
            "id": name, "shots": len(shots), "one_view": len(shots) == 1, "points": int(len(points)),
            "sightings": [{"shot": s["shot"], "item": s["id"], "class": s["class"], "points": int(len(s["points"])),
                           "on": s["on"], "run_box": s["run_box"],
                           "alone": box(s["points"]) if len(s["points"]) >= MIN_POINTS else None} for s in members],
            "box": box(points) if len(points) >= MIN_POINTS else None,
            "reports": reports,
        }
        items.append(item)
    return sorted(items, key=lambda i: (-i["shots"], i["id"]))


def build(runs: list[Path], out: Path, refs: Path = REFS) -> dict:
    """One scan's scene from its input shots' runs (one per shot). Writes `<out>/scene.json` and `points.npz`."""
    loaded = [load_shot(run) for run in runs]
    scan = loaded[0][0]
    if any(s.name != scan.name for s, _ in loaded):
        raise SystemExit("runs from more than one scan: build one scene per scan")
    names = [shot.name for _, shot in loaded]
    if len(set(names)) != len(names):
        raise SystemExit(f"{scan.name}: more than one run of a shot ({', '.join(sorted(names))}); give one draw")
    failed = pose_failures(scan.name, refs)
    shots = {shot.name: shot for _, shot in loaded if shot.name not in failed}
    sightings = [s for shot in shots.values() for s in sightings_of(scan, shot)]
    looks = cross_looks(sightings, shots)
    items = scene_items(sightings, match(sightings, looks), looks)
    result = {
        "scan": scan.name,
        "shots": {name: str(shot.run) for name, shot in sorted(shots.items())},
        "left_out": {name: failed[name] for name in sorted(set(names) & set(failed))},
        "items": items,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "points.npz", **{f"{s['shot']}/{s['id']}": s["points"].astype(np.float32) for s in sightings})
    return result


def runs_of_round(round_dir: Path, step: str) -> list[Path]:
    state = json.loads((round_dir / "round.json").read_text())
    found = next((s for s in state["steps"] if s["id"] == step), None)
    if found is None:
        raise SystemExit(f"{round_dir}: no step {step!r} (steps: {', '.join(s['id'] for s in state['steps'])})")
    return [Path(r) for r in found.get("runs", [])]


def by_scan(runs: list[Path]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for run in runs:
        manifest = json.loads((run / "run.json").read_text())
        if "scan" in manifest:
            grouped.setdefault(Path(manifest["scan"]).name, []).append(run)
    return grouped


def describe(result: dict) -> str:
    items = result["items"]
    many = [i for i in items if not i["one_view"]]
    lines = [f"== {result['scan']}: {len(result['shots'])} shots ({', '.join(result['shots'])})"
             + (f", left out {', '.join(f'{k} ({v})' for k, v in result['left_out'].items())}" if result["left_out"] else ""),
             f"  {len(items)} scene items, {len(many)} seen by two or more shots"]
    for item in many:
        sizes = "x".join(f"{v:.2f}" for v in item["box"]["size"]) if item["box"] else "no box"
        seen = ", ".join(f"{s['shot']}:{s['item']}" for s in item["sightings"])
        lines.append(f"  {item['id']}: {item['shots']} shots ({seen}), box {sizes} m")
        for report in item["reports"]:
            detail = {k: v for k, v in report.items() if k != "kind"}
            lines.append(f"    {report['kind']}: {detail}")
    counts = Counter(r["kind"] for i in items for r in i["reports"])
    lines.append("  reports: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"))
    return "\n".join(lines)
