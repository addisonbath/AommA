"""`aomma judge-scene`: a scan's scene (`aomma scene`) against the reference items (gate 4, several shots;
archive/photo/PLAN-multi-shot.md step 4).

**Matching** is gate 4's own, made in each input shot (`judgeboxes.judge` on its run, nothing written to the run). A
reference item matched there to a run item follows that sighting to the scene item holding it. Over the shots, each
scene item a reference item reaches is given the pixels gate 4 matched there, and reference items take scene items one
to one, the most pixels first. A reference item is judged when at least one input shot in the scene sees it
(`judgeboxes.MIN_PIXELS`). One that gate 4 finds is the other reference's listing of an item (`twin_of`) in every shot
that sees it is left out as gate 4 leaves it out.

**Three boxes per matched item**, each compared with the reference (`scoring.compare_boxes`) and put to gate 4's bars
(`judgeboxes.verdict`):
- the scene's (`refitems.box` on every sighting's LiDAR points);
- each sighting's `alone` box (the same rule on that shot's points only). Scene against `alone` holds the rule fixed, so
  it shows what the views add; the bar is judged on this one;
- each sighting's run's gate 4 box (fitted to the run's depth-model points and stood on its support). Scene against
  gate 4 shows where the scene stands against what the pipeline builds today; reported beside it.
Of each set, the best and the median per measure.

**Not judged, and counted**: a scene item with no box (fewer than `scene.MIN_POINTS` LiDAR points), a reference item
that is only a face (`partial`) or left out by eye. A sighting with no `alone` box takes no part in the `alone` set.

A reference item whose shots' matches lie in more than one scene item is marked `spread` (the scene split it).

A `one_view` item's scene box is its `alone` box (same points, same rule): a difference is reported as a bug.

Writes `<scene>/judge_scene.json`.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aomma.data.capture import REFS
from aomma.judges.judgeboxes import OBLONG, judge as judge_shot, verdict
from aomma.scoring.scoring import compare_boxes

MEASURES = ("centre_m", "plan_m", "height_m", "size_off", "heading_deg")


def reference_items(folder: Path) -> tuple[list[dict], dict[str, str]]:
    """The scan's large and small reference items, each with its class, and those left out by eye, as gate 4 reads
    them (`judgeboxes.judge`)."""
    items = [{**i, "class": "large"} for i in json.loads((folder / "items.json").read_text())["items"]]
    if (folder / "small_items.json").exists():
        items += [{**i, "class": "small"} for i in json.loads((folder / "small_items.json").read_text())["items"]]
    by_eye = json.loads((folder / "items_by_eye.json").read_text()).get("left_out", {}) if (folder / "items_by_eye.json").exists() else {}
    return items, by_eye


def is_oblong(item: dict) -> bool:
    plan = sorted([item["size"][0], item["size"][2]])
    return bool(plan[1] >= OBLONG * plan[0])


def failures(f: dict) -> list[str]:
    """Which of gate 4's bars one compared box fails, by gate 4's own `verdict` (applied to small items too here)."""
    return verdict({"items": {"box": {**f, "class": "large"}}})["failed"].get("box", [])


def _size_off(ratios: list) -> float | None:
    """The worst of the three size ratios as a factor of 1 or more (x0.5 and x2 both 2); None if a ratio is missing."""
    if any(r is None or r <= 0 for r in ratios):
        return None
    return round(float(max(max(r, 1 / r) for r in ratios)), 2)


def compared(box: dict | None, item: dict) -> dict | None:
    """`box` against the reference `item`: gate 4's measures, `size_off`, and the bars it fails (large or small)."""
    if box is None:
        return None
    found = compare_boxes(box, item) | {"oblong": is_oblong(item)}
    found["size_off"] = _size_off(found["size_ratio"])
    found["fails"] = failures(found)
    return found


def _value(f: dict, measure: str) -> float | None:
    if measure == "height_m":
        return abs(f["height_m"])
    if measure == "heading_deg" and not f["oblong"]:
        return None
    return f[measure]


def summary(found: dict[str, dict | None]) -> dict | None:
    """Of a set of compared boxes (by shot): per measure, the best (least error) and the median; and how many pass."""
    rows = [f for f in found.values() if f is not None]
    if not rows:
        return None
    out = {"n": len(rows), "pass": sum(not f["fails"] for f in rows)}
    for measure in MEASURES:
        values = [v for f in rows if (v := _value(f, measure)) is not None]
        if values:
            out[measure] = {"best": round(float(min(values)), 3), "median": round(float(np.median(values)), 3)}
    return out


def against(scene: dict, set_summary: dict | None) -> dict | None:
    """The scene's error less the set's best and less its median, per measure (below 0: the scene is better)."""
    if set_summary is None:
        return None
    out = {}
    for measure in MEASURES:
        v = _value(scene, measure)
        if v is not None and measure in set_summary:
            out[measure] = {k: round(v - set_summary[measure][k], 3) for k in ("best", "median")}
    return out


def match_scene(scene: dict, shot_results: dict[str, dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """Reference item -> what the shots say of it (`seen`, `matched` run items), and reference item -> scene item."""
    holder = {(s["shot"], s["item"]): item["id"] for item in scene["items"] for s in item["sightings"]}
    found: dict[str, dict] = defaultdict(lambda: {"seen": {}, "matched": {}, "twin_in": {}, "reached": {}})
    votes: dict[tuple[str, str], float] = defaultdict(float)
    for shot, r in shot_results.items():
        for ref_id, row in r["items"].items():
            f = found[ref_id]
            f["seen"][shot] = row["pixels"]
            if "twin_of" in row:
                f["twin_in"][shot] = row["twin_of"]
            if row["run_item"] is None:
                continue
            f["matched"][shot] = row["run_item"]
            if (key := (shot, row["run_item"])) in holder:
                votes[(ref_id, holder[key])] += row["pixels"] * row["share"]
                f["reached"][shot] = holder[key]
    taken, scene_of = set(), {}
    for (ref_id, scene_id), _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if ref_id not in scene_of and scene_id not in taken:
            scene_of[ref_id] = scene_id
            taken.add(scene_id)
    return dict(found), scene_of


def judge(scene: dict, shot_results: dict[str, dict], items: list[dict], by_eye: dict[str, str]) -> dict:
    """The scene's boxes against the reference items, beside each sighting's `alone` and gate 4 boxes."""
    by_id = {i["id"]: i for i in items}
    scene_items = {i["id"]: i for i in scene["items"]}
    found, scene_of = match_scene(scene, shot_results)
    rows = {}
    for ref_id, f in sorted(found.items()):
        item = by_id[ref_id]
        if not f["matched"] and len(f["twin_in"]) == len(f["seen"]):
            continue
        row = {"class": item["class"], "description": item.get("description", ""), "seen_by": f["seen"],
               "matched_in": f["matched"], "scene_item": scene_of.get(ref_id)}
        if row["scene_item"] is None:
            # claimed: its scene items went to reference items with more pixels; unmatched: no shot matched it to an
            # item the scene holds.
            row["status"] = "claimed" if f["reached"] else "unmatched"
            rows[ref_id] = row
            continue
        if len(set(f["reached"].values())) > 1:
            # Its shots' matches lie in more than one scene item: the scene split what gate 4 finds as one (BedroomScan's
            # bed: 005's bed alone, 007's joined to 005's quilt).
            row["spread"] = f["reached"]
        s_item = scene_items[row["scene_item"]]
        row |= {"shots": s_item["shots"], "one_view": s_item["one_view"]}
        if item.get("partial"):
            row["status"] = "partial"
        elif ref_id in by_eye:
            row |= {"status": "left_out", "left_out": by_eye[ref_id]}
        elif s_item["box"] is None:
            row["status"] = "no_box"
        else:
            row["status"] = "compared"
            row["scene"] = compared(s_item["box"], item)
            row["alone"] = {s["shot"]: compared(s["alone"], item) for s in s_item["sightings"]}
            row["gate4"] = {s["shot"]: compared(s["run_box"], item) for s in s_item["sightings"]}
            row["alone_summary"], row["gate4_summary"] = summary(row["alone"]), summary(row["gate4"])
            row["vs_alone"] = against(row["scene"], row["alone_summary"])
            row["vs_gate4"] = against(row["scene"], row["gate4_summary"])
            if s_item["one_view"]:
                alone = s_item["sightings"][0]["alone"]
                if alone != s_item["box"]:
                    row["one_view_differs"] = True
        rows[ref_id] = row
    return {"scan": scene["scan"], "shots": sorted(shot_results), "left_out_shots": scene.get("left_out", {}),
            "items": rows, "counts": counts(rows)}


def counts(rows: dict[str, dict]) -> dict:
    """Per scan, by class: what is judged and what not, and how many of gate 4's bars pass by each box."""
    out = {}
    for kind in ("large", "small"):
        mine = {k: r for k, r in rows.items() if r["class"] == kind}
        status = defaultdict(int)
        for r in mine.values():
            status[r["status"] + ("_several" if r["status"] == "no_box" and not r["one_view"] else "")] += 1
        c = {"seen": len(mine), "status": dict(sorted(status.items()))}
        for group, keep in (("several", lambda r: not r["one_view"]), ("one_view", lambda r: r["one_view"])):
            judged = [r for r in mine.values() if r["status"] == "compared" and keep(r)]
            c[group] = {
                "judged": len(judged),
                "scene_pass": sum(not r["scene"]["fails"] for r in judged),
                "alone_any_pass": sum(bool(r["alone_summary"]) and r["alone_summary"]["pass"] > 0 for r in judged),
                "alone_all_pass": sum(bool(r["alone_summary"]) and r["alone_summary"]["pass"] == r["alone_summary"]["n"] for r in judged),
                "gate4_any_pass": sum(bool(r["gate4_summary"]) and r["gate4_summary"]["pass"] > 0 for r in judged),
                "gate4_all_pass": sum(bool(r["gate4_summary"]) and r["gate4_summary"]["pass"] == r["gate4_summary"]["n"] for r in judged),
                "no_alone": sum(r["alone_summary"] is None for r in judged),
            }
            for which in ("vs_alone", "vs_gate4"):
                c[group][which] = {}
                for measure in MEASURES:
                    for k in ("best", "median"):
                        values = [r[which][measure][k] for r in judged if r[which] and measure in r[which]]
                        if values:
                            c[group][which].setdefault(measure, {})[k] = round(float(np.median(values)), 3)
        c["spread"] = sorted(k for k, r in mine.items() if "spread" in r)
        c["one_view_differs"] = sorted(k for k, r in mine.items() if r.get("one_view_differs"))
        out[kind] = c
    return out


def judge_dir(scene_dir: Path, refs: Path = REFS) -> dict:
    """Judge `<scene_dir>/scene.json` and write `judge_scene.json` beside it. The input runs are judged by gate 4 in
    memory; nothing is written to them."""
    scene = json.loads((scene_dir / "scene.json").read_text())
    shot_results = {shot: judge_shot(Path(run), refs) for shot, run in scene["shots"].items()}
    items, by_eye = reference_items(refs / scene["scan"])
    result = judge(scene, shot_results, items, by_eye)
    (scene_dir / "judge_scene.json").write_text(json.dumps(result, indent=2))
    return result


def _fmt(f: dict | None) -> str:
    if f is None:
        return "-"
    head = f"plan {f['plan_m']:.2f} height {f['height_m']:+.2f} size x{f['size_off']}"
    if f["oblong"]:
        head += f" heading {f['heading_deg']:.0f}"
    return head + (" FAIL" if f["fails"] else "")


def describe(result: dict) -> str:
    lines = [f"== {result['scan']}: shots {', '.join(result['shots'])}"
             + (f"; left out {', '.join(result['left_out_shots'])}" if result["left_out_shots"] else "")]
    for kind, c in result["counts"].items():
        lines.append(f"  {kind}: {c['seen']} reference items seen; " + ", ".join(f"{k} {v}" for k, v in c["status"].items()))
        for group in ("several", "one_view"):
            g = c[group]
            if not g["judged"]:
                continue
            lines.append(f"    {group}: {g['judged']} judged; bars pass: scene {g['scene_pass']}, alone any {g['alone_any_pass']}"
                         f" / all {g['alone_all_pass']}, gate 4 any {g['gate4_any_pass']} / all {g['gate4_all_pass']}"
                         + (f" ({g['no_alone']} with no alone box)" if g["no_alone"] else ""))
            for which in ("vs_alone", "vs_gate4"):
                parts = [f"{m} {v['best']:+.3f}/{v['median']:+.3f}" for m, v in g[which].items()]
                lines.append(f"      scene {which.replace('_', ' ')} (median over items of scene - best / - median): " + ", ".join(parts))
        if c["spread"]:
            lines.append(f"    spread over several scene items: {', '.join(c['spread'])}")
        if c["one_view_differs"]:
            lines.append(f"    BUG one_view scene box differs from alone: {', '.join(c['one_view_differs'])}")
    for ref_id, r in result["items"].items():
        if r["class"] != "large":
            continue
        head = f"  {ref_id}: "
        if r["status"] != "compared":
            lines.append(head + r["status"] + (f" ({r['scene_item']}, {r['shots']} shots)" if r.get("scene_item") else ""))
            continue
        lines.append(head + f"{r['scene_item']}, {r['shots']} shots: scene {_fmt(r['scene'])}"
                     + (f" (spread over {', '.join(f'{k}:{v}' for k, v in r['spread'].items())})" if "spread" in r else ""))
        for shot in r["alone"]:
            lines.append(f"      {shot}: alone {_fmt(r['alone'][shot])} | gate 4 {_fmt(r['gate4'][shot])}")
    return "\n".join(lines)
