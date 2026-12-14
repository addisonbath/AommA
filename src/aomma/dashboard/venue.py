"""The dashboard's page for a per-venue run (the 3D-first pipeline, `pipeline/venue.py`): what each stage made, read
back through the stages' own types, and a plan of the run drawn from above.

A photo run's page follows one photo through perception and models; a per-venue run has no single photo. It is
built from many frames fused into one cloud, so its page follows that build instead: the frames given, the fused
cells, the shell found in them, the instances, what the VLM called each one, its box, and the twin. Every stage may
be missing while the run is being built (or rebuilt one stage at a time), so each is shown only once its file is
there.
"""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aomma.stages import fuse as F
from aomma.stages import fusedshell as S
from aomma.stages import instances as I
from aomma.stages import meaning as M
from aomma.stages import shape as SH
from aomma.stages import twin as T

PLAN_FILE = "debug/plan.png"
# The plan's longer side in pixels: a room of 6-10 m at about 1 px a centimetre, enough to tell boxes 10 cm apart.
PLAN_PX = 1000
PLAN_MARGIN_PX = 24
# Instances in turn take these colours; a run holds 20-60, so colours repeat, but neighbours rarely share one.
PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 200, 200),
           (240, 50, 230), (160, 160, 20), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128)]
_ASK_LABEL = re.compile(r"meaning of instance (\d+)")


def is_venue_run(run_dir: Path) -> bool:
    """Whether a run is a per-venue build: it has no single input photo and has fused its frames, or got as far."""
    return not (run_dir / "input.jpg").exists() and any(
        (run_dir / name).exists() for name in (F.SUMMARY_FILE, S.SHELL_FILE, T.TWIN_FILE))


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _picture(run_dir: Path, relative: str) -> dict | None:
    path = run_dir / relative
    # The modification time lets the page refetch a picture only when it changes.
    return {"path": f"{run_dir.name}/{relative}", "version": int(path.stat().st_mtime)} if path.exists() else None


def _ask_pictures(run_dir: Path) -> dict[int, str]:
    """Each instance's meaning question's picture (the outlined views the VLM saw), by instance; the last asked wins,
    since an instance asked again was asked because its first reply could not be read."""
    pictures = {}
    for record in sorted((run_dir / "asks").glob("*.json")):
        ask = _load(record) or {}
        found = _ASK_LABEL.fullmatch(ask.get("label", ""))
        if found and ask.get("image") and (run_dir / "asks" / ask["image"]).exists():
            pictures[int(found.group(1))] = f"asks/{ask['image']}"
    return pictures


def venue_detail(run_dir: Path) -> dict:
    """Everything the page shows for one per-venue run, stage by stage; a stage not yet run is None."""
    run = _load(run_dir / "run.json") or {}
    fused = _load(run_dir / F.SUMMARY_FILE)
    shell = _load(run_dir / S.SHELL_FILE)
    instances = I.Instances.read(run_dir) if (run_dir / I.INSTANCES_FILE).exists() else None
    meanings = M.Meanings.read(run_dir) if (run_dir / M.MEANING_FILE).exists() else None
    shapes = SH.Shapes.read(run_dir) if (run_dir / SH.SHAPE_FILE).exists() else None
    twin = T.Twin.read(run_dir) if (run_dir / T.TWIN_FILE).exists() else None
    usage_path = run_dir / "usage.jsonl"
    usage = [json.loads(line) for line in usage_path.read_text().splitlines() if line.strip()] if usage_path.exists() else []

    frames = []
    for frame in (fused or {}).get("frames", []):
        shot = _picture(run_dir, f"{I.FRAMES_DIR}/{frame['name']}/input.jpg")
        frames.append({"name": frame["name"], "picture": shot})

    shell_found = None
    if shell:
        found = shell["found"]
        floor, ceiling = found["floor"], found["ceiling"]
        shell_found = {
            "planes": {kind: sum(p["kind"] == kind for p in shell["planes"]) for kind in ("floor", "ceiling", "wall")},
            "floor": floor.get("found", False), "ceiling": ceiling.get("found", False),
            # Floor to ceiling, where both were found: the room's height as measured, nothing assumed.
            "height_m": ceiling["level"] - floor["level"] if floor.get("found") and ceiling.get("found") else None,
            "walls_found": found["walls"]["found"], "walls_kept": found["walls"]["kept"],
            "walls_refused": {why: n for why, n in found["walls"]["refused"].items() if n},
        }

    objects = []
    if instances:
        meaning_of = {m.instance: m for m in meanings.meanings} if meanings else {}
        box_of = {b.instance: b for b in shapes.boxes} if shapes else {}
        why_out = {i: why for why, ids in (twin.left_out if twin else {}).items() for i in ids}
        boxed = set(twin.boxed) if twin else set()
        asked = _ask_pictures(run_dir)
        for inst in instances.instances:
            meaning, box = meaning_of.get(inst.id), box_of.get(inst.id)
            objects.append({
                "id": inst.id, "label": inst.label, "cells": inst.cells, "views": len(inst.segments),
                "colour": "#%02x%02x%02x" % PALETTE[inst.id % len(PALETTE)],
                "name": meaning.name if meaning else None, "kind": meaning.kind if meaning else None,
                "count": meaning.count if meaning else None,
                "asked": _picture(run_dir, asked[inst.id]) if inst.id in asked else None,
                "box": {"size": box.size, "yaw_deg": box.yaw_deg, "heading": box.heading, "stood": box.stood,
                        "moved_m": box.moved_m} if box else None,
                "twin": None if not twin else "boxed" if inst.id in boxed else why_out.get(inst.id, "not boxed"),
            })

    return {
        "kind": "venue",
        "name": run_dir.name,
        "source": run.get("source"),
        "condition": run.get("condition"),
        "commit": run.get("commit"),
        "frames": frames,
        "fused": {k: fused[k] for k in ("points", "cells", "voxel_m")} if fused else None,
        "shell": shell_found,
        "instances": {"count": len(instances.instances), "off_shell": instances.off_shell,
                      "segments": instances.segments, "groups": instances.groups} if instances else None,
        "meaning": {"vlm": meanings.vlm, "asks": meanings.asks,
                    "seconds": sum(u.get("seconds", 0) for u in usage if u.get("stage") == "meaning")}
        if meanings else None,
        "shape": {"boxes": len(shapes.boxes), "stood": _tally(b.stood for b in shapes.boxes),
                  "heading": _tally(b.heading for b in shapes.boxes)} if shapes else None,
        "twin": {"boxed": len(twin.boxed), "left_out": {why: len(ids) for why, ids in twin.left_out.items()}}
        if twin else None,
        "plan": _picture(run_dir, plan_picture(run_dir).relative_to(run_dir).as_posix())
        if (run_dir / F.POINTS_FILE).exists() else None,
        "scene": _picture(run_dir, T.TWIN_USD),
        "objects": objects,
    }


def _tally(values) -> dict[str, int]:
    tally: dict[str, int] = {}
    for value in values:
        tally[value] = tally.get(value, 0) + 1
    return tally


def plan_inputs(run_dir: Path) -> list[Path]:
    """The files the plan is drawn from: it is drawn again when any of them is newer than it."""
    names = (F.POINTS_FILE, S.SHELL_FILE, I.CELLS_FILE, SH.SHAPE_FILE, T.TWIN_FILE)
    return [run_dir / name for name in names if (run_dir / name).exists()]


def plan_picture(run_dir: Path) -> Path:
    """The run's plan (`draw_plan`) as debug/plan.png, drawn again whenever a file it is drawn from has changed."""
    out = run_dir / PLAN_FILE
    newest = max(path.stat().st_mtime for path in plan_inputs(run_dir))
    if not out.exists() or out.stat().st_mtime < newest:
        out.parent.mkdir(exist_ok=True)
        draw_plan(run_dir).save(out)
    return out


def draw_plan(run_dir: Path) -> Image.Image:
    """The run seen from above (run's world, +z up, so x right and y up on the page): the floor's built cells in
    pale sand, each instance's cells in its colour, the walls' built cells in black, and each
    box's footprint outlined in its instance's colour, solid if the twin holds it and dashed grey if left out. The
    shell's own cells are pale grey and the cells off it that formed no instance (too small) dark grey."""
    points = F.read(run_dir).points
    low, high = np.percentile(points[:, :2], 0.5, axis=0), np.percentile(points[:, :2], 99.5, axis=0)
    scale = (PLAN_PX - 2 * PLAN_MARGIN_PX) / max(float((high - low).max()), 1e-6)
    size = tuple(int(v) for v in np.ceil((high - low) * scale) + 2 * PLAN_MARGIN_PX)
    # A strip under the plan holds the scale bar, clear of anything drawn.
    image = Image.new("RGB", (size[0], size[1] + PLAN_MARGIN_PX), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    def to_px(xy: np.ndarray) -> np.ndarray:
        px = (np.asarray(xy, float).reshape(-1, 2) - low) * scale + PLAN_MARGIN_PX
        px[:, 1] = size[1] - px[:, 1]  # y up on the page
        return px

    def dots(xy: np.ndarray, colour, metres: float) -> None:
        r = max(metres * scale / 2, 0.5)
        for x, y in to_px(xy):
            draw.rectangle((x - r, y - r, x + r, y + r), fill=colour)

    planes = S.read(run_dir) if (run_dir / S.SHELL_FILE).exists() else []

    def plane_cells(plane: S.Plane) -> np.ndarray:
        rows, cols = np.nonzero(plane.mask)
        return (plane.origin + np.outer((rows + 0.5) * S.CELL_M, plane.u) + np.outer((cols + 0.5) * S.CELL_M, plane.v))

    for plane in planes:
        if plane.kind == "floor":
            dots(plane_cells(plane)[:, :2], (243, 233, 210), S.CELL_M)
    owner = np.load(run_dir / I.CELLS_FILE) if (run_dir / I.CELLS_FILE).exists() else np.full(len(points), I.SHELL)
    # Highest last, so a table's top hides the floor under it, as from above.
    order = np.argsort(points[:, 2])
    voxel = F.VOXEL_M
    # The shell's cells pale, the cells off it that formed no instance (too small) darker: what was left unbuilt.
    dots(points[order[owner[order] == I.SHELL], :2], (222, 222, 222), voxel)
    dots(points[order[owner[order] == I.IN_NONE], :2], (150, 150, 150), voxel)
    for i in order[owner[order] >= 0]:
        dots(points[i:i + 1, :2], PALETTE[owner[i] % len(PALETTE)], voxel)
    for plane in planes:
        if plane.kind == "wall":
            dots(plane_cells(plane)[:, :2], (30, 30, 30), S.CELL_M)

    if (run_dir / SH.SHAPE_FILE).exists():
        twin = T.Twin.read(run_dir) if (run_dir / T.TWIN_FILE).exists() else None
        boxed = set(twin.boxed) if twin else None
        for box in SH.Shapes.read(run_dir).boxes:
            corners = [tuple(c) for c in to_px(box.corners())]
            kept = boxed is None or box.instance in boxed
            if kept:
                draw.polygon(corners, outline=PALETTE[box.instance % len(PALETTE)], width=3)
            else:
                for a, b in zip(corners, corners[1:] + corners[:1]):
                    _dashed(draw, a, b, (150, 150, 150))
            x, y = to_px(box.translate[:2])[0]
            draw.text((x, y), str(box.instance), fill=(0, 0, 0), anchor="mm")
    # One metre, for scale.
    x0, y0 = PLAN_MARGIN_PX, size[1] + PLAN_MARGIN_PX / 2
    draw.line((x0, y0, x0 + scale, y0), fill=(0, 0, 0), width=2)
    draw.text((x0 + scale + 6, y0), "1 m", fill=(0, 0, 0), anchor="lm")
    return image


def _dashed(draw: ImageDraw.ImageDraw, a: tuple, b: tuple, colour, dash_px: float = 6) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    for start in np.arange(0, length, 2 * dash_px):
        end = min(start + dash_px, length)
        p, q = a + (b - a) * start / length, a + (b - a) * end / length
        draw.line((*p, *q), fill=colour, width=2)
