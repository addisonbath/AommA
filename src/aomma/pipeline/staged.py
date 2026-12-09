"""A photo through every layout-first build step in order, picking up where a run left off, and the
box layout that shows every item as its fitted box (no models).

The box layout (boxes.usda) is the scene the end-to-end scores read by default (`aomma e2e-score --scene`), and it
needs no generated models, so a round can judge the layout before any model is made.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.config import load_config
from aomma.layout import Camera, Placement, SceneLayout
from aomma.pipeline.large import survey_large
from aomma.pipeline.runfiles import load_points
from aomma.pipeline.shell import shell
from aomma.pipeline.small import small
from aomma.provenance import run_source
from aomma.render.blender import render
from aomma.services import comfy_client, vlm_for
from aomma.stages.image import load_source
from aomma.stages.labels import floor_placed
from aomma.stages.proxy import Proxy
from aomma.stages.score import BUILT_IN_EDGE, LARGE_EDGE, SMALL_EDGE, draw_wireframes
from aomma.stages.shell import Survey
from aomma.stages.world import to_world
from aomma.usd.assets import write_proxy_box
from aomma.usd.compose import compose_scene
from aomma.vlm.ledger import Ledger

# `aomma staged`'s steps, in order, as staged.json records them done.
STAGED_STEPS = ("shell", "large-survey", "shell-again", "small", "labels", "relook", "boxes")


def staged(run_dir: Path, config_path: Path, vlm_name: str | None) -> None:
    """A photo through the layout-first gates' build steps, as a round runs them (lab/fresh_runs.toml), no models:
    the shell; the large items' listing and masks (the first half of `large`); the shell again with those masks;
    the small items; the labels; the relook; the box layout. Gate 5 (models) is left to `aomma small-models` and
    the like once gate 4 holds.

    Each step done is written to staged.json, so a run stopped part-way picks up where it left off.
    """
    from aomma.stages.labels import describe, label_run
    from aomma.stages.relook import describe as describe_relook
    from aomma.stages.relook import predict, relook

    # The steps already done, so a run stopped part-way (a crash, `aomma stop`) is picked up at the next one.
    record = run_dir / "staged.json"
    done = json.loads(record.read_text())["done"] if record.exists() else []
    config = load_config(config_path)
    for step in STAGED_STEPS:
        if step in done:
            continue
        print(f"== {step}", flush=True)
        if step in ("shell", "shell-again"):
            shell(run_dir, config_path, vlm_name)
            if not (run_dir / "shell.json").exists():
                print(f"{run_dir}: no shell built (not indoors?); stopping", flush=True)
                return
        elif step == "large-survey":
            # Listed already (by an earlier build, or in a run copied with its listing): kept, not asked again.
            if not (run_dir / "large_survey.json").exists():
                survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
                survey_large(run_dir, Image.open(run_dir / "input.jpg"), survey, config, vlm_name)
        elif step == "small":
            small(run_dir, config_path, vlm_name)
        elif step == "labels":
            print(describe(run_dir, label_run(run_dir)), flush=True)
        elif step == "relook":
            predict([run_dir])
            ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
            result = relook(run_dir, vlm_for(config, vlm_name, run_dir), ledger, comfy_client(config.comfy.light[0], run_dir))
            print(describe_relook(run_dir, result), flush=True)
        elif step == "boxes":
            box_layout(run_dir)
        # Recorded after each step, not at the end, so a stop loses at most the step it stopped in.
        done.append(step)
        record.write_text(json.dumps({"done": done}))
    print(f"-> {run_dir}: shell, large and small items, labels and box layout (no models); see debug/labels.jpg", flush=True)


def draw_box_layout(image: Image.Image, built_ins: list[Proxy], boxes: list, flats: list, camera: Camera) -> Image.Image:
    """The whole box layout over the photo: every built-in's and item's box edges, coloured by what it is (built-ins
    green, large items blue, small items yellow), and each sheet's outline (in violet)."""
    from PIL import ImageDraw

    colors = {p.id: BUILT_IN_EDGE for p in built_ins} | {b.proxy.id: LARGE_EDGE if b.kind == "large" else SMALL_EDGE for b in boxes}
    drawn = draw_wireframes(image, built_ins + [b.proxy for b in boxes], camera, colors).convert("RGB")
    pen = ImageDraw.Draw(drawn)
    for flat in flats:
        pen.polygon([tuple(xy) for xy in flat.outline_px], outline=(190, 80, 220), width=2)
    return drawn


def box_layout(run_dir: Path) -> None:
    """Gate 4: every large and small item as a box in the shell, stood on its support (see `stages.boxes`); no model.

    Each small item is first given its form (`stages.forms`): a sheet (more of it a layer on a surface than not) is
    painted from the photo onto that surface, and gets no box.

    Takes the label map (`aomma labels`) and the shell's layout; leaves layout.json and scene.usda as the shell made
    them. Writes forms.json, assets/flats/<id>.usda and .png, boxes.json, assets/<id>.usda, boxes_layout.json,
    boxes.usda, boxes.png, debug/boxes.jpg (the built-ins' and the items' box edges over the photo, the flats' outlines),
    debug/boxes_compare.jpg (photo beside render).
    """
    from aomma.stages.boxes import fit_boxes
    from aomma.stages.forms import BOX, SHEET, built_on, decide_forms, fit_flat, flat_texture, sheet_pixels
    from aomma.stages.inventory import InventoryObject
    from aomma.usd.assets import write_painted_sheet

    if not (run_dir / "labels.json").exists():
        raise SystemExit(f"{run_dir}: no label map yet; run `aomma labels {run_dir}` first")

    # What the boxes are fitted from: the photo, the shell's layout and built-ins, every listed item, the label map
    # (which pixel is which item) and the depth points in the room's frame.
    image = Image.open(run_dir / "input.jpg").convert("RGB")
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    built_ins = [Proxy(**p) for p in json.loads((run_dir / "proxies.json").read_text())]
    objects = {
        o["id"]: InventoryObject(**o)
        for name in ("large_survey.json", "small_survey.json") if (run_dir / name).exists()
        for o in json.loads((run_dir / name).read_text())["objects"]
    }
    labels = json.loads((run_dir / "labels.json").read_text())["labels"]
    label_map = np.asarray(Image.open(run_dir / "labels.png"))
    points_world = to_world(load_points(run_dir), scene.camera.matrix)
    layers_path = run_dir / "debug" / "labels_layers.png"
    layer_map = np.asarray(Image.open(layers_path)) if layers_path.exists() else np.zeros_like(label_map)
    eye = scene.camera.matrix[:3, 3]

    # Each small item's form: a sheet lying on a surface (a rug, a poster) or a box.
    forms = decide_forms(label_map, layer_map, labels, points_world, eye)
    # Sheets are painted from the full-resolution photo the run was made from, or from input.jpg where the run
    # no longer finds it.
    try:
        source = load_source(run_source(run_dir))
    except (FileNotFoundError, KeyError):
        source = image
    value = {e["id"]: e["value"] for e in labels}
    sheet_ids = {f.id for f in forms.values() if f.form == SHEET}
    # Each large item's own mask, as the segmenter made it (`stages.boxes.fit_boxes`).
    large_ids = {e["id"] for e in labels if e["class"] == "large"}
    own_masks = {oid: np.asarray(Image.open(run_dir / "masks" / f"{oid}.png").convert("L").resize(image.size, Image.NEAREST)) > 127
                 for oid in large_ids if (run_dir / "masks" / f"{oid}.png").exists()}
    found, skipped = fit_boxes(image, points_world, label_map, labels, objects, built_ins, eye, sheet_ids, own_masks, floor_placed(run_dir))
    # What a sheet's surface may be built as: the built-ins' and the items' boxes just fitted, and the walls.
    built = {p.id: p for p in built_ins} | {b.proxy.id: b.proxy for b in found}
    walls_path = run_dir / "walls.json"
    walls = [Proxy(**w) for w in json.loads(walls_path.read_text())] if walls_path.exists() else []
    # Each sheet becomes a flat, painted quad on its surface; one whose pixels fit no plane there is left unbuilt.
    flats, flat_placements, unbuilt = [], [], []
    flat_dir = run_dir / "assets" / "flats"
    for form in forms.values():
        if form.form != SHEET:
            continue
        mask_path = run_dir / "masks" / f"{form.id}.png"
        mask = None
        if mask_path.exists():
            # A mask made at another resolution than the label map is resized to it, keeping its edges hard.
            mask_image = Image.open(mask_path).convert("L")
            mask = np.asarray(mask_image.resize(label_map.shape[::-1], Image.NEAREST) if mask_image.size != label_map.shape[::-1]
                              else mask_image) > 127
        pixels = sheet_pixels(mask, label_map, layer_map, value[form.id], value.get(form.surface))
        flat = fit_flat(form, pixels, scene.camera, built_on(form, built, walls))
        if flat is None:
            unbuilt.append(form.id)
            continue
        flats.append(flat)
        flat_dir.mkdir(parents=True, exist_ok=True)
        flat_texture(source, pixels, flat, scene.camera).save(flat_dir / f"{form.id}.png")
        pivot = np.array(flat.corners).mean(axis=0)
        write_painted_sheet(flat_dir / f"{form.id}.usda", [tuple(np.array(c) - pivot) for c in flat.corners],
                            flat_dir / f"{form.id}.png")
        flat_placements.append(Placement(name=form.id, asset=f"./assets/flats/{form.id}.usda",
                                         translate=tuple(float(x) for x in pivot)))
    (run_dir / "forms.json").write_text(json.dumps({"forms": [f.model_dump() for f in forms.values()],
                                                    "flats": [f.model_dump() for f in flats], "unbuilt": unbuilt},
                                                   indent=2))

    # The shell's own placements, without any item an earlier stage put in the layout.
    placed = {e["id"] for e in labels if e["class"] in ("large", "small")}
    shell_placements = [o for o in scene.objects if o.name not in placed]
    # Every fitted box as a plain box asset, turned about the vertical only: a box is fitted upright.
    placements = []
    for box in found:
        proxy = box.proxy
        write_proxy_box(run_dir / "assets" / f"{proxy.id}.usda", proxy.size, proxy.color)
        placements.append(Placement(
            name=proxy.id, asset=f"./assets/{proxy.id}.usda", translate=proxy.translate, rotate_xyz_deg=(0.0, 0.0, proxy.yaw_deg),
        ))
    # The box layout is written beside the shell's own layout.json and scene.usda, never over them.
    layout = SceneLayout(camera=scene.camera, objects=shell_placements + placements + flat_placements)
    (run_dir / "boxes.json").write_text(json.dumps({"boxes": [b.model_dump() for b in found], "no_points": skipped}, indent=2))
    (run_dir / "boxes_layout.json").write_text(layout.model_dump_json(indent=2))
    draw_box_layout(image, built_ins, found, flats, scene.camera).save(run_dir / "debug" / "boxes.jpg", quality=88)
    # Rendered and set beside the photo for review by eye.
    compose_scene(layout, run_dir / "boxes.usda")
    camera = scene.camera
    render(run_dir / "boxes.usda", run_dir / "boxes.png", camera.width, camera.height)
    compare = Image.new("RGB", (camera.width * 2, camera.height))
    compare.paste(image, (0, 0))
    compare.paste(Image.open(run_dir / "boxes.png").convert("RGB"), (camera.width, 0))
    compare.save(run_dir / "debug" / "boxes_compare.jpg", quality=88)

    # A summary for the log: how many of each, and what each box was stood on.
    counts = {k: sum(b.kind == k for b in found) for k in ("large", "small")}
    stood = {s: sum(b.stood == s for b in found) for s in ("floor", "top", "level", "inside", "own")}
    shapes = {k: sum(f.form == k for f in forms.values()) for k in (SHEET, BOX)}
    print(f"small items' forms: {shapes[SHEET]} sheets, {shapes[BOX]} boxes"
          + (f" (sheets: {', '.join(f.id for f in flats)})" if flats else "")
          + (f"; no sheet fits its plane: {', '.join(unbuilt)}" if unbuilt else ""), flush=True)
    print(f"boxes: {counts['large']} large, {counts['small']} small; on the floor {stood['floor']}, on a support's top "
          f"{stood['top']}, on a lower level of one {stood['level']}, inside a support {stood['inside']}, as measured {stood['own']}"
          + (f"; no 3D points: {', '.join(skipped)}" if skipped else ""), flush=True)
    print(f"-> {run_dir}/boxes.json, boxes.usda, debug/boxes.jpg, debug/boxes_compare.jpg", flush=True)
