"""The second stage of a staged run: list the furniture and appliances inside the shell, measure them,
and make and place their models.

Large items are listed given the shell's survey, so that nothing the shell built (a wall, a built-in, an opening) is
listed again as an item, and each item can be stood on a built-in the shell measured.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.config import Config, load_config
from aomma.layout import Placement, SceneLayout
from aomma.pipeline.assets import assets
from aomma.pipeline.checks import depth_check
from aomma.pipeline.placement import placement_facts
from aomma.pipeline.runfiles import compose_and_render, listed_small, load_points, wall_faces
from aomma.pipeline.shell import build_shell, shell, wall_confirm_with
from aomma.services import comfy_client, vlm_for
from aomma.stages.floor import draw_texture
from aomma.stages.image import to_jpeg
from aomma.stages.inventory import Inventory, draw_inventory
from aomma.stages.labels import floor_placed
from aomma.stages.large import (
    SQUARE_WITHIN_DEG,
    LargeSurvey,
    contents_holes,
    contents_id,
    seen_turn_deg,
    square_turn_deg,
    take_large,
)
from aomma.stages.occlusion import find_occlusions
from aomma.stages.pose import matrix_from_euler_xyz_deg
from aomma.stages.proxy import exclusive_masks, fit_proxies
from aomma.stages.segment import MIN_USABLE_BOX_IOU, box_fills, draw_masks, segment
from aomma.stages.shell import Survey
from aomma.stages.square import squareness
from aomma.stages.world import to_world
from aomma.usd.assets import write_proxy_box
from aomma.usd.sample import surface_facets
from aomma.vlm.ledger import Ledger


def large(run_dir: Path, config_path: Path, vlm_name: str | None) -> None:
    """The second stage of a staged run: list, model and place the furniture and appliances inside the shell.

    Builds the shell first if the run has none. Writes large_survey.json and
    the items' masks; rebuilds the shell (never rescaled from the items' estimated sizes, which were too often
    wrong); adds the items to inventory.json, proxies.json
    and the layout; generates and poses their models, held to the shell (see
    `stages.large`); and writes large.json, the stage's measures. Models and
    the survey already made are reused, so a run left part-way picks up.
    """
    # The items are placed inside the shell, so it is built first; a photo the shell finds no room in stops here.
    if not (run_dir / "shell.json").exists():
        shell(run_dir, config_path, vlm_name)
        if not (run_dir / "shell.json").exists():
            return  # not indoors
    config = load_config(config_path)
    image = Image.open(run_dir / "input.jpg")
    survey = Survey.model_validate_json((run_dir / "survey.json").read_text())
    # List and segment the items once; a run picked up again keeps its listing.
    if not (run_dir / "large_survey.json").exists():
        survey_large(run_dir, image, survey, config, vlm_name)
    listed = LargeSurvey.model_validate_json((run_dir / "large_survey.json").read_text())
    # An item whose mask lies nowhere near its box is not built: the mask is of something else.
    usable = [o for o in listed.objects if listed.box_iou.get(o.id, 0) >= MIN_USABLE_BOX_IOU]
    furniture = Inventory(objects=usable)
    masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0 for o in usable}

    comfy = comfy_client(config.comfy.light[0], run_dir)

    def draw(crop: Image.Image, material: str, name: str, grained: bool) -> Image.Image:
        return draw_texture(comfy, config.floor_texture_workflow, crop, material, f"{run_dir.name}_{name}", grained)

    # Rebuilt, so that a run carried on starts again from the shell's inventory and layout.
    print("== shell, rebuilt", flush=True)
    build_shell(run_dir, draw, comfy, wall_confirm_with(run_dir, config, vlm_name))

    # The items' boxes, in the shell's frame, each fitted to the pixels no built-in or smaller item claims.
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    built = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    built_masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png")) > 0 for o in built.objects}
    points_world = to_world(load_points(run_dir), scene.camera.matrix)
    owned = exclusive_masks(built_masks | masks)
    proxies = fit_proxies(image, points_world, {oid: owned[oid] for oid in masks}, furniture, scene.camera.matrix[:3, 3], floor_placed(run_dir))
    fitted = {p.id for p in proxies}
    inventory = Inventory(objects=built.objects + [o for o in usable if o.id in fitted])
    (run_dir / "inventory.json").write_text(inventory.model_dump_json(indent=2))
    saved = json.loads((run_dir / "proxies.json").read_text())
    (run_dir / "proxies.json").write_text(json.dumps(saved + [p.model_dump() for p in proxies], indent=2))
    # Each item stands in the layout as its box until its model replaces it (`assets`).
    for proxy in proxies:
        write_proxy_box(run_dir / "assets" / f"{proxy.id}.usda", proxy.size, proxy.color)
        scene.objects.append(Placement(
            name=proxy.id, asset=f"./assets/{proxy.id}.usda", translate=proxy.translate, rotate_xyz_deg=(0.0, 0.0, proxy.yaw_deg),
        ))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    # Small items already listed (a staged run lists them before any model) stand on and in front of these: their
    # pixels are cut out of the large items' masks, so they count as occluders, or a table is modelled with holes
    # where its cups stood (20261124-153236-Coffee).
    small_listed = listed_small(run_dir, exclude={o.id for o in inventory.objects})
    small_masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png").convert("L")) > 127 for o in small_listed}
    occlusions = find_occlusions(
        exclusive_masks(built_masks | masks | small_masks), load_points(run_dir), Inventory(objects=inventory.objects + small_listed),
    )
    # Only the large items' own occlusions are kept: the small items are not modelled in this stage.
    occlusions = {oid: found for oid, found in occlusions.items() if oid not in small_masks}
    # What stands inside an item (a shelf's books) is stage 3's: until then its pixels are judged as an occluder's.
    for oid in sorted(fitted):
        holes = contents_holes(masks[oid], listed.kinds.get(oid))
        if holes is not None:
            Image.fromarray(holes).save(run_dir / "masks" / f"{contents_id(oid)}.png")
            occlusions[oid].occluders.append(contents_id(oid))
            print(f"{oid}: {holes.sum() / (holes.sum() + masks[oid].sum()):.0%} of its outline holds things, left to stage 3", flush=True)
    (run_dir / "occlusion.json").write_text(json.dumps({oid: found.model_dump() for oid, found in occlusions.items()}, indent=2))
    compose_and_render(run_dir, scene)
    unfitted = [o.id for o in usable if o.id not in fitted]
    dropped = [o.id for o in listed.objects if o not in usable]
    print(
        f"{len(proxies)} large items: {', '.join(sorted(fitted)) or '-'}"
        + (f"; no 3D points: {', '.join(unfitted)}" if unfitted else "")
        + (f"; mask nowhere near its box: {', '.join(dropped)}" if dropped else ""),
        flush=True,
    )

    # The slow part: a model per item, generated, posed and held to the shell; then the stage's measures.
    print("== models", flush=True)
    assets(run_dir, sorted(fitted), config_path)
    _measure_large(run_dir, sorted(fitted), listed)


def survey_large(run_dir: Path, image: Image.Image, survey: Survey, config: Config, vlm_name: str | None) -> None:
    """List the large items given the shell's survey, and segment each from its box; writes large_survey.json and masks/<id>.png."""
    vlm = vlm_for(config, vlm_name, run_dir)
    ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
    # The ids the shell's survey used, so the listing gives the items others.
    taken = {o.id for o in survey.walls + survey.built_ins + survey.openings}
    listed, raw = take_large(image, survey.room_type, survey.built_ins, taken, vlm, ledger)
    (run_dir / "debug" / "large_survey_raw.txt").write_text(raw)
    print(f"large items: {', '.join(f'{o.id} ({listed.kinds[o.id]}, on {o.on})' for o in listed.objects) or '-'}", flush=True)
    if listed.objects:
        draw_inventory(image, Inventory(objects=listed.objects)).save(run_dir / "debug" / "large_inventory.jpg")
        # Segment each item from its box on the light ComfyUI server. How much of its box the masks cover is kept
        # with each: a box left mostly uncovered means the masks missed something in it (`box_fills`).
        comfy = comfy_client(config.comfy.light[0], run_dir)
        image_name = comfy.upload_image(to_jpeg(image), f"aomma_{run_dir.name}.jpg")
        masks, infos = segment(comfy, image_name, image.size, Inventory(objects=listed.objects))
        for oid, fill in box_fills(Inventory(objects=listed.objects), masks).items():
            infos[oid].fill = fill
        for oid, mask in masks.items():
            Image.fromarray(mask).save(run_dir / "masks" / f"{oid}.png")
        # Added to the shell's masks.json, never replacing it: the shell's own masks stay as it made them.
        saved = json.loads((run_dir / "masks.json").read_text())
        (run_dir / "masks.json").write_text(json.dumps(saved | {oid: info.model_dump() for oid, info in infos.items()}, indent=2))
        listed.box_iou = {oid: info.box_iou for oid, info in infos.items()}
        draw_masks(image, masks).save(run_dir / "debug" / "large_masks.jpg")
    (run_dir / "large_survey.json").write_text(listed.model_dump_json(indent=2))


def _measure_large(run_dir: Path, object_ids: list[str], listed: LargeSurvey) -> dict:
    """Stage 2's measures, per item and for the run; writes large.json.

    Per item: its outline fit, the share a wall hides, how far its lowest
    surface is off its support, how far it is turned from square to the
    walls, and what holding it to the shell moved. For the run: the depth
    check of the whole scene, and the shell's own measures, which stage 2
    must not make worse.
    """
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    placed = {o.name: o for o in scene.objects}
    poses = {p["id"]: p for p in json.loads((run_dir / "poses.json").read_text())} if (run_dir / "poses.json").exists() else {}
    items = {}
    for object_id in object_ids:
        placement = placed.get(object_id)
        # Not placed: no layout entry, no pose, no model on disk, or only its box (the model never came).
        if placement is None or object_id not in poses or not (run_dir / placement.asset).exists() or placement.asset.endswith(f"{object_id}.usda"):
            items[object_id] = {"kind": listed.kinds.get(object_id), "placed": False}
            continue
        facts = large_facts(run_dir, object_id)
        items[object_id] = {
            "kind": listed.kinds.get(object_id),
            **{key: facts[key] for key in (
                "on", "placed", "outline_fit", "hidden_by_wall", "off_support_m", "box_shaped", "seen_turn_deg", "off_square_deg",
                "longest_side_m", "size_vs_estimate", "inside_other", "inside_which", "shell_moves",
            )},
        }
    checked = depth_check(run_dir)
    measures = {
        "items": items,
        "world": json.loads((run_dir / "world.json").read_text()),
        "shell": json.loads((run_dir / "shell.json").read_text()),
        "depth_check": {"agree": checked["agree"], "room": checked["room"], "objects": checked["objects"]},
    }
    (run_dir / "large.json").write_text(json.dumps(measures, indent=2))
    for object_id, item in items.items():
        if item["placed"]:
            print(
                f"  {object_id:24s} fit {item['outline_fit']:.2f}, {item['hidden_by_wall']:.0%} behind a wall, "
                f"{item['off_support_m']:+.2f} m off its support, "
                + (f"{item['off_square_deg']} deg off square" if item["off_square_deg"] is not None
                   else "not box-shaped" if item["seen_turn_deg"] is not None else "square unknown from the photo")
                + (f" (stands {item['seen_turn_deg']:+.0f} deg off the walls)" if abs(item["seen_turn_deg"] or 0) > SQUARE_WITHIN_DEG else "")
            )
        else:
            print(f"  {object_id:24s} not placed")
    print(f"-> {run_dir}/large.json, debug/compare.jpg")
    return measures


def large_facts(run_dir: Path, object_id: str) -> dict:
    """`placement_facts` for a large item of a staged run, with what the shell adds.

    `off_support_m` is how far its lowest surface is off what it stands on (the
    floor, or its built-in's top), `box_shaped` how box-shaped its model is,
    `seen_turn_deg` how far the item's own faces in the photo turn from the walls
    (see `stages.large.seen_turn_deg`; None where they do not say), and
    `off_square_deg` how far its model is turned from the heading the photo
    shows: square to the walls for an item within `SQUARE_WITHIN_DEG` of them,
    its seen heading for one that stands at an angle. None for a round model
    (see `stages.large.square_turn_deg`), or where the photo does not say.
    `square_turn_deg` is the turn onto that heading, `placed` whether it stands in the scene, and
    `shell_moves` what holding it to the shell moved, or marked it as.
    """
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    placement = next(o for o in scene.objects if o.name == object_id)
    solved = {p["id"]: p for p in json.loads((run_dir / "poses.json").read_text())}[object_id]
    proxies = {p["id"]: p for p in json.loads((run_dir / "proxies.json").read_text())}
    on = {o.id: o.on for o in LargeSurvey.model_validate_json((run_dir / "large_survey.json").read_text()).objects}[object_id]
    # The height it should stand at: its built-in's top, or the floor (z = 0) for anything else.
    support = proxies[on]["translate"][2] + proxies[on]["size"][2] if on in proxies else 0.0
    facts = placement_facts(run_dir, object_id)
    rotation = matrix_from_euler_xyz_deg(placement.rotate_xyz_deg)
    facets = surface_facets(run_dir / placement.asset)
    walls = wall_faces(run_dir, scene.camera)
    mask = np.asarray(Image.open(run_dir / "masks" / f"{object_id}.png")) > 0
    # How the item's own faces in the photo turn from the walls decides the heading it is judged against: square to
    # the walls when it is nearly so, its seen heading when it clearly stands at an angle.
    seen_turn = seen_turn_deg(to_world(np.load(run_dir / "points.npy"), scene.camera.matrix), mask, walls)
    turn = None if seen_turn is None else square_turn_deg(
        facets, rotation, walls, 0.0 if abs(seen_turn) <= SQUARE_WITHIN_DEG else seen_turn
    )
    return facts | {
        "on": on,
        "placed": not placement.left_out,
        "off_support_m": round(facts["off_floor_m"] - support, 3),
        "box_shaped": round(squareness(facets[0] @ rotation.T, facets[1])[1], 2),
        "seen_turn_deg": seen_turn,
        "off_square_deg": None if turn is None else abs(turn),
        "square_turn_deg": turn,
        "shell_moves": solved.get("shell_moves"),
    }
