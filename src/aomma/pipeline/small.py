"""The third stage of a staged run: list and segment the small items, support by support, and give
the thin ones boxes instead of models.

Listing (`small`) and modelling (`small_models`) are separate commands: a round judges the small items' masks and
boxes (gates 3 and 4) before any model is made for them.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.config import load_config
from aomma.layout import Placement, SceneLayout
from aomma.pipeline.assets import assets
from aomma.pipeline.runfiles import compose_and_render, load_points
from aomma.services import comfy_client, vlm_for
from aomma.stages.inventory import Inventory, InventoryObject
from aomma.stages.occlusion import find_occlusions
from aomma.stages.proxy import Proxy, exclusive_masks
from aomma.usd.assets import write_proxy_box
from aomma.vlm.ledger import Ledger


def small(run_dir: Path, config_path: Path, vlm_name: str | None) -> None:
    """Gate 3: list and segment the small items of a run whose shell and large items are made; no model is made.

    Writes small_survey.json, masks/<id>.png, debug/small_masks.jpg and debug/small/ (see `stages.small`).
    """
    from aomma.stages.small import survey_small

    # The small items are listed on the shell's and the large items' supports, so the shell must exist.
    if not (run_dir / "survey.json").exists():
        raise SystemExit(f"{run_dir}: no shell yet; run `aomma shell {run_dir}` first")
    config = load_config(config_path)
    ledger = Ledger(run_dir / "usage.jsonl", config.max_billed_tokens)
    result = survey_small(run_dir, vlm_for(config, vlm_name, run_dir), ledger, comfy_client(config.comfy.light[0], run_dir))
    print(f"small items: {len(result.objects)} kept over {len(result.supports)} supports and the room"
          + (f"; {len(result.merged)} found twice, kept once" if result.merged else ""), flush=True)


def small_models(run_dir: Path, object_ids: list[str], config_path: Path) -> None:
    """Gate 5 for small items: generate and pose a model for each small item the box layout built as a box
    (`aomma boxes`), through the same path as the large items' (`assets`). An item thinner than `labels.SAME_DEPTH_M`
    on any side stays a box: the depth can't show more of its shape than the box does. Each item joins the run's
    inventory, its gate 4 box as its proxy (placed in the layout), and its occlusions are found among every mask.
    With `object_ids`, only those."""
    from aomma.stages.labels import SAME_DEPTH_M

    if not (run_dir / "boxes.json").exists():
        raise SystemExit(f"{run_dir}: no box layout yet; run `aomma boxes {run_dir}` first")
    small = {o["id"]: InventoryObject(**o) for o in json.loads((run_dir / "small_survey.json").read_text())["objects"]}
    boxes = {b["proxy"]["id"]: b for b in json.loads((run_dir / "boxes.json").read_text())["boxes"] if b["kind"] == "small"}
    # The items to model, and the thin ones kept as their boxes: the depth shows no more of a thin item's shape.
    chosen = [oid for oid, b in boxes.items() if oid in small and (not object_ids or oid in object_ids)
              and min(b["proxy"]["size"]) >= SAME_DEPTH_M]
    thin = sorted(oid for oid, b in boxes.items() if oid in small and (not object_ids or oid in object_ids)
                  and min(b["proxy"]["size"]) < SAME_DEPTH_M)
    print(f"small items to model: {len(chosen)}" + (f"; thinner than {SAME_DEPTH_M * 100:.0f} cm, kept as boxes: {', '.join(thin)}" if thin else ""), flush=True)
    # A thin item joins the scene as its box; it was left out altogether before (a tray, say).
    kept = chosen + thin
    if not kept:
        return
    # Each item joins the inventory, the proxies and the layout once, so the command can be run again.
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    known = {o.id for o in inventory.objects}
    inventory.objects += [small[oid] for oid in kept if oid not in known]
    (run_dir / "inventory.json").write_text(inventory.model_dump_json(indent=2))
    proxies = json.loads((run_dir / "proxies.json").read_text())
    have = {p["id"] for p in proxies}
    proxies += [boxes[oid]["proxy"] for oid in kept if oid not in have]
    (run_dir / "proxies.json").write_text(json.dumps(proxies, indent=2))
    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    placed = {o.name for o in scene.objects}
    for oid in kept:
        if oid in placed:
            continue
        proxy = Proxy(**boxes[oid]["proxy"])
        write_proxy_box(run_dir / "assets" / f"{oid}.usda", proxy.size, proxy.color)
        scene.objects.append(Placement(name=oid, asset=f"./assets/{oid}.usda", translate=proxy.translate,
                                       rotate_xyz_deg=(0.0, 0.0, proxy.yaw_deg)))
    (run_dir / "layout.json").write_text(scene.model_dump_json(indent=2))
    # What stands in front of each item, among every mask in the run, for the model step to read (occlusion.json).
    masks = {o.id: np.asarray(Image.open(run_dir / "masks" / f"{o.id}.png").convert("L")) > 127
             for o in inventory.objects if (run_dir / "masks" / f"{o.id}.png").exists()}
    found = find_occlusions(exclusive_masks(masks), load_points(run_dir), Inventory(objects=[o for o in inventory.objects if o.id in masks]))
    saved = json.loads((run_dir / "occlusion.json").read_text()) if (run_dir / "occlusion.json").exists() else {}
    saved |= {oid: found[oid].model_dump() for oid in chosen if oid in found}
    (run_dir / "occlusion.json").write_text(json.dumps(saved, indent=2))
    # With only thin items there is nothing to generate: the scene is rendered with their boxes.
    if not chosen:
        compose_and_render(run_dir, scene)
        return
    assets(run_dir, chosen, config_path)
