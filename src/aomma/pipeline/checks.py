"""Checks of a built scene against what was measured: models that pass through each other, and the
whole scene's depth against the photo's depth map.

They change nothing in the scene; they write their findings (collisions.json, depth_check.json) for the stages that
decide on them and for review.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.layout import SceneLayout
from aomma.pipeline.runfiles import load_points, placed_models, usable_masks
from aomma.stages.inventory import Inventory
from aomma.stages.proxy import exclusive_masks


def collisions(run_dir: Path) -> list[dict]:
    """Find generated models that pass through each other; saves collisions.json."""
    from aomma.stages.collision import REPORT_SHARE, find_collisions

    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    found = find_collisions(placed_models(run_dir, scene, 40000))
    (run_dir / "collisions.json").write_text(json.dumps(found, indent=2))
    print(f"{len(found)} pairs of models pass through each other by {REPORT_SHARE:.0%} or more of the smaller one")
    for entry in found:
        a, b = entry["objects"]
        print(f"  {a} and {b}: {entry['litres']} litres shared, {entry['share_of_smaller']:.0%} of the smaller")
    print(f"-> {run_dir}/collisions.json")
    return found


def depth_check(run_dir: Path) -> dict:
    """Compare the whole scene, as placed, with the photo's depth map; saves depth_check.json and debug/depth_check.jpg."""
    from aomma.render.blender import render_depth
    from aomma.stages import depthcheck

    scene = SceneLayout.model_validate_json((run_dir / "layout.json").read_text())
    inventory = Inventory.model_validate_json((run_dir / "inventory.json").read_text())
    masks = exclusive_masks(usable_masks(run_dir, inventory)[0])
    render_depth(
        run_dir / "scene.usda", run_dir / "debug" / "depth.npy", scene.camera.width, scene.camera.height,
        objects=run_dir / "debug" / "depth_objects.npz",
    )
    rendered = np.load(run_dir / "debug" / "depth.npy")
    with np.load(run_dir / "debug" / "depth_objects.npz") as found:
        shown = {str(name): found["ids"] == index + 1 for index, name in enumerate(found["names"])}
    summary, rendered_small, measured_small = depthcheck.check_scene(
        rendered, -load_points(run_dir)[..., 2], masks, shown=shown
    )
    (run_dir / "depth_check.json").write_text(json.dumps(summary, indent=2))
    depthcheck.draw(Image.open(run_dir / "input.jpg"), rendered_small, measured_small).save(run_dir / "debug" / "depth_check.jpg", quality=88)

    def line(name: str, found: dict) -> str:
        covering = [
            f"{found[key]:.0%} {words}" for key, words in
            (("hidden_by_others", "under other models"),) if found.get(key, 0) >= 0.05
        ] + ([f"covers {found['over_others']:.1f} times its own size of other objects"] if found.get("over_others", 0) >= 0.1 else [])
        return (f"  {name:30s} distance {found['ratio']:5.2f} of the photo's: {found['agree']:4.0%} agrees, "
                f"{found['too_near']:4.0%} too near, {found['too_far']:4.0%} too far ({found['pixels']} cells)"
                + (f"; {', '.join(covering)}" if covering else ""))

    print(f"{summary['agree']:.0%} of the photo within {depthcheck.AGREE - 1:.0%} of the depth map")
    if summary["room"]:
        print(line("(room: no object there)", summary["room"]))
    for object_id, found in sorted(summary["objects"].items(), key=lambda item: item[1]["agree"]):
        print(line(object_id, found))
    print(f"-> {run_dir}/depth_check.json, debug/depth_check.jpg")
    return summary
