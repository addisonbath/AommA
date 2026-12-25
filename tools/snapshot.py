"""Keep a run's result for the project website: each stage's pictures (the photo first), the result and the 3D scene.

Runs are git-ignored and get rebuilt, so a result worth showing is copied into
docs/showcase/<slug>/ and listed in docs/showcase/index.json, which the page at
docs/results.html reads, under the chapter whose pipeline made the run. The
stages and their captions are the dashboard's, so a room on the site walks
through the pipeline as the dashboard's run page does. Each entry records the
commit that made it, so a picture on the site can always be traced back to its
code. Snapshotting the same slug again replaces it.

A per-venue run (chapter 2's pipeline, built from a whole walk) has no photo to follow, so it is kept as two
pictures of what it built, the fused cells in their instances' colours seen from one side and the plan from above
(both drawn by the dashboard's venue page code), its twin as a GLB, and its counts. Chapter 2's part of the Results
page places such runs by slug.

Usage: uv run python tools/snapshot.py runs/<run> --chapter 1 --title "Kitchen" [--slug kitchen]
"""

import argparse
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

from PIL import Image

from aomma.dashboard import venue
from aomma.dashboard.dashboard import _STAGE_IMAGES, scene_glb

ROOT = Path(__file__).resolve().parents[1]
SHOWCASE = ROOT / "docs" / "showcase"
# Stage pictures are shrunk to this width at most: the page shows them at about half its 1100 px column.
MAX_WIDTH = 1600


def commit() -> str:
    """The short hash of HEAD, marked dirty when the working tree has uncommitted changes to tracked files."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return f"{head}-dirty" if dirty else head


def save_jpeg(source: Path, target: Path) -> str:
    image = Image.open(source).convert("RGB")
    if image.width > MAX_WIDTH:
        image = image.resize((MAX_WIDTH, round(image.height * MAX_WIDTH / image.width)), Image.LANCZOS)
    image.save(target, quality=85)
    return target.name


def stages(run: Path, out: Path) -> list[dict]:
    """The dashboard's stages for this run, each picture copied into `out`; a stage the run has no picture for is left out."""
    staged = (run / "shell.json").exists()
    shown = []
    for number, (title, caption, files) in enumerate(_STAGE_IMAGES):
        if str(files).startswith(("debug/large_", "debug/small_")) and not staged:
            continue
        choices = [[files]] if isinstance(files, str) else files
        pictures = []
        for side, choice in enumerate(choices):
            found = next((run / f for f in choice if (run / f).exists()), None)
            if found:
                pictures.append(save_jpeg(found, out / f"stage{number:02d}-{side}.jpg"))
        if pictures:
            shown.append({"title": title, "caption": caption, "pictures": pictures})
    return shown


def venue_entry(run: Path, out: Path) -> dict:
    """A per-venue run's pictures, twin and counts, written into `out`; the entry's fields beyond the common ones."""
    venue.draw_oblique(run).save(out / "instances.jpg", quality=85)
    venue.draw_plan(run).save(out / "plan.png")
    shutil.copyfile(scene_glb(run, "twin"), out / "scene.glb")
    detail = venue.venue_detail(run)
    return {"kind": "venue", "built": run.name[:8], "built_commit": detail["commit"],
            "counts": {"frames": len(detail["frames"]), "cells": detail["fused"]["cells"],
                       "instances": detail["instances"]["count"], "boxed": detail["twin"]["boxed"],
                       "left_out": sum(detail["twin"]["left_out"].values())},
            "pictures": {"instances": "instances.jpg", "plan": "plan.png"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--chapter", type=int, choices=(1, 2), required=True,
                        help="the chapter whose pipeline made the run; the site's Results tab groups venues by it")
    parser.add_argument("--slug", help="folder name on the site; the run's image name by default")
    args = parser.parse_args()

    run = args.run.resolve()
    is_venue = venue.is_venue_run(run)
    needed = (run / "twin.json", run / "twin.usda") if is_venue else (
        run / "input.jpg", run / "scene.usda", run / "debug" / "compare.jpg")
    for path in needed:
        if not path.exists():
            raise SystemExit(f"{path} is missing: snapshot a finished run")

    slug = args.slug or run.name.split("-", 2)[-1].lower()
    out = SHOWCASE / slug
    # Replaced whole, so no picture from an earlier snapshot of this room is left behind.
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    entry = {"slug": slug, "chapter": args.chapter, "title": args.title, "date": date.today().isoformat(),
             "commit": commit(), "run": run.name}
    if is_venue:
        entry |= venue_entry(run, out)
    else:
        # The dashboard's export, so the site shows exactly what its 3D view does.
        glb = scene_glb(run)
        entry["stages"] = stages(run, out)
        save_jpeg(run / "debug" / "compare.jpg", out / "result.jpg")
        shutil.copyfile(glb, out / "scene.glb")

    index_path = SHOWCASE / "index.json"
    entries = json.loads(index_path.read_text()) if index_path.exists() else []
    entries = [e for e in entries if e["slug"] != slug] + [entry]
    index_path.write_text(json.dumps(entries, indent=2) + "\n")
    print(f"Wrote {out.relative_to(ROOT)} ({entry['commit']}, {'a venue' if is_venue else len(entry['stages'])})")


if __name__ == "__main__":
    main()
