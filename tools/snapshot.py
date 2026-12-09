"""Keep a run's result for the project website: each stage's pictures (the photo first), the result and the 3D scene.

Runs are git-ignored and get rebuilt, so a result worth showing is copied into
docs/showcase/<slug>/ and listed in docs/showcase/index.json, which the page at
docs/results.html reads, under the chapter whose pipeline made the run. The
stages and their captions are the dashboard's, so a room on the site walks
through the pipeline as the dashboard's run page does. Each entry records the
commit that made it, so a picture on the site can always be traced back to its
code. Snapshotting the same slug again replaces it.

Usage: uv run python tools/snapshot.py runs/<run> --chapter 1 --title "Kitchen" [--slug kitchen]
"""

import argparse
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

from PIL import Image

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--chapter", type=int, choices=(1, 2), required=True,
                        help="the chapter whose pipeline made the run; the site's Results tab groups venues by it")
    parser.add_argument("--slug", help="folder name on the site; the run's image name by default")
    args = parser.parse_args()

    run = args.run.resolve()
    for path in (run / "input.jpg", run / "scene.usda", run / "debug" / "compare.jpg"):
        if not path.exists():
            raise SystemExit(f"{path} is missing: snapshot a finished run")
    # The dashboard's export, so the site shows exactly what its 3D view does.
    glb = scene_glb(run)

    slug = args.slug or run.name.split("-", 2)[-1].lower()
    out = SHOWCASE / slug
    # Replaced whole, so no picture from an earlier snapshot of this room is left behind.
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shown = stages(run, out)
    save_jpeg(run / "debug" / "compare.jpg", out / "result.jpg")
    shutil.copyfile(glb, out / "scene.glb")

    index_path = SHOWCASE / "index.json"
    entries = json.loads(index_path.read_text()) if index_path.exists() else []
    entry = {"slug": slug, "chapter": args.chapter, "title": args.title, "date": date.today().isoformat(),
             "commit": commit(), "run": run.name, "stages": shown}
    entries = [e for e in entries if e["slug"] != slug] + [entry]
    index_path.write_text(json.dumps(entries, indent=2) + "\n")
    print(f"Wrote {out.relative_to(ROOT)} ({entry['commit']}, {len(shown)} stages)")


if __name__ == "__main__":
    main()
