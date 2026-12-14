"""Where every run folder's files came from: the photo or scan it started from, what made each file, and
the code each command ran with.

A run is often carried on with later code, and rounds copy runs between machines and arms, so a result can only be
trusted when its folder says how it was made. `note_source` starts a run's manifest (run.json), `note_made` says what
made a file from what (provenance.json), and `note_code` adds the commit, any uncommitted patch and the switches to
code.jsonl each time a command changes the run.
"""

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from aomma.config import CODE_ROOT

# Commands that change a run folder; each time one runs, the code it ran is added to the folder's code.jsonl.
CHANGES_RUN = ("staged", "shell", "large", "layout", "asset", "assets", "pose", "ceiling", "square-up",
                "collisions", "depth-check", "split")


def new_run(photo: Path) -> Path:
    """Make the folder for a new run on `photo`, holding so far only a note of the photo; `aomma staged` takes it from there."""
    if not photo.is_file():
        raise SystemExit(f"{photo} is neither a photo nor a run folder")
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}-{photo.stem}"
    run_dir.mkdir(parents=True)
    note_source(run_dir, photo)
    return run_dir


def note_source(run_dir: Path, photo: Path, **fields) -> None:
    """Start `run_dir`'s manifest: the photo it is made from, or for a per-venue run the capture's folder (relative to the project when it lies inside, so a moved
    checkout still finds it), any `fields` (a capture run's scan, shot and condition), and the code it was started with."""
    photo = photo.resolve()
    if photo.is_relative_to(Path.cwd()):
        photo = photo.relative_to(Path.cwd())
    (run_dir / "run.json").write_text(json.dumps({"source": str(photo), **fields, **code_version(run_dir)}))


def note_made(run_dir: Path, file: str, made_by: str, **details) -> None:
    """Say in `run_dir`'s provenance.json what made `file` (e.g. "lidar_aligned(moge)"), from which inputs, and how."""
    path = run_dir / "provenance.json"
    made = json.loads(path.read_text()) if path.exists() else {}
    made[file] = {"made_by": made_by, **details}
    path.write_text(json.dumps(made, indent=2))


def note_code(run_dir: Path, command: str) -> None:
    """Add which code `command` runs on `run_dir` with to its code.jsonl, since a run is often carried on with later code."""
    from aomma.loop import switches

    entry = {"at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "command": command, **code_version(run_dir),
             "switches": switches.current(), "applied": list(switches.APPLIED)}
    with open(run_dir / "code.jsonl", "a") as log:
        log.write(json.dumps(entry) + "\n")


def code_version(run_dir: Path) -> dict:
    """The commit checked out and, with uncommitted changes, a hash of them, whose patch is kept in `run_dir/code/`.

    Asked of the checkout this code was loaded from, which for a round is the round's own (rounds.py).
    Untracked files are not in the patch. Without git, both are None.
    """
    git = ["git", "-C", str(CODE_ROOT)]
    try:
        commit = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        patch = subprocess.run([*git, "diff", "HEAD"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "diff": None}
    if not patch:
        return {"commit": commit, "diff": None}
    digest = hashlib.sha256(patch).hexdigest()[:16]
    kept = run_dir / "code" / f"{digest}.patch"
    if not kept.exists():
        kept.parent.mkdir(exist_ok=True)
        kept.write_bytes(patch)
    return {"commit": commit, "diff": digest}


def run_source(run_dir: Path) -> Path:
    """The photo `run_dir` is made from."""
    return Path(json.loads((run_dir / "run.json").read_text())["source"])
