"""Whether a stored baseline still stands for the code and models an arm is built with.

An attempt builds only its own arm and compares it with the block's baseline, built in an earlier round. That is fair
only if nothing a build or a score reads differs between the two except the change under test. The code goes on
changing meanwhile (the harness, rounds, the dashboard, docs), and that must not force a rebuild; a change to what
builds read must. So:

- What counts is defined by exclusion: everything under `BUILD_PATHS` counts unless it is on the short `TOOLING` list.
  A new or moved file counts until someone lists it, so a mistake costs a rebuild, never a confounded verdict.
- A block records its baselines' commits (from their rounds' own records) and the model servers' identities
  (`environment`); an arm's branch may not leave dev at a point where anything that counts has changed since.
- Models live outside git, on jai: the VLM is named by a fixed tag and its digest is recorded; ComfyUI's model and
  node files are recorded by name, a hash per folder (a file replaced under the same name would pass; it is not done).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

# What a build or a score can read: the code, the settings, the workflows sent to ComfyUI, the locked packages.
BUILD_PATHS = ("src", "config", "workflows", "pyproject.toml", "uv.lock")
# What cannot change a build's or a score's output: running and recording rounds, the loop's own bookkeeping, the
# dashboard, the command line's dispatch, the protocol's numbers (changed only as measure changes, in the ledger) and
# the tunables registry (a mirror of constants in the code, which count where they are set). Prefixes end in "/".
TOOLING = (
    "src/aomma/ops/",
    "src/aomma/dashboard/",
    "src/aomma/loop/acceptance.py",
    "src/aomma/loop/audit.py",
    "src/aomma/loop/auditdraw.py",
    "src/aomma/loop/baseline.py",
    "src/aomma/loop/blocks.py",
    "src/aomma/loop/digest.py",
    "src/aomma/loop/flips.py",
    "src/aomma/loop/harness.py",
    "src/aomma/loop/loopledger.py",
    "src/aomma/loop/measures.py",
    "src/aomma/loop/proposals.py",
    "src/aomma/loop/tunables.py",
    "src/aomma/commands/loop.py",
    "src/aomma/commands/operate.py",  # rounds, stop, mirror, pull, jobs, dashboard: run and watch, never build
    "src/aomma/commands/bookkeeping.py",
    "src/aomma/cli.py",
    "src/aomma/provenance.py",
    "src/aomma/vlm/asker.py",
    "src/aomma/vlm/askreplay.py",
    "config/protocol.json",
    "config/tunables.json",
    "config/local.yaml",
)
# `src/aomma/loop/switches.py` is not tooling: it holds the switches' defaults, which change every build.


def build_relevant(path: str) -> bool:
    """Whether a repository path is one a build or a score can read."""
    if not any(path == p or path.startswith(p + "/") for p in BUILD_PATHS):
        return False
    return not any(path.startswith(t) if t.endswith("/") else path == t for t in TOOLING)


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout


def changed(before: str, after: str) -> list[str]:
    """The build-relevant paths that differ between two commits (a moved file counts at both of its paths)."""
    names = _git("diff", "--name-only", "--no-renames", before, after, "--", *BUILD_PATHS).split()
    return sorted(p for p in names if build_relevant(p))


def fork_point(commit: str, trunk: str = "dev") -> str:
    """Where a branch left `trunk`: the commit its own changes start from."""
    return _git("merge-base", commit, trunk).strip()


def commit_of(score_folder: Path) -> str:
    """The commit a baseline was built at: its round's pinned commit (`round.json`), the score folder's parent."""
    state = json.loads((Path(score_folder).parent / "round.json").read_text())
    if not state.get("code"):
        raise SystemExit(f"{score_folder}'s round ran the working tree, not a commit: it cannot be a baseline")
    return state["code"]["commit"]


def _get(url: str) -> object:
    with urllib.request.urlopen(url, timeout=20) as reply:
        return json.loads(reply.read())


def environment(config) -> dict:
    """The model servers' identities as builds see them now: the pipeline's VLM's digest, and per ComfyUI server and
    folder a hash of the file names it lists (some 1,300 names: kept out of the ledger whole). A server that does not
    answer is an error: nothing can be built without it either."""
    vlm = config.vlms[config.vlm]
    tags = _get(vlm.url.rstrip("/") + "/api/tags")
    digests = {m["name"]: m["digest"] for m in tags.get("models", [])}
    if vlm.model not in digests:
        raise SystemExit(f"{vlm.url} does not list {vlm.model}")
    comfy: dict[str, dict[str, str]] = {}
    for url in sorted({u for urls in config.comfy.model_dump().values() for u in urls}):
        folders = _get(url.rstrip("/") + "/models")
        comfy[url] = {folder: hashlib.sha256("\n".join(sorted(_get(f"{url.rstrip('/')}/models/{folder}"))).encode())
                      .hexdigest()[:16] for folder in sorted(folders)}
    return {"vlm": {vlm.model: digests[vlm.model]}, "comfy": comfy}


def environment_differences(recorded: dict, now: dict) -> list[str]:
    """What differs between a block's recorded model servers and today's, as lines; empty when they match."""
    lines = []
    for model, digest in recorded.get("vlm", {}).items():
        if now.get("vlm", {}).get(model) != digest:
            lines.append(f"VLM {model}: {digest[:12]} at the baseline, {str(now.get('vlm', {}).get(model))[:12]} now")
    for url, folders in recorded.get("comfy", {}).items():
        for folder, digest in folders.items():
            if now.get("comfy", {}).get(url, {}).get(folder) != digest:
                lines.append(f"ComfyUI {url}: the files in {folder} differ")
    return lines
