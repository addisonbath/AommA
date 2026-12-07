"""The switches a change is tried behind, what each run was built with, and the check that a run's arm is what it says.

A switch is a module-level flag (`labels.WALL_GROW_NEAR`) that `lab/with.py` sets in its own process only. A round
pins its code (rounds.py), but not its switches: a step run without `lab/with.py`, or runs taken from another arm,
quietly build with other settings, and the result reads as the change's. Twice on 3 December: a relook ran plainly
after the with-arm's labels, labelled every pixel again with the switch off, and left both arms identical; and an
offline test on another arm's runs predicted a gain the milestone round did not find.

So every command that changes a run records the switches as they stood (`code.jsonl`, `cli.note_code`), and
`aomma switches-check` works out what each run was last built with, switch by switch, from the last command that
reads it, and compares that with what its arm should be: today's defaults, with the named changes on.
"""

import importlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from aomma.config import CODE_ROOT

# Commands that rebuild what each group of switches changes.
_SHELL = ("shell", "large", "staged", "run")
_LABELS = ("labels", "relook", "staged", "run")


@dataclass(frozen=True)
class Switch:
    module: str  # importable, e.g. "aomma.labels"
    attr: str
    read_by: tuple[str, ...]

    @property
    def name(self) -> str:
        return f"{self.module.removeprefix('aomma.')}.{self.attr}"

    @property
    def source(self) -> str:
        return "src/" + self.module.replace(".", "/") + ".py"


SWITCHES = {s.name: s for s in [
    Switch("aomma.cli", "OPENINGS_DONT_PUSH_WALLS", _SHELL),
    Switch("aomma.cli", "SCALE_FROM_HEIGHTS", _SHELL),
    Switch("aomma.stages.world", "FLOOR_ON_ITS_PLANE", _SHELL),
    Switch("aomma.stages.world", "NO_FLOOR_OUT_OF_VIEW", _SHELL),
    Switch("aomma.stages.wallconfirm", "WALL_CONFIRM", _SHELL),
    Switch("aomma.stages.wallconfirm", "SPLIT_BY_DEPTH_WALL", _SHELL),
    Switch("aomma.stages.shell", "WHOLE_BUILT_INS", _SHELL),
    Switch("aomma.stages.room", "ONE_SURFACE_NOT_THROUGH", _SHELL),
    Switch("aomma.labels", "OPENINGS_DONT_GROW", _LABELS),
    Switch("aomma.labels", "ON_BUILT_WALLS", _LABELS),
    Switch("aomma.labels", "WALL_GROW_PLANAR", _LABELS),
    Switch("aomma.labels", "BUILTIN_GROW_BOX", _LABELS),
    Switch("aomma.labels", "REJECTED_NOT_WALL", _LABELS),
    Switch("aomma.labels", "WALL_GROW_NEAR", _LABELS),
]}

# The names a round's arm is given by (`lab/with.py <names> ...`, `aomma switches-check --expect <names>`).
CHANGES = {
    "wall_confirm": {"stages.wallconfirm.WALL_CONFIRM": True},
    "no_wall_confirm": {"stages.wallconfirm.WALL_CONFIRM": False},
    "split_pieces": {"stages.wallconfirm.SPLIT_BY_DEPTH_WALL": True},
    "openings_dont_push": {"cli.OPENINGS_DONT_PUSH_WALLS": True},
    "openings_push": {"cli.OPENINGS_DONT_PUSH_WALLS": False},
    "no_height_scale": {"cli.SCALE_FROM_HEIGHTS": False},
    "floor_on_plane": {"stages.world.FLOOR_ON_ITS_PLANE": True},
    "no_floor_out_of_view": {"stages.world.NO_FLOOR_OUT_OF_VIEW": True},
    "openings_dont_grow": {"labels.OPENINGS_DONT_GROW": True},
    "on_built_walls": {"labels.ON_BUILT_WALLS": True},
    "wall_grow_planar": {"labels.WALL_GROW_PLANAR": True},
    "builtin_grow_box": {"labels.BUILTIN_GROW_BOX": True},
    "rejected_not_wall": {"labels.REJECTED_NOT_WALL": True},
    "wall_grow_near": {"labels.WALL_GROW_NEAR": True},
    # lab/without.py's flags (its other names patch functions and are only recorded, in `applied`).
    "one_surface": {"stages.room.ONE_SURFACE_NOT_THROUGH": False},
    "whole_built_ins": {"stages.shell.WHOLE_BUILT_INS": False},
}

# What lab/with.py and lab/without.py applied in this process, recorded beside the switches.
APPLIED: list[str] = []


def current() -> dict[str, bool]:
    """Every switch as it stands in this process."""
    return {name: bool(getattr(importlib.import_module(s.module), s.attr)) for name, s in SWITCHES.items()}


def turn(names: list[str], prefix: str = "with") -> None:
    """Set the switches `names` stand for in this process (lab/with.py)."""
    for name in names:
        if name not in CHANGES:
            raise SystemExit(f"unknown change {name!r}; one of {', '.join(CHANGES)}")
    for name in names:
        for qualified, value in CHANGES[name].items():
            s = SWITCHES[qualified]
            setattr(importlib.import_module(s.module), s.attr, value)
        APPLIED.append(f"{prefix}:{name}")


def expected(names: list[str]) -> dict[str, bool]:
    """An arm's switches: today's defaults (this process, so call it without lab/with.py), with `names` on."""
    want = current()
    for name in names:
        if name not in CHANGES:
            raise SystemExit(f"unknown change {name!r}; one of {', '.join(CHANGES)}")
        want.update(CHANGES[name])
    return want


_default_cache: dict[tuple[str, str], dict[str, bool] | None] = {}


def _defaults_at(commit: str, source: str, code_root: Path) -> dict[str, bool] | None:
    """The flags `source` set at `commit` (for entries written before switches were recorded)."""
    key = (commit, source)
    if key not in _default_cache:
        shown = subprocess.run(["git", "-C", str(code_root), "show", f"{commit}:{source}"], capture_output=True, text=True)
        _default_cache[key] = None if shown.returncode else {
            m[1]: m[2] == "True" for m in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*=\s*(True|False)\s*$", shown.stdout, re.M)}
    return _default_cache[key]


def _from_patch(run_dir: Path, digest: str | None, source: str, attr: str) -> bool | None:
    """An uncommitted change to the flag, from the patch the entry kept (`cli.code_version`)."""
    if not digest or not (patch := run_dir / "code" / f"{digest}.patch").exists():
        return None
    in_file = False
    for line in patch.read_text(errors="replace").splitlines():
        if line.startswith("+++ "):
            in_file = line.endswith(source)
        elif in_file and (m := re.fullmatch(rf"\+{attr}\s*=\s*(True|False)\s*", line)):
            return m[1] == "True"
    return None


def built_with(run_dir: Path, code_root: Path = CODE_ROOT) -> dict[str, tuple[bool | None, str]]:
    """Each switch's value in what `run_dir` holds now, from the last command that reads it, and how it is known:
    "recorded", "default at <commit>" for entries from before switches were recorded, "never built" when no command
    that reads it ran on this run (it does not matter to it), or "unknown"."""
    log = run_dir / "code.jsonl"
    entries = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    found: dict[str, tuple[bool | None, str]] = {}
    for name, s in SWITCHES.items():
        last = next((e for e in reversed(entries) if e.get("command") in s.read_by), None)
        if last is None:
            found[name] = (None, "never built")
        elif "switches" in last and name in last["switches"]:
            found[name] = (last["switches"][name], "recorded")
        elif last.get("commit") and (defaults := _defaults_at(last["commit"], s.source, code_root)) is not None \
                and s.attr in defaults:
            patched = _from_patch(run_dir, last.get("diff"), s.source, s.attr)
            found[name] = (defaults[s.attr] if patched is None else patched, f"default at {last['commit']}")
        elif last.get("commit"):
            found[name] = (False, f"not yet in the code at {last['commit']}")  # added since: the change was absent
        else:
            found[name] = (None, "unknown")
    return found


def check(runs: list[Path], names: list[str], code_root: Path = CODE_ROOT) -> list[str]:
    """Every way `runs` differ from an arm with `names` on, one line each; none when they all match."""
    want = expected(names)
    changed = {qualified for name in names for qualified in CHANGES[name]}
    problems = []
    for run_dir in runs:
        for name, (value, how) in built_with(run_dir, code_root).items():
            if how == "never built":
                continue
            if name in changed and how != "recorded":
                # A default read off the commit can't show what lab/with.py set in its process.
                problems.append(f"{run_dir.name}: {name} can't be told ({how}, from before switches were recorded)")
            elif value is None:
                problems.append(f"{run_dir.name}: {name} unknown (no commit recorded)")
            elif value != want[name]:
                problems.append(f"{run_dir.name}: {name} is {value} ({how}), the arm wants {want[name]}")
    return problems
