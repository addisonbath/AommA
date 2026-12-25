"""A round: commands run one after another, unwatched, each on the runs an earlier one made.

An experiment over several runs (import the shots, build them, copy them
under another condition, score, review, score again) used to be a shell
script in lab/. Its plan lived only in the script, so neither the queue nor
the dashboard knew what was still to come, and runs passed from step to step
as printed text, where one stray line became a run.

A round is written as a plan (TOML, see lab/*.toml) and run from a folder of
its own in lab/, where `round.json` holds the plan and how every step stands.
The dashboard shows it from the start. Runs pass between steps as data: a step
that makes runs gives those its output names that are run folders, and
nothing else. A round that stops can be taken up again where it stopped.

A round runs the code it was started on, not whatever the working tree holds
by the time a step comes up: it is pinned to the commit checked out when it
was prepared, and every step runs that commit's package, settings, workflows
and lab scripts from a checkout of its own (`cache/code/<commit>`), in the
project's folder, so runs, refs and scans are the project's. The code must be
committed first (`--working-tree` runs the working tree instead, as rounds
did before). The installed packages are the project's .venv either way.

A plan:

    title = "What the round is for"
    folder = "capture-0b"          # lab/<date>-capture-0b
    then = "What to ask once it ends; {out} is the round's folder"

    [vars]                         # used in commands as {scan}
    scan = "scans/Scan-..."

    [[step]]
    id = "photo-a"
    title = "Import photo A"
    command = "aomma import-capture {scan}"
    makes_runs = true              # its runs are the run folders it prints
    required = true                # the round stops if it fails

    [[step]]
    id = "build-a"
    title = "Build photo A"
    each = ["photo-a"]             # once for each run of these steps, as {run}; these are its runs too
    command = "aomma large {run} --foreground"
    log = "{run}/stage2.log"       # default: the round's logs/ folder

A word `{runs:<id>}` in a command stands for every run of that step.

A round asks jai's VLM, and takes its turn to (`remote.take_vlm_turn`), unless its plan says why it asks nothing:

    no_vlm_why = "fuses and segments only; Mask2Former runs locally"

One round asks at a time, wherever it runs: qwen4 answers differently with a second request in flight (`vlm.asker`),
and this Mac's job queue keeps only its own asks in single file, not a round's on jai. The default is to take the turn,
so a plan that leaves the key out waits rather than asking beside another.

A round has a priority (`priority.json` in its folder, 0 unless set; the dashboard or `--priority` sets it). A round
waiting for a machine (`--on`) that outranks the round running there asks it to make way: that round pauses before
its next command, so the one running finishes first and nothing is run twice, and carries on once the other has ended
(remote.py asks; `_hold` here waits).
"""

import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

from aomma.config import CODE_ROOT
from aomma.ops import background
from aomma.vlm import asker

STATE = "round.json"
# A round's priority (higher goes first), set while it waits or runs; kept apart from round.json, which a round on
# another machine copies back over this one's.
PRIORITY = "priority.json"
# Where higher rounds ask a round to make way, a file each named after the asking round's folder, renewed while it
# waits; and the mark a round leaves while it is paused, which remote.py looks for on the other machine.
YIELD, PAUSED = "yield", "paused"
# An ask its round has not renewed for this long, and whose round is not running, is let go: its round died waiting,
# or is still copying its inputs (renewed once more just before it starts).
YIELD_STALE_S = 30 * 60
_HOLD_POLL_S = 15
# The marks of a round holding the VLM's turn, and of one waiting for it (holding the time it began to wait, so rounds
# of one priority go in the order they came); `remote.under_way` reads them.
VLM_TURN, VLM_WAITING = "vlm_turn", "vlm_waiting"
# How often a queued round looks whether the round it waits for has finished: a minute against rounds of hours.
_AFTER_POLL_S = 60
# A step whose processes have used no CPU and printed nothing for this long is flagged as maybe stuck, not killed: a
# step blocked on a GPU job or a lock can be as quiet. The longest single job in runs/timings.jsonl on either machine
# is a 3D model at 2388 s (40 min), so an hour is past any real wait; a depth render whose Blender macOS never let
# start sat for 3 h 20 min unnoticed before this.
QUIET_S = 60 * 60
# How often a running step's processes are looked at.
_QUIET_POLL_S = 60
# Waiting, running (live), finished either way, or skipped because an earlier step gave it no runs.
_PHASES = ("waiting", "live", "done", "failed", "skipped")
_WORD = re.compile(r"\{([a-z_]+(?::[\w-]+)?)\}")
# What a round's commands run on: the package, its settings and workflows, the lab's scripts, and what they need installed.
CODE_PATHS = ("src", "config", "workflows", "lab/*.py", "pyproject.toml", "uv.lock")
# Where each pinned commit is checked out, under the code's own folder (cache/ is not tracked).
CHECKOUTS = Path("cache") / "code"
# Scans held out from development, and the ways a plan may use one (see that file).
HELD_OUT = Path("lab") / "held_out.toml"
HELD_OUT_USES = ("references", "confirm")
# The commands a "references" plan may run on a held-out scan: they check the capture or build its references.
_REFERENCE_COMMANDS = ("scan-check", "pose-check", "ref-shell", "ref-large", "ref-items", "ref-small", "ref-views",
                       "ref-views-sheets")


def held_out_scans(code_root: Path = CODE_ROOT) -> dict[str, str]:
    """Each held-out scan's folder name, with the short name its runs carry (Scan-DiningScan-17... -> DiningScan)."""
    path = code_root / HELD_OUT
    if not path.exists():
        return {}
    return {scan["name"]: scan["name"].split("-")[1] for scan in tomllib.loads(path.read_text()).get("scan", [])}


def _check_held_out(plan: dict, where: Path, code_root: Path) -> None:
    """Refuse a plan that names a held-out scan, or a run made from it, without saying how it uses it."""
    def names(text: str) -> list[str]:
        return [name for name, short in held_out_scans(code_root).items() if name in text or short in text]

    touched = names(json.dumps(plan))
    if not touched:
        return
    use = plan.get("held_out")
    if use not in HELD_OUT_USES or not plan.get("held_out_why"):
        raise SystemExit(
            f"{where} names the held-out scan {', '.join(touched)} ({HELD_OUT}); say how it is used with "
            f"held_out = \"references\" or \"confirm\" and held_out_why = \"...\""
        )
    if use == "references":
        for step in plan["step"]:
            words = shlex.split(step["command"])
            if names(step["command"]) and not (words[:1] == ["aomma"] and words[1:2] and words[1] in _REFERENCE_COMMANDS):
                raise SystemExit(f"{where}: step {step['id']!r} runs more than a capture check or a reference on "
                                 f"{', '.join(touched)}; a \"references\" plan runs only {', '.join(_REFERENCE_COMMANDS)}")


def _git(code_root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(code_root), *arguments], capture_output=True, text=True, check=True).stdout


def pin(code_root: Path = CODE_ROOT) -> str:
    """The commit a new round runs: the code's HEAD, refused while the code has changes not committed."""
    changed = _git(code_root, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS).splitlines()
    if changed:
        raise SystemExit(
            "a round runs committed code; commit these first, or run the working tree with --working-tree:\n  "
            + "\n  ".join(changed)
        )
    return _git(code_root, "rev-parse", "HEAD").strip()


def checkout(commit: str, code_root: Path = CODE_ROOT) -> Path:
    """A checkout of `commit` for rounds to run from, made the first time it is asked for and shared after."""
    folder = code_root / CHECKOUTS / commit[:12]
    if not (folder / ".git").exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        added = subprocess.run(["git", "-C", str(code_root), "worktree", "add", "--detach", str(folder), commit],
                               capture_output=True, text=True)
        # Another round may have made it meanwhile.
        if added.returncode and not (folder / ".git").exists():
            raise SystemExit(f"could not check out {commit[:12]} into {folder}: {added.stderr.strip()}")
    return folder


def load_plan(path: Path, code_root: Path = CODE_ROOT) -> dict:
    """Read a plan and check it through: every step's id, what it runs on, every word in its commands, held-out scans."""
    plan = tomllib.loads(path.read_text())
    steps = plan.get("step", [])
    if not steps:
        raise SystemExit(f"{path}: a plan needs at least one [[step]]")
    known = {"out", "date", *plan.get("vars", {})}
    seen: set[str] = set()
    for step in steps:
        where = f"{path}: step {step.get('id', '?')!r}"
        if not step.get("id") or not step.get("command"):
            raise SystemExit(f"{where} needs an id and a command")
        if step["id"] in seen:
            raise SystemExit(f"{where} is listed twice")
        for earlier in step.get("each", []):
            if earlier not in seen:
                raise SystemExit(f"{where} runs on {earlier!r}, which is not an earlier step")
        for token in shlex.split(step["command"]):
            if "{runs:" in token and not _WORD.fullmatch(token):
                raise SystemExit(f"{where}: {{runs:...}} must stand alone as a word, in {token!r}")
        for text in (step["command"], step.get("log", "")):
            for word in _WORD.findall(text):
                name, _, of = word.partition(":")
                if name == "runs" and of in seen:
                    continue
                if name == "run" and step.get("each"):
                    continue
                if name not in known or of:
                    raise SystemExit(f"{where}: {{{word}}} names nothing it can use")
        seen.add(step["id"])
    _check_held_out(plan, path, code_root)
    _check_scored(plan, path)
    _check_switches(plan, path)
    return plan


_BUILDS_SCENE = re.compile(r"\baomma (boxes|judge-boxes|judge-models)\b")


def _check_scored(plan: dict, where: Path) -> None:
    """A round that builds or judges a scene also scores it end to end (`aomma score`), so that a gain at one gate
    that costs the whole scene shows; or says why not (`no_score_why`)."""
    commands = [step["command"] for step in plan["step"]]
    if any(_BUILDS_SCENE.search(c) for c in commands) and not any("aomma score" in c for c in commands) \
            and not plan.get("no_score_why"):
        raise SystemExit(f"{where}: builds or judges boxes or models but never scores them: add an `aomma score` step "
                         f"(--scene boxes for a box layout), or no_score_why = \"...\"")


# A step that rebuilds what a switch changes (`switches.SWITCHES`), run plainly or through lab/with.py or lab/without.py.
_REBUILDS = re.compile(r"(?:\baomma|lab/with(?:out)?\.py \S+) (shell|large|staged|labels|relook|run)\b")
_JUDGES = re.compile(r"\baomma (judge-[\w-]+|score|e2e-score|boxes)\b")
_SWITCHES_CHECK = re.compile(r"\baomma switches-check\b")


def _check_switches(plan: dict, where: Path) -> None:
    """Runs are judged only after a required `aomma switches-check` on them, later than every step that rebuilt them:
    a round pins its code but not its switches, and a plain step in a with-arm quietly builds the without-arm (3 Dec,
    twice). Or the plan says why not (`no_switches_check_why`)."""
    if plan.get("no_switches_check_why"):
        return
    checked: set[str] = set()
    for step in plan["step"]:
        command = step["command"]
        runs = set(re.findall(r"\{runs:([^}]+)\}", command)) | set(step.get("each", []))
        if _SWITCHES_CHECK.search(command):
            if not step.get("required"):
                raise SystemExit(f"{where}: step {step['id']!r} checks switches but isn't required = true, so the judges "
                                 f"would run on a failed check")
            checked |= runs
        elif _REBUILDS.search(command):
            checked -= runs
        elif _JUDGES.search(command) and (unchecked := runs - checked):
            raise SystemExit(f"{where}: step {step['id']!r} judges {', '.join(sorted(unchecked))} with no switches check "
                             f"since they were last rebuilt: add a required `aomma switches-check [--expect <changes>] "
                             f"{{runs:...}}` step, or no_switches_check_why = \"...\"")


def prepare(plan_path: Path, root: Path = Path("lab"), pinned: bool = True, code_root: Path = CODE_ROOT,
            commit: str | None = None, after: Path | None = None) -> Path:
    """Make a round's folder for a plan, with every step waiting; returns the folder.

    Pinned, the round runs the commit checked out now, from its own checkout; otherwise the working tree. With
    `commit`, it runs that commit instead (the loop's attempts run a proposal's branch, never the working tree).
    With `after`, another round's folder: it waits for that round to finish cleanly before its first step (`_after`).
    """
    if after is not None and not (after / STATE).is_file():
        raise SystemExit(f"{after} is not a round's folder")
    plan = load_plan(plan_path, code_root)
    if plan.get("held_out") == "confirm" and not pinned:
        raise SystemExit(f"{plan_path} confirms on a held-out scan, which needs committed code: run it without --working-tree")
    code = None
    if pinned:
        commit = commit or pin(code_root)
        code = {"commit": commit, "checkout": str(checkout(commit, code_root))}
    folder = root / f"{datetime.now():%Y%m%d}-{plan.get('folder', plan_path.stem)}"
    if (folder / STATE).exists():
        folder = root / f"{datetime.now():%Y%m%d-%H%M%S}-{plan.get('folder', plan_path.stem)}"
    folder.mkdir(parents=True)
    state = {
        "title": plan.get("title", plan_path.stem),
        "plan_file": str(plan_path),
        "plan": plan,
        "folder": str(folder),
        # None: the working tree, as it stands when each step starts.
        "code": code,
        "held_out": plan.get("held_out"),
        "after": str(after) if after else None,
        "steps": [_new_step(step) for step in plan["step"]],
    }
    _save(folder, state)
    return folder


def asks_vlm(plan: dict) -> bool:
    """Whether a round with `plan` asks the VLM: unless the plan says why not (`no_vlm_why`)."""
    return not plan.get("no_vlm_why")


def priority(folder: Path) -> int:
    """A round's priority: 0 unless set; higher rounds go first."""
    try:
        return int(json.loads((folder / PRIORITY).read_text())["priority"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def set_priority(folder: Path, value: int) -> None:
    scratch = folder / (PRIORITY + ".tmp")
    scratch.write_text(json.dumps({"priority": int(value), "set": time.time()}))
    scratch.replace(folder / PRIORITY)


def holding(folder: Path) -> list[str]:
    """The rounds this one is making way for, by folder name; an ask whose round has ended, or went stale without its
    round starting, is let go and its file removed."""
    asks = folder / YIELD
    held = []
    for ask in sorted(asks.glob("*")) if asks.is_dir() else []:
        try:
            asked = ask.stat().st_mtime
        except OSError:
            continue
        other = folder.parent / ask.name
        try:
            ended = json.loads((other / STATE).read_text()).get("finished")
        except (OSError, json.JSONDecodeError):
            ended = None
        # An end from before the ask was made is an earlier try's, the round being taken up again.
        if ended and ended >= asked:
            ask.unlink(missing_ok=True)
        elif background.alive(other / background.PID):
            held.append(ask.name)
        elif time.time() - asked > YIELD_STALE_S:
            ask.unlink(missing_ok=True)
        else:
            held.append(ask.name)
    return held


def _hold(folder: Path, state: dict) -> None:
    """Before a command starts: while a higher round has asked this one to make way, wait, shown as paused."""
    held = holding(folder)
    if not held:
        return
    since = time.time()
    (folder / PAUSED).write_text(str(since))
    try:
        while held:
            state["paused"] = {"for": held, "since": since}
            _save(folder, state)
            time.sleep(_HOLD_POLL_S)
            held = holding(folder)
    finally:
        (folder / PAUSED).unlink(missing_ok=True)
        state["paused"] = None
        _save(folder, state)


_WAITING_FOR_AGENT = "an agent session on jai's Ollama"


def _hold_ollama(folder: Path, state: dict):
    """The one-asker lock held shared for the whole round (`asker`), waiting while an agent session holds it, shown
    as paused for it. Without the PAUSED file: this round has run nothing yet, so a higher round need not wait."""
    since = time.time()

    def waiting() -> None:
        state["paused"] = {"for": [_WAITING_FOR_AGENT], "since": since}
        _save(folder, state)

    held = asker.hold(False, waiting=waiting, poll_s=_HOLD_POLL_S)
    if state.get("paused"):
        state["paused"] = None
        _save(folder, state)
    return held


def show_waiting(folder: Path, why: str) -> None:
    """Show a round that has not started as paused for `why` (the VLM's turn); `run` clears it when it starts."""
    state = json.loads((folder / STATE).read_text())
    since = (state.get("paused") or {}).get("since") or time.time()
    state["paused"] = {"for": [why], "since": since}
    _save(folder, state)


def _after(folder: Path, state: dict) -> None:
    """Before any step: wait, shown as paused, while the round named by `after` has not finished; refuse to start if
    it stopped instead of ending done, since this round was queued on what that one makes. Queued rounds are how two
    building rounds on this Mac go one after the other, without a person to start the second."""
    if not state.get("after"):
        return
    other = Path(state["after"])
    since = time.time()
    while True:
        try:
            theirs = json.loads((other / STATE).read_text())
        except (OSError, json.JSONDecodeError):
            theirs = {}
        alive = background.alive(other / background.PID)
        if not alive and theirs.get("finished"):
            break
        # Stopped by hand (`aomma stop`), it ends without writing its end: it will never finish, so this one does not
        # wait for it. One not yet started (its process not yet running) is still waited for.
        if not alive and theirs.get("started"):
            theirs = {**theirs, "outcome": theirs.get("outcome") or "stopped, its end not written"}
            break
        state["paused"] = {"for": [f"round {other.name} to finish"], "since": since}
        _save(folder, state)
        time.sleep(_AFTER_POLL_S)
    state["paused"] = None
    _save(folder, state)
    if not str(theirs.get("outcome", "")).startswith("done"):
        raise RuntimeError(f"queued after {other.name}, which ended {theirs.get('outcome')!r}, not done")


def _new_step(step: dict) -> dict:
    return {"id": step["id"], "title": step.get("title", step["id"]), "each": bool(step.get("each")), "runs": [], "items": []}


def run(folder: Path, retry_failed: bool = False) -> dict:
    """Run a round's steps in order, taking up any it had not finished; returns its state.

    A step that failed before is left failed unless `retry_failed`: running it again could
    overwrite runs that later steps have already worked on.
    """
    state = json.loads((folder / STATE).read_text())
    plan = state["plan"]
    # A round prepared before rounds were pinned has no "code" and runs the working tree, as it did.
    code = None
    if state.get("code"):
        code = Path(state["code"]["checkout"])
        if not (code / ".git").exists():  # cleared away since: checked out again
            code = checkout(state["code"]["commit"])
    finished = ("done",) if retry_failed else ("done", "failed")
    words = {"out": str(folder), "date": f"{datetime.now():%Y%m%d}", **plan.get("vars", {})}
    state.update(pid=os.getpid(), started=state.get("started") or time.time(), finished=None, outcome=None, paused=None)
    (folder / PAUSED).unlink(missing_ok=True)
    cut_off(state)
    _save(folder, state)
    ollama = None
    try:
        _after(folder, state)
        ollama = _hold_ollama(folder, state)
        for index, (step, record) in enumerate(zip(plan["step"], state["steps"])):
            runs_of = _runs_of(state["steps"], index)
            if step.get("each"):
                inputs = [run for earlier in step["each"] for run in runs_of[earlier]]
                record["runs"] = inputs
                for run_path in inputs:
                    item = _item(record, run_path)
                    if item["phase"] not in finished:
                        _hold(folder, state)
                        _run_item(folder, state, step, item, {**words, "run": run_path}, runs_of, code)
                if not inputs:
                    record["items"] = [{"id": "", "phase": "skipped", "note": "no runs from " + ", ".join(step["each"])}]
                    _save(folder, state)
            else:
                item = _item(record, "")
                if item["phase"] not in finished:
                    _hold(folder, state)
                    made = _run_item(folder, state, step, item, words, runs_of, code)
                    if step.get("makes_runs") and item["phase"] == "done":
                        record["runs"] = made
                        if not made:
                            item.update(phase="failed", note="printed no run folder")
                    _save(folder, state)
            if step.get("required") and any(item["phase"] == "failed" for item in record["items"]):
                raise RuntimeError(f"required step {step['id']!r} failed")
    except BaseException as error:
        state.update(finished=time.time(), outcome=f"stopped: {error!r}" if not isinstance(error, KeyboardInterrupt) else "stopped")
        _save(folder, state)
        background.notify("aomma round stopped", f"Find out why the round {folder} stopped ({error!r})")
        raise
    finally:
        if ollama:
            ollama.close()
    failed = sum(item["phase"] == "failed" for record in state["steps"] for item in record["items"])
    state.update(finished=time.time(), outcome=f"done, {failed} failed" if failed else "done")
    _save(folder, state)
    background.notify("aomma round finished", next_prompt(folder, state))
    return state


def cut_off(state: dict) -> None:
    """Items a stopped process left marked live are waiting again: nothing runs them until the round is taken up,
    and the dashboard would show them running all the while."""
    for record in state["steps"]:
        for item in record["items"]:
            if item["phase"] == "live":
                item.update(phase="waiting", note="cut off while running; runs again", quiet_since=None)


def next_prompt(folder: Path, state: dict) -> str | None:
    """What to ask Claude once the round has ended, as its notification says it: the plan's `then` if it finished,
    else to find out why it stopped; None while it has not ended. The dashboard shows it too, since a notification
    can be missed."""
    outcome = state.get("outcome") or ""
    if not state.get("finished"):
        return None
    if outcome.startswith("done"):
        return (state.get("plan") or {}).get("then", "Review the finished round {out}").replace("{out}", str(folder))
    return f"Find out why the round {folder} stopped ({outcome})"


class Quiet:
    """When a step's processes last did anything, from readings of their activity (any value that changes when they
    run or print); `since` is when the current quiet began, once it has lasted `QUIET_S`, else None."""

    def __init__(self, now: float):
        self.reading: object = None
        self.began = now

    def update(self, reading: object, now: float) -> float | None:
        if reading != self.reading:
            self.reading, self.began = reading, now
        return self.began if now - self.began >= QUIET_S else None


def quiet_prompt(folder: Path, step_id: str, item: dict) -> str:
    """What the notification of a quiet step asks Claude, the same whichever machine noticed."""
    what = step_id + (f" on {Path(item['id']).name}" if item.get("id") else "")
    since = datetime.fromtimestamp(item["quiet_since"]).strftime("%H:%M")
    return (f"Find out whether the round {folder} is stuck: its step {what} has used no CPU and printed nothing "
            f"since {since}")


def quiet_items(state: dict) -> list[tuple[str, dict]]:
    """The running steps flagged quiet, as (step id, item)."""
    return [(record["id"], item) for record in state.get("steps", []) for item in record.get("items", [])
            if item.get("phase") == "live" and item.get("quiet_since")]


def _wait_watched(folder: Path, state: dict, step_id: str, item: dict, process: subprocess.Popen, log: Path) -> int:
    """Wait for a step's command, flagging it in the round's state (and with a notification) while its processes
    have done nothing for `QUIET_S`, and clearing the flag if they start again; its exit code."""
    quiet = Quiet(time.time())
    # Waited on in a thread that blocks in waitpid: Popen.wait(timeout) polls with time.sleep instead.
    waiter = threading.Thread(target=process.wait, daemon=True)
    waiter.start()
    while True:
        waiter.join(_QUIET_POLL_S)
        if not waiter.is_alive():
            return process.returncode
        reading = (background.tree_activity(process.pid), log.stat().st_size if log.exists() else 0)
        since = quiet.update(reading, time.time())
        if since is not None and not item.get("quiet_since"):
            item["quiet_since"] = since
            _save(folder, state)
            background.notify("aomma round step quiet", quiet_prompt(folder, step_id, item))
        elif since is None and item.get("quiet_since"):
            item["quiet_since"] = None
            _save(folder, state)


def _item(record: dict, run_path: str) -> dict:
    """A step's record for one of its runs ("" for a step run once), added waiting if it is new."""
    item = next((i for i in record["items"] if i["id"] == run_path), None)
    if item is None:
        item = {"id": run_path, "phase": "waiting"}
        record["items"] = [i for i in record["items"] if i["phase"] != "skipped"] + [item]
    return item


def _run_item(folder: Path, state: dict, step: dict, item: dict, words: dict, runs_of: dict,
              code: Path | None = None) -> list[str]:
    """Run one command of a step, its output to its log; returns the run folders it printed.

    With `code`, a checkout of the round's commit, the command runs that checkout's package and scripts.
    """
    argv = command(step["command"], words, runs_of, code)
    env = environment(code)
    name = step["id"] + (f"-{Path(item['id']).name}" if item["id"] else "")
    log = Path(_fill(step["log"], words)) if step.get("log") else folder / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    left_out = _left_out(step, state, runs_of)
    item.update(phase="live", started=time.time(), finished=None, log=str(log),
                note=f"left out, failed earlier: {', '.join(left_out)}" if left_out else None)
    _save(folder, state)
    with log.open("a") as out:
        start = out.tell()
        out.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')}  {shlex.join(argv)}\n")
        if left_out:
            out.write(f"left out, failed earlier: {' '.join(left_out)}\n")
        out.flush()
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            code = _wait_watched(folder, state, step["id"], item, process, log)
        except BaseException:
            process.kill()
            process.wait()
            raise
    item.update(phase="done" if code == 0 else "failed", finished=time.time(), exit=code, quiet_since=None)
    _save(folder, state)
    with log.open() as written:
        written.seek(start)
        lines = written.read().splitlines()[1:]
    return [line.strip() for line in lines if line.strip() and " " not in line.strip() and Path(line.strip()).is_dir()]


def _finished_runs(record: dict) -> list[str]:
    """The runs a later step gets from this one: for a step run once per run, only those it finished, so one run
    that failed there costs only itself, not every step after it."""
    per_run = {item["id"]: item["phase"] for item in record.get("items", []) if item["id"]}
    if not per_run:
        return record.get("runs", [])
    return [run for run in record.get("runs", []) if per_run.get(run) == "done"]


def planned(state: dict) -> tuple[int, bool]:
    """How many items the round will run in all, and whether that is the whole count yet.

    A step run once per run gets its items only as it reaches each run, so counting the items so far shows a round
    near its end as nearly done. A per-run step counts the runs its earlier steps hand it; until those steps have
    finished, their runs are not known, and the count is a lower bound (one item for that step)."""
    plan_steps = (state.get("plan") or {}).get("step", [])
    records = state["steps"]
    by_id = {r["id"]: r for r in records}
    total, known = 0, True
    for index, record in enumerate(records):
        if not record["each"]:
            total += max(1, len(record["items"]))
            continue
        if record["runs"] or any(item["phase"] == "skipped" for item in record["items"]):
            total += max(1, len(record["runs"]))
            continue
        sources = plan_steps[index].get("each", []) if index < len(plan_steps) else []
        settled = all(by_id[s]["items"] and all(i["phase"] in ("done", "failed", "skipped") for i in by_id[s]["items"])
                      for s in sources if s in by_id)
        runs_of = _runs_of(records, index)
        count = sum(len(runs_of.get(s, [])) for s in sources)
        known = known and settled and bool(sources)
        total += max(1, count)
    return total, known


def _runs_of(records: list[dict], index: int) -> dict[str, list[str]]:
    """The runs each step hands to step `index`: those it finished, less any run that failed a per-run step before
    `index`. Plans mostly name the step that made the runs (`{runs:import}`) after another step built them one by one;
    without this a run whose build had crashed was still passed to the switches check and the scorer."""
    failed = {item["id"] for record in records[:index] for item in record.get("items", [])
              if item["id"] and item["phase"] == "failed"}
    return {r["id"]: [run for run in _finished_runs(r) if run not in failed] for r in records}


def _left_out(step: dict, state: dict, runs_of: dict) -> list[str]:
    """The runs of the earlier steps this step reads that it does not get, as they failed there."""
    ids = [m.group(1).split(":", 1)[1] for m in _WORD.finditer(step["command"]) if m.group(1).startswith("runs:")]
    ids += step.get("each", [])
    every = {s["id"]: s.get("runs", []) for s in state["steps"]}
    return sorted({run for i in ids for run in every.get(i, []) if run not in runs_of.get(i, [])})


# Set in a step's environment: the command is a round's step, so it runs that round's pinned code.
IN_ROUND = "AOMMA_ROUND_STEP"
# What a machine that runs only rounds still takes by hand: ending one.
_ALWAYS_ALLOWED = ("stop",)


def ad_hoc_refusal(command: str, target: Path | None, env: dict) -> str | None:
    """Why a machine that runs only rounds (config `rounds_only`) refuses this command, or None if it may run.

    Such a machine's working copy moves only when a round arrives (`ops.remote.push_code`), so a command typed there
    by hand runs whatever commit the last round left, and what it writes outlives that: jai's train videos, fetched
    by hand from code two days old, lacked the annotations today's fetch takes, and a later round's check failed on
    them. It takes a round folder another machine prepared and pinned, the steps that round runs, and `stop`."""
    if env.get(IN_ROUND) or command in _ALWAYS_ALLOWED:
        return None
    if command == "round" and target is not None and (target / STATE).is_file():
        if json.loads((target / STATE).read_text()).get("code", {}).get("commit"):
            return None
    return (f"this machine runs aomma only as rounds, pinned to their commit (config rounds_only): `aomma {command}` "
            "here would run whatever code the last round left. Put it in a round plan and run it from the Mac with "
            "`aomma round lab/<plan>.toml --on <this machine>`.")


def environment(code: Path | None = None) -> dict:
    """The environment a command runs in: output unbuffered, marked as a round's step and, with `code`, that
    checkout's package first."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", IN_ROUND: "1"}
    if code:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(code / "src"), os.environ.get("PYTHONPATH")]))
    return env


def command(template: str, words: dict, runs_of: dict, code: Path | None = None) -> list[str]:
    """A step's command as arguments. `{runs:<id>}` alone as a word becomes that step's runs, one argument each.

    Leading `aomma` and `python` (or `uv run` before either) are this harness and this Python. With `code`, a
    checkout of the round's commit, a lab script `python` runs is taken from that checkout.
    """
    argv = []
    for word in shlex.split(template):
        whole = _WORD.fullmatch(word)
        if whole and whole.group(1).startswith("runs:"):
            argv += runs_of[whole.group(1).split(":", 1)[1]]
        else:
            argv.append(_fill(word, words))
    if argv[:2] == ["uv", "run"] and argv[2:3] in (["aomma"], ["python"]):
        argv = argv[2:]
    if argv[0] == "aomma":
        argv[:1] = [sys.executable, "-c", "from aomma.cli import main; main()"]
    elif argv[0] == "python":
        argv[0] = sys.executable
        if code and len(argv) > 1 and argv[1].endswith(".py") and (code / argv[1]).is_file():
            argv[1] = str(code / argv[1])
    return argv


def _fill(text: str, words: dict) -> str:
    return _WORD.sub(lambda m: str(words[m.group(1)]), text)


def _save(folder: Path, state: dict) -> None:
    # Write then rename, so the dashboard never reads a half-written file.
    scratch = folder / (STATE + ".tmp")
    scratch.write_text(json.dumps(state, indent=2))
    scratch.replace(folder / STATE)


def shown_rounds(lab_dir: Path) -> list[dict]:
    """Every round for the dashboard, newest first: the Jobs tab shows those under way, the Rounds tab all of them.

    A round whose process is gone without saying it ended was killed; it is shown as stopped.
    The live command's last line of output comes with it.
    """
    rounds = []
    for path in lab_dir.glob(f"*/{STATE}"):
        try:
            state = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        # Named as the notification names it, lab/<round>, whatever form lab_dir comes in.
        state["prompt"] = next_prompt(Path(lab_dir.name) / path.parent.name, state)
        state["total"], state["total_known"] = planned(state)
        state.pop("plan", None)
        running = bool(background.alive(path.parent / background.PID)) and not state.get("finished")
        if not running and not state.get("finished"):
            if not state.get("started"):
                continue
            state["outcome"] = "stopped (its process is gone)"
        state["running"] = running
        state["priority"] = priority(path.parent)
        if not running:
            state["paused"] = None
        # Which machine it runs on: here, or another (remote.py), with how it stands on the way there and back.
        state["on"] = "this Mac"
        remote = path.parent / "remote.json"
        if remote.exists():
            try:
                note = json.loads(remote.read_text())
                state["on"] = note.get("host") or "a machine still to be chosen"
                state["phase_there"] = note.get("phase") if note.get("phase") not in (None, "running", "back") else None
                state["lost"] = note.get("lost") if running else None
            except (OSError, json.JSONDecodeError):
                pass
        for record in state["steps"]:
            for item in record["items"]:
                if item["phase"] == "live" and item.get("log"):
                    if running:
                        item["last_line"] = (background.log_tail(Path(item["log"]), 1) or [""])[0]
                    else:
                        item["phase"] = "failed"
        rounds.append(state)
    return sorted(rounds, key=lambda s: -(s.get("started") or 0))
