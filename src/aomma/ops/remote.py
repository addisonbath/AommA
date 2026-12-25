"""A round on another machine: `aomma round <plan> --on jai`.

The round is prepared here as any other (plan checked, held-out check, commit pinned, `round.json`); then its commit
is pushed to the other machine, the files its commands name are copied there, and it runs there, detached and at low
priority, as `aomma round <folder> --foreground`. A watcher here (this module's `run_on`, itself detached, its id in
the round's `run.pid`) copies the round's state and logs back every 30 seconds, so the dashboard shows it as it would
a round run here; once it ends, it brings the round's folder and the runs it made back, except folders of more than
1 GB, which stay there (named in `remote.json`; `aomma pull <path>` fetches one), and notifies as a round does.

This machine stays the home of the data: the other holds copies. Held-out scans are never copied unless the plan is a
capture check on them. The machines are named in `config/local.yaml` (not in git):

    remotes:
      jai:
        ssh: user@gpu-host.local
        root: /Users/addison/aomma      # its working copy, with its own .venv
        git: jai                        # the git remote here that reaches root's repository
"""

import functools
import json
import re
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

from aomma.config import CODE_ROOT, local_config_path
from aomma.data import arkitscenes
from aomma.ops import background, rounds
from aomma.vlm import asker

REMOTE = "remote.json"
# How often the watcher copies the round's state back, and how long a lost connection is waited out.
MIRROR_S = 30
# A folder bigger than this stays on the other machine when the round ends.
BULKY_KB = 1 << 20
# Bringing a finished round back is tried this often, this many seconds apart, before the watcher gives up.
BACK_TRIES = 10
BACK_WAIT_S = 60
# The other machine's real job is generation: a round starts there only with this much memory free, at low priority.
FREE_GB = 30
NICE = 10
# What the watcher copies back while the round runs: its state and logs, not its runs.
_WHILE_RUNNING = ["--include=/round.json", "--include=/*.txt", "--include=/*.log", "--include=/logs/",
                  "--include=/logs/**", "--exclude=*"]
# The other machine's own process files, never copied over this machine's.
_THEIRS = ["--exclude=/run.pid", "--exclude=/run.log", f"--exclude=/{REMOTE}", f"--exclude=/{rounds.YIELD}/",
           f"--exclude=/{rounds.PAUSED}", f"--exclude=/{rounds.PRIORITY}", "--exclude=/asked.json"]
_PATH = "export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH; "
_AOMMA = ".venv/bin/python -c 'from aomma.cli import main; main()'"
# A connection that goes quiet (jai asleep, Tailscale dropped) leaves ssh waiting forever: an rsync of a 2 kB log hung
# the watcher for 7 h 43 min while the round it watched had already ended. ssh gives up after 4 unanswered
# keep-alives 15 s apart (1 min), and rsync after 5 min with no data moving (a large run still moves data throughout).
_SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=4"]
RSYNC_IDLE_S = 300
# A copy's ssh waits as long as rsync does: with 4 keep-alives, a Wi-Fi drop of over a minute ended two copies of
# 1.5 GB to jai mid-way (lab/20261216-assoc-frames), though rsync itself would have waited 5 min.
_RSYNC_SSH = [*_SSH[:-1], f"ServerAliveCountMax={RSYNC_IDLE_S // 15}"]


class Lost(Exception):
    """The other machine could not be reached."""


def hosts() -> dict[str, dict]:
    path = local_config_path()
    return (yaml.safe_load(path.read_text()) or {}).get("remotes", {}) if path else {}


def host(name: str) -> dict:
    found = hosts().get(name)
    if not found:
        raise SystemExit(f"no machine {name!r} under `remotes` in config/local.yaml")
    return {"name": name, **found}


def _rsync() -> str:
    # macOS's own (openrsync), the same at both ends.
    return "/usr/bin/rsync"


def ssh(machine: dict, command: str, timeout: float = 120) -> str:
    """Run `command` in the other machine's working copy; its output. Raises Lost if it cannot be reached."""
    try:
        done = subprocess.run([*_SSH, machine["ssh"],
                               # sh, whatever its login shell: zsh stops at a pattern that matches nothing.
                               "/bin/sh -c " + shlex.quote(f"{_PATH}cd {shlex.quote(machine['root'])} && {command}")],
                              capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as error:
        raise Lost(f"{machine['name']}: timed out: {command[:80]}") from error
    if done.returncode == 255:
        raise Lost(f"{machine['name']}: {done.stderr.strip()}")
    if done.returncode:
        raise RuntimeError(f"{machine['name']}: `{command[:120]}` failed ({done.returncode}): {done.stderr.strip()[-600:]}")
    return done.stdout


def rsync(*arguments: str) -> None:
    """rsync over ssh; paths on the other machine are `<ssh>:<absolute path>`. Raises Lost if it cannot get through."""
    done = subprocess.run([_rsync(), "-a", f"--timeout={RSYNC_IDLE_S}", "-e", " ".join(_RSYNC_SSH), *arguments],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode in (10, 12, 30, 35, 255):  # connection, protocol, timeouts
        raise Lost(done.stderr.strip()[-600:])
    if done.returncode:
        raise RuntimeError(f"rsync {' '.join(arguments[-2:])} failed ({done.returncode}): {done.stderr.strip()[-600:]}")


def there(machine: dict, path: str | Path = "") -> str:
    """`path` (relative to the project) on the other machine, as rsync takes it."""
    return f"{machine['ssh']}:{machine['root']}/{path}"


def _relative(folder: Path) -> Path:
    folder = folder.resolve()
    return folder.relative_to(Path.cwd().resolve()) if folder.is_relative_to(Path.cwd().resolve()) else folder


# --- what a round needs copied

_DATA = ("runs/", "lab/", "scans/")


def inputs(state: dict) -> list[str]:
    """The files and folders a round's commands name (runs, lab files, scans), the runs a named run list holds, and
    each run's scan: what has to be on the other machine before it starts. Its own folder and what earlier steps make are left out."""
    folder = state["folder"].rstrip("/")
    plan = state["plan"]
    words = {"out": folder, "date": f"{datetime.now():%Y%m%d}", **plan.get("vars", {})}
    found: set[str] = set()
    for step in plan["step"]:
        for word in shlex.split(step["command"]):
            if "{runs:" in word or "{run}" in word:
                continue
            for part in rounds._fill(word, words).split("="):
                part = part.rstrip("/")
                if part.startswith(_DATA) and not (part + "/").startswith(folder + "/") and Path(part).exists():
                    found.add(part)
    # A run list (a round's import log, read with --runs-from) names runs as well: they are inputs, and so are their
    # scans, which the scorers read (ARKitScenes' annotations and laser mesh are in the venue's folder).
    for path in list(found):
        if path.endswith(".txt") and Path(path).is_file():
            found.update(line.strip().rstrip("/") for line in Path(path).read_text().splitlines()
                         if line.strip().startswith(_DATA) and Path(line.strip()).is_dir())
    for path in list(found):
        manifest = Path(path) / "run.json"
        if manifest.exists() and (scan := json.loads(manifest.read_text()).get("scan")):
            found.add(str(scan).rstrip("/"))
    # What git holds comes with the round's commit, and copying it would change the other machine's working copy.
    tracked = set(subprocess.run(["git", "-C", str(CODE_ROOT), "ls-files", "--", *found], capture_output=True,
                                 text=True).stdout.split()) if found else set()
    found -= tracked
    # A path inside another that is copied anyway is left out.
    return sorted(p for p in found if not any(p != q and p.startswith(q + "/") for q in found))


def _held_out_check(state: dict, paths: list[str]) -> list[str]:
    """Refuse a round that would copy a held-out scan or its runs, unless it is a capture check on it; the held-out
    names to leave out of refs/."""
    held = rounds.held_out_scans()
    named = [p for p in paths for name, short in held.items() if name in p or short in p]
    if named and state.get("held_out") != "references":
        raise SystemExit(f"this round would copy held-out data to another machine: {', '.join(named)}")
    # Held-out ARKitScenes venues (val, test, reserve) never leave this machine, for any use: their capture checks
    # and references are built here too.
    venues = arkitscenes.held_out_names()
    sent = [p for p in paths if arkitscenes.is_held_out(p, venues) or arkitscenes.is_held_out(_scan_of(p), venues)]
    if sent:
        raise SystemExit(f"this round would copy {len(sent)} paths of held-out ARKitScenes venues to another machine")
    return [name for name in held if not any(name in p for p in paths)]


def _scan_of(path: str) -> str:
    """The scan a run folder was made from (its run.json), or "" for anything else."""
    manifest = Path(path) / "run.json"
    try:
        return str(json.loads(manifest.read_text()).get("scan") or "") if manifest.is_file() else ""
    except (OSError, json.JSONDecodeError):
        return ""


def refs_for(paths: list[str], leave_out: list[str]) -> list[str]:
    """The refs/ folders a round reads: those of the scans it copies and of the scans its runs were made from (each
    run's run.json; the judges read a run's references there). A round that names neither gets all of refs/ (as rsync
    arguments, the held-out scans in `leave_out` excluded). Only these are copied, so a round here writing to another
    scan's refs (a reference being built) cannot leave files behind mid-copy."""
    scans = {Path(p).name for p in paths if p.startswith("scans/")}
    for p in paths:
        manifest = Path(p) / "run.json"
        if manifest.is_file():
            scan = json.loads(manifest.read_text()).get("scan")
            if scan:
                scans.add(Path(scan).name)
    found = [f"refs/{name}" for name in sorted(scans) if (Path("refs") / name).is_dir()]
    return found or [*[f"--exclude={name}" for name in leave_out], "refs"]


def ca1m_for(paths: list[str], data: Path | None = None) -> list[str]:
    """CA-1M's box folders for the ARKitScenes venues a round reads: those its runs (and the runs in a folder it
    names) were made from, and the scans it names. The object key and its diagnosis read them, so a round on another
    machine without them scores nothing. Only these venues go, never the whole folder: it also holds held-out venues'
    boxes, and one of those named here is refused, not skipped, as `_held_out_check` refuses their runs."""
    if data is None:
        from aomma.data.ca1m import DATA as data
    texts: set[str] = set()
    for p in paths:
        texts.update((p, _scan_of(p)))
        if Path(p).is_dir() and not (Path(p) / "run.json").is_file():
            texts.update(child.name for child in Path(p).iterdir())  # a folder of runs, such as a round's arms
    videos = {v for t in texts for v in arkitscenes._RUN_VIDEO.findall(t)}
    videos |= {Path(t).name for t in texts if "arkitscenes" in t.lower() and Path(t).name.isdigit()}
    found = sorted(v for v in videos if (data / v).is_dir())
    if not found:
        return []
    names = arkitscenes.held_out_names()
    held = [v for v in found if arkitscenes.is_held_out(v, names)]
    if held:
        raise SystemExit(f"this round would copy CA-1M boxes of {len(held)} held-out ARKitScenes venues to another "
                         "machine")
    return [str(data / v) for v in found]


def _left_behind(sources: list[str], target: str) -> list[str]:
    """What a dry run would still send: files changed or added since the copy."""
    left = subprocess.run([_rsync(), "-aRn", "--itemize-changes", f"--timeout={RSYNC_IDLE_S}", "-e", " ".join(_RSYNC_SSH),
                           *sources,
                           target], capture_output=True, text=True).stdout.splitlines()
    return [line for line in left if line.startswith((">f", "cd"))]


def copy_inputs(machine: dict, state: dict) -> list[str]:
    """Copy what the round reads to the other machine, then check nothing is left to copy; the paths copied.

    The check runs twice before failing: a file written here during the copy (a round running here, the dashboard)
    is sent again, and only a second miss stops the round."""
    paths = inputs(state)
    leave_out = _held_out_check(state, paths)
    refs = refs_for(paths, leave_out) + ca1m_for(paths)
    target = there(machine)
    left: list[str] = []
    for _ in range(2):
        if paths:
            rsync("-R", *paths, target)
        # refs, scans and CA-1M's boxes by content: they can change in place, unlike runs.
        rsync("-R", "--checksum", *refs, target)
        left = _left_behind([*paths, *refs], target)
        if not left:
            return paths
    raise RuntimeError(f"copying to {machine['name']} left files behind twice: {' '.join(left[:6])}")


# --- running it there


def memory_free_gb(machine: dict) -> float:
    """Memory free for new work there: free, inactive and speculative pages."""
    text = ssh(machine, "vm_stat")
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    count = {m.group(1): int(m.group(2)) for m in re.finditer(r"Pages (free|inactive|speculative):\s+(\d+)", text)}
    return sum(count.values()) * page / 2**30


def running_rounds(machine: dict) -> list[str]:
    """Round folders with a live process there, but for those paused to make way for a higher round."""
    out = ssh(machine, f"for p in lab/*/run.pid; do [ -f \"$(dirname \"$p\")/{rounds.PAUSED}\" ] && continue; "
                       "[ -f \"$p\" ] && kill -0 \"$(cat \"$p\")\" 2>/dev/null && dirname \"$p\"; done; true")
    return out.split()


def in_the_way(untracked: list[str], committed: dict[str, str], there: dict[str, str]) -> tuple[list[str], list[str]]:
    """Of the other machine's untracked files, those the commit tracks, which git's checkout refuses to overwrite: the
    ones whose content (`there`, path to blob hash) is the commit's own (`committed`), safe to remove since the checkout
    writes them back, and the ones that differ, to be kept aside. A round's run.log is written in the other machine's
    working copy and later committed from the mirror here, so the next round's checkout meets it there."""
    tracked = [p for p in untracked if p in committed]
    return ([p for p in tracked if there.get(p) == committed[p]],
            [p for p in tracked if there.get(p) != committed[p]])


def _clear_the_way(machine: dict, commit: str) -> None:
    """Remove or set aside the other machine's untracked files the commit tracks (`in_the_way`), saying which."""
    untracked = [p for p in ssh(machine, "git ls-files --others --exclude-standard -z").split("\0") if p]
    if not untracked:
        return
    listing = subprocess.run(["git", "-C", str(CODE_ROOT), "ls-tree", "-r", "-z", commit],
                             capture_output=True, text=True, check=True).stdout
    committed = {}
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        committed[path] = meta.split()[2]
    candidates = [p for p in untracked if p in committed]
    if not candidates:
        return
    hashes = ssh(machine, "git hash-object -- " + " ".join(map(shlex.quote, candidates))).split()
    same, differ = in_the_way(untracked, committed, dict(zip(candidates, hashes)))
    commands = [f"rm -f -- {shlex.quote(p)}" for p in same]
    commands += [f"mv -- {shlex.quote(p)} {shlex.quote(f'{p}.before-{commit[:12]}')}" for p in differ]
    ssh(machine, " && ".join(commands))
    for p in same:
        print(f"{machine['name']}: removed untracked {p}, the same as the commit's", flush=True)
    for p in differ:
        print(f"{machine['name']}: untracked {p} differs from the commit's; kept as {p}.before-{commit[:12]}",
              flush=True)


def push_code(machine: dict, commit: str) -> None:
    """The round's commit onto the other machine, its working copy at that commit and its .venv synced to it."""
    pushed = subprocess.run(["git", "-C", str(CODE_ROOT), "push", "-q", machine.get("git", machine["name"]),
                             f"{commit}:refs/rounds/{commit}"], capture_output=True, text=True)
    if pushed.returncode:
        raise RuntimeError(f"git push to {machine['name']} failed: {pushed.stderr.strip()}")
    ssh(machine, f"git fetch -q origin +refs/rounds/{commit}:refs/rounds/{commit}", timeout=900)
    _clear_the_way(machine, commit)
    ssh(machine, f"git checkout -q --detach {commit} && uv sync --frozen -q", timeout=900)


def start(machine: dict, folder: Path, retry_failed: bool = False) -> int:
    """Start the round there, detached in a session of its own (so `aomma stop` there ends its steps too), niced,
    without notifications of its own; its process id."""
    ssh(machine, f"mkdir -p {shlex.quote(str(folder))}")
    rsync(*_THEIRS, f"{folder}/", there(machine, f"{folder}/"))
    retry = " --retry-failed" if retry_failed else ""
    out = ssh(machine, f"AOMMA_NOTIFY=0 {TURN_TAKEN}=1 nice -n {NICE} {_AOMMA} round {shlex.quote(str(folder))}{retry}")
    found = re.search(r"\(process (\d+)\)", out)
    if not found:
        raise RuntimeError(f"the round did not start on {machine['name']}: {out.strip()[-400:]}")
    return int(found.group(1))


def _note(folder: Path, **update) -> dict:
    path = folder / REMOTE
    note = json.loads(path.read_text()) if path.exists() else {}
    note.update(update)
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(note, indent=2))
    scratch.replace(path)
    return note


def mirror(machine: dict, folder: Path) -> dict:
    """Copy the round's state and logs back here; its state."""
    rsync(*_THEIRS, *_WHILE_RUNNING, there(machine, f"{folder}/"), f"{folder}/")
    rsync(there(machine, f"{folder}/run.log"), str(folder / f"{machine['name']}.log"))
    return json.loads((folder / rounds.STATE).read_text())


def alive_there(machine: dict, folder: Path) -> bool:
    return bool(ssh(machine, f"p=$(cat {shlex.quote(str(folder))}/run.pid 2>/dev/null) && kill -0 \"$p\" 2>/dev/null "
                             "&& echo yes; true").strip())


def _sizes_kb(machine: dict, paths: list[str]) -> dict[str, int]:
    if not paths:
        return {}
    out = ssh(machine, "du -sk " + " ".join(shlex.quote(p) for p in paths) + " 2>/dev/null; true", timeout=600)
    return {line.split("\t", 1)[1]: int(line.split("\t", 1)[0]) for line in out.splitlines() if "\t" in line}


def bring_back(machine: dict, folder: Path, state: dict) -> list[str]:
    """The round's folder and the runs it made, back here, but for folders over 1 GB; those left there."""
    entries = [line for line in ssh(machine, f"ls -1 {shlex.quote(str(folder))}").split() if line]
    sizes = _sizes_kb(machine, [f"{folder}/{e}" for e in entries])
    left = [p for p, kb in sizes.items() if kb > BULKY_KB and Path(p).name != "logs"]
    rsync(*_THEIRS, *[f"--exclude=/{Path(p).name}" for p in left], there(machine, f"{folder}/"), f"{folder}/")
    rsync(there(machine, f"{folder}/run.log"), str(folder / f"{machine['name']}.log"))
    made = sorted({run for record in state["steps"] for run in record["runs"]
                   if not (run.rstrip("/") + "/").startswith(str(folder) + "/")})
    for run, kb in _sizes_kb(machine, made).items():
        if kb > BULKY_KB:
            left.append(run)
        else:
            fetch(machine, run)
    return sorted(left)


def fetch(machine: dict, path: str | Path) -> None:
    """A file or folder from the other machine to the same place here."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_dir = ssh(machine, f"[ -d {shlex.quote(str(path))} ] && echo dir; true").strip() == "dir"
    rsync(there(machine, f"{path}/" if is_dir else path), f"{path}/" if is_dir else str(path))


def stop_there(folder: Path) -> bool:
    """End the round's process on the other machine, with its steps; whether one was running."""
    note = json.loads((folder / REMOTE).read_text())
    out = ssh(host(note["host"]), f"{_AOMMA} stop {shlex.quote(str(_relative(folder)))}")
    return "stopped process" in out


# --- choosing a machine (stage 2a): `--on auto`

HERE = "this Mac"
_CHOOSING = Path("lab") / ".choosing.lock"


def machine_of(folder: Path) -> str | None:
    """Where a round runs: HERE, another machine's name, or None while `--on auto` is still choosing."""
    path = folder / REMOTE
    if not path.exists():
        return HERE
    try:
        return json.loads(path.read_text()).get("host")
    except (OSError, json.JSONDecodeError):
        return None


def under_way(lab_dir: Path = Path("lab")) -> list[dict]:
    """The rounds under way from here: each one's folder, the machine it runs on or waits for (None while choosing),
    its priority, whether it has started there (else it waits its turn) and whether it is paused for a higher one."""
    found = []
    for path in lab_dir.glob(f"*/{rounds.STATE}"):
        folder = path.parent
        if not background.alive(folder / background.PID):
            continue
        try:
            state = json.loads(path.read_text())
            note = json.loads((folder / REMOTE).read_text()) if (folder / REMOTE).exists() else {}
        except (OSError, json.JSONDecodeError):
            continue
        held, waiting = (folder / rounds.VLM_TURN).exists(), _waiting_since(folder)
        # A round taken up again still holds its last try's end while it waits for its turn.
        if state.get("finished") and not (note.get("host") and not note.get("started_there")) \
                and not (held or waiting is not None):
            continue
        where = machine_of(folder)
        found.append({"folder": str(folder), "machine": where, "priority": rounds.priority(folder),
                      "running": where == HERE or bool(note.get("started_there")), "paused": bool(state.get("paused")),
                      "vlm": rounds.asks_vlm(state.get("plan") or {}), "vlm_held": held, "vlm_waiting": waiting})
    return found


def _waiting_since(folder: Path) -> float | None:
    """When the round in `folder` began to wait for the VLM's turn; None if it is not waiting."""
    try:
        return float((folder / rounds.VLM_WAITING).read_text())
    except (OSError, ValueError):
        return None


def busy(lab_dir: Path = Path("lab")) -> dict[str, list[str]]:
    """The rounds under way from here, by the machine each runs on (one still choosing is on none)."""
    found: dict[str, list[str]] = {}
    for entry in under_way(lab_dir):
        if entry["machine"] is not None:
            found.setdefault(entry["machine"], []).append(entry["folder"])
    return found


# --- priority: a higher round waiting for a machine asks the lower ones running there to pause (rounds.py)

ASKED = "asked.json"


def place(name: str, folder: Path, rounds_now: list[dict], ask: bool, choosing: bool = False) -> tuple[str, str]:
    """Whether the round in `folder` may take machine `name` now, as ("free" | "asked" | "blocked", why).

    A higher round waiting for the machine (or still choosing one) goes first, and while this one is `choosing`, so
    does one of the same priority already waiting for it; a round running there at the same priority or higher keeps
    it; lower rounds running there are asked to pause (with `ask`), and the machine is free once they all have."""
    mine = rounds.priority(folder)
    others = [r for r in rounds_now if Path(r["folder"]).name != folder.name]
    for r in others:
        first = r["priority"] > mine or (choosing and r["priority"] == mine and r["machine"] == name)
        if not r["running"] and first and r["machine"] in (None, name):
            return "blocked", f"{Path(r['folder']).name} waits for {name} first (priority {r['priority']})"
    there_now = [r for r in others if r["running"] and r["machine"] == name]
    keeping = [r for r in there_now if r["priority"] >= mine]
    if keeping:
        return "blocked", f"{name} is running " + ", ".join(Path(r["folder"]).name for r in keeping)
    lower = [r for r in there_now if r["priority"] < mine]
    if name != HERE:
        # Starting there syncs its one .venv to this round's uv.lock, and the paused round would carry on with those
        # packages; so a round whose commit locks other packages is not paused, only waited for.
        other_packages = [Path(r["folder"]).name for r in lower if _lock_of(r["folder"]) != _lock_of(folder)]
        if other_packages:
            return "blocked", (f"{name} is running {', '.join(other_packages)}, whose uv.lock differs from this round's: "
                               "not paused, waited for")
    if ask:
        for r in lower:
            _ask(name, folder, Path(r["folder"]))
    pausing = [Path(r["folder"]).name for r in lower if not r["paused"]]
    if pausing:
        return "asked", f"asked {', '.join(pausing)} on {name} to pause after its current step"
    return "free", ""


# --- the VLM's turn: one round asks it at a time, wherever it runs (rounds.py, "no_vlm_why")

# Set in a round started on another machine: its watcher here took the turn for it.
TURN_TAKEN = "AOMMA_VLM_TURN_TAKEN"


def vlm_place(folder: Path, rounds_now: list[dict], ask: bool) -> tuple[str, str]:
    """Whether the round in `folder` may take the VLM's turn now, as ("free" | "asked" | "blocked", why): as `place`
    for a machine. A round waiting for the turn at a higher priority goes first, or at the same priority one waiting
    since earlier; a round holding it at the same priority or higher keeps it; lower ones holding it are asked to
    pause before their next command (with `ask`), and the turn is free once they all have."""
    mine = rounds.priority(folder)
    since = _waiting_since(folder)
    since = time.time() if since is None else since
    others = [r for r in rounds_now if Path(r["folder"]).name != folder.name and r.get("vlm")]
    for r in others:
        theirs = r.get("vlm_waiting")
        if theirs is not None and not r.get("vlm_held") and (
                r["priority"] > mine or (r["priority"] == mine and theirs < since)):
            return "blocked", f"{Path(r['folder']).name} waits for the VLM first (priority {r['priority']})"
    holding = [r for r in others if r.get("vlm_held") and not r["paused"]]
    keeping = [r for r in holding if r["priority"] >= mine]
    if keeping:
        return "blocked", "the VLM is asked by " + ", ".join(Path(r["folder"]).name for r in keeping)
    if ask:
        for r in holding:
            _ask(r["machine"] or HERE, folder, Path(r["folder"]))
    if holding:
        return "asked", "asked " + ", ".join(Path(r["folder"]).name for r in holding) + " to pause after its current step"
    return "free", ""


def try_vlm_turn(folder: Path) -> tuple[bool, str]:
    """Take the VLM's turn for the round in `folder` if it is free, marking it held; else say why not. Taken under the
    lock rounds choose machines under, so two rounds never take it at once. The round is marked as waiting from its
    first try, for the order of rounds of one priority."""
    import fcntl

    folder = _relative(folder)
    if _waiting_since(folder) is None:
        (folder / rounds.VLM_WAITING).write_text(str(time.time()))
    _CHOOSING.parent.mkdir(parents=True, exist_ok=True)
    with _CHOOSING.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        kind, why = vlm_place(folder, under_way(), ask=True)
        if kind != "free":
            return False, why
        (folder / rounds.VLM_TURN).write_text(str(time.time()))
        (folder / rounds.VLM_WAITING).unlink(missing_ok=True)
    return True, ""


def take_vlm_turn(folder: Path, waiting, poll_s: float = 60) -> None:
    """Wait for the VLM's turn and take it; `waiting(why)` is called before each wait, to say so."""
    while True:
        taken, why = try_vlm_turn(folder)
        if taken:
            return
        waiting(why)
        time.sleep(poll_s)


def let_go_vlm_turn(folder: Path) -> None:
    """The round in `folder` has ended, or stopped waiting: its turn, or its place in the wait, is let go."""
    folder = _relative(folder)
    (folder / rounds.VLM_TURN).unlink(missing_ok=True)
    (folder / rounds.VLM_WAITING).unlink(missing_ok=True)


def _lock_of(folder: str | Path) -> str | None:
    """The git object of uv.lock at the commit a round is pinned to (None for the working tree, or not known)."""
    try:
        commit = (json.loads((Path(folder) / rounds.STATE).read_text()).get("code") or {}).get("commit")
    except (OSError, json.JSONDecodeError):
        return None
    return _lock_at(commit) if commit else None


@functools.cache
def _lock_at(commit: str) -> str | None:
    found = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", f"{commit}:uv.lock"], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def _ask(name: str, folder: Path, other: Path) -> None:
    """Ask the round in `other` (on machine `name`) to make way for this one, or renew the ask; noted in asked.json."""
    ask = f"{other}/{rounds.YIELD}/{folder.name}"
    try:
        if name == HERE:
            (other / rounds.YIELD).mkdir(exist_ok=True)
            Path(ask).touch()
        else:
            ssh(host(name), f"mkdir -p {shlex.quote(str(other / rounds.YIELD))} && touch {shlex.quote(ask)}")
    except (Lost, RuntimeError, OSError):
        return
    asked = _asked(folder)
    if [name, str(other)] not in asked:
        _write_asked(folder, asked + [[name, str(other)]])


def _asked(folder: Path) -> list[list[str]]:
    try:
        return json.loads((folder / ASKED).read_text())
    except (OSError, json.JSONDecodeError):
        return []


def _write_asked(folder: Path, asked: list) -> None:
    if asked:
        (folder / ASKED).write_text(json.dumps(asked))
    else:
        (folder / ASKED).unlink(missing_ok=True)


def renew(folder: Path) -> None:
    """Renew every ask this round has made, so the rounds it paused stay paused while it gets ready to start."""
    for name, other in _asked(folder):
        _ask(name, folder, Path(other))


def release(folder: Path, keep: str | None = None) -> None:
    """Take back this round's asks, but for those on machine `keep`: the rounds it paused carry on."""
    kept = []
    for name, other in _asked(folder):
        if name == keep:
            kept.append([name, other])
            continue
        ask = f"{other}/{rounds.YIELD}/{folder.name}"
        try:
            if name == HERE:
                Path(ask).unlink(missing_ok=True)
            else:
                ssh(host(name), f"rm -f {shlex.quote(ask)}")
        except (Lost, RuntimeError, OSError):
            pass  # left to go stale there once this round has ended (rounds.holding)
    _write_asked(folder, kept)


def _free(name: str) -> bool:
    """Whether another machine can take a round now: none of its own running, enough memory, reachable, and no agent
    session asking jai's Ollama (`asker`)."""
    ollama = asker.try_hold(False)
    if not ollama:
        return False
    ollama.close()
    try:
        machine = host(name)
        return not running_rounds(machine) and memory_free_gb(machine) >= FREE_GB
    except (Lost, RuntimeError):
        return False


def choose(folder: Path, poll_s: float = 60) -> str:
    """The machine for a round started with `--on auto`: the first other machine with no round running (it is faster
    than this Mac), else this Mac if none runs here, waiting while every one is busy. A round on the working tree
    only ever runs here. The choice is written down (`remote.json`, or none for here) under a
    lock, so two rounds choosing at once do not take the same machine."""
    import fcntl

    folder = _relative(folder)
    pinned = bool(json.loads((folder / rounds.STATE).read_text()).get("code"))
    _note(folder, host=None, phase="choosing a machine")
    _CHOOSING.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with _CHOOSING.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = under_way()
            # Another machine runs only committed code.
            names = [*(hosts() if pinned else []), HERE]
            why = []
            # First a machine free as it is; then the first where lower rounds can be asked to make way.
            for ask in (False, True):
                for name in names:
                    kind, text = place(name, folder, now, ask, choosing=True)
                    if kind == "free" and (name == HERE or _free(name)):
                        release(folder, keep=name)
                        if name == HERE:
                            (folder / REMOTE).unlink(missing_ok=True)
                        else:
                            _note(folder, host=name, phase="waiting for its turn")
                        return name
                    if ask:
                        why.append(text or f"{name} is busy")
                        if kind == "asked":
                            break
            _note(folder, phase=f"choosing a machine: {'; '.join(why)}")
        time.sleep(poll_s)


def run_on(folder: Path, name: str | None = None, reattach: bool = False, retry_failed: bool = False) -> dict:
    """Run a prepared round on the other machine `name` and watch it from here to its end; its state.

    Taken up again (`reattach`, or a round already started there), it only watches, unless `retry_failed`: a round
    that has ended there is started there again, at its own pinned commit, running its failed steps too.
    """
    folder = _relative(folder)
    note = json.loads((folder / REMOTE).read_text()) if (folder / REMOTE).exists() else {}
    name = name or note.get("host")
    if not name:
        raise SystemExit(f"{folder} has not been run on another machine: say where with --on")
    if note.get("host") and note["host"] != name:
        raise SystemExit(f"{folder} runs on {note['host']}, not {name}")
    machine = host(name)
    state = json.loads((folder / rounds.STATE).read_text())
    if retry_failed and note.get("started_there"):
        if reattach:
            raise SystemExit("--retry-failed starts the round there again: leave out --reattach")
        if not state.get("finished") or alive_there(machine, folder):
            raise SystemExit(f"{folder} is still running on {name}: watch it with --reattach, or stop it first")
        # Cleared here before the state is copied there, so the watcher does not see the last run's end and stop.
        state.update(finished=None, outcome=None)
        rounds._save(folder, state)
        note = _note(folder, started_there=None, pid_there=None)
    # The one-asker lock (`asker`), held for as long as this watcher watches: taken in the wait for a turn, or for a
    # round already running there, taken if it can be (an agent session started meanwhile cannot be undone here).
    ollama = None
    if not note.get("started_there"):
        if reattach:
            raise SystemExit(f"{folder} was never started on {name}: run it with --on {name}")
        if not state.get("code"):
            raise SystemExit("a round on another machine runs committed code: prepare it without --working-tree")
        rounds.cut_off(state)
        # An earlier try's start and end, cleared while it waits too, or the dashboard shows it ended (offering no
        # priority) or running; the round sets its start once it runs there.
        state.update(started=None, finished=None, outcome=None)
        rounds._save(folder, state)
        _note(folder, host=name, phase="waiting for its turn")
        try:
            ollama = _wait_for_turn(machine, folder)
            # An earlier try that stopped before starting left its end in the state: cleared before the state is
            # copied there, or the watcher reads that end back and stops while the round runs.
            state.update(finished=None, outcome=None)
            rounds._save(folder, state)
            _note(folder, phase=f"sending code {state['code']['commit'][:12]}")
            push_code(machine, state["code"]["commit"])
            _note(folder, phase="copying its inputs")
            copied = copy_inputs(machine, state)
            # The rounds it paused let go of an ask not renewed for half an hour; copying can take a while.
            renew(folder)
            pid = start(machine, folder, retry_failed)
        except BaseException as error:
            # Stopped before it started there: said here, as a round that stops says it.
            state.update(started=state.get("started") or time.time(), finished=time.time(),
                         outcome=f"stopped before it started on {name}: {error!r}"[:500])
            rounds._save(folder, state)
            _note(folder, phase="not started")
            background.notify("aomma round stopped", f"Find out why the round {folder} did not start on {name} ({error!r})"[:400])
            if ollama:
                ollama.close()
            raise
        note = _note(folder, phase="running", started_there=time.time(), pid_there=pid, copied=copied)
        print(f"started on {name} (process {pid}); copied {len(copied)} inputs and their refs", flush=True)
    ollama = ollama or asker.try_hold(False)
    try:
        return watch(machine, folder)
    finally:
        if ollama:
            ollama.close()


def _wait_for_turn(machine: dict, folder: Path):
    """Wait here until the other machine runs no round and has the memory free, no agent session asks jai's Ollama,
    and, for a round that asks the VLM, it has the VLM's turn (`take_vlm_turn`, taken last, once all else is ready);
    returns the one-asker lock (`asker`), held shared, for the watcher to keep until the round ends. A lost
    connection (this Mac asleep, the network down) is waited out, not taken as an end."""
    name = machine["name"]
    asks = rounds.asks_vlm(json.loads((folder / rounds.STATE).read_text()).get("plan") or {})
    lost_since = None
    ollama = None
    while True:
        kind, text = place(name, folder, under_way(), ask=True)
        if kind != "free":
            _note(folder, phase=f"waiting: {text}")
            time.sleep(60)
            continue
        ollama = ollama or asker.try_hold(False)
        if not ollama:
            _note(folder, phase="waiting: an agent session is asking jai's Ollama")
            time.sleep(60)
            continue
        try:
            busy = running_rounds(machine)
            free = None if busy else memory_free_gb(machine)
        except Lost as error:
            lost_since = lost_since or time.time()
            _note(folder, lost=f"since {datetime.fromtimestamp(lost_since):%H:%M:%S}: {error}")
            time.sleep(60)
            continue
        if lost_since:
            _note(folder, lost=None)
            lost_since = None
        if busy:
            _note(folder, phase=f"waiting: {name} is running {', '.join(busy)}")
        elif free < FREE_GB:
            _note(folder, phase=f"waiting: {name} has {free:.0f} GB free, under {FREE_GB}")
        else:
            taken, why = try_vlm_turn(folder) if asks else (True, "")
            if taken:
                return ollama
            _note(folder, phase=f"waiting: {why}")
        time.sleep(60)


def watch(machine: dict, folder: Path) -> dict:
    """Copy the round's state back every 30 seconds until it ends there, then bring it back and notify."""
    lost_since = None
    gone = 0
    # The round there runs without notifications, so a step it flags quiet is told of here, once per quiet spell.
    told: set[tuple] = set()
    while True:
        try:
            state = mirror(machine, folder)
            if lost_since:
                _note(folder, phase="running", lost=None)
                lost_since = None
            if state.get("finished"):
                break
            for step_id, item in rounds.quiet_items(state):
                key = (step_id, item["id"], item["quiet_since"])
                if key not in told:
                    told.add(key)
                    background.notify("aomma round step quiet", rounds.quiet_prompt(folder, step_id, item))
            # Its process gone without saying the round ended: looked at twice, as it may be just ending.
            gone = gone + 1 if not alive_there(machine, folder) else 0
            if gone >= 2:
                break
        except Lost as error:
            lost_since = lost_since or time.time()
            _note(folder, lost=f"since {datetime.fromtimestamp(lost_since):%H:%M:%S}: {error}")
        time.sleep(MIRROR_S)
    _note(folder, phase="bringing it back")
    for attempt in range(BACK_TRIES):
        try:
            left = bring_back(machine, folder, state)
            break
        except Lost as error:
            # The round has ended there; a watcher that died here on one dropped connection would never say so.
            _note(folder, lost=f"since {datetime.now():%H:%M:%S}: {error}")
            if attempt == BACK_TRIES - 1:
                background.notify("aomma round finished there, not brought back",
                                  f"Bring back the round {folder} (aomma round {folder} --reattach), then: "
                                  + (rounds.next_prompt(folder, state) or f"review the round {folder}"))
                raise
            time.sleep(BACK_WAIT_S)
    _note(folder, lost=None)
    # Brought back as it stands there; one whose process died without saying so is marked stopped here.
    state = json.loads((folder / rounds.STATE).read_text())
    if not state.get("finished"):
        state.update(finished=time.time(), outcome=f"stopped: its process on {machine['name']} is gone")
        rounds._save(folder, state)
    _note(folder, phase="back", back=time.time(), left_there=left)
    if left:
        print(f"left on {machine['name']} (aomma pull <path> fetches one): " + ", ".join(left))
    outcome = state.get("outcome") or ""
    # run.log ends as a round run here ends: how it finished, and where its own log from there is.
    print(f"== {datetime.now():%Y-%m-%d %H:%M:%S}  back from {machine['name']}: {outcome or 'no outcome'}; its log there is "
          f"{folder / (machine['name'] + '.log')}", flush=True)
    if outcome.startswith("done"):
        background.notify("aomma round finished", rounds.next_prompt(folder, state))
    else:
        background.notify("aomma round stopped", f"Find out why the round {folder} stopped on {machine['name']} ({outcome})")
    return state


def pull(path: Path, name: str | None = None) -> None:
    """Fetch a folder a round left on the other machine."""
    path = _relative(path)
    if not name:
        for parent in [path, *path.parents]:
            if (parent / REMOTE).exists():
                name = json.loads((parent / REMOTE).read_text())["host"]
                break
    names = list(hosts())
    name = name or (names[0] if len(names) == 1 else None)
    if not name:
        raise SystemExit("say which machine with --from")
    fetch(host(name), path)
    print(f"-> {path}")
