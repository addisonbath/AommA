"""Keep the other machine's copy of runs/, scans/ and refs/ warm: `aomma mirror`.

A round sent to another machine copies what it reads first (remote.copy_inputs), with rsync, so whatever is already
there is not sent again. Runs are mostly made here, so without this a round's first copy waits on every run it names
that the other machine has not seen; over this link (7-9 MB/s) a few GB is ~25 minutes. A pass here sends, newest
first, the runs made in the last `days` days that have settled (nothing written for `SETTLE_S`), then scans/ and
refs/ by content, so the round's own copy then finds almost nothing to send.

Push only: this machine stays the home of the data. Held-out scans and their runs are never sent, nor runs of
held-out ARKitScenes venues (`arkitscenes.is_held_out`) (a capture-check
round sends what it needs itself). A pass gives way to a round that is copying its own inputs: it stops between
batches and the next pass carries on. `aomma mirror --install` runs a pass every 30 minutes from launchd.
"""

import fcntl
import json
import os
import plistlib
import subprocess
import time
from pathlib import Path

from aomma.config import CODE_ROOT
from aomma.data import arkitscenes
from aomma.ops import remote, rounds

# A run still being written is left for the next pass.
SETTLE_S = 600
# Runs sent per rsync: one connection each, and a round copying its inputs waits at most one batch.
BATCH = 12
LABEL = "com.aomma.mirror"
INTERVAL_S = 1800
LOG = Path("runs") / "mirror.log"


def _record_path(name: str) -> Path:
    return Path("cache") / f"mirror-{name}.json"


def _newest_mtime(folder: Path) -> float:
    newest = folder.stat().st_mtime
    for root, dirs, files in os.walk(folder):
        for entry in [*dirs, *files]:
            try:
                newest = max(newest, os.lstat(os.path.join(root, entry)).st_mtime)
            except OSError:
                pass
    return newest


def _held_out() -> dict[str, str]:
    held = rounds.held_out_scans()
    if not held:
        # Failing closed: without the list, every run would look safe to send.
        raise SystemExit(f"no held-out scans found in {rounds.HELD_OUT}: not mirroring")
    return held


def _is_held_out(folder: Path, held: dict[str, str], venues: set[str] | None = None) -> bool:
    venues = arkitscenes.held_out_names() if venues is None else venues
    if any(name in folder.name or short in folder.name for name, short in held.items()):
        return True
    if arkitscenes.is_held_out(folder.name, venues):
        return True
    manifest = folder / "run.json"
    try:
        scan = json.loads(manifest.read_text()).get("scan") if manifest.exists() else None
    except (OSError, json.JSONDecodeError):
        return True  # unreadable: not sent until it can be read
    if scan and arkitscenes.is_held_out(str(scan), venues):
        return True
    return bool(scan) and any(name in str(scan) or short in str(scan) for name, short in held.items())


def to_send(days: float, record: dict[str, float], now: float | None = None,
            runs_dir: Path = Path("runs")) -> list[tuple[str, float]]:
    """The runs a pass sends, newest first, with the time each was last written: made in the last `days` days,
    settled, not held out, and not sent since they last changed (`record`)."""
    now = now or time.time()
    held = _held_out()
    venues = arkitscenes.held_out_names()
    found = []
    for folder in runs_dir.iterdir():
        if folder.is_symlink() or not folder.is_dir() or folder.name.startswith(".") or folder.name == "archive":
            continue
        # The folder's own time is when it was made (it changes only as entries are added or removed directly in it),
        # enough to leave out a run older than `days` without walking it. Whether it changed since it was sent needs
        # the walk: a stage run again (shell, labels) rewrites files in place and leaves the folder's time as it was.
        if folder.stat().st_mtime < now - days * 86400:
            continue
        newest = _newest_mtime(folder)
        if newest < now - days * 86400 or newest > now - SETTLE_S:
            continue
        if record.get(str(folder)) == newest or _is_held_out(folder, held, venues):
            continue
        found.append((str(folder), newest))
    return sorted(found, key=lambda item: -item[1])


def _round_copying() -> str | None:
    """A round from here that is sending its code or copying its inputs to another machine now."""
    for path in Path("lab").glob(f"*/{remote.REMOTE}"):
        try:
            phase = json.loads(path.read_text()).get("phase") or ""
        except (OSError, json.JSONDecodeError):
            continue
        if phase.startswith(("sending code", "copying")):
            return str(path.parent)
    return None


def run_pass(name: str, days: float) -> dict:
    """One pass to machine `name`; what it did."""
    machine = remote.host(name)
    lock_path = Path("cache") / f"mirror-{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"skipped": "another pass is running"}
        record_path = _record_path(name)
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        pending = to_send(days, record)
        target = remote.there(machine)
        held = _held_out()
        sent = 0
        started = time.time()
        for i in range(0, len(pending), BATCH):
            if busy := _round_copying():
                return {"sent": sent, "left": len(pending) - sent, "stopped": f"{busy} is copying its inputs"}
            batch = pending[i:i + BATCH]
            remote.rsync("-R", *[path for path, _ in batch], target)
            record.update(dict(batch))
            record_path.write_text(json.dumps(record, indent=1, sort_keys=True))
            sent += len(batch)
        if busy := _round_copying():
            return {"sent": sent, "left": 0, "stopped": f"{busy} is copying its inputs"}
        # Scans and refs can change in place, so by content; held-out ones never.
        leave_out = [f"--exclude={name}" for name in held]
        remote.rsync("-R", "--checksum", *leave_out, "scans", "refs", target)
        return {"sent": sent, "left": 0, "seconds": round(time.time() - started)}


def main(name: str | None, days: float) -> None:
    names = [name] if name else list(remote.hosts())
    for each in names:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            print(f"{stamp} {each}: {json.dumps(run_pass(each, days))}", flush=True)
        except remote.Lost as error:
            print(f"{stamp} {each}: not reached ({str(error)[:200]})", flush=True)


# --- launchd


def _plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def install(days: float) -> None:
    root = CODE_ROOT.resolve()
    (root / LOG).parent.mkdir(parents=True, exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(root / ".venv" / "bin" / "aomma"), "mirror", "--days", str(days)],
        "WorkingDirectory": str(root),
        "StartInterval": INTERVAL_S,
        "RunAtLoad": True,
        "Nice": remote.NICE,
        "LowPriorityIO": True,
        "StandardOutPath": str(root / LOG),
        "StandardErrorPath": str(root / LOG),
    }
    path = _plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    path.write_bytes(plistlib.dumps(plist))
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)], check=True)
    print(f"mirror installed: a pass every {INTERVAL_S // 60} minutes, runs of the last {days:g} days; log {LOG}")


def uninstall() -> None:
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    _plist_path().unlink(missing_ok=True)
    print("mirror uninstalled")
