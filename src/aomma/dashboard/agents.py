"""Coding agents' sessions, summed up for the dashboard's Agents tab from each agent's own log.

An agent such as qwen (OpenCode, `opencode run --format json`) works unwatched for hours in its own worktree, and its
session log is a stream of JSON events, one a line: steps, tool calls, text. Read raw, that log is megabytes of file
contents. This turns a session folder in lab/ into what a person watching needs: whether it is still going and for
how long against its limit, what it has been calling and last said, the files it keeps going back to (an agent stuck
in a loop re-reads the same file), its commits, and any read of a file its brief put off limits (the second scorer
must not read the first; a read found here is grounds to stop it, and review checks the log again).

A session folder holds `session.jsonl`, and may hold `agent.json` (AgentInfo) saying what the session is.
`run.log`'s "starts" and "ends" lines, as the launch scripts write them, say whether it is running; a "stopped" line,
written when a session is stopped by hand and the launcher never writes its "ends", ends it too.
"""

import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

SESSION, INFO, RUN_LOG = "session.jsonl", "agent.json", "run.log"
# A running session with no event for this long is shown as quiet: OpenCode writes an event at least once a model
# turn, and qwen4's turns took under a minute, so a quarter of an hour without one means it is stuck or gone.
QUIET_S = 15 * 60
# A summary is kept this long while its files are unchanged: the Jobs tab asks every second, and a session's log
# runs to megabytes; the commits, which the log does not show, are at most this stale.
KEEP_S = 10.0
_kept: dict[Path, tuple[tuple, float, dict]] = {}
# How much of the session's newest activity the tab lists, and how long each line may be.
RECENT, LINE = 40, 200
# A file read this often or more is listed among those the agent keeps going back to.
REREAD = 3
# Tools whose input names a file it reads, and tools that change files.
_READS = {"read", "grep", "glob", "list"}
_WRITES = {"edit", "write", "patch", "multiedit"}


class AgentInfo(BaseModel):
    """What a session is, written by its launch script beside the log."""

    title: str = ""
    model: str = ""
    # The agent's git worktree, and the branch its commits are counted from.
    worktree: str = ""
    base: str = "dev"
    # The launch script's time limit, if any.
    limit_s: float | None = None
    # Patterns (regular expressions) over a tool call's input: a call matching one of `forbidden` and none of
    # `allowed` is flagged.
    forbidden: list[str] = []
    allowed: list[str] = []


# OpenCode starts some shell commands with a line of environment settings (`export CI=true ...; git status`): the
# command the agent chose is what follows it.
_PREAMBLE = re.compile(r"^export CI=true [^;]*;\s*")


def _what(tool: str, given: dict | None, worktree: str = "") -> str:
    """A tool call's input in one line: the path, command or pattern it was given, paths in its own worktree shown
    from the worktree's root."""
    given = given or {}
    for key in ("command", "pattern", "path", "filePath", "url", "code"):
        if given.get(key):
            text = _PREAMBLE.sub("", str(given[key]))
            if key == "pattern" and given.get("path"):
                text += f" in {given['path']}"
            text = " ".join(text.split())
            return (text.replace(worktree.rstrip("/") + "/", "") if worktree else text)[:LINE]
    return json.dumps(given)[:LINE]


def _state(folder: Path) -> tuple[bool, float | None]:
    """Whether the session runs (its run.log's last start has no end or stop after it), and when it ended if it has."""
    path = folder / RUN_LOG
    if not path.exists():
        return False, None
    lines = path.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if " starts" in line]
    ends = [i for i, line in enumerate(lines) if " ends" in line or " stopped" in line]
    running = bool(starts) and (not ends or ends[-1] < starts[-1])
    return running, None if running or not ends else path.stat().st_mtime


def _git(worktree: str, *arguments: str) -> str:
    try:
        return subprocess.run(["git", "-C", worktree, *arguments], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _commits(info: AgentInfo) -> tuple[list[str], int | None]:
    """The worktree's commits since it left its base, newest first, and how many files it has changed but not
    committed (None without a worktree)."""
    if not info.worktree or not Path(info.worktree).is_dir():
        return [], None
    fork = _git(info.worktree, "merge-base", "HEAD", info.base).strip()
    commits = _git(info.worktree, "log", "--format=%h %s", f"{fork}..HEAD").splitlines() if fork else []
    changed = len(_git(info.worktree, "status", "--porcelain").splitlines())
    return commits, changed


def _stamp(folder: Path) -> tuple:
    """What a summary depends on, other than the clock and the worktree: its files' sizes and times."""
    found = []
    for name in (SESSION, INFO, RUN_LOG):
        try:
            info = (folder / name).stat()
            found.append((info.st_size, info.st_mtime_ns))
        except OSError:
            found.append(None)
    return tuple(found)


def summary(folder: Path, now: float | None = None) -> dict:
    """One session's summary for the dashboard, read again once its files change or it is KEEP_S old."""
    now = time.time() if now is None else now
    stamp = _stamp(folder)
    kept = _kept.get(folder)
    if kept and kept[0] == stamp and time.monotonic() - kept[1] < KEEP_S:
        found = kept[2]
    else:
        found = _summary(folder)
        _kept[folder] = (stamp, time.monotonic(), found)
    last = found["last_event"]
    return {**found, "quiet": found["running"] and last is not None and now - last > QUIET_S}


def brief(found: dict) -> dict:
    """A running session in a few fields, for the Jobs tab: what it is, how far, and what it did last."""
    keys = ("name", "title", "model", "running", "started", "last_event", "quiet", "limit_s", "steps", "file_changes",
            "failed_calls")
    return {**{k: found[k] for k in keys}, "commits": len(found["commits"]), "forbidden": len(found["forbidden"]),
            "latest": found["recent"][0] if found["recent"] else None}


def _summary(folder: Path) -> dict:
    info = AgentInfo.model_validate_json((folder / INFO).read_text()) if (folder / INFO).exists() else AgentInfo()
    forbidden = [re.compile(p) for p in info.forbidden]
    allowed = [re.compile(p) for p in info.allowed]
    tools, reads = Counter(), Counter()
    tokens = {"input": 0, "output": 0, "cache_read": 0}
    recent: list[dict] = []
    flagged: list[dict] = []
    steps = errors = writes = 0
    first = last = None
    for line in (folder / SESSION).read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # the line being written as this reads
        at = event.get("timestamp", 0) / 1000 or None
        first, last = first or at, at or last
        part = event.get("part") or {}
        kind = event.get("type")
        if kind == "step_finish":
            steps += 1
            used = part.get("tokens") or {}
            tokens["input"] += used.get("input", 0)
            tokens["output"] += used.get("output", 0)
            tokens["cache_read"] += (used.get("cache") or {}).get("read", 0)
        elif kind == "tool_use":
            tool, state = part.get("tool", "?"), part.get("state") or {}
            what = _what(tool, state.get("input"), info.worktree)
            failed = state.get("status") == "error"
            tools[tool] += 1
            errors += failed
            writes += tool in _WRITES and not failed
            if tool in _READS and (state.get("input") or {}).get("path"):
                reads[_what(tool, {"path": state["input"]["path"]}, info.worktree)] += 1
            text = json.dumps(state.get("input"))
            if any(p.search(text) for p in forbidden) and not any(p.search(text) for p in allowed):
                flagged.append({"at": at, "tool": tool, "what": what})
            recent.append({"at": at, "kind": "tool", "tool": tool, "what": what, "failed": failed,
                           "error": " ".join(str(state.get("error") or "").split())[:LINE] if failed else ""})
        elif kind == "text" and part.get("text", "").strip():
            recent.append({"at": at, "kind": "text", "what": " ".join(part["text"].split())[:LINE * 2]})
    running, ended = _state(folder)
    commits, changed = _commits(info)
    return {
        "name": folder.name,
        "title": info.title or folder.name,
        "model": info.model,
        "worktree": info.worktree,
        "running": running,
        "started": first,
        "ended": ended,
        "last_event": last,
        "limit_s": info.limit_s,
        "steps": steps,
        "tools": dict(tools.most_common()),
        "failed_calls": errors,
        "file_changes": writes,
        "tokens": tokens,
        "rereads": [{"path": p, "times": n} for p, n in reads.most_common(8) if n >= REREAD],
        "forbidden": flagged,
        "commits": commits,
        "uncommitted": changed,
        "recent": recent[-RECENT:][::-1],
    }


def sessions(lab_dir: Path, now: float | None = None) -> list[dict]:
    """Every agent session in lab/, running ones first, then newest first.

    A session's folder is a lab folder, or one level inside one: a proposal run in parts keeps each part's session in
    its own subfolder (investigate/, code/), named here by its path under lab/ since the part names repeat.
    """
    paths = [*lab_dir.glob(f"*/{SESSION}"), *lab_dir.glob(f"*/*/{SESSION}")]
    found = [{**summary(path.parent, now), "name": path.parent.relative_to(lab_dir).as_posix()} for path in paths]
    return sorted(found, key=lambda s: (not s["running"], -(s["started"] or 0)))
