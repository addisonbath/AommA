"""One asker at a time on jai's Ollama: rounds and coding-agent sessions take turns.

qwen4's answers change when a second request is in flight: built while a qwen coding agent also asked jai's Ollama,
the seen score's run-to-run MDE was 10-17 cm, against about 2 cm with the round alone, and one wall-confirm answer
flipped (lab/20261206-qwen4-noise-from-screen). Agent sessions already waited for a round running on jai
(tools/agent_run.sh); this makes rounds wait for agent sessions too, so the loop can run rounds beside qwen sessions.

A round holds the lock shared and an agent session exclusive: rounds may run beside each other (whether they do is
`remote.place`'s rule, and only one that asks the VLM holds its turn at a time, `remote.take_vlm_turn`), never beside an
agent session. Rounds run on this Mac ask jai's Ollama as well
(config/local.yaml points the VLM there), so every round takes it, wherever it runs: its process here (`rounds.run`),
or for a round on another machine, its watcher here (`remote.run_on`). It is an flock on a file on this Mac, so it
ends with the process holding it and is never left behind by a crash.

    python -m aomma.vlm.asker --lock <repo>/lab/.ollama-asker.lock -- <command ...>   (an agent session's hold)
"""

import argparse
import fcntl
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Callable

LOCK = Path("lab") / ".ollama-asker.lock"
POLL_S = 30


def try_hold(exclusive: bool, path: Path = LOCK) -> IO | None:
    """The lock held (keep the handle open; closing it lets go), or None if the other kind holds it now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def hold(exclusive: bool, path: Path = LOCK, waiting: Callable[[], None] | None = None,
         poll_s: float | None = None) -> IO:
    """The lock, waiting for it as long as it takes; `waiting` is called before each wait, to say so."""
    while True:
        handle = try_hold(exclusive, path)
        if handle:
            return handle
        if waiting:
            waiting()
        time.sleep(POLL_S if poll_s is None else poll_s)


def main(argv: list[str] | None = None) -> int:
    """Run a command holding the lock exclusive (an agent session), after every round has let go; its exit code."""
    parser = argparse.ArgumentParser(prog="python -m aomma.vlm.asker", description=main.__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK, help="the lock file (absolute when run from a worktree)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command to run")
    said = []

    def waiting() -> None:
        if not said:
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S} waiting for rounds to let go of jai's Ollama", file=sys.stderr,
                  flush=True)
            said.append(True)

    with hold(True, args.lock, waiting):
        return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main())
