"""The `aomma` command line: parses the arguments, records the code a run-changing command runs with, and
hands the command to its handler, in the foreground or in the background.

The commands themselves are defined by group under `aomma.commands` (building runs, operating the machines,
bookkeeping, references, scoring); what building does is in `aomma.pipeline`. This module stays small so that the
one entry point every round, remote machine and dashboard calls (`from aomma.cli import main; main()`) is easy to read.
"""

import argparse
import sys
from pathlib import Path

from aomma.commands import bookkeeping, build, loop, operate, references, scoring
from aomma.ops import background
from aomma.provenance import CHANGES_RUN, new_run, note_code

# Commands that go to the background unless told `--foreground`; the rest only with `--detach`.
_DETACHED_BY_DEFAULT = ("staged", "shell", "large", "dashboard", "round")


def build_parser() -> argparse.ArgumentParser:
    """Every `aomma` command, each group's added by its module under `aomma.commands`."""
    parser = argparse.ArgumentParser(prog="aomma")
    sub = parser.add_subparsers(dest="command", required=True)
    for group in (build, operate, bookkeeping, loop, references, scoring):
        group.add_parsers(sub)
    return parser


def main() -> None:
    """Run the command named on the command line."""
    args = build_parser().parse_args()
    _refuse_ad_hoc(args)
    detaching = getattr(args, "detach", False) or (args.command in _DETACHED_BY_DEFAULT and not args.foreground)

    # Record the code before the command changes the run: a run is often carried on with later code, and its
    # code.jsonl is how a result is traced to what built it. A detached command records it in its background copy.
    if not detaching and args.command in CHANGES_RUN:
        # A photo gets its run folder, and with it its code, from `new_run`.
        folder = getattr(args, "run_dir", None) or args.target
        if folder.is_dir():
            note_code(folder, args.command)

    if detaching:
        _detach(args)
    else:
        # Each command's handler is set beside its arguments (`p.set_defaults(run=...)` in `aomma.commands`).
        args.run(args)


def _refuse_ad_hoc(args: argparse.Namespace) -> None:
    """On a machine that runs only rounds, stop a command typed there by hand (`rounds.ad_hoc_refusal`)."""
    import os

    from aomma.config import load_config
    from aomma.ops import rounds

    if not load_config().rounds_only:
        return
    target = getattr(args, "target", None)
    refusal = rounds.ad_hoc_refusal(args.command, target if isinstance(target, Path) else None, dict(os.environ))
    if refusal:
        raise SystemExit(refusal)


def _detach(args: argparse.Namespace) -> None:
    """Start this same command in the background and say where to follow it."""
    # The background copy must not detach in its turn.
    arguments = [a for a in sys.argv[1:] if a != "--detach"]
    if args.command in _DETACHED_BY_DEFAULT:
        arguments.append("--foreground")

    # Where the background copy keeps its log and process id: the dashboard in runs/, anything else in its own folder.
    if args.command == "dashboard":
        folder, log, pid_file = Path("runs"), Path("runs") / "dashboard.log", Path("runs") / "dashboard.pid"
    else:
        if args.command in ("staged", "shell", "large"):
            folder = args.target if args.target.is_dir() else new_run(args.target)
            # The run's folder exists now, so the background command is told to pick it up.
            arguments = [str(folder) if Path(a) == args.target else a for a in arguments]
        elif args.command == "round":
            from aomma.ops import rounds

            if args.after and args.target.is_dir():
                raise SystemExit("--after queues a new round from a plan on this Mac")
            folder = args.target if args.target.is_dir() else rounds.prepare(args.target, pinned=not args.working_tree,
                                                                             after=args.after)
            if args.priority is not None:
                rounds.set_priority(folder, args.priority)
            # The background copy takes up the folder made here, not the plan; the folder records what it waits for.
            arguments = [str(folder) if Path(a) == args.target else a for a in arguments]
            if args.after:
                if "--after" in arguments:
                    i = arguments.index("--after")
                    del arguments[i:i + 2]
                arguments = [a for a in arguments if not a.startswith("--after=")]
        log, pid_file = folder / background.LOG, folder / background.PID

    pid = background.detach(arguments, log, pid_file)
    print(f"{args.command} started in the background (process {pid})")
    if args.command != "dashboard":
        print(f"  folder: {folder}")
    print(f"  follow: tail -f {log}")
    if args.command == "round":
        print(f"  state:  {folder}/round.json, and the dashboard's Jobs tab")
    print(f"  stop:   aomma stop {'dashboard' if args.command == 'dashboard' else folder}")
