"""Commands that run and watch the machinery: rounds, stopping a command, mirroring runs to another
machine, the ComfyUI job list and the dashboard.
"""

import argparse
import json
from pathlib import Path

from aomma.backends.comfy import ComfyClient
from aomma.commands import FOREGROUND_HELP
from aomma.config import DEFAULT_CONFIG, load_config
from aomma.dashboard.dashboard import serve
from aomma.ops import background
from aomma.ops.monitor import snapshot, watch
from aomma.services import JOB_LOG, LAB_ROOT, QUEUE


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the commands that run rounds and watch the machines."""
    p = sub.add_parser("stop", help="end the run or experiment at work in a folder, or the dashboard")
    p.add_argument("target", help="a run or experiment folder, or `dashboard`")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_stop)
    p = sub.add_parser("round", help="run a round: a plan's commands in order, unwatched, each on the runs an earlier one made")
    p.add_argument("target", type=Path, help="a plan (.toml, see lab/), or a round's folder to take up where it stopped")
    p.add_argument("--foreground", action="store_true", help=FOREGROUND_HELP)
    p.add_argument("--retry-failed", action="store_true",
                   help="taking up a round, run its failed steps again too (they may overwrite runs later steps used)")
    p.add_argument("--working-tree", action="store_true",
                   help="run the working tree as each step finds it, not the commit checked out now (uncommitted code allowed)")
    p.add_argument("--on", metavar="MACHINE",
                   help="run it on another machine named in config/local.yaml (remotes), watched from here (remote.py); "
                        "`auto`: on the first other machine with no round running (faster), else this Mac if none runs here, else wait")
    p.add_argument("--reattach", action="store_true",
                   help="watch a round already running on another machine again, as after a lost connection")
    p.add_argument("--after", type=Path, metavar="ROUND",
                   help="queue it after another round on this Mac (its folder): prepared now, shown waiting, started when "
                        "that round ends done, and not at all if it stops")
    p.add_argument("--priority", type=int,
                   help="higher goes first (default 0; the dashboard can change it): waiting with --on, it asks a lower "
                        "round running on the machine to pause after its current step until this one ends")
    p.set_defaults(run=_run_round)
    p = sub.add_parser("mirror", help="send new runs, scans and refs to the other machine ahead of rounds (mirror.py); held-out never")
    p.add_argument("--to", dest="machine", help="the machine (default: every one under remotes)")
    p.add_argument("--days", type=float, default=14, help="runs written in the last this many days (default 14)")
    p.add_argument("--install", action="store_true", help="run a pass every 30 minutes from launchd")
    p.add_argument("--uninstall", action="store_true", help="stop the launchd passes")
    p.set_defaults(run=_run_mirror)
    p = sub.add_parser("pull", help="fetch a folder a round on another machine left there (see its remote.json)")
    p.add_argument("path", type=Path, help="the folder, as remote.json's left_there names it")
    p.add_argument("--from", dest="machine", help="the machine (default: the round's, or the only one)")
    p.set_defaults(run=_run_pull)
    p = sub.add_parser("jobs", help="watch one ComfyUI server live, or list every server's jobs with --once")
    p.add_argument("--once", action="store_true", help="print the current jobs and exit")
    p.add_argument("--url", help="server to watch live (default: the first heavy server)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.set_defaults(run=_run_jobs)
    p = sub.add_parser("dashboard", help="serve a web page showing live ComfyUI jobs and each run's results")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--host", action="append", default=[], metavar="ADDRESS",
        help="also serve on this address of this machine, e.g. its Tailscale IP (repeatable)",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--foreground", action="store_true", help=FOREGROUND_HELP)
    p.set_defaults(run=_run_dashboard)
    p = sub.add_parser("comfy-forget", help="delete from the ComfyUI servers every file runs made there (each run's comfy_files.jsonl), for runs whose process did not")
    p.add_argument("runs", type=Path, nargs="+")
    p.set_defaults(run=_run_comfy_forget)


def stop(target: str, config_path: Path) -> None:
    """End the command at work in a run or experiment folder (or the dashboard), and clear up after it."""
    if target == "dashboard":
        pid = background.stop(Path("runs") / "dashboard.pid")
        print(f"stopped the dashboard (process {pid})" if pid else "the dashboard is not running")
        return
    folder = Path(target)
    pid_file = folder / background.PID
    stages = folder / "progress_run.json"
    if not background.alive(pid_file) and stages.exists():
        # A run started before process ids were kept still says who is running it here.
        pid_file.write_text(str(json.loads(stages.read_text())["pid"]))
    pid = background.stop(pid_file)
    if (folder / "remote.json").exists():
        from aomma.ops import remote

        if remote.stop_there(folder):
            print(f"stopped the round on {json.loads((folder / 'remote.json').read_text())['host']}")
    if pid is None:
        print(f"nothing is running in {folder}")
        return
    # Its jobs would otherwise run on for nobody, alongside whatever the queue starts next.
    config = load_config(config_path)
    cancelled = sum(ComfyClient(url, JOB_LOG).cancel_labelled(folder.name) for url in config.comfy.all)
    QUEUE.snapshot()  # reading the queue drops the tickets of processes that are gone
    print(f"stopped process {pid} in {folder}" + (f"; took {cancelled} of its jobs off the servers" if cancelled else ""))


def _run_stop(args: argparse.Namespace) -> None:
    """`aomma stop`."""
    stop(args.target, args.config)


def _run_round(args: argparse.Namespace) -> None:
    """`aomma round`."""
    from aomma.ops import rounds

    if (args.on or args.reattach) and args.working_tree:
        raise SystemExit("a round on another machine runs committed code: leave out --working-tree")
    if args.after and (args.on or args.target.is_dir()):
        raise SystemExit("--after queues a new round from a plan on this Mac")
    folder = args.target if args.target.is_dir() else rounds.prepare(args.target, pinned=not args.working_tree,
                                                                     after=args.after)
    if args.priority is not None:
        rounds.set_priority(folder, args.priority)
    from aomma.ops import remote

    with background.recorded(folder / background.PID):
        try:
            on = args.on
            if on == "auto":
                on = remote.choose(folder)
                print(f"chose {on}")
                on = None if on == remote.HERE else on
            if on or args.reattach or (folder / "remote.json").exists():
                remote.run_on(folder, on, reattach=args.reattach, retry_failed=args.retry_failed)
            else:
                if _takes_vlm_turn(folder):
                    remote.take_vlm_turn(folder, lambda why: rounds.show_waiting(folder, why))
                rounds.run(folder, retry_failed=args.retry_failed)
        finally:
            # The rounds it paused to go first carry on, and the next round may ask the VLM.
            remote.release(remote._relative(folder))
            remote.let_go_vlm_turn(folder)


def _takes_vlm_turn(folder: Path) -> bool:
    """Whether a round run here waits for the VLM's turn: one that asks it, unless the watcher on the machine that
    started it here took the turn for it."""
    import json
    import os

    from aomma.ops import remote, rounds

    if os.environ.get(remote.TURN_TAKEN):
        return False
    return rounds.asks_vlm(json.loads((folder / rounds.STATE).read_text()).get("plan") or {})


def _run_mirror(args: argparse.Namespace) -> None:
    """`aomma mirror`."""
    from aomma.ops import mirror

    if args.uninstall:
        mirror.uninstall()
    elif args.install:
        mirror.install(args.days)
    else:
        mirror.main(args.machine, args.days)


def _run_pull(args: argparse.Namespace) -> None:
    """`aomma pull`."""
    from aomma.ops import remote

    remote.pull(args.path, args.machine)


def _run_jobs(args: argparse.Namespace) -> None:
    """`aomma jobs`."""
    servers = load_config(args.config).comfy
    try:
        if args.once:
            snapshot(servers.all, JOB_LOG)
        else:
            watch(args.url or servers.heavy[0], JOB_LOG)
    except KeyboardInterrupt:
        print()


def _run_dashboard(args: argparse.Namespace) -> None:
    """`aomma dashboard`."""
    try:
        with background.recorded(Path("runs") / "dashboard.pid"):
            serve(load_config(args.config), JOB_LOG, Path("runs"), ["127.0.0.1", *args.host], args.port, LAB_ROOT)
    except KeyboardInterrupt:
        print()


def _run_comfy_forget(args: argparse.Namespace) -> None:
    """`aomma comfy-forget`."""
    from aomma.backends.comfy import forget_logged

    for run in args.runs:
        log = run / "comfy_files.jsonl"
        if not log.exists():
            print(f"{run}: no comfy_files.jsonl")
            continue
        for server, removed in forget_logged(log).items():
            print(f"{run}: {server}: " + ("no /aomma/forget route" if removed < 0 else f"{removed} deleted"))
