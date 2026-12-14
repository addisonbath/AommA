"""The loop's commands: a block started, a proposal registered, tried on dev, confirmed on val, merged by the user.

Each is a thin call into `aomma.loop.harness`, which records every step in the ledger (`loop/ledger.jsonl`). The
audit and the digest have theirs in `bookkeeping` (`loop-audit`, `loop-audit-verdicts`, `loop-digest`).
"""

import argparse
from pathlib import Path


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the loop's commands."""
    from aomma.loop.loopledger import CONDITIONS

    p = sub.add_parser("loop-block-start", help="start the loop's next block, naming its dev and val baselines (score folders) in every condition it builds: its confirming condition and any it guards (dense: dense alone; depth: depth and photo); the first block's are the loop's start")
    for split in ("dev", "val"):
        for condition in CONDITIONS:
            p.add_argument(f"--{split}-{condition}", type=Path, help=f"{split}'s {condition} baseline score folder")
    p.add_argument("--val-venues", type=int, required=True, help="val's venue count (35 today)")
    p.add_argument("--equivalent-by", type=Path, nargs="+", help="when val's baseline was built at another commit "
                   "than dev's: comparisons (e2e-compare folders) showing the two build the same, each covering 0")
    p.set_defaults(run=_run_block_start)
    p = sub.add_parser("loop-condition", help="the user's switch of the confirming condition, between blocks only")
    p.add_argument("condition", choices=CONDITIONS)
    p.add_argument("--reason", required=True)
    p.set_defaults(run=_run_condition)
    p = sub.add_parser("loop-propose", help="register a proposal into the block under way from its registration file (proposals.Registration); written once, its hash in the ledger")
    p.add_argument("registration", type=Path)
    p.set_defaults(run=_run_propose)
    p = sub.add_parser("loop-attempt", help="a proposal's next dev attempt: its round from the template at the commit of branch loop/<id>, started in the background on this Mac (at most 2)")
    p.add_argument("proposal")
    p.set_defaults(run=_run_attempt)
    p = sub.add_parser("loop-dev-verdict", help="dev's verdict on an attempt from its comparisons, one per condition built, into the ledger, then the outcome if decided (the attempt round's last step)")
    p.add_argument("proposal")
    p.add_argument("attempt", type=int)
    for condition in CONDITIONS:
        p.add_argument(f"--{condition}", type=Path, help=f"the {condition} comparison's folder (compare.json)")
    p.set_defaults(run=_run_dev_verdict)
    p = sub.add_parser("loop-val", help="val's round for a dev-accepted proposal, at the commit dev accepted, started in the background on this Mac")
    p.add_argument("proposal")
    p.set_defaults(run=_run_val)
    p = sub.add_parser("loop-val-verdict", help="val's verdict from its one-sided comparison, aggregates only, into the ledger, then the outcome (the val round's last step)")
    p.add_argument("proposal")
    p.add_argument("compare", type=Path, help="the comparison's folder (compare.json)")
    p.set_defaults(run=_run_val_verdict)
    p = sub.add_parser("loop-abandon", help="give up an open proposal whose change cannot be made to work")
    p.add_argument("proposal")
    p.add_argument("--reason", required=True)
    p.set_defaults(run=_run_abandon)
    p = sub.add_parser("loop-block-end", help="once the block's proposals are decided and merged: the round that measures val (and next block's dev) at dev's head in every condition the block builds, started here")
    p.set_defaults(run=_run_block_end)
    p = sub.add_parser("loop-block-close", help="the user's: close the block under way without a verdict, because the pipeline it measures was replaced or is not worth running a block on yet; the next block starts the loop afresh")
    p.add_argument("--reason", required=True)
    p.set_defaults(run=_run_block_close)
    p = sub.add_parser("loop-block-verdict", help="the block's end from its round's comparisons: the stop rule and the photo guard, into the ledger (the block-end round's last step)")
    p.add_argument("out", type=Path, help="the block-end round's folder")
    p.set_defaults(run=_run_block_verdict)
    p = sub.add_parser("loop-measure-change", help="the user's: record a measure change (a protocol number, the spec's rules, a measure's code) in the ledger, between blocks only")
    p.add_argument("what", help='what changed, e.g. "floors_cm.lidar.capped_seen_cm" or "conditions"')
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--reason", required=True)
    p.set_defaults(run=_run_measure_change)
    p = sub.add_parser("loop-drift-check", help="whether code built again matches an earlier build of the same inputs: every accepted score's 95%% interval in each comparison covers 0; exits 1 if not")
    p.add_argument("compare", type=Path, nargs="+", help="comparison folders (compare.json), earlier build first")
    p.set_defaults(run=_run_drift_check)
    p = sub.add_parser("loop-merge", help="the user's merge of an accepted change: branch loop/<id> into dev with its switch on by default, one commit, recorded; refused unless dev and val accepted it")
    p.add_argument("proposal")
    p.set_defaults(run=_run_merge)


def _harness():
    from aomma.loop import harness

    harness.in_project()
    return harness


def _run_block_start(args: argparse.Namespace) -> None:
    h = _harness()
    from aomma.loop.loopledger import CONDITIONS

    given = {split: {c: str(getattr(args, f"{split}_{c}")) for c in CONDITIONS if getattr(args, f"{split}_{c}")}
             for split in ("dev", "val")}
    entry = h.block_start(given["dev"], given["val"], args.val_venues, args.equivalent_by)
    print(f"block {entry.block} started: {entry.size} proposals, confirmed on {entry.condition}"
          + (" (the loop's start)" if entry.loop_start else ""))


def _run_condition(args: argparse.Namespace) -> None:
    entry = _harness().condition_change(args.condition, args.reason)
    print(f"from block {entry.before_block}: confirmed on {entry.new} (was {entry.old})")


def _run_propose(args: argparse.Namespace) -> None:
    entry = _harness().propose(args.registration)
    print(f"{entry.proposal} registered in block {entry.block} ({entry.condition}); its change goes on branch "
          f"loop/{entry.proposal}, then `aomma loop-attempt {entry.proposal}`")


def _run_attempt(args: argparse.Namespace) -> None:
    folder = _harness().attempt(args.proposal)
    print(f"{args.proposal}: attempt round started in {folder}")


def _run_dev_verdict(args: argparse.Namespace) -> None:
    from aomma.loop.loopledger import CONDITIONS

    given = {c: getattr(args, c) for c in CONDITIONS if getattr(args, c) is not None}
    print("\n".join(_harness().dev_verdict(args.proposal, args.attempt, given)))


def _run_val(args: argparse.Namespace) -> None:
    folder = _harness().val(args.proposal)
    print(f"{args.proposal}: val round started in {folder} (its logs give aggregates only)")


def _run_val_verdict(args: argparse.Namespace) -> None:
    print("\n".join(_harness().val_verdict(args.proposal, args.compare)))


def _run_abandon(args: argparse.Namespace) -> None:
    entry = _harness().abandon(args.proposal, args.reason)
    print(f"{entry.proposal} abandoned")


def _run_merge(args: argparse.Namespace) -> None:
    entry = _harness().merge(args.proposal)
    print(f"{entry.proposal} merged into dev as {entry.commit}, its switch on by default")


def _run_block_end(args: argparse.Namespace) -> None:
    folder = _harness().block_end_round()
    print(f"block-end round started in {folder} (val's logs give aggregates only)")


def _run_block_close(args: argparse.Namespace) -> None:
    entry = _harness().close_block(args.reason)
    print(f"block {entry.block} closed: {entry.reason}")


def _run_block_verdict(args: argparse.Namespace) -> None:
    print("\n".join(_harness().block_verdict(args.out)))


def _run_measure_change(args: argparse.Namespace) -> None:
    entry = _harness().measure_change(args.what, args.old, args.new, args.reason)
    print(f"measure change recorded: {entry.what}: {entry.old} -> {entry.new}")


def _run_drift_check(args: argparse.Namespace) -> None:
    from aomma.loop import harness

    ok, lines = harness.no_drift(args.compare)
    print("\n".join(lines))
    print("no drift" if ok else "drift: an interval does not cover 0")
    if not ok:
        raise SystemExit(1)
