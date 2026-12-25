"""Commands that keep the record honest: measure changes, experiment reviews and by-eye verdicts,
the switches each run was built with, the tunables registry, and the failure groups the loop reads.
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from aomma.commands import runs_listed
from aomma.dashboard.dashboard import (
    experiment_status,
    newest_experiment,
    open_actions,
    record_action,
    record_review,
    unreviewed,
)
from aomma.services import LAB_ROOT


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the commands that keep measures, reviews, switches and tunables on record."""
    p = sub.add_parser("measure-change", help="judge a gate's baseline with its measure at an earlier commit and as the code stands, side by side (lab/measures.toml)")
    p.add_argument("gate", help="a gate named in lab/measures.toml, e.g. gate2")
    p.add_argument("--from", dest="since", help="the commit whose measure to compare with (default: the gate's last recorded)")
    p.add_argument("--runs", type=Path, nargs="+", help="runs to judge instead of the gate's baseline")
    p.set_defaults(run=_run_measure_change)
    p = sub.add_parser("measure-record", help="add an agreed measure-change comparison to lab/measures.toml as the gate's newest version")
    p.add_argument("folder", type=Path, help="the comparison's folder, as measure-change printed it")
    p.add_argument("--section", required=True, help="where the experiment notes record the change and its agreement")
    p.add_argument("--why", required=True, help="what changed in the measure and why")
    p.set_defaults(run=_run_measure_record)
    p = sub.add_parser("experiment-status", help="say briefly how an experiment stands: running or not, its trials, and its findings")
    p.add_argument("folder", type=Path, nargs="?", help="an experiment folder (default: the newest)")
    p.add_argument("--unreviewed", action="store_true", help="instead, list the experiments that have ended but not been reviewed")
    p.add_argument("--open", action="store_true", help="instead, list the reviewed experiments whose action is still to be done")
    p.set_defaults(run=_run_experiment_status)
    p = sub.add_parser("experiment-reviewed", help="mark an experiment reviewed, saying whether its findings held and what was done")
    p.add_argument("folder", type=Path)
    p.add_argument("--section", required=True, help="where the experiment notes take it up, e.g. \"14. Why the garage run's poses look wrong\"")
    p.add_argument("--verdict", required=True, help="whether the worker's findings held against the harness's numbers and pictures")
    p.add_argument("--action", required=True, help="what was done because of it: a change, a follow-up experiment, or \"none\" and why")
    p.add_argument("--open", action="store_true", help="the action is decided but not yet done; record it with experiment-acted")
    p.set_defaults(run=_run_experiment_reviewed)
    p = sub.add_parser("experiment-acted", help="record what was done about a reviewed experiment, closing its action")
    p.add_argument("folder", type=Path)
    p.add_argument("--action", required=True, help="what was done: the change or commit, the follow-up started, or the decision taken")
    p.add_argument("--still-open", action="store_true", help="part of the action is still to be done")
    p.set_defaults(run=_run_experiment_acted)
    p = sub.add_parser("eye-ask", help="put something in the dashboard's Review tab for the user's eye (a fix, a gate failure, a report)")
    p.add_argument("spec", type=Path, help='a JSON file: {"kind": "fix|gate|report|round", "title", "question", "text", "source", "meanings": {"pass", "fail", "unsure"}, "marks": [...], '
                   '"groups": [{"label", "pictures": [{"label", "path"}]}]}')
    p.set_defaults(run=_run_eye)
    p = sub.add_parser("eye-round", help="put a round in the Review tab now (finished rounds are added on their own)")
    p.add_argument("folder", type=Path)
    p.add_argument("--change", default="", help="what the change is, in plain words (default: the plan's [eye] change)")
    p.add_argument("--target", action="append", help="a shot the change is meant to fix, e.g. KitchenScan-008 (repeatable)")
    p.add_argument("--question", default="", help="what to judge (default: made from the targets)")
    p.add_argument("--again", action="store_true", help="replace the round's item if it has one and is not yet judged")
    p.add_argument("--first", type=Path, help='a JSON list of {"shot", "build", "look"}: shot builds to put at the top, in order, with what to look for (default: the plan\'s [eye] first)')
    p.set_defaults(run=_run_eye)
    p = sub.add_parser("agreement-pairs", help="the agreement test's blind pairs in the Review tab (loop/agreement.py): post the first pairs a round drew, post the repeats once the first are judged and 24 hours have passed, or collect the answers into the round's verdicts.json; never reads the key")
    p.add_argument("folder", type=Path, help="the round that drew the pairs (its pairs.json)")
    p.add_argument("action", choices=("post", "repeats", "collect"))
    p.set_defaults(run=_run_agreement_pairs)
    p = sub.add_parser("eye-verdicts", help="the user's verdicts from the Review tab not yet read, oldest first; marks them read")
    p.add_argument("--peek", action="store_true", help="do not mark them read")
    p.add_argument("--waiting", action="store_true", help="instead, list the items still waiting for the user")
    p.set_defaults(run=_run_eye)
    p = sub.add_parser("switches-check", help="whether each run was last built with an arm's switches (today's defaults, with the named changes on); exits 1 on any difference")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--runs-from", type=Path, action="append", default=[],
                   help="also check the run folders listed in this file, one a line (an earlier round's import log)")
    p.add_argument("--expect", default="", help="comma-separated changes the arm has on, as lab/with.py names them (none: today's defaults)")
    p.set_defaults(run=_run_switches_check)
    p = sub.add_parser("vlm-check", help="whether one model under one Ollama version answered every given run's asks (those reused from a baseline aside), as two arms must have been to be compared: a rebuild repeats exactly only then; exits 1 otherwise")
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--runs-from", type=Path, action="append", default=[],
                   help="also the run folders listed in this file, one a line (a round's copy or import log)")
    p.set_defaults(run=_run_vlm_check)
    p = sub.add_parser("tunables", help="what the agent loop may change: every pipeline constant, setting and switch, against config/tunables.json; exits 1 on drift")
    p.add_argument("--write", action="store_true", help="write the registry again from the code (puts any change in the diff)")
    p.add_argument("--list", action="store_true", help="print every tunable with its value and reason")
    p.set_defaults(run=_run_tunables)
    p = sub.add_parser("loop-groups", help="the failure groups of an e2e-score folder (failures.py): each cell (the part's kind, how it is wrong) ranked by the centimetres of the score it accounts for, per source, condition and reference; writes <folder>/groups.json")
    p.add_argument("folder", type=Path)
    p.add_argument("--whole", action="store_true", help="the whole view's cells, not the seen variant's (which acceptance leads on)")
    p.add_argument("--top", type=int, default=12)
    p.set_defaults(run=_run_loop_groups)
    p = sub.add_parser("loop-audit", help="draw a decided proposal's audit (auditdraw.py) and, if drawn, put its three dev venues in the Review tab, before and after; appends the draw to the ledger")
    p.add_argument("proposal")
    p.set_defaults(run=_run_loop_audit)
    p = sub.add_parser("loop-audit-verdicts", help="the audit verdicts given in the Review tab into the ledger, then each audit's finding (reopen, passed, wrong rejection) and the visibility check")
    p.set_defaults(run=_run_loop_audit_verdicts)
    p = sub.add_parser("loop-digest", help="the loop's week from the ledger (digest.py): what was proposed and decided, what waits for the user, the failure groups; writes loop/digest-<date>.md and puts it in the Review tab")
    p.add_argument("--end", help='the week\'s last moment, "YYYY-MM-DD HH:MM:SS" (default: now)')
    p.add_argument("--no-review", action="store_true", help="write the file only, not a Review tab item")
    p.set_defaults(run=_run_loop_digest)


def _run_measure_change(args: argparse.Namespace) -> None:
    """`aomma measure-change`."""
    from aomma.loop import measures

    folder = measures.compare(args.gate, args.since, args.runs)
    print((folder / "compare.txt").read_text(), end="")
    print(f"-> {folder}/compare.txt; once agreed: aomma measure-record {folder} --section ... --why ...")


def _run_measure_record(args: argparse.Namespace) -> None:
    """`aomma measure-record`."""
    from aomma.loop import measures

    entry = measures.record(args.folder, args.section, args.why)
    print(f"recorded in {measures.LEDGER}: {entry['commit'][:12]}, {entry['after_pass']} of {entry['after_of']} pass; commit the ledger")


def _run_experiment_status(args: argparse.Namespace) -> None:
    """`aomma experiment-status`."""
    if args.unreviewed:
        print(unreviewed(LAB_ROOT))
    elif args.open:
        print(open_actions(LAB_ROOT))
    else:
        print(experiment_status(args.folder or newest_experiment(LAB_ROOT)))


def _run_experiment_reviewed(args: argparse.Namespace) -> None:
    """`aomma experiment-reviewed`."""
    record_review(args.folder, args.section, args.verdict, args.action, args.open)
    print(experiment_status(args.folder))


def _run_experiment_acted(args: argparse.Namespace) -> None:
    """`aomma experiment-acted`."""
    record_action(args.folder, args.action, args.still_open)
    print(experiment_status(args.folder))


def _run_eye(args: argparse.Namespace) -> None:
    """`aomma eye-ask / eye-round / eye-verdicts`."""
    from aomma.dashboard import eye

    root = Path("eye")
    if args.command == "eye-ask":
        spec = json.loads(args.spec.read_text())
        print(eye.ask(root, spec["kind"], spec["title"], spec["question"], spec.get("text", ""),
                      spec.get("groups"), spec.get("source", ""), change=spec.get("change", ""),
                      meanings=spec.get("meanings"), marks=spec.get("marks")))
    elif args.command == "eye-round":
        item = root / f"round-{args.folder.name}"
        if args.again and item.is_dir():
            if (item / "verdict.json").is_file():
                raise SystemExit(f"{item} is already judged; not replaced")
            shutil.rmtree(item)
        first = json.loads(args.first.read_text()) if args.first else None
        print(eye.from_round(root, args.folder, args.change, args.target, args.question, first=first))
    elif args.waiting:
        for item in eye.items(root):
            if not item["verdict"]:
                print(f"{item['id']}  ({item['kind']}) {item['title']}")
    else:
        for record in eye.unread(root, mark=not args.peek):
            print(f"{datetime.fromtimestamp(record['at']):%d %b %H:%M}  {record['verdict'].upper():6} {record['id']}"
                  + (f"\n    {record['note']}" if record["note"] else "")
                  + "".join(f"\n    [{n['shot']} / {n['picture']}] {n['note']}" for n in record.get("pictures", [])))


def _run_agreement_pairs(args: argparse.Namespace) -> None:
    """`aomma agreement-pairs`."""
    from aomma.loop import agreement

    root = Path("eye")
    if args.action == "collect":
        found = agreement.collect(args.folder, root)
        answered = found["answers"]
        first = sum(1 for k, v in answered.items() if "of" not in v)
        print(f"{first} of {found['first']} first pairs and {len(answered) - first} of {found['repeats']} repeats "
              f"answered; written to {args.folder / agreement.VERDICTS}")
        return
    made = agreement.post(args.folder, root, "first" if args.action == "post" else "repeats")
    print(f"{len(made)} pairs put in the Review tab" + (f": {made[0]} to {made[-1]}" if made else " (all already there)"))


def _run_switches_check(args: argparse.Namespace) -> None:
    """`aomma switches-check`."""
    from aomma.loop import switches

    names = [n for n in args.expect.split(",") if n]
    args.runs = [*args.runs, *runs_listed(args.runs_from)]
    if not args.runs:
        raise SystemExit("no runs to check")
    problems = switches.check(args.runs, names)
    print("\n".join(problems) if problems else
          f"{len(args.runs)} runs built with {', '.join(names) or 'today' + chr(39) + 's defaults'}, as expected")
    if problems:
        raise SystemExit(f"{len(problems)} switch differences in {len({p.split(':')[0] for p in problems})} runs")


def _run_vlm_check(args: argparse.Namespace) -> None:
    """`aomma vlm-check`."""
    from collections import Counter

    from aomma.vlm import asks

    runs = [*args.runs, *runs_listed(args.runs_from)]
    if not runs:
        raise SystemExit("no runs to check")
    answered = [asks.answered_by(run) for run in runs]
    counts = Counter(tuple(pair) for pairs in answered for pair in pairs)
    for (model, version), n in sorted(counts.items()):
        print(f"{model} under Ollama {version or '(none recorded)'}: answered asks in {n} runs")
    if silent := sum(1 for pairs in answered if not pairs):
        print(f"{silent} runs with no ask the model answered (all reused from a baseline, or none recorded)")
    if asks.mixed(answered):
        raise SystemExit(f"{len(counts)} models or Ollama versions answered these {len(runs)} runs: compare only arms "
                         f"one answered, or build the baseline again")
    print(f"{len(runs)} runs: one model under one Ollama version answered every ask the model was asked")


def _run_tunables(args: argparse.Namespace) -> None:
    """`aomma tunables`."""
    from aomma.loop import tunables

    current = tunables.discover()
    if args.write:
        tunables.write(current)
        print(f"{len(current)} tunables -> {tunables.REGISTRY}")
    elif args.list:
        for t in current:
            print(f"{t.name} = {t.value} ({t.kind})" + (f"\n    {t.reason}" if t.reason else "\n    (no reason given)"))
    else:
        drifted = tunables.drift(tunables.load(), current)
        print("\n".join(drifted) if drifted else f"{len(current)} tunables, as registered")
        if drifted:
            raise SystemExit(f"{len(drifted)} differences from {tunables.REGISTRY}; `aomma tunables --write` once agreed")


def _run_loop_groups(args: argparse.Namespace) -> None:
    """`aomma loop-groups`."""
    from aomma.scoring import failures

    found = failures.group_folder(args.folder, seen=not args.whole)
    name = "groups-whole.json" if args.whole else "groups.json"
    (args.folder / name).write_text(json.dumps(found, indent=1) + "\n")
    print(failures.describe_folder(found, args.top))


def _now_and_commit() -> tuple[str, str]:
    from aomma.ops import rounds

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S"), rounds._git(Path("."), "rev-parse", "--short", "HEAD").strip()


def _run_loop_audit(args: argparse.Namespace) -> None:
    """`aomma loop-audit`: the draw the harness makes on its own once a proposal is decided, run by hand."""
    from aomma.loop import harness

    harness.in_project()
    print(f"{args.proposal}: " + "; ".join(harness.audit_drawn(args.proposal)))


def _run_loop_audit_verdicts(args: argparse.Namespace) -> None:
    """`aomma loop-audit-verdicts`."""
    from aomma.loop import audit, loopledger

    entries = loopledger.read()
    at, commit = _now_and_commit()
    new = audit.verdicts_from_eye(Path("eye"), entries, commit, at)
    for verdict in new:
        loopledger.append(verdict)
    entries = loopledger.read()
    print(f"{len(new)} verdicts recorded")
    for t in audit.tallies(entries):
        print(f"{t.proposal} ({t.result}): {t.finding}; " +
              ", ".join(f"{v} {t.verdicts.get(v, 'waiting')}" for v in t.venues))
    message = audit.visibility_check(entries)
    if message:
        print(message)


def _run_loop_digest(args: argparse.Namespace) -> None:
    """`aomma loop-digest`."""
    from aomma.dashboard import eye
    from aomma.loop import digest, loopledger

    end = datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S") if args.end else datetime.now().replace(microsecond=0)
    path = digest.write(loopledger.read(), end)
    print(path.read_text(), end="")
    if not args.no_review:
        item = f"digest-{end:%Y-%m-%d}"
        if (Path("eye") / item).exists():
            print(f"-> {path}; {item} is already in the Review tab")
            return
        eye.ask(Path("eye"), "digest", f"The loop's week to {end:%d %b}", "Anything here to act on?",
                text=path.read_text(), source=str(path), item_id=item)
        print(f"-> {path}; in the Review tab as {item}")
