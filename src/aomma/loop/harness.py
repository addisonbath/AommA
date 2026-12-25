"""The loop's harness: the steps that move a proposal from registration to merge, each writing the ledger.

Pieces 3 and 4 (`proposals`, `blocks`) decide; this module does what their decisions call for and records it, so the
`aomma loop-*` commands stay thin. What the user decided on 8 December shapes it:

- The loop's rounds run on this Mac only. The ledger lives here, and each round's last step writes its verdict into
  it; jai only answers VLM asks. Val is held out and runs here anyway, and a build here is as fast as on jai.
- A proposal's change is committed behind a switch, off by default, on branch `loop/<id>` (its worktree
  `../aomma-loop-<id>`). An attempt pins that branch's commit, so the round tests exactly the committed change; the
  round's plan is kept in its own round.json, so the harness commits nothing on its own.
- `loop-merge`, run by the user, merges the branch into `dev` and turns the switch on by default in one commit, and
  records it.

Every command runs from the project's main checkout, where the ledger, the registrations and the Review tab live; a
round runs there too, whichever commit it pins. Elsewhere a command is refused, not redirected: the ledger is tracked
in git, so every worktree holds a stale copy of it, and a command run in a proposal's worktree would otherwise write
that copy unseen. A round's verdict step runs the pinned commit's code, whose `CODE_ROOT` is that commit's checkout,
so paths here go by the working folder, and git by it too.
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from aomma.loop import acceptance, baseline, blocks, flips, loopledger, proposals, switches
from aomma.loop.loopledger import Attempt, DevVerdict, Entry, Merged, Outcome, Registered

PLANS = Path("lab") / "loop-plans"  # the round plans the harness writes, kept beside their rounds' own copies


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _git(*arguments: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", "-C", str(cwd or Path.cwd()), *arguments], capture_output=True, text=True,
                          check=True).stdout


def head() -> str:
    return _git("rev-parse", "--short", "HEAD").strip()


def main_checkout() -> Path:
    """The repository's main checkout: the folder holding the git store every worktree shares."""
    try:
        common = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    except subprocess.CalledProcessError:
        raise SystemExit("not in a checkout of the project: run the loop's commands from its main checkout") from None
    return common.parent


def in_project() -> None:
    """Refuse to run anywhere but the top of the main checkout (not a worktree, not a subfolder), naming it."""
    main = main_checkout()
    if Path.cwd().resolve() != main.resolve():
        raise SystemExit(f"run the loop's commands from the project's main checkout, {main}, not {Path.cwd()}")


def branch(proposal: str) -> str:
    return f"loop/{proposal}"


def branch_commit(proposal: str) -> str:
    """The commit of the proposal's branch, refused while its worktree has code not committed (it would not be in the
    round)."""
    name = branch(proposal)
    try:
        commit = _git("rev-parse", "--verify", f"refs/heads/{name}").strip()
    except subprocess.CalledProcessError:
        raise SystemExit(f"no branch {name}: commit the change behind its switch there first") from None
    listing = _git("worktree", "list", "--porcelain")
    for block in listing.split("\n\n"):
        if f"branch refs/heads/{name}" in block:
            folder = Path(block.splitlines()[0].removeprefix("worktree "))
            from aomma.ops.rounds import CODE_PATHS

            changed = _git("status", "--porcelain", "--", *CODE_PATHS, cwd=folder).splitlines()
            if changed:
                raise SystemExit(f"{folder} has code not committed:\n  " + "\n  ".join(changed))
    return commit


# What a proposal's branch may not change: what judges it, and what it is given. An attempt's round runs at the
# branch's commit, so its comparison (and the form check inside it), its verdict and the round runner are the branch's
# own code; a branch that edited them would grade itself. The scorers, references and judges; the loop's code (but
# the switch list, where a proposal adds its switch); the round runner and the commands an attempt's steps call to
# compare and decide; what a run is given and the splits (`data/`, `datasets/`); the arm's switch setter; the
# protocol's numbers, the ledger and the specs. Prefixes end in "/".
JUDGE_PATHS = (
    "src/aomma/scoring/",
    "src/aomma/references/",
    "src/aomma/judges/",
    "src/aomma/loop/",
    "src/aomma/ops/",
    "src/aomma/data/",
    "src/aomma/commands/scoring.py",
    "src/aomma/commands/loop.py",
    "src/aomma/cli.py",
    "datasets/",
    "lab/with.py",
    "config/protocol.json",
    "loop/",
    "specs/",
)
JUDGE_EXCEPTIONS = ("src/aomma/loop/switches.py",)


def touches_judge(path: str) -> bool:
    """Whether a proposal's branch changing `path` would change what judges it (`JUDGE_PATHS`)."""
    if path in JUDGE_EXCEPTIONS:
        return False
    return any(path.startswith(j) if j.endswith("/") else path == j for j in JUDGE_PATHS)


def _check_judges(proposal: str, commit: str) -> None:
    """Refuse a round at `commit` when the branch, since it left dev, changed anything that judges it."""
    changed = _git("diff", "--name-only", "--no-renames", baseline.fork_point(commit), commit).split()
    touched = [p for p in changed if touches_judge(p)]
    if touched:
        raise SystemExit(f"{branch(proposal)} changes what judges it, which only the harness's owner may change: "
                         + ", ".join(touched[:8]) + (f" and {len(touched) - 8} more" if len(touched) > 8 else ""))


def _append(entry: Entry) -> Entry:
    loopledger.append(entry)
    return entry


def propose(registration_path: Path) -> Registered:
    """Register a proposal into the block under way, from the agent's registration file (`proposals.Registration`).
    A comeback names the proposal it revives, whose latest outcome must be a re-proposable rejection."""
    entries = loopledger.read()
    block = blocks.current_block(entries)
    if block is None:
        raise SystemExit("no block under way: `aomma loop-block-start` first")
    if blocks.block_full(entries):
        raise SystemExit(f"block {block.block} has its {block.size} proposals decided: end it first")
    registration = proposals.Registration.model_validate_json(registration_path.read_text())
    if registration.revives:
        revived = [e for e in entries if isinstance(e, Outcome) and e.proposal == registration.revives]
        if not revived or revived[-1].result != "rejected" or not revived[-1].reproposable:
            raise SystemExit(f"{registration.revives} is not a re-proposable rejection")
    if any(isinstance(e, Registered) and e.proposal == registration.id for e in entries):
        raise SystemExit(f"{registration.id} is registered already; a comeback takes a new id and `revives`")
    entry = proposals.register(registration, block.block, block.condition, head(), now())
    return _append(entry)


def _start(plan_text: str, name: str, commit: str | None) -> Path:
    """Write a plan, prepare its round pinned at `commit` (None: the checkout's head), and start it in the background;
    returns its folder."""
    from aomma.ops import rounds

    PLANS.mkdir(parents=True, exist_ok=True)
    plan = PLANS / f"{name}.toml"
    plan.write_text(plan_text)
    folder = rounds.prepare(plan, commit=commit)
    # `aomma round` goes to the background on its own.
    subprocess.run(["uv", "run", "aomma", "round", str(folder)], check=True)
    return folder


def attempt(proposal: str, environment: dict | None = None) -> Path:
    """The proposal's next dev attempt: its round from the template, at its branch's commit, started; returns the
    round's folder. The `Attempt` entry records that commit, which val later reruns if dev accepts."""
    entries = loopledger.read()
    entry = proposals.registered(entries, proposal)
    number = proposals.next_attempt(entries, proposal)
    block = blocks.current_block(entries)
    if block is None or block.block != entry.block:
        raise SystemExit(f"{proposal} belongs to block {entry.block}, which is not under way")
    commit = branch_commit(proposal)
    _check_judges(proposal, commit)
    _check_baseline(block, commit, block.dev_commit, environment)
    # A new switch is defined on the proposal's branch, not on dev: look for it in the branch's own switch list.
    known = _git("show", f"{commit}:src/aomma/loop/switches.py")
    if f'"{entry.change.name}":' not in known:
        raise SystemExit(f"{branch(proposal)} defines no change {entry.change.name!r} in switches.CHANGES")
    plan = proposals.attempt_plan(entry, number, block.dev_baseline_folders)
    folder = _start(plan, f"{proposal}-dev-{number}", commit)
    _append(Attempt(at=now(), commit=commit[:12], proposal=proposal, number=number, round_folder=str(folder)))
    return folder


def _compare(folder: Path) -> dict:
    return json.loads((Path(folder) / "compare.json").read_text())


def _decide(proposal: str) -> list[str]:
    """After a verdict: the outcome if the verdicts now decide one (appended), its audit drawn, and what comes next,
    as lines to print."""
    entries = loopledger.read()
    said = []
    outcome = proposals.outcome(entries, proposal, head(), now())
    if outcome is None:
        devs = [e for e in entries if isinstance(e, DevVerdict) and e.proposal == proposal]
        if devs and devs[-1].accepted:
            said.append(f"dev accepted: next `aomma loop-val {proposal}` (val, on this Mac)")
        elif devs and devs[-1].accepted is False:
            said.append(f"dev rejected attempt {devs[-1].attempt}: a second attempt may follow a fix "
                        f"(`aomma loop-attempt {proposal}`), or `aomma loop-abandon {proposal}`")
        else:
            said.append("undecided: a protocol number is not set")
        return said
    _append(outcome)
    said.append(f"outcome: {outcome.result} ({outcome.reason})")
    said += audit_drawn(proposal)
    entries = loopledger.read()
    if proposals.may_merge(entries, proposal):
        said.append(f"for the user: `aomma loop-merge {proposal}`")
    for check in (proposals.budget_check(entries), blocks.growth_due(entries)):
        if check:
            said.append(check)
    if blocks.block_full(entries):
        said.append("the block's proposals are all decided: its end is next (val in every condition built)")
    return said


def change_described(entries: list[Entry], proposal: str) -> str:
    """What the proposal's change does, in plain words, for the audit's page: its latest attempt commit's subject, with
    the switch named at its end left off (the page names it). The subject says what the change does, not that it
    helps, so it tells the eye where to look without telling it what to see; "" if it cannot be read."""
    attempts = [e for e in entries if isinstance(e, Attempt) and e.proposal == proposal]
    if not attempts:
        return ""
    try:
        subject = _git("log", "-1", "--format=%s", attempts[-1].commit).strip()
    except subprocess.CalledProcessError:
        return ""
    return re.sub(r"\s*\(switch [^)]*\)$", "", subject)


def audit_drawn(proposal: str) -> list[str]:
    """Draw the decided proposal's audit and, if drawn, put its venues in the Review tab."""
    from aomma.loop import audit, auditdraw

    entries = loopledger.read()
    found = audit.arms(entries, proposal)
    drawn = auditdraw.draw(entries, proposal, found.dev_venues, found.target_venues, head(), now())
    _due, why = auditdraw.due(entries, proposal)
    if drawn is None:
        return [f"not audited ({why})"]
    _append(drawn)
    reg = next(e for e in entries if isinstance(e, Registered) and e.proposal == proposal)
    described = change_described(entries, proposal)
    for venue in drawn.venues:
        audit.page(Path("eye"), proposal, venue, found.before, found.after, Path("runs"),
                   f"{reg.change.kind} {reg.change.name}", Path("lab") / "loop-audit" / proposal, described)
    return [f"audited ({why}): {len(drawn.venues)} dev venues in the Review tab"]


def dev_verdict(proposal: str, attempt_number: int, compare_folders: dict[str, Path]) -> list[str]:
    """Dev's verdict on an attempt from its two comparisons, appended, then what follows (`_decide`). It decides on
    each comparison with VLM flips left out (`flips`, written beside it as `<folder>-flip-free`); the full comparisons'
    verdict is recorded with it."""
    entries = loopledger.read()
    full = {condition: _compare(folder) for condition, folder in compare_folders.items()}
    free = {condition: flips.flip_free(folder, Path(f"{folder}-flip-free")) if condition in flips.LEAVE_OUT
            else full[condition] for condition, folder in compare_folders.items()}
    verdict = proposals.dev_verdict(entries, proposal, attempt_number, free, acceptance.load(), head(), now(), full)
    verdict.minutes = _round_minutes(next(iter(compare_folders.values())).parent)
    _append(verdict)
    word = {True: "accepted", False: "rejected", None: "undecided"}
    lines = [f"dev, attempt {attempt_number}: {word[verdict.accepted]}"
             + (f" ({', '.join(verdict.failed)})" if verdict.failed else "")
             + f"; {', '.join(f'{c} {n}' for c, n in verdict.dropped.items())} flipped inputs left out"
             + (f"; the attempt took {verdict.minutes:.0f} min" if verdict.minutes is not None else "")]
    if verdict.full_accepted != verdict.accepted:
        lines.append(f"  with every input it would be {word[verdict.full_accepted]}"
                     + (f" ({', '.join(verdict.full_failed)})" if verdict.full_failed else ""))
    return lines + _decide(proposal) + _flip_report(compare_folders)


def _round_minutes(folder: Path) -> float | None:
    """How long the round in `folder` spent running its steps, in minutes: each step's span, from its first item's
    start to its last item's end (now, for the step still running, this verdict's), summed; None if unknown.

    Not the round's start to now: a round may wait for the VLM's turn before its first step and be paused between
    steps for a higher-priority round, and neither is the change's time; nor would a verdict run again by hand later
    be. Within a step the span is wall time, so items built side by side are not counted twice."""
    try:
        steps = json.loads((folder / "round.json").read_text())["steps"]
    except (OSError, KeyError, ValueError):
        return None
    now_s = datetime.strptime(now(), "%Y-%m-%d %H:%M:%S").timestamp()
    total, any_step = 0.0, False
    for step in steps:
        spans = [(float(i["started"]), float(i.get("finished") or now_s)) for i in step.get("items") or []
                 if i.get("started")]
        if spans:
            total += max(end for _, end in spans) - min(start for start, _ in spans)
            any_step = True
    return round(total / 60, 1) if any_step else None


def _flip_report(compare_folders: dict[str, Path]) -> list[str]:
    """Per condition, the inputs the attempt moved and whether the VLM's replies did (`flips`): read beside the
    verdict."""
    lines = []
    for condition, folder in compare_folders.items():
        try:
            lines += [f"{condition}: " + line if i == 0 else line for i, line in enumerate(flips.report(folder))]
        except (OSError, KeyError, ValueError) as error:
            lines.append(f"{condition}: no flip report ({error})")
    return lines


def val(proposal: str, environment: dict | None = None) -> Path:
    """Val's round for a dev-accepted proposal: the confirming condition, at the commit dev accepted, started here."""
    entries = loopledger.read()
    entry = proposals.registered(entries, proposal)
    accepted = [e for e in entries if isinstance(e, DevVerdict) and e.proposal == proposal and e.accepted]
    if not accepted:
        raise SystemExit(f"{proposal}: val runs only after a dev accept")
    if any(isinstance(e, loopledger.ValVerdict) and e.proposal == proposal for e in entries):
        raise SystemExit(f"{proposal} has its val verdict")
    tried = next(e for e in entries if isinstance(e, Attempt) and e.proposal == proposal
                 and e.number == accepted[-1].attempt)
    block = blocks.current_block(entries)
    if block is None or block.block != entry.block:
        raise SystemExit(f"{proposal} belongs to block {entry.block}, which is not under way")
    plan = proposals.val_plan(entry, block.val_baseline_folders[entry.condition])
    commit = _git("rev-parse", tried.commit).strip()
    _check_judges(proposal, commit)
    # Val's baseline is held to dev's commit when the block showed the two build the same.
    _check_baseline(block, commit, block.dev_commit if block.equivalent_by else block.val_commit, environment)
    return _start(plan, f"{proposal}-val", commit)


def val_verdict(proposal: str, compare_folder: Path) -> list[str]:
    """Val's verdict from its one-sided comparison (aggregates only), appended, then what follows."""
    entries = loopledger.read()
    verdict = proposals.val_verdict(entries, proposal, _compare(compare_folder), acceptance.load(), head(), now())
    _append(verdict)
    state = {True: "confirmed", False: "not confirmed", None: "undecided"}[verdict.accepted]
    return [f"val: {state}"] + _decide(proposal)


def abandon(proposal: str, reason: str) -> Outcome:
    """Give up a proposal still open (its change cannot be made to work): an outcome of its own, counted apart from
    rejections."""
    entries = loopledger.read()
    proposals.registered(entries, proposal)
    if any(isinstance(e, Outcome) and e.proposal == proposal for e in entries):
        raise SystemExit(f"{proposal} has an outcome")
    return _append(Outcome(at=now(), commit=head(), proposal=proposal, result="abandoned", reason=reason))


def close_block(reason: str) -> loopledger.BlockClosed:
    """Close the block under way without a verdict: the user's decision when the pipeline it measures is replaced
    (`blocks.block_close`)."""
    try:
        return _append(blocks.block_close(loopledger.read(), reason, head(), now()))
    except ValueError as error:
        raise SystemExit(str(error)) from None


_FLAG = r"^({attr}\s*(?::\s*bool)?\s*=\s*)(True|False)\b"


def flip_default(change: str, root: Path | None = None) -> list[Path]:
    """Set the switches `change` names (`switches.CHANGES`) to that value as the code's default, in their source files;
    returns the files changed. Refused unless each is one `NAME = True|False` line."""
    root = root or Path.cwd()
    changed = []
    for qualified, value in switches.CHANGES[change].items():
        s = switches.SWITCHES[qualified]
        path = root / s.source
        text = path.read_text()
        pattern = re.compile(_FLAG.format(attr=re.escape(s.attr)), re.MULTILINE)
        if len(pattern.findall(text)) != 1:
            raise SystemExit(f"{path}: expected one `{s.attr} = True|False` line")
        path.write_text(pattern.sub(lambda m: m.group(1) + str(value), text))
        changed.append(path)
    return changed


def merge(proposal: str) -> Merged:
    """The user's merge of an accepted change: its branch merged into `dev` and its switch on by default, in one
    commit, recorded in the ledger. Refused unless the ledger says dev and val accepted it and it is not merged."""
    entries = loopledger.read()
    if not proposals.may_merge(entries, proposal):
        raise SystemExit(f"{proposal}: not mergeable (it needs an accepted outcome with dev and val verdicts, once)")
    # Accepted changes are merged at the block's boundary (the user, 8 Dec): merged mid-block, a switch turned on by
    # default would make dev differ from the block's baseline, and every later attempt in the block would be refused.
    block = blocks.current_block(entries)
    if block is None or proposals.registered(entries, proposal).block != block.block or not blocks.block_full(entries):
        raise SystemExit(f"{proposal}: merged once its block's proposals are all decided, before the block-end round")
    if _git("rev-parse", "--abbrev-ref", "HEAD").strip() != "dev":
        raise SystemExit("merge from dev")
    from aomma.ops.rounds import CODE_PATHS

    if _git("status", "--porcelain", "--", *CODE_PATHS).strip():
        raise SystemExit("dev has code not committed: commit or put it aside first")
    entry = proposals.registered(entries, proposal)
    name = branch(proposal)
    # The ledger and the registrations are written by the harness on dev only; a branch's copy is stale.
    touched = _git("diff", "--name-only", f"HEAD...{name}", "--", "loop").split()
    if touched:
        raise SystemExit(f"{name} changes the loop's record, which only the harness writes: " + ", ".join(touched))
    try:
        _git("merge", "--no-ff", "--no-commit", name)
    except subprocess.CalledProcessError as error:
        subprocess.run(["git", "merge", "--abort"], capture_output=True)
        raise SystemExit(f"{name} does not merge cleanly into dev; nothing changed:\n{error.stderr}") from None
    # The branch may define the switch it adds: read the switch list as merged, not as this process loaded it.
    importlib.reload(switches)
    changed = flip_default(entry.change.name)
    _git("add", *map(str, changed))
    _git("commit", "-q", "-m", f"Merge {name}: {entry.change.name} on by default (loop, accepted on dev and val)\n\n"
         f"Merged by the user with `aomma loop-merge {proposal}`; the ledger records dev's and val's verdicts.")
    return _append(Merged(at=now(), commit=head(), proposal=proposal, branch=name))


def _one_commit(folders: dict[str, str], name: str) -> str:
    commits = {baseline.commit_of(Path(f)) for f in folders.values()}
    if len(commits) != 1:
        raise SystemExit(f"{name}'s baselines were built at different commits: {sorted(c[:12] for c in commits)}")
    return commits.pop()


def block_start(dev: dict[str, str], val_folders: dict[str, str], val_venues: int,
                equivalent_by: list[Path] | None = None, environment: dict | None = None) -> loopledger.BlockStart:
    """The next block, recording its baselines' commits and the model servers now, refused sooner than `block_days`
    after the last block's start (unless that block was closed: its pipeline replaced, it measured nothing the next
    builds on, and the pace bounds tries against val, of which a closed block made none it keeps), or while a number of the protocol it reads is unset (`acceptance.unset`). Val's
    baseline built at another
    commit than dev's, with build-relevant changes between them, needs comparisons showing the two build the same
    (`equivalent_by`, each passing `no_drift`)."""
    entries = loopledger.read()
    protocol = acceptance.load()
    condition = blocks.next_condition(entries)
    missing = acceptance.unset(protocol, condition)
    if missing:
        raise SystemExit(f"a block confirmed in {condition} reads numbers not set in config/protocol.json: "
                         f"{', '.join(missing)}; the user sets them (a measure change) first")
    days = protocol.block_days
    started = [e for e in entries if isinstance(e, loopledger.BlockStart)]
    if days and started and not blocks._closed_last(entries):
        since = datetime.strptime(now(), "%Y-%m-%d %H:%M:%S") - datetime.strptime(started[-1].at, "%Y-%m-%d %H:%M:%S")
        if since.total_seconds() < days * 86400:
            raise SystemExit(f"block {started[-1].block} started {started[-1].at}: a block starts at most every "
                             f"{days} days (config/protocol.json, block_days)")
    dev_commit, val_commit = _one_commit(dev, "dev"), _one_commit(val_folders, "val")
    between = baseline.changed(val_commit, dev_commit) if val_commit != dev_commit else []
    if between:
        if not equivalent_by:
            raise SystemExit(f"val's baseline ({val_commit[:12]}) and dev's ({dev_commit[:12]}) differ in "
                             f"{len(between)} build-relevant files, e.g. {between[:3]}: give the comparisons that "
                             "show they build the same (--equivalent-by), or rebuild val")
        ok, lines = no_drift(equivalent_by)
        if not ok:
            raise SystemExit("the comparisons given show drift:\n" + "\n".join(lines))
    if environment is None:
        from aomma.config import load_config

        environment = baseline.environment(load_config())
    return _append(blocks.block_start(entries, dev, val_folders, val_venues, head(), now(), dev_commit=dev_commit,
                                      val_commit=val_commit,
                                      equivalent_by=[str(p) for p in equivalent_by or []] if between else [],
                                      environment=environment))


def _check_baseline(block: loopledger.BlockStart, commit: str, against: str | None, environment: dict | None) -> None:
    """Refuse to build an arm at `commit` against the block's baseline built at `against` when anything a build
    reads changed between that baseline and where the arm's branch left dev, or the model servers differ."""
    if against:
        moved = baseline.changed(against, baseline.fork_point(commit))
        if moved:
            raise SystemExit(f"since the block's baseline ({against[:12]}) dev changed {len(moved)} build-relevant "
                             f"files before this branch left it, e.g. {moved[:3]}: the baseline no longer stands for "
                             "it. Branch from the baseline's commit, or start a new block with a new baseline")
    if block.environment:
        if environment is None:
            from aomma.config import load_config

            environment = baseline.environment(load_config())
        differences = baseline.environment_differences(block.environment, environment)
        if differences:
            raise SystemExit("the model servers differ from the block's baseline:\n" + "\n".join(differences))


def condition_change(new: str, reason: str) -> loopledger.ConditionChange:
    entries = loopledger.read()
    return _append(blocks.condition_change(entries, new, reason, head(), now()))


def block_end_round() -> Path:
    """The round that ends the block under way, at dev's head, started here; refused off dev, since the block's
    changes are measured as merged there."""
    if _git("rev-parse", "--abbrev-ref", "HEAD").strip() != "dev":
        raise SystemExit("a block ends on dev, where its accepted changes are merged")
    entries = loopledger.read()
    block = blocks.current_block(entries)
    if block is not None:
        waiting = [p for p in blocks.decided_in(entries, block.block) if proposals.may_merge(entries, p)]
        if waiting:
            raise SystemExit("the block ends with its accepted changes merged: `aomma loop-merge` "
                             + ", ".join(waiting))
    try:
        plan = blocks.end_plan(entries)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    block = blocks.current_block(entries)
    return _start(plan, f"block-{block.block}-end", None)


def _scores(comparison: dict, protocol: acceptance.Protocol) -> dict[str, loopledger.Score]:
    return {score: loopledger.Score.from_comparison(comparison[f"{protocol.accept_source}/{score}"])
            for score in protocol.accept_on if "venues" in comparison.get(f"{protocol.accept_source}/{score}", {})}


def block_verdict(out: Path) -> list[str]:
    """The block's end from its round's comparisons: the stop rule on the protocol's first accepted score in the
    confirming condition, with val's noise from the protocol, and the guard on the guarded condition where there is
    one; appended, with what follows."""
    entries = loopledger.read()
    block = blocks.current_block(entries)
    if block is None:
        raise SystemExit("no block under way")
    protocol = acceptance.load()
    noise = protocol.val_noise_cm.get(block.condition)
    if noise is None:
        raise SystemExit(f"val's noise on {block.condition} is not set (config/protocol.json, val_noise_cm): the user "
                         f"sets it; then `aomma loop-block-verdict {out}` again")
    score = protocol.accept_on[0]
    guard = ({name: _scores(_compare(out / f"guard-{name}"), protocol) for name in ("block-start", "loop-start")}
             if loopledger.GUARDS[block.condition] else {})
    entry = blocks.block_end(entries, _scores(_compare(out / "val-change"), protocol), noise, guard, score, head(),
                             now())
    _append(entry)
    val_gain = -entry.val_change[score].mean_cm
    said = [f"block {entry.block}: {entry.decision}; val {val_gain:+.2f} cm on {score} against dev's summed "
            f"{sum(entry.dev_gains_cm):+.2f} (ratio {entry.ratio}), noise {noise} cm; "
            + (f"guard {'passed' if entry.guard_passed else 'failed'}" if guard else "nothing guarded")]
    if entry.decision == "continue":
        said.append("next block, after any condition change or val growth the user decides: aomma loop-block-start "
                    + " ".join(f"--{s}-{c} {out}/score-{s}-{c}" for s in ("dev", "val")
                               for c in loopledger.arms(block.condition))
                    + f" --val-venues {block.val_venues}")
    elif entry.decision == "remeasure":
        said.append("inside val's noise in a block of 3: measure once more with `aomma loop-block-end`")
    elif entry.decision == "stop":
        said.append("the stop rule fired: the loop stops here; what follows is the user's")
    else:
        said.append("the guard failed: the block's changes are traced on dev in that condition, one at a time; the "
                    "user decides what is reverted")
    return said


def measure_change(what: str, old: str, new: str, reason: str) -> loopledger.MeasureChange:
    """The user's measure change, recorded (specs/loop-protocol.md: decided by the user, judged on the baseline
    before and after, recorded in the ledger). Refused inside a block: the rules a block is judged by are frozen
    for it."""
    entries = loopledger.read()
    if not blocks.at_boundary(entries):
        raise SystemExit("a measure change is made between blocks, not inside one")
    if not reason.strip():
        raise SystemExit("a measure change is recorded with its reason")
    return _append(loopledger.MeasureChange(at=now(), commit=head(), what=what, old=old, new=new, reason=reason,
                                            by="the user"))


def no_drift(compare_folders: list[Path]) -> tuple[bool, list[str]]:
    """Whether code built again shows no change from an earlier build of the same inputs: every accepted score's 95%
    interval in each comparison covers 0. The rule is fixed before the comparison is read, so a baseline is reused or
    rebuilt by it, not by a judgement of how close is close enough."""
    protocol = acceptance.load()
    ok, lines = True, []
    for folder in compare_folders:
        comparison = _compare(folder)
        for score in protocol.accept_on:
            entry = comparison.get(f"{protocol.accept_source}/{score}", {})
            if "venues" not in entry:
                ok = False
                lines.append(f"{folder} {score}: no venue scored")
                continue
            covers = entry["low_cm"] <= 0 <= entry["high_cm"]
            ok &= covers
            lines.append(f"{folder} {score}: {entry['mean_difference_cm']:+.2f} cm [{entry['low_cm']:+.2f}, "
                         f"{entry['high_cm']:+.2f}] {'covers 0' if covers else 'DRIFT'}")
    return ok, lines
