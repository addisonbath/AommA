"""The loop's proposals: a change registered before it is tried, tried at most twice, judged by code, and its outcome.

An agent decides only what to try (specs/loop-protocol.md, "A proposal"). What it registers is written once and hashed,
so it cannot be rewritten after a result is seen; each attempt is a round from a template, so every proposal is built
and judged the same way; the verdicts come from `acceptance` and the outcome from the rules below. The functions here
read ledger entries (`loopledger`) and return what to append; writing and reading the ledger itself is piece 1's.

Conditions (decision 5): the block's confirming condition carries the acceptance rule on dev and the only val
confirmation; those it guards (`loopledger.GUARDS`: block 1's depth guarded photo, dense guards nothing) are built on
dev too and must show no loss there. A rejection may come back (`reproposable`) when its only fault was the confirming
condition while a guarded one gained, or when dev accepted and val could not confirm (decisions 5 and 6).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel

from aomma.loop import acceptance
from aomma.loop.loopledger import (
    GUARDS,
    Attempt,
    BlockClosed,
    Change,
    Condition,
    DevVerdict,
    Entry,
    Merged,
    Outcome,
    Registered,
    Score,
    ValVerdict,
    Cost,
    arms,
)

# Beside the ledger, kept in git: a registration is checked against the hash the ledger recorded, so it must last.
FOLDER = Path("loop") / "proposals"
REGISTRATION = "registration.json"
# Attempts a proposal may have (the plan's budget of 2 runs): a first, and one more after a fix to the change's code.
BUDGET = 2
# The budget is itself checked: once this many changes were accepted only on their second attempt, the user is told,
# since a second try that keeps paying off may mean first attempts are rushed, or that 2 lets noise through.
BUDGET_CHECK_AT = 4
_ID = re.compile(r"[a-z0-9][a-z0-9-]{2,60}")


class Registration(BaseModel):
    """What an agent writes before a proposal is tried, once."""

    id: str
    target_group: str
    target_cost_cm: float
    hypothesis: str  # a sentence or two: what is wrong and why the change mends it
    expected_score: str
    expected_gain_cm: float
    change: Change
    # A rejected change brought back under a new id (a registration is written once per id): the id it revives, whose
    # latest outcome must be a re-proposable rejection (decisions 5 and 6).
    revives: str | None = None
    # What it adds to every iteration, measured (`tools/proposal_cost.py`); `register` refuses a registration without.
    cost: Cost | None = None


def registration_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(registration: Registration, block: int, condition: Condition, commit: str, at: str,
             folder: Path | None = None, accept_on: list[str] | None = None) -> Registered:
    """Write the registration (refused if one exists) and return the ledger entry that records its hash. Its
    expected score must be one acceptance is judged on (`accept_on`, default the protocol's): no verdict records
    any other, so a gain expected elsewhere could never be checked."""
    folder = folder or FOLDER
    accept_on = acceptance.load().accept_on if accept_on is None else accept_on
    if registration.expected_score not in accept_on:
        raise ValueError(f"expected_score must be one of {accept_on}: {registration.expected_score!r}")
    if not _ID.fullmatch(registration.id):
        raise ValueError(f"a proposal id is 3-61 lowercase letters, digits and dashes: {registration.id!r}")
    if registration.cost is None:
        raise ValueError("a registration reports what the change costs an iteration: measure it with "
                         "tools/proposal_cost.py and give its summary as `cost`")
    if registration.change.kind != "switch":
        # An arm turns a switch on through lab/with.py; a tunable's value cannot be set per arm yet.
        raise ValueError("only a switch can be tried for now: a tunable needs a way to set it per arm")
    path = folder / registration.id / REGISTRATION
    if path.exists():
        raise FileExistsError(f"{path} exists: a registration is written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(registration.model_dump_json(indent=1) + "\n")
    return Registered(at=at, commit=commit, proposal=registration.id, registration_hash=registration_hash(path),
                      block=block, target_group=registration.target_group,
                      target_cost_cm=registration.target_cost_cm, expected_score=registration.expected_score,
                      expected_gain_cm=registration.expected_gain_cm, condition=condition,
                      change=registration.change, cost=registration.cost)


def _of(entries: list[Entry], kind: type, proposal: str) -> list:
    return [e for e in entries if isinstance(e, kind) and e.proposal == proposal]


def registered(entries: list[Entry], proposal: str, folder: Path | None = None) -> Registered:
    """The proposal's registration entry, refused if the file on disk no longer matches the hash recorded."""
    folder = folder or FOLDER
    found = _of(entries, Registered, proposal)
    if not found:
        raise LookupError(f"{proposal} is not registered")
    path = folder / proposal / REGISTRATION
    if not path.exists() or registration_hash(path) != found[0].registration_hash:
        raise ValueError(f"{path} differs from the registration recorded: a registration is never edited")
    return found[0]


def next_attempt(entries: list[Entry], proposal: str) -> int:
    """The number the proposal's next attempt takes; refused past the budget or once it has an outcome."""
    if _of(entries, Outcome, proposal):
        raise ValueError(f"{proposal} already has an outcome")
    made = len(_of(entries, Attempt, proposal))
    if made >= BUDGET:
        raise ValueError(f"{proposal} has had its {BUDGET} attempts")
    return made + 1


def dev_scores(comparisons: dict[str, dict], protocol: acceptance.Protocol) -> dict[str, dict[str, Score]]:
    """The aggregates a dev verdict records: per condition, each accepted score of the accepting source."""
    return {condition: {score: Score.from_comparison(comparison[f"{protocol.accept_source}/{score}"])
                        for score in protocol.accept_on
                        if "venues" in comparison.get(f"{protocol.accept_source}/{score}", {})}
            for condition, comparison in comparisons.items()}


def dev_verdict(entries: list[Entry], proposal: str, attempt: int, comparisons: dict[str, dict],
                protocol: acceptance.Protocol, commit: str, at: str, full: dict[str, dict] | None = None) -> DevVerdict:
    """Dev's verdict on an attempt from its comparisons (condition -> compare.json against the block's baseline), one
    per condition built (`arms`): the registered condition confirms, those it guards show no loss. `comparisons`
    decide; with `full` they are the flip-free ones (`loop.flips`) and `full` the comparisons with every input,
    judged too and recorded beside."""
    entry = registered(entries, proposal)
    built = arms(entry.condition)
    for given in (comparisons, full or comparisons):
        if set(given) != set(built):
            raise ValueError(f"dev compares {', '.join(built)}: given {sorted(given)}")

    def judged(chosen: dict[str, dict]) -> acceptance.Verdict:
        return acceptance.judge_conditions(chosen[entry.condition], protocol,
                                           {c: chosen[c] for c in GUARDS[entry.condition]})

    def failed(verdict: acceptance.Verdict) -> list[str]:
        return [c.name for c in verdict.checks if c.gates and c.passed is False]

    verdict = judged(comparisons)
    kept: dict = {}
    if full is not None:
        whole = judged(full)
        kept = {"dropped": {c: len(comparisons[c].get("dropped", [])) for c in built},
                "full_accepted": whole.accepted, "full_failed": failed(whole), "full_scores": dev_scores(full, protocol)}
    return DevVerdict(at=at, commit=commit, proposal=proposal, attempt=attempt, accepted=verdict.accepted,
                      condition=entry.condition, scores=dev_scores(comparisons, protocol), failed=failed(verdict),
                      **kept)


def val_verdict(entries: list[Entry], proposal: str, comparison: dict, protocol: acceptance.Protocol, commit: str,
                at: str) -> ValVerdict:
    """Val's verdict from the confirming condition's one-sided comparison against the block's val baseline, only
    after dev accepted the proposal; the ledger keeps the aggregates, never a venue."""
    entry = registered(entries, proposal)
    if not any(v.accepted for v in _of(entries, DevVerdict, proposal)):
        raise ValueError(f"{proposal}: val runs only after a dev accept")
    verdict = acceptance.judge(comparison, "val", protocol)
    scores = {score: Score.from_comparison(comparison[f"{protocol.accept_source}/{score}"])
              for score in protocol.accept_on if "venues" in comparison.get(f"{protocol.accept_source}/{score}", {})}
    return ValVerdict(at=at, commit=commit, proposal=proposal, accepted=verdict.accepted, condition=entry.condition,
                      scores=scores)


def _other_gained(verdict: DevVerdict) -> bool:
    return any(s.high_cm < 0 for other in GUARDS[verdict.condition] for s in verdict.scores.get(other, {}).values())


def outcome(entries: list[Entry], proposal: str, commit: str, at: str) -> Outcome | None:
    """The proposal's outcome once its verdicts decide it, else None (an attempt left, or a verdict undecided).

    - val accepted: accepted.
    - val not accepted: rejected, re-proposable (it may pass a larger val).
    - dev rejected on the last attempt: rejected; re-proposable when a guarded condition gained.
    """
    devs = _of(entries, DevVerdict, proposal)
    vals = _of(entries, ValVerdict, proposal)
    if vals and vals[-1].accepted is not None:
        if vals[-1].accepted:
            return Outcome(at=at, commit=commit, proposal=proposal, result="accepted", reason="dev and val accepted")
        return Outcome(at=at, commit=commit, proposal=proposal, result="rejected", reproposable=True,
                       reason="dev accepted; val could not confirm")
    if devs and devs[-1].accepted is False and len(_of(entries, Attempt, proposal)) >= BUDGET:
        gained = _other_gained(devs[-1])
        return Outcome(at=at, commit=commit, proposal=proposal, result="rejected", reproposable=gained,
                       reason=f"dev rejected on attempt {devs[-1].attempt} ({', '.join(devs[-1].failed)})"
                       + ("; the other condition gained" if gained else ""))
    return None


def may_merge(entries: list[Entry], proposal: str) -> bool:
    """Whether `aomma loop-merge` may flip the proposal's switch on dev: its outcome is accepted, with a dev and a val
    verdict that accepted it (decision 1: the user runs the merge, one change at a time), and neither its audit
    reopened it nor its block was closed (`specs/loop-protocol.md`: a closed block's acceptances are never merged).
    Without these two, the digest asked the user to merge both of block 2's reopened changes."""
    from aomma.loop import audit

    outcomes = _of(entries, Outcome, proposal)
    if not (outcomes and outcomes[-1].result == "accepted" and not _of(entries, Merged, proposal)
            and any(v.accepted for v in _of(entries, DevVerdict, proposal))
            and any(v.accepted for v in _of(entries, ValVerdict, proposal))):
        return False
    tally = audit.tally(entries, proposal)
    if tally is not None and tally.finding == "reopen":
        return False
    closed = {e.block for e in entries if isinstance(e, BlockClosed)}
    return not any(r.block in closed for r in _of(entries, Registered, proposal))


def budget_check(entries: list[Entry]) -> str | None:
    """Said to the user once `BUDGET_CHECK_AT` changes were accepted only on their second attempt; else None."""
    late = [o.proposal for o in entries if isinstance(o, Outcome) and o.result == "accepted"
            and any(v.accepted and v.attempt == BUDGET for v in _of(entries, DevVerdict, o.proposal))]
    if len(late) >= BUDGET_CHECK_AT:
        return f"{len(late)} changes accepted only on attempt {BUDGET}: {', '.join(late)}; is the budget right?"
    return None


def build(condition: str, baseline: str | None = None) -> str:
    """The aomma command (after `aomma` or `lab/with.py <switch>`) that builds one run of `condition`, every ask to
    qwen4: a per-venue run's twin (`aomma venue-twin`, every stage from the fused frames), reusing the replies of
    `baseline`'s run of its venue to questions asked the same way (`vlm.replay`: no flip enters the comparison), else
    the one-photo staged build."""
    if condition == "dense":
        return "venue-twin {run} --vlm qwen4" + (f" --replay-from {baseline}" if baseline else "")
    return "staged {run} --foreground --vlm qwen4"


def scene(condition: str) -> str:
    """The scene file a run of `condition` is scored on: a per-venue run's twin, else the box layout (e2e-score's
    default)."""
    from aomma.stages.twin import TWIN_USD

    return f" --scene {TWIN_USD}" if condition == "dense" else ""


def attempt_plan(proposal: Registered, attempt: int, dev_baselines: dict[str, str]) -> str:
    """The round plan of one dev attempt, from the template: the dev runs of every condition built (`arms`) with the
    switch on, checked for it, scored and compared, each condition on its own, against the block's baselines; then
    the verdict."""
    switch = proposal.change.name
    if proposal.change.kind != "switch":
        raise ValueError("only a switch can be tried for now")
    built = arms(proposal.condition)
    steps = []
    for condition in built:
        steps += [
            {"id": f"{condition}", "title": f"Dev runs, {condition}", "makes_runs": True, "required": True,
             "command": f"aomma arkitscenes-import --role dev --condition {condition}", "log": f"{{out}}/{condition}.txt"},
        ]
    for condition in built:
        steps.append({"id": f"build-{condition}", "title": f"Built with {switch} on, {condition}, every ask to qwen4",
                      "each": [condition],
                      "command": f"python lab/with.py {switch} {build(condition, dev_baselines[condition])}",
                      "log": "{run}/build.log"})
    steps.append({"id": "switches", "title": f"Built at today's defaults with {switch} on", "required": True,
                  "command": f"aomma switches-check --expect {switch} " + " ".join(f"{{runs:{c}}}" for c in built),
                  "log": "{out}/switches.txt"})
    for condition in built:
        steps.append({"id": f"score-{condition}", "title": f"Scored, {condition}", "required": True,
                      "command": f"aomma e2e-score {{runs:{condition}}} --into {{out}}/score-{condition}"
                                 + scene(condition),
                      "log": f"{{out}}/score-{condition}.txt"})
        steps.append({"id": f"compare-{condition}", "title": f"Against the block's baseline, {condition}", "required": True,
                      "command": f"aomma e2e-compare {dev_baselines[condition]} {{out}}/score-{condition} "
                                 f"--into {{out}}/compare-{condition}",
                      "log": f"{{out}}/compare-{condition}.txt"})
    steps.append({"id": "verdict", "title": "Dev's verdict, into the ledger", "required": True,
                  "command": f"aomma loop-dev-verdict {proposal.proposal} {attempt} " +
                             " ".join(f"--{c} {{out}}/compare-{c}" for c in built),
                  "log": "{out}/verdict.txt"})
    return _toml({
        "title": f"Proposal {proposal.proposal}, dev attempt {attempt}: {switch} on, {', '.join(built)}",
        "folder": f"loop-{proposal.proposal}-dev-{attempt}",
        "then": f"Proposal {proposal.proposal} attempt {attempt}: read {{out}}/verdict.txt; the next step is the "
                "harness's (val after an accept, a second attempt or the outcome after a reject)",
        "step": steps,
    })


def val_plan(proposal: Registered, val_baseline: str) -> str:
    """The round plan of a val confirmation: the confirming condition only, built with the switch on, on this Mac; the
    log gives aggregates only (held-out runs), and the verdict goes to the ledger without a venue."""
    switch, condition = proposal.change.name, proposal.condition
    steps = [
        {"id": "val", "title": f"Val runs, {condition}", "makes_runs": True, "required": True,
         "command": f"aomma arkitscenes-import --role val --condition {condition}", "log": "{out}/val.txt"},
        {"id": "build", "title": f"Built with {switch} on", "each": ["val"],
         "command": f"python lab/with.py {switch} {build(condition, val_baseline)}", "log": "{run}/build.log"},
        {"id": "switches", "title": f"Built with {switch} on", "required": True,
         "command": f"aomma switches-check --expect {switch} {{runs:val}}", "log": "{out}/switches.txt"},
        {"id": "score", "title": "Scored", "required": True,
         "command": "aomma e2e-score {runs:val} --into {out}/score" + scene(condition), "log": "{out}/score.txt"},
        {"id": "compare", "title": "Against the block's val baseline, one-sided", "required": True,
         "command": f"aomma e2e-compare {val_baseline} {{out}}/score --one-sided --into {{out}}/compare",
         "log": "{out}/compare.txt"},
        {"id": "verdict", "title": "Val's verdict, into the ledger", "required": True,
         "command": f"aomma loop-val-verdict {proposal.proposal} {{out}}/compare", "log": "{out}/verdict.txt"},
    ]
    return _toml({
        "title": f"Proposal {proposal.proposal}, val: {switch} on, {condition}",
        "folder": f"loop-{proposal.proposal}-val",
        "then": f"Proposal {proposal.proposal} val: read {{out}}/verdict.txt only (aggregates); the outcome is the harness's",
        "step": steps,
    })


def _toml(plan: dict) -> str:
    """A round plan as TOML: the plain shape `aomma round` reads (strings, booleans, lists of strings, steps)."""
    def value(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return "[" + ", ".join(json.dumps(x) for x in v) + "]"
        return json.dumps(v)

    lines = [f"{k} = {value(v)}" for k, v in plan.items() if k != "step"]
    for step in plan["step"]:
        lines += ["", "[[step]]"] + [f"{k} = {value(v)}" for k, v in step.items()]
    return "\n".join(lines) + "\n"
