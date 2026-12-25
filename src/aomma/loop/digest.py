"""The loop's weekly digest: what the loop did in a week, in one page the user can read in a few minutes.

The loop runs mostly unwatched, and the user's part in it is small and scheduled: merging accepted changes, judging
audits, and deciding the few things the harness proposes (growing val, a perception session, the budget). The digest
gathers those in one place once a week (specs/loop-protocol.md, "The record"). It is generated from the ledger alone,
plus the dev baseline score folders the ledger names (for the failure groups); no model writes it, so it says only
what the record says.

Agents read it, so val appears only as the ledger holds it, in aggregate, and the text is refused if it names a
held-out venue. Written to `loop/digest-<date>.md` and put in the dashboard's Review tab.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

from aomma.loop import audit, blocks, proposals
from aomma.loop.loopledger import (CONDITIONS, Attempt, AuditDrawn, BlockEnd, BlockStart, ConditionChange, DevVerdict,
                                   Entry, MeasureChange, Outcome, Registered, Review, Score, ValGrowth, ValVerdict,
                                   state)

FOLDER = Path("loop")
WEEK = timedelta(days=7)
_AT = "%Y-%m-%d %H:%M:%S"
# The score the digest leads with: the first the protocol accepts on (the LiDAR's seen score), as the stop rule reads.
LEAD = "lidar.capped_seen_cm"
# What one audited venue asks of the user, for the queue's time. An estimate, not measured: three inputs, each a photo
# and two error maps, and a look at the twins in 3D. Shown as an estimate; it decides nothing.
MINUTES_PER_VENUE = 5
TOP_GROUPS = 6


def _when(entry: Entry) -> datetime:
    return datetime.strptime(entry.at, _AT)


def _gain(score: Score | None) -> str:
    """A comparison's mean as a gain (positive better), with its interval where it has one."""
    if score is None:
        return "-"
    gain = -score.mean_cm
    if score.low_cm is None:  # one-sided (val): the bound on the gain is -high
        return f"{gain:+.2f} cm (at least {-score.high_cm:+.2f}, {score.venues} venues)"
    return f"{gain:+.2f} cm [{-score.high_cm:+.2f}, {-score.low_cm:+.2f}] ({score.venues} venues)"


def _proposal_lines(entries: list[Entry], proposal: str) -> list[str]:
    reg = next(e for e in entries if isinstance(e, Registered) and e.proposal == proposal)
    lines = [f"### {proposal}",
             f"- Target: {reg.target_group} ({reg.target_cost_cm:.2f} cm at the block's baseline); "
             f"expects {reg.expected_gain_cm:.2f} cm on {reg.expected_score}; {reg.change.kind} `{reg.change.name}`; "
             f"block {reg.block}, confirmed on {reg.condition}"]
    if reg.cost is not None:
        lines.append(f"- Cost: {reg.cost.added_s_per_venue:+.1f} s a venue, {reg.cost.iteration_share:+.0%} of an "
                     f"iteration; scene {reg.cost.scene_mb:.1f} MB (`{reg.cost.measured_by}`)")
    for v in (e for e in entries if isinstance(e, DevVerdict) and e.proposal == proposal):
        verdict = {True: "accepted", False: "rejected", None: "undecided"}[v.accepted]
        lines.append(f"- Dev, attempt {v.attempt}: {verdict}" + (f" ({', '.join(v.failed)})" if v.failed else "")
                     + (f"; the attempt took {v.minutes:.0f} min" if v.minutes is not None else ""))
        for condition in CONDITIONS:
            for name, score in sorted(v.scores.get(condition, {}).items()):
                lines.append(f"  - {condition} {name}: {_gain(score)}")
    for v in (e for e in entries if isinstance(e, ValVerdict) and e.proposal == proposal):
        verdict = {True: "confirmed", False: "not confirmed", None: "undecided"}[v.accepted]
        lines.append(f"- Val ({v.condition}): {verdict}")
        for name, score in sorted(v.scores.items()):
            lines.append(f"  - {name}: {_gain(score)}")
    outcomes = [e for e in entries if isinstance(e, Outcome) and e.proposal == proposal]
    if outcomes:
        o = outcomes[-1]
        lines.append(f"- Outcome: {o.result}" + (", may come back" if o.reproposable else "") + f" ({o.reason})")
        if o.result == "accepted" and proposals.may_merge(entries, proposal):
            lines.append(f"- **For the user:** `aomma loop-merge {proposal}` turns it on in `dev`")
    else:
        made = sum(1 for e in entries if isinstance(e, Attempt) and e.proposal == proposal)
        lines.append(f"- Open: {made} of {proposals.BUDGET} attempts made")
    t = audit.tally(entries, proposal)
    if t is not None:
        lines.append(f"- Audit: {t.finding}; " + ", ".join(f"{v} {t.verdicts.get(v, 'waiting')}" for v in t.venues))
    return lines


def _groups(folder: str, condition: str) -> list[dict] | None:
    """The failure groups of a dev baseline score folder, the LiDAR's seen ranking in `condition`; None when the
    folder is not here or its rows carry no cells."""
    from aomma.scoring import failures

    path = Path(folder)
    if not (path / "views.jsonl").is_file():
        return None
    found = failures.group_folder(path)
    return found.get(f"arkitscenes/{condition}/lidar")


def _group_lines(entries: list[Entry]) -> list[str]:
    """The current block's failure groups, against the previous block's: what the loop has to work on and how it
    moved."""
    starts = [e for e in entries if isinstance(e, BlockStart)]
    if not starts:
        return ["No block has started."]
    now = starts[-1]
    ranked = _groups(now.dev_baseline_folders.get(now.condition, ""), now.condition)
    if ranked is None:
        return [f"Block {now.block}'s dev baseline is not here or has no failure cells."]
    before = None
    if len(starts) > 1:
        prev = starts[-2]
        before = _groups(prev.dev_baseline_folders.get(now.condition, ""), now.condition)
    was = {g["cell"]: g["cost_cm"] for g in before or []}
    lines = [f"Block {now.block}'s dev baseline, {now.condition}, LiDAR seen score"
             + (f", against block {starts[-2].block}'s:" if before is not None else ":"),
             "", "| group | cm | venues | moved |", "| --- | --- | --- | --- |"]
    for g in ranked[:TOP_GROUPS]:
        moved = f"{g['cost_cm'] - was.get(g['cell'], 0.0):+.2f}" if before is not None else "-"
        lines.append(f"| {g['cell']} | {g['cost_cm']:.2f} | {g['venues']} | {moved} |")
    return lines


def digest(entries: list[Entry], end: datetime) -> str:
    """The week up to `end` as markdown."""
    start = end - WEEK
    week = [e for e in entries if start < _when(e) <= end]
    s = state(entries)
    lines = [f"# The loop's week, {start:%d %b} to {end:%d %b %Y}", ""]

    block = blocks.current_block(entries)
    if block is None:
        lines.append("No block under way.")
    else:
        decided = len(blocks.decided_in(entries, block.block))
        lines.append(f"Block {block.block} under way: {decided} of {block.size} proposals decided, confirmed on "
                     f"{block.condition}, val {block.val_venues} venues.")
    reopened = sum(1 for t in audit.tallies(entries) if t.finding == "reopen")
    lines.append(f"Since the loop began: {s.outcomes['accepted']} accepted"
                 + (f" ({reopened} of them reopened by the audit)" if reopened else "")
                 + f", {s.outcomes['rejected']} rejected, {s.outcomes['abandoned']} abandoned; "
                 f"{len(s.open_proposals)} open.")

    lines += ["", "## For the user", ""]
    asks = []
    for proposal in (o.proposal for o in entries if isinstance(o, Outcome) and o.result == "accepted"):
        if proposals.may_merge(entries, proposal):
            asks.append(f"- Merge {proposal}: `aomma loop-merge {proposal}`")
    waiting = [(t.proposal, [v for v in t.venues if v not in t.verdicts]) for t in audit.tallies(entries)]
    waiting = [(p, venues) for p, venues in waiting if venues]
    if waiting:
        n = sum(len(v) for _, v in waiting)
        asks.append(f"- Audits waiting in the Review tab: {n} venues of {len(waiting)} proposals "
                    f"({', '.join(p for p, _ in waiting)}), about {n * MINUTES_PER_VENUE} minutes "
                    f"(an estimate at {MINUTES_PER_VENUE} a venue)")
    for t in audit.tallies(entries):
        if t.finding == "reopen":
            asks.append(f"- {t.proposal} reopened: judged worse on {sum(v == 'worse' for v in t.verdicts.values())} "
                        f"of {len(t.venues)} audited venues")
        if t.finding == "wrong-rejection":
            asks.append(f"- {t.proposal} recorded as a wrong rejection (judged better by eye); it stays rejected")
    for check in (proposals.budget_check(entries), blocks.growth_due(entries), audit.visibility_check(entries)):
        if check:
            asks.append(f"- {check}")
    lines += asks or ["Nothing this week."]

    active = list(dict.fromkeys(e.proposal for e in week if hasattr(e, "proposal")))
    lines += ["", "## Proposals this week", ""]
    if active:
        for proposal in active:
            if any(isinstance(e, Registered) and e.proposal == proposal for e in entries):
                lines += _proposal_lines(entries, proposal) + [""]
    else:
        lines.append("None.")

    ended = [e for e in week if isinstance(e, BlockEnd)]
    if ended:
        lines += ["", "## Blocks ended", ""]
        for e in ended:
            val = e.val_change.get(LEAD) or next(iter(e.val_change.values()), None)
            lines.append(f"- Block {e.block} ({e.condition}): {e.decision}; val {_gain(val)} against dev's summed "
                         f"{sum(e.dev_gains_cm):+.2f} cm (ratio {e.ratio}), val noise {e.val_noise_cm:.2f} cm; "
                         f"guard {'passed' if e.guard_passed else 'failed'}")

    lines += ["", "## Failure groups", ""] + _group_lines(entries)

    record = [e for e in week if isinstance(e, (MeasureChange, ConditionChange, ValGrowth, Review, AuditDrawn))]
    if record:
        lines += ["", "## Also recorded", ""]
        for e in record:
            if isinstance(e, MeasureChange):
                lines.append(f"- Measure change, {e.what}: {e.old} -> {e.new} (by {e.by})")
            elif isinstance(e, ConditionChange):
                lines.append(f"- Confirming condition from block {e.before_block}: {e.old} -> {e.new}")
            elif isinstance(e, ValGrowth):
                lines.append(f"- Val grown before block {e.before_block}: {e.old_venues} -> {e.new_venues} venues")
            elif isinstance(e, Review):
                lines.append(f"- Review of {e.branch}: {e.verdict} ({e.notes.split(';')[0]})")
            elif isinstance(e, AuditDrawn):
                lines.append(f"- Audit drawn: {e.proposal}, {len(e.venues)} dev venues")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) + "\n"


def write(entries: list[Entry], end: datetime, folder: Path = FOLDER, names: set[str] | None = None) -> Path:
    """Write the digest to `<folder>/digest-<date>.md`, refused if it names a held-out venue."""
    from aomma.data.arkitscenes import held_out_names

    text = digest(entries, end)
    names = held_out_names() if names is None else names
    leaked = sorted(n for n in names if n in text)
    if leaked:
        raise ValueError(f"the digest names {len(leaked)} held-out venue(s); not written")
    path = folder / f"digest-{end:%Y-%m-%d}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
