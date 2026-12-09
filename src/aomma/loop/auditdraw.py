"""The audit draw: which decided proposals the user's eye is shown, and on which dev venues.

The code's acceptance decides whether a change is kept; the audit asks whether the user's eye agrees, by showing
three dev venues before and after the change. Nobody — no agent, not the user — may choose what gets audited after
seeing a result, so the draw is a fixed, seeded function of the ledger: the same ledger gives the same draw on every
machine and in every Python run, and no result can change what would have been audited. This module is that
function — the seed, the uniform draw over it, the rate each outcome is audited at, the weekly rule that keeps
accepted changes being audited, the venues an audit is shown on, and the `AuditDrawn` entry they make. The verdict
rules, the review page and the commands around the draw are written elsewhere; nothing here reads or writes the
ledger file.

The rates are specs/loop-protocol.md's, "The audit": every accepted change until 5 of the changes before it have
passed an audit, then 1 in 5, with at least one accepted change audited a week; rejected and abandoned 1 in 3 for
the first 10, then 1 in 10. The seed is fixed before any proposal exists so it cannot be chosen after one is seen.
"""

from __future__ import annotations

import hashlib
import random
from datetime import datetime, timedelta

from aomma.loop.loopledger import AuditDrawn, AuditVerdict, Entry, Outcome

SEED = 20261208  # the loop's audit seed, fixed before any proposal exists so it cannot be chosen after one is seen

_AT = "%Y-%m-%d %H:%M:%S"  # the ledger's `at` format
_WEEK = timedelta(days=7)  # the weekly rule: at least one accepted change is audited a week


def uniform(seed: int, proposal: str, salt: str) -> float:
    """A number in [0, 1) from the seed, the proposal and the salt: the first 8 hex digits of the SHA-256 of
    `f"{seed}:{proposal}:{salt}"`, divided by 2**32. SHA-256 rather than `hash()`, so the value is the same on
    every machine and in every Python run."""
    digest = hashlib.sha256(f"{seed}:{proposal}:{salt}".encode()).hexdigest()
    return int(digest[:8], 16) / 2**32


def _latest_outcome(entries: list[Entry], proposal: str) -> tuple[int, Outcome]:
    """The position and the entry of the proposal's latest Outcome in `entries`; a LookupError if it has none."""
    found: tuple[int, Outcome] | None = None
    for index, entry in enumerate(entries):
        if isinstance(entry, Outcome) and entry.proposal == proposal:
            found = (index, entry)
    if found is None:
        raise LookupError(f"proposal {proposal!r} has no outcome in the ledger")
    return found


def passed_audits(entries: list[Entry]) -> int:
    """Accepted proposals whose audit is complete and passed: complete when the proposal has an `AuditDrawn` and an
    `AuditVerdict` for every venue that entry lists, passed when fewer than 2 of those verdicts are "worse". A venue's
    later verdict replaces an earlier one (a verdict given again on the review page), as `audit.tally` reads them.
    Only proposals whose latest Outcome is "accepted" count, and each proposal counts once."""
    latest: dict[str, Outcome] = {}
    verdicts: dict[str, dict[str, str]] = {}  # proposal -> venue -> its latest verdict
    draws: dict[str, AuditDrawn] = {}
    for entry in entries:
        if isinstance(entry, Outcome):
            latest[entry.proposal] = entry
        elif isinstance(entry, AuditVerdict):
            verdicts.setdefault(entry.proposal, {})[entry.venue] = entry.verdict
        elif isinstance(entry, AuditDrawn):
            draws.setdefault(entry.proposal, entry)  # a proposal is drawn once; the first is the only one
    passed = 0
    for proposal, draw in draws.items():
        outcome = latest.get(proposal)
        if outcome is None or outcome.result != "accepted":
            continue
        drawn = set(draw.venues)
        verdicts_for = verdicts.get(proposal, {})
        if not drawn <= set(verdicts_for):
            continue  # some drawn venue has no verdict: the audit is not complete
        worse = sum(1 for venue in drawn if verdicts_for[venue] == "worse")
        if worse < 2:
            passed += 1
    return passed


def rate(entries: list[Entry], proposal: str) -> float:
    """The chance the proposal's latest Outcome is audited, counted from the entries written before that outcome
    only — its position in the list, so later entries never change an earlier draw. Accepted: 1.0 while fewer than
    5 passed audits precede it, then 0.2. Rejected or abandoned: 1/3 while fewer than 10 earlier outcomes of any
    proposal were rejected or abandoned, then 0.1. A LookupError if the proposal has no Outcome."""
    index, outcome = _latest_outcome(entries, proposal)
    earlier = entries[:index]
    if outcome.result == "accepted":
        return 1.0 if passed_audits(earlier) < 5 else 0.2
    decided = sum(1 for entry in earlier if isinstance(entry, Outcome)
                  and entry.result in ("rejected", "abandoned"))
    return 1 / 3 if decided < 10 else 0.1


def _audited_recently(entries: list[Entry], before: int, outcome_at: str) -> bool:
    """Whether any `AuditDrawn` at or before position `before` was written within the 7 days up to and including
    `outcome_at`, for a proposal whose latest outcome in those entries is accepted."""
    latest: dict[str, Outcome] = {}
    for entry in entries[:before]:
        if isinstance(entry, Outcome):
            latest[entry.proposal] = entry
    end = datetime.strptime(outcome_at, _AT)
    start = end - _WEEK
    for entry in entries[:before]:
        if not isinstance(entry, AuditDrawn):
            continue
        when = datetime.strptime(entry.at, _AT)
        if not start <= when <= end:
            continue
        outcome = latest.get(entry.proposal)
        if outcome is not None and outcome.result == "accepted":
            return True
    return False


def due(entries: list[Entry], proposal: str) -> tuple[bool, str]:
    """Whether the proposal's latest outcome is audited, and why in a short sentence. Drawn when the seeded draw
    falls under the outcome's rate; also drawn, whatever the draw says, when the outcome is accepted and no
    accepted proposal was drawn for audit in the 7 days up to and including it: at least one accepted change is
    audited a week."""
    index, outcome = _latest_outcome(entries, proposal)
    the_rate = rate(entries, proposal)
    draw = uniform(SEED, proposal, "audit")
    if draw < the_rate:
        return True, f"the seeded draw ({draw:.4f}) fell under the rate ({the_rate}) for this outcome"
    if outcome.result == "accepted":
        if not _audited_recently(entries, index, outcome.at):
            return True, ("no accepted proposal was drawn for audit in the 7 days before this outcome, so at "
                          "least one must be audited a week")
        return False, (f"the draw ({draw:.4f}) did not fall under the rate ({the_rate}) and an accepted "
                       f"proposal was audited within the past 7 days")
    return False, f"the draw ({draw:.4f}) did not fall under the rate ({the_rate}) for this outcome"


def venues(dev_venues: list[str], target_venues: list[str], proposal: str, n: int = 3,
           seed: int = SEED) -> list[str]:
    """The dev venues an audit shows, in draw order. Work on sorted copies, so the caller's order never matters.
    When one of the target venues is a dev venue, the first venue is one of those (the change's target group must
    be seen), picked with `random.Random(f"{seed}:{proposal}:target")`, and the rest are drawn without replacement
    from the remaining dev venues with `random.Random(f"{seed}:{proposal}:venues")`; with no target among them,
    all n come from the latter draw. A ValueError if there are fewer than n dev venues."""
    dev = sorted(dev_venues)
    if len(dev) < n:
        raise ValueError(f"an audit needs {n} dev venues, but only {len(dev)} were given")
    targets = sorted(set(target_venues) & set(dev))
    if targets:
        first = random.Random(f"{seed}:{proposal}:target").choice(targets)
        rest = random.Random(f"{seed}:{proposal}:venues").sample([v for v in dev if v != first], n - 1)
        return [first] + rest
    return random.Random(f"{seed}:{proposal}:venues").sample(dev, n)


def draw(entries: list[Entry], proposal: str, dev_venues: list[str], target_venues: list[str], commit: str,
         at: str) -> AuditDrawn | None:
    """The `AuditDrawn` entry when `due` says the proposal is audited, else None. The entry is returned, not
    appended: the caller writes it to the ledger. A ValueError if the proposal already has an `AuditDrawn`, since
    a proposal is audited once."""
    if any(isinstance(entry, AuditDrawn) and entry.proposal == proposal for entry in entries):
        raise ValueError(f"proposal {proposal!r} is already drawn for audit")
    hit, _why = due(entries, proposal)
    if not hit:
        return None
    return AuditDrawn(at=at, commit=commit, proposal=proposal, seed=SEED,
                      venues=venues(dev_venues, target_venues, proposal))
