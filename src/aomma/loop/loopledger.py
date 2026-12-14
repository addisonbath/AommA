"""The loop's ledger: one typed entry per line in `loop/ledger.jsonl`, appended, never edited.

The loop's clerking (which proposal is open, how many attempts it has had, which block it is in, whether the stop
rule fired) is decided by code from this record, never by an agent's reading of it (specs/loop-protocol.md,
"The record"). This module is the record's shape: one model per kind of entry. Writing and reading the file, and the
state derived from it (open proposals, the current block, counts), are below.

The file lives in `loop/` at the repository's top, kept in git, not under `lab/`, whose files are ignored by default:
it is the loop's permanent record, and every acceptance is taken from it. Paths are relative to the repository, where
every round runs from, including one pinned to a checkout of its commit.

Val appears only in aggregate: a `Score` holds a mean, its interval and a count of venues, never a venue's id or
number, and `held_out_names_in` finds any held-out venue id an entry carries, for the check that the ledger, which
agents read, never names one (specs/loop-protocol.md, "Splits, and who sees what").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

LEDGER = Path("loop") / "ledger.jsonl"
CONDITIONS = ("depth", "photo", "dense")
Condition = Literal["depth", "photo", "dense"]
# What each confirming condition guards (specs/loop-protocol.md, "The score and the conditions"): block 1's two
# one-photo conditions guarded each other; the 3D-first pipeline's `dense` guards nothing (the user, 10 December).
GUARDS: dict[str, tuple[str, ...]] = {"depth": ("photo",), "photo": ("depth",), "dense": ()}


def arms(condition: str) -> tuple[str, ...]:
    """The conditions built for a change confirmed in `condition`: that one, then those it guards."""
    return (condition, *GUARDS[condition])


class Score(BaseModel):
    """One score of one comparison, in aggregate: after minus before in cm (negative a gain), its interval (two-sided
    95% on dev; on val one-sided 80%, so `low_cm` is None), the venues it rests on and the MDE at that size."""

    mean_cm: float
    low_cm: float | None
    high_cm: float
    venues: int
    mde_cm: float
    one_sided: bool

    @classmethod
    def from_comparison(cls, entry: dict) -> Score:
        """From one entry of `e2e-compare`'s compare.json, leaving out its list of venues without a score."""
        return cls(mean_cm=entry["mean_difference_cm"], low_cm=None if entry["one_sided"] else entry["low_cm"],
                   high_cm=entry["high_cm"], venues=entry["venues"], mde_cm=entry["mde_cm"],
                   one_sided=entry["one_sided"])


class _Entry(BaseModel):
    at: str  # when it was written, "YYYY-MM-DD HH:MM:SS"
    commit: str  # the code's commit when it was written
    # Switches and tunables that differ from the block's start (`switches.SWITCHES`, `tunables.drift`), so the
    # ledger says exactly what each change moved.
    drift: dict[str, str] = Field(default_factory=dict)


class Change(BaseModel):
    """What a proposal adds or moves: a switch (off by default, on in its arm) or a registered tunable's value."""

    kind: Literal["switch", "tunable"]
    name: str
    value: str = "on"


class Cost(BaseModel):
    """What a change adds to every iteration, measured before it is tried (`tools/proposal_cost.py`, on copies of the
    block's dev baseline runs): seconds added per venue to a build and its score (median), that against a whole
    iteration, the scene's size with it (median MB), and the measurement's folder. Every accepted change stays in
    every later build, so its cost is registered with its expected gain."""

    added_s_per_venue: float
    iteration_share: float
    scene_mb: float
    measured_by: str


class Registered(_Entry):
    kind: Literal["registered"] = "registered"
    proposal: str
    registration_hash: str  # sha256 of registration.json as written; every later step refuses another
    block: int
    target_group: str  # a failure group, as `aomma loop-groups` names it ("floor/behind")
    target_cost_cm: float  # its centimetres of the confirming condition's score at the block's baseline
    expected_score: str  # the score it expects to move ("lidar.capped_seen_cm")
    expected_gain_cm: float
    condition: Condition  # the condition that confirms it, the block's at registration
    change: Change
    # Required at registration (`proposals.register`) since this field was added during block 2; None on block 1's
    # entries and on block 2's first three, registered before it (their costs are in lab/20261210-proposal-cost).
    cost: Cost | None = None


class Attempt(_Entry):
    kind: Literal["attempt"] = "attempt"
    proposal: str
    number: int  # 1 or 2: the budget
    round_folder: str


class DevVerdict(_Entry):
    """Dev's verdict on one attempt: the confirming condition judged by the acceptance rule, those it guards
    (`GUARDS`) by no loss."""

    kind: Literal["dev-verdict"] = "dev-verdict"
    proposal: str
    attempt: int
    accepted: bool | None  # None: undecided (a protocol number not set)
    condition: Condition
    scores: dict[str, dict[str, Score]]  # condition -> score name -> aggregate, every condition built
    failed: list[str] = Field(default_factory=list)  # the checks that failed, by name
    # The verdict decides on the comparison with VLM flips left out (`loop.flips`); the full comparison's verdict is
    # kept beside it, so the rule can be judged, and undone, from the ledger. None on verdicts from before the rule.
    dropped: dict[str, int] = Field(default_factory=dict)  # condition -> inputs left out as flipped
    full_accepted: bool | None = None
    full_failed: list[str] = Field(default_factory=list)
    full_scores: dict[str, dict[str, Score]] = Field(default_factory=dict)
    # The attempt round's steps' time, minutes (`harness._round_minutes`): what an iteration with the change took,
    # without waiting for the VLM's turn or pauses between steps.
    minutes: float | None = None


class ValVerdict(_Entry):
    kind: Literal["val-verdict"] = "val-verdict"
    proposal: str
    accepted: bool | None
    condition: Condition
    scores: dict[str, Score]  # aggregates only


class Outcome(_Entry):
    kind: Literal["outcome"] = "outcome"
    proposal: str
    result: Literal["accepted", "rejected", "abandoned"]
    reason: str
    # A rejection that may come back: no gain in the confirming condition but a gain in the other (it may suit a later
    # focus, decision 5), or dev accepted and val could not confirm (it may pass a larger val, decision 6).
    reproposable: bool = False


class AuditDrawn(_Entry):
    kind: Literal["audit-drawn"] = "audit-drawn"
    proposal: str
    seed: int
    venues: list[str]  # dev venues only


class AuditVerdict(_Entry):
    kind: Literal["audit-verdict"] = "audit-verdict"
    proposal: str
    venue: str  # a dev venue
    verdict: Literal["better", "worse", "cant-see"]
    moved_over_5cm: bool  # whether the inputs shown moved by more than 5 cm (the user's limit for judging depth by eye)


class BlockStart(_Entry):
    kind: Literal["block-start"] = "block-start"
    block: int
    size: int  # proposals decided before the block ends: 3, 3, then 5
    condition: Condition  # the confirming condition for the whole block
    val_venues: int
    # The baselines every attempt in the block is compared with, per condition built (`arms`): dev's score folders (an
    # attempt builds only its own arm and reuses these), and val's, which the stop rule and any guard compare with
    # (val's files are the user's; the ledger only names the folder).
    dev_baseline_folders: dict[str, str]  # condition -> score folder
    val_baseline_folders: dict[str, str]  # condition -> score folder
    loop_start: bool = False  # the first block: its baselines are the loop's start for the guard
    # The commits the baselines were built at (their rounds' pinned commits) and the model servers then
    # (`baseline.environment`): an arm's branch may not leave dev where anything a build reads has changed since.
    dev_commit: str | None = None
    val_commit: str | None = None
    # When val's baseline was built at another commit than dev's with build-relevant differences between them: the
    # comparisons that showed the two build the same (`aomma loop-drift-check`), so val's is held to dev's commit.
    equivalent_by: list[str] = Field(default_factory=list)
    environment: dict = Field(default_factory=dict)


class BlockEnd(_Entry):
    kind: Literal["block-end"] = "block-end"
    block: int
    condition: Condition
    dev_gains_cm: list[float]  # each accepted change's dev gain in the confirming condition (positive a gain)
    val_change: dict[str, Score]  # the confirming condition, block end minus block start
    val_noise_cm: float  # val's run-to-run MDE in the confirming condition
    ratio: float  # the stop rule's ratio
    # The guarded condition, if any: "block-start" / "loop-start" -> score -> aggregate; empty when nothing is guarded.
    guard: dict[str, dict[str, Score]]
    guard_passed: bool
    decision: Literal["continue", "stop", "remeasure", "guard-failed"]
    remeasured: bool = False  # this is the re-measure of a block of 3 that ended inside the noise


class BlockClosed(_Entry):
    """A block closed without a verdict because the pipeline it measures was replaced (the user's decision,
    `specs/loop-protocol.md`, "Blocks and the stop rule"). Its proposals' records stay; nothing it accepted is merged;
    the next block starts the loop afresh, from baselines of the new pipeline."""

    kind: Literal["block-closed"] = "block-closed"
    block: int
    reason: str
    by: str  # who decided: the user, always


class MeasureChange(_Entry):
    kind: Literal["measure-change"] = "measure-change"
    what: str  # "floors_cm.lidar.capped_seen_cm", "ratio", ...
    old: str
    new: str
    reason: str
    by: str  # who decided: the user, always


class ConditionChange(_Entry):
    """The user's switch of the confirming condition, at a block boundary only, before the next block starts."""

    kind: Literal["condition-change"] = "condition-change"
    before_block: int
    old: Condition
    new: Condition
    reason: str


class ValGrowth(_Entry):
    """Val grown at a block boundary, only when the user confirmed it (decision 6)."""

    kind: Literal["val-growth"] = "val-growth"
    before_block: int
    old_venues: int
    new_venues: int
    trigger: str


class Merged(_Entry):
    """An accepted change merged into `dev` by the user (`aomma loop-merge`), its switch's default turned on in the
    same commit. `commit` is that merge's commit; until this entry the change is accepted but not yet the default."""

    kind: Literal["merged"] = "merged"
    proposal: str
    branch: str


class Review(_Entry):
    """Claude's review of code qwen wrote, before it merges."""

    kind: Literal["review"] = "review"
    branch: str
    verdict: Literal["accepted", "changes-asked", "discarded"]
    notes: str  # the review's file


Entry = Annotated[Union[Registered, Attempt, DevVerdict, ValVerdict, Outcome, AuditDrawn, AuditVerdict, BlockStart,
                        BlockEnd, BlockClosed, MeasureChange, ConditionChange, ValGrowth, Merged, Review],
                  Field(discriminator="kind")]
ENTRY = TypeAdapter(Entry)
KINDS = tuple(model.model_fields["kind"].default for model in Entry.__origin__.__args__)  # type: ignore[attr-defined]


def parse(line: str) -> Entry:
    """One ledger line as its entry; a line that does not parse is refused (ValidationError), never skipped."""
    return ENTRY.validate_json(line)


def dump(entry: Entry) -> str:
    """One entry as its ledger line."""
    return entry.model_dump_json()


def held_out_names_in(entry: Entry, names: set[str]) -> list[str]:
    """Any held-out venue id (`arkitscenes.held_out_names`) an entry carries anywhere in its fields."""
    found: list[str] = []

    def walk(value) -> None:
        if isinstance(value, str):
            found.extend(n for n in names if n == value or f"-{n}-" in value or f"/{n}" in value)
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(k)
                walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)

    walk(json.loads(dump(entry)))
    return sorted(set(found))


def append(entry: Entry, path: Path | None = None, names: set[str] | None = None) -> None:
    """One entry as one line added to the end of the ledger, its folder made if missing.

    The line is written whole or not at all: one write of the line with its newline, in append mode. Before writing,
    an entry that names a held-out venue anywhere is refused (`held_out_names_in`): the ledger is read by agents
    (specs/loop-protocol.md, "Splits, and who sees what"), so it must never carry one. `names` defaults to
    `arkitscenes.held_out_names()`, taken at call time; tests pass their own set. `LEDGER` is likewise resolved at
    call time, so the file is wherever `LEDGER` points when the call is made, not when the module loaded."""
    from aomma.data.arkitscenes import held_out_names

    leaked = held_out_names_in(entry, held_out_names() if names is None else names)
    if leaked:
        raise ValueError(f"refusing to append an entry naming a held-out venue: {', '.join(leaked)}")
    path = LEDGER if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as line:
        line.write(dump(entry) + "\n")


def read(path: Path | None = None) -> list[Entry]:
    """Every line of the ledger in order, each through `parse`. A line that does not parse stops the read with a
    ValueError naming its line number: a ledger with a bad line is never half-read. A file that does not exist is an
    empty ledger."""
    path = LEDGER if path is None else path
    if not path.exists():
        return []
    entries: list[Entry] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            entries.append(parse(line))
        except ValidationError as exc:
            raise ValueError(f"line {number} of {path} does not parse: {exc}") from exc
    return entries


@dataclass
class State:
    """What counting over the ledger's entries gives. Clerking only, nothing decided: the stop rule and the attempt
    budget are pieces 3 and 4's, from these counts."""

    open_proposals: list[str] = field(default_factory=list)  # registered, no outcome yet, in registration order
    attempts: dict[str, int] = field(default_factory=dict)  # proposal id -> its Attempt entries
    outcomes: dict[str, int] = field(default_factory=lambda: {"accepted": 0, "rejected": 0, "abandoned": 0})
    reproposable: list[str] = field(default_factory=list)  # ids whose latest outcome is a re-proposable rejection
    blocks_started: int = 0
    blocks_ended: int = 0


def state(entries: list[Entry]) -> State:
    """The State that follows from entries in order: registrations, attempts, outcomes and blocks counted, the rest
    of the ledger (verdicts, audits, measure changes) left for the pieces that read it."""
    registered: list[str] = []
    attempts: dict[str, int] = {}
    outcomes = {"accepted": 0, "rejected": 0, "abandoned": 0}
    latest_outcome: dict[str, Outcome] = {}
    blocks_started = 0
    blocks_ended = 0
    for entry in entries:
        if isinstance(entry, Registered):
            if entry.proposal not in registered:
                registered.append(entry.proposal)
        elif isinstance(entry, Attempt):
            attempts[entry.proposal] = attempts.get(entry.proposal, 0) + 1
        elif isinstance(entry, Outcome):
            outcomes[entry.result] += 1
            latest_outcome[entry.proposal] = entry
        elif isinstance(entry, BlockStart):
            blocks_started += 1
        elif isinstance(entry, BlockEnd):
            blocks_ended += 1
    return State(
        open_proposals=[pid for pid in registered if pid not in latest_outcome],
        attempts=attempts,
        outcomes=outcomes,
        reproposable=[pid for pid, outcome in latest_outcome.items()
                      if outcome.result == "rejected" and outcome.reproposable],
        blocks_started=blocks_started,
        blocks_ended=blocks_ended,
    )
