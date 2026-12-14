"""The loop's blocks: how many decided proposals end a block, the stop rule at its end, the guard, and when the
condition or val's size may change (specs/loop-protocol.md, "Blocks and the stop rule", "Val and test wear out").

A block's end is where the loop checks that dev's gains hold on val. Val is re-measured with every change of the
block on, in every condition built (`loopledger.arms`). In the confirming condition the stop rule as written: val's
gain under the ratio of the summed dev gains, or val worse than the block's start by more than its noise, stops the
loop; a block of 3 that ends inside the noise re-measures once. A guarded condition, where the confirming one has one
(`loopledger.GUARDS`: depth guarded photo; dense guards nothing), is no worse, by a one-sided interval, than at the
block's start or at the loop's start, so losses under the noise cannot pile up over blocks. All of it is decided here
from numbers; the user decides what happens after a stop.
"""

from __future__ import annotations

from aomma.loop.loopledger import (
    GUARDS,
    BlockClosed,
    BlockEnd,
    BlockStart,
    ConditionChange,
    DevVerdict,
    Entry,
    Outcome,
    Registered,
    Score,
    ValGrowth,
    ValVerdict,
    arms,
)

# Decided proposals (accepted or rejected; an abandoned one does not count) that end each block: 3, 3, then 5 from
# the third on. The first blocks are short so the stop rule is tried early, while changes are still the big ones.
SIZES = (3, 3, 5)
# The share of the summed dev gains val must keep (set by the user; re-set only as a measure change).
RATIO = 0.5
# Val grows (decision 6) when changes start expecting less than val at 35 venues can confirm (about 1.35 cm at dev's
# spread of real effects; 1.5 leaves room), or when this many dev-accepted changes failed on val.
GROWTH_EXPECTED_CM = 1.5
GROWTH_VAL_FAILURES = 2


def size_of(block: int) -> int:
    return SIZES[min(block, len(SIZES)) - 1]


def current_block(entries: list[Entry]) -> BlockStart | None:
    """The block under way: the last started, if it has not ended (a re-measure leaves it open) or been closed."""
    starts = [e for e in entries if isinstance(e, BlockStart)]
    if not starts or any(isinstance(e, BlockClosed) and e.block == starts[-1].block for e in entries):
        return None
    ends = [e for e in entries if isinstance(e, BlockEnd) and e.block == starts[-1].block]
    return None if ends and ends[-1].decision != "remeasure" else starts[-1]


def decided_in(entries: list[Entry], block: int) -> list[str]:
    """The block's proposals with an accepted or rejected outcome, in order."""
    mine = {e.proposal for e in entries if isinstance(e, Registered) and e.block == block}
    return [e.proposal for e in entries if isinstance(e, Outcome) and e.proposal in mine and e.result != "abandoned"]


def block_full(entries: list[Entry]) -> bool:
    block = current_block(entries)
    return block is not None and len(decided_in(entries, block.block)) >= block.size


def dev_gains(entries: list[Entry], block: int, condition: str, score: str) -> list[float]:
    """Each accepted change of the block: its dev gain in the confirming condition (positive a gain), from its
    accepting dev verdict, on `score`: the one val's change is read on, since gains summed over different scores
    are not comparable with val's change on any one of them."""
    gains = []
    for proposal in decided_in(entries, block):
        outcome = [e for e in entries if isinstance(e, Outcome) and e.proposal == proposal][-1]
        if outcome.result != "accepted":
            continue
        verdict = [e for e in entries if isinstance(e, DevVerdict) and e.proposal == proposal and e.accepted][-1]
        gains.append(-verdict.scores[condition][score].mean_cm)
    return gains


def stop_rule(val_change: Score, gains: list[float], noise_cm: float, size: int, remeasured: bool,
              ratio: float = RATIO) -> str:
    """The decision at a block's end in the confirming condition, from val's change over the block (end minus start,
    negative a gain): "stop", "remeasure" or "continue"."""
    val_gain = -val_change.mean_cm
    if val_gain < -noise_cm:
        return "stop"  # worse than the block's start by more than val's noise
    if not gains:
        # Nothing accepted, so val's code did not change and its change is noise: no ratio to keep, nothing to re-measure.
        return "continue"
    if abs(val_gain) <= noise_cm and size == 3 and not remeasured:
        return "remeasure"
    if val_gain < ratio * sum(gains):
        return "stop"
    return "continue"


def guard_passed(start_minus_end: dict[str, dict[str, Score]]) -> bool:
    """The guarded condition at a block's end, against the block's start and the loop's start: each from `e2e-compare
    <end> <start> --one-sided`, start minus end, whose upper bound below 0 says the start's error is lower, so the end
    is worse beyond the interval. Passes unless any score of either comparison says so; with nothing guarded, passes."""
    return not any(score.high_cm < 0 for against in start_minus_end.values() for score in against.values())


def block_end(entries: list[Entry], val_change: dict[str, Score], noise_cm: float,
              guard: dict[str, dict[str, Score]], score: str, commit: str, at: str) -> BlockEnd:
    """The block-end entry: the stop rule on `score` in the confirming condition, the guard on the guarded one (empty
    `guard` when nothing is guarded). A failed guard is its own decision: the block's changes are traced on dev in
    that condition before anything continues."""
    block = current_block(entries)
    if block is None:
        raise ValueError("no block under way")
    if len(decided_in(entries, block.block)) < block.size:
        raise ValueError(f"block {block.block} has {len(decided_in(entries, block.block))} of {block.size} decided")
    remeasured = any(isinstance(e, BlockEnd) and e.block == block.block and e.decision == "remeasure" for e in entries)
    gains = dev_gains(entries, block.block, block.condition, score)
    passed = guard_passed(guard)
    decision = "guard-failed" if not passed else stop_rule(val_change[score], gains, noise_cm, block.size, remeasured)
    return BlockEnd(at=at, commit=commit, block=block.block, condition=block.condition, dev_gains_cm=gains,
                    val_change=val_change, val_noise_cm=noise_cm, ratio=RATIO, guard=guard, guard_passed=passed,
                    decision=decision, remeasured=remeasured)


def at_boundary(entries: list[Entry]) -> bool:
    """Between blocks: the last block ended with "continue" or was closed (or none has started), and the next has not
    started. Only here may the condition change or val grow, and only by the user."""
    blocks = [e for e in entries if isinstance(e, (BlockStart, BlockEnd, BlockClosed))]
    return not blocks or isinstance(blocks[-1], BlockClosed) or (isinstance(blocks[-1], BlockEnd)
                                                                  and blocks[-1].decision == "continue")


def block_close(entries: list[Entry], reason: str, commit: str, at: str) -> BlockClosed:
    """The block under way closed without a verdict, because the pipeline it measures was replaced or the user judged
    it not worth running on the pipeline as it stands. Refused while a
    proposal of the block has no outcome: each is decided or abandoned first, so none is left half-recorded."""
    block = current_block(entries)
    if block is None:
        raise ValueError("no block under way")
    registered = [e.proposal for e in entries if isinstance(e, Registered) and e.block == block.block]
    closed = {e.proposal for e in entries if isinstance(e, Outcome)}
    if open_ := [p for p in registered if p not in closed]:
        raise ValueError(f"block {block.block} has proposals with no outcome: {', '.join(open_)}")
    if not reason.strip():
        raise ValueError("a block is closed only with its reason")
    return BlockClosed(at=at, commit=commit, block=block.block, reason=reason, by="the user")


def condition_change(entries: list[Entry], new: str, reason: str, commit: str, at: str) -> ConditionChange:
    """The user's switch of the confirming condition, refused except at a block boundary."""
    if not at_boundary(entries):
        raise ValueError("the condition changes only between blocks")
    last = [e for e in entries if isinstance(e, BlockStart)]
    old = last[-1].condition if last else "depth"
    if new not in GUARDS:
        raise ValueError(f"no such condition: {new}")
    if new == old:
        raise ValueError(f"the condition is already {old}")
    return ConditionChange(at=at, commit=commit, before_block=(last[-1].block + 1 if last else 1), old=old, new=new,
                           reason=reason)


def growth_due(entries: list[Entry]) -> str | None:
    """Why the harness proposes growing val now (to the user, who decides), or None: the latest dev-accepted change
    expected less than `GROWTH_EXPECTED_CM`, or `GROWTH_VAL_FAILURES` dev-accepted changes failed on val since val
    last grew."""
    since = max((i for i, e in enumerate(entries) if isinstance(e, ValGrowth)), default=-1)
    recent = entries[since + 1:]
    accepted = [e.proposal for e in recent if isinstance(e, DevVerdict) and e.accepted]
    if accepted:
        latest = next(e for e in entries if isinstance(e, Registered) and e.proposal == accepted[-1])
        if latest.expected_gain_cm < GROWTH_EXPECTED_CM:
            return (f"{latest.proposal} expects {latest.expected_gain_cm:.2f} cm, under the {GROWTH_EXPECTED_CM} cm "
                    "val can confirm at its size")
    failed = sorted({e.proposal for e in recent if isinstance(e, ValVerdict) and e.accepted is False})
    if len(failed) >= GROWTH_VAL_FAILURES:
        return f"{len(failed)} dev-accepted changes failed on val: {', '.join(failed)}"
    return None


def block_start(entries: list[Entry], dev_baselines: dict[str, str], val_baselines: dict[str, str], val_venues: int,
                commit: str, at: str, **recorded) -> BlockStart:
    """The next block's start, at a boundary only: its size by `SIZES`, and its confirming condition
    (`next_condition`). The baselines of every condition built (`loopledger.arms`), dev's and val's, are named."""
    if not at_boundary(entries):
        raise ValueError("a block starts only after the last one ended with continue")
    starts = [e for e in entries if isinstance(e, BlockStart)]
    number = starts[-1].block + 1 if starts else 1
    condition = next_condition(entries)
    for name, folders in (("dev", dev_baselines), ("val", val_baselines)):
        if set(folders) != set(arms(condition)):
            raise ValueError(f"a block confirmed in {condition} names {name}'s baseline in "
                             f"{', '.join(arms(condition))}: given {sorted(folders)}")
    return BlockStart(at=at, commit=commit, block=number, size=size_of(number), condition=condition,
                      val_venues=val_venues, dev_baseline_folders=dev_baselines, val_baseline_folders=val_baselines,
                      loop_start=not starts or _closed_last(entries), **recorded)


def next_condition(entries: list[Entry]) -> str:
    """The confirming condition of the next block: the user's change before it, else the last block's (depth for the
    first)."""
    starts = [e for e in entries if isinstance(e, BlockStart)]
    number = starts[-1].block + 1 if starts else 1
    changes = [e for e in entries if isinstance(e, ConditionChange) and e.before_block == number]
    return changes[-1].new if changes else (starts[-1].condition if starts else "depth")


def _closed_last(entries: list[Entry]) -> bool:
    """Whether the last block was closed: its pipeline replaced, the next block is the loop's start again, so its
    photo guard compares with the new pipeline, not the old."""
    blocks = [e for e in entries if isinstance(e, (BlockStart, BlockEnd, BlockClosed))]
    return bool(blocks) and isinstance(blocks[-1], BlockClosed)


def end_plan(entries: list[Entry]) -> str:
    """The round that ends the block under way, at dev's head (every accepted change of the block merged, on by
    default): val built in every condition built (`loopledger.arms`) and compared one-sided with the block's start
    (the confirming condition, for the stop rule) and, where one is guarded, with the block's and the loop's start
    (the guard); and dev built likewise, the next block's dev baselines. Its last step records the block's end
    (`aomma loop-block-verdict`)."""
    from aomma.loop.proposals import _toml, build, scene

    block = current_block(entries)
    if block is None:
        raise ValueError("no block under way")
    if not block_full(entries):
        raise ValueError(f"block {block.block} has {len(decided_in(entries, block.block))} of {block.size} decided")
    start = next(e for e in entries if isinstance(e, BlockStart) and e.loop_start)
    guarded = GUARDS[block.condition]
    if len(guarded) > 1:
        raise ValueError(f"{block.condition} guards {len(guarded)} conditions; a block end records one guard")
    built = [(split, condition) for split in ("val", "dev") for condition in arms(block.condition)]
    steps = [{"id": f"{s}-{c}", "title": f"{s.capitalize()} runs, {c}", "makes_runs": True, "required": True,
              "command": f"aomma arkitscenes-import --role {s} --condition {c}", "log": f"{{out}}/{s}-{c}.txt"}
             for s, c in built]
    baselines = {"val": block.val_baseline_folders, "dev": block.dev_baseline_folders}
    for s, condition in built:
        steps.append({"id": f"build-{s}-{condition}", "title": f"{s.capitalize()} built at dev's head, {condition}, "
                      "every ask to qwen4", "each": [f"{s}-{condition}"],
                      "command": f"aomma {build(condition, baselines[s][condition])}", "log": "{run}/build.log"})
    steps.append({"id": "switches", "title": "Built at dev's head's defaults", "required": True,
                  "command": "aomma switches-check " + " ".join(f"{{runs:{s}-{c}}}" for s, c in built),
                  "log": "{out}/switches.txt"})
    steps += [{"id": f"score-{s}-{c}", "title": f"{s.capitalize()} scored, {c}", "required": True,
               "command": f"aomma e2e-score {{runs:{s}-{c}}} --into {{out}}/score-{s}-{c}" + scene(c),
               "log": f"{{out}}/score-{s}-{c}.txt"} for s, c in built]
    steps.append({"id": "val-change", "title": f"Val over the block, {block.condition}: end against start",
                  "required": True, "log": "{out}/val-change.txt",
                  "command": f"aomma e2e-compare {block.val_baseline_folders[block.condition]} "
                             f"{{out}}/score-val-{block.condition} --one-sided --into {{out}}/val-change"})
    for other in guarded:
        for name, against in (("block-start", block), ("loop-start", start)):
            steps.append({"id": f"guard-{name}", "title": f"The guard, {other}: the {name.replace('-', ' ')} against now",
                          "required": True, "log": f"{{out}}/guard-{name}.txt",
                          "command": f"aomma e2e-compare {{out}}/score-val-{other} {against.val_baseline_folders[other]} "
                                     f"--one-sided --into {{out}}/guard-{name}"})
    steps.append({"id": "verdict", "title": "The block's end, into the ledger", "required": True,
                  "command": "aomma loop-block-verdict {out}", "log": "{out}/verdict.txt"})
    return _toml({
        "title": f"Block {block.block}'s end: val and dev at dev's head, {', '.join(arms(block.condition))}",
        "folder": f"loop-block-{block.block}-end",
        "then": f"Block {block.block}'s end: read {{out}}/verdict.txt only (val in aggregate); what follows is the "
                "harness's (continue, re-measure) or the user's (stop, a failed guard)",
        "step": steps,
    })
