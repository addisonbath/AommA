"""Whether a change is accepted: the loop's acceptance rule (specs/loop-protocol.md, "Acceptance of one
change"), applied to a comparison from `aomma e2e-compare`.

It exists so that acceptance is code, not a judgement: an agent reads the verdict, never decides it. The numbers it
applies are the protocol's, in `config/protocol.json`; changing them is a measure change, and a number not yet set
(a floor not yet measured) makes the verdict "undecided" rather than letting a change through.

On dev, each score the protocol accepts on must have its 95% interval wholly on the side of a gain and a mean gain
at least its floor, and no other score of the accepting source may have its interval wholly on the side of a loss
with a mean loss of at least `smallest_loss_cm`. A sure loss under that is reported, not refused: dev's verdict leaves
VLM flips out (`loop.flips`), so what remains is the change's own effect, and the question is its size.
On val, the one-sided 80% interval must lie on the side of a gain. Our own scans are reported beside ARKitScenes and
gate only once there are enough rooms that a gate is not one room's fit.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel

from aomma.scoring.endtoend import OUR_SCANS

PROTOCOL = Path("config/protocol.json")
SPLITS = ("dev", "val")


class Protocol(BaseModel):
    """The acceptance rule's numbers. Scores are named `<reference>.<headline>` as `e2e-compare` names them, without
    the source; all differences are after minus before in centimetres, negative a gain."""

    accept_source: str  # the source acceptance is computed on
    accept_on: list[str]  # scores whose gain must be shown (each needs a floor)
    floors_cm: dict[str, float | None]  # the smallest gain worth having per score; None until measured
    ours_gate_from: int  # our scans gate once this many of our rooms are scored
    ours_spread_cm: dict[str, float | None]  # our rooms' run-to-run spread per score: the fall allowed; None until measured
    reasons: dict[str, str]  # why each number has its value
    # Val's run-to-run noise per condition (cm, on the stop rule's score): how far val may fall over a block before the
    # stop rule counts it as worse. None until the user sets it; a block cannot end without it.
    val_noise_cm: dict[str, float | None] = {}
    # The smallest sure loss a guard refuses (cm, every guarded score). None until the user sets it: a guard showing a
    # sure loss is then undecided.
    smallest_loss_cm: float | None = None
    # The fewest days between two blocks' starts: the loop's pace, so the machines keep room for other work and the
    # user's reading (audits, the digest) keeps up. None: no limit.
    block_days: int | None = None


def load(path: Path = PROTOCOL) -> Protocol:
    return Protocol.model_validate_json(path.read_text())


@dataclass
class Check:
    name: str
    passed: bool | None  # None: cannot be decided yet (a number not set)
    detail: str
    gates: bool = True  # False: reported beside the verdict, not part of it


@dataclass
class Verdict:
    split: str
    accepted: bool | None  # None: undecided, because a gating check could not be decided
    checks: list[Check] = field(default_factory=list)


def _entry(comparison: dict, key: str) -> dict:
    if key not in comparison:
        raise ValueError(f"the comparison has no {key}; it has {sorted(k for k in comparison if '/' in k)}")
    return comparison[key]


def _interval(entry: dict) -> str:
    if entry["one_sided"]:
        return f"mean {entry['mean_difference_cm']:+.2f} cm, 80% upper {entry['high_cm']:+.2f} over {entry['venues']} venues"
    return (f"mean {entry['mean_difference_cm']:+.2f} cm, 95% [{entry['low_cm']:+.2f}, {entry['high_cm']:+.2f}] "
            f"over {entry['venues']} venues")


def _no_loss(name: str, entry: dict, protocol: Protocol) -> Check:
    """The guard on one score: refused when its interval lies wholly on the side of a loss and the mean loss is at
    least the smallest worth refusing; a sure loss under it passes, its size said."""
    detail = _interval(entry)
    if not entry["low_cm"] > 0:
        return Check(name, True, detail)
    smallest = protocol.smallest_loss_cm
    if smallest is None:
        return Check(name, None, detail + "; a sure loss, and the smallest loss refused is not set")
    loss = entry["mean_difference_cm"]
    return Check(name, loss < smallest, detail + f"; a sure loss of {loss:.2f} cm against the smallest refused, "
                 f"{smallest:.2f} cm")


def judge(comparison: dict, split: str, protocol: Protocol) -> Verdict:
    """The verdict on one change from its comparison on `split` ("dev" two-sided, "val" one-sided)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if comparison.get("one_sided") != (split == "val"):
        raise ValueError(f"{split} is judged on a {'one' if split == 'val' else 'two'}-sided comparison "
                         f"(e2e-compare {'--one-sided' if split == 'val' else 'without --one-sided'})")
    checks: list[Check] = []
    for score in protocol.accept_on:
        key = f"{protocol.accept_source}/{score}"
        entry = _entry(comparison, key)
        if "venues" not in entry:
            checks.append(Check(f"{key} gain", False, "no venue scored"))
            continue
        checks.append(Check(f"{key} gain", entry["high_cm"] < 0, _interval(entry)))
        if split == "dev":
            floor = protocol.floors_cm.get(score)
            gain = -entry["mean_difference_cm"]
            checks.append(Check(f"{key} floor", None if floor is None else gain >= floor,
                                f"gain {gain:.2f} cm against a floor of " + ("(not set)" if floor is None else f"{floor:.2f} cm")))
    if split == "dev":
        for key, entry in sorted(comparison.items()):
            if not isinstance(entry, dict) or "venues" not in entry:
                continue
            source, score = key.split("/", 1)
            if source == protocol.accept_source:
                checks.append(_no_loss(f"{key} no loss", entry, protocol))
            elif source == OUR_SCANS:
                if entry["venues"] < protocol.ours_gate_from:
                    checks.append(Check(f"{key} (our rooms)", None, _interval(entry) + f"; reported, gates from "
                                        f"{protocol.ours_gate_from} rooms", gates=False))
                    continue
                spread = protocol.ours_spread_cm.get(score)
                checks.append(Check(f"{key} no fall beyond spread",
                                    None if spread is None else entry["mean_difference_cm"] <= spread,
                                    _interval(entry) + " against a spread of " + ("(not set)" if spread is None else f"{spread:.2f} cm")))
    checks += _form(comparison)
    gating = [c.passed for c in checks if c.gates]
    accepted = False if False in gating else None if None in gating else True
    return Verdict(split, accepted, checks)


def _form(comparison: dict) -> list[Check]:
    """The twin's form (`scoring.form`, specs/loop-protocol.md): a change whose twin leaves the form on any venue is
    refused, on dev and val alike, whatever its scores. A baseline already out of form is reported, not judged: the
    change did not make it so. No check where the comparison has no twins (one-photo runs)."""
    form = comparison.get("form")
    if not form and comparison.get("runs_unread"):
        # The twins exist but their runs could not be read as scored: undecided, never passed unchecked.
        return [Check("twin form kept", None, f"not checked: {comparison['runs_unread']}")]
    if not form:
        return []
    after, before = form["after"], form["before"]
    checks = [Check("twin form kept", after["broken_count"] == 0,
                    f"out of form on {after['broken_count']} of {after['checked']} venues")]
    if before["broken_count"]:
        checks.append(Check("twin form, baseline (reported)", None,
                            f"the baseline is out of form on {before['broken_count']} of {before['checked']} venues",
                            gates=False))
    return checks


def judge_conditions(confirming: dict, protocol: Protocol, guarded: dict[str, dict] | None = None) -> Verdict:
    """Dev's verdict when one condition confirms and others are guarded (specs/loop-protocol.md, "The score and the
    conditions"): the confirming condition's comparison judged by the rule above, and each guarded condition's
    accepted scores (`guarded`: name -> comparison) must show no loss, by their own 95% interval (wholly on the side
    of a loss, by at least the smallest loss refused, fails). Each condition is compared on its own, since
    e2e-compare pools whatever conditions its two folders hold, and a gain on depth could hide a loss on photo. With
    nothing guarded (`dense`), the verdict is the confirming condition's alone."""
    verdict = judge(confirming, "dev", protocol)
    for name, other in (guarded or {}).items():
        if other.get("one_sided"):
            raise ValueError("a guarded condition is judged on a two-sided comparison")
        for score in protocol.accept_on:
            key = f"{protocol.accept_source}/{score}"
            entry = _entry(other, key)
            if "venues" not in entry:
                # As on the confirming condition: a guard with nothing scored has shown no absence of loss.
                verdict.checks.append(Check(f"{name} {key} no loss", False, "no venue scored"))
                continue
            verdict.checks.append(_no_loss(f"{name} {key} no loss", entry, protocol))
    gating = [c.passed for c in verdict.checks if c.gates]
    verdict.accepted = False if False in gating else None if None in gating else True
    return verdict


def unset(protocol: Protocol, condition: str) -> list[str]:
    """The numbers a block confirmed in `condition` reads that are not set: each accepted score's floor, the smallest
    loss refused, val's noise in that condition. A block does not open while any is unset, so nothing is judged on a
    number the protocol does not have."""
    missing = [f"floors_cm.{s}" for s in protocol.accept_on if protocol.floors_cm.get(s) is None]
    if protocol.smallest_loss_cm is None:
        missing.append("smallest_loss_cm")
    if protocol.val_noise_cm.get(condition) is None:
        missing.append(f"val_noise_cm.{condition}")
    return missing


def describe(verdict: Verdict) -> str:
    word = {True: "ACCEPTED", False: "REJECTED", None: "UNDECIDED"}[verdict.accepted]
    mark = {True: "pass", False: "FAIL", None: "open"}
    lines = [f"{verdict.split}: {word}"]
    lines += [f"  {mark[c.passed] if c.gates else 'note'}  {c.name}: {c.detail}" for c in verdict.checks]
    return "\n".join(lines)


def write(verdict: Verdict, path: Path) -> None:
    path.write_text(json.dumps(asdict(verdict), indent=1) + "\n")
