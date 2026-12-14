"""VLM flips between an attempt and its baseline: which inputs to leave out of dev's verdict, and a report of them.

qwen4 at temperature 0 still gives a different reply to the same prompt, image and server now and then, and a flipped
answer early in a build (a survey) changes everything after it. Two builds of the same code therefore differ on a few
inputs. The loop's dry run showed it: a switch that nothing reads changed 8 of 54 depth inputs (up to 5.3 cm on one),
every one with a reply that differed on the same prompt and image, and a guard failed on that alone
(lab/20261208-loop-dry-run-noop-dev-1).

A model sees only its prompt and image, so a reply that differs on the same prompt, image and server cannot be the
change's doing: whether an input flips is independent of the change. An input whose first difference between the two
arms is such a reply is therefore left out of both arms (`e2e-compare --drop`), and the rest compares the change alone;
on the dry run every score then compared at exactly 0. An input whose first difference is a prompt or an image is the
change at work and stays, flips after it included. Inputs without recorded asks in both arms stay too: nothing shows
they flipped. The full comparison is kept beside the flip-free one and recorded with it, so the rule can be judged
and undone from the records.

Under `dense` nothing is left out (the user, 10 December): an input is a whole venue there, and a flip in one of its
35 or so questions must not throw it out. An attempt's build reuses the baseline's reply to every question asked the
same way instead (`vlm.replay`), so a flip cannot enter the comparison; `LEAVE_OUT` names the conditions this module
still leaves inputs out of.

It reads the two arms' score folders (`views.jsonl`, which names each row's run) and the runs' recorded asks
(`vlm.asks`). Dev only: val is held out, and nothing per venue of it is printed.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from aomma.scoring import endtoend
from aomma.vlm.asks import RecordedAsk, read_asks


# The conditions whose flipped inputs are left out of dev's verdict: block 1's one-photo conditions, three inputs a
# venue. Under dense an input is a venue, and replay keeps flips out instead.
LEAVE_OUT = frozenset({"depth", "photo"})

# Below this an input's mean score is the same in both arms: the renders and the scorer repeat to well under it, so
# a smaller difference is float noise, not a different build.
SAME_CM = 0.01


@dataclass
class InputChange:
    venue: str
    input: str
    condition: str
    moved_cm: dict[str, float]  # reference -> after minus before, mean over the input's scored views
    asks: int  # asks recorded in the after arm's run
    replies_differ: int  # asks at the same index whose reply differs
    first: str  # the first ask that differs and how ("survey: reply only"), or why none could be compared


def _views(score_folder: Path) -> dict[tuple[str, str, str], dict]:
    """(venue, input, condition) -> {"run": name, "views": {(view, reference): capped_cm}}, scored rows only."""
    out: dict[tuple[str, str, str], dict] = {}
    for line in (Path(score_folder) / "views.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not row.get("scored"):
            continue
        entry = out.setdefault((row["venue"], row["input"], row["condition"]), {"run": row["run"], "views": {}})
        entry["views"][(row["view"], row["reference"])] = row["capped_cm"]
    return out


def _moved(before: dict, after: dict) -> dict[str, float]:
    by_reference: dict[str, list[float]] = defaultdict(list)
    for key in before.keys() & after.keys():
        by_reference[key[1]].append(after[key] - before[key])
    return {ref: sum(d) / len(d) for ref, d in sorted(by_reference.items())}


def _image(run: Path, ask: RecordedAsk) -> str:
    path = run / "asks" / ask.image
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _compare_asks(before_run: Path, after_run: Path) -> tuple[int, int, str]:
    """(asks in the after run, asks whose reply differs, the first difference described)."""
    a, b = read_asks(before_run), read_asks(after_run)
    if not a or not b:
        return len(b), 0, "asks not recorded in " + ("both arms" if not a and not b else "one arm")
    differ, first = 0, ""
    for x, y in zip(a, b):
        what = [w for w, same in (("prompt", x.prompt == y.prompt), ("image", _image(before_run, x) == _image(after_run, y)),
                                  ("server", x.server_version == y.server_version)) if not same]
        if x.reply != y.reply or what:
            differ += x.reply != y.reply
            if not first:
                first = f"{y.label}: " + (", ".join(what) + " differ" if what else "reply only")
    if len(a) != len(b):
        differ += abs(len(a) - len(b))
        first = first or f"{len(a)} asks before, {len(b)} after"
    return len(b), differ, first or "no ask differs"


def changed_inputs(before: Path, after: Path, runs: Path = Path("runs")) -> list[InputChange]:
    """The inputs whose score moved between two score folders, each with how its recorded asks compare."""
    a, b = _views(before), _views(after)
    out = []
    for key in sorted(a.keys() & b.keys()):
        moved = _moved(a[key]["views"], b[key]["views"])
        if not any(abs(d) >= SAME_CM for d in moved.values()):
            continue
        asks, differ, first = _compare_asks(runs / a[key]["run"], runs / b[key]["run"])
        out.append(InputChange(*key, {r: round(d, 3) for r, d in moved.items()}, asks, differ, first))
    return out


def _runs(score_folder: Path) -> dict[tuple[str, str], str]:
    """(venue, input) -> its run's folder name, scored rows or not."""
    out = {}
    for line in (Path(score_folder) / "views.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[(row["venue"], row["input"])] = row["run"]
    return out


def flipped(before: Path, after: Path, runs: Path = Path("runs")) -> list[str]:
    """The inputs ("<venue>:<input>", as `e2e-compare --drop` names them) whose first difference between the two arms
    is a reply to the same prompt, image and server."""
    a, b = _runs(before), _runs(after)
    return [f"{venue}:{inp}" for venue, inp in sorted(a.keys() & b.keys())
            if _compare_asks(runs / a[(venue, inp)], runs / b[(venue, inp)])[2].endswith("reply only")]


def flip_free(compare_folder: Path, into: Path, runs: Path = Path("runs")) -> dict:
    """The comparison in `compare_folder` again, the flipped inputs left out of both arms, with its seed and sidedness;
    written to `into`/compare.json and returned."""
    full = json.loads((Path(compare_folder) / "compare.json").read_text())
    before, after = Path(full["before"]), Path(full["after"])
    drop = flipped(before, after, runs)
    result = endtoend.compare_scores(before, after, full["seed"], full["one_sided"], drop)
    result.setdefault("dropped", [])
    Path(into).mkdir(parents=True, exist_ok=True)
    (Path(into) / "compare.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def describe(changes: list[InputChange], total: int) -> list[str]:
    flips = sum(c.first.endswith("reply only") for c in changes)
    lines = [f"{len(changes)} of {total} inputs moved; {flips} of them first differ in a reply to the same prompt, "
             "image and server (a VLM flip, left out of the verdict)"]
    for c in changes:
        moved = ", ".join(f"{r} {d:+.2f}" for r, d in c.moved_cm.items())
        lines.append(f"  {c.venue}/{c.input} {c.condition}: {moved} cm; {c.replies_differ} of {c.asks} replies "
                     f"differ, first {c.first}")
    return lines


def report(compare_folder: Path, runs: Path = Path("runs")) -> list[str]:
    """The report for one `e2e-compare` folder (its compare.json names the two score folders); also written beside it
    as flips.json."""
    comparison = json.loads((Path(compare_folder) / "compare.json").read_text())
    before, after = Path(comparison["before"]), Path(comparison["after"])
    changes = changed_inputs(before, after, runs)
    (Path(compare_folder) / "flips.json").write_text(json.dumps([asdict(c) for c in changes], indent=1) + "\n")
    return describe(changes, len(_views(after)))
