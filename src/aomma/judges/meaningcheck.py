"""The meaning check: whether the meaning stage (`stages.meaning`) names a per-venue run's instances as ARKitScenes'
annotations do.

Each annotated object the instance check (`judges.instancecheck`) counts as held by one instance (found, merged or
impure: one instance holds at least half of its seen cells) is judged by that instance's answer:
- **right** when the instance's kind is the object's label, **wrong** when it is another kind, **unasked** when no
  view showed the instance well enough to ask;
- beside it, the panoptic model's label for the same instance (`instances.json`), right only when it is spelled as
  the annotation's: what the VLM is measured against, with no table mapping one vocabulary onto the other.
An instance holding several annotated objects of its kind is judged on its count too: **count right** when it says as
many as the annotations hold. Instances in no annotated box are counted by the kind they were given: clutter, walls
the shell missed and unannotated furniture, which ought to be `other` or `room`, though some (a stool the annotators
left out) rightly are not.

Split and missed objects are the instance stage's failures, judged there, and not here. ARKitScenes only.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from aomma.judges import instancecheck as IC
from aomma.stages import fuse as F
from aomma.stages import instances as I
from aomma.stages import meaning as M

HELD = ("found", "merged", "impure")


def judge(rows: list[dict], kind_of: dict[int, str | None], count_of: dict[int, int | None],
          label_of: dict[int, str | None], boxed_kinds: Counter) -> dict:
    """The tallies from the instance check's `rows` (one per annotated object) and each instance's kind, count and
    panoptic label; `boxed_kinds` is the kinds given to instances in no box, passed through."""
    verdicts, mask, by_label = Counter(), Counter(), {}
    held = [r for r in rows if r["verdict"] in HELD]
    for r in held:
        kind = kind_of.get(r["instance"])
        verdict = "unasked" if kind is None else "right" if kind == r["label"] else "wrong"
        verdicts[verdict] += 1
        mask["right" if label_of.get(r["instance"]) == r["label"] else "wrong"] += 1
        by_label.setdefault(r["label"], Counter())[verdict if verdict != "wrong" else f"as {kind}"] += 1
    counts = Counter()
    per_instance = Counter((r["instance"], r["label"]) for r in held)
    for (instance, label), n in per_instance.items():
        if n > 1 and kind_of.get(instance) == label:
            counts["right" if count_of.get(instance) == n else "wrong"] += 1
    return {"held": len(held), "verdicts": dict(verdicts), "mask_label": dict(mask), "merged_counts": dict(counts),
            "by_label": {k: dict(v) for k, v in by_label.items()}, "in_no_box": dict(boxed_kinds)}


def check(run_dir: Path) -> dict:
    """The run's meanings against the venue's annotated boxes."""
    from aomma.data.views import run_scan

    capture, _ = run_scan(run_dir)
    if capture.source != "arkitscenes":
        raise SystemExit(f"{run_dir}: the meaning check needs annotated boxes; {capture.name} has none")
    cell_label = np.load(run_dir / I.CELLS_FILE)
    off = cell_label != I.SHELL
    points, label = F.read(run_dir).points[off], cell_label[off]
    truth = IC.boxes(capture)
    rows, _ = IC.judge(truth, points, label)
    meanings = M.Meanings.read(run_dir)
    kind_of = {m.instance: m.kind for m in meanings.meanings}
    count_of = {m.instance: m.count for m in meanings.meanings}
    label_of = {i.id: i.label for i in I.Instances.read(run_dir).instances}
    in_any = np.zeros(len(points), bool)
    for box in truth:
        in_any |= IC.inside(points, box)
    boxed = set(np.unique(label[(label >= 0) & in_any]).tolist())
    loose = Counter(str(kind_of.get(n)) for n in set(np.unique(label[label >= 0]).tolist()) - boxed)
    return {"run": run_dir.name, "venue": capture.video_id, "asks": meanings.asks,
            **judge(rows, kind_of, count_of, label_of, loose)}
