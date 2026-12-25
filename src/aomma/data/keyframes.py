"""Which keyframes a run is given besides its input shots: drawn once per capture by a fixed rule, then frozen.

A run given only its 3 input shots sees about 9% of what the references show, so the score mostly judges what no
sensor saw. Adding keyframes from the same walk raises that, and coverage rises steeply to about 20 keyframes and
little after (`lab/20261209-multiview-measure/report.md`: 37.3% seen at 20 under this rule, 9.4% with the inputs
alone). So a run is given the inputs and up to 20 keyframes, spread along the walk as inputs are.

A keyframe is never given if it is near a reference, two ways (`KeyframeRule`): standing near it in position and
heading, as shot roles define "apart"; or seeing more than half of the reference's valid LiDAR pixels by the
score's own seen test (`scoring.endtoend.seen_by_inputs`). Either would make the reference little more than a view
the run was given: frames within about 1 m of a reference share 1-2 cm of its LiDAR error (the same report).
Frames that show the marker board are never candidates (`scanroles.keyframes_for_runs`).

Which keyframes are given decides what every run of the capture sees and so what the score judges: the draw is a
measure. It is written once, with the rule that made it, and never drawn again; a different rule is refused, not
redrawn. ARKitScenes' draws sit beside their shot roles in `datasets/arkitscenes/keyframes.json`, one entry per
video; our scans' in `refs/<scan>/keyframes.json`. A held-out capture is drawn by the same code on the machine that
holds it, and nothing about its draw but counts is printed.

A second draw, for the `dense+assoc` condition only, gives the instance stage more frames of the same walk for
matching masks across views (`association`): never fused, never shown to the VLM, never in the seen set or the score.
Linking two pieces of a thing needs a frame that sees both, and 145 of 506 extra pieces on the train rooms had none
among a run's 23 frames. Its frames come from the same pool as the keyframes and pass the same nearness tests, so a
frame near a reference is never given either way: the association draw is the eligible keyframes the keyframe draw left,
spread along the walk the same way (`AssociationRule`). It is frozen as the keyframe draw is, in a file of its own.
"""

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np

from aomma.data.capture import REFS, Capture, View

FILE = "keyframes.json"


@dataclass(frozen=True)
class KeyframeRule:
    """How a capture's keyframes are drawn for its runs. Every number is the one measured and decided before any
    build used it (`lab/20261209-multiview-measure/report.md`)."""

    # Keyframes given per capture, besides the input shots: the knee of coverage under every nearness rule measured
    # (43.0% seen at 20 and 43.8% at 30 under the pose rule alone). A capture with fewer eligible gives them all.
    count: int = 20
    # Near a reference by pose: within both limits, as shot roles' "apart" (`arkitscenes.RoleRule`).
    near_m: float = 0.5
    near_deg: float = 30.0
    # Near a reference by what it sees: more than this share of the reference's valid LiDAR pixels seen. It keeps out
    # repeated views of the same thing from farther off, which the pose rule lets in.
    near_overlap: float = 0.5
    # Where along each of the `count` equal stretches of the walk its keyframe is taken from: the middle, no seed,
    # as measured.
    offset: float = 0.5
    # Which rule this is beyond its numbers; a draw written by another version is refused.
    version: int = 1


ASSOCIATION_FILE = "association.json"


@dataclass(frozen=True)
class AssociationRule:
    """How a capture's association frames are drawn (`association`): of the keyframes the keyframe draw found
    eligible (by `keyframe`'s nearness tests) and did not give, at most `count`, spread along the walk."""

    # At most this many association frames: a train room has a median of 72 eligible frames besides its 20 given, so
    # most rooms give all of theirs, and the cap bounds a long walk's SAM cost to about four times the given frames'.
    count: int = 80
    # Where along each stretch of the walk a frame is taken from, as the keyframe draw does.
    offset: float = 0.5
    keyframe: KeyframeRule = KeyframeRule()
    version: int = 1


def walk_positions(views: list[View]) -> np.ndarray:
    """How far along the walk each view is, in metres of camera path, in the order given."""
    centres = np.array([v.camera_to_world[:3, 3] for v in views])
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]


def _walk_order(views: list[View]) -> list[View]:
    """The views in the order they were taken: by timestamp where every view has one, else as given (a scan lists
    its keyframes in capture order, and its shots after them)."""
    if all("timestamp" in v.info for v in views):
        return sorted(views, key=lambda v: v.info["timestamp"])
    return list(views)


def near_reference(capture: Capture, candidates: list[View], references: list[View], rule: KeyframeRule) -> set[str]:
    """The names of the `candidates` near any of the `references`, by pose or by what they see (`KeyframeRule`)."""
    from aomma.scoring.endtoend import lidar_valid, seen_by_inputs

    def close(c: View, r: View) -> bool:
        metres, degrees = c.distance_to(r)
        return metres < rule.near_m and degrees < rule.near_deg

    near = {c.name for c in candidates for r in references if close(c, r)}
    for ref in references:
        depth, conf = capture.depth(ref)
        valid = lidar_valid(depth, conf)
        total = max(int(valid.sum()), 1)
        for c in candidates:
            if c.name not in near and seen_by_inputs(capture, ref, depth.astype(float), valid, [c]).sum() / total \
                    > rule.near_overlap:
                near.add(c.name)
    return near


def spread(eligible: list[int], along: np.ndarray, count: int, offset: float) -> list[int]:
    """`count` of the `eligible` indices, each the nearest unchosen one to a point spaced evenly along the walk
    (`along`, metres per index), the earlier on a tie; all of them when there are no more than `count`."""
    if count >= len(eligible):
        return list(eligible)
    positions = along[eligible]
    chosen: list[int] = []
    for target in (np.arange(count) + offset) * along[-1] / count:
        chosen.append(next(eligible[j] for j in np.argsort(np.abs(positions - target), kind="stable") if eligible[j] not in chosen))
    return chosen


def _eligible(capture: Capture, pool: list[View], rule: KeyframeRule) -> tuple[list[View], np.ndarray, list[int], int]:
    """The walk (input shots and the pool's keyframes with depth, in the order taken), how far along it each frame is,
    the indices of the keyframes eligible to be given (near no reference, by `rule`), and how many had depth."""
    inputs = [s for s in capture.shots if s.role == "input"]
    references = [s for s in capture.shots if s.role == "reference"]
    candidates = [k for k in pool if k.depth_size]
    frames = _walk_order(inputs + candidates)
    along = walk_positions(frames)
    near = near_reference(capture, candidates, references, rule)
    names = {c.name for c in candidates}
    eligible = [i for i, f in enumerate(frames) if f.kind == "keyframe" and f.name in names and f.name not in near]
    return frames, along, eligible, len(candidates)


def draw(capture: Capture, pool: list[View], rule: KeyframeRule) -> dict:
    """The keyframes of `pool` given to the capture's runs, by `rule`, and how many were eligible.

    The walk is measured over the input shots and the pool's keyframes with depth, so the keyframes spread over the
    stretches the inputs leave as well. Only "reference" shots count as references: references from filtered
    moments are a diagnostic, never acceptance (`specs/score.md`)."""
    frames, along, eligible, candidates = _eligible(capture, pool, rule)
    chosen = spread(eligible, along, rule.count, rule.offset)
    return {"given": [frames[i].name for i in sorted(chosen)], "eligible": len(eligible),
            "candidates": candidates, "made": str(date.today())}


def draw_association(capture: Capture, pool: list[View], given_names: set[str], rule: AssociationRule) -> dict:
    """The association frames of `pool`, by `rule`: the keyframes eligible under the keyframe rule that are not in
    `given_names` (the capture's keyframe draw), at most `rule.count` of them spread along the walk."""
    frames, along, eligible, candidates = _eligible(capture, pool, rule.keyframe)
    left = [i for i in eligible if frames[i].name not in given_names]
    chosen = spread(left, along, rule.count, rule.offset)
    return {"given": [frames[i].name for i in sorted(chosen)], "eligible": len(left), "candidates": candidates,
            "made": str(date.today())}


def _record(path: Path, rule: KeyframeRule | AssociationRule) -> dict:
    """The draws already written at `path`, refusing a different rule; an empty record if none."""
    if not path.exists():
        return {"rule": asdict(rule), "captures": {}}
    record = json.loads(path.read_text())
    if record["rule"] != asdict(rule):
        raise SystemExit(f"{path} was drawn with rule {record['rule']}: keyframes are never drawn again")
    return record


def path_for(capture: Capture, refs: Path = REFS, file: str = FILE) -> Path:
    """Where a capture's draw is kept (`file`: the keyframes' or the association frames'): beside ARKitScenes' shot
    roles, or in the scan's refs folder."""
    if capture.source == "arkitscenes":
        from aomma.data.arkitscenes import DATA

        return DATA / file
    return refs / capture.name / file


def _key(capture: Capture) -> str:
    return getattr(capture, "video_id", capture.name)


def assign(capture: Capture, rule: KeyframeRule | None = None, refs: Path = REFS, path: Path | None = None) -> dict:
    """The capture's draw: read back if already written (never drawn again), else drawn and written. Returns
    `{"given": [names], "eligible": n, "candidates": n, "made": date}`."""
    from aomma.data.scanroles import keyframes_for_runs

    rule = rule or KeyframeRule()
    path = path or path_for(capture, refs)
    record = _record(path, rule)
    key = _key(capture)
    if key not in record["captures"]:
        if not any(s.role == "reference" for s in capture.shots):
            raise SystemExit(f"{capture.name} has no reference shots: its roles come before its keyframes")
        record["captures"][key] = draw(capture, keyframes_for_runs(capture, refs), rule)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")
    return record["captures"][key]


def given(capture: Capture, refs: Path = REFS, path: Path | None = None) -> list[View]:
    """The keyframes the capture's runs are given, from its frozen draw; refused if it has none yet. A capture opened
    under the walk's protocol gives the walk's (`data.walk`)."""
    if capture.protocol == "walk":
        from aomma.data import walk

        return walk.given(capture, path)
    path = path or path_for(capture, refs)
    entry = json.loads(path.read_text())["captures"].get(_key(capture)) if path.exists() else None
    if entry is None:
        raise SystemExit(f"{capture.name}: no keyframes drawn yet (`aomma keyframes-draw`)")
    names = set(entry["given"])
    return [k for k in capture.keyframes if k.name in names]


def assign_association(capture: Capture, rule: AssociationRule | None = None, refs: Path = REFS,
                       path: Path | None = None, keyframes_path: Path | None = None) -> dict:
    """The capture's association draw: read back if already written (never drawn again), else drawn from what the
    keyframe draw left and written. Refused until the keyframes are drawn, since it is drawn from what they leave."""
    from aomma.data.scanroles import keyframes_for_runs

    rule = rule or AssociationRule()
    path = path or path_for(capture, refs, ASSOCIATION_FILE)
    record = _record(path, rule)
    key = _key(capture)
    if key not in record["captures"]:
        given_names = {k.name for k in given(capture, refs, keyframes_path)}
        record["captures"][key] = draw_association(capture, keyframes_for_runs(capture, refs), given_names, rule)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")
    return record["captures"][key]


def association(capture: Capture, refs: Path = REFS, path: Path | None = None) -> list[View]:
    """The frames the capture's `dense+assoc` runs are given for association only, from its frozen draw; refused if
    it has none yet."""
    path = path or path_for(capture, refs, ASSOCIATION_FILE)
    entry = json.loads(path.read_text())["captures"].get(_key(capture)) if path.exists() else None
    if entry is None:
        raise SystemExit(f"{capture.name}: no association frames drawn yet (`aomma keyframes-draw --association`)")
    names = set(entry["given"])
    return [k for k in capture.keyframes if k.name in names]
