"""The walk: a per-venue run is given every frame of its capture's walk except the references held back to test it.

Under `dense` a run is given 3 input shots and 20 keyframes, and 6 references spread farthest-first keep every frame
near them from the run. On the 28 train and dev venues those 23 frames covered a median 33% of ARKit's mesh of the
whole walk, and every photo frame would have covered 63% (lab/20261218-venue-coverage/report.md). Most of what the
references cost came from where they sat: spread to the far corners, each took with it the only frames that saw its
corner. So under `walk` (`capture.CONDITIONS`) a run is built from everything but a reserve chosen to cost it little:

- The inputs are drawn as the shot roles draw them (`arkitscenes.choose_roles`): spread along the walk from a seeded
  start, so a venue keeps the inputs it had.
- References are chosen one at a time, each the candidate whose holding back, with every frame near it, loses the
  fewest of the cells the walk's frames measured (`WalkRule.cell_m`). A frame is near a reference as the keyframe draw
  says (`keyframes.KeyframeRule`): within 0.5 m and 30 degrees of it, or seeing over half of its valid LiDAR pixels by
  the score's own seen test. A reference stays apart from every input as the shot roles ask, no input may be near it
  (inputs are always given), and it stands twice that apart from the other references where it can
  (`WalkRule.spacings`), so they do not crowd into one well-seen spot.
- Every frame with depth that is near no reference is given: the inputs and every such keyframe.
- A few references from the filtered moments (LiDAR frames with no photo) follow, farthest-first, as before: scored
  apart as a diagnostic (`specs/score.md`).

On a proxy of the overlap test this rule left a median 57% of the venue buildable, against 46% under today's
references with every eligible frame given, and 83% of each reference was measured by the run, against 55% (the same
report). The references then test mostly what the run measured, which acceptance is on (`specs/score.md`), and less of
a venue's thinly seen margins.

The draw is a measure, so it is made once per capture with the rule that made it and never drawn again
(`datasets/arkitscenes/walk.json`); a different rule is refused. Its pose audit (`arkitscenes.audit_poses`) covers the
frames it gives and is kept apart from the 23-frame audit (`AUDIT`).

Our own scans walk the same rule (`assign_scan`), with what a scan's own roles already fix kept: its inputs are its
input shots (`scanroles`), and its board shots are always references, never given, as under `dense`, since a run must
not see the board. Which frames make the rest depends on whether the scan has the app's 10 Hz stream (contract 0.12):

- With a stream (`STREAM_RULE`), the pool is its stream frames and its shots, and the other references are chosen by
  the rule from the stream frames. Keyframes are left out: of OfficeD's 140, 24 are the same ARKit frame as a stream
  entry and the rest lie within 0.05 s of one, so beside the stream they would be near-duplicates. A stream frame
  held back becomes a reference shot (`Scan.shots`), as an ARKitScenes frame does, so every scorer that finds
  references among the shots reads it unchanged. Stream and keyframes showing the board are never in the pool.
- Without one, the pool is its keyframes and shots, and the other references are chosen from its shots alone.

Such a scan's draw is kept beside its references (`refs/<scan>/walk.json`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from scipy import sparse

from aomma.data.capture import LIDAR_SURE, Capture, View
from aomma.data.keyframes import KeyframeRule

FILE = Path("datasets/arkitscenes/walk.json")
# Venues set aside from every build under the walk, by video, with why and by whom (`set_aside`).
SET_ASIDE = Path("datasets/arkitscenes/set_aside.json")
# The pose audit of the frames the walk gives, beside the one of the 23 frames `dense` gives (`arkitscenes.POSE_AUDIT`).
AUDIT = Path("datasets/arkitscenes/pose_audit_walk.json")


@dataclass(frozen=True)
class WalkRule:
    """How a capture's walk is dealt into inputs, references and given frames."""

    # References held back, as many as `dense` holds back, so a venue is tested from as many views as before.
    references: int = 6
    # The input draw's numbers (`arkitscenes.RoleRule`): the inputs a venue has had since roles were first drawn.
    inputs: int = 3
    seed: int = 20261204
    # A reference stands at least this far from every input, in position or in heading, as the shot roles ask.
    apart_m: float = 0.5
    apart_deg: float = 30.0
    # References stand at least this many times `apart_m` or `apart_deg` from each other (1 m or 60 degrees): held
    # back where the walk also sees them, they would otherwise crowd into one corner seen from everywhere. Where fewer
    # than `references` fit so (11 of the 28 train and dev venues, 2-5 each), fewer are held back: filling the rest
    # merely apart took up to 32 points of a small venue's measured cells (lab/20261218-venue-coverage), and those are
    # the venues with least to build from.
    spacings: tuple[float, ...] = (2.0,)
    # Near a reference, so never given: the keyframe draw's tests.
    near: KeyframeRule = field(default_factory=KeyframeRule)
    # What the walk measured is counted in cells this size: the score's 5 cm reach (`endtoend.SEEN_WITHIN_M`).
    cell_m: float = 0.05
    # A frame sharing no more than this share of a candidate's cells is not put to the seen test (a bound on cost: the
    # test projects every pixel). None shared, it cannot see the candidate. At 0.2, 5 frames over the 28 venues' 165
    # references were missed that the full test finds near (a near surface fills many pixels and few cells).
    prefilter: float = 0.0
    # At most this many candidates are weighed for each reference, evenly through the walk: a bound on cost on a
    # long walk (848 frames on one train venue), where neighbouring candidates differ little.
    candidates: int = 150
    # References from filtered moments, a diagnostic, as the shot roles draw them.
    filtered: int = 3
    version: int = 1


# The rule for one of our scans with a stream: the same numbers, its pool and candidates the stream's (`assign_scan`).
# Its own version, so a scan's draw says which pool it was drawn from and OfficeA's keyframe draw stays as it was.
STREAM_RULE = WalkRule(version=2)


def frame_cells(capture: Capture, view: View, cell_m: float) -> np.ndarray:
    """The cells (integer keys, (N, 3)) a frame's sure LiDAR falls in."""
    points, _ = capture.lidar_world(view, LIDAR_SURE)
    return np.unique(np.floor(points / cell_m).astype(np.int64), axis=0)


def cell_matrix(cells: list[np.ndarray]) -> sparse.csr_matrix:
    """Which cells each frame measured: frames by cells, 1 where measured."""
    found = np.concatenate([c for c in cells if len(c)]) if any(len(c) for c in cells) else np.zeros((0, 3), int)
    _, index = np.unique(found, axis=0, return_inverse=True)
    index = index.ravel()
    counts = [len(c) for c in cells]
    return sparse.csr_matrix((np.ones(len(index), np.float32), index, np.r_[0, np.cumsum(counts)]),
                             shape=(len(cells), int(index.max()) + 1 if len(index) else 0))


def _pose(views: list[View]) -> tuple[np.ndarray, np.ndarray]:
    """Metres between every pair of views and degrees between the ways they look."""
    position = np.array([v.camera_to_world[:3, 3] for v in views])
    look = np.array([-v.camera_to_world[:3, 2] for v in views])
    metres = np.linalg.norm(position[:, None] - position[None], axis=-1)
    degrees = np.degrees(np.arccos(np.clip(look @ look.T, -1, 1)))
    return metres, degrees


def _near(capture: Capture, views: list[View], ref: int, share: np.ndarray, metres: np.ndarray, degrees: np.ndarray,
          rule: WalkRule) -> np.ndarray:
    """Which of `views` are near `views[ref]` by the keyframe draw's tests: by pose, or by seeing over its share of the
    reference's valid LiDAR pixels (`endtoend.seen_by_inputs`), asked only of frames past `rule.prefilter`."""
    from aomma.scoring.endtoend import lidar_valid, seen_by_inputs

    near = (metres[:, ref] < rule.near.near_m) & (degrees[:, ref] < rule.near.near_deg)
    near[ref] = True
    maybe = np.nonzero(~near & (share[:, ref] > rule.prefilter))[0]
    if len(maybe):
        reference = views[ref]
        depth, conf = capture.depth(reference)
        valid = lidar_valid(depth, conf)
        total = max(int(valid.sum()), 1)
        for f in maybe:
            if seen_by_inputs(capture, reference, depth.astype(float), valid, [views[f]]).sum() / total \
                    > rule.near.near_overlap:
                near[f] = True
    return near


def _thinned(indices: list[int], count: int) -> list[int]:
    """At most `count` of `indices`, evenly through them, first and last kept."""
    if len(indices) <= count:
        return list(indices)
    return [indices[i] for i in np.unique(np.round(np.linspace(0, len(indices) - 1, count)).astype(int))]


def draw(capture: Capture, inputs: list[View], pool: list[View], filtered_pool: list[View], rule: WalkRule,
         candidates: list[View] | None = None, fixed: list[View] | None = None) -> dict:
    """The walk's draw: of `pool` (the frames with depth and a photo, `inputs` among them, in walk order), the
    references and the frames given, by `rule`; then `rule.filtered` references from `filtered_pool`.

    Each reference is the candidate whose holding back loses the fewest cells measured by the frames still given
    (ties to the earlier frame). `candidates` (of `pool`) limits which frames may be references; `fixed` (of `pool`)
    are references before any is chosen, holding back the frames near them and counting towards `rule.references`.
    Returns the names by role, how many cells every frame and the given frames measured, and how many frames were
    weighed."""
    from aomma.data.arkitscenes import farthest_first, spread_from

    names = [v.name for v in pool]
    first = {v.name: i for i, v in enumerate(pool)}
    is_input = np.zeros(len(pool), bool)
    is_input[[first[v.name] for v in inputs]] = True
    matrix = cell_matrix([frame_cells(capture, v, rule.cell_m) for v in pool])
    common = (matrix @ matrix.T).toarray()
    share = common / np.maximum(np.diag(common), 1)[None, :]  # [f, r]: of r's cells, the share f measured too
    metres, degrees = _pose(pool)
    apart = ~((metres[:, is_input] < rule.apart_m) & (degrees[:, is_input] < rule.apart_deg)).any(1) & ~is_input
    allowed = None if candidates is None else {v.name for v in candidates}
    weighed = _thinned([i for i in range(len(pool)) if apart[i] and (allowed is None or names[i] in allowed)],
                       rule.candidates)
    held_first = [first[v.name] for v in fixed or []]
    near = {c: _near(capture, pool, c, share, metres, degrees, rule) for c in [*held_first, *weighed]}
    # A candidate an input is near could never be held back cleanly: the input is given whatever happens.
    weighed = [c for c in weighed if not (near[c] & is_input).any()]

    excluded = np.zeros(len(pool), bool)
    count = np.asarray(matrix.sum(0)).ravel()  # frames still given that measured each cell
    references: list[int] = []
    for r in held_first:
        references.append(r)
        new = np.nonzero(near[r] & ~excluded & ~is_input)[0]
        count -= np.asarray(matrix[new].sum(0)).ravel()
        excluded[new] = True
    for spacing in rule.spacings:
        while len(references) < rule.references:
            best, best_lost = None, None
            for c in weighed:
                if excluded[c] or any(max(metres[c, r] / rule.apart_m, degrees[c, r] / rule.apart_deg) < spacing
                                      for r in references):
                    continue
                new = np.nonzero(near[c] & ~excluded & ~is_input)[0]
                lost = int(((np.asarray(matrix[new].sum(0)).ravel() == count) & (count > 0)).sum())
                if best_lost is None or lost < best_lost:
                    best, best_lost = c, lost
            if best is None:
                break
            references.append(best)
            new = np.nonzero(near[best] & ~excluded & ~is_input)[0]
            count -= np.asarray(matrix[new].sum(0)).ravel()
            excluded[new] = True
    given = [names[i] for i in range(len(pool)) if not excluded[i] and not is_input[i]]
    held = [pool[r] for r in references]
    apart_filtered = [v for v in filtered_pool if all(spread_from(v, [i], rule.apart_m, rule.apart_deg) >= 1
                                                      for i in inputs)]
    filtered = farthest_first(apart_filtered, rule.filtered, inputs + held, rule.apart_m, rule.apart_deg)
    return {"inputs": [v.name for v in inputs], "references": [names[r] for r in references],
            "filtered": [v.name for v in filtered], "given": given, "frames": len(pool), "weighed": len(weighed),
            "cells_all": int((np.asarray(matrix.sum(0)).ravel() > 0).sum()), "cells_given": int((count > 0).sum()),
            "made": str(date.today())}


def _record(path: Path, rule: WalkRule) -> dict:
    """The draws already written at `path`, refusing a different rule; an empty record if none."""
    if not path.exists():
        return {"rule": asdict(rule), "captures": {}}
    record = json.loads(path.read_text())
    if record["rule"] != json.loads(json.dumps(asdict(rule))):
        raise SystemExit(f"{path} was drawn with rule {record['rule']}: the walk is never drawn again")
    return record


def assign(recording, rule: WalkRule | None = None, path: Path | None = None) -> dict:
    """An ARKitScenes recording's draw: read back if already written (never drawn again), else drawn and written."""
    from aomma.data.arkitscenes import RoleRule, choose_roles

    rule = rule or WalkRule()
    path = path or FILE
    record = _record(path, rule)
    if recording.video_id in record["captures"]:
        return record["captures"][recording.video_id]
    plain = type(recording)(recording.folder, sky=recording.sky)
    roles = choose_roles(plain, RoleRule(inputs=rule.inputs, references=0, seed=rule.seed, apart_m=rule.apart_m,
                                         apart_deg=rule.apart_deg))
    pool = sorted([v for v in plain.keyframes + plain.shots if v.depth_size], key=lambda v: v.info["timestamp"])
    inputs = [v for v in pool if roles.get(v.name) == "input"]
    entry = draw(plain, inputs, pool, plain.filtered_views, rule)
    record["captures"][recording.video_id] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return entry


def path_for(capture: Capture, refs: Path | None = None) -> Path:
    """Where a capture's walk is kept: with ARKitScenes' draws (`FILE`), or beside a scan's references."""
    if capture.source == "arkitscenes":
        return FILE
    from aomma.data.capture import REFS

    return (refs or REFS) / capture.name / "walk.json"


def assign_scan(scan, rule: WalkRule | None = None, refs: Path | None = None) -> dict:
    """One of our scans' walk (opened with its own shot roles): read back if already written (never drawn again),
    else drawn and written. Its inputs are its input shots and its board shots fixed references. With a stream, the
    rest of the references are chosen from its stream frames and the pool is those and its shots (`STREAM_RULE`);
    without, from its other shots, the pool its keyframes and shots. Frames showing the board are never in the pool;
    every frame in it has depth, in the order taken."""
    from aomma.data.capture import REFS
    from aomma.data.scanroles import keyframes_for_runs, roles_path, stream_for_runs

    refs = refs or REFS
    streamed = bool(scan.stream)
    rule = rule or (STREAM_RULE if streamed else WalkRule())
    path = path_for(scan, refs)
    record = _record(path, rule)
    if scan.name in record["captures"]:
        return record["captures"][scan.name]
    if not any(s.role == "reference" for s in scan.shots):
        raise SystemExit(f"{scan.name} has no reference shots: its roles come before its walk")
    chosen = json.loads(roles_path(scan.name, refs).read_text())["shots"] if roles_path(scan.name, refs).exists() else {}
    board = {name for name, c in chosen.items() if c.get("board_markers")}
    shots = [s for s in scan.shots if s.depth_size]
    frames = [v for v in (stream_for_runs(scan, refs) if streamed else keyframes_for_runs(scan, refs)) if v.depth_size]
    pool = sorted(frames + shots, key=lambda v: v.info["timestamp"])
    inputs = [s for s in shots if s.role == "input"]
    fixed = [s for s in shots if s.name in board]
    candidates = frames if streamed else [s for s in shots if s.role != "input" and s.name not in board]
    entry = draw(scan, inputs, pool, [], rule, candidates=candidates, fixed=fixed)
    # A board shot without depth is no frame of the pool, but stays a reference: the scorers judge at it as before.
    entry["references"] += [s.name for s in scan.shots if s.name in board and not s.depth_size]
    record["captures"][scan.name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return entry


def entry_of(video_id: str, path: Path | None = None) -> dict | None:
    """A video's draw as written, or None."""
    path = path or FILE
    return json.loads(path.read_text())["captures"].get(video_id) if path.exists() else None


def roles_of(video_id: str, path: Path | None = None) -> dict[str, str]:
    """A drawn video's shot roles, as `arkitscenes.Recording` takes them; empty if it has no draw."""
    entry = entry_of(video_id, path)
    if entry is None:
        return {}
    return ({n: "input" for n in entry["inputs"]} | {n: "reference" for n in entry["references"]}
            | {n: "filtered" for n in entry["filtered"]})


def given(capture: Capture, path: Path | None = None) -> list[View]:
    """The frames the walk gives the capture's runs beside its inputs, from its frozen draw: its keyframes or, on one
    of our scans with a stream, its stream frames; and on one of our scans the shots that are neither inputs nor
    references. Refused if it has no draw yet."""
    entry = entry_of(getattr(capture, "video_id", capture.name), path or path_for(capture))
    if entry is None:
        raise SystemExit(f"{capture.name}: its walk is not drawn yet (`aomma walk-draw`)")
    names = set(entry["given"])
    shots = [] if capture.source == "arkitscenes" else [s for s in capture.shots if s.name in names]
    return [k for k in capture.keyframes + capture.stream if k.name in names] + shots


def set_aside(path: Path | None = None) -> set[str]:
    """The videos set aside from every build under the walk (`SET_ASIDE`): their walks reach too little of their venue
    to say anything about the pipeline. Their draws stay; no masks are asked and no run is imported for them."""
    path = path or SET_ASIDE
    return set(json.loads(path.read_text())["videos"]) if path.exists() else set()
