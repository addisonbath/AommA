"""The audit of decided proposals: the user's eye on a sample of them, and what their verdicts decide.

The loop accepts on statistics alone, so a sample of its decisions is looked at by the user: three dev venues per
audited proposal, each shown before and after the change, judged better, worse, or can't see a difference
(specs/loop-protocol.md, "The audit"). Which proposals and venues are drawn is `auditdraw`'s, a seeded function of the
ledger. This module is the rest: the review page each drawn venue gets in the dashboard's Review tab, the verdicts
read back from it into the ledger, and the rules those verdicts feed:

- an accepted change judged worse on 2 of its 3 venues is reopened;
- a rejected change judged better on 2 of 3 is recorded as a wrong rejection, never reopened (the rejection stands:
  reopening it on the eye alone would let the eye overrule the statistics in the direction they refused);
- the visibility check on the floor (decision 8): if 2 of the first 5 completed audits come back "can't see a
  difference" on venues whose inputs moved by more than 5 cm, the score and the eye disagree, and a perception session
  is proposed before the floor is kept.

Dev only: the page reads dev score folders and runs, which agents may see whole. A venue that is held out is refused.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.loop.loopledger import Attempt, AuditDrawn, AuditVerdict, BlockStart, Entry, Outcome, Registered

# The user's own limit for judging depth by eye on one twin (7 Dec): an input whose seen score moved by more than this
# is one the eye should be able to see. It marks what the page shows and feeds the visibility check; no verdict or
# acceptance reads it.
MOVED_CM = 5.0
# 2 of 3 venues: a majority of the three each audit shows.
REOPEN_WORSE = 2
WRONG_REJECTION_BETTER = 2
# The visibility check: 2 of the first 5 completed audits unseen on inputs that moved past MOVED_CM.
VISIBILITY_FIRST = 5
VISIBILITY_UNSEEN = 2
# The reference whose seen score ranks the inputs: the LiDAR, which every view has and our own device shares.
REFERENCE = "lidar"
# The error maps' colour scale ends at the scorer's cap (endtoend.CAP_M, 50 cm), so a pixel at full colour is one the
# score counts at the cap.
ERROR_SCALE_M = 0.50

# The Review tab's three verdicts, as the audit means them, and the ledger's names for them.
MEANINGS = {
    "pass": "better: the twin after the change is closer to the room on these inputs",
    "fail": "worse: the twin after the change is further from the room",
    "unsure": "can't see a difference",
}
VERDICT_OF = {"pass": "better", "fail": "worse", "unsure": "cant-see"}
META = "audit.json"


def _latest_outcome(entries: list[Entry], proposal: str) -> Outcome | None:
    found = [e for e in entries if isinstance(e, Outcome) and e.proposal == proposal]
    return found[-1] if found else None


@dataclass
class Tally:
    """One proposal's audit so far. `finding`: "pending" until every drawn venue has a verdict; then, for an accepted
    change, "reopen" or "passed"; for a rejected or abandoned one, "wrong-rejection" or "rejection-stands"."""

    proposal: str
    result: str  # the proposal's latest outcome
    venues: list[str]
    verdicts: dict[str, str] = field(default_factory=dict)  # venue -> better / worse / cant-see
    unseen_moved: int = 0  # venues judged can't-see whose shown inputs moved past MOVED_CM
    complete_at: int | None = None  # index of the entry that completed it
    finding: str = "pending"


def tally(entries: list[Entry], proposal: str) -> Tally | None:
    """The proposal's audit from the ledger, or None if it was not drawn. A venue's later verdict replaces an
    earlier one (a verdict given again on the page)."""
    drawn = [e for e in entries if isinstance(e, AuditDrawn) and e.proposal == proposal]
    outcome = _latest_outcome(entries, proposal)
    if not drawn or outcome is None:
        return None
    t = Tally(proposal, outcome.result, list(drawn[0].venues))
    unseen: dict[str, bool] = {}
    for i, e in enumerate(entries):
        if isinstance(e, AuditVerdict) and e.proposal == proposal and e.venue in t.venues:
            t.verdicts[e.venue] = e.verdict
            unseen[e.venue] = e.verdict == "cant-see" and e.moved_over_5cm
            if t.complete_at is None and set(t.verdicts) == set(t.venues):
                t.complete_at = i
    t.unseen_moved = sum(unseen.values())
    if t.complete_at is None:
        return t
    worse = sum(v == "worse" for v in t.verdicts.values())
    better = sum(v == "better" for v in t.verdicts.values())
    if t.result == "accepted":
        t.finding = "reopen" if worse >= REOPEN_WORSE else "passed"
    else:
        t.finding = "wrong-rejection" if better >= WRONG_REJECTION_BETTER else "rejection-stands"
    return t


def tallies(entries: list[Entry]) -> list[Tally]:
    """Every drawn proposal's tally, in the order they were drawn."""
    drawn = list(dict.fromkeys(e.proposal for e in entries if isinstance(e, AuditDrawn)))
    return [t for t in (tally(entries, p) for p in drawn) if t is not None]


def visibility_check(entries: list[Entry]) -> str | None:
    """The message proposing a perception session when the first completed audits say the eye cannot see what the
    score moved; else None. Only the first VISIBILITY_FIRST completed audits count, in the order they completed: the
    check is on the floor as first set, before the loop's own changes could shape it. An audit counts as unseen
    when at least VISIBILITY_UNSEEN of its venues were judged can't-see on inputs that moved past MOVED_CM."""
    done = sorted((t for t in tallies(entries) if t.complete_at is not None), key=lambda t: t.complete_at)
    first = done[:VISIBILITY_FIRST]
    unseen = [t.proposal for t in first if t.unseen_moved >= VISIBILITY_UNSEEN]
    if len(unseen) >= VISIBILITY_UNSEEN:
        return (f"{len(unseen)} of the first {len(first)} audited changes came back \"can't see a difference\" "
                f"on inputs that moved more than {MOVED_CM:g} cm ({', '.join(unseen)}): the score and the eye "
                "disagree. A perception session is proposed before the floor is kept "
                "(specs/loop-protocol.md, \"The audit\").")
    return None


@dataclass
class InputMove:
    """How the change moved one input of a venue: its seen score before and after (mean over its views with a seen
    score in both), the view it moved most on, and the runs each arm built for it. An input with no view seen-scored
    in both arms is measured on the whole view instead (`measure`), so the page still shows it: a drawn venue whose
    inputs saw none of the reference views would otherwise give the eye nothing to judge. Only a seen move counts as
    `moved`, since the seen score is what acceptance reads."""

    venue: str
    input: str
    before_cm: float | None
    after_cm: float | None
    change_cm: float | None  # after minus before: negative is better
    view: str | None  # the view whose score moved most, for the pictures
    before_run: str
    after_run: str
    measure: str = "seen"  # "seen", or "whole" where no view is seen-scored in both arms

    @property
    def moved(self) -> bool:
        return self.measure == "seen" and self.change_cm is not None and abs(self.change_cm) > MOVED_CM


def input_moves(before_rows: list[dict], after_rows: list[dict], venue: str,
                reference: str = REFERENCE) -> list[InputMove]:
    """Each input of `venue` from two arms' `views.jsonl` rows: those measured on the seen score first, then those on
    the whole view, each the most moved first, and any with neither last. The arms must pair on this venue as
    `e2e-compare` pairs them."""
    from aomma.scoring.endtoend import pair_rows

    a = [r for r in before_rows if r["venue"] == venue and r["reference"] == reference]
    b = [r for r in after_rows if r["venue"] == venue and r["reference"] == reference]
    if not a:
        raise ValueError(f"no {reference} rows for venue {venue}")
    runs = [{r["input"]: r["run"] for r in rows} for rows in (a, b)]
    def scores(g, measure: str) -> tuple[float | None, float | None]:
        return (g.a_seen_cm, g.b_seen_cm) if measure == "seen" else (g.a_cm, g.b_cm)

    by_view = pair_rows(a, b, by_view=True)
    found = []
    for g in pair_rows(a, b):
        measure = "seen" if g.a_seen_cm is not None and g.b_seen_cm is not None else "whole"
        before_cm, after_cm = scores(g, measure)
        change = None if before_cm is None or after_cm is None else after_cm - before_cm
        moves = [(abs(y - x), v.view) for v in by_view if v.input == g.input
                 for x, y in [scores(v, measure)] if x is not None and y is not None]
        view = max(moves)[1] if moves and change is not None else None
        found.append(InputMove(venue, g.input, before_cm, after_cm, change, view, runs[0][g.input],
                               runs[1][g.input], measure))
    return sorted(found, key=lambda m: (m.change_cm is None, m.measure != "seen", -abs(m.change_cm or 0.0), m.input))


def error_image(rendered: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> Image.Image:
    """A depth-error map on the reference's grid: grey where the reference has no depth, white where the error is 0,
    red where the twin is behind the reference (too far), blue where it is in front, at full colour from
    ERROR_SCALE_M; black where the twin has nothing (unbuilt, which the score counts at the cap)."""
    error = np.where(np.isfinite(rendered), rendered - truth, np.nan)
    share = np.clip(np.abs(np.nan_to_num(error)) / ERROR_SCALE_M, 0, 1)
    rgb = np.ones(truth.shape + (3,))
    behind, front = error > 0, error < 0
    rgb[behind, 1] = rgb[behind, 2] = 1 - share[behind]
    rgb[front, 0] = rgb[front, 1] = 1 - share[front]
    rgb[~np.isfinite(rendered)] = 0.0
    rgb[~valid] = 0.6
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


def _view_pictures(move: InputMove, before: Path, after: Path, runs_root: Path, into: Path) -> list[dict]:
    """The photo of the reference view the input moved most on, and its error maps before and after."""
    from aomma.data.views import run_scan
    from aomma.scoring.endtoend import lidar_valid, reduce_render

    capture, _ = run_scan(runs_root / move.after_run)
    view = capture.view(move.view)
    truth, conf = capture.depth(view)
    valid = lidar_valid(truth, conf)
    into.mkdir(parents=True, exist_ok=True)
    pictures = []
    photo = into / f"{move.input}-photo.jpg"
    capture.photo(view).save(photo)
    pictures.append({"label": f"the room at reference view {move.view}", "path": str(photo)})
    for arm, folder, run in (("before", before, move.before_run), ("after", after, move.after_run)):
        render = folder / "renders" / run / f"{move.view}_{REFERENCE}.npy"
        path = into / f"{move.input}-{arm}.png"
        if render.is_file():
            error_image(reduce_render(np.load(render)), truth, valid).resize(
                (truth.shape[1] * 2, truth.shape[0] * 2), Image.NEAREST).save(path)
        pictures.append({"label": f"depth error {arm}", "path": str(path)})
    return pictures


def page(eye_root: Path, proposal: str, venue: str, before: Path, after: Path, runs_root: Path,
         change: str, work: Path) -> str:
    """Put one audited venue in the Review tab: per input of the venue, the most moved first, the photo and the
    depth-error maps before and after, marked when the input moved past MOVED_CM, with links to both twins in the
    3D viewer. Returns the item's id. The proposal's numbers are not shown: the eye judges the twins, not the score."""
    from aomma.dashboard import eye
    from aomma.data.arkitscenes import held_out_names

    if venue in held_out_names():
        raise ValueError("an audit shows dev venues only")
    from aomma.scoring.endtoend import read_rows

    moves = input_moves(read_rows(before), read_rows(after), venue)
    groups = []
    for move in moves:
        if move.view is None:
            continue
        if move.measure == "whole":
            mark = (f"whole view moved {abs(move.change_cm):.1f} cm: no reference view of it is scored on what the "
                    "input saw in both arms, so this is not a move acceptance reads")
        else:
            mark = f"moved {abs(move.change_cm):.1f} cm" if move.moved else f"moved {MOVED_CM:g} cm or less"
        groups.append({"label": f"input {move.input}", "note": mark,
                       "pictures": _view_pictures(move, before, after, runs_root, work / venue),
                       "links": [{"label": "before, in 3D", "url": f"/viewer/{move.before_run}"},
                                 {"label": "after, in 3D", "url": f"/viewer/{move.after_run}"}]})
    moved = any(m.moved for m in moves)
    item_id = eye.ask(
        eye_root, "audit", f"Audit: {proposal}, venue {venue}",
        "Is the twin closer to the room after the change, on these inputs?",
        text=("Red: the twin is behind the room (too far); blue: in front; black: nothing built; grey: no reference "
              f"depth. Full colour at {ERROR_SCALE_M * 100:.0f} cm. Inputs that moved more than {MOVED_CM:g} cm are "
              "the ones the eye should be able to see."),
        groups=groups, source=f"loop audit {proposal}", item_id=f"audit-{proposal}-{venue}", change=change,
        meanings=MEANINGS)
    (eye_root / item_id / META).write_text(json.dumps({
        "proposal": proposal, "venue": venue, "moved_over_5cm": moved,
        "moves": [asdict(m) for m in moves]}, indent=1))
    return item_id


def verdicts_from_eye(eye_root: Path, entries: list[Entry], commit: str, at: str) -> list[AuditVerdict]:
    """The audit verdicts given in the Review tab and not yet in the ledger, as ledger entries (the caller appends
    them). A verdict changed on the page after it was recorded is recorded again; `tally` takes the latest."""
    recorded = {(e.proposal, e.venue): e.verdict for e in entries if isinstance(e, AuditVerdict)}
    found = []
    for meta_path in sorted(eye_root.glob(f"audit-*/{META}")):
        verdict_path = meta_path.parent / "verdict.json"
        if not verdict_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        verdict = VERDICT_OF[json.loads(verdict_path.read_text())["verdict"]]
        if recorded.get((meta["proposal"], meta["venue"])) == verdict:
            continue
        found.append(AuditVerdict(at=at, commit=commit, proposal=meta["proposal"], venue=meta["venue"],
                                  verdict=verdict, moved_over_5cm=meta["moved_over_5cm"]))
    return found


@dataclass
class Arms:
    """What an audit compares, from the ledger: the block's dev baseline and the proposal's last attempt, both score
    folders in the proposal's confirming condition, and the dev venues where its target group costs anything."""

    condition: str
    before: Path
    after: Path
    dev_venues: list[str]
    target_venues: list[str]


def arms(entries: list[Entry], proposal: str, reference: str = REFERENCE) -> Arms:
    """The audit's two arms for `proposal`: the block's dev baseline (`BlockStart.dev_baseline_folders`) against its
    last attempt's score folder (`<round folder>/score-<condition>`, as `proposals.attempt_plan` writes it). The target
    venues are those whose baseline rows give the registered target group a seen cost above 0 (`cells_seen_cm`)."""
    from aomma.scoring.endtoend import read_rows

    registered = [e for e in entries if isinstance(e, Registered) and e.proposal == proposal]
    attempts = [e for e in entries if isinstance(e, Attempt) and e.proposal == proposal]
    if not registered or not attempts:
        raise LookupError(f"{proposal} has no {'registration' if not registered else 'attempt'} in the ledger")
    reg = registered[0]
    starts = [e for e in entries if isinstance(e, BlockStart) and e.block == reg.block]
    if not starts:
        raise LookupError(f"block {reg.block} has no start in the ledger")
    before = Path(starts[-1].dev_baseline_folders[reg.condition])
    after = Path(attempts[-1].round_folder) / f"score-{reg.condition}"
    rows = [r for r in read_rows(before) if r["reference"] == reference]
    dev_venues = sorted({r["venue"] for r in rows})
    targets = sorted({r["venue"] for r in rows if (r.get("cells_seen_cm") or {}).get(reg.target_group, 0) > 0})
    return Arms(reg.condition, before, after, dev_venues, targets)
