"""Shot roles for our own scans when the capture app leaves them to us (scan contract 0.10, `role` "auto").

From 0.10 the person no longer marks a shot as input or reference: the app asks for a few shots of the marker board,
then shots around the room, and writes every role as "auto". Two things decide the roles here, for two reasons:

- A shot that shows the board is never an input, because a run would see the board. It is held back as a reference,
  where it gives the phone's scale (`scancheck.marker_scale`) and is a view to judge at like any other: the board
  lies flat on a surface, so it changes the room's depth by millimetres over a small patch.
- Of the shots without the board, which are held back is chosen by seeded code, as ARKitScenes' are
  (`arkitscenes.choose_roles`): farthest-first from the views already held back, so the references spread over the
  room instead of all looking at the board's corner. The rest are inputs, except one that stands within both "apart"
  limits of a drawn reference: given to a run, it would make that reference little more than a view the run was
  given, so it is set aside, used for neither. Nearness to a board shot sets nothing aside: the board is shot from all
  round, so on Testy2 every room shot stood near one and none was left to be an input; a board shot could never be
  an input anyway, and is held back for its scale first.

Keyframes go the same way: one that shows the board is never given to a run (`keyframes_for_runs`), though it still
serves the scale check and the references. That holds for every scan with a board, whatever its contract, and for
the frames of its dense stream (`stream_for_runs`).

The roles are written once to `refs/<scan>/shot_roles.json`, with the rule that made them and why each shot got its
role (the board's corners found, or the draw), and never drawn again: every pairing of runs rests on them, so changing
them is a measure change. `Scan.shots` reads them back for its "auto" shots; until they are written, such a shot has
the role "auto", which every reader takes for neither input nor reference.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from aomma.data.capture import REFS, Scan, View

AUTO = "auto"
# A shot used for neither role: too near a reference to be an input (see the module's docstring).
UNUSED = "unused"
ROLES_FILE = "shot_roles.json"
BOARD_KEYFRAMES_FILE = "board_keyframes.json"
BOARD_STREAM_FILE = "board_stream.json"
# The fewest of the board's markers found for a keyframe to count as showing it; as `ScanRoleRule.min_markers`.
KEYFRAME_MIN_MARKERS = 1


@dataclass(frozen=True)
class ScanRoleRule:
    """How an "auto" scan's shots without the board are dealt into inputs and references."""

    # The share of the shots without the board held back as references. A third leaves most shots as inputs (each is
    # a run) while the references still reach the parts of the room the board shots don't see. Before 0.10 the person
    # held back about half (KitchenNew: 8 of 17), but those included the board shots, which are now held back apart.
    # At least one is held back whenever two or more shots lack the board, so the room is judged somewhere off it.
    held_back: float = 1 / 3
    seed: int = 20261207
    # The same limits as ARKitScenes' references (`arkitscenes.RoleRule`): nearer than this in position and in heading
    # to an input, a reference says little about views the run was not given.
    apart_m: float = 0.5
    apart_deg: float = 30.0
    # The fewest of the board's printed markers found for a shot to count as showing it. One: a board too far or too
    # oblique to measure is still in the photo, and a run must not see it (`scancheck.markers_seen`).
    min_markers: int = 1
    # Which rule this is, beyond its numbers: 2 sets an input aside only when it is near a drawn reference, not near a
    # board shot. Roles written by an earlier version are refused, not silently read as this one's.
    version: int = 2


def _apart(view: View, other: View, rule: ScanRoleRule) -> bool:
    metres, degrees = view.distance_to(other)
    return metres >= rule.apart_m or degrees >= rule.apart_deg


def _spread(view: View, taken: list[View], rule: ScanRoleRule) -> float:
    """How far `view` is from its nearest taken view, position and heading each in units of their "apart" limit."""
    return min(max(m / rule.apart_m, d / rule.apart_deg) for m, d in (view.distance_to(t) for t in taken))


def choose(name: str, shots: list[View], boards: dict[str, dict | None], rule: ScanRoleRule) -> dict[str, dict]:
    """Each shot's role and why, given what was found of the board in each (`boards`: `{"markers": n, "corners": n}`,
    or None where none of it was).

    A shot with no depth is never a reference without the board (nothing to judge against), but may be an input."""
    def shows(shot: View) -> bool:
        return bool(boards.get(shot.name)) and boards[shot.name]["markers"] >= rule.min_markers

    with_board = [s for s in shots if shows(s)]
    rest = [s for s in shots if not shows(s)]
    found = {s.name: {"role": "reference", "why": "the board is in it", "board_markers": boards[s.name]["markers"],
                      "board_corners": boards[s.name]["corners"]} for s in with_board}
    candidates = [s for s in rest if s.depth_size]
    count = min(max(1, round(len(rest) * rule.held_back)), len(rest) - 1) if len(rest) >= 2 else 0
    count = min(count, len(candidates))
    held: list[View] = []
    if count:
        taken = list(with_board)
        if not taken:
            # No board shot to spread from: the first reference is drawn by the seed and the scan's name.
            draw = int(hashlib.sha256(f"{rule.seed}:{name}".encode()).hexdigest()[:8], 16)
            first = sorted(candidates, key=lambda s: s.name)[draw % len(candidates)]
            held.append(first)
            candidates.remove(first)
        while candidates and len(held) < count:
            best = max(candidates, key=lambda s: _spread(s, taken + held, rule))
            held.append(best)
            candidates.remove(best)
    for shot in held:
        found[shot.name] = {"role": "reference", "why": "held back by the draw, farthest from the views already held back",
                            "board_markers": 0, "board_corners": None}
    for shot in rest:
        if shot in held:
            continue
        near = [r.name for r in held if not _apart(shot, r, rule)]
        found[shot.name] = ({"role": UNUSED, "why": f"within {rule.apart_m} m and {rule.apart_deg} deg of reference "
                             f"{', '.join(near)}", "board_markers": 0, "board_corners": None} if near else
                            {"role": "input", "why": "no board, not held back", "board_markers": 0, "board_corners": None})
    return {s.name: found[s.name] for s in shots}


def roles_path(scan_name: str, refs: Path = REFS) -> Path:
    return refs / scan_name / ROLES_FILE


def needs_roles(scan: Scan) -> bool:
    """Whether any of the scan's shots leaves its role to us."""
    return any(AUTO in (s.info.get("role"), s.info.get("appRole")) for s in scan.shots)


def assign(scan: Scan, refs: Path = REFS, rule: ScanRoleRule | None = None) -> dict:
    """The scan's roles: read back if already written (never drawn again), else chosen and written. Asking for a
    different rule than the one written is an error, not a redraw."""
    from aomma.data.scancheck import board, find_board, markers_seen, measured_marker

    rule = rule or ScanRoleRule()
    path = roles_path(scan.name, refs)
    if path.exists():
        record = json.loads(path.read_text())
        if record["rule"] != asdict(rule):
            raise SystemExit(f"{path} was drawn with rule {record['rule']}: shot roles are never drawn again")
        return record
    marker = measured_marker(scan, refs)
    if marker is None:
        raise SystemExit(f"{scan.name}: its shots leave their roles to us, but capture.json describes no marker board")
    charuco = board(marker)
    auto = [s for s in scan.shots if s.info.get("role") == AUTO]
    boards = {}
    for shot in auto:
        markers = markers_seen(shot, charuco)
        measured = find_board(scan, shot, charuco) if markers else None
        boards[shot.name] = {"markers": markers, "corners": measured["corners"] if measured else None} if markers else None
    record = {"scan": scan.name, "rule": asdict(rule), "made": str(date.today()), "shots": choose(scan.name, auto, boards, rule)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record


def counts(record: dict) -> dict[str, int]:
    """How many shots got each role, and how many of the references show the board: what a held-out scan may show."""
    shots = record["shots"].values()
    found = {role: sum(1 for s in shots if s["role"] == role) for role in ("input", "reference", UNUSED)}
    found["references_with_board"] = sum(1 for s in shots if s["role"] == "reference" and s["board_markers"])
    return found


def _board_frames(scan, refs: Path, views: list[View], file: str, key: str) -> dict[str, int]:
    """Of `views`, those that show the board, each with how many of its markers were found: read back if already
    written to `refs/<scan>/<file>` (under `key`), else found and written once. A capture with no board (ARKitScenes,
    or a scan from before the board) has none."""
    from aomma.data.scancheck import board, markers_seen, measured_marker

    if getattr(scan, "source", None) != "aommacapture":
        return {}
    path = refs / scan.name / file
    if path.exists():
        record = json.loads(path.read_text())
        if record["min_markers"] != KEYFRAME_MIN_MARKERS:
            raise SystemExit(f"{path} was found with min_markers {record['min_markers']}: never found again")
        return record[key]
    marker = measured_marker(scan, refs)
    found = {}
    if marker is not None:
        charuco = board(marker)
        found = {v.name: n for v in views if (n := markers_seen(v, charuco)) >= KEYFRAME_MIN_MARKERS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scan": scan.name, "min_markers": KEYFRAME_MIN_MARKERS, "made": str(date.today()),
                                key: found}, indent=1) + "\n")
    return found


def board_keyframes(scan, refs: Path = REFS) -> dict[str, int]:
    """The scan's keyframes that show the board (`refs/<scan>/board_keyframes.json`), found once."""
    return _board_frames(scan, refs, scan.keyframes if getattr(scan, "source", None) == "aommacapture" else [],
                         BOARD_KEYFRAMES_FILE, "keyframes")


def board_stream(scan, refs: Path = REFS) -> dict[str, int]:
    """The scan's stream frames that show the board (`refs/<scan>/board_stream.json`), found once in the unpacked
    frames: a stream frame is given to a run as a keyframe is, so one showing the board must be kept out the same way."""
    views = scan.stream if getattr(scan, "source", None) == "aommacapture" else []
    if views and not (refs / scan.name / BOARD_STREAM_FILE).exists() and not views[0].image.exists():
        raise SystemExit(f"{scan.name}: its stream is not unpacked yet (`aomma stream-unpack {scan.folder}`)")
    return _board_frames(scan, refs, views, BOARD_STREAM_FILE, "frames")


def keyframes_for_runs(scan, refs: Path = REFS) -> list[View]:
    """The keyframes a run may be drawn from: all but those showing the board. The draw (`keyframes.assign`) takes
    its candidates from here, never from `scan.keyframes`, which keeps the board's for the scale check and the
    references; a run is then given only the drawn ones (`keyframes.given`)."""
    shown = board_keyframes(scan, refs)
    return [k for k in scan.keyframes if k.name not in shown]


def stream_for_runs(scan, refs: Path = REFS) -> list[View]:
    """The stream frames a run may be given: all but those showing the board (`board_stream`), as for keyframes."""
    shown = board_stream(scan, refs)
    return [v for v in scan.stream if v.name not in shown]
