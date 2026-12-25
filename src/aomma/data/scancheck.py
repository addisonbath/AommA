"""Scan check: whether a scan's shots can be trusted, before any run is made from them or judged at them.

Each shot's LiDAR is set against the scan's LiDAR mesh, made over the whole mesh pass:
a shot whose pose is off lies away from it. All five scans so far lie within 1.4-3.0 cm
of it (median) on every shot. RoomPlan's walls are also checked (as
`Tools/check_shot_alignment.py` in AommACapture does), but only noted: furniture against
a wall and RoomPlan's own errors put a shot 5-27 cm from them that lies on the mesh
(Kitchen 002, OfficeScan 002). Its tracking and depth are read, and the printed marker is
looked for in it. Found in an input shot, the board would be in a run's photo, so the shot is
left out. Found in reference shots, it gives the phone's own scale: the board's distance
from its printed size alone (OpenCV), against the LiDAR's depth at its corners. A scan
whose board gives a scale off the LiDAR's is not used. A scan with the board in no view is
used, with a warning that its LiDAR's scale is unchecked (the user, 22 December: a missing
board is a warning, not a failure). A scan from before the board was part of the protocol
(no `marker` in `capture.json`) is not used; the first scans are in `scans/archive/`. The scan's session events (`diagnostics.json`) are listed when they fall during the shots.

Two files of ours beside the references say what the app cannot (the app's files stay
read-only to us): `marker_measured.json`, the board's square as measured with a ruler
(`{"square_mm": 35.0, "measured": "<when, how>"}`), since a typed value equal to the
designed one may never have been measured; and `use_anyway.json`, a failed check the
user has chosen to run on all the same (`{"problems": ["marker scale"], "why": ...,
"decided": ...}`): the scan still fails, says so, and is used.

Writes `refs/<scan>/scan_check.json`.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aomma.data.capture import REFS, Scan, View, _matrix, to_frame

# A LiDAR point further than this from every wall's plane is furniture or clutter.
_ON_WALL_M = 0.3
# How far past a wall's edges a point may lie and still count for it.
_EDGE_MARGIN_M = 0.1
# The fewest points on walls for a shot to say anything of them.
_MIN_WALL_POINTS = 200
# A shot whose LiDAR lies further than this from the scan's mesh (median) does not line up with the scan.
MESH_MAX_M = 0.05
# A shot whose wall points lie further than this from RoomPlan's walls (median) is noted.
WALL_MAX_M = 0.05
# A depth taken further than this from its image is noted: it is unprojected from its own pose, so it is not wrong.
_DEPTH_GAP_S = 0.1
# The fewest board corners found for a shot to count, as found or for scale.
_MIN_CORNERS = 6
# The LiDAR may be this far off the board's scale before the scan is not used.
SCALE_TOLERANCE = 0.01
# Session events that say the scan's tracking or mesh may have broken.
_BAD_EVENTS = ("interrupted", "failed", "memoryWarning", "meshAnchorRemoved", "meshAnchorCountDropped")


def wall_distances(scan: Scan, view: View) -> dict:
    """How far the view's sure LiDAR points on walls lie from RoomPlan's walls: the median over all of them, and by wall."""
    points, _ = scan.lidar_world(view)
    walls = scan.room.get("walls", [])
    distances = np.full((len(points), len(walls)), np.inf)
    for index, wall in enumerate(walls):
        local = to_frame(points, np.linalg.inv(_matrix(wall["transform"])))
        width, height = wall["dimensions"][:2]
        within = (np.abs(local[:, 0]) <= width / 2 + _EDGE_MARGIN_M) & (np.abs(local[:, 1]) <= height / 2 + _EDGE_MARGIN_M)
        distances[within, index] = np.abs(local[within, 2])
    if not walls:
        return {"median_m": None, "points": 0, "walls": {}}
    nearest = distances.argmin(axis=1)
    distance = distances[np.arange(len(points)), nearest]
    on = distance <= _ON_WALL_M
    by_wall = {
        f"wall_{index}": {"median_m": round(float(np.median(distance[on & (nearest == index)])), 4), "points": int((on & (nearest == index)).sum())}
        for index in range(len(walls)) if (on & (nearest == index)).sum() >= 50
    }
    return {"median_m": round(float(np.median(distance[on])), 4) if on.sum() >= _MIN_WALL_POINTS else None,
            "points": int(on.sum()), "walls": by_wall}


def mesh_distance(scan: Scan, view: View, tree: cKDTree) -> dict:
    """How far the view's sure LiDAR points lie from the scan's mesh: the median, and the share within 3 cm."""
    points, _ = scan.lidar_world(view)
    distance, _ = tree.query(points)
    return {"median_m": round(float(np.median(distance)), 4), "within_3cm": round(float((distance < 0.03).mean()), 3)}


def board(marker: dict):
    """The OpenCV ChArUco board `capture.json`'s marker describes, at its measured square size if there is one."""
    import cv2

    square = (marker.get("measuredSquareMillimetres") or marker["squareMillimetres"]) / 1000
    # The printed marker shrinks with its square: the board is printed whole, at one scale.
    printed_marker = marker["markerMillimetres"] / 1000 * square / (marker["squareMillimetres"] / 1000)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, marker["dictionary"]))
    return cv2.aruco.CharucoBoard((marker["squaresX"], marker["squaresY"]), square, printed_marker, dictionary)


def markers_seen(view: View, charuco) -> int:
    """How many of the board's printed markers are found in the view's image. Any at all means a run given the image
    would see the board: on Testy1 a whole board on the floor 2 m off gave 4 markers but only 2 corners, too few to
    measure by (`_MIN_CORNERS`) yet plainly in the photo."""
    import cv2

    image = cv2.imread(str(view.image), cv2.IMREAD_GRAYSCALE)
    _, _, _, marker_ids = cv2.aruco.CharucoDetector(charuco).detectBoard(image)
    return 0 if marker_ids is None else int(len(marker_ids))


def board_points(view: View, charuco) -> tuple[np.ndarray, np.ndarray] | None:
    """The board's corners found in the view's image, on the board (metres) and in the image (pixels), if enough are."""
    import cv2

    image = cv2.imread(str(view.image), cv2.IMREAD_GRAYSCALE)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(charuco).detectBoard(image)
    if ids is None or len(ids) < _MIN_CORNERS:
        return None
    on_board, in_image = charuco.matchImagePoints(corners, ids)
    return on_board, in_image


def _coefficients(distortion: tuple[float, float] | None) -> np.ndarray | None:
    return None if distortion is None else np.array([distortion[0], distortion[1], 0.0, 0.0, 0.0])


def _reprojection(view: View, on_board: np.ndarray, in_image: np.ndarray, coefficients) -> np.ndarray | None:
    """Each corner's distance (pixels) from where the board's pose, solved under `coefficients`, puts it."""
    import cv2

    solved, rotation, translation = cv2.solvePnP(on_board, in_image, view.k, coefficients)
    if not solved:
        return None
    projected, _ = cv2.projectPoints(on_board, rotation, translation, view.k, coefficients)
    return np.linalg.norm(projected.reshape(-1, 2) - in_image.reshape(-1, 2), axis=1)


def fit_distortion(found: list[tuple[View, np.ndarray, np.ndarray]]) -> dict | None:
    """The lens's radial distortion (k1, k2), fitted over every view of one kind that found the board, with each view's
    intrinsics as ARKit gave them and its own board pose.

    ARKit's intrinsics are a pinhole's, but its images are not undistorted: on Testy2 a board near the frame's edge
    or close to the camera read up to 3.7% off the LiDAR where centred, far ones read 0.8%, and fitting k1 and k2 over
    the scan's shots brought the median to 0.3% (KitchenNew, the same phone, gave nearly the same k1 and k2). The board
    is flat and its squares known, so the fit needs nothing but the views; it is made per scan and per kind of view
    (stills and video keyframes are made differently). None with fewer than two views: one view can trade the
    distortion for its pose."""
    from scipy.optimize import minimize

    if len(found) < 2:
        return None

    def cost(k: np.ndarray) -> float:
        errors = [_reprojection(view, on_board, in_image, _coefficients(tuple(k))) for view, on_board, in_image in found]
        return sum(float((e**2).sum()) if e is not None else 1e12 for e in errors)

    corners = sum(len(on_board) for _, on_board, _ in found)
    fitted = minimize(cost, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4}).x
    return {"k1": round(float(fitted[0]), 5), "k2": round(float(fitted[1]), 5), "views": len(found),
            "rms_px_pinhole": round(float(np.sqrt(cost(np.zeros(2)) / corners)), 3),
            "rms_px_fitted": round(float(np.sqrt(cost(fitted) / corners)), 3)}


def find_board(scan: Scan, view: View, charuco, distortion: tuple[float, float] | None = None) -> dict | None:
    """The board in the view's image, if found: how many corners, its distance by its printed size, and the LiDAR's
    depth over that distance at the corners it is sure of (1 is right; the median). With `distortion` (k1, k2) the
    board's pose is solved through it, and the LiDAR read where each corner would lie without it, since the depth map
    is a pinhole's."""
    import cv2

    points = board_points(view, charuco)
    if points is None:
        return None
    on_board, in_image = points
    coefficients = _coefficients(distortion)
    solved, rotation, translation = cv2.solvePnP(on_board, in_image, view.k, coefficients)
    if not solved:
        return None
    turn, _ = cv2.Rodrigues(rotation)
    # OpenCV's camera looks down +z, so z is the depth along the camera's axis, as the LiDAR's is.
    depth = (on_board.reshape(-1, 3) @ turn.T + translation.ravel())[:, 2]
    pinhole = in_image if coefficients is None else cv2.undistortPoints(in_image, view.k, coefficients, P=view.k)
    # OpenCV's pixel centres are whole numbers; `depth_at` takes the first pixel's centre at 0.5.
    lidar = scan.depth_at(view, pinhole.reshape(-1, 2) + 0.5) if view.depth_size else np.full(len(depth), np.nan)
    sure = np.isfinite(lidar)
    return {
        "corners": int(len(on_board)),
        "distance_m": round(float(depth.mean()), 3),
        "lidar_over_board": round(float(np.median(lidar[sure] / depth[sure])), 4) if sure.sum() >= _MIN_CORNERS else None,
    }


def pose_facts(info: dict) -> tuple[dict, str | None]:
    """Where a shot's pose came from (scan contract 0.7) and a note to report, or None.

    From 0.7 the app re-reads each shot's pose from an ARKit anchor when the session ends, so a correction ARKit made to
    its map after the shot is carried into it: Living3's 005-007 sat about 5 cm off 003-004, with tracking normal
    throughout. A scan before 0.7 has no `poseSource`: its poses are as captured. Reported, not judged."""
    source = info.get("poseSource")
    if source is None:
        return {"source": "capture", "contract": "before 0.7"}, None
    found = {"source": source, "note": info.get("poseNote"), "anchor": info.get("poseAnchor")}
    correction = info.get("poseCorrection") or {}
    if source == "anchor":
        found["moved_cm"], found["moved_deg"] = correction.get("translationCm"), correction.get("rotationDegrees")
        if found["moved_cm"] is None or found["moved_deg"] is None:
            note = "its pose was carried to ARKit's final map (the correction not recorded)"
        else:
            note = f"its pose moved {found['moved_cm']:.1f} cm, {found['moved_deg']:.1f} deg to ARKit's final map"
    else:
        note = "its pose is as captured, not carried to ARKit's final map"
    if found["note"]:
        note += f" ({found['note']})"
    return found, note


def check_shot(scan: Scan, view: View, charuco, tree: cKDTree | None,
               distortion: tuple[float, float] | None = None) -> dict:
    """One shot's facts and its problems; a shot with a problem is not used (as an input or to judge at)."""
    problems, notes = [], []
    found = {"role": view.role, "label": view.label, "high_resolution": view.info.get("highResolution"),
             "tracking": view.info.get("trackingState"), "mapping": view.info.get("worldMappingStatus")}
    gap = abs(view.info.get("timestamp", 0) - view.info.get("depthTimestamp", view.info.get("timestamp", 0)))
    found["depth_gap_s"] = round(gap, 3)
    if gap > _DEPTH_GAP_S:
        notes.append(f"its depth is {gap:.2f} s from its image")
    if found["tracking"] not in (None, "normal"):
        problems.append(f"tracking was {found['tracking']}")
    if found["mapping"] in ("notAvailable", "limited"):
        notes.append(f"world mapping was {found['mapping']}")
    found["pose"], pose_note = pose_facts(view.info)
    if pose_note:
        notes.append(pose_note)
    if view.depth_size is None:
        problems.append("no depth")
    else:
        if tree is not None:
            found["mesh"] = mesh_distance(scan, view, tree)
            if found["mesh"]["median_m"] > MESH_MAX_M:
                problems.append(f"its LiDAR lies {found['mesh']['median_m'] * 100:.1f} cm from the scan's mesh (median)")
        else:
            notes.append("the scan has no mesh to check it against")
        found["walls"] = wall_distances(scan, view)
        median = found["walls"]["median_m"]
        if median is not None and median > WALL_MAX_M:
            notes.append(f"its LiDAR lies {median * 100:.1f} cm from RoomPlan's walls (median)")
    found["board"] = find_board(scan, view, charuco, distortion) if charuco is not None else None
    found["board_markers"] = markers_seen(view, charuco) if charuco is not None else None
    if (found["board"] or found["board_markers"]) and view.role == "input":
        problems.append("the marker board is in it, and a run would see it")
    found["problems"], found["notes"] = problems, notes
    found["ok"] = not problems
    return found


def marker_scale(marker: dict | None, views: dict[str, dict], measured: bool | None = None) -> dict:
    """The phone's scale from the board in the reference shots and keyframes: the LiDAR's depth over the board's, the
    median over them. Each view alone scatters by about 1% (OfficeScan: 0.994-1.015 over 12 views), so all are taken.
    `measured` says the square was measured; without it, a typed value unlike the designed one is taken as measured."""
    if marker is None:
        return {"status": "no marker: the scan is from before the protocol", "ok": False}
    ratios = {name: s["board"]["lidar_over_board"] for name, s in views.items()
              if s["role"] in ("reference", "keyframe") and s["board"] and s["board"]["lidar_over_board"] is not None}
    # The app starts from the designed size, so a value equal to it may not have been measured (scan-contract.md).
    if measured is None:
        measured = marker.get("measuredSquareMillimetres") not in (None, marker["squareMillimetres"])
    if not ratios:
        # Warned of, not refused (`check_scan`): the scale is unchecked, not found wrong.
        return {"status": "board in no reference shot: no marker scale", "measured": measured, "ok": True,
                "warning": "the board is in no view, so the LiDAR's scale is unchecked"}
    ratio = float(np.median(list(ratios.values())))
    off = abs(ratio - 1) > SCALE_TOLERANCE
    if not off:
        status = "within tolerance"
    elif measured:
        status = f"off by {ratio - 1:+.1%}: not used until that is understood"
    else:
        status = f"off by {ratio - 1:+.1%}, but the board's square may never have been measured"
    return {"status": status, "lidar_over_board": round(ratio, 4), "by_view": ratios,
            "spread": round(float(np.ptp(list(ratios.values()))), 4),
            "per_view_sd": round(float(np.std(list(ratios.values()))), 4), "measured": measured,
            "square_mm": marker.get("measuredSquareMillimetres") or marker["squareMillimetres"],
            # The square the LiDAR says was printed: what the board would need to be for a ratio of 1.
            "square_from_lidar_mm": round(ratio * (marker.get("measuredSquareMillimetres") or marker["squareMillimetres"]), 1),
            "ok": not (off and measured)}


def session_events(scan: Scan) -> list[dict]:
    """Session events that may have broken tracking or the mesh, from the first shot or keyframe on, one entry for each
    kind and detail between two shots, with how many there were."""
    views = scan.shots + scan.keyframes
    start = min((v.info["timestamp"] for v in views), default=0.0)
    found = []
    for event in scan.diagnostics.get("sessionEvents", []):
        bad = event["kind"] in _BAD_EVENTS or (event["kind"] == "trackingState" and event.get("detail") != "normal")
        if bad and event["time"] >= start:
            after = [s.name for s in scan.shots if s.info["timestamp"] <= event["time"]]
            # A removed mesh anchor's detail is its id: those are counted together.
            detail = None if event["kind"] == "meshAnchorRemoved" else event.get("detail")
            entry = {"kind": event["kind"], "detail": detail, "after_shot": after[-1] if after else None}
            same = [f for f in found if {k: f[k] for k in entry} == entry]
            if same:
                same[0]["count"] += 1
            else:
                found.append(entry | {"count": 1})
    return found


def _measured(scan_name: str, refs: Path) -> dict | None:
    path = refs / scan_name / "marker_measured.json"
    return json.loads(path.read_text()) if path.exists() else None


def measured_marker(scan: Scan, refs: Path = REFS) -> dict | None:
    """The board `capture.json` describes, at the square size measured with a ruler where ours says so; None if the
    scan has no board."""
    marker = scan.capture.get("marker")
    measured = _measured(scan.name, refs)
    return marker | {"measuredSquareMillimetres": measured["square_mm"]} if marker and measured else marker


def check_scan(scan: Scan, refs: Path = REFS) -> dict:
    """Check every shot and the scan as a whole; writes and returns `refs/<scan>/scan_check.json`."""
    ours = refs / scan.name
    measured = _measured(scan.name, refs)
    marker = measured_marker(scan, refs)
    charuco = board(marker) if marker else None
    tree = cKDTree(scan.mesh) if (scan.folder / "mesh.usda").exists() and len(scan.mesh) else None
    # The lens's distortion, fitted per kind of view over those that show the board (`fit_distortion`).
    lens: dict[str, dict | None] = {}
    if charuco is not None:
        for kind, views in (("shots", scan.shots), ("keyframes", [k for k in scan.keyframes if k.depth_size])):
            found = [(view, *points) for view in views if (points := board_points(view, charuco)) is not None]
            lens[kind] = fit_distortion(found)
    distortion = {kind: (fit["k1"], fit["k2"]) if fit else None for kind, fit in lens.items()}
    shots = {view.name: check_shot(scan, view, charuco, tree, distortion.get("shots")) for view in scan.shots}
    keyframes = {
        f"keyframe {view.name}": {"role": "keyframe", "board": find_board(scan, view, charuco, distortion.get("keyframes"))}
        for view in scan.keyframes if charuco is not None and view.depth_size
    }
    scale = marker_scale(marker, shots | keyframes, measured=True if measured else None)
    if lens:
        scale["lens_distortion"] = lens
    if measured:
        scale["measured_how"] = measured.get("measured")
    events = session_events(scan)
    problems = [] if scale["ok"] else [f"marker scale: {scale['status']}"]
    if not any(s["ok"] and s["role"] == "input" for s in shots.values()):
        problems.append("no usable input shot")
    warnings = [f"marker scale: {scale['warning']}"] if "warning" in scale else []
    result = {
        "scan": str(scan.folder), "shots": shots, "marker_scale": scale, "events": events,
        "problems": problems, "warnings": warnings, "ok": not problems,
    }
    anyway = json.loads((ours / "use_anyway.json").read_text()) if (ours / "use_anyway.json").exists() else None
    if problems and anyway and all(any(p.startswith(allowed) for allowed in anyway["problems"]) for p in problems):
        result["used_anyway"] = anyway
    out = refs / scan.name / "scan_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def usable(result: dict) -> bool:
    """Whether runs may be made from a checked scan: it passed, or the user chose to use it despite what failed."""
    return result["ok"] or "used_anyway" in result


def load_check(scan_name: str, refs: Path = REFS) -> dict | None:
    """The scan's check, if it has been made."""
    path = refs / scan_name / "scan_check.json"
    return json.loads(path.read_text()) if path.exists() else None


def usable_shots(scan_name: str, refs: Path = REFS, poses: bool = True) -> set[str] | None:
    """The shots that passed the scan's check, or None if it has not been checked (every shot is then used). With
    `poses`, less those whose pose failed gate 0 (`aomma pose-check`): the shots fit to judge, score or give references
    for others. A shot's own run, judges and score don't use this: a failed pose only notes them (`pose_failures`)."""
    check = load_check(scan_name, refs)
    if check is None:
        return None
    left = pose_failures(scan_name, refs) if poses else {}
    return {name for name, shot in check["shots"].items() if shot["ok"] and name not in left}


def pose_failures(scan_name: str, refs: Path = REFS) -> dict[str, str]:
    """The shots whose pose failed gate 0, each with why (`refs/<scan>/pose_check.json`). Empty if
    the scan's poses have not been checked or no bar is set yet."""
    path = refs / scan_name / "pose_check.json"
    if not path.exists():
        return {}
    found = json.loads(path.read_text())
    return {name: shot["verdict"]["why"] for name, shot in found["shots"].items()
            if shot.get("verdict") and not shot["verdict"]["ok"]}


def describe(result: dict) -> list[str]:
    """The check as lines to print."""
    lines = []
    for name, shot in result["shots"].items():
        mesh = shot.get("mesh", {}).get("median_m")
        facts = [shot["role"], f"mesh {mesh * 100:.1f} cm" if mesh is not None else "mesh -"]
        if shot["board"]:
            ratio = shot["board"]["lidar_over_board"]
            facts.append(f"board at {shot['board']['distance_m']:.2f} m" + (f", LiDAR x{ratio:.3f}" if ratio else ""))
        verdict = "ok" if shot["ok"] else "LEFT OUT: " + "; ".join(shot["problems"])
        lines.append(f"  shot {name} ({', '.join(facts)}): {verdict}" + (f" ({'; '.join(shot['notes'])})" if shot["notes"] else ""))
    lines.append(f"  marker scale: {result['marker_scale']['status']}"
                 + (f" (LiDAR x{result['marker_scale']['lidar_over_board']:.3f} the board's over {len(result['marker_scale']['by_view'])} "
                    f"views, each +-{result['marker_scale']['per_view_sd']:.1%}; printed square by the LiDAR "
                    f"{result['marker_scale']['square_from_lidar_mm']} mm against {result['marker_scale']['square_mm']} mm"
                    + (", measured" if result["marker_scale"]["measured"] else "") + ")"
                    if "lidar_over_board" in result["marker_scale"] else ""))
    for kind, fit in result["marker_scale"].get("lens_distortion", {}).items():
        lines.append(f"  lens distortion over {kind}: " + (f"k1 {fit['k1']:+.3f}, k2 {fit['k2']:+.3f} over {fit['views']} "
                     f"views, board corners {fit['rms_px_pinhole']} px rms as a pinhole, {fit['rms_px_fitted']} px with it"
                     if fit else "not fitted (fewer than two views show the board): read as a pinhole"))
    for event in result["events"]:
        lines.append(f"  event {event['kind']}" + (f" ({event['detail']})" if event["detail"] else "")
                     + (f" x{event['count']}" if event["count"] > 1 else "") + f", after shot {event['after_shot']}")
    for warning in result.get("warnings", []):
        lines.append(f"  WARNING {warning}")
    if result["ok"]:
        lines.append("scan ok" + (" (with warnings)" if result.get("warnings") else ""))
    elif "used_anyway" in result:
        lines.append(f"SCAN FAILED, USED ANYWAY: {'; '.join(result['problems'])} (why: {result['used_anyway']['why']})")
    else:
        lines.append("SCAN NOT USED: " + "; ".join(result["problems"]))
    return lines
