import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aomma.data import scancheck
from aomma.data.capture import Scan, View, contents, import_capture
from aomma.data.scanroles import (AUTO, UNUSED, ScanRoleRule, assign, board_keyframes, choose, counts, keyframes_for_runs,
                             needs_roles, roles_path)

MARKER = {"type": "charuco", "dictionary": "DICT_5X5_100", "squaresX": 5, "squaresY": 7,
          "squareMillimetres": 35.0, "markerMillimetres": 26.0}
WIDTH, HEIGHT, FX = 600, 800, 560.0


def pose(x: float, heading_deg: float = 0.0) -> np.ndarray:
    """A camera 1.5 m up at (x, 0) in ARKit's world, turned `heading_deg` about up."""
    turn = np.radians(heading_deg)
    matrix = np.eye(4)
    matrix[:3, :3] = [[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]]
    matrix[:3, 3] = [x, 1.5, 0]
    return matrix


def view(name: str, x: float, heading_deg: float = 0.0, depth: bool = True) -> View:
    matrix = pose(x, heading_deg)
    return View(name=name, kind="shot", role=AUTO, label="", camera_to_world=matrix, depth_to_world=matrix,
                k=np.eye(3), size=(WIDTH, HEIGHT), depth_size=(6, 8) if depth else None, image=Path(f"{name}.jpg"), info={})


BOARD = {"markers": 17, "corners": 20}


def test_board_shots_are_held_back_and_the_draw_spreads_from_them():
    shots = [view("000", 0.0), view("001", 0.2)] + [view(f"{i:03d}", i - 1.0) for i in range(2, 8)]
    boards = {"000": BOARD, "001": BOARD}
    roles = choose("Scan-Toy-1", shots, boards, ScanRoleRule())
    assert {n for n, r in roles.items() if r["role"] == "reference" and r["board_markers"]} == {"000", "001"}
    # Six shots without the board, a third held back: farthest from the board first (x = 6), then the one farthest
    # from both (x = 3); the rest are inputs.
    assert {n for n, r in roles.items() if r["role"] == "reference" and not r["board_markers"]} == {"007", "004"}
    assert {n for n, r in roles.items() if r["role"] == "input"} == {"002", "003", "005", "006"}
    assert counts({"shots": roles}) == {"input": 4, "reference": 4, UNUSED: 0, "references_with_board": 2}


def test_a_shot_beside_a_drawn_reference_is_used_for_neither_and_one_turned_away_is_an_input():
    shots = [view("000", 0.0), view("001", 7.0), view("002", 6.9), view("003", 6.9, heading_deg=90)]
    roles = choose("Scan-Toy-1", shots, {"000": BOARD}, ScanRoleRule(held_back=0.0))
    # held_back 0 still holds back one, so that a room with shots off the board is judged somewhere off it: the one
    # farthest from the board shot.
    assert roles["001"]["role"] == "reference"
    assert roles["002"]["role"] == UNUSED and "001" in roles["002"]["why"]
    assert roles["003"]["role"] == "input"


def test_a_shot_beside_a_board_shot_is_still_an_input():
    shots = [view("000", 0.0), view("001", 0.1), view("002", 4.0), view("003", 8.0)]
    roles = choose("Scan-Toy-1", shots, {"000": BOARD}, ScanRoleRule())
    assert roles["001"]["role"] == "input" and roles["003"]["role"] == "reference"


def test_without_board_shots_the_first_reference_is_the_seeds_and_the_draw_repeats():
    shots = [view(f"{i:03d}", float(i)) for i in range(9)]
    first = choose("Scan-Toy-1", shots, {}, ScanRoleRule())
    assert first == choose("Scan-Toy-1", shots, {}, ScanRoleRule())
    assert sum(r["role"] == "reference" for r in first.values()) == 3
    assert all(r["role"] in ("input", "reference") for r in first.values())


def test_a_lone_shot_without_the_board_is_an_input_and_a_shot_without_depth_is_never_drawn():
    assert choose("S", [view("000", 0.0), view("001", 2.0)], {"000": BOARD}, ScanRoleRule())["001"]["role"] == "input"
    roles = choose("S", [view("000", 0.0), view("001", 4.0, depth=False), view("002", 2.0)], {}, ScanRoleRule())
    assert roles["001"]["role"] == "input" and sorted(r["role"] for r in roles.values()) == ["input", "input", "reference"]


def auto_scan(tmp_path: Path) -> Path:
    """A contract 0.10 scan: two shots of the board, six around the room, every role "auto", no rooms.json."""
    folder = tmp_path / "Scan-Toy-1"
    (folder / "shots").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"contractVersion": "0.10", "producer": {"platform": "iOS"}}))
    (folder / "capture.json").write_text(json.dumps({"marker": MARKER}))
    printed = scancheck.board(MARKER).generateImage((400, 560), marginSize=20)
    entries = []
    for i, x in enumerate([0.0, 0.2, 1, 2, 3, 4, 5, 6]):
        name = f"{i:03d}"
        image = Image.new("RGB", (WIDTH, HEIGHT), "orange")
        if i < 2:
            image = Image.new("RGB", (WIDTH, HEIGHT), "white")
            image.paste(Image.fromarray(printed).convert("RGB"), (100, 120))
        image.save(folder / "shots" / f"{name}.jpg")
        np.full((8, 6), 2.0, "<f4").tofile(folder / "shots" / f"{name}.depth")
        np.full((8, 6), 2, "u1").tofile(folder / "shots" / f"{name}.conf")
        entries.append({"name": name, "role": AUTO, "label": "", "timestamp": 10.0 + i, "depthTimestamp": 10.0 + i,
                        "highResolution": True, "transform": pose(x).T.ravel().tolist(),
                        "intrinsics": [FX, 0, 0, 0, FX, 0, WIDTH / 2, HEIGHT / 2, 1],
                        "imageSize": [WIDTH, HEIGHT], "depthSize": [6, 8]})
    (folder / "shots" / "shots.json").write_text(json.dumps(entries))
    # Two keyframes: the first sees the board, the second only the room.
    (folder / "frames").mkdir()
    frames = []
    for i, source in enumerate(("000", "002")):
        name = f"{i:06d}"
        for suffix in ("jpg", "depth", "conf"):
            (folder / "frames" / f"{name}.{suffix}").write_bytes((folder / "shots" / f"{source}.{suffix}").read_bytes())
        frames.append(entries[int(source)] | {"name": name, "role": None})
    (folder / "frames" / "frames.json").write_text(json.dumps(frames))
    return folder


def test_an_auto_scan_has_no_roles_until_they_are_chosen(tmp_path):
    whole = Scan(auto_scan(tmp_path), tmp_path / "refs")
    assert {s.role for s in whole.shots} == {AUTO}
    assert contents(whole).input_shots == 0 and contents(whole).reference_shots == 0


def test_roles_are_chosen_from_the_board_once_and_never_drawn_again(tmp_path):
    folder, refs = auto_scan(tmp_path), tmp_path / "refs"
    record = assign(Scan(folder, refs), refs)
    assert {n for n, r in record["shots"].items() if r["board_markers"]} == {"000", "001"}
    assert record["shots"]["000"]["board_corners"] >= 6
    roles = {s.name: s.role for s in Scan(folder, refs).shots}
    assert roles["000"] == roles["001"] == "reference" and roles["007"] == "reference"
    assert Scan(folder, refs).shots[0].info["appRole"] == AUTO and needs_roles(Scan(folder, refs))
    written = roles_path("Scan-Toy-1", refs).read_text()
    assert assign(Scan(folder, refs), refs) == record and roles_path("Scan-Toy-1", refs).read_text() == written
    with pytest.raises(SystemExit):
        assign(Scan(folder, refs), refs, ScanRoleRule(held_back=0.5))


def test_import_of_an_auto_scan_makes_runs_only_from_inputs_without_the_board(tmp_path, monkeypatch):
    monkeypatch.setattr(scancheck, "marker_scale", lambda marker, views, measured=None: {"status": "within tolerance", "ok": True})
    folder, refs = auto_scan(tmp_path), tmp_path / "refs"
    runs = import_capture(folder, tmp_path / "runs", refs)
    assert sorted(json.loads((r / "run.json").read_text())["shot"] for r in runs) == ["002", "003", "005", "006"]
    # Every shot keeps its reference, without RoomPlan's room (contract 0.8 has none).
    reference = json.loads((refs / "Scan-Toy-1" / "000" / "reference.json").read_text())
    assert reference["role"] == "reference" and reference["camera_height_m"] is None and reference["walls"] == []
    check = json.loads((refs / "Scan-Toy-1" / "scan_check.json").read_text())
    assert all(not shot["problems"] or shot["role"] != "input" for shot in check["shots"].values())


def test_a_board_too_far_to_measure_still_keeps_its_shot_from_runs():
    shots = [view("000", 0.0), view("001", 2.0), view("002", 4.0), view("003", 6.0)]
    # Four markers, too few corners to measure by: still the board, in the photo.
    roles = choose("S", shots, {"000": BOARD, "001": {"markers": 4, "corners": None}}, ScanRoleRule())
    assert roles["001"]["role"] == "reference" and roles["001"]["board_markers"] == 4


def test_a_keyframe_showing_the_board_is_never_given_to_a_run(tmp_path):
    folder, refs = auto_scan(tmp_path), tmp_path / "refs"
    whole = Scan(folder, refs)
    assert set(board_keyframes(whole, refs)) == {"000000"}
    assert [k.name for k in keyframes_for_runs(whole, refs)] == ["000001"]
    # Kept for the scale check and the references all the same.
    assert [k.name for k in whole.keyframes] == ["000000", "000001"]
    record = json.loads((refs / "Scan-Toy-1" / "board_keyframes.json").read_text())
    assert record["min_markers"] == 1 and record["keyframes"]["000000"] >= 1


def test_the_lens_distortion_is_recovered_from_board_views_alone():
    import cv2

    charuco = scancheck.board(MARKER)
    on_board = charuco.getChessboardCorners().astype(np.float64).reshape(-1, 1, 3)
    k = np.array([[2800.0, 0, 1512], [0, 2800.0, 2016], [0, 0, 1]])
    truth = np.array([0.17, -0.25, 0, 0, 0])
    found = []
    # The board seen from five places, some near the frame's edge where distortion shows most.
    for i, (x, y, z, tilt) in enumerate([(-0.09, -0.12, 0.8, 20), (-0.4, 0.3, 1.0, 35), (0.2, -0.6, 1.1, 45),
                                         (0.2, 0.35, 0.9, 30), (-0.45, -0.6, 1.2, 50)]):
        rotation = np.array([np.radians(tilt), 0.1 * i, 0.0])
        in_image, _ = cv2.projectPoints(on_board, rotation, np.array([x, y, z]), k, truth)
        found.append((View(name=f"{i:03d}", kind="shot", role="reference", label="", camera_to_world=np.eye(4),
                           depth_to_world=np.eye(4), k=k, size=(3024, 4032), depth_size=None, image=Path("x.jpg"),
                           info={}), on_board, in_image.astype(np.float64)))
    fit = scancheck.fit_distortion(found)
    assert abs(fit["k1"] - 0.17) < 0.01 and abs(fit["k2"] + 0.25) < 0.03
    assert fit["rms_px_fitted"] < 0.05 < fit["rms_px_pinhole"]
    assert scancheck.fit_distortion(found[:1]) is None
