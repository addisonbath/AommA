"""CA-1M's boxes: the laser frame fitted from camera centres, the archive read as a stream, and boxes put in the run's
world the way ARKitScenes' are read."""

import io
import json
import tarfile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from aomma.data import ca1m as C


def _transform(yaw_deg: float, shift) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    out[:3, 3] = shift
    return out


def test_rigid_fit_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    points = rng.uniform(-3, 3, (50, 3))
    known = _transform(37.0, [1.0, -2.0, 0.5])
    found = C.rigid_fit(points, points @ known[:3, :3].T + known[:3, 3])
    assert np.allclose(found, known, atol=1e-9)


def test_alignment_from_centres_ignores_the_camera_convention(tmp_path):
    rng = np.random.default_rng(1)
    times = np.linspace(100.0, 160.0, 61)
    laser_to_run = _transform(-120.0, [4.0, 1.0, -0.3])
    convention = Rotation.from_euler("x", 180, degrees=True).as_matrix()  # the two sides' camera axes differ
    rows, laser = [], {}
    for t in times:
        to_world = np.eye(4)
        to_world[:3, :3] = Rotation.from_euler("zyx", rng.uniform(-60, 60, 3), degrees=True).as_matrix()
        to_world[:3, 3] = rng.uniform(-2, 2, 3)
        to_camera = np.linalg.inv(to_world)
        rows.append([t, *Rotation.from_matrix(to_camera[:3, :3]).as_rotvec(), *to_camera[:3, 3]])
        in_laser = np.linalg.inv(laser_to_run) @ to_world
        in_laser[:3, :3] = in_laser[:3, :3] @ convention
        laser[str(round(t * 1e9))] = in_laser.tolist()
    traj = tmp_path / "lowres_wide.traj"
    np.savetxt(traj, np.array(rows))
    found = C.align("1", laser, traj)
    assert np.allclose(found.laser_to_run, laser_to_run, atol=1e-6)
    assert found.median_m < 1e-6 and found.rotation_spread_deg < 0.01 and found.ok
    assert found.frames == len(times)


def _archive(video: str, world: list, poses: dict) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

        for stamp, pose in poses.items():
            add(f"{video}/{stamp}.wide/image.png", b"not kept")
            add(f"{video}/{stamp}.gt/RT.json", json.dumps(pose).encode())
        add(f"{video}/world.gt/instances.json", json.dumps(world).encode())
        add("999/world.gt/instances.json", b"[]")  # another capture's: not read
    return buffer.getvalue()


def test_the_archive_keeps_the_world_boxes_and_poses_only():
    world = [{"id": "a", "category": "chair", "position": [0, 0, 0], "scale": [1, 1, 1], "R": np.eye(3).tolist()}]
    poses = {"100000000000": np.eye(4).tolist(), "200000000000": _transform(10, [1, 0, 0]).tolist()}
    raw = _archive("42", world, poses)
    found, kept, digest, size = C.read_archive(io.BytesIO(raw), "42")
    assert found == world and set(kept) == set(poses) and size == len(raw)
    assert np.allclose(kept["200000000000"], poses["200000000000"])
    import hashlib

    assert digest == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        C.read_archive(io.BytesIO(_archive("43", [], {})), "42")


def test_boxes_in_the_run_match_their_corners_and_leave_out_structure():
    box = {"id": "b", "category": "table", "position": [1.0, 2.0, 0.4], "scale": [2.0, 1.0, 0.8],
           "R": Rotation.from_euler("z", 30, degrees=True).as_matrix().tolist()}
    wall = {"id": "w", "category": "wall", "position": [0, 0, 1], "scale": [5, 0.1, 2.5], "R": np.eye(3).tolist()}
    laser_to_run = _transform(90.0, [0.0, 0.0, 1.0])
    [found] = C.boxes_in_run([box, wall], laser_to_run)
    assert [b["label"] for b in C.boxes_in_run([box, wall], laser_to_run, structural=True)] == ["wall"]
    # Every corner, put in the run's world, lies on the found box's surface, as instancecheck reads boxes.
    corners = C.corners(box) @ laser_to_run[:3, :3].T + laser_to_run[:3, 3]
    local = (corners - found["centre"]) @ found["axes"].T
    assert np.allclose(np.abs(local), found["half"])


def test_every_spelling_of_a_structural_label_is_structure():
    from aomma.data import ca1m

    for label in ("wall", "Wall", "floor", "ceiling", "door_frame", "door frame", "doorframe", "Door Frame"):
        assert ca1m.is_structural(label), label
    for label in ("door", "window frame", "glassdoor frame", "baseboard", "rug", "", None):
        assert not ca1m.is_structural(label), label


def test_the_laser_floor_is_kept_and_read_back(tmp_path):
    import json

    from aomma.data import ca1m

    class Capture:
        video_id = "v1"

    (tmp_path / "v1").mkdir()
    floor = {"level": -0.02, "min_xy": [-1.0, -2.0], "max_xy": [3.0, 1.0]}
    (tmp_path / "v1" / ca1m.FLOOR_FILE).write_text(json.dumps({"floor": floor}))
    assert ca1m.laser_floor(Capture(), tmp_path) == floor
    box = ca1m.floor_box(floor)
    assert np.allclose(box["centre"], [1.0, -0.5, -0.02]) and np.allclose(box["half"], [2.0, 1.5, 0.0])
