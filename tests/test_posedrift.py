"""The pose-drift measure on a toy room: a frame whose pose is moved by a known amount is found moved by it."""

import numpy as np

from aomma.data import posedrift as PD


def _room() -> np.ndarray:
    """Points on the inside of a 4 x 3 x 2.5 m box room, 2 cm apart, with a 1 m cube on the floor (corners to lock
    every direction)."""
    rng = np.random.default_rng(0)
    pts = []
    for axis, lo, hi in ((0, 0, 4), (1, 0, 3), (2, 0, 2.5)):
        for value in (lo, hi):
            p = rng.uniform([0, 0, 0], [4, 3, 2.5], (12000, 3))
            p[:, axis] = value
            pts.append(p)
    cube = rng.uniform([1.5, 1, 0], [2.5, 2, 1], (6000, 3))
    for i, axis in enumerate((0, 1, 2)):
        cube[i * 2000:(i + 1) * 2000, axis] = (1.5, 1, 1)[axis] if axis < 2 else 1
    pts.append(cube)
    return np.concatenate(pts)


def _pose(centre, yaw) -> np.ndarray:
    """Camera-to-world: at `centre`, looking horizontally at `yaw`; camera y is world z."""
    look = np.array([np.cos(yaw), np.sin(yaw), 0])
    right = np.cross(look, [0, 0, 1])
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, [0, 0, 1], -look], axis=1)
    pose[:3, 3] = centre
    return pose


def test_a_moved_frame_is_found_moved_and_the_rest_are_not():
    room = _room()
    frames = []
    for i, (x, y, yaw) in enumerate([(1, 0.6, 0.6), (3, 0.6, 2.3), (3, 2.4, 3.8), (1, 2.4, 5.5), (0.6, 1.5, 0.1)]):
        pose = _pose([x, y, 1.4], yaw)
        camera = (room - pose[:3, 3]) @ pose[:3, :3]  # the room in the camera's frame, at the true pose
        if i == 2:
            pose = pose.copy()
            pose[:3, 3] += [0.03, -0.02, 0.0]  # ARKit's pose off by 3.6 cm
        frames.append((f"f{i}", 10.0 * i, camera, pose))
    found = {f.name: f for f in PD.drift(frames, gap_s=1.0)}
    assert len(found) == 5
    assert abs(found["f2"].shift_cm - 3.61) < 0.5
    assert found["f2"].turn_deg < 0.2
    assert all(found[n].lateral_cm < 1.0 for n in ("f0", "f1", "f3", "f4"))


def test_camera_points_back_project_the_centre_pixel_down_the_axis():
    depth = np.zeros((24, 36))
    depth[12, 18] = 2.0
    k = np.array([[30.0, 0, 18], [0, 30.0, 12], [0, 0, 1]])
    assert np.allclose(PD.camera_points(depth, k, step=6), [[0, 0, -2.0]])
