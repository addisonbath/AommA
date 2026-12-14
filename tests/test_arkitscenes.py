import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aomma.data import arkitscenes

HEADER = "video_id,visit_id,sky_direction,fold,has_laser_scanner_point_clouds,is_in_upsampling,is_in_threedod\n"


def _metadata(tmp_path, rows):
    path = tmp_path / "metadata.csv"
    path.write_text(HEADER + "".join(",".join(r) + "\n" for r in rows))
    return path


def _row(video, visit, fold="Training", laser="True", hi="True", sky="Up"):
    return (video, visit, sky, fold, laser, hi, "True")


def test_venues_group_videos_by_visit_and_say_why_any_are_left_out(tmp_path):
    meta = _metadata(tmp_path, [
        _row("1", "100"), _row("2", "100"), _row("3", "100", hi="False"),
        _row("4", "NA", laser="False"),
        _row("5", "200", fold="Training"), _row("6", "200", fold="Validation"),
        _row("7", "300", laser="False"),
    ])
    found, excluded = arkitscenes.venues(meta)
    assert list(found) == ["100"]
    assert found["100"].videos == ["1", "2"]
    assert set(excluded) == {"NA", "200", "300"}
    assert "both" in excluded["200"]


def test_splits_are_by_venue_fixed_by_the_seed_and_disjoint(tmp_path):
    rows = [_row(str(i * 10 + j), str(i), fold="Training" if i < 30 else "Validation") for i in range(45) for j in range(3)]
    meta = _metadata(tmp_path, rows)
    a, b = arkitscenes.draw(7, meta), arkitscenes.draw(7, meta)
    assert a.roles == b.roles
    assert arkitscenes.draw(8, meta).roles != a.roles
    every = [v for ids in a.roles.values() for v in ids]
    assert len(every) == len(set(every)) == 45
    assert {a.role_of(v) for v in map(str, range(30))} <= {"dev", "train"}
    assert {a.role_of(v) for v in map(str, range(30, 45))} <= set(arkitscenes.HELD_OUT)
    assert len(a.roles["dev"]) == 10 and len(a.roles["val"]) == len(a.roles["test"]) == len(a.roles["reserve"]) == 5


def test_frozen_splits_are_never_redrawn_and_refuse_changed_metadata(tmp_path):
    meta = _metadata(tmp_path, [_row(str(i), str(i)) for i in range(6)])
    path = tmp_path / "splits.json"
    splits = arkitscenes.draw(1, meta)
    arkitscenes.save(splits, path)
    assert arkitscenes.load(path, meta).roles == splits.roles
    assert arkitscenes.load(path, meta).take("dev", 2) == splits.roles["dev"][:2]
    with pytest.raises(ValueError):
        splits.take("dev", 99)
    with pytest.raises(SystemExit):
        arkitscenes.save(splits, path)
    meta.write_text(meta.read_text() + ",".join(_row("9", "9")) + "\n")
    with pytest.raises(SystemExit):
        arkitscenes.load(path, meta)
    assert json.loads(path.read_text())["seed"] == 1


def _recording(tmp_path):
    """A toy ARKitScenes video: one camera 1.5 m up at (1, 2) in ARKitScenes' z-up world, looking along +x, seeing a
    wall 2 m ahead; the pose track written as ARKitScenes does (world-to-camera, OpenCV axes)."""
    from scipy.spatial.transform import Rotation

    folder = tmp_path / "raw" / "Training" / "123"
    for sub in ("wide", "wide_intrinsics", "lowres_depth", "confidence"):
        (folder / sub).mkdir(parents=True)
    # OpenCV camera axes in the world: x right = world -y, y down = world -z, z ahead = world +x.
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]).T
    camera_to_world[:3, 3] = [1, 2, 1.5]
    world_to_camera = np.linalg.inv(camera_to_world)
    rotvec = Rotation.from_matrix(world_to_camera[:3, :3]).as_rotvec()
    track = [[t, *rotvec, *world_to_camera[:3, 3]] for t in (9.9, 10.1)]
    np.savetxt(folder / "lowres_wide.traj", track)
    name = "123_10.000.png"
    Image.new("RGB", (64, 48)).save(folder / "wide" / name)
    (folder / "wide_intrinsics" / "123_10.000.pincam").write_text("64 48 50 50 32 24")
    Image.fromarray(np.full((12, 16), 2000, np.uint16)).save(folder / "lowres_depth" / name)
    Image.fromarray(np.full((12, 16), 2, np.uint8)).save(folder / "confidence" / name)
    Image.new("RGB", (64, 48)).save(folder / "wide" / "123_20.000.png")  # outside the track: no pose
    vertices = np.array([[3, 0, 0], [3, 4, 0], [3, 4, 3]], "<f4")
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
              "element face 1\nproperty list uchar int vertex_indices\nend_header\n")
    body = b"".join(v.tobytes() + bytes(4) for v in vertices) + bytes([3]) + np.array([0, 1, 2], "<i4").tobytes()
    (folder / "123_3dod_mesh.ply").write_bytes(header.encode() + body)
    return folder


def test_a_recording_reads_into_arkits_axes_and_its_lidar_lands_where_it_was_seen(tmp_path):
    rec = arkitscenes.Recording(_recording(tmp_path), roles={"10.000": "input"})
    assert [v.name for v in rec.shots] == ["10.000"] and rec.keyframes == []  # 20.000 is outside the track
    [shot] = rec.shots
    # ARKitScenes' (x, y, z) z-up is ARKit's (x, z, -y): the camera 1.5 m up, looking down its -z along world +x.
    assert np.allclose(shot.camera_to_world[:3, 3], [1, 1.5, -2])
    assert np.allclose(-shot.camera_to_world[:3, 2], [1, 0, 0]) and np.allclose(shot.camera_to_world[:3, 1], [0, 1, 0])
    points, _ = rec.lidar_world(shot)
    assert np.allclose(points[:, 0], 3, atol=1e-6)  # the wall 2 m ahead
    assert np.allclose(rec.surface.vertices, [[3, 0, 0], [3, 0, -4], [3, 3, -4]]) and rec.surface.faces.tolist() == [[0, 1, 2]]
    assert arkitscenes.contents(rec).missing == ["keyframes with depth", "poses in the final world map", "reference shots"]
    assert arkitscenes.contents(arkitscenes.Recording(rec.folder, audited=True)).final_poses


def test_a_run_on_a_recording_takes_its_inputs_through_the_same_gate(tmp_path, monkeypatch):
    from aomma.data.capture import inputs

    folder = _recording(tmp_path)
    monkeypatch.setattr(arkitscenes, "SHOT_ROLES", tmp_path / "roles.json")
    monkeypatch.setattr(arkitscenes, "POSE_AUDIT", tmp_path / "audit.json")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"scan": str(folder), "shot": "10.000", "condition": "depth"}))
    given = inputs(run)
    assert np.allclose(given["depth"], 2.0) and np.allclose(given["camera_to_world"][:3, 3], [1, 1.5, -2])
    (run / "run.json").write_text(json.dumps({"scan": str(folder), "shot": "10.000", "condition": "depth+mesh"}))
    with pytest.raises(SystemExit, match="final world map"):
        inputs(run)  # not yet through the laser audit, and no roles frozen
    (tmp_path / "roles.json").write_text(json.dumps({"rule": {}, "frozen": False, "videos": {"123": {"10.000": "input"}}}))
    (tmp_path / "audit.json").write_text(json.dumps({"123": {"passed": True}}))
    with pytest.raises(SystemExit, match="reference shots"):
        inputs(run)  # audited, but the toy has no reference frame (and no keyframes)


def test_the_inventory_says_how_much_of_the_walk_the_kept_frames_cover(tmp_path):
    folder = tmp_path / "7"
    for sub in ("lowres_depth", "wide", "highres_depth"):
        (folder / sub).mkdir(parents=True)
    for t in np.arange(0, 10.01, 0.5):
        (folder / "lowres_depth" / f"7_{t:.3f}.png").touch()
    for t in (1.0, 2.0):
        (folder / "wide" / f"7_{t:.3f}.png").touch()
    (folder / "highres_depth" / "7_1.000.png").touch()
    np.savetxt(folder / "lowres_wide.traj", [[1.5, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0]])
    found = arkitscenes.frame_inventory(folder)
    assert (found["lidar_frames"], found["wide_frames"], found["wide_with_laser"], found["wide_in_pose_track"]) == (21, 2, 1, 1)
    assert found["lidar_frames_near_a_wide_frame"] == round(5 / 21, 3)  # 0.5 to 2.5 s
    assert found["longest_gap_without_a_wide_frame_s"] == 8.0


class _Walk(arkitscenes.Recording):
    """A straight 10 m walk along x, one frame every 0.25 m, every frame with depth."""

    def __init__(self):
        super().__init__(Path("walk/42"))

    @property
    def keyframes(self):
        from aomma.data.capture import View

        views = []
        for i in range(41):
            pose = np.eye(4)
            pose[0, 3] = i * 0.25
            views.append(View(name=f"{i:03d}", kind="keyframe", role=None, label="", camera_to_world=pose,
                              depth_to_world=pose, k=np.eye(3), size=(4, 3), depth_size=(4, 3), image=Path("x"),
                              info={"timestamp": float(i)}))
        return views

    @property
    def shots(self):
        return []


def test_roles_spread_inputs_along_the_walk_and_keep_references_apart_from_them():
    rule = arkitscenes.RoleRule(inputs=4, references=3, seed=1)
    roles = arkitscenes.choose_roles(_Walk(), rule)
    assert roles == arkitscenes.choose_roles(_Walk(), rule)
    inputs = sorted(int(n) * 0.25 for n, r in roles.items() if r == "input")
    references = sorted(int(n) * 0.25 for n, r in roles.items() if r == "reference")
    assert len(inputs) == 4 and np.allclose(np.diff(inputs), 2.5, atol=0.25)
    assert len(references) == 3
    assert all(min(abs(r - i) for i in inputs) >= rule.apart_m for r in references)
    assert arkitscenes.choose_roles(_Walk(), arkitscenes.RoleRule(inputs=4, references=3, seed=2)) != roles


def test_a_laser_scan_is_read_back_into_the_shared_frame_by_its_pose(tmp_path):
    from scipy.spatial.transform import Rotation

    shared = np.array([[1.0, 2, 0.5], [3, -1, 2], [0, 0, 0]])
    turn = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    shift = np.array([0.0, 0.0, 92.4])
    in_scan = shared @ turn + shift  # row-vector style, translation in the last row
    pose = np.r_[np.c_[turn, np.zeros(3)], [[*shift, 1]]]
    np.savetxt(tmp_path / "7_pose.txt", pose, delimiter=",")
    names = [n for n in arkitscenes._CLOUD_POINT.names]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(shared)}\n" + "".join(
        f"property {'double' if arkitscenes._CLOUD_POINT[n].kind == 'f' else 'uchar'} {n}\n" for n in names) + \
        "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    body = np.zeros(len(shared), arkitscenes._CLOUD_POINT)
    body["x"], body["y"], body["z"] = in_scan.T
    (tmp_path / "7.ply").write_bytes(header.encode() + body.tobytes())
    assert np.allclose(arkitscenes.read_cloud(tmp_path / "7.ply"), shared)


def test_registration_finds_a_known_turn_and_shift():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(3)
    # An L-shaped room's walls and floor, sampled; the "laser" is the same room turned 40 degrees and moved.
    floor = np.c_[rng.uniform(0, 6, 4000), rng.uniform(0, 4, 4000), np.zeros(4000)]
    wall_a = np.c_[rng.uniform(0, 6, 3000), np.zeros(3000), rng.uniform(0, 2.5, 3000)]
    wall_b = np.c_[np.zeros(3000), rng.uniform(0, 4, 3000), rng.uniform(0, 2.5, 3000)]
    wall_c = np.c_[rng.uniform(0, 3, 2000), np.full(2000, 4.0), rng.uniform(0, 2.5, 2000)]
    room = np.concatenate([floor, wall_a, wall_b, wall_c])
    turn = Rotation.from_euler("z", 40, degrees=True).as_matrix()
    laser = (room - [1.0, 0.5, -0.3]) @ turn  # the laser frame: inverse of turn then shift
    found = arkitscenes.register_laser(laser, room)
    transform = np.array(found["laser_to_arkitscenes"])
    assert np.allclose(laser @ transform[:3, :3].T + transform[:3, 3], room, atol=0.03)
    assert found["within_5cm"] > 0.95
    # The laser also sees far beyond the room (through a window: a yard 20 m across); the mesh is still found in it.
    yard = np.c_[rng.uniform(-12, 18, 20000), rng.uniform(6, 30, 20000), rng.uniform(-0.3, 3, 20000)]
    wider = np.concatenate([laser, (yard - [1.0, 0.5, -0.3]) @ turn])
    found = arkitscenes.register_laser(wider, room)
    transform = np.array(found["laser_to_arkitscenes"])
    assert np.allclose(laser @ transform[:3, :3].T + transform[:3, 3], room, atol=0.03)


def _write_scan(folder, name, points, pose):
    names = list(arkitscenes._CLOUD_POINT.names)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n" + "".join(
        f"property {'double' if arkitscenes._CLOUD_POINT[n].kind == 'f' else 'uchar'} {n}\n" for n in names) + \
        "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    body = np.zeros(len(points), arkitscenes._CLOUD_POINT)
    body["x"], body["y"], body["z"] = points.T
    (folder / f"{name}.ply").write_bytes(header.encode() + body.tobytes())
    np.savetxt(folder / f"{name}_pose.txt", pose, delimiter=",")


def test_each_scan_is_read_the_way_that_puts_it_with_its_siblings(tmp_path):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(5)
    walls = np.concatenate([np.c_[rng.uniform(0, 6, 3000), np.zeros(3000), rng.uniform(0, 2.5, 3000)],
                            np.c_[np.zeros(2000), rng.uniform(0, 4, 2000), rng.uniform(0, 2.5, 2000)],
                            np.c_[rng.uniform(0, 6, 3000), rng.uniform(0, 4, 3000), np.zeros(3000)]])
    turn = Rotation.from_euler("z", 50, degrees=True).as_matrix()
    shift = np.array([0.4, -1.2, 92.4])
    pose = np.r_[np.c_[turn, np.zeros(3)], [[*shift, 1]]]
    # Scan 1 stored in the shared frame already; scan 2 in its scanner's frame, brought back by its pose.
    _write_scan(tmp_path, "1", walls, pose)
    _write_scan(tmp_path, "2", walls @ turn + shift, pose)
    readings = arkitscenes.scan_readings(sorted(tmp_path.glob("*.ply")), every=1)
    assert readings["1"]["posed"] is False and readings["2"]["posed"] is True
    assert readings["1"]["overlap"] > 0.9


def test_a_sideways_recording_is_turned_upright_as_a_whole(tmp_path):
    folder = _recording(tmp_path)
    flat = arkitscenes.Recording(folder, roles={"10.000": "input"})
    turned = arkitscenes.Recording(folder, roles={"10.000": "input"}, sky="Left")
    [a], [b] = flat.shots, turned.shots
    assert b.size == (48, 64) and b.depth_size == (12, 16)
    # The same world points land on the turned image where the image turn puts them: (u, v) -> (height - v, u).
    points = np.array([[3.0, 1.2, -2.3], [3.0, 1.8, -1.6]])
    (pa, da), (pb, db) = a.project(points), b.project(points)
    assert np.allclose(da, db) and np.allclose(pb, np.c_[a.size[1] - pa[:, 1], pa[:, 0]])
    depth_a, _ = flat.depth(a)
    depth_b, _ = turned.depth(b)
    assert depth_b.shape == (16, 12) and np.allclose(turned.lidar_world(b)[0][:, 0], 3, atol=1e-6)
    assert turned.photo(b).size == (48, 64)


def test_an_import_makes_a_run_per_input_shot_with_an_upright_photo_and_its_focal_length(tmp_path):
    from aomma.stages.image import load_working_image

    rec = arkitscenes.Recording(_recording(tmp_path), roles={"10.000": "input"}, sky="Left")
    [run] = arkitscenes.import_recording(rec, tmp_path / "runs")
    manifest = json.loads((run / "run.json").read_text())
    assert (manifest["shot"], manifest["condition"], manifest["dataset"]) == ("10.000", "photo", "arkitscenes")
    assert Image.open(run / "photo.jpg").size == (48, 64)
    _, intrinsics = load_working_image(run / "photo.jpg", 1024)
    assert intrinsics.source == "exif"


def test_a_reference_pixel_is_seen_where_an_inputs_lidar_agrees_with_it(tmp_path):
    from aomma.scoring import endtoend

    rec = arkitscenes.Recording(_recording(tmp_path), roles={"10.000": "input"})
    [shot] = rec.shots
    depth, conf = rec.depth(shot)
    valid = endtoend.lidar_valid(depth, conf)
    inner = np.zeros_like(valid)
    inner[1:-1, 1:-1] = True  # the bilinear blend needs four sure neighbours, so the outermost ring is never seen
    seen = endtoend.seen_by_inputs(rec, shot, depth.astype(float), valid, [shot])
    assert seen[inner].all()
    assert not endtoend.seen_by_inputs(rec, shot, depth + 0.2, valid, [shot]).any()


def test_cells_showing_through_a_nearer_surface_are_dropped_and_depth_edges_kept_on_the_near_side():
    depth = np.full((10, 10), 2.0)
    depth[4, 4] = 5.0  # a far point seen through a gap in the near wall
    depth[:, 7:] = 3.0  # a real step to a farther wall
    cleaned = arkitscenes.without_show_through(depth)
    assert np.isinf(cleaned[4, 4]) and cleaned[4, 3] == 2.0
    assert np.isinf(cleaned[0, 7]) and cleaned[0, 9] == 3.0  # the far side of the step, within reach of the near side, goes


def test_a_venues_laser_scans_come_from_apples_mapping_and_held_out_venues_are_not_fetched(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from aomma.data import arkitscenes

    from aomma import config

    assert arkitscenes.cloud_ids("466906") == ["189411", "189412"]
    splits = arkitscenes.load()
    # Never depends on this machine's config: a test venue is refused everywhere, a val venue wherever the config
    # does not say it holds held-out data (here forced off, so a test can never start a download).
    monkeypatch.setattr(config, "load_config", lambda path=None: SimpleNamespace(holds_held_out=False))
    for role in ("test", "val"):
        with pytest.raises(SystemExit):
            arkitscenes.fetch_clouds(splits, splits.roles[role][0], tmp_path)
        with pytest.raises(SystemExit):
            arkitscenes.fetch_video(splits, splits.roles[role][0], tmp_path)
    assert not any(tmp_path.iterdir())


def test_cloud_depth_is_never_served_for_a_flagged_venue(tmp_path):
    flags = tmp_path / "cloud-flagged.json"
    flags.write_text(json.dumps({"why": "", "venues": [{"visit": "1", "video": "10", "measured": "m", "todo": "t"}]}))
    for video in ("10", "20"):
        (tmp_path / video / "cloud_depth").mkdir(parents=True)
        np.save(tmp_path / video / "cloud_depth" / "v.npy", np.ones((2, 2), np.float32))
    assert arkitscenes.cloud_depth("10", "v", tmp_path, flags) is None
    assert arkitscenes.cloud_depth("20", "v", tmp_path, flags).shape == (2, 2)
    assert arkitscenes.cloud_depth("20", "missing", tmp_path, flags) is None
    assert arkitscenes.cloud_flags(flags)["1"].todo == "t"


def test_the_flag_file_reads():
    assert all(f.video and f.todo for f in arkitscenes.cloud_flags().values())


def test_lidar_frames_from_filtered_moments_are_views_with_depth_but_no_photo(tmp_path):
    folder = _recording(tmp_path)
    track = np.loadtxt(folder / "lowres_wide.traj")
    track[1, 0] = 12.0  # the same pose held from 9.9 s to 12 s
    np.savetxt(folder / "lowres_wide.traj", track)
    (folder / "lowres_wide_intrinsics").mkdir()
    for stamp in ("10.300", "11.000", "11.500"):
        Image.fromarray(np.full((12, 16), 2500, np.uint16)).save(folder / "lowres_depth" / f"123_{stamp}.png")
        Image.fromarray(np.full((12, 16), 2, np.uint8)).save(folder / "confidence" / f"123_{stamp}.png")
    for stamp in ("10.300", "11.000"):  # 11.500 has no intrinsics, so is no view
        (folder / "lowres_wide_intrinsics" / f"123_{stamp}.pincam").write_text("16 12 12.5 12.5 8 6")
    rec = arkitscenes.Recording(folder, roles={"10.000": "input", "11.000": "filtered"})
    # 10.000 and 10.300 are within half a second of the kept wide frame at 10.000; 11.000 is not.
    [view] = rec.filtered_views
    assert view.name == "11.000" and view.role == "filtered" and view.size == (16, 12) and view.info["lidar_only"]
    assert [v.name for v in rec.shots] == ["10.000", "11.000"]
    assert np.allclose(rec.depth(view)[0], 2.5) and rec.laser_depth(view) is None
    with pytest.raises(ValueError, match="no photo"):
        rec.photo(view)
    turned = arkitscenes.Recording(folder, roles={"11.000": "filtered"}, sky="Left")
    assert turned.filtered_views[0].size == (12, 16) and turned.depth(turned.filtered_views[0])[0].shape == (16, 12)
    assert [v.name for v in arkitscenes.Recording(folder, roles={"10.000": "input"}).shots] == ["10.000"]


class _WalkWithGaps(_Walk):
    """The walk, with LiDAR-only frames from filtered moments 1 m to the side of it."""

    @property
    def filtered_views(self):
        from aomma.data.capture import View

        views = []
        for i in range(0, 41, 4):
            pose = np.eye(4)
            pose[:3, 3] = [i * 0.25, 0, 1.0]
            views.append(View(name=f"f{i:03d}", kind="keyframe", role=None, label="", camera_to_world=pose,
                              depth_to_world=pose, k=np.eye(3), size=(4, 3), depth_size=(4, 3), image=Path("x"),
                              info={"timestamp": i + 0.5, "lidar_only": True}))
        return views


def test_references_from_filtered_moments_are_added_without_moving_the_others():
    plain = arkitscenes.choose_roles(_WalkWithGaps(), arkitscenes.RoleRule(inputs=4, references=3, seed=1))
    rule = arkitscenes.RoleRule(inputs=4, references=3, seed=1, filtered=2)
    roles = arkitscenes.choose_roles(_WalkWithGaps(), rule)
    assert {n: r for n, r in roles.items() if r != "filtered"} == plain
    filtered = [n for n, r in roles.items() if r == "filtered"]
    assert len(filtered) == 2 and all(n.startswith("f") for n in filtered)


def test_a_fetched_video_gets_only_an_asset_added_since(tmp_path, monkeypatch):
    import subprocess
    import zipfile

    splits = arkitscenes.Splits(1, "", {"dev": ["100"]}, {"100": arkitscenes.Venue("100", "Training", ["7"], ["Up"])}, {})
    asked = []

    def curl(command, check):
        target, url = Path(command[command.index("-o") + 1]), command[-1]
        asked.append(Path(url).name)
        if target.suffix == ".zip":
            with zipfile.ZipFile(target, "w") as archive:
                archive.writestr(f"{target.stem}/x.txt", "x")
        else:
            target.write_text("x")

    monkeypatch.setattr(subprocess, "run", curl)
    monkeypatch.setattr(arkitscenes, "VIDEO_ASSETS", ("wide.zip", "lowres_wide.traj"))
    folder = arkitscenes.fetch_video(splits, "100", tmp_path)
    assert asked == ["wide.zip", "lowres_wide.traj"] and (folder / "wide" / "x.txt").exists()
    monkeypatch.setattr(arkitscenes, "VIDEO_ASSETS", ("wide.zip", "lowres_wide.traj", "lowres_wide_intrinsics.zip"))
    arkitscenes.fetch_video(splits, "100", tmp_path)
    assert asked[2:] == ["lowres_wide_intrinsics.zip"]
    record = json.loads((folder / "fetched.json").read_text())
    assert set(record["files"]) == {"wide.zip", "lowres_wide.traj", "lowres_wide_intrinsics.zip"}
    assert "fetched" in record["files"]["lowres_wide_intrinsics.zip"]
    arkitscenes.fetch_video(splits, "100", tmp_path)
    assert len(asked) == 3


def test_apples_files_are_fetched_when_missing_and_checked(tmp_path, monkeypatch):
    import hashlib
    import json

    good = b"video_id,visit_id\n1,2\n"
    (tmp_path / "MANIFEST.json").write_text(json.dumps({
        "data_url": "https://example.test/v1", "license_url": "https://example.test/LICENSE",
        "files": {"metadata.csv": "raw/metadata.csv"},
        "sha256": {"metadata.csv": hashlib.sha256(good).hexdigest()}}))
    monkeypatch.setattr(arkitscenes, "MANIFEST", tmp_path / "MANIFEST.json")
    fetched = []

    def download(url, target, body=good):
        fetched.append(url)
        target.write_bytes(body)

    monkeypatch.setattr(arkitscenes, "_download", download)
    path = tmp_path / "metadata.csv"
    assert arkitscenes.apple_file(path) == path and path.read_bytes() == good
    assert fetched == ["https://example.test/v1/raw/metadata.csv"]
    arkitscenes.apple_file(path)  # on disk: not fetched again
    assert len(fetched) == 1

    path.unlink()
    monkeypatch.setattr(arkitscenes, "_download", lambda url, target: target.write_bytes(b"something else"))
    with pytest.raises(SystemExit, match="not the file the splits were drawn from"):
        arkitscenes.apple_file(path)
    assert not path.exists()
    other = tmp_path / "splits.json"  # not one of Apple's files: left to its reader
    assert arkitscenes.apple_file(other) == other and not other.exists()


def test_a_frame_passes_the_pose_audit_only_where_its_lidar_agrees_with_apples_laser(tmp_path):
    folder = _recording(tmp_path)
    (folder / "highres_depth").mkdir()
    laser = folder / "highres_depth" / "123_10.000.png"
    rec = arkitscenes.Recording(folder, roles={"10.000": "input"})
    [shot] = rec.shots
    Image.fromarray(np.full((96, 128), 2030, np.uint16)).save(laser)  # 3 cm off the LiDAR's 2 m
    verdict = arkitscenes.write_audit(rec, [shot], tmp_path / "audit.json")
    assert verdict["passed"] and verdict["worst_frame_cm"] == pytest.approx(3.0, abs=0.01)
    Image.fromarray(np.full((96, 128), 2080, np.uint16)).save(laser)  # 8 cm off: past the limit
    assert not arkitscenes.write_audit(rec, [shot], tmp_path / "audit.json")["passed"]
    assert not json.loads((tmp_path / "audit.json").read_text())["123"]["passed"]  # the newer verdict replaces it
    laser.unlink()
    assert arkitscenes.audit_poses(rec, [shot])["unjudged"] == 1 and not arkitscenes.audit_poses(rec, [shot])["passed"]
