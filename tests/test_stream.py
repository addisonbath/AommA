import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from aomma.data import stream
from aomma.data.capture import Scan, contents

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")

# The sensor's frame, wide as the video stores it; upright it is tall.
WIDE, TALL = 64, 48
FRAMES = 4


def _entry(n: int, keyframe: str | None = None) -> dict:
    camera = np.eye(4)
    camera[0, 3] = 0.1 * n
    entry = {"name": f"{n:06d}", "timestamp": 100.0 + 0.1 * n, "videoTime": round(0.1 * n, 6),
             "transform": camera.T.ravel().tolist(), "intrinsics": [50.0, 0, 0, 0, 50.0, 0, TALL / 2, WIDE / 2, 1],
             "imageSize": [TALL, WIDE], "depthSize": [3, 4], "imageRotation": "clockwise", "poseSource": "anchor",
             "trackingState": "normal"}
    return entry | ({"keyframe": keyframe} if keyframe else {})


def make_stream(folder, grey: int = 128, entries=None):
    """A scan folder with a stream of `FRAMES` frames, lossless (FFV1, 4:4:4) so colour can be checked exactly, tagged
    as the app tags it (full range, BT.601 matrix, BT.709 transfer). Each frame's top half (as the sensor stores it) is
    `grey`, its bottom half black; depth n+1 m everywhere."""
    out = folder / "stream"
    out.mkdir(parents=True)
    pictures = folder / "pictures"
    pictures.mkdir()
    for n in range(FRAMES):
        image = np.zeros((TALL, WIDE, 3), np.uint8)
        image[: TALL // 2] = grey
        Image.fromarray(image).save(pictures / f"{n:03d}.png")
        Image.fromarray(np.full((4, 3), 1000 * (n + 1), np.uint16)).save(out / f"{n:06d}.depth.png")
        Image.fromarray(np.full((4, 3), 2, np.uint8)).save(out / f"{n:06d}.conf.png")
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "10", "-i", str(pictures / "%03d.png"),
                    "-vf", "scale=out_color_matrix=bt601:out_range=full,"
                    "setparams=range=pc:colorspace=smpte170m:color_trc=bt709:color_primaries=bt709", "-c:v", "ffv1", "-pix_fmt", "yuv444p",
                    "-color_range", "pc", "-colorspace", "smpte170m", "-color_trc", "bt709", "-color_primaries",
                    "bt709", str(out / "stream.mkv")], check=True)
    entries = entries or [_entry(n) for n in range(FRAMES)]
    (out / "stream.json").write_text(json.dumps({"video": "stream.mkv", "videoSize": [WIDE, TALL], "depthScale": 0.001,
                                                 "rateHz": 10, "frames": entries}))
    return folder


def test_srgb_table_keeps_the_ends_and_lifts_bt709s_shadows_into_srgbs():
    table = stream.srgb_table("bt709")
    assert table[0] == 0 and table[255] == 255
    # BT.709's curve is darker than sRGB's below the top, so a value read as sRGB must be raised to look the same.
    assert table[128] > 128
    assert np.array_equal(stream.srgb_table("iec61966-2-1"), np.arange(256))
    with pytest.raises(ValueError):
        stream.srgb_table("smpte2084")


def test_upright_turns_a_quarter_clockwise_as_the_contract_says():
    sensor = np.array([[1, 2], [3, 4]])
    # A quarter turn clockwise puts the left column on top, read bottom to top.
    assert stream.upright(sensor, "clockwise").tolist() == [[3, 1], [4, 2]]
    assert stream.upright(sensor, "counterclockwise").tolist() == [[2, 4], [1, 3]]
    assert stream.upright(sensor, "none").tolist() == sensor.tolist()


@needs_ffmpeg
def test_unpacking_writes_every_frame_upright_in_srgb_and_scan_reads_them(tmp_path):
    folder = make_stream(tmp_path / "Scan-Toy-1")
    cache = tmp_path / "cache"
    made = stream.unpack(folder, cache)
    assert made.frames == FRAMES and (made.matrix, made.color_range, made.transfer) == ("smpte170m", "pc", "bt709")
    assert made.worst_time_gap_s < 0.01
    scan = Scan(folder, tmp_path / "refs", stream_cache=cache)
    assert [v.name for v in scan.stream] == [f"stream-{n:06d}" for n in range(FRAMES)]
    view = scan.stream[2]
    assert view.kind == "stream" and view.role is None and view.size == (TALL, WIDE)
    photo = np.asarray(scan.photo(view), int)
    assert photo.shape == (WIDE, TALL, 3)
    # The sensor's top half, turned a quarter clockwise, is the upright frame's right half; 128 as BT.709 is sRGB's
    # table[128] (JPEG and the encoder's rounding within a few levels).
    expected = int(stream.srgb_table("bt709")[128])
    assert abs(np.median(photo[:, -TALL // 4:]) - expected) <= 3
    assert np.median(photo[:, : TALL // 4]) <= 3
    depth, conf = scan.depth(view)
    assert depth.shape == (4, 3) and np.allclose(depth, 3.0) and (conf == 2).all()
    assert np.allclose(view.camera_to_world[:3, 3], [0.2, 0, 0])
    # Read back, not decoded again.
    (cache / folder.name / "stream-000000.jpg").unlink()
    stream.unpack(folder, cache)
    assert not (cache / folder.name / "stream-000000.jpg").exists()


@needs_ffmpeg
def test_unpacking_is_refused_when_a_frame_time_is_not_its_entrys(tmp_path):
    entries = [_entry(n) for n in range(FRAMES)]
    entries[2]["videoTime"] = 0.3
    folder = make_stream(tmp_path / "Scan-Toy-2", entries=entries)
    with pytest.raises(SystemExit, match="video frame 2"):
        stream.unpack(folder, tmp_path / "cache")
    folder = make_stream(tmp_path / "Scan-Toy-3", entries=[_entry(n) for n in range(FRAMES - 1)])
    with pytest.raises(SystemExit, match="frames"):
        stream.unpack(folder, tmp_path / "cache")


@needs_ffmpeg
def test_unpacking_checks_colour_against_the_keyframe_of_the_same_arkit_frame(tmp_path):
    entries = [_entry(n, keyframe="000000" if n == 1 else None) for n in range(FRAMES)]
    folder = make_stream(tmp_path / "Scan-Toy-4", entries=entries)
    (folder / "frames").mkdir()
    # The keyframe as the app writes it: upright, sRGB. Here it is the stream frame's picture exactly.
    upright = np.zeros((WIDE, TALL, 3), np.uint8)
    upright[:, TALL // 2:] = stream.srgb_table("bt709")[128]
    Image.fromarray(upright).save(folder / "frames" / "000000.jpg", quality=100)
    colour = stream.unpack(folder, tmp_path / "cache").colour
    assert colour.pairs == 1 and colour.mean_abs < 3 and abs(colour.midtone_bias) < 3


def test_a_stream_frame_photo_is_refused_until_unpacked_and_contents_count_it(tmp_path):
    folder = tmp_path / "Scan-Toy-5"
    (folder / "stream").mkdir(parents=True)
    (folder / "stream" / "stream.json").write_text(json.dumps({"video": "stream.mov", "depthScale": 0.001,
                                                               "rateHz": 10, "frames": [_entry(0)]}))
    scan = Scan(folder, tmp_path / "refs", stream_cache=tmp_path / "cache")
    with pytest.raises(SystemExit, match="stream-unpack"):
        scan.photo(scan.stream[0])
    assert Scan(tmp_path / "Scan-None", stream_cache=tmp_path / "cache").stream == []


def test_contents_counts_stream_frames_and_needs_their_poses_final(tmp_path):
    from test_capture import _make_chapter2, scan as make_scan

    folder = _make_chapter2(make_scan(tmp_path, ("input", "reference")), version="0.12")
    (folder / "stream").mkdir()
    entries = [_entry(0), _entry(1)]
    (folder / "stream" / "stream.json").write_text(json.dumps({"video": "stream.mov", "depthScale": 0.001,
                                                               "rateHz": 10, "frames": entries}))
    held = contents(Scan(folder))
    assert held.ok and held.stream_with_depth == 2
    entries[1]["poseSource"] = "capture"
    (folder / "stream" / "stream.json").write_text(json.dumps({"video": "stream.mov", "depthScale": 0.001,
                                                               "rateHz": 10, "frames": entries}))
    assert contents(Scan(folder)).missing == ["poses in the final world map"]
