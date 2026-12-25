"""The capture app's dense stream (scan contract 0.12, "stream/stream.json"): one ARKit frame every 0.1 s of the
input pass, each with LiDAR depth and confidence as PNGs and its colour as a frame of one HEVC video.

A scan's keyframes are about one a second (OfficeD: 140 over 176 s), and its stream ten a second (1,759), the rate
of the ARKitScenes photo frames train and dev were measured on (0.1 s apart within their clumps). So a scan read
through its stream is given frames as an ARKitScenes venue is.

The video is decoded once per scan into upright JPEGs (`unpack`), out of the scan folder (`CACHE`), because stages
open frames in any order and a frame of the video can only be decoded from the sync frame before it, up to a second
back. Two things the decoding must get right:

- **Colour.** The video is tagged with the camera buffer's own colour: on OfficeD full range, matrix BT.601
  (`smpte170m`), transfer BT.709. The keyframe and shot JPEGs are sRGB. Decoded with the tagged matrix and BT.709's
  curve turned into sRGB's, stream frames sit 4.7 levels (mean, 0-255) from the keyframe JPEG of the same ARKit frame,
  against 7.3 with the curve left as it is (mid-tones 8.2 levels dark); BT.709's matrix in place of the tag does worse
  (5.0). Every unpacking measures this again on its scan's own pairs (`ColourCheck`).
- **Every frame, in order.** Entry n of `stream.json` is the video's frame n. The decoder keeps every frame (no
  dropping or repeating to a constant rate), and the unpacking is refused unless the video's presentation times are
  each entry's `videoTime`.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from aomma.provenance import code_version

CACHE = Path("cache/stream")
# The JPEG quality unpacked frames are written at: high enough that the re-encoding adds little to the video's own
# loss (frames are kept as JPEG, about 0.6 MB each, rather than PNG at about 4 MB, for 1,759 frames a scan).
JPEG_QUALITY = 95
# The turn that makes a video frame upright, as `np.rot90`'s k (positive is counterclockwise).
TURNS = {"none": 0, "clockwise": -1, "half": 2, "counterclockwise": 1}
# ffmpeg's names for the tagged ranges, as its `scale` filter takes them.
RANGES = {"pc": "full", "tv": "limited"}
# Matrices the `scale` filter takes by the name ffprobe reports.
MATRICES = ("bt601", "smpte170m", "bt470bg", "bt709", "bt2020nc")


@dataclass(frozen=True)
class Probe:
    """What the video says of itself: its size, its colour tags, and each frame's presentation time (seconds)."""

    width: int
    height: int
    color_range: str
    color_space: str
    color_transfer: str
    times: list[float]


def probe(video: Path) -> Probe:
    """The video's size and colour tags (ffprobe), and its frames' presentation times read from its packets: with no
    frame reordering, packet order is frame order."""
    fields = "width,height,color_range,color_space,color_transfer"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={fields}",
                          "-of", "json", str(video)], capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    times = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    return Probe(int(stream["width"]), int(stream["height"]), stream.get("color_range", "unknown"),
                 stream.get("color_space", "unknown"), stream.get("color_transfer", "unknown"),
                 sorted(float(t.strip(",")) for t in times.split() if t.strip(",")))


def decode(video: Path, size: tuple[int, int], matrix: str, color_range: str) -> Iterator[np.ndarray]:
    """Every frame of the video in order, as (height, width, 3) RGB uint8, its YCbCr read with `matrix` and
    `color_range` (ffmpeg's names). No frame is dropped or repeated (`-fps_mode passthrough`)."""
    width, height = size
    command = ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
               f"scale=in_color_matrix={matrix}:in_range={color_range}:out_range=full,format=rgb24",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    frame_bytes = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None
        while chunk := process.stdout.read(frame_bytes):
            if len(chunk) != frame_bytes:
                raise ValueError(f"{video}: a partial frame of {len(chunk)} bytes at the end")
            yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
        error = process.stderr.read().decode() if process.stderr else ""
    if process.returncode:
        raise ValueError(f"{video}: ffmpeg failed: {error.strip()}")


def _bt709_to_linear(v: np.ndarray) -> np.ndarray:
    """BT.709's transfer undone: a coded value (0-1) to linear light."""
    return np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def _linear_to_srgb(v: np.ndarray) -> np.ndarray:
    """Linear light (0-1) coded with sRGB's transfer."""
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def srgb_table(transfer: str) -> np.ndarray:
    """A table (256 entries, uint8) taking a value coded with `transfer` (ffprobe's name) to sRGB's coding, so that
    stream frames match the keyframes' and shots' sRGB JPEGs. Refused for a transfer it does not know."""
    values = np.arange(256) / 255
    if transfer == "bt709":
        coded = _linear_to_srgb(_bt709_to_linear(values))
    elif transfer == "iec61966-2-1":
        coded = values
    else:
        raise ValueError(f"no conversion to sRGB from transfer {transfer!r}")
    return np.clip(np.round(coded * 255), 0, 255).astype(np.uint8)


def upright(image: np.ndarray, rotation: str) -> np.ndarray:
    """A decoded frame turned upright by its entry's `imageRotation` ("clockwise" is a quarter turn clockwise)."""
    return np.ascontiguousarray(np.rot90(image, TURNS[rotation]))


@dataclass(frozen=True)
class ColourCheck:
    """Unpacked stream frames against the keyframe JPEG of the same ARKit frame (`keyframe` in `stream.json`): the mean
    absolute difference (0-255 levels) over the pairs, the worst pair's, and the mean signed difference in mid-tones
    (where the keyframe's grey is 80-170), which shows a curve left unconverted."""

    pairs: int
    mean_abs: float | None
    worst_abs: float | None
    midtone_bias: float | None


def compare(unpacked: np.ndarray, keyframe: np.ndarray) -> tuple[float, float]:
    """One pair's mean absolute difference and mean signed difference in mid-tones (NaN with none)."""
    difference = unpacked.astype(float) - keyframe.astype(float)
    grey = keyframe.astype(float).mean(-1)
    mid = (grey > 80) & (grey < 170)
    return float(np.abs(difference).mean()), float(difference[mid].mean()) if mid.any() else float("nan")


@dataclass(frozen=True)
class Unpacked:
    """What an unpacking made and how (`unpack.json` beside the frames): the video's tags and how they were read, the
    largest gap between a frame's presentation time and its entry's `videoTime`, the colour check, and the code."""

    scan: str
    frames: int
    video_bytes: int
    size: list[int]
    color_range: str
    matrix: str
    transfer: str
    jpeg_quality: int
    worst_time_gap_s: float
    colour: ColourCheck
    code: dict

    @staticmethod
    def read(path: Path) -> "Unpacked":
        record = json.loads(path.read_text())
        return Unpacked(**(record | {"colour": ColourCheck(**record["colour"])}))


def folder_of(scan: str, cache: Path = CACHE) -> Path:
    """Where a scan's unpacked frames are."""
    return cache / scan


def frame_name(entry: dict) -> str:
    """A stream frame's view name: its PNGs' base name, kept apart from the keyframes', which count from 000000 too."""
    return f"stream-{entry['name']}"


def unpacked(scan_folder: Path, cache: Path = CACHE) -> Unpacked | None:
    """The scan's unpacking, if made from the video it has now; else None."""
    path = folder_of(scan_folder.name, cache) / "unpack.json"
    if not path.exists():
        return None
    made = Unpacked.read(path)
    video = json.loads((scan_folder / "stream" / "stream.json").read_text())["video"]
    return made if made.video_bytes == (scan_folder / "stream" / video).stat().st_size else None


def unpack(scan_folder: Path, cache: Path = CACHE) -> Unpacked:
    """Decode a scan's stream video once into upright sRGB JPEGs (`<cache>/<scan>/stream-<nnnnnn>.jpg`), with what made
    them in `unpack.json`; read back if already made from the same video. Refused unless the video has a frame for
    every entry and each frame's presentation time is its entry's `videoTime` within half a frame."""
    scan_folder = Path(scan_folder)
    done = unpacked(scan_folder, cache)
    if done is not None:
        return done
    meta = json.loads((scan_folder / "stream" / "stream.json").read_text())
    entries = meta["frames"]
    video = scan_folder / "stream" / meta["video"]
    found = probe(video)
    if len(found.times) != len(entries):
        raise SystemExit(f"{scan_folder.name}: the video has {len(found.times)} frames, stream.json {len(entries)}")
    gaps = np.abs(np.array(found.times) - np.array([e["videoTime"] for e in entries]))
    half_frame = 0.5 / meta["rateHz"]
    if gaps.size and gaps.max() > half_frame:
        worst = int(gaps.argmax())
        raise SystemExit(f"{scan_folder.name}: video frame {worst} is at {found.times[worst]:.3f} s, its entry at "
                         f"{entries[worst]['videoTime']:.3f} s")
    if found.color_space not in MATRICES or found.color_range not in RANGES:
        raise SystemExit(f"{scan_folder.name}: the video's colour is tagged {found.color_space!r}, range "
                         f"{found.color_range!r}: not a matrix and range this reader knows")
    table = srgb_table(found.color_transfer)
    out = folder_of(scan_folder.name, cache)
    out.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[float, float]] = []
    count = 0
    for entry, frame in zip(entries, decode(video, (found.width, found.height), found.color_space,
                                            RANGES[found.color_range])):
        image = upright(table[frame], entry["imageRotation"])
        Image.fromarray(image).save(out / f"{frame_name(entry)}.jpg", quality=JPEG_QUALITY)
        key = scan_folder / "frames" / f"{entry.get('keyframe')}.jpg"
        if entry.get("keyframe") and key.exists():
            reference = np.asarray(Image.open(key).convert("RGB"))
            if reference.shape == image.shape:
                pairs.append(compare(image, reference))
        count += 1
    if count != len(entries):
        raise SystemExit(f"{scan_folder.name}: decoded {count} frames, stream.json has {len(entries)}")
    biases = [b for _, b in pairs if np.isfinite(b)]
    colour = ColourCheck(len(pairs), float(np.mean([a for a, _ in pairs])) if pairs else None,
                         float(np.max([a for a, _ in pairs])) if pairs else None,
                         float(np.mean(biases)) if biases else None)
    made = Unpacked(scan_folder.name, count, video.stat().st_size, [found.width, found.height], found.color_range,
                    found.color_space, found.color_transfer, JPEG_QUALITY, float(gaps.max()) if gaps.size else 0.0,
                    colour, code_version(out))
    (out / "unpack.json").write_text(json.dumps(asdict(made), indent=1) + "\n")
    return made
