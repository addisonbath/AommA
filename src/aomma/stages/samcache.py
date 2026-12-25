"""SAM's masks for the frames a walk gives whose masks the instance stage reads, asked once from the frame alone and
kept for every build to reuse. The frames are picked by the stage's own rule (`instances.frames_to_read`: 1 in 4,
spread by camera pose), so a frame the stage would not read is never asked; a build refuses a frame it reads that has
no masks kept, so a change to the rule shows up at once and `aomma sam-cache` fills only the frames it now lacks.

Under `dense` a frame's masks are asked where the run's geometry says things are: the off-shell cells the frame sees
(`masks.thing_pixels`). A change to the fusion or the shell then changes the prompts, and SAM is asked again: about
17 s of SAM a frame on the c9352b1 baseline's 605 frames, about 19 h for the 3,980 frames train's and dev's walks give.
Asked from the frame alone, the masks depend on no stage, so one pass serves every build:

- The prompts cover every pixel the frame's own sure LiDAR measured, walls and floor included, by the covering rule
  the stage already uses (`masks.prompt_frame`: the deepest point of each uncovered region, a batch at a time, until
  covered or `masks.MAX_PROMPTS`).
- Every mask SAM makes for a prompt is kept: the one it chose and the three it chose from, part to whole
  (`masks.sam_asker` with candidates), so a later way of picking among them needs no new ask. The covering follows
  the chosen one, or the first of the others that holds the point where it does not (`ask_frame`).

The masks are kept beside the capture, not in a run: `<derived>/<video>/sam/<frame>.npz` for an ARKitScenes video
(`arkitscenes.DERIVED`), `refs/<scan>/sam/<frame>.npz` for one of our scans, with the picture SAM was shown and what made them (`made.json`). A run copies its frames'
followed masks into its own folder (`copy_to_run`), so the instance stage reads them as masks it asked for itself, and
refuses them unless the run's own picture of the frame is the one SAM was shown.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from aomma.stages import masks as MK

CACHE_DIR = "sam"
MADE_FILE = "made.json"
# Which way of prompting made a frame's masks; a frame asked another way is asked again.
PROMPTING = "frame-alone-2"


def segment_photo(photo: Image.Image, long_px: int) -> bytes:
    """The frame's picture as the instance stage writes it (`pipeline.venue`'s input.jpg): upright, `long_px` on its
    long side, JPEG at quality 95."""
    photo = photo.convert("RGB")
    scale = long_px / max(photo.size)
    buffer = io.BytesIO()
    photo.resize((round(photo.width * scale), round(photo.height * scale))).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def shown_to_sam(picture: bytes) -> bytes:
    """What SAM is sent for a picture: decoded and encoded again at the stage's quality (`masks.upload_quality`), as
    `masks.build` sends a run's input.jpg."""
    buffer = io.BytesIO()
    Image.open(io.BytesIO(picture)).convert("RGB").save(buffer, format="JPEG", quality=MK.upload_quality())
    return buffer.getvalue()


def measured_pixels(depth: np.ndarray) -> np.ndarray:
    """The pixels prompted at: wherever the frame's own sure LiDAR (`depth`, NaN where unsure, at the picture's size)
    measured a surface."""
    return np.isfinite(depth)


def key_of(measured: np.ndarray, sent: bytes) -> str:
    """What a frame's masks depend on: the picture SAM was sent, the pixels prompted at, and every number that steers
    the prompting."""
    steering = {"prompting": PROMPTING, "checkpoint": MK.SAM_CHECKPOINT, "min_region_px": MK.MIN_REGION_PX,
                "batch": MK.BATCH, "max_prompts": MK.MAX_PROMPTS, "shape": measured.shape, "kept": "chosen and candidates",
                "refine_iterations": 2}
    digest = hashlib.sha256(json.dumps(steering, sort_keys=True).encode())
    digest.update(hashlib.sha256(sent).digest())
    digest.update(np.packbits(measured).tobytes())
    return digest.hexdigest()[:16]


@dataclass
class CachedMasks:
    """One frame's masks: for each prompt kept (its point, x across and y down), every mask SAM gave ((N, K, H, W):
    with the point node's candidates, K is 4, its chosen one first, then the three it chose from) and which of them
    the covering followed (`followed`, (N,)); how many prompts were asked, the seconds, and the key."""

    masks: np.ndarray
    points: np.ndarray
    followed: np.ndarray
    prompts: int
    seconds: float
    key: str

    @property
    def kept(self) -> np.ndarray:
        """The mask the covering followed for each prompt, (N, H, W)."""
        return self.masks[np.arange(len(self.masks)), self.followed]

    def write(self, path: Path) -> None:
        n, k, h, w = self.masks.shape
        info = {"prompts": self.prompts, "seconds": self.seconds, "key": self.key}
        np.savez_compressed(path, packed=np.packbits(self.masks.reshape(n * k, h * w), axis=1),
                            shape=np.array([n, k, h, w]), points=self.points.reshape(-1, 2), followed=self.followed,
                            info=json.dumps(info))

    @classmethod
    def read(cls, path: Path) -> "CachedMasks":
        saved = np.load(path, allow_pickle=False)
        n, k, h, w = (int(x) for x in saved["shape"])
        masks = np.unpackbits(saved["packed"], axis=1, count=h * w).reshape(n, k, h, w).astype(bool)
        info = json.loads(str(saved["info"]))
        return cls(masks, saved["points"].reshape(-1, 2), saved["followed"], info["prompts"], info["seconds"],
                   info["key"])


def ask_frame(measured: np.ndarray, ask) -> CachedMasks:
    """Prompt `ask` (points -> a list of masks each, SAM's chosen one first, None where empty) over the `measured`
    pixels by the stage's covering rule, an unanswered point giving up only its disk (`masks.prompt_frame`, "disk").
    The covering follows SAM's chosen mask, or where that misses its point, the first of the others that holds it: SAM
    3 picks among its three by its own score, and on a plain wall or floor its pick often misses the point while a
    larger one holds it. Every mask of each prompt kept is returned."""
    given: dict[tuple[int, int], list] = {}
    which: dict[tuple[int, int], int] = {}

    def follow(points: list[tuple[int, int]]) -> list[np.ndarray | None]:
        found = ask(points)
        out = []
        for (x, y), each in zip(points, found):
            given[(x, y)] = each
            k = next((k for k, mask in enumerate(each) if mask is not None and mask[y, x]), 0)
            which[(x, y)] = k
            out.append(each[k])
        return out

    covered = MK.prompt_frame(measured, follow, miss="disk")
    h, w = measured.shape
    each = max((len(found) for found in given.values()), default=1)
    stack = np.zeros((len(covered.points), each, h, w), bool)
    followed = np.zeros(len(covered.points), int)
    for n, (x, y) in enumerate(covered.points):
        point = (int(x), int(y))
        followed[n] = which[point]
        for k, mask in enumerate(given[point]):
            if mask is not None:
                stack[n, k] = mask
    return CachedMasks(stack, covered.points, followed, covered.prompts, covered.seconds, "")


def candidates_asker(comfy, image_name: str, size: tuple[int, int]):
    """SAM through the stage's point node (`masks.sam_asker`), every mask of each prompt returned."""
    kept: list = []
    ask = MK.sam_asker(comfy, image_name, size, choose=lambda point, masks: kept.append(masks) or masks[0])

    def every(points: list[tuple[int, int]]) -> list[list[np.ndarray | None]]:
        kept.clear()
        ask(points)
        return list(kept)

    return every


def folder_for(capture) -> Path:
    """Where a capture's masks are kept: beside its laser projections for an ARKitScenes video, beside its references
    for one of our scans."""
    if capture.source != "arkitscenes":
        return Path(getattr(capture, "refs", "refs")) / capture.name / CACHE_DIR
    from aomma.data.arkitscenes import DERIVED

    return DERIVED / capture.video_id / CACHE_DIR


def fill(capture, views: list, comfy, long_px: int, folder: Path | None = None, log=print) -> dict:
    """Each of `views`' masks, asked once (`ask_frame`) and written to the capture's folder (`folder_for`); a frame
    already there with the same key is kept. `comfy` is one client or several, over whose servers the frames are
    spread, each frame's jobs on one (`lightservers.spread_over`), as the stage spreads its own
    (`masks.ALL_LIGHT_SERVERS`); the caller proves them equal first. Returns the totals."""
    import threading

    from aomma.backends import lightservers
    from aomma.provenance import code_version

    folder = folder or folder_for(capture)
    folder.mkdir(parents=True, exist_ok=True)
    clients = comfy if isinstance(comfy, list) else [comfy]
    started = time.time()
    lock = threading.Lock()
    finished = [0]

    def one(view, client) -> CachedMasks | None:
        """The frame's masks asked of `client` and written, or None where those kept already have its key."""
        picture = segment_photo(capture.photo(view), long_px)
        size = Image.open(io.BytesIO(picture)).size
        measured = measured_pixels(capture.upsampled_depth(view, size))
        sent = shown_to_sam(picture)
        key = key_of(measured, sent)
        path = folder / f"{view.name}.npz"
        found = None
        if not (path.is_file() and CachedMasks.read(path).key == key):
            name = client.upload_image(sent, f"{capture.name}-{view.name}.jpg")
            found = ask_frame(measured, candidates_asker(client, name, size))
            found.key = key
            (folder / f"{view.name}.jpg").write_bytes(picture)
            found.write(path)
        with lock:
            finished[0] += 1
            if finished[0] % 10 == 0:
                log(f"{capture.name}: {finished[0]} of {len(views)} frames, {time.time() - started:.0f} s", flush=True)
        return found

    if len(clients) == 1:
        results, by, moved = {v.name: one(v, clients[0]) for v in views}, {v.name: 0 for v in views}, []
    else:
        results, by, moved = lightservers.spread_over(views, len(clients), lambda v, k: one(v, clients[k]))
    for name, k, error in moved:
        log(f"{capture.name} {name}: asked again elsewhere, {clients[k].url} failed ({error})", flush=True)
    made = {name: found for name, found in results.items() if found is not None}
    record = folder / MADE_FILE
    done = json.loads(record.read_text()) if record.exists() else {}
    done.update({"prompting": PROMPTING, "checkpoint": MK.SAM_CHECKPOINT, "node": "AommaSAM3Points",
                 "long_px": long_px, "code": code_version(folder), "updated": str(date.today()),
                 "frames": len(list(folder.glob("*.npz")))})
    # Which server made each frame: they give the same masks, proved on the test frame, so this is a record only.
    done["servers"] = done.get("servers", {}) | {name: clients[by[name]].url for name in made}
    record.write_text(json.dumps(done, indent=1) + "\n")
    return {"made": len(made), "kept": len(results) - len(made),
            "masks": sum(len(f.points) for f in made.values()), "prompts": sum(f.prompts for f in made.values()),
            "at_cap": sum(f.prompts >= MK.MAX_PROMPTS for f in made.values()),
            "seconds": round(sum(f.seconds for f in made.values()), 1),
            "servers": {url: sum(clients[by[n]].url == url for n in made) for url in (c.url for c in clients)}}


def copy_to_run(run_dir: Path, frames: list, capture, frames_dir: str, long_px: int) -> int:
    """Each given frame's kept masks (those the covering followed) written into the run (`<run>/<frames_dir>/<frame>/sam.npz`, as
    `masks.FrameMasks`), its key the cache's. Refused for a frame whose run picture is not the one SAM was shown, or
    that has no masks kept yet. Returns how many frames were copied."""
    folder = folder_for(capture)
    copied = 0
    for frame in frames:
        target = run_dir / frames_dir / frame.name
        picture = (target / "input.jpg").read_bytes()
        path = folder / f"{frame.name}.npz"
        if not path.is_file():
            raise SystemExit(f"{capture.name} {frame.name}: no masks kept (`aomma sam-cache`)")
        cached = CachedMasks.read(path)
        size = Image.open(io.BytesIO(picture)).size
        if cached.key != key_of(measured_pixels(frame.upsampled_depth(size)), shown_to_sam(picture)):
            raise SystemExit(f"{capture.name} {frame.name}: the kept masks were asked of another picture or prompts")
        if (target / MK.SAM_FILE).is_file() and MK.FrameMasks.read(target).key == cached.key:
            continue
        MK.FrameMasks(cached.kept, cached.points, cached.prompts, cached.seconds, cached.key).write(target)
        copied += 1
    return copied
