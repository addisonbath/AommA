"""Masks of the things in each given frame, from SAM 3.1, prompted where the measured geometry says things are.

The instance stage splits the fused cells that stand clear of the shell into separate things by lifting 2D masks onto
them. Its masks decide its merges: Mask2Former's panoptic segments leave a vase on a sideboard in the sideboard's
segment, so the two become one instance (merges lost 192 of 548 seen objects on the train rooms,
lab/20261211-object-causes). SAM 3.1 gives a whole-object mask for the thing under a point prompt, with no class
deciding what is found (lab/20261211-sam-probe: a sofa one mask, its cushion apart, each thing on a shelf its own).

Prompts are placed by the geometry, not on a grid: a grid spent most of its prompts on walls, floor and wallpaper and
missed small things between its points, at about 1.7 s a prompt. Per frame, the off-shell cells the frame's own LiDAR
sees are projected into it (`thing_pixels`); SAM is asked at the deepest point of each region no mask covers yet, a
batch at a time, until those pixels are covered or `MAX_PROMPTS` is reached (`prompt_frame`). The masks are written
per frame (`<run>/frames/<frame>/sam.npz`), so the stage is resumable and a rerun reads them.

Pixels are the frame's segmenting size (its input.jpg, 1024 px on the long side). Frames: the run's world, +z up.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy import ndimage

from aomma.data.capture import VENUE_RUN_TO_SCAN

SAM_FILE = "sam.npz"
SAM_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"
# A projected cell agrees with the frame's LiDAR when their depths differ by less than this share of the depth: the
# lifters' relative tolerance (5%), suited to phone LiDAR whose scatter grows with range.
DEPTH_SHARE = 0.05
# Each projected cell is drawn as the square it covers in the frame (a 2 cm cell a metre away spans about 15 px at the
# segmenting size), as `stages.views.outline_mask` draws an instance, so the regions are whole, not a scatter of dots;
# then closed by this many pixels, to bridge the gaps sparse cells leave on a far or slanting surface.
CLOSE_PX = 3
# An uncovered region smaller than this is not prompted: about a 10 cm thing at 3 m on a 1024 px frame, below which the
# region is a fringe of a mask already made rather than a thing of its own.
MIN_REGION_PX = 150
# Prompts sent to SAM in one workflow: one image upload and one queue wait for many prompts.
BATCH = 12
# At most this many prompts a frame: twice the most things the probe's busiest frame held, a bound on a pathological
# frame's cost (about 100 s at 1.7 s a prompt), never reached by an ordinary one.
MAX_PROMPTS = 60
# SAM's own score a mask must reach, as the photo pipeline's point prompts use it (`stages.segment`).
SAM_THRESHOLD = 0.5


@dataclass
class FrameMasks:
    """One frame's masks: (N, H, W) booleans, the point (x across, y down) each was prompted at, and the cost."""

    masks: np.ndarray
    points: np.ndarray
    prompts: int
    seconds: float

    def write(self, folder: Path) -> None:
        n, h, w = self.masks.shape
        np.savez_compressed(folder / SAM_FILE, packed=np.packbits(self.masks.reshape(n, h * w), axis=1),
                            shape=np.array([n, h, w]), points=self.points.reshape(-1, 2),
                            info=json.dumps({"prompts": self.prompts, "seconds": self.seconds}))

    @classmethod
    def read(cls, folder: Path) -> "FrameMasks":
        saved = np.load(folder / SAM_FILE, allow_pickle=False)
        n, h, w = (int(x) for x in saved["shape"])
        masks = np.unpackbits(saved["packed"], axis=1, count=h * w).reshape(n, h, w).astype(bool)
        info = json.loads(str(saved["info"]))
        return cls(masks, saved["points"], info["prompts"], info["seconds"])


def thing_pixels(points: np.ndarray, frame, size: tuple[int, int], depth: np.ndarray) -> np.ndarray:
    """Where the off-shell cells `points` (run's world) show in the frame at `size` (width, height): those in front of
    the camera whose depth agrees with the frame's LiDAR (`depth`, metres at `size`, NaN where unsure), each drawn as
    the square it covers, closed by `CLOSE_PX` and their holes filled."""
    from aomma.stages.fuse import VOXEL_M

    cols, rows = size
    i = frame.intrinsics
    fx, fy = i["fx"] * cols / i["width"], i["fy"] * rows / i["height"]
    cx, cy = i["cx"] * cols / i["width"], i["cy"] * rows / i["height"]
    to_camera = np.linalg.inv(np.linalg.inv(VENUE_RUN_TO_SCAN) @ frame.camera_to_world)
    camera = points @ to_camera[:3, :3].T + to_camera[:3, 3]
    along = -camera[:, 2]
    front = along > 0.05
    u = np.floor(camera[front, 0] / along[front] * fx + cx).astype(int)
    v = np.floor(-camera[front, 1] / along[front] * fy + cy).astype(int)
    d = along[front]
    inside = (u >= 0) & (u < cols) & (v >= 0) & (v < rows)
    u, v, d = u[inside], v[inside], d[inside]
    measured = depth[v, u]
    agree = np.isfinite(measured) & (np.abs(measured - d) < DEPTH_SHARE * measured)
    marked = np.zeros((rows, cols), bool)
    half = np.ceil(VOXEL_M * fx / d[agree] / 2).astype(int)
    for h in np.unique(half):
        dots = np.zeros((rows, cols), bool)
        pick = half == h
        dots[v[agree][pick], u[agree][pick]] = True
        marked |= ndimage.binary_dilation(dots, structure=np.ones((2 * h + 1, 2 * h + 1), bool))
    marked = ndimage.binary_closing(marked, iterations=CLOSE_PX)
    return ndimage.binary_fill_holes(marked)


def next_points(uncovered: np.ndarray, limit: int) -> list[tuple[int, int]]:
    """A prompt point for each uncovered region of `MIN_REGION_PX` or more, largest first, at most `limit`: the
    region's deepest pixel (farthest from its edge), so the point sits well inside the thing."""
    regions, count = ndimage.label(uncovered)
    if not count:
        return []
    sizes = ndimage.sum(uncovered, regions, range(1, count + 1))
    order = [r + 1 for r in np.argsort(-sizes) if sizes[r] >= MIN_REGION_PX][:limit]
    distance = ndimage.distance_transform_edt(uncovered)
    found = []
    for region in order:
        inside = np.where(regions == region, distance, -1)
        y, x = np.unravel_index(np.argmax(inside), inside.shape)
        found.append((int(x), int(y)))
    return found


def prompt_frame(things: np.ndarray, ask: Callable[[list[tuple[int, int]]], list[np.ndarray]]) -> FrameMasks:
    """Prompt `ask` (points -> one mask each, empty where SAM found nothing) until the `things` pixels are covered.
    A mask that does not hold its own point is SAM answering about something else and is dropped; a point that gets
    no mask has its region marked done, so it is not asked again."""
    started = time.time()
    covered = np.zeros_like(things)
    done = np.zeros_like(things)
    masks, points, prompts = [], [], 0
    while prompts < MAX_PROMPTS:
        asked = next_points(things & ~covered & ~done, min(BATCH, MAX_PROMPTS - prompts))
        if not asked:
            break
        prompts += len(asked)
        regions, _ = ndimage.label(things & ~covered & ~done)
        for (x, y), mask in zip(asked, ask(asked)):
            if mask is not None and mask.any() and mask[y, x]:
                masks.append(mask)
                points.append((x, y))
                covered |= mask
            else:
                # Only an unanswered region is done: a mask often holds one thing of several in its region (a vase
                # on a sideboard), and the rest is asked next. Marking every asked region done left 43-60% of the
                # thing pixels unasked on the train rooms (lab/20261212-sam-merges).
                done |= regions == regions[y, x]
    shape = (len(masks), *things.shape)
    stack = np.array(masks, bool).reshape(shape) if masks else np.zeros(shape, bool)
    return FrameMasks(stack, np.array(points, int).reshape(-1, 2), prompts, round(time.time() - started, 1))


def sam_asker(comfy, image_name: str, size: tuple[int, int]) -> Callable[[list[tuple[int, int]]], list[np.ndarray]]:
    """SAM 3.1 through ComfyUI: one `SAM3_Detect` a point, all of a batch in one workflow; each point's best mask."""
    width, height = size

    def ask(points: list[tuple[int, int]]) -> list[np.ndarray]:
        workflow: dict = {
            "image": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "sam": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM_CHECKPOINT}},
            "blank": {"class_type": "EmptyImage", "inputs": {"width": width, "height": height, "batch_size": 1,
                                                             "color": 0}},
        }
        for n, (x, y) in enumerate(points):
            workflow[f"pos_{n}"] = {"class_type": "PrimitiveString", "inputs": {"value": json.dumps([{"x": x, "y": y}])}}
            workflow[f"detect_{n}"] = {"class_type": "SAM3_Detect", "inputs": {
                "model": ["sam", 0], "image": ["image", 0], "threshold": SAM_THRESHOLD, "refine_iterations": 2,
                "individual_masks": True, "positive_coords": [f"pos_{n}", 0]}}
            workflow[f"img_{n}"] = {"class_type": "MaskToImage", "inputs": {"mask": [f"detect_{n}", 0]}}
            workflow[f"batch_{n}"] = {"class_type": "ImageBatch", "inputs": {"image1": ["blank", 0],
                                                                               "image2": [f"img_{n}", 0]}}
            workflow[f"out_{n}"] = {"class_type": "PreviewImage", "inputs": {"images": [f"batch_{n}", 0]}}
        outputs = comfy.run(workflow, label=f"{len(points)} masks at things {image_name}")
        found = []
        for n, (x, y) in enumerate(points):
            best = None
            for file in outputs.get(f"out_{n}", {}).get("images", [])[1:]:
                mask = np.asarray(Image.open(io.BytesIO(comfy.fetch(file))).convert("L")) > 127
                if mask.shape != (height, width):
                    mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.NEAREST))
                if mask[min(y, height - 1), min(x, width - 1)] and (best is None or mask.sum() < best.sum()):
                    best = mask  # of several holding the point, the tightest: the thing, not what it stands on
            found.append(best)
        return found

    return ask


def build(run_dir: Path, frames: list, off_points: np.ndarray, comfy, frames_dir: str = "frames") -> dict:
    """Each given frame's masks, written to `<run>/<frames_dir>/<frame>/sam.npz`; frames already done are kept.
    Returns the totals (frames made and kept, masks, prompts, seconds)."""
    made = kept = masks = prompts = 0
    seconds = 0.0
    for frame in sorted(frames, key=lambda f: f.name):
        folder = run_dir / frames_dir / frame.name
        if (folder / SAM_FILE).is_file():
            kept += 1
            continue
        photo = Image.open(folder / "input.jpg")
        size = photo.size
        depth = frame.upsampled_depth(size)
        things = thing_pixels(off_points, frame, size, depth)
        buffer = io.BytesIO()
        photo.convert("RGB").save(buffer, format="JPEG", quality=95)
        name = comfy.upload_image(buffer.getvalue(), f"{run_dir.name}-{frame.name}.jpg")
        found = prompt_frame(things, sam_asker(comfy, name, size))
        found.write(folder)
        made, masks, prompts, seconds = made + 1, masks + len(found.masks), prompts + found.prompts, seconds + found.seconds
    return {"made": made, "kept": kept, "masks": masks, "prompts": prompts, "seconds": round(seconds, 1)}
