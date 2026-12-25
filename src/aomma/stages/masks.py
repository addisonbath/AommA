"""Masks of the things in each given frame, from SAM 3.1, prompted where the measured geometry says things are.

The instance stage splits the fused cells that stand clear of the shell into separate things by lifting 2D masks onto
them. Its masks decide its merges: Mask2Former's panoptic segments leave a vase on a sideboard in the sideboard's
segment, so the two become one instance (merges lost 192 of 548 seen objects on the train rooms,
lab/20261211-object-causes). SAM 3.1 gives a whole-object mask for the thing under a point prompt, with no class
deciding what is found (lab/20261211-sam-probe: a sofa one mask, its cushion apart, each thing on a shelf its own).

Prompts are placed by the geometry, not on a grid: a grid spent most of its prompts on walls, floor and wallpaper and
missed small things between its points. Per frame, the off-shell cells the frame's own LiDAR
sees are projected into it (`thing_pixels`); SAM is asked at the deepest point of each region no mask covers yet, a
batch at a time, until those pixels are covered or `MAX_PROMPTS` is reached (`prompt_frame`). The masks are written
per frame (`<run>/frames/<frame>/sam.npz`), so the stage is resumable and a rerun reads them.

With `PROMPT_INSIDE`, a second pass asks inside what the masks already cover: the off-shell cells are cut into pieces
at concave creases (`pieces`: a vase meets the sideboard's top in one, a cabinet's flush door does not), and each piece
a frame shows that no prompt landed on is asked at its own deepest pixel. A region is otherwise asked only until a mask
covers it, so the vase under the sideboard's mask was never asked about: of the train rooms' 104 merged objects, about
70 had no mask isolating them in any frame (lab/20261215-pipeline-review, agents 4 and 9).

With `ALL_LIGHT_SERVERS`, the frames are spread over every light server in config (jai's and this Mac's), each frame's
jobs in order on one server, as each batch depends on what the masks before it covered; frames are independent, so a
free server takes the next (`backends.lightservers`). A server is used only once it gives the main server's masks to the
pixel on a test frame, so which server made a frame changes nothing in it.

With `NAMED_PROMPTS`, after the point prompts each frame is asked for every match of each of the venue's nouns
(`stages.names`, the VLM's list from a few frames), SAM 3's text detection, each match its own mask, kept after the
point masks with the noun it answered (`named_masks`). The point masks are asked exactly as before, so a frame's first
masks are the point pass's.

Pixels are the frame's segmenting size (its input.jpg, 1024 px on the long side). Frames: the run's world, +z up.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy import ndimage

from aomma.backends import lightservers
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
# frame's cost (about 7 s of server time at 0.12 s a prompt), never reached by an ordinary one.
MAX_PROMPTS = 60
# A placebo (`lab/with.py placebo_jpeg`): each frame uploaded to SAM at JPEG quality 94 instead of 95, which should
# change nothing a mask follows. A rebuild of the same code repeats exactly (lab/20261214-baseline-sam-b), so it cannot
# show how far a change moves what it was not aimed at; this nudges every frame's masks, and through them the groups,
# the boxes and the VLM's pictures and asks, as a change to the instances does.
PLACEBO_JPEG = False
# Whether SAM is asked again, after the covering pass, at each piece of the off-shell cells (cut at concave creases) a
# frame shows that no prompt landed on (`pieces`, `inside_points`). Off: dry-run on two train runs, the pieces leak
# through noisy normals (the largest held 45% of a room's off-shell cells) and the pass added under one prompt a frame
# (lab/mask_probe.toml, its note), so its probe has not been run.
PROMPT_INSIDE = False
# Whether each prompt keeps, of the mask SAM gives and the three it made before choosing (part to whole), the largest
# that holds its point, lies mostly over thing pixels and holds together in depth (`whole`). Half of SAM's answers on
# the train rooms were a piece of their object, a quarter isolated it (lab/20261215-pipeline-review, agent 9). Needs
# the node's `candidates` input (tools/comfy_sam3_points). Off until its probe is read (lab/mask_candidates.toml).
WHOLE_CANDIDATES = False
# Whether each frame is also asked for every match of the venue's nouns (`named_masks`, `stages.names`). Off until its
# probe is read (lab/named_prompts.toml). Needs the node `AommaSAM3Words` (tools/comfy_sam3_points).
NAMED_PROMPTS = False
# Whether the frames are spread over every light server in config, each server first proved to give the main server's
# masks (`backends.lightservers`), rather than all asked of the main one. Changes how long the stage takes, never
# its masks: on jai, one server holds the GPU 95% busy (lab/20261218-sam-throughput), and this Mac's server gave jai's
# masks to the pixel at about 2.0 s a job against jai's 0.9 (lab/20261218-sam-mac). Two train venues built on jai's
# server alone and on both gave all 46 frames' masks and both runs' instances identical, the masks in 0.67-0.74 of
# the time (lab/20261218-sam-two-machines).
ALL_LIGHT_SERVERS = True
# A noun's match is kept when SAM 3 scores it above this: `SAM3_Detect`'s default, the threshold SAM 3's detection is
# evaluated at.
WORD_THRESHOLD = 0.5
# The most matches kept a noun in a frame, the best scored first: more of one kind than a train frame shows (the chairs
# round a table), so it binds only on a noun that matches nearly everything.
PER_WORD = 20


@dataclass
class FrameMasks:
    """One frame's masks: (N, H, W) booleans, the point (x across, y down) each was prompted at, the cost, the key
    of what they were asked from (`inputs_key`; empty on files written before it was kept), and the noun each mask
    answered (`NAMED_PROMPTS`; "" for a point prompt's mask, whose point is where it was asked; a named mask's point is
    its innermost pixel, `inner_point`). `words` is empty when no mask was named."""

    masks: np.ndarray
    points: np.ndarray
    prompts: int
    seconds: float
    key: str = ""
    words: list[str] = field(default_factory=list)

    def word_of(self, n: int) -> str:
        return self.words[n] if n < len(self.words) else ""

    def write(self, folder: Path) -> None:
        n, h, w = self.masks.shape
        info = {"prompts": self.prompts, "seconds": self.seconds, "key": self.key}
        # Written only when a mask was named, so the files of point prompts alone stay as they were.
        if any(self.words):
            info["words"] = self.words
        np.savez_compressed(folder / SAM_FILE, packed=np.packbits(self.masks.reshape(n, h * w), axis=1),
                            shape=np.array([n, h, w]), points=self.points.reshape(-1, 2), info=json.dumps(info))

    @classmethod
    def read(cls, folder: Path) -> "FrameMasks":
        saved = np.load(folder / SAM_FILE, allow_pickle=False)
        n, h, w = (int(x) for x in saved["shape"])
        masks = np.unpackbits(saved["packed"], axis=1, count=h * w).reshape(n, h, w).astype(bool)
        info = json.loads(str(saved["info"]))
        return cls(masks, saved["points"], info["prompts"], info["seconds"], info.get("key", ""), info.get("words", []))


def projected(points: np.ndarray, frame, size: tuple[int, int], depth: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The cells of `points` (run's world) that show in the frame at `size` (width, height): in front of the camera,
    inside the picture, and at a depth agreeing with the frame's LiDAR (`depth`, metres at `size`, NaN where unsure).
    Returns their indices into `points`, their pixel (u across, v down), the half side in pixels of the square each
    covers, and their depth."""
    from aomma.stages.fuse import VOXEL_M

    cols, rows = size
    i = frame.intrinsics
    fx, fy = i["fx"] * cols / i["width"], i["fy"] * rows / i["height"]
    cx, cy = i["cx"] * cols / i["width"], i["cy"] * rows / i["height"]
    to_camera = np.linalg.inv(np.linalg.inv(VENUE_RUN_TO_SCAN) @ frame.camera_to_world)
    camera = points @ to_camera[:3, :3].T + to_camera[:3, 3]
    along = -camera[:, 2]
    index = np.flatnonzero(along > 0.05)
    u = np.floor(camera[index, 0] / along[index] * fx + cx).astype(int)
    v = np.floor(-camera[index, 1] / along[index] * fy + cy).astype(int)
    d = along[index]
    inside = (u >= 0) & (u < cols) & (v >= 0) & (v < rows)
    index, u, v, d = index[inside], u[inside], v[inside], d[inside]
    measured = depth[v, u]
    agree = np.isfinite(measured) & (np.abs(measured - d) < DEPTH_SHARE * measured)
    half = np.ceil(VOXEL_M * fx / d[agree] / 2).astype(int)
    return index[agree], u[agree], v[agree], half, d[agree]


def thing_pixels(points: np.ndarray, frame, size: tuple[int, int], depth: np.ndarray) -> np.ndarray:
    """Where the off-shell cells `points` (run's world) show in the frame at `size` (width, height): those whose depth
    agrees with the frame's LiDAR (`projected`), each drawn as the square it covers, closed by `CLOSE_PX` and their
    holes filled."""
    cols, rows = size
    _, u, v, half, _ = projected(points, frame, size, depth)
    marked = np.zeros((rows, cols), bool)
    for h in np.unique(half):
        dots = np.zeros((rows, cols), bool)
        pick = half == h
        dots[v[pick], u[pick]] = True
        marked |= ndimage.binary_dilation(dots, structure=np.ones((2 * h + 1, 2 * h + 1), bool))
    marked = ndimage.binary_closing(marked, iterations=CLOSE_PX)
    return ndimage.binary_fill_holes(marked)


def pieces(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Each off-shell cell's piece: the cells connected over the cell graph (`instances.LINK_M`) never across a concave
    crease (`association.creased`), numbered from 0. Where two things meet, the join is mostly a concave crease (a vase
    on a sideboard's top, a chair against a table's edge); a cabinet's door and its frame meet flush and stay one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from aomma.stages import association as A
    from aomma.stages import instances as I

    edges = cKDTree(points).query_pairs(I.LINK_M, output_type="ndarray").reshape(-1, 2)
    keep = edges[~A.creased(points, normals, edges[:, 0], edges[:, 1])]
    graph = coo_matrix((np.ones(len(keep)), (keep[:, 0], keep[:, 1])), shape=(len(points), len(points)))
    return connected_components(graph, directed=False)[1]


def piece_pixels(points: np.ndarray, piece: np.ndarray, frame, size: tuple[int, int], depth: np.ndarray
                 ) -> np.ndarray:
    """Which piece shows at each pixel ((height, width), -1 where none): each cell the frame shows (`projected`) drawn as
    the square it covers, farther cells first so a nearer one covers them."""
    cols, rows = size
    index, u, v, half, d = projected(points, frame, size, depth)
    out = np.full((rows, cols), -1)
    for k in np.argsort(-d, kind="stable"):
        h = half[k]
        out[max(v[k] - h, 0):v[k] + h + 1, max(u[k] - h, 0):u[k] + h + 1] = piece[index[k]]
    return out


def inside_points(shown: np.ndarray, things: np.ndarray, asked: list[tuple[int, int]], limit: int
                  ) -> list[tuple[int, int]]:
    """A prompt for each piece the frame shows (`shown`, from `piece_pixels`) that no prompt in `asked` landed on, over
    `MIN_REGION_PX` of thing pixels, largest first, at most `limit`: its region's deepest pixel."""
    hit = {int(shown[y, x]) for x, y in asked}
    ids, sizes = np.unique(shown[(shown >= 0) & things], return_counts=True)
    order = [int(i) for i, n in sorted(zip(ids, sizes), key=lambda t: (-t[1], t[0]))
             if n >= MIN_REGION_PX and int(i) not in hit][:limit]
    found = []
    for piece in order:
        region = (shown == piece) & things
        distance = ndimage.distance_transform_edt(region)
        y, x = np.unravel_index(np.argmax(distance), distance.shape)
        found.append((int(x), int(y)))
    return found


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


def prompt_frame(things: np.ndarray, ask: Callable[[list[tuple[int, int]]], list[np.ndarray]],
                 shown: np.ndarray | None = None, miss: str = "region") -> FrameMasks:
    """Prompt `ask` (points -> one mask each, empty where SAM found nothing) until the `things` pixels are covered.
    A mask that does not hold its own point is SAM answering about something else and is dropped; a point that gets
    no mask has its region marked done, so it is not asked again. With `miss="disk"`, only the disk round the point
    reaching its region's edge is done: where the pixels asked are everything a frame measured (`stages.samcache`), a
    region is the walls, the floor and the things against them at once, and one unanswered point on a plain wall would
    leave every thing in it unasked. With `shown` (`piece_pixels`), then once more at each piece no prompt landed on
    (`inside_points`), within `MAX_PROMPTS` in all."""
    started = time.time()
    covered = np.zeros_like(things)
    done = np.zeros_like(things)
    masks, points, prompts = [], [], 0
    asked_all: list[tuple[int, int]] = []
    while prompts < MAX_PROMPTS:
        asked = next_points(things & ~covered & ~done, min(BATCH, MAX_PROMPTS - prompts))
        if not asked:
            break
        prompts += len(asked)
        asked_all += asked
        open_ = things & ~covered & ~done
        regions, _ = ndimage.label(open_)
        reach = ndimage.distance_transform_edt(open_) if miss == "disk" else None
        for (x, y), mask in zip(asked, ask(asked)):
            if mask is not None and mask.any() and mask[y, x]:
                masks.append(mask)
                points.append((x, y))
                covered |= mask
            else:
                # Only an unanswered region is done: a mask often holds one thing of several in its region (a vase
                # on a sideboard), and the rest is asked next. Marking every asked region done left 43-60% of the
                # thing pixels unasked on the train rooms (lab/20261212-sam-merges).
                if reach is None:
                    done |= regions == regions[y, x]
                else:
                    rows, cols = np.ogrid[:things.shape[0], :things.shape[1]]
                    done |= (regions == regions[y, x]) & ((rows - y) ** 2 + (cols - x) ** 2 <= reach[y, x] ** 2)
    if shown is not None:
        inside = inside_points(shown, things, asked_all, MAX_PROMPTS - prompts)
        for start in range(0, len(inside), BATCH):
            batch = inside[start:start + BATCH]
            prompts += len(batch)
            for (x, y), mask in zip(batch, ask(batch)):
                if mask is not None and mask.any() and mask[y, x]:
                    masks.append(mask)
                    points.append((x, y))
    shape = (len(masks), *things.shape)
    stack = np.array(masks, bool).reshape(shape) if masks else np.zeros(shape, bool)
    return FrameMasks(stack, np.array(points, int).reshape(-1, 2), prompts, round(time.time() - started, 1))


def sam_asker(comfy, image_name: str, size: tuple[int, int],
              choose: Callable[[tuple[int, int], list[np.ndarray]], np.ndarray | None] | None = None
              ) -> Callable[[list[tuple[int, int]]], list[np.ndarray]]:
    """SAM 3.1 through ComfyUI: a batch of points in one `AommaSAM3Points` node (`tools/comfy_sam3_points`), which
    encodes the frame once; one mask per point, None where it is empty. With `choose`, the node's candidates are asked
    for too (four masks a point) and `choose(point, masks)` keeps one (`whole`).

    ComfyUI's own `SAM3_Detect` encodes the image again for every point and every refinement pass: 1.76 s of server
    time a point. The node makes the same calls with the encoding kept, and gave the same masks to the pixel on all 109
    points tried, in 13 s of server time against 184 s (lab/20261214-sam-points-check). A server without the node
    rejects the workflow, naming the missing node."""
    width, height = size

    def ask(points: list[tuple[int, int]]) -> list[np.ndarray]:
        workflow: dict = {
            "image": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "sam": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM_CHECKPOINT}},
            "points": {"class_type": "PrimitiveString", "inputs": {"value": json.dumps([[x, y] for x, y in points])}},
            "segment": {"class_type": "AommaSAM3Points", "inputs": {
                "model": ["sam", 0], "image": ["image", 0], "points": ["points", 0],
                "refine_iterations": 2}},  # the point, then its mask fed back once: SAM3_Detect's default
            "picture": {"class_type": "MaskToImage", "inputs": {"mask": ["segment", 0]}},
            "out": {"class_type": "PreviewImage", "inputs": {"images": ["picture", 0]}},
        }
        if choose is not None:
            workflow["segment"]["inputs"]["candidates"] = True
        each = 4 if choose is not None else 1
        outputs = comfy.run(workflow, label=f"{len(points)} masks at things {image_name}")
        files = outputs.get("out", {}).get("images", [])
        if len(files) != each * len(points):
            raise RuntimeError(f"SAM gave {len(files)} masks for {len(points)} points on {image_name}")
        found = []
        for file in files:
            mask = np.asarray(Image.open(io.BytesIO(comfy.fetch(file))).convert("L")) > 127
            if mask.shape != (height, width):
                mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.NEAREST))
            found.append(mask if mask.any() else None)
        if choose is None:
            return found
        return [choose(point, found[each * k:each * (k + 1)]) for k, point in enumerate(points)]

    return ask


def holds_together(mask: np.ndarray, depth: np.ndarray) -> bool:
    """Whether a mask's pixels with sure LiDAR (`depth`, NaN where unsure) form one surface: joined pixel to pixel
    (4-neighbours) across no jump of `DEPTH_SHARE` of the depth, the largest such piece holding `instances.CONTAIN_SHARE`
    of them, so a few pixels bled across an edge do not count against it."""
    from aomma.stages import instances as I

    sure = mask & np.isfinite(depth)
    total = int(sure.sum())
    if not total:
        return False
    d = np.where(sure, depth, np.nan)
    with np.errstate(invalid="ignore"):
        right = sure[:, :-1] & sure[:, 1:] & (np.abs(d[:, 1:] - d[:, :-1]) < DEPTH_SHARE * d[:, :-1])
        down = sure[:-1, :] & sure[1:, :] & (np.abs(d[1:, :] - d[:-1, :]) < DEPTH_SHARE * d[:-1, :])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    index = np.full(mask.shape, -1)
    index[sure] = np.arange(total)
    rows = np.r_[index[:, :-1][right], index[:-1, :][down]]
    cols = np.r_[index[:, 1:][right], index[1:, :][down]]
    _, label = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(total, total)),
                                    directed=False)
    return np.bincount(label).max() >= I.CONTAIN_SHARE * total


def whole(point: tuple[int, int], candidates: list[np.ndarray], things: np.ndarray, depth: np.ndarray
          ) -> np.ndarray | None:
    """Of a prompt's masks (SAM's chosen mask first, then its three candidates), the largest that holds its point, has
    `instances.CONTAIN_SHARE` of its sure pixels over thing pixels (it does not run onto the shell) and holds together
    in depth (`holds_together`); SAM's chosen mask where none does."""
    from aomma.stages import instances as I

    x, y = point
    best = None
    for mask in candidates:
        if mask is None or not mask[y, x]:
            continue
        sure = mask & np.isfinite(depth)
        if (sure & things).sum() < I.CONTAIN_SHARE * max(int(sure.sum()), 1) or not holds_together(mask, depth):
            continue
        if best is None or mask.sum() > best.sum():
            best = mask
    return best if best is not None else candidates[0]


def inner_point(mask: np.ndarray, depth: np.ndarray) -> tuple[int, int]:
    """A named mask's point, as a point prompt's is where it was asked: its pixel farthest from its edge among those
    with sure LiDAR (`depth` finite), so the point lifts onto a cell; its innermost pixel where none is sure."""
    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    sure = mask & np.isfinite(depth)
    pick = np.where(sure if sure.any() else mask, distance, -1)
    y, x = np.unravel_index(np.argmax(pick), pick.shape)
    return int(x), int(y)


def word_asker(comfy, image_name: str, size: tuple[int, int]
               ) -> Callable[[list[str]], list[tuple[np.ndarray, str, float]]]:
    """SAM 3.1's text detection through ComfyUI: every match of each noun above `WORD_THRESHOLD`, at most `PER_WORD` a
    noun, refined as `SAM3_Detect` refines them, in one `AommaSAM3Words` node that encodes the frame once
    (`tools/comfy_sam3_points`). Each match is (mask, noun, score); empty masks are dropped."""
    width, height = size

    def ask(words: list[str]) -> list[tuple[np.ndarray, str, float]]:
        if not words:
            return []
        workflow: dict = {
            "image": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "sam": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM_CHECKPOINT}},
            "words": {"class_type": "PrimitiveString", "inputs": {"value": json.dumps(words)}},
            "segment": {"class_type": "AommaSAM3Words", "inputs": {
                "model": ["sam", 0], "clip": ["sam", 1], "image": ["image", 0], "words": ["words", 0],
                "threshold": WORD_THRESHOLD, "refine_iterations": 2, "per_word": PER_WORD}},
            "picture": {"class_type": "MaskToImage", "inputs": {"mask": ["segment", 0]}},
            "out": {"class_type": "PreviewImage", "inputs": {"images": ["picture", 0]}},
        }
        outputs = comfy.run(workflow, label=f"{len(words)} nouns {image_name}")
        found = json.loads(outputs.get("segment", {}).get("text", ["[]"])[0])
        # A node with no match returns an empty batch, which the preview shows as nothing.
        files = outputs.get("out", {}).get("images", []) if found else []
        if len(files) != len(found):
            raise RuntimeError(f"SAM gave {len(files)} masks for {len(found)} matches on {image_name}")
        kept = []
        for file, match in zip(files, found):
            mask = np.asarray(Image.open(io.BytesIO(comfy.fetch(file))).convert("L")) > 127
            if mask.shape != (height, width):
                mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.NEAREST))
            if mask.any():
                kept.append((mask, str(match["word"]), float(match["score"])))
        return kept

    return ask


def named_masks(found: FrameMasks, ask: Callable[[list[str]], list[tuple[np.ndarray, str, float]]],
                words: list[str], depth: np.ndarray) -> FrameMasks:
    """`found` (the point pass's masks) with every match of `words` after them, each at its `inner_point`, its noun
    kept; one ask for all the nouns."""
    started = time.time()
    matches = ask(words)
    if not matches:
        found.words = []
        return found
    h, w = found.masks.shape[1:]
    masks = np.concatenate([found.masks.reshape(-1, h, w), np.array([m for m, _, _ in matches], bool)])
    points = np.concatenate([found.points.reshape(-1, 2),
                             np.array([inner_point(m, depth) for m, _, _ in matches], int).reshape(-1, 2)])
    names = [""] * len(found.masks) + [word for _, word, _ in matches]
    return FrameMasks(masks, points, found.prompts, round(found.seconds + time.time() - started, 1), found.key, names)


def upload_quality() -> int:
    """The JPEG quality a frame is sent to SAM at: 95, near enough the photo that the encoding adds nothing a mask
    follows; 94 under the placebo (`PLACEBO_JPEG`)."""
    return 94 if PLACEBO_JPEG else 95


def inputs_key(things: np.ndarray, words: list[str] | None = None) -> str:
    """What a frame's masks depend on besides the photo: the pixels prompted at, every number that steers the
    prompting, how the photo was encoded, and with `NAMED_PROMPTS` the nouns asked. A copied run whose shell or
    prompting changed has different ones, and its masks are asked again."""
    import hashlib

    steering = {"checkpoint": SAM_CHECKPOINT, "depth_share": DEPTH_SHARE, "close_px": CLOSE_PX,
                "min_region_px": MIN_REGION_PX, "batch": BATCH, "max_prompts": MAX_PROMPTS, "shape": things.shape}
    # The second pass enters the key only when on, so every key made before it stands.
    if PROMPT_INSIDE:
        from aomma.stages import instances as I

        steering["prompt_inside"] = {"smooth_deg": I.SMOOTH_DEG, "link_m": I.LINK_M}
    if WHOLE_CANDIDATES:
        from aomma.stages import instances as I

        steering["whole_candidates"] = {"contain_share": I.CONTAIN_SHARE}
    if NAMED_PROMPTS:
        steering["named"] = {"words": list(words or []), "threshold": WORD_THRESHOLD, "per_word": PER_WORD}
    # The encoding enters the key only when it is not 95, which every mask before it was asked at, so their keys stand.
    if upload_quality() != 95:
        steering["jpeg_quality"] = upload_quality()
    digest = hashlib.sha256(json.dumps(steering, sort_keys=True).encode())
    digest.update(np.packbits(things).tobytes())
    return digest.hexdigest()[:16]


def build(run_dir: Path, frames: list, off_points: np.ndarray, comfy, frames_dir: str = "frames",
          off_normals: np.ndarray | None = None, words: list[str] | None = None) -> dict:
    """Each given frame's masks, written to `<run>/<frames_dir>/<frame>/sam.npz`. A frame's masks already there are
    kept only when they were asked from the same thing pixels, prompting numbers and encoding (`inputs_key`): kept
    regardless, a copied run trying another shell or prompting number got its baseline's masks unchanged. With
    `PROMPT_INSIDE`, `off_normals` (the off-shell cells' normals) cut the cells into pieces. With `NAMED_PROMPTS`, `words`
    are the venue's nouns (`stages.names`). `comfy` is one light server's client, or a list of them proved equal
    (`backends.lightservers.proved_equal`), over which the frames are spread (`lightservers.spread_over`). Returns the totals (frames made and kept,
    masks, prompts, seconds), the names of the frames made, the server that made each, and the frames a failing
    server left to another."""
    piece = None
    if NAMED_PROMPTS and words is None:
        raise ValueError("NAMED_PROMPTS needs the venue's nouns")
    if PROMPT_INSIDE:
        if off_normals is None:
            raise ValueError("PROMPT_INSIDE needs the off-shell cells' normals")
        piece = pieces(off_points, off_normals)
    clients = comfy if isinstance(comfy, list) else [comfy]

    def one(frame, client) -> FrameMasks | None:
        """The frame's masks asked of `client` and written, or None where those already there are kept."""
        folder = run_dir / frames_dir / frame.name
        photo = Image.open(folder / "input.jpg")
        size = photo.size
        depth = frame.upsampled_depth(size)
        things = thing_pixels(off_points, frame, size, depth)
        key = inputs_key(things, words)
        if (folder / SAM_FILE).is_file() and FrameMasks.read(folder).key == key:
            return None
        buffer = io.BytesIO()
        photo.convert("RGB").save(buffer, format="JPEG", quality=upload_quality())
        name = client.upload_image(buffer.getvalue(), f"{run_dir.name}-{frame.name}.jpg")
        shown = piece_pixels(off_points, piece, frame, size, depth) if piece is not None else None
        choose = (lambda point, masks, t=things, d=depth: whole(point, masks, t, d)) if WHOLE_CANDIDATES else None
        found = prompt_frame(things, sam_asker(client, name, size, choose), shown)
        if NAMED_PROMPTS:
            found = named_masks(found, word_asker(client, name, size), words, depth)
        found.key = key
        found.write(folder)
        return found

    ordered = sorted(frames, key=lambda f: f.name)
    if len(clients) == 1:
        results = {f.name: one(f, clients[0]) for f in ordered}
        by, moved = {f.name: 0 for f in ordered}, []
    else:
        done, by, moved = lightservers.spread_over(ordered, len(clients), lambda f, k: one(f, clients[k]))
        results = {f.name: done[f.name] for f in ordered}
        by = {name: by[name] for name in results}
    made_names = [name for name, found in results.items() if found is not None]
    made = [results[name] for name in made_names]
    return {"made": len(made), "kept": len(results) - len(made), "masks": sum(len(f.masks) for f in made),
            "prompts": sum(f.prompts for f in made), "seconds": round(sum(f.seconds for f in made), 1),
            "frames_made": made_names, "servers": {name: clients[by[name]].url for name in made_names},
            "moved": [f"{name}: {clients[k].url} failed ({error})" for name, k, error in moved]}

