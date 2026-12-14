"""Each instance's best views, chosen from the geometry, and the picture a model is shown to name it.

An instance is asked about once, however many frames saw it, so the views it is shown on
decide what the model can tell. They are chosen from what was measured, not from the photos' looks:

- **Seen, not hidden:** an instance's cell counts as seen in a frame when it projects into the frame and the frame's
  own sure LiDAR there lies within `SEEN_M` of it; a cell farther behind is hidden by what the frame measured in front
  of it. A view's worth is how many of the instance's cells it sees: more when the thing is large in the frame, less
  when it is hidden or cut off by the frame's edge.
- **From another side:** after the best, each further view must look at the instance's centre from at least
  `APART_DEG` away from every view already chosen, so a second view adds a side the first did not show. Where no frame
  does, the instance is shown on fewer views: keyframes are drawn a fraction of a second apart, so the next best is
  often a near copy of the best (on a train kitchen, most second views were the next keyframe), which adds nothing
  and halves each crop's share of the picture.

The picture: each chosen view cropped around the instance with room around it (`MARGIN`), the instance outlined, the
crops side by side in one image. The outline is the frame's own segments that were lifted onto the instance
(`stages.instances`) where it has any, else its seen cells drawn into the frame, each as large as it projects.

Frames are the run's +z-up world (`data.capture.VENUE_RUN_TO_SCAN`), metres; camera axes x right, y up, looking down -z.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from aomma.data.capture import VENUE_RUN_TO_SCAN
from aomma.stages.fuse import VOXEL_M

# A cell is seen in a frame when the frame's LiDAR lies within this of it: two 2 cm cells and the LiDAR's centimetre
# or so of noise. The same limit drew the instances' frame links in step 3's first look.
SEEN_M = 0.05
# Views shown per instance: two sides of a thing tell most things apart, and each more view halves every crop's size
# in one picture of fixed width.
VIEWS = 2
# A further view must look at the instance from this far round from the views already chosen.
APART_DEG = 30.0
# A view sees at least this many of the instance's cells, or it is not shown: fewer is a sliver at the frame's edge.
MIN_SEEN_CELLS = 20
# Each crop holds the instance's outline and this share of its size again on every side: enough of what is around it
# to tell a cabinet's door from a fridge's.
MARGIN = 0.5
# Each crop is scaled to this height in the picture; the picture is the crops side by side.
CROP_PX = 512
# The outline's width in pixels at the crop's scale, and its colour: a saturated magenta, rare in rooms.
OUTLINE_PX = 4
OUTLINE_RGB = (255, 0, 200)


@dataclass
class View:
    """One frame's view of an instance: how many of its cells the frame sees, and from which direction (unit vector
    from the camera to the instance's centre, run's world)."""

    frame: str
    seen: int
    direction: tuple[float, float, float]


def project(points: np.ndarray, frame, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Run-world `points` in `frame` (`capture.GivenFrame`) as pixel positions at `size` (width, height; pixel
    centres at +0.5) and their depth along the view; depth <= 0 is behind the camera."""
    scan = points @ VENUE_RUN_TO_SCAN[:3, :3].T + VENUE_RUN_TO_SCAN[:3, 3]
    world_to_camera = np.linalg.inv(frame.camera_to_world)
    camera = scan @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = -camera[:, 2]
    i = frame.intrinsics
    sx, sy = size[0] / i["width"], size[1] / i["height"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (i["fx"] * camera[:, 0] / depth + i["cx"]) * sx
        v = (-i["fy"] * camera[:, 1] / depth + i["cy"]) * sy
    return np.c_[u, v], depth


def seen_in(points: np.ndarray, frame, size: tuple[int, int], lidar: np.ndarray) -> np.ndarray:
    """Which `points` `frame` sees: in front of it, inside the image, and within `SEEN_M` of its LiDAR (`lidar`, the
    frame's sure depth at `size`; NaN where unsure)."""
    pixels, depth = project(points, frame, size)
    u, v = np.floor(pixels[:, 0]), np.floor(pixels[:, 1])
    inside = (depth > 0) & (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])
    seen = np.zeros(len(points), bool)
    ui, vi = u[inside].astype(int), v[inside].astype(int)
    with np.errstate(invalid="ignore"):
        seen[inside] = np.abs(lidar[vi, ui] - depth[inside]) < SEEN_M  # NaN is never near
    return seen


def _centre_of(frame) -> np.ndarray:
    """The camera's position in the run's world."""
    run_from_scan = np.linalg.inv(VENUE_RUN_TO_SCAN)
    return (run_from_scan @ frame.camera_to_world)[:3, 3]


def views_of(cells: np.ndarray, frames: list, size_of: dict, lidar_of: dict) -> list[View]:
    """Every frame's view of an instance's `cells` that sees at least `MIN_SEEN_CELLS`, best first; `size_of` and
    `lidar_of` give each frame's segmenting size and its LiDAR at that size, by name."""
    centre = cells.mean(0)
    found = []
    for frame in frames:
        seen = int(seen_in(cells, frame, size_of[frame.name], lidar_of[frame.name]).sum())
        if seen >= MIN_SEEN_CELLS:
            ray = centre - _centre_of(frame)
            found.append(View(frame.name, seen, tuple(float(x) for x in ray / np.linalg.norm(ray))))
    return sorted(found, key=lambda v: (-v.seen, v.frame))


def choose(views: list[View], count: int = VIEWS) -> list[View]:
    """The best view, then each next best that looks from `APART_DEG` away from all chosen, up to `count`. `views`
    best first, as `views_of` gives them."""
    chosen: list[View] = []
    limit = np.cos(np.radians(APART_DEG))
    for view in views:
        if len(chosen) == count:
            break
        if all(np.dot(view.direction, c.direction) <= limit for c in chosen):
            chosen.append(view)
    return chosen


def outline_mask(segments: np.ndarray, ids: list[int], cells: np.ndarray, frame, lidar: np.ndarray) -> np.ndarray:
    """The instance's region in a frame at its segmenting size: its lifted segments' pixels where it has any, else its
    seen cells, each drawn as the square it covers in the frame (a 2 cm cell a metre away spans several pixels, so
    single pixels leave gaps), with the holes between them filled."""
    if ids:
        return np.isin(segments, ids)
    size = segments.shape[1], segments.shape[0]
    seen = seen_in(cells, frame, size, lidar)
    pixels, depth = project(cells[seen], frame, size)
    focal = frame.intrinsics["fx"] * size[0] / frame.intrinsics["width"]
    half = np.ceil(VOXEL_M * focal / depth / 2).astype(int)
    mask = np.zeros(segments.shape, bool)
    for (u, v), h in zip(pixels.astype(int), half):
        mask[max(0, v - h):v + h + 1, max(0, u - h):u + h + 1] = True
    return ndimage.binary_fill_holes(mask)


def crop(photo: Image.Image, mask: np.ndarray) -> Image.Image:
    """The photo around the mask with `MARGIN` of room on every side, the mask's edge drawn on it, scaled to
    `CROP_PX` high."""
    rows, cols = np.nonzero(mask)
    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    dy, dx = (bottom - top) * MARGIN, (right - left) * MARGIN
    box = (max(0, int(left - dx)), max(0, int(top - dy)), min(mask.shape[1], int(right + dx)),
           min(mask.shape[0], int(bottom + dy)))
    scale = CROP_PX / (box[3] - box[1])
    edge = mask & ~ndimage.binary_erosion(mask, iterations=max(1, round(OUTLINE_PX / scale)))
    pixels = np.asarray(photo.convert("RGB")).copy()
    pixels[edge] = OUTLINE_RGB
    out = Image.fromarray(pixels).crop(box)
    return out.resize((max(1, round(out.width * scale)), CROP_PX))


def picture(crops: list[Image.Image]) -> bytes:
    """The crops side by side, a thin white gap between them, as a JPEG."""
    gap = 8
    width = sum(c.width for c in crops) + gap * (len(crops) - 1)
    sheet = Image.new("RGB", (width, CROP_PX), (255, 255, 255))
    x = 0
    for c in crops:
        sheet.paste(c, (x, 0))
        x += c.width + gap
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=90)
    return out.getvalue()
