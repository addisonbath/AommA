"""The end-to-end score's per-view arithmetic.

This is the second of two independent implementations of ``specs/score.md``,
written from that text alone so the two can be checked against one another before
either is trusted. It holds the plain-numpy arithmetic for a single reference
view: reducing a twice-size render onto the grid, deciding where each reference
(lidar, laser, cloud) is valid, and turning a view's rendered, reference, valid
and seen arrays into the score's per-view values -- the capped error, coverage
and covered median, the same three over the pixels an input saw (the seen
variant) and over the pixels none did (the unseen variant). It also holds the
seen-by-an-input arithmetic: an input's LiDAR sampled at image points, and the
mask of a view's pixels at least one input saw. Two further pure entry points
glue a render to values: :func:`grid_camera` builds the camera model for a grid
view, and :func:`view_rows` turns a twice-size render into the per-view values.
The run-level entry point :func:`score_run` reads one run and its scan, renders
the run's scene at every reference view in one Blender call, and gives one row
per (reference view, reference). Under ``dense`` a run is one run per venue,
given its venue's input shots and the capture's keyframes as its inputs.

Everywhere here arrays are (rows, columns) in metres along the camera's axis;
``inf`` marks a pixel the run's scene has no surface at.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

# A surface half a metre off counts as wrong as a missing one, so a valid pixel's
# error is capped at this many metres before it is averaged.
CAP = 0.50

# A view with fewer valid pixels than this is not scored: it carries too little
# measurement to say anything about the view, and is reported as unscored.
MIN_VALID = 500

# The laser reference's grid cell is a block this many pixels square (the spec's
# 4x4); the block's valid values give the cell its depth.
LASER_BLOCK = 4

# A laser cell is valid only where at least this many of the block's pixels are
# valid -- half of the block's 16 -- so a cell assembled from a thin sliver of
# laser is not trusted.
LASER_MIN_VALID = 8


@dataclass
class ViewValues:
    """The per-view values of one reference view.

    ``scored`` says whether the whole-view values were scored, ``seen_scored``
    whether the seen variant was, and ``unseen_scored`` whether the unseen
    variant was. A value that is not scored is ``None``; with no seen mask given
    (no input was given) neither variant is scored.
    """

    scored: bool
    valid_pixels: int
    capped_cm: float | None
    coverage: float | None
    covered_median_cm: float | None
    seen_scored: bool
    seen_share: float | None
    capped_seen_cm: float | None
    coverage_seen: float | None
    covered_median_seen_cm: float | None
    unseen_scored: bool
    capped_unseen_cm: float | None
    coverage_unseen: float | None
    covered_median_unseen_cm: float | None


def reduce_2x2(render: np.ndarray) -> np.ndarray:
    """Reduce a depth render made at twice the grid's size down to the grid.

    Each 2x2 block becomes the median of its values, ignoring ``inf`` unless all
    four are ``inf`` (then the block is ``inf``). ``inf`` marks a pixel the scene
    has no surface at, so a block that does hold some surface should keep that
    surface rather than let the infinite samples drag the median.
    """
    render = np.asarray(render, dtype=float)
    h2, w2 = render.shape
    h, w = h2 // 2, w2 // 2
    # (h, w, 2, 2): the last two axes are one 2x2 block of the render.
    blocks = render.reshape(h, 2, w, 2).transpose(0, 2, 1, 3)
    # nanmedian drops the inf samples; a block that was all inf comes back as nan
    # here and is restored to inf below.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(np.isinf(blocks), np.nan, blocks), axis=(-2, -1))
    all_inf = np.all(np.isinf(blocks), axis=(-2, -1))
    return np.where(all_inf, np.inf, med)


def lidar_valid(depth: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Where the lidar reference is trusted.

    Valid where ARKit's confidence is 2 (sure) and the depth is finite and above
    zero; a not-sure confidence or a missing depth is not a measurement to score
    against.
    """
    return (confidence == 2) & np.isfinite(depth) & (depth > 0)


def laser_grid(highres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The laser reference on its grid, as ``(depth, valid)``.

    ``highres`` is the laser mesh projected into the frame (1920x1440), valid
    where above zero. Each grid cell is the median of its ``LASER_BLOCK`` x
    ``LASER_BLOCK`` block's valid values, and is valid only where at least
    ``LASER_MIN_VALID`` of the block's pixels are valid. A landscape
    ``(1440, 1920)`` gives ``(360, 480)``; a portrait ``(1920, 1440)`` gives
    ``(480, 360)``.

    The spec says a high-res pixel is valid where "above 0"; this reads that as
    finite and above 0, because an ``inf`` sample is not a measurement and would
    otherwise poison the block's median.
    """
    highres = np.asarray(highres, dtype=float)
    h, w = highres.shape
    hb, wb = h // LASER_BLOCK, w // LASER_BLOCK
    blocks = highres.reshape(hb, LASER_BLOCK, wb, LASER_BLOCK).transpose(0, 2, 1, 3)
    pixel_valid = np.isfinite(blocks) & (blocks > 0)
    n_valid = pixel_valid.sum(axis=(-2, -1))
    cell_valid = n_valid >= LASER_MIN_VALID
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = np.nanmedian(np.where(pixel_valid, blocks, np.nan), axis=(-2, -1))
    return depth, cell_valid


def cloud_valid(cloud: np.ndarray) -> np.ndarray:
    """Where the cloud reference is trusted.

    Valid where the depth is finite and above zero; a cell the projection left
    empty (not finite) or at or below zero is not a measurement to score against.
    """
    return np.isfinite(cloud) & (cloud > 0)


def _three_values(
    rendered: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> tuple[float, float, float | None]:
    """``(capped_cm, coverage, covered_median_cm)`` over the pixels in ``mask``.

    ``error[p] = min(|rendered[p] - reference[p]|, CAP)``, which is already
    ``CAP`` where ``rendered[p]`` is ``inf`` because the absolute difference is
    then ``inf``. Coverage is the share of ``mask`` where ``rendered`` is finite;
    the covered median is the uncapped median absolute error over that share, or
    ``None`` when no pixel of ``mask`` is covered.
    """
    diff = np.abs(rendered - reference)
    error = np.minimum(diff, CAP)
    capped_cm = float(error[mask].mean()) * 100.0
    covered = np.isfinite(rendered) & mask
    n_covered = int(covered.sum())
    coverage = n_covered / int(mask.sum())
    covered_median_cm = (
        None if n_covered == 0 else float(np.median(diff[covered])) * 100.0
    )
    return capped_cm, coverage, covered_median_cm


def view_values(
    rendered: np.ndarray,
    reference: np.ndarray,
    valid: np.ndarray,
    seen: np.ndarray | None = None,
) -> ViewValues:
    """The per-view values of one reference view.

    ``rendered``, ``reference`` and ``valid`` are on the view's grid and share
    its shape; ``rendered`` must already be reduced onto the grid (see
    :func:`reduce_2x2`). ``seen`` is the mask of pixels at least one of the
    frames the run was given saw, or ``None`` when no seen mask was given, in
    which case neither variant is scored.
    """
    rendered = np.asarray(rendered, dtype=float)
    reference = np.asarray(reference, dtype=float)
    valid = np.asarray(valid, dtype=bool)

    n_valid = int(valid.sum())
    if n_valid < MIN_VALID:
        return ViewValues(
            scored=False,
            valid_pixels=n_valid,
            capped_cm=None,
            coverage=None,
            covered_median_cm=None,
            seen_scored=False,
            seen_share=None,
            capped_seen_cm=None,
            coverage_seen=None,
            covered_median_seen_cm=None,
            unseen_scored=False,
            capped_unseen_cm=None,
            coverage_unseen=None,
            covered_median_unseen_cm=None,
        )

    capped_cm, coverage, covered_median_cm = _three_values(rendered, reference, valid)

    # seen_share is reported wherever the view is scored and an input was given,
    # the seen variant scored or not: under MIN_VALID seen pixels it says why the
    # seen variant is missing (0 = the input never looked this way, a sliver =
    # it glimpsed a corner), as specs/score.md says. The unseen variant is the
    # same three values over the pixels valid and not seen, scored where there
    # are at least MIN_VALID of them and only where an input was given at all --
    # with no seen mask neither variant is scored. Whether the seen variant
    # itself reached MIN_VALID does not decide the unseen variant's scoring:
    # the spec makes it depend on an input having been given, not on the seen
    # variant having been scored.
    seen_scored = False
    unseen_scored = False
    seen_share = capped_seen_cm = coverage_seen = covered_median_seen_cm = None
    capped_unseen_cm = coverage_unseen = covered_median_unseen_cm = None
    if seen is not None:
        seen = np.asarray(seen, dtype=bool)
        seen_valid = valid & seen
        n_seen = int(seen_valid.sum())
        seen_share = n_seen / n_valid
        seen_scored = n_seen >= MIN_VALID
        if seen_scored:
            capped_seen_cm, coverage_seen, covered_median_seen_cm = _three_values(
                rendered, reference, seen_valid
            )
        unseen_valid = valid & ~seen
        if int(unseen_valid.sum()) >= MIN_VALID:
            unseen_scored = True
            capped_unseen_cm, coverage_unseen, covered_median_unseen_cm = _three_values(
                rendered, reference, unseen_valid
            )

    return ViewValues(
        scored=True,
        valid_pixels=n_valid,
        capped_cm=capped_cm,
        coverage=coverage,
        covered_median_cm=covered_median_cm,
        seen_scored=seen_scored,
        seen_share=seen_share,
        capped_seen_cm=capped_seen_cm,
        coverage_seen=coverage_seen,
        covered_median_seen_cm=covered_median_seen_cm,
        unseen_scored=unseen_scored,
        capped_unseen_cm=capped_unseen_cm,
        coverage_unseen=coverage_unseen,
        covered_median_unseen_cm=covered_median_unseen_cm,
    )


# A point is seen by an input when the input's LiDAR there is within this many
# metres of the point's depth from the view; beyond it the two measurements
# disagree about where the surface is and the point does not count as seen.
SEEN_WITHIN = 0.05


@dataclass
class InputShot:
    """One frame the run was given as an input: an input shot, or under
    ``dense`` a keyframe of its venue's capture.

    ``camera_to_world`` poses the frame's image; ``depth_to_world`` poses the
    frame its LiDAR came from, which may differ slightly. ``k`` is the 3x3
    intrinsics in pixels of the image of size ``size`` (width, height).
    ``lidar`` is the depth map in metres and ``confidence`` its per-pixel
    confidence (0, 1 or 2, where 2 is sure); both are upright and share a
    smaller grid than the image.
    """

    camera_to_world: np.ndarray
    depth_to_world: np.ndarray
    k: np.ndarray
    size: tuple[int, int]
    lidar: np.ndarray
    confidence: np.ndarray


def scale_k(k: np.ndarray, from_size: tuple[int, int], to_size: tuple[int, int]) -> np.ndarray:
    """Intrinsics scaled from one image size to another.

    ``fx`` and ``cx`` scale with the width, ``fy`` and ``cy`` with the height,
    each by the ratio of the two sizes along that axis.

    Half-pixel treatment: the spec puts every pixel centre at a half-integer
    in both images, so the coordinate frame runs edge to edge and pure
    proportional scaling carries edges to edges and centres to centres with no
    extra +/-0.5 shift. (A shift would be needed only in a frame where pixel
    centres sat at integer coordinates, which this spec does not use.)
    """
    k = np.array(k, dtype=float)
    fw, fh = from_size
    tw, th = to_size
    k[0, 0] *= tw / fw
    k[0, 2] *= tw / fw
    k[1, 1] *= th / fh
    k[1, 2] *= th / fh
    return k


def lidar_at(shot: InputShot, pixels: np.ndarray) -> np.ndarray:
    """The input's LiDAR at image points, ``(N,)`` metres, NaN where none.

    ``pixels`` are (N, 2) points in the shot's image pixel coordinates. The
    image is scaled onto the LiDAR map -- pixel centres at half-integers in
    both -- so an image point (x, y) sits at LiDAR-map coordinates
    ``(x * cols / width, y * rows / height)``. The value there is the bilinear
    blend of the four nearest LiDAR pixel centres, and it exists only where all
    four are sure (confidence 2): the spec says "otherwise there is none", so
    a not-sure neighbour -- even one the blend would weight zero -- leaves the
    point with no LiDAR.

    The map measures at its pixel centres only, so a point beyond the
    outermost centres has no measurement there and is NaN. Within them, where
    the blend would reach past the last cell it clamps to that cell, so a
    point exactly at an edge centre still reads its own pixel; that is what
    lets a view whose LiDAR equals the reference see every valid pixel, edge
    ones included.
    """
    pixels = np.atleast_2d(np.asarray(pixels, dtype=float))
    lidar = np.asarray(shot.lidar, dtype=float)
    confidence = np.asarray(shot.confidence)
    rows, cols = lidar.shape
    img_w, img_h = shot.size

    # Image points onto the LiDAR map: the image edge to edge maps onto the
    # map edge to edge, both with centres at half-integers.
    u = pixels[:, 0] * cols / img_w
    v = pixels[:, 1] * rows / img_h

    # The measurable extent is between the outermost centres, half-integers.
    extent = (u >= 0.5) & (u <= cols - 0.5) & (v >= 0.5) & (v <= rows - 0.5)

    # A pixel centre j sits at coordinate j + 0.5, so the cell a coordinate
    # falls in starts at floor(u - 0.5); the blend then runs between the cell
    # and the next, weighted by how far past the centre it has passed.
    jx = np.floor(u - 0.5)
    jy = np.floor(v - 0.5)
    fx = u - jx - 0.5
    fy = v - jy - 0.5
    xc0 = np.clip(jx.astype(np.int64), 0, cols - 1)
    yc0 = np.clip(jy.astype(np.int64), 0, rows - 1)
    # Clamped to the outermost cell where the blend would reach past it.
    xc1 = np.clip(xc0 + 1, 0, cols - 1)
    yc1 = np.clip(yc0 + 1, 0, rows - 1)

    sure = extent.copy()
    for yy, xx in ((yc0, xc0), (yc0, xc1), (yc1, xc0), (yc1, xc1)):
        sure &= confidence[yy, xx] == 2

    blended = (
        lidar[yc0, xc0] * (1 - fx) * (1 - fy)
        + lidar[yc0, xc1] * fx * (1 - fy)
        + lidar[yc1, xc0] * (1 - fx) * fy
        + lidar[yc1, xc1] * fx * fy
    )

    out = np.full(pixels.shape[0], np.nan)
    out[sure] = blended[sure]
    return out


def seen_mask(
    reference: np.ndarray,
    valid: np.ndarray,
    k_grid: np.ndarray,
    camera_to_world: np.ndarray,
    inputs: list[InputShot],
) -> np.ndarray:
    """Where a view's valid pixels are seen by at least one frame the run was given.

    ``reference`` is the view's measured depth on its grid and ``k_grid`` its
    intrinsics already scaled to the grid (see :func:`scale_k`); the result
    shares the grid's shape and is True only where the pixel is valid.

    Each candidate pixel's centre is unprojected with ``k_grid`` at its
    reference depth, brought into the world with the view's
    ``camera_to_world``, and projected into each input through that input's
    ``depth_to_world`` -- not its ``camera_to_world``: the LiDAR depth map
    belongs to the frame it was measured in, and the two poses may differ
    slightly, so the LiDAR's pixels are only meaningful in the frame they came
    from. A point is seen when it lands in front of the input, inside the
    input's image, and the input's LiDAR there is within ``SEEN_WITHIN`` of
    the point's depth from the view.

    The camera looks down -z with y up while the image y runs down, so the
    vertical term carries a minus sign in both directions (unproject
    ``Y = -(v - cy)/fy * d``, project ``v = cy - fy * Y/depth``). That is the
    reading chosen here for the spec's intrinsics; the round trip is exact
    under it, and the other implementation's choice is compared against it.
    """
    reference = np.asarray(reference, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    rows, cols = reference.shape
    k = np.asarray(k_grid, dtype=float)

    # Pixel centres: x across, y down, the first centre at (0.5, 0.5).
    u, v = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)

    # Only pixels with a real reference depth give a point to test; a pixel
    # the reference does not measure (or measures at nothing above zero) has
    # no point and is not seen.
    candidate = valid & np.isfinite(reference) & (reference > 0)
    seen = np.zeros((rows, cols), dtype=bool)
    if not candidate.any() or not inputs:
        return seen

    cand_rows, cand_cols = np.nonzero(candidate)
    d = reference[cand_rows, cand_cols]
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]

    # Camera axes x right, y up, looking down -z: a point at depth d along
    # the axis sits at z = -d, with x and y from the pinhole model.
    x = (u[cand_rows, cand_cols] - cx) / fx * d
    y = -(v[cand_rows, cand_cols] - cy) / fy * d
    z = -d
    cam = np.stack([x, y, z, np.ones_like(z)], axis=-1)

    # Into the world with the view's pose.
    view = np.asarray(camera_to_world, dtype=float)
    world = cam[:, :3] @ view[:3, :3].T + view[:3, 3]

    for shot in inputs:
        into = np.asarray(shot.depth_to_world, dtype=float)
        local = (world - into[:3, 3]) @ into[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = -local[:, 2]
            ki = np.asarray(shot.k, dtype=float)
            u_in = ki[0, 0] * local[:, 0] / depth + ki[0, 2]
            v_in = ki[1, 2] - ki[1, 1] * local[:, 1] / depth
        img_w, img_h = shot.size
        # "In front of it and inside the image": positive depth, and the
        # projected centre within the image's half-integer-centred bounds.
        front = np.isfinite(depth) & (depth > 0)
        in_image = front & (u_in >= 0) & (u_in < img_w) & (v_in >= 0) & (v_in < img_h)
        if not in_image.any():
            continue
        vals = lidar_at(shot, np.stack([u_in, v_in], axis=-1)[in_image])
        near = np.isfinite(vals) & (np.abs(vals - depth[in_image]) <= SEEN_WITHIN)
        hits = np.nonzero(in_image)[0][near]
        seen[cand_rows[hits], cand_cols[hits]] = True
    return seen


class _View(Protocol):
    """The parts of a reference view's record that :func:`grid_camera` needs."""

    k: np.ndarray
    size: tuple[int, int]
    camera_to_world: np.ndarray


def grid_camera(
    name: str,
    view: _View,
    scan_to_run: np.ndarray,
    grid_size: tuple[int, int],
) -> dict:
    """The camera model for one grid view, at the render's resolution.

    ``view`` is the reference view's record: its intrinsics ``k`` in the image
    of size ``size`` (width, height) and its ``camera_to_world`` pose in scan
    space. The pose brought into run space composes ``scan_to_run`` in front
    of the view's pose -- ``scan_to_run @ view.camera_to_world``: the view is
    posed in the scan's frame and the scan sits in the run's frame by
    ``scan_to_run``, so the run transform applies to the view's pose, not the
    other way round.

    The intrinsics are scaled to the size the scene is rendered at -- twice the
    grid each way -- not to the grid itself, so the dict is self-consistent:
    ``width`` and ``height`` are the render's and ``fx`` to ``cy`` are pixels
    at that size. :func:`reduce_2x2` then halves the render back onto the
    grid, which is the size the grid intrinsics (the ``k_grid`` the other
    functions take) are in.

    ``grid_size`` is ``(width, height)``, the grid's shape in the same order
    as every other size in this module.
    """
    pose = np.asarray(scan_to_run, dtype=float) @ np.asarray(
        view.camera_to_world, dtype=float
    )
    width, height = 2 * grid_size[0], 2 * grid_size[1]
    k = scale_k(view.k, view.size, (width, height))
    return {
        "name": name,
        "camera_to_world": pose.tolist(),
        "width": width,
        "height": height,
        "fx": float(k[0, 0]),
        "fy": float(k[1, 1]),
        "cx": float(k[0, 2]),
        "cy": float(k[1, 2]),
    }


def view_rows(
    rendered: np.ndarray,
    reference: np.ndarray,
    valid: np.ndarray,
    k_grid: np.ndarray,
    camera_to_world: np.ndarray,
    inputs: list[InputShot],
) -> ViewValues:
    """The per-view values of one reference view, from its render.

    ``rendered`` is the scene depth at the view made at twice the grid's size
    each way; it is reduced onto the grid (:func:`reduce_2x2`) and scored with
    the reference, the validity mask and the seen mask (:func:`seen_mask` then
    :func:`view_values`) in one call. The shape is checked rather than
    assumed: a render at the wrong size means the caller's grid and render
    disagree, and a silently wrong reduce is worse than an error.
    """
    rendered = np.asarray(rendered, dtype=float)
    reference = np.asarray(reference, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    rows, cols = reference.shape
    if rendered.shape != (2 * rows, 2 * cols):
        raise ValueError(
            f"rendered has shape {rendered.shape}, not twice the grid "
            f"{(rows, cols)}: a render is made at twice the grid each way"
        )
    reduced = reduce_2x2(rendered)
    # No input shot, no seen variant at all (seen_share None too), as the first scorer does.
    seen = seen_mask(reference, valid, k_grid, camera_to_world, inputs) if inputs else None
    return view_values(reduced, reference, valid, seen)


# The columns a venue score can be built from. Each is a per-view figure of one
# reference; a venue's score is the mean of its scored views' column, and where a
# venue has no scored view it has no score and is reported as none rather than
# dropped (a venue that silently disappears from a comparison is the failure this
# module exists to avoid).
VENUE_COLUMNS = (
    "capped_cm",
    "coverage",
    "covered_median_cm",
    "capped_seen_cm",
    "coverage_seen",
    "covered_median_seen_cm",
    "capped_unseen_cm",
    "coverage_unseen",
    "covered_median_unseen_cm",
)

# The seen variant's columns, scored only where the view's seen pixels reach MIN_VALID (`seen_scored`).
SEEN_COLUMNS = ("capped_seen_cm", "coverage_seen", "covered_median_seen_cm")

# The unseen variant's columns, scored only where the view has at least MIN_VALID unseen pixels and an input
# was given (`unseen_scored`).
UNSEEN_COLUMNS = ("capped_unseen_cm", "coverage_unseen", "covered_median_unseen_cm")

# The number of bootstrap resamples. Ten thousand is enough that the percentiles
# stop moving with the seed at the precision this reports (a tenth of a centimetre)
# while staying a few hundred thousand numbers to draw; the resamples are over
# venues, so the cost is B x venues, not B x pixels. It is a sampling size, not a
# measurement knob: raising it narrows nothing real, it only removes seed noise.
B = 10000


def venue_scores(rows: list[dict], reference: str, value: str) -> dict[str, float | None]:
    """One score per venue: the mean of that venue's scored views' column.

    Every view counts once whatever its pixel count, so a large room and a small
    one weigh the same. Where a venue has several runs, its views are every
    (run, reference view) pair the caller passes in. A venue with no scored view
    has no score and is reported as ``None``, never dropped: it stays visible so a
    comparison over it cannot quietly get smaller.
    """
    if value not in VENUE_COLUMNS:
        raise ValueError(f"unknown value {value!r}; a venue score is built from one of {VENUE_COLUMNS}")

    per_venue: dict[str, list[float]] = {}
    seen_reference = False
    for row in rows:
        if row["reference"] != reference:
            continue
        seen_reference = True
        # The venue is recorded whether or not its view is scored, so a venue
        # whose every view is unscored comes back as None rather than not at all.
        values = per_venue.setdefault(row["venue"], [])
        # Each variant has its own "scored": a view whose whole view is scored can have too few seen or too few
        # unseen pixels (specs/score.md, Per view), and its venue score is then "over the views where it is
        # scored" (Per venue).
        # A scored view where the scene drew nothing has no covered median (specs/score.md, Per view: "null where
        # there are none"); the venue's median is "the median's mean over views" that have one.
        gate = ("seen_scored" if value in SEEN_COLUMNS
                else "unseen_scored" if value in UNSEEN_COLUMNS
                else "scored")
        if row[gate] and row[value] is not None:
            values.append(float(row[value]))

    if rows and not seen_reference:
        raise ValueError(f"none of the {len(rows)} rows carries the reference {reference!r}")

    return {venue: (sum(values) / len(values) if values else None) for venue, values in per_venue.items()}


@dataclass
class Comparison:
    """What two arms differ by, on the venues and views both have."""

    reference: str
    value: str
    venues: int
    """Venues that contributed a score in both arms; the mean is over these."""
    venues_without: list[str]
    """Venues with no score in either arm, named rather than dropped."""
    mean_difference: float | None
    low: float | None
    high: float | None
    mde: float | None
    one_sided: bool


def compare(
    before_rows: list[dict],
    after_rows: list[dict],
    reference: str,
    value: str,
    seed: int,
    one_sided: bool = False,
    resamples: int = B,
) -> Comparison:
    """Compare two arms on one reference and one value.

    The arms are compared only on the same venues, the same reference views and the
    same input selection; anything else is an error rather than a smaller
    comparison, because a comparison that silently loses a venue or a view is not
    the same measurement. The difference is per venue (``after - before``, so
    negative is better), the mean is over venues, and the interval is a percentile
    bootstrap over venues -- never over views or pixels, which are not independent.

    ``one_sided`` reports the 80th percentile of the resampled means as a single
    bound instead of the two-sided 2.5/97.5 interval; ``low`` is then ``None``.
    """
    if value not in VENUE_COLUMNS:
        raise ValueError(f"unknown value {value!r}; a venue score is built from one of {VENUE_COLUMNS}")

    before = _by_key(before_rows, reference)
    after = _by_key(after_rows, reference)

    only_before = sorted({venue for venue, _, _ in before} - {venue for venue, _, _ in after})
    only_after = sorted({venue for venue, _, _ in after} - {venue for venue, _, _ in before})
    if only_before or only_after:
        raise ValueError(
            "the two arms are not the same venues: "
            f"in the before arm only {only_before or 'none'}, in the after arm only {only_after or 'none'} "
            f"(reference {reference!r})"
        )

    missing_before = sorted(set(before) - set(after))
    missing_after = sorted(set(after) - set(before))
    if missing_before or missing_after:
        raise ValueError(
            "the two arms are not the same reference views: "
            f"in the before arm only {missing_before or 'none'}, in the after arm only {missing_after or 'none'} "
            f"(reference {reference!r})"
        )

    scored_differently = sorted(
        key for key in set(before) & set(after) if bool(before[key]["scored"]) != bool(after[key]["scored"])
    )
    if scored_differently:
        raise ValueError(
            "the two arms do not score the same views: "
            f"{scored_differently} are scored in one arm and not the other (reference {reference!r})"
        )

    before_scores = venue_scores(list(before.values()), reference, value)
    after_scores = venue_scores(list(after.values()), reference, value)
    venues_without = sorted(venue for venue, score in before_scores.items() if score is None)
    scored = sorted(venue for venue, score in before_scores.items() if score is not None)

    if not scored:
        return Comparison(
            reference=reference,
            value=value,
            venues=0,
            venues_without=venues_without,
            mean_difference=None,
            low=None,
            high=None,
            mde=None,
            one_sided=one_sided,
        )

    differences = np.array([after_scores[venue] - before_scores[venue] for venue in scored])
    rng = np.random.default_rng(seed)
    # Resampling the venues, not the views: views of one room share walls, dropout
    # and tracking error, so they are not independent draws. With a single venue
    # the bootstrap is degenerate and the interval collapses onto that venue's
    # difference, which is the honest report of one venue's evidence.
    draws = differences[rng.integers(0, len(differences), size=(resamples, len(differences)))].mean(axis=1)

    if one_sided:
        # The spec's one-sided level is 80%, not 95%: a val comparison asks only
        # whether the change is better than nothing, at a looser bound.
        low, high = None, float(np.percentile(draws, 80.0))
    else:
        low = float(np.percentile(draws, 2.5))
        high = float(np.percentile(draws, 97.5))

    return Comparison(
        reference=reference,
        value=value,
        venues=len(scored),
        venues_without=venues_without,
        mean_difference=float(differences.mean()),
        low=low,
        high=high,
        # The size of a true difference this spread of venues would put outside a
        # two-sided 95% interval eight times in ten: 2.80 is the 97.5th percentile
        # of a normal plus its 80th (1.96 + 0.84), the pair that gives 80% power at
        # a 5% level. Meaningful on a noise pair, where it says what dev can detect.
        mde=float(2.80 * draws.std(ddof=1)),
        one_sided=one_sided,
    )


def _by_key(rows: list[dict], reference: str) -> dict[tuple[str, str, str], dict]:
    """Index one arm's rows by (venue, input, view), keeping only the reference asked for.

    Rows that carry no such reference are an error rather than an empty arm: an
    empty comparison would read as a measurement of nothing.

    A view that appears twice in one arm is an error too: the caller has merged two
    rows for the same view, and averaging them would hide it.
    """
    keyed: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        if row["reference"] != reference:
            continue
        key = (row["venue"], row["input"], row["view"])
        if key in keyed:
            raise ValueError(f"the view {key} appears twice in one arm")
        keyed[key] = row
    if rows and not keyed:
        raise ValueError(f"none of the {len(rows)} rows carries the reference {reference!r}")
    return keyed


def _reference_for(
    view: _View, name: str, scan
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The ``(reference, valid)`` arrays of one ``(view, reference)`` pair.

    ``(None, None)`` says the view does not have that reference -- a filtered
    view at a venue not served a cloud, or a frame with no laser projection --
    and its row is reported unscored with the reason. ``lidar`` and
    ``filtered-lidar`` are the frame's own LiDAR map and its validity; ``laser``
    is the laser mesh projected into the frame, on its grid; ``filtered-cloud``
    is the venue's registered cloud projected into the view. ``scan`` is the
    run's capture; it is not imported here because the arithmetic below stays
    importable on its own, and the run entry point is what pulls it in.
    """
    if name in ("lidar", "filtered-lidar"):
        depth, confidence = scan.depth(view)
        return depth, lidar_valid(depth, confidence)
    if name == "laser":
        highres = scan.laser_depth(view)
        if highres is None:
            return None, None
        return laser_grid(highres)
    if name == "filtered-cloud":
        # The cloud is an ARKitScenes dataset feature: only a recording carries
        # a video id, and the cloud module is imported only where a filtered
        # view asks for it.
        video_id = getattr(scan, "video_id", None)
        if video_id is None:
            return None, None
        from aomma.data.arkitscenes import cloud_depth

        cloud = cloud_depth(video_id, view.name)
        if cloud is None:
            return None, None
        return cloud, cloud_valid(cloud)
    raise ValueError(f"unknown reference {name!r}")


def score_run(run_dir: Path, work: Path, scene: str = "boxes.usda") -> list[dict]:
    """One row per ``(reference view, reference)`` for a whole run.

    ``run_dir`` is a run folder with its ``run.json`` and the run's scene (``scene``
    inside it); ``work`` is a scratch folder the renders go into. Every reference
    view the scan holds is rendered in the run's scene -- every camera in one
    Blender call, which starts slowly -- and each render is scored against each
    of the view's references: ``lidar`` and ``laser`` for a ``reference`` view
    (laser on ARKitScenes only), ``filtered-lidar`` and ``filtered-cloud`` for a
    ``filtered`` view, never the headline references. A reference the view is
    owed but does not have -- a filtered view at a venue not served a cloud --
    still gets its row, unscored with the reason in ``note``; a comparison over
    the rows can then never quietly lose a view.

    Every call renders afresh into ``work``: nothing already there is trusted to
    match the scene on disk, and a stale depth is worse than a slow Blender
    start.
    """
    from aomma.data import keyframes
    from aomma.data.capture import SEEN_AS_DENSE, _manifest
    from aomma.data.views import run_scan, run_to_scan
    from aomma.render.blender import render_depth_views

    work.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(run_dir)
    scan, shot = run_scan(run_dir)
    source = "arkitscenes" if manifest.get("dataset") == "arkitscenes" else "ours"
    venue = Path(manifest["scan"]).name
    # The scan sits in the run's world by a rigid transform, so every render
    # camera is posed by putting that transform in front of the view's scan-space
    # pose (grid_camera does the composition itself).
    scan_to_run = np.linalg.inv(run_to_scan(run_dir, shot))

    # What the run was given, and so what the seen variant counts (specs/score.md,
    # "What it measures"): its one input shot under the single-shot conditions;
    # under dense, one run per venue given its venue's input shots and the capture's
    # keyframes. Each frame's LiDAR is sampled at image points in scan space, like
    # every other pose and intrinsics here (the seen arithmetic never touches the
    # run frame).
    if manifest.get("condition") in SEEN_AS_DENSE:
        given = [s for s in scan.shots if s.role == "input"] + keyframes.given(scan)
    else:
        given = [shot]
    inputs = []
    for frame in given:
        lidar, confidence = scan.depth(frame)
        inputs.append(
            InputShot(
                camera_to_world=frame.camera_to_world,
                depth_to_world=frame.depth_to_world,
                k=frame.k,
                size=frame.size,
                lidar=lidar,
                confidence=confidence,
            )
        )

    # One job per (view, reference), in plan order. Each job is
    # (view, reference name, reference array or None, valid array or None,
    # grid's (width, height) or None, render file name or None); the rows are
    # built from the jobs after the one render call, in this same order.
    jobs: list[tuple] = []
    cameras: list[dict] = []
    for view in scan.shots:
        if view.role == "reference":
            names = ["lidar"] + (["laser"] if source == "arkitscenes" else [])
        elif view.role == "filtered":
            names = ["filtered-lidar", "filtered-cloud"]
        else:
            continue
        for name in names:
            ref, valid = _reference_for(view, name, scan)
            if ref is None:
                jobs.append((view, name, None, None, None, None))
                continue
            grid = (ref.shape[1], ref.shape[0])
            # The render file name carries the run's, because two runs of one
            # scan share its view names and a shared work folder would otherwise
            # let one run's renders silently overwrite the other's.
            cam_name = f"{run_dir.name}-{view.name}-{name}"
            cameras.append(grid_camera(cam_name, view, scan_to_run, grid))
            jobs.append((view, name, ref, valid, grid, cam_name))

    if cameras:
        views_json = work / "score2-cameras.json"
        views_json.write_text(json.dumps(cameras))
        render_depth_views(run_dir / scene, views_json, work, cameras[-1]["name"])

    rows: list[dict] = []
    for view, name, ref, valid, grid, cam_name in jobs:
        if ref is None:
            # The view is owed this reference and the venue has none (a
            # filtered view at a venue not served a cloud, or a frame with no
            # laser projection), so the row is unscored and says why: the
            # comparison over the rows can then never quietly lose a view.
            note = f"no {name} reference at this venue"
            values = ViewValues(
                scored=False,
                valid_pixels=0,
                capped_cm=None,
                coverage=None,
                covered_median_cm=None,
                seen_scored=False,
                seen_share=None,
                capped_seen_cm=None,
                coverage_seen=None,
                covered_median_seen_cm=None,
                unseen_scored=False,
                capped_unseen_cm=None,
                coverage_unseen=None,
                covered_median_unseen_cm=None,
            )
        else:
            note = None
            rendered = np.load(work / f"{cam_name}.npy")
            k_grid = scale_k(view.k, view.size, grid)
            values = view_rows(rendered, ref, valid, k_grid, view.camera_to_world, inputs)
            if not values.scored:
                note = (
                    f"only {values.valid_pixels} valid pixels, under the "
                    f"{MIN_VALID} minimum"
                )
        rows.append(
            {
                "run": run_dir.name,
                "capture": scan.name,
                "venue": venue,
                # A dense run was given its venue's frames, not one shot: no input names its row.
                "input": shot.name if shot is not None else None,
                "source": source,
                "condition": manifest.get("condition"),
                "view": view.name,
                "reference": name,
                "note": note,
                **asdict(values),
            }
        )
    return rows


# The values every comparison reports, each reference apart: the whole view and the seen variant (specs/score.md,
# Comparing two arms: "each reference ... and each variant (whole, seen) apart").
COMPARED = ("capped_cm", "capped_seen_cm")


def _commit() -> str | None:
    """The commit of the code that is running (asked where this file lives, not in the working directory, which can
    be another checkout), for the record every score carries; None outside a git checkout."""
    import subprocess

    found = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return found.stdout.strip() or None


def read_rows(folder: Path) -> list[dict]:
    """A score folder's rows, as `score_runs` wrote them."""
    with open(Path(folder) / "views.jsonl") as rows:
        return [json.loads(line) for line in rows if line.strip()]


def score_runs(runs: list[Path], into: Path, scene: str = "boxes.usda") -> dict:
    """Score every run and write the folder a comparison reads: `views.jsonl` (every run's rows, one a line),
    `venues.json` (each reference's and value's score per venue) and `score.json` (what "Reported with every score"
    asks that the rows can give). A run that fails is reported with its reason, and the rest are still scored: one
    broken build must not hide the others, and naming it keeps it from vanishing from the count."""
    into = Path(into)
    into.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    failed: list[dict] = []
    for run in map(Path, runs):
        try:
            rows.extend(score_run(run, into / "work" / run.name, scene))
        except (Exception, SystemExit) as error:  # noqa: BLE001 - reported per run below
            failed.append({"run": str(run), "why": repr(error)})
    with open(into / "views.jsonl", "w") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)

    references = sorted({row["reference"] for row in rows})
    venues = {reference: {value: venue_scores(rows, reference, value) for value in VENUE_COLUMNS}
              for reference in references}
    (into / "venues.json").write_text(json.dumps(venues, indent=1) + "\n")

    per_reference = {}
    for reference in references:
        mine = [row for row in rows if row["reference"] == reference]
        whole = venues[reference]["capped_cm"]
        seen = venues[reference]["capped_seen_cm"]
        per_reference[reference] = {
            "views_scored": sum(bool(row["scored"]) for row in mine),
            "views_not_scored": sum(not row["scored"] for row in mine),
            "views_seen_scored": sum(bool(row["seen_scored"]) for row in mine),
            "venues_scored": sorted(v for v, score in whole.items() if score is not None),
            "venues_not_scored": sorted(v for v, score in whole.items() if score is None),
            "venues_seen_not_scored": sorted(v for v, score in seen.items() if score is None),
            "why_not_scored": sorted({row["note"] for row in mine if row["note"]}),
        }
    summary = {
        "commit": _commit(),
        "scene": scene,
        "runs": [str(run) for run in runs],
        "runs_failed": failed,
        "references": per_reference,
        # The frames ARKitScenes' high-resolution set left out are counted by arkitscenes.frame_inventory from each
        # video's folder, which the rows do not carry: named here so their absence is never silent.
        "frames_left_out": "not reported by score2; see arkitscenes.frame_inventory per venue",
    }
    (into / "score.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def compare_folders(before: Path, after: Path, seed: int, one_sided: bool = False) -> list[Comparison]:
    """Compare two score folders on every reference both hold, the whole view and the seen variant apart, and write
    the results to `after / "compare2.json"`. A comparison `compare` refuses (arms not paired) stops it: a smaller
    comparison is not the same measurement."""
    before_rows, after_rows = read_rows(before), read_rows(after)
    references = sorted({r["reference"] for r in before_rows} & {r["reference"] for r in after_rows})
    found = [compare(before_rows, after_rows, reference, value, seed, one_sided)
             for reference in references for value in COMPARED]
    record = {"before": str(before), "after": str(after), "seed": seed, "one_sided": one_sided,
              "commit": _commit(), "comparisons": [asdict(c) for c in found]}
    (Path(after) / "compare2.json").write_text(json.dumps(record, indent=1) + "\n")
    return found


def _cm(value: float | None) -> str:
    return "none" if value is None else f"{value:+.2f}"


def describe_scores(summary: dict) -> str:
    """A score folder in a few lines: per reference, views and venues scored and not."""
    lines = [f"{len(summary['runs'])} runs, {len(summary['runs_failed'])} failed (commit {summary['commit']})"]
    lines += [f"  failed: {f['run']}: {f['why']}" for f in summary["runs_failed"]]
    for reference, counts in summary["references"].items():
        lines.append(f"{reference}: {counts['views_scored']} views scored, {counts['views_not_scored']} not "
                     f"({counts['views_seen_scored']} with the seen variant); {len(counts['venues_scored'])} venues "
                     f"scored, {len(counts['venues_not_scored'])} not, {len(counts['venues_seen_not_scored'])} "
                     f"without a seen score")
        lines += [f"  not scored: {why}" for why in counts["why_not_scored"]]
    return "\n".join(lines)


def describe_comparisons(found: list[Comparison]) -> str:
    """Each comparison on a line: after minus before (negative is better), its interval, MDE and venues."""
    lines = []
    for c in found:
        interval = f"[{_cm(c.low)}, {_cm(c.high)}]" if not c.one_sided else f"80% bound {_cm(c.high)}"
        lines.append(f"{c.reference}.{c.value}: {_cm(c.mean_difference)} cm {interval}, MDE "
                     f"{'none' if c.mde is None else f'{c.mde:.2f}'} cm, {c.venues} venues"
                     + (f" ({len(c.venues_without)} without a score)" if c.venues_without else ""))
    return "\n".join(lines)
