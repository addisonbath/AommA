"""The given frames' depth fused into one cloud: what every later stage of a per-venue run builds from.

One photo sees about 3% of what the references show; the 3 inputs and 20 drawn keyframes together about 37%, and
from them the floor is found within 5 cm in 16 of 18 dev venues, against 2 of 54 single-photo runs
(`lab/20261209-multiview-shell/report.md`). So a per-venue run first puts every frame's sure LiDAR into its own
world (+z up, metres) and merges it into small cells, each keeping how many points fell in it and which way its
surface faces. The cells are the run's record of what was measured: nothing is built where none lies.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aomma.data.capture import LIDAR_SURE, VENUE_RUN_TO_SCAN

# Points merge in cells this size. The LiDAR scatters 1-1.5 cm on a flat surface, so a 2 cm cell holds one surface's
# points without blurring two that are 4 cm apart.
VOXEL_M = 0.02
# Where the cells are written in the run, beside the summary (`Fused.summary`).
POINTS_FILE, NORMALS_FILE, COUNTS_FILE, SUMMARY_FILE = ("fused_points.npy", "fused_normals.npy", "fused_counts.npy",
                                                        "fused.json")


@dataclass
class Fused:
    """Cells of fused depth: each cell's mean point (N, 3), unit normal facing the cameras that saw it (N, 3), and
    how many points fell in it (N,)."""

    points: np.ndarray
    normals: np.ndarray
    counts: np.ndarray


def frame_points(depth: np.ndarray, valid: np.ndarray, k: np.ndarray, size: tuple[int, int],
                 camera_to_world: np.ndarray, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """A depth map's valid points in the world of `camera_to_world` (camera x right, y up, looking down -z), each at
    its pixel's centre, and normals from the neighbouring points turned toward the camera. `k` is the image's
    intrinsics at `size` (width, height), scaled here to the map; `every` keeps one pixel in that many each way."""
    rows, cols = depth.shape
    k = k.astype(float).copy()
    k[0] *= cols / size[0]
    k[1] *= rows / size[1]
    vv, uu = np.mgrid[0:rows, 0:cols]
    d = np.where(valid, depth.astype(float), np.nan)
    camera = np.stack([(uu + 0.5 - k[0, 2]) / k[0, 0] * d, -(vv + 0.5 - k[1, 2]) / k[1, 1] * d, -d], -1)
    world = camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    normal = np.cross(np.gradient(world, axis=1), np.gradient(world, axis=0))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
    normal *= np.sign(((camera_to_world[:3, 3] - world) * normal).sum(-1, keepdims=True))
    keep = valid & np.isfinite(normal).all(-1)
    if every > 1:
        sub = np.zeros_like(keep)
        sub[::every, ::every] = True
        keep &= sub
    return world[keep], normal[keep]


def fuse(parts: list[tuple[np.ndarray, np.ndarray]], voxel_m: float = VOXEL_M) -> Fused:
    """Points and normals from several frames merged in `voxel_m` cells: the cells' mean points, summed normals made
    unit, and counts. Cells come out in the order of their grid keys, so the same points give the same cells."""
    points = np.concatenate([p for p, _ in parts])
    normals = np.concatenate([n for _, n in parts])
    if not len(points):
        raise ValueError("no points to fuse: no frame had sure depth")
    keys = np.floor(points / voxel_m).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean = np.stack([np.bincount(inverse, points[:, i]) for i in range(3)], 1) / counts[:, None]
    summed = np.stack([np.bincount(inverse, normals[:, i]) for i in range(3)], 1)
    summed /= np.linalg.norm(summed, axis=1, keepdims=True) + 1e-12
    return Fused(mean, summed, counts)


def fuse_frames(frames: list) -> Fused:
    """The given frames (`capture.GivenFrame`) fused in the per-venue run's world: each frame's sure LiDAR, its pose
    turned from the scan's +y up to the run's +z up."""
    scan_to_run = np.linalg.inv(VENUE_RUN_TO_SCAN)
    parts = []
    for frame in frames:
        i = frame.intrinsics
        k = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
        valid = (frame.conf >= LIDAR_SURE) & np.isfinite(frame.depth) & (frame.depth > 0)
        parts.append(frame_points(frame.depth, valid, k, (i["width"], i["height"]), scan_to_run @ frame.camera_to_world))
    return fuse(parts)


def write(fused: Fused, run_dir: Path, frames: list) -> dict:
    """The cells to the run folder (float32 points and normals, int32 counts) and a summary of what made them."""
    import json

    np.save(run_dir / POINTS_FILE, fused.points.astype(np.float32))
    np.save(run_dir / NORMALS_FILE, fused.normals.astype(np.float32))
    np.save(run_dir / COUNTS_FILE, fused.counts.astype(np.int32))
    summary = {"frame": "run (+z up, metres)", "voxel_m": VOXEL_M, "cells": int(len(fused.counts)),
               "points": int(fused.counts.sum()), "confidence": LIDAR_SURE,
               "frames": [{"name": f.name, "kind": f.kind} for f in frames]}
    (run_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def read(run_dir: Path) -> Fused:
    """The cells a run's fusion wrote, as float64."""
    return Fused(np.load(run_dir / POINTS_FILE).astype(float), np.load(run_dir / NORMALS_FILE).astype(float),
                 np.load(run_dir / COUNTS_FILE).astype(np.int64))
