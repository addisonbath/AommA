"""The venue built: how much of the whole venue a per-venue run's twin stands on, beside how much its frames allowed.

The depth score judges the twin at its references, so it says how right the twin is where it is seen, not how much
of the venue it covers. A run given 3 inputs and 20 keyframes covered a median 33% of ARKit's mesh of the whole walk,
and every photo frame would have covered 63% (lab/20261218-venue-coverage/report.md): a twin can score well and still
be a few corners. So beside the score, every run's venue is measured whole:

- `venue`: ARKit's mesh of the walk (`Capture.surface`), sampled by area: the venue as the walk saw it, beyond the
  photos where its LiDAR reached.
- `allowed`: the share of it within reach (`REACH_M`) of the run's fused cells, what its frames measured: no twin built
  only from measurements can stand on more.
- `built`: the share within reach of the twin's surfaces (`twin.usda`: the shell's cells and the boxes), sampled every
  `SPACING_M`.
- `built_of_allowed`: of the allowed share, how much the twin built.

Reported, not judged: whether it joins acceptance is the user's to decide. A scorer, so it reads the whole capture.
Frames: the mesh is in the scan's world (+y up) and is turned into the run's (+z up, `capture.Y_UP_TO_Z_UP`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aomma.data.capture import Y_UP_TO_Z_UP

# A surface counts as reached when within the score's own reach of a seen point (`endtoend.SEEN_WITHIN_M`).
REACH_M = 0.05
# The venue's mesh is sampled at this many points (seeded): the shares then move by about 0.1 points between seeds.
SAMPLES = 150_000
SEED = 0
# The twin's surfaces are sampled this far apart, well inside the reach, so a venue point on the twin is always found.
SPACING_M = 0.02


def surface_samples(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int = SEED) -> tuple[np.ndarray, float]:
    """`count` points spread over a triangle mesh by area (seeded), and the mesh's area (m^2)."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(faces), count, p=area / area.sum())
    root, other = np.sqrt(rng.random(count)), rng.random(count)
    points = ((1 - root)[:, None] * a[chosen] + (root * (1 - other))[:, None] * b[chosen]
              + (root * other)[:, None] * c[chosen])
    return points, float(area.sum())


def twin_points(usd_path: Path, spacing: float = SPACING_M) -> np.ndarray:
    """Points over every mesh in a twin's USD, in its world: each triangle (polygons split as fans) sampled at about
    one point per `spacing` squared, and at least its centre."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    parts = []
    rng = np.random.default_rng(SEED)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        # USD matrices act on row vectors.
        to_world = np.array(cache.GetLocalToWorldTransform(prim))
        vertices = np.array(mesh.GetPointsAttr().Get(), float) @ to_world[:3, :3] + to_world[3, :3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        triangles = []
        start = 0
        for n in counts:
            face = indices[start:start + n]
            triangles += [(face[0], face[k], face[k + 1]) for k in range(1, n - 1)]
            start += n
        if not triangles:
            continue
        t = np.array(triangles)
        a, b, c = vertices[t[:, 0]], vertices[t[:, 1]], vertices[t[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        each = np.maximum(1, np.ceil(area / spacing**2)).astype(int)
        which = np.repeat(np.arange(len(t)), each)
        root, other = np.sqrt(rng.random(len(which))), rng.random(len(which))
        parts.append((1 - root)[:, None] * a[which] + (root * (1 - other))[:, None] * b[which]
                     + (root * other)[:, None] * c[which])
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def reached(samples: np.ndarray, points: np.ndarray, reach: float = REACH_M) -> np.ndarray:
    """Which `samples` lie within `reach` of any of `points`."""
    if not len(points):
        return np.zeros(len(samples), bool)
    distance, _ = cKDTree(points).query(samples, distance_upper_bound=reach)
    return np.isfinite(distance)


def shares(samples: np.ndarray, fused: np.ndarray, twin: np.ndarray) -> dict:
    """The venue's samples' shares within reach of the fused cells and of the twin (all in the run's world)."""
    allowed, built = reached(samples, fused), reached(samples, twin)
    return {"allowed": round(float(allowed.mean()), 4), "built": round(float(built.mean()), 4),
            "built_of_allowed": round(float((built & allowed).sum() / max(int(allowed.sum()), 1)), 4)}


def measure(run_dir: Path, scene: str = "twin.usda") -> dict:
    """A per-venue run's venue built (the module's measures), from its capture's mesh, its fused cells and its twin."""
    from aomma.data.capture import open_run_capture
    from aomma.stages.fuse import POINTS_FILE

    capture = open_run_capture(run_dir)
    surface = capture.surface
    samples, area = surface_samples(surface.vertices, surface.faces, SAMPLES)
    samples = samples @ Y_UP_TO_Z_UP[:3, :3].T + Y_UP_TO_Z_UP[:3, 3]
    fused = np.load(run_dir / POINTS_FILE).astype(float)
    return {"run": run_dir.name, "venue": capture.name, "venue_m2": round(area, 1),
            **shares(samples, fused, twin_points(run_dir / scene))}
