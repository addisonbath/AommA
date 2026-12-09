"""RoomPlan's vocabulary, as chapter 1's references read it.

RoomPlan is no longer an input to any run, but chapter 1's references (`refshell`, `refthings`, the gate judges) were
built from its rooms, and the legacy held-out check still scores against them. These are the names and the one
geometric test they share.
"""

import numpy as np

# RoomPlan's categories of things fixed in a room. Storage is built in only where it stands in a run with others.
FIXTURE_KINDS = ("storage", "sink", "stove", "oven", "refrigerator", "dishwasher", "washerDryer", "fireplace", "bathtub", "toilet")
# Appliances a photo's stage 2 lists and generates as large items when it sees them.
APPLIANCE_KINDS = ("stove", "oven", "refrigerator", "dishwasher", "washerDryer")
# RoomPlan's furniture.
FURNITURE_KINDS = ("bed", "sofa", "chair", "table", "television")
# Boxes this close in plan stand in one run.
TOUCH_M = 0.05


def category(element: dict) -> str:
    return next(iter(element["category"]))


def inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Whether a plan point lies inside a polygon (ray casting)."""
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def plan_gap(p: np.ndarray, q: np.ndarray) -> float:
    """The least distance between two convex outlines in plan (0 where they overlap)."""
    if any(inside(x, q) for x in p) or any(inside(x, p) for x in q):
        return 0.0

    def to_edges(points, outline):
        best = np.inf
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            ab = b - a
            t = np.clip(((points - a) @ ab) / (ab @ ab), 0, 1)
            best = min(best, float(np.linalg.norm(points - (a + t[:, None] * ab), axis=1).min()))
        return best
    return min(to_edges(p, q), to_edges(q, p))
