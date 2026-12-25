"""The venue built: shares of a venue's surface within reach of the fused cells and of the twin, on a known case."""

import numpy as np

from aomma.scoring import venuebuilt


def _square(x0: float, x1: float, y0: float = 0.0, y1: float = 1.0, z: float = 0.0):
    vertices = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return vertices, np.array([[0, 1, 2], [0, 2, 3]])


def test_the_shares_are_the_parts_of_the_venue_the_cells_and_the_twin_reach():
    vertices, faces = _square(0.0, 2.0)  # a 2 m x 1 m floor
    samples, area = venuebuilt.surface_samples(vertices, faces, 20_000)
    assert abs(area - 2.0) < 1e-9
    grid = np.stack(np.meshgrid(np.arange(0, 1.0, 0.02), np.arange(0, 1.0, 0.02)), -1).reshape(-1, 2)
    fused = np.c_[grid, np.zeros(len(grid))]  # cells over the first metre
    twin = np.c_[grid[grid[:, 0] < 0.5], np.zeros(int((grid[:, 0] < 0.5).sum()))]  # the twin over half of that
    found = venuebuilt.shares(samples, fused, twin)
    # Within 5 cm of each part's edge counts too: the first metre and 5 cm, the first half metre and 5 cm.
    assert abs(found["allowed"] - 1.05 / 2) < 0.02
    assert abs(found["built"] - 0.55 / 2) < 0.02
    assert abs(found["built_of_allowed"] - 0.55 / 1.05) < 0.03


def test_a_twins_meshes_are_all_sampled_quads_and_all(tmp_path):
    from pxr import Gf, Usd, UsdGeom

    path = tmp_path / "twin.usda"
    stage = Usd.Stage.CreateNew(str(path))
    for name, x0 in (("floor_1", 0.0), ("box_3", 2.0)):
        UsdGeom.Xform.Define(stage, f"/{name}")
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}/Geom")
        vertices, _ = _square(x0, x0 + 1.0)
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in vertices])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.GetRootLayer().Save()
    points = venuebuilt.twin_points(path, spacing=0.05)
    # Two 1 m^2 quads, each split into two triangles of 0.5 m^2 at 200 points each.
    assert len(points) == 800
    assert ((points[:, 0] < 1.0) | (points[:, 0] >= 2.0)).all() and np.allclose(points[:, 2], 0)
