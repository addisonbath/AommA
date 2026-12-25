"""A capture's own mesh as a scene the scorer renders like a twin (`aomma capture-mesh`).

ARKit builds a mesh of the room as it scans, and ARKitScenes ships it with each recording. Rendered at the reference
views and scored as a twin is, it is a baseline that costs nothing: what the phone's own reconstruction gets, beside
what our fused cells and twin get from the same scan. The mesh is the scan's, in its world (ARKit's, +y up); the scene
is in the run's (+z up), so it renders through the same transform as the run's twin.
"""

from pathlib import Path

import numpy as np

CAPTURE_MESH_USD = "capture_mesh.usda"


def write_mesh_scene(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    """One mesh of triangles (`vertices` (N, 3) metres, `faces` (M, 3) indices) as a scene, with the camera the depth
    renderer needs to find, though every render poses its own."""
    from pxr import UsdGeom, Vt

    from aomma.usd.assets import new_stage

    path.unlink(missing_ok=True)
    stage = new_stage(path)
    UsdGeom.Xform.Define(stage, "/capture_mesh")
    mesh = UsdGeom.Mesh.Define(stage, "/capture_mesh/Geom")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces, np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    # ARKit's triangles are wound either way; a depth render must see both sides.
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.Camera.Define(stage, "/Camera")
    stage.GetRootLayer().Save()


def read_mesh_scene(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and triangles `write_mesh_scene` wrote."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))  # held: a prim from a stage already freed is invalid
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/capture_mesh/Geom"))
    return np.array(mesh.GetPointsAttr().Get(), np.float64), np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)


def capture_mesh(run_dir: Path) -> Path:
    """Write the run's capture's mesh into the run as `CAPTURE_MESH_USD`, in the run's world. Scorers may read a whole
    scan; this is a scorer's input, never a stage's."""
    from aomma.data.views import run_scan, run_to_scan
    from aomma.provenance import note_made

    capture, shot = run_scan(run_dir)
    surface = capture.surface
    scan_to_run = np.linalg.inv(run_to_scan(run_dir, shot))
    vertices = surface.vertices @ scan_to_run[:3, :3].T + scan_to_run[:3, 3]
    path = run_dir / CAPTURE_MESH_USD
    write_mesh_scene(vertices, np.asarray(surface.faces), path)
    note_made(run_dir, CAPTURE_MESH_USD, "capture-mesh", source=f"{capture.name}'s own mesh, as the scan recorded it",
              faces=int(len(surface.faces)))
    return path
