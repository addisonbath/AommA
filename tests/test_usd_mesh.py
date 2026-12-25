import numpy as np

from aomma.usd.mesh import read_mesh_scene, write_mesh_scene


def test_a_mesh_scene_round_trips(tmp_path):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.5]])
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    write_mesh_scene(vertices, faces, tmp_path / "m.usda")
    got_v, got_f = read_mesh_scene(tmp_path / "m.usda")
    assert np.allclose(got_v, vertices) and (got_f == faces).all()
