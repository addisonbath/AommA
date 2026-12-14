# SPDX-License-Identifier: GPL-3.0-or-later
# Runs inside Blender and uses its Python API, so it is published under the GPL, as Blender asks of such scripts.
"""Runs inside Blender (not the project venv): convert a USD scene to a GLB a browser can show.

Usage: blender --background --factory-startup --python export_script.py -- \
           <scene.usda> <out.glb> <max texture side> [<cameras: 1 or 0> [<keep part names: 1 or 0>]]
"""

import sys

import bpy

given = sys.argv[sys.argv.index("--") + 1 :]
scene_path, out_path, max_side = given[:3]
cameras = given[3] != "0" if len(given) > 3 else True
# Blender folds a mesh into its parent Xform by default, naming the result after the mesh ("Geom"): a twin's parts are
# named on their Xforms (floor_1, wall_2, box_7), which the viewer colours by, so those are kept as parents.
keep_names = given[4] == "1" if len(given) > 4 else False

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=scene_path, merge_parent_xform=not keep_names)

# Generated models carry several large textures each; a scene of them would be
# hundreds of megabytes. Shrink them to what a phone can load.
for image in bpy.data.images:
    longest = max(image.size)
    if longest > int(max_side):
        factor = int(max_side) / longest
        image.scale(max(int(image.size[0] * factor), 1), max(int(image.size[1] * factor), 1))

bpy.ops.export_scene.gltf(
    filepath=out_path,
    export_format="GLB",
    export_image_format="JPEG",
    export_image_quality=80,
    export_cameras=cameras,
    export_draco_mesh_compression_enable=True,
)
