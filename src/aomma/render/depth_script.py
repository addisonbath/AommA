# SPDX-License-Identifier: GPL-3.0-or-later
# Runs inside Blender and uses its Python API, so it is published under the GPL, as Blender asks of such scripts.
"""Runs inside Blender (not the project venv): render a USD scene's depth from its camera and save it as a .npy.

The saved array is (height, width), top row first, in scene units, with
anything the camera sees no surface on (the empty world) set to infinity.
With <objects.npz>, it also saves which model each pixel shows: "ids", a
(height, width) array of 1-based indices into "names", 0 where no named
model is seen (the room, flat surfaces).

With --views, it renders the scene from each camera a JSON file lists instead of its
own, saving <out folder>/<name>.npy and <name>.npz (the ids) for each; with --colour
also <name>.png at --colour=<k> times that size (1 by default), the scene's colours under even white light as the photo-and-render
compare shows them (blender_script.py). A camera is
`camera_to_world` (4x4, row-major, in the scene's frame, looking down its -z), `width`
and `height` (the render's), `fx`, `fy`, `cx`, `cy` (in pixels of that size).

Usage: blender --background --factory-startup --python depth_script.py -- \
           <scene.usda> <out.npy> <width> <height> [<objects.npz>]
       blender --background --factory-startup --python depth_script.py -- \
           <scene.usda> --views <views.json> <out folder> [--colour[=<k>]]
"""

import json

import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

from mathutils import Matrix

arguments = sys.argv[sys.argv.index("--") + 1 :]
colour = arguments[-1].startswith("--colour")
colour_scale = int(arguments[-1].partition("=")[2] or 1) if colour else 1
if colour:
    arguments = arguments[:-1]
if arguments[1] == "--views":
    scene_path, _, views_path, out_folder = arguments
    views = json.loads(Path(views_path).read_text())
    objects_path = [True]
else:
    scene_path, out_path, width, height, *objects_path = arguments
    views = [{"name": None, "width": int(width), "height": int(height)}]

bpy.ops.wm.read_factory_settings(use_empty=True)
# Blender folds an Xform holding a single mesh into a bare mesh named after the mesh ("Geom"), so a box, a built-in's
# proxy or a one-mesh wall would have no name to tell it by. With --views (`aomma score`) every placed prim keeps its
# Xform, so each pixel can be told by its object; the photo's own depth check (one camera) is left as it was.
bpy.ops.wm.usd_import(filepath=scene_path, merge_parent_xform=not arguments[1] == "--views")

scene = bpy.context.scene
scene.camera = next(o for o in scene.objects if o.type == "CAMERA")
# One sample of Cycles is enough for depth, which needs no light, and its depth is exact.
scene.render.engine = "CYCLES"
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.render.resolution_percentage = 100
scene.view_layers[0].use_pass_z = True

# A generated model comes in as its meshes under one parent named after the object. Without --views, walls, the floor,
# boxes and flat art come in as bare meshes, with no name to tell them by.
names = []
for obj in scene.objects:
    if obj.type == "MESH" and obj.parent is not None:
        root = obj.parent
        while root.parent is not None:
            root = root.parent
        if root.name not in names:
            names.append(root.name)
        obj.pass_index = names.index(root.name) + 1
if objects_path:
    scene.view_layers[0].use_pass_object_index = True

# The depth pass goes to a 32-bit EXR through the compositor, which is read back here. Blender 5 keeps the compositor
# in a node group of its own and names the file output's settings differently; Blender 4 has the scene's own tree.
folder = Path(tempfile.mkdtemp())
BLENDER_5 = hasattr(scene, "compositing_node_group")
if BLENDER_5:
    tree = bpy.data.node_groups.new("Depth", "CompositorNodeTree")
    scene.compositing_node_group = tree
else:
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
layers = tree.nodes.new("CompositorNodeRLayers")
output = tree.nodes.new("CompositorNodeOutputFile")
if BLENDER_5:
    output.format.media_type = "IMAGE"  # one file a pass, as Blender 4 writes; its default is one multilayer file
output.format.file_format = "OPEN_EXR"
output.format.color_depth = "32"
passes = [("depth", "Depth")] + ([("objects", "Object Index" if BLENDER_5 else "IndexOB")] if objects_path else [])
if BLENDER_5:
    output.directory = str(folder)
    output.file_name = ""
    for name, _ in passes:
        output.file_output_items.new("FLOAT", name)
else:
    output.base_path = str(folder)
    output.file_slots[0].path = "depth"
    if objects_path:
        output.file_slots.new("objects")
for index, (_, layer) in enumerate(passes):
    tree.links.new(layers.outputs[layer], output.inputs[index])


def compositing(on: bool) -> None:
    if BLENDER_5:
        scene.render.use_compositing = on
    else:
        scene.use_nodes = on


if colour:
    # As blender_script.py renders the compare: even white light from every direction (the textures already hold the
    # photo's light and shade), colours as authored. The world adds nothing to the depth or the ids.
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    scene.world = world
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    eevee = next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if e in {i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items})


def render_colour(path: str) -> None:
    """The view in colour by EEVEE, with the compositor (which writes the depth files) off; Cycles is put back."""
    scene.render.engine = eevee
    compositing(False)
    scene.render.resolution_percentage = 100 * colour_scale
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    scene.render.engine, scene.render.resolution_percentage = "CYCLES", 100
    compositing(True)


def aim(camera, view: dict) -> None:
    """Put the scene's camera where `view` says, with its intrinsics: Blender's shift is in units of the larger side."""
    width, height = view["width"], view["height"]
    larger = max(width, height)
    camera.matrix_world = Matrix(view["camera_to_world"])
    data = camera.data
    data.type = "PERSP"
    data.sensor_fit = "AUTO"
    data.sensor_width = 36.0
    data.lens = view["fx"] * 36.0 / larger
    data.shift_x = (width / 2 - view["cx"]) / larger
    data.shift_y = (view["cy"] - height / 2) / larger
    data.clip_start, data.clip_end = 0.01, 1000.0


def read(prefix: str, width: int, height: int) -> np.ndarray:
    image = bpy.data.images.load(str(next(folder.glob(f"{prefix}*.exr"))))
    pixels = np.array(image.pixels[:], dtype=np.float32).reshape(height, width, -1)[..., 0]
    bpy.data.images.remove(image)
    return np.flipud(pixels)  # Blender's rows start at the bottom


for view in views:
    width, height = view["width"], view["height"]
    scene.render.resolution_x, scene.render.resolution_y = width, height
    if view["name"] is not None:
        aim(scene.camera, view)
        out_path = str(Path(out_folder) / f"{view['name']}.npy")
        objects_path = [str(Path(out_folder) / f"{view['name']}.npz")]
    for old in folder.glob("*.exr"):
        old.unlink()
    bpy.ops.render.render(write_still=False)
    if objects_path:
        np.savez(objects_path[0], ids=np.rint(read("objects", width, height)).astype(np.int16), names=np.array(names))
    depth = read("depth", width, height).astype(np.float64)
    depth[depth > 1e9] = np.inf
    if colour and view["name"] is not None:
        render_colour(str(Path(out_folder) / f"{view['name']}.png"))
    # Saved last: the caller waits for the last view's depth.
    np.save(out_path, depth)
