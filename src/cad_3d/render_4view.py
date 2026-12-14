"""Headless Blender (bpy 5.2.5) 4-View Studio Renderer (Front, Side, Top, Isometric 2x2 Contact Sheet).

Usage:
  "/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python" src/cad_3d/render_4view.py <input.glb> <output.png>
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # Use Workbench/EEVEE cleanly on headless macOS ARM64
    for eng in ("BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            continue
    if scene.render.engine == "BLENDER_WORKBENCH":
        scene.display.shading.light = "STUDIO"
        scene.display.shading.studio_light = "studio.sl"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_cavity = True
    scene.render.resolution_x = 384
    scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.color = (0.94, 0.95, 0.97)


def get_mesh_bounds() -> tuple[Vector, float]:
    mins = Vector((float("inf"), float("inf"), float("inf")))
    maxs = Vector((float("-inf"), float("-inf"), float("-inf")))
    found = False
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        found = True
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)
    if not found:
        raise RuntimeError("No mesh objects found in imported GLB.")
    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 1e-4)
    return center, radius


def point_camera_at(cam_obj, target: Vector) -> None:
    direction = target - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def auto_select_workbench_color_mode() -> None:
    """Pick optimal Workbench shading color_type for sand3d materials, TripoSR vertex colors, or textured GLBs."""
    scene = bpy.context.scene
    if scene.render.engine != "BLENDER_WORKBENCH":
        return
    has_image_tex = False
    has_vertex_colors = False
    for obj in scene.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if len(getattr(obj.data, "color_attributes", [])) > 0:
            has_vertex_colors = True
        for mat in obj.data.materials:
            if mat and mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                        has_image_tex = True
                        break
    if has_image_tex:
        scene.display.shading.color_type = "TEXTURE"
    elif has_vertex_colors:
        scene.display.shading.color_type = "VERTEX"
    else:
        scene.display.shading.color_type = "MATERIAL"


def render_4view(glb_path: Path, out_png: Path) -> Path:
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    auto_select_workbench_color_mode()
    center, radius = get_mesh_bounds()

    # Add 3-point lighting (used if EEVEE; harmless for Workbench)
    for name, loc, energy in [
        ("KeyLight", center + Vector((2.5, -2.5, 3.0)) * radius, 800),
        ("FillLight", center + Vector((-2.5, -1.5, 1.5)) * radius, 300),
        ("RimLight", center + Vector((0.0, 3.0, 2.0)) * radius, 400),
    ]:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy * max(radius * radius, 0.05)
        ldata.size = radius * 1.5
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        point_camera_at(lobj, center)
        bpy.context.collection.objects.link(lobj)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    dist = radius * 3.1
    views = [
        ("ISOMETRIC", Vector((0.72, -0.72, 0.55)).normalized() * dist),
        ("FRONT", Vector((0.0, -1.0, 0.08)).normalized() * dist),
        ("SIDE", Vector((1.0, 0.0, 0.08)).normalized() * dist),
        ("TOP", Vector((0.0, -0.15, 1.0)).normalized() * dist),
    ]

    tiles = []
    with tempfile.TemporaryDirectory() as td:
        for label, offset in views:
            cam_obj.location = center + offset
            point_camera_at(cam_obj, center)
            tile_path = Path(td) / f"{label}.png"
            bpy.context.scene.render.filepath = str(tile_path)
            bpy.ops.render.render(write_still=True)
            im = Image.open(tile_path).convert("RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([8, 8, 96, 28], fill=(20, 24, 34))
            draw.text((14, 12), label, fill=(240, 244, 255))
            tiles.append(im)

    sheet = Image.new("RGB", (768, 768), (240, 242, 247))
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (384, 0))
    sheet.paste(tiles[2], (0, 384))
    sheet.paste(tiles[3], (384, 384))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


if __name__ == "__main__":
    if len(sys.argv) == 3:
        out = render_4view(Path(sys.argv[1]), Path(sys.argv[2]))
        print("Rendered 4-view:", out)
    else:
        # Batch test on Phase 1 GT showcase samples
        root = Path("/Volumes/A/AI Workshop II/results/showcase_assets/gt_samples")
        out_dir = Path("/Volumes/A/AI Workshop II/results/showcase_assets/gt_4views")
        for glb in sorted(root.glob("*.glb")):
            out = render_4view(glb, out_dir / f"{glb.stem}_4view.png")
            print("Rendered:", out)
