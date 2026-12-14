"""Blender 5.2.5 LTS Cycles PBR Isometric Diorama Studio Renderer (Soft Shadows + Emission Glow).

Usage:
  "/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python" src/scene_3d/render_isometric_room.py \
      <input.glb> <output.png> [--mood cozy|gamer|daylight] [--samples 36] [--res 896]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

MOOD_PRESETS = {
    "cozy": {
        "bg": (0.86, 0.80, 0.72),
        "world_strength": 0.48,
        "key_color": (1.0, 0.88, 0.70),
        "key_energy": 1400.0,
        "fill_color": (0.76, 0.86, 1.0),
        "fill_energy": 380.0,
        "rim_color": (1.0, 0.80, 0.58),
        "rim_energy": 450.0,
    },
    "gamer": {
        "bg": (0.055, 0.075, 0.145),
        "world_strength": 0.22,
        "key_color": (0.72, 0.76, 1.0),
        "key_energy": 680.0,
        "fill_color": (0.62, 0.32, 1.0),
        "fill_energy": 420.0,
        "rim_color": (0.20, 0.78, 1.0),
        "rim_energy": 560.0,
    },
    "daylight": {
        "bg": (0.85, 0.89, 0.94),
        "world_strength": 0.62,
        "key_color": (1.0, 0.96, 0.90),
        "key_energy": 1500.0,
        "fill_color": (0.82, 0.90, 1.0),
        "fill_energy": 450.0,
        "rim_color": (1.0, 0.94, 0.86),
        "rim_energy": 350.0,
    },
}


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
        raise RuntimeError("No meshes found in room GLB.")
    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 0.1)
    return center, radius


def point_at(obj, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_isometric_room(
    glb_path: Path,
    out_png: Path,
    *,
    mood: str = "cozy",
    samples: int = 36,
    res: int = 896,
) -> Path:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # AgX / Filmic tone mapping for rich studio contrast
    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            continue
    scene.view_settings.exposure = 0.15

    preset = MOOD_PRESETS.get(mood, MOOD_PRESETS["cozy"])
    world = bpy.data.worlds.new("IsoWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    mix_node = nt.nodes.new("ShaderNodeMixShader")
    lp_node = nt.nodes.new("ShaderNodeLightPath")
    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs[0].default_value = (*preset["bg"], 1.0)
    bg_light.inputs[1].default_value = preset["world_strength"]
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (*preset["bg"], 1.0)
    bg_cam.inputs[1].default_value = 1.0
    nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix_node.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_node.inputs[2])
    nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])

    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    center, radius = get_mesh_bounds()

    # Studio 3-point soft area lighting scaled cleanly to room radius
    r2 = max(radius * radius, 1.0)
    lights = [
        ("KeySun", center + Vector((2.2, -1.8, 2.8)) * radius, preset["key_color"], preset["key_energy"] * r2 * 0.28, radius * 1.4),
        ("FillBounce", center + Vector((-2.4, -2.0, 1.4)) * radius, preset["fill_color"], preset["fill_energy"] * r2 * 0.25, radius * 2.0),
        ("WarmRim", center + Vector((0.8, 2.4, 2.2)) * radius, preset["rim_color"], preset["rim_energy"] * r2 * 0.25, radius * 1.6),
    ]
    for name, loc, col, energy, size in lights:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.color = col
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        point_at(lo, center)
        bpy.context.collection.objects.link(lo)

    # Classic Orthographic Isometric Camera looking cleanly into the cutaway corner (+X, -Y, +Z)
    cam_d = bpy.data.cameras.new("IsoCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = radius * 2.18
    cam_o = bpy.data.objects.new("IsoCam", cam_d)
    cam_o.location = center + Vector((1.0, -1.0, 0.84)).normalized() * (radius * 4.2)
    point_at(cam_o, center - Vector((0.0, 0.0, radius * 0.04)))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o

    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb", type=Path)
    ap.add_argument("out_png", type=Path)
    ap.add_argument("--mood", choices=["cozy", "gamer", "daylight"], default="cozy")
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--res", type=int, default=896)
    args = ap.parse_args()
    out = render_isometric_room(args.glb, args.out_png, mood=args.mood, samples=args.samples, res=args.res)
    print(f"Rendered Isometric Cycles PBR: {out}", flush=True)


if __name__ == "__main__":
    main()
