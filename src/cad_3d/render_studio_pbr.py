"""Blender 5.2.5 LTS Cycles PBR Product Studio Renderer (4-View Sheet + Hero Shot + Vision-Diff Comparison).

Upgrades visual verification from flat Workbench shading to true Cycles PBR (clearcoat gloss,
anodized/chrome metallic reflections, glass transmission, soft studio key/fill/rim lighting,
OpenImageDenoise, AgX tone mapping) in ~4–6 seconds on MacBook Air M4 CPU!

Usage:
  "/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python" src/cad_3d/render_studio_pbr.py \
      <input.glb> <out_4view.png> [--hero <out_hero.png>] [--target <target_2d.png> --diff <out_diff.png>] [--samples 20]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageOps


def _point_at(obj, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _get_bounds() -> tuple[Vector, float, float]:
    mins = Vector((float("inf"), float("inf"), float("inf")))
    maxs = Vector((float("-inf"), float("-inf"), float("-inf")))
    found = False
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.name == "_StudioBackdropFloor":
            continue
        found = True
        for c in obj.bound_box:
            wc = obj.matrix_world @ Vector(c)
            mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)
    if not found:
        raise RuntimeError("No meshes found in GLB.")
    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 1e-4)
    return center, radius, mins.z


def _setup_cycles_studio(glb_path: Path, *, samples: int = 20, res: int = 384) -> tuple[Vector, float, bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(8, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            continue
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.35

    # Clean studio world: balanced ambient bounce + neutral backdrop for camera rays
    world = bpy.data.worlds.new("ProductStudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    mix_n = nt.nodes.new("ShaderNodeMixShader")
    lp_n = nt.nodes.new("ShaderNodeLightPath")
    bg_l = nt.nodes.new("ShaderNodeBackground")
    bg_l.inputs[0].default_value = (0.85, 0.88, 0.92, 1.0)
    bg_l.inputs[1].default_value = 0.28
    bg_c = nt.nodes.new("ShaderNodeBackground")
    bg_c.inputs[0].default_value = (0.90, 0.91, 0.94, 1.0)
    bg_c.inputs[1].default_value = 1.0
    nt.links.new(lp_n.outputs["Is Camera Ray"], mix_n.inputs["Fac"])
    nt.links.new(bg_l.outputs["Background"], mix_n.inputs[1])
    nt.links.new(bg_c.outputs["Background"], mix_n.inputs[2])
    nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])

    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    center, radius, min_z = _get_bounds()

    # Subtle shadow-catcher studio plinth plane right under the object for grounded realism
    bpy.ops.mesh.primitive_plane_add(size=radius * 12.0, location=(center.x, center.y, min_z - radius * 0.004))
    floor_obj = bpy.context.active_object
    floor_obj.name = "_StudioBackdropFloor"
    floor_obj.is_shadow_catcher = True

    # 3-Point Softbox Product Lighting (rich deep blacks, vivid colors & crisp specular rim!)
    r2 = max(radius * radius, 0.002)
    for lname, offset, col, energy, sz in [
        ("KeySoftbox", Vector((2.2, -2.0, 2.4)), (1.0, 0.98, 0.95), 540.0 * r2, radius * 1.4),
        ("FillSoftbox", Vector((-2.5, -1.6, 1.4)), (0.86, 0.92, 1.0), 210.0 * r2, radius * 2.0),
        ("RimBacklight", Vector((0.3, 2.6, 2.0)), (1.0, 0.96, 0.90), 380.0 * r2, radius * 1.3),
    ]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.color = col
        ld.energy = energy
        ld.size = sz
        lo = bpy.data.objects.new(lname, ld)
        lo.location = center + offset * radius
        _point_at(lo, center)
        bpy.context.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.lens = 58.0
    cam_d.clip_start = max(1e-4, radius * 0.01)
    cam_d.clip_end = max(50.0, radius * 40.0)
    cam_o = bpy.data.objects.new("StudioCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    return center, radius, cam_o


def render_studio_sheets(
    glb_path: Path,
    out_4view: Path,
    *,
    out_hero: Path | None = None,
    target_image: Path | None = None,
    out_diff: Path | None = None,
    samples: int = 20,
    tile_res: int = 384,
) -> dict[str, str | None]:
    """Render Cycles PBR 4-view contact sheet + optional Hero Beauty shot + Side-by-Side Vision-Diff strip."""
    center, radius, cam_o = _setup_cycles_studio(glb_path, samples=samples, res=tile_res)
    dist = radius * 3.35
    views = [
        ("ISOMETRIC", Vector((0.72, -0.74, 0.48)).normalized() * dist),
        ("FRONT", Vector((0.0, -1.0, 0.06)).normalized() * dist),
        ("SIDE", Vector((1.0, 0.0, 0.06)).normalized() * dist),
        ("TOP", Vector((0.0, -0.14, 1.0)).normalized() * dist),
    ]

    tiles: dict[str, Image.Image] = {}
    with tempfile.TemporaryDirectory() as td:
        for label, offset in views:
            cam_o.location = center + offset
            _point_at(cam_o, center)
            tp = Path(td) / f"{label}.png"
            bpy.context.scene.render.filepath = str(tp)
            bpy.ops.render.render(write_still=True)
            im = Image.open(tp).convert("RGB")
            tiles[label] = im

        # Optional higher-res Hero beauty shot
        if out_hero is not None:
            bpy.context.scene.render.resolution_x = 640
            bpy.context.scene.render.resolution_y = 640
            bpy.context.scene.cycles.samples = max(samples, 28)
            cam_o.location = center + Vector((0.55, -0.82, 0.36)).normalized() * (radius * 3.15)
            _point_at(cam_o, center)
            out_hero.parent.mkdir(parents=True, exist_ok=True)
            bpy.context.scene.render.filepath = str(out_hero)
            bpy.ops.render.render(write_still=True)

    # Assemble 2x2 4-View Sheet
    sheet = Image.new("RGB", (tile_res * 2, tile_res * 2), (235, 237, 242))
    coords = [("ISOMETRIC", 0, 0), ("FRONT", tile_res, 0), ("SIDE", 0, tile_res), ("TOP", tile_res, tile_res)]
    for label, x0, y0 in coords:
        im = tiles[label].copy()
        draw = ImageDraw.Draw(im)
        draw.rectangle([8, 8, 96, 28], fill=(20, 24, 34))
        draw.text((14, 12), label, fill=(240, 244, 255))
        sheet.paste(im, (x0, y0))
    out_4view.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_4view)

    # Assemble Side-by-Side Vision-Diff Strip: [TARGET 2D | 3D FRONT | 3D ISO] for Stage 3 VLM Critic!
    if out_diff is not None and target_image is not None and target_image.is_file():
        sz = 384
        tgt = ImageOps.contain(Image.open(target_image).convert("RGB"), (sz, sz))
        tgt_pad = Image.new("RGB", (sz, sz), (245, 246, 248))
        tgt_pad.paste(tgt, ((sz - tgt.width) // 2, (sz - tgt.height) // 2))

        panels = [
            ("TARGET 2D", tgt_pad),
            ("3D FRONT", tiles["FRONT"].resize((sz, sz), Image.Resampling.LANCZOS)),
            ("3D ISO", tiles["ISOMETRIC"].resize((sz, sz), Image.Resampling.LANCZOS)),
        ]
        strip = Image.new("RGB", (sz * 3, sz), (235, 237, 242))
        for idx, (lbl, pim) in enumerate(panels):
            im = pim.copy()
            d = ImageDraw.Draw(im)
            d.rectangle([8, 8, 118, 30], fill=(18, 22, 32))
            d.text((14, 13), lbl, fill=(255, 255, 255))
            strip.paste(im, (idx * sz, 0))
        out_diff.parent.mkdir(parents=True, exist_ok=True)
        strip.save(out_diff)

    return {
        "render_4view": str(out_4view),
        "render_hero": str(out_hero) if out_hero and out_hero.is_file() else None,
        "render_diff": str(out_diff) if out_diff and out_diff.is_file() else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb", type=Path)
    ap.add_argument("out_4view", type=Path)
    ap.add_argument("--hero", type=Path, default=None)
    ap.add_argument("--target", type=Path, default=None)
    ap.add_argument("--diff", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--res", type=int, default=384)
    args = ap.parse_args()
    res = render_studio_sheets(
        args.glb,
        args.out_4view,
        out_hero=args.hero,
        target_image=args.target,
        out_diff=args.diff,
        samples=args.samples,
        tile_res=args.res,
    )
    print("Rendered Cycles PBR Studio:", res, flush=True)


if __name__ == "__main__":
    main()
