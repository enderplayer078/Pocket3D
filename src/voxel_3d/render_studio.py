"""PocketVoxel v7 Calibrated Cycles PBR Studio Renderer (Headless Blender `bpy`).

Renders any `.glb` voxel mesh with:
  - Calibrated rich studio PBR colors (no double-gamma / no pastel washout!)
  - Ray-traced `ShaderNodeBevel` micro-edges scaled cleanly to voxel density
  - Seamless neutral cyclorama backdrop + soft shadow catcher
  - Fast isometric hero shot, 4-view turnaround (ISO / FRONT / SIDE / BACK), or multi-item comparison grid!

Run with `/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont


def _setup_scene(samples: int = 24, res_px: int = 512) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = res_px
    scene.render.resolution_y = res_px
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Calibrated color management (AgX Punchy / High Contrast prevents pastel washout!)
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.15

    # Clean neutral soft-gray world
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.20, 0.21, 0.23, 1.0)
        bg.inputs[1].default_value = 0.75


def _build_calibrated_voxel_material(bevel_radius: float = 0.0005) -> bpy.types.Material:
    mat = bpy.data.materials.new("PocketVoxel_Studio_PBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "COLOR_0"

    # Subtle micro-bevel for crisp tactile MagicaVoxel / Lego edges
    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    # Rich tactile matte-satin toy finish (no milky Coat washout!)
    bsdf.inputs["Roughness"].default_value = 0.44
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.06
        bsdf.inputs["Coat Roughness"].default_value = 0.25

    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_studio_lights_and_floor(center: Vector, radius: float) -> None:
    # Floor shadow-receiving studio sweep
    bpy.ops.mesh.primitive_plane_add(size=max(radius * 18.0, 2.5), location=(center.x, center.y, 0.0))
    floor = bpy.context.active_object
    fmat = bpy.data.materials.new("StudioFloor")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.64, 0.65, 0.68, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.88
    floor.data.materials.append(fmat)

    def add_area(name: str, loc: tuple[float, float, float], energy: float, size: float, col: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy * (radius ** 2)
        ld.size = size * radius
        ld.color = col
        obj = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(obj)
        obj.location = (center.x + loc[0] * radius, center.y + loc[1] * radius, center.z + loc[2] * radius)
        direction = center - obj.location
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Balanced 3-point softbox lighting (vivid shadows + crisp bevel highlights)
    add_area("KeyLight", (2.4, -2.6, 2.8), 320.0, 2.0, (1.0, 0.98, 0.95))
    add_area("FillLight", (-2.6, -1.6, 1.5), 115.0, 2.8, (0.90, 0.94, 1.0))
    add_area("RimLight", (-1.0, 2.8, 2.2), 140.0, 1.8, (1.0, 0.97, 0.94))


def _import_and_normalize_glb(glb_path: str | Path, voxel_res: int = 128) -> tuple[Vector, float]:
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"No mesh objects in {glb_path}")

    # Compute world bbox
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in meshes:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)

    center = 0.5 * (mins + maxs)
    ext = maxs - mins
    max_dim = max(ext.x, ext.y, ext.z, 1e-4)
    # Place cleanly centered on XY=0, resting at Z=0
    shift = Vector((-center.x, -center.y, -mins.z))
    for o in meshes:
        o.location += shift

    bevel_r = (max_dim / float(max(voxel_res, 32))) * 0.14
    mat = _build_calibrated_voxel_material(bevel_radius=bevel_r)
    for o in meshes:
        # Preserve glTF PBR Image Texture materials on UV-textured smooth 3D meshes!
        has_uv_tex = any(
            m and m.use_nodes and any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes)
            for m in o.data.materials
        )
        if has_uv_tex:
            for m in o.data.materials:
                if m and m.use_nodes:
                    for n in m.node_tree.nodes:
                        if n.type == "BSDF_PRINCIPLED":
                            n.inputs["Roughness"].default_value = max(float(n.inputs["Roughness"].default_value), 0.45)
                            if "Specular IOR Level" in n.inputs:
                                n.inputs["Specular IOR Level"].default_value = 0.30
            continue
        o.data.materials.clear()
        o.data.materials.append(mat)
        # Ensure vertex color layer name matches COLOR_0
        if o.data.color_attributes and len(o.data.color_attributes) > 0:
            cname = o.data.color_attributes[0].name
            for n in mat.node_tree.nodes:
                if n.type == "VERTEX_COLOR":
                    n.layer_name = cname

    new_center = Vector((0.0, 0.0, ext.z * 0.48))
    radius = max(ext.length * 0.52, 0.12)
    return new_center, radius


def _point_camera(cam_obj: bpy.types.Object, target: Vector, dist: float, az_deg: float, el_deg: float) -> None:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # Front is -Y (az=0 -> looking from -Y toward +Y)
    x = target.x + dist * math.cos(el) * math.sin(az)
    y = target.y - dist * math.cos(el) * math.cos(az)
    z = target.z + dist * math.sin(el)
    cam_obj.location = (x, y, z)
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_glb_iso(
    glb_path: str | Path,
    out_png: str | Path,
    *,
    res_px: int = 448,
    samples: int = 24,
    voxel_res: int = 128,
    az_deg: float = 34.0,
    el_deg: float = 24.0,
) -> Path:
    _setup_scene(samples=samples, res_px=res_px)
    center, radius = _import_and_normalize_glb(glb_path, voxel_res=voxel_res)
    _add_studio_lights_and_floor(center, radius)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 58.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    _point_camera(cam_obj, center, dist=radius * 3.35, az_deg=az_deg, el_deg=el_deg)
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return Path(out_png)


def render_glb_4view(
    glb_path: str | Path,
    out_png: str | Path,
    *,
    tile_px: int = 384,
    samples: int = 20,
    voxel_res: int = 128,
) -> Path:
    _setup_scene(samples=samples, res_px=tile_px)
    center, radius = _import_and_normalize_glb(glb_path, voxel_res=voxel_res)
    _add_studio_lights_and_floor(center, radius)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 58.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    views = [
        ("ISOMETRIC", 34.0, 24.0),
        ("FRONT", 0.0, 12.0),
        ("SIDE", 90.0, 14.0),
        ("BACK", 180.0, 16.0),
    ]
    out_path = Path(out_png)
    tmp_dir = out_path.parent / "_tmp_4v"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    imgs = []
    for tag, az, el in views:
        _point_camera(cam_obj, center, dist=radius * 3.35, az_deg=az, el_deg=el)
        p = tmp_dir / f"{out_path.stem}_{tag}.png"
        bpy.context.scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        im = Image.open(p).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle([8, 8, 118, 30], fill=(22, 26, 36))
        draw.text((14, 13), tag, fill=(240, 244, 248))
        imgs.append(im)
        p.unlink(missing_ok=True)

    sheet = Image.new("RGB", (tile_px * 2, tile_px * 2), (240, 240, 240))
    sheet.paste(imgs[0], (0, 0))
    sheet.paste(imgs[1], (tile_px, 0))
    sheet.paste(imgs[2], (0, tile_px))
    sheet.paste(imgs[3], (tile_px, tile_px))
    sheet.save(str(out_path))
    return out_path


def build_contact_sheet(items: list[tuple[str, str]], out_png: str | Path, cols: int = 4, tile_px: int = 384) -> Path:
    """Assemble (image_path, caption) pairs into a crisp labeled grid."""
    if not items:
        raise ValueError("No images for contact sheet")
    rows = math.ceil(len(items) / cols)
    header_h = 34
    sheet = Image.new("RGB", (cols * tile_px, rows * (tile_px + header_h)), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)
    for idx, (img_p, label) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = c * tile_px
        y0 = r * (tile_px + header_h)
        im = Image.open(img_p).convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + header_h))
        draw.rectangle([x0, y0, x0 + tile_px, y0 + header_h], fill=(24, 28, 36))
        draw.text((x0 + 10, y0 + 10), label[:46], fill=(242, 245, 250))
    sheet.save(str(out_png))
    return Path(out_png)


if __name__ == "__main__":
    # Quick CLI: render a JSON list of {"glb": ..., "label": ..., "slug": ...} into a grid!
    import json
    if len(sys.argv) < 3:
        print("Usage: python render_studio.py <records.json> <out_grid.png> [cols]")
        sys.exit(1)
    recs = json.loads(Path(sys.argv[1]).read_text())
    out_grid = Path(sys.argv[2])
    cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    items = []
    for r in recs:
        glb = Path(r["glb"])
        if not glb.is_file():
            continue
        iso = out_grid.parent / f"{r['slug']}_iso.png"
        render_glb_iso(glb, iso, res_px=384, samples=20, voxel_res=128)
        items.append((str(iso), r["label"]))
    build_contact_sheet(items, out_grid, cols=cols, tile_px=384)
    print(f"Rendered {len(items)} studio tiles -> {out_grid}")
