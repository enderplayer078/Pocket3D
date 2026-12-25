"""Pocket3D v11.1 — Godot 4 (`.tscn`) & Editable Blender (`.blend`) Studio Project Exporter.

Inspired by MIT `Return7-T/hd2d-world-builder` scene-packaging & validation patterns.
Packages ANY Pocket3D `.glb` (Track B `E25` Hero-in-Room Fusion scene OR Track 3 `E27`
Animated Rigged Character/Prop) into TWO directly openable studio project formats:

  1. **Godot 4.3+ Project Exporter (`export_godot4_project()`):**
     - `project.godot` (Forward+ / Compatibility renderer, clean input actions, window defaults)
     - `scenes/main_showcase.tscn` (strict `gd_scene format=3` with `WorldEnvironment` ACES/AgX
       tonemapper + procedural sky, 3-point studio lighting, `Camera3D` with `orbit_walk_camera.gd`,
       and instanced `assets/<asset>.glb` packed scene)
     - `scripts/orbit_walk_camera.gd` (WASD + Q/E movement, right-drag mouse orbit, wheel zoom,
       `Space` orbit/free-walk camera toggle, and `Tab` `AnimationPlayer` clip cycling with HUD!)
     - `assets/<asset>.glb` (verified copy) + `README_IMPORT.md`
     - Built-in strict validator `validate_godot4_project()` checking `gd_scene format=3`,
       `load_steps`, unique UIDs, `ext_resource` / `sub_resource` cross-references, `res://`
       file existence, and balanced `ExtResource(...)` / `SubResource(...)` bindings.

  2. **Editable Blender `.blend` Packager (`export_editable_blend()`):**
     - Uses `.venvs/sand3d-bpy` (Blender 5.2.5 LTS) to build a clean studio `.blend` with
       **Cycles AgX** color management, organized collections (`01_Scene_Or_Model`,
       `02_Studio_Lighting`, `03_Cameras`), packed external PBR textures (`bpy.ops.file.pack_all()`),
       removed hidden `glTF_not_exported` helper artifacts, and headless reload + Cycles AgX
       preview PNG verification!

Pure Python stdlib at import time (safe under `/tmp python -I` across Python 3.11 & 3.13).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from eval.asset_quality_gate import audit_glb  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"


# ---------------------------------------------------------------------------
# Deterministic Godot 4 UID Generator + 3D Look-At Basis Helper
# ---------------------------------------------------------------------------
def _make_godot_uid(seed: str) -> str:
    """Create a deterministic, valid Godot 4 `uid://...` token (lowercase base36, 12 chars)."""
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    chars = []
    for _ in range(12):
        chars.append(alphabet[val % 36])
        val //= 36
    return "uid://" + "".join(chars)


def _look_at_transform3d(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> str:
    """Compute a right-handed Godot `Transform3D(bx.x, by.x, bz.x, bx.y, by.y, bz.y, bx.z, by.z, bz.z, ox, oy, oz)`."""
    ex, ey, ez = eye
    tx, ty, tz = target
    # Godot forward is -Z, so local +Z points from target -> eye
    zx, zy, zz = ex - tx, ey - ty, ez - tz
    zn = math.sqrt(zx * zx + zy * zy + zz * zz) or 1.0
    zx, zy, zz = zx / zn, zy / zn, zz / zn

    ux, uy, uz = up
    # local +X = normalize(cross(up, +Z))
    xx = uy * zz - uz * zy
    xy = uz * zx - ux * zz
    xz = ux * zy - uy * zx
    xn = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xn, xy / xn, xz / xn

    # local +Y = cross(+Z, +X)
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx

    vals = [xx, yx, zx, xy, yy, zy, xz, yz, zz, ex, ey, ez]
    return "Transform3D(" + ", ".join(f"{v:.4f}" for v in vals) + ")"


# ---------------------------------------------------------------------------
# Godot 4.3+ GDScript Camera + AnimationPlayer Controller
# ---------------------------------------------------------------------------
def _build_orbit_walk_gdscript(
    *,
    target_center: tuple[float, float, float],
    orbit_distance: float,
    default_clip: str,
    is_room: bool,
) -> str:
    cx, cy, cz = target_center
    yaw_init = 0.7854 if is_room else 0.42  # 45 deg isometric for rooms, 3/4 hero angle for characters
    pitch_init = -0.56 if is_room else -0.26
    return f'''extends Camera3D
## Pocket3D v11.1 Interactive Showcase Camera + AnimationPlayer Controller (Godot 4.3+)
## Controls:
##   - Right-click drag: Orbit / Look around
##   - Mouse Wheel: Zoom in / out
##   - W / A / S / D + Q / E: Move (Walk mode) or Pan target (Orbit mode)
##   - Space: Toggle between Orbit Turntable and Free-Walk Camera
##   - Tab: Cycle embedded AnimationPlayer clips (idle / walk / run / wave / showcase_mix)
##   - R: Reset camera to studio hero framing

@export var hero_node_path: NodePath = NodePath("../HeroAsset")
@export var target_center: Vector3 = Vector3({cx:.4f}, {cy:.4f}, {cz:.4f})
@export var orbit_distance: float = {orbit_distance:.4f}
@export var min_distance: float = {max(0.45, orbit_distance * 0.25):.4f}
@export var max_distance: float = {max(4.0, orbit_distance * 3.2):.4f}
@export var move_speed: float = {2.4 if is_room else 1.5:.2f}
@export var mouse_sensitivity: float = 0.005
@export var default_animation: String = "{default_clip}"

var _orbit_mode: bool = true
var _dragging: bool = false
var _yaw: float = {yaw_init:.4f}
var _pitch: float = {pitch_init:.4f}
var _init_target: Vector3
var _init_dist: float
var _anim_player: AnimationPlayer = null
var _clips: PackedStringArray = PackedStringArray()
var _clip_index: int = 0
var _hud_label: Label = null


func _ready() -> void:
\t_init_target = target_center
\t_init_dist = orbit_distance
\t_setup_hud()
\t_discover_animation_player()
\t_update_orbit_transform()
\t_refresh_hud()


func _setup_hud() -> void:
\tvar layer := CanvasLayer.new()
\tlayer.name = "Pocket3DHUD"
\tadd_child(layer)
\t_hud_label = Label.new()
\t_hud_label.position = Vector2(16, 14)
\t_hud_label.add_theme_color_override("font_color", Color(0.95, 0.97, 1.0))
\t_hud_label.add_theme_color_override("font_shadow_color", Color(0.05, 0.07, 0.1, 0.85))
\t_hud_label.add_theme_constant_override("shadow_offset_x", 1)
\t_hud_label.add_theme_constant_override("shadow_offset_y", 1)
\tlayer.add_child(_hud_label)


func _find_anim_player_recursive(node: Node) -> AnimationPlayer:
\tif node is AnimationPlayer:
\t\treturn node as AnimationPlayer
\tfor child in node.get_children():
\t\tvar found := _find_anim_player_recursive(child)
\t\tif found != null:
\t\t\treturn found
\treturn null


func _discover_animation_player() -> void:
\tvar hero := get_node_or_null(hero_node_path)
\tif hero == null:
\t\treturn
\t_anim_player = _find_anim_player_recursive(hero)
\tif _anim_player == null:
\t\treturn
\t_clips = _anim_player.get_animation_list()
\tif _clips.is_empty():
\t\treturn
\tvar start_idx := 0
\tif default_animation != "":
\t\tfor i in range(_clips.size()):
\t\t\tif _clips[i].to_lower() == default_animation.to_lower() or _clips[i].to_lower().contains(default_animation.to_lower()):
\t\t\t\tstart_idx = i
\t\t\t\tbreak
\t_clip_index = start_idx
\t_play_current_clip()


func _play_current_clip() -> void:
\tif _anim_player == null or _clips.is_empty():
\t\treturn
\tvar clip_name: String = _clips[_clip_index]
\tvar anim := _anim_player.get_animation(clip_name)
\tif anim != null:
\t\tanim.loop_mode = Animation.LOOP_LINEAR
\t_anim_player.play(clip_name)


func _refresh_hud() -> void:
\tif _hud_label == null:
\t\treturn
\tvar mode_str := "ORBIT" if _orbit_mode else "FREE WALK"
\tvar clip_str := "None (Static Scene)"
\tif not _clips.is_empty():
\t\tclip_str = "%s [%d/%d]" % [_clips[_clip_index], _clip_index + 1, _clips.size()]
\t_hud_label.text = "Pocket3D v11.1 Showcase | Mode: %s (Space) | Clip: %s (Tab) | WASD+RMB | R: Reset" % [mode_str, clip_str]


func _unhandled_input(event: InputEvent) -> void:
\tif event is InputEventMouseButton:
\t\tvar mb := event as InputEventMouseButton
\t\tif mb.button_index == MOUSE_BUTTON_RIGHT or mb.button_index == MOUSE_BUTTON_LEFT:
\t\t\t_dragging = mb.pressed
\t\telif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_UP:
\t\t\torbit_distance = clampf(orbit_distance * 0.90, min_distance, max_distance)
\t\t\tif _orbit_mode:
\t\t\t\t_update_orbit_transform()
\t\telif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
\t\t\torbit_distance = clampf(orbit_distance * 1.11, min_distance, max_distance)
\t\t\tif _orbit_mode:
\t\t\t\t_update_orbit_transform()
\telif event is InputEventMouseMotion and _dragging:
\t\tvar mm := event as InputEventMouseMotion
\t\t_yaw -= mm.relative.x * mouse_sensitivity
\t\t_pitch = clampf(_pitch - mm.relative.y * mouse_sensitivity, -1.45, 0.35)
\t\tif _orbit_mode:
\t\t\t_update_orbit_transform()
\t\telse:
\t\t\trotation = Vector3(_pitch, _yaw, 0.0)
\telif event is InputEventKey and event.pressed and not event.echo:
\t\tvar ke := event as InputEventKey
\t\tif ke.keycode == KEY_SPACE:
\t\t\t_orbit_mode = not _orbit_mode
\t\t\tif _orbit_mode:
\t\t\t\t_update_orbit_transform()
\t\t\t_refresh_hud()
\t\telif ke.keycode == KEY_TAB and not _clips.is_empty():
\t\t\t_clip_index = (_clip_index + 1) % _clips.size()
\t\t\t_play_current_clip()
\t\t\t_refresh_hud()
\t\telif ke.keycode == KEY_R:
\t\t\ttarget_center = _init_target
\t\t\torbit_distance = _init_dist
\t\t\t_yaw = {yaw_init:.4f}
\t\t\t_pitch = {pitch_init:.4f}
\t\t\t_orbit_mode = true
\t\t\t_update_orbit_transform()
\t\t\t_refresh_hud()


func _process(delta: float) -> void:
\tvar move := Vector3.ZERO
\tif Input.is_key_pressed(KEY_W):
\t\tmove -= global_transform.basis.z
\tif Input.is_key_pressed(KEY_S):
\t\tmove += global_transform.basis.z
\tif Input.is_key_pressed(KEY_A):
\t\tmove -= global_transform.basis.x
\tif Input.is_key_pressed(KEY_D):
\t\tmove += global_transform.basis.x
\tif Input.is_key_pressed(KEY_E):
\t\tmove += Vector3.UP
\tif Input.is_key_pressed(KEY_Q):
\t\tmove -= Vector3.UP
\tif move.length_squared() > 0.0001:
\t\tvar step := move.normalized() * move_speed * delta
\t\tif _orbit_mode:
\t\t\ttarget_center += step
\t\t\t_update_orbit_transform()
\t\telse:
\t\t\tglobal_position += step


func _update_orbit_transform() -> void:
\tvar cos_p := cos(_pitch)
\tvar offset := Vector3(
\t\tsin(_yaw) * cos_p,
\t\t-sin(_pitch),
\t\tcos(_yaw) * cos_p
\t) * orbit_distance
\tglobal_position = target_center + offset
\tlook_at(target_center, Vector3.UP)
'''


# ---------------------------------------------------------------------------
# Godot 4 `.tscn` & Project Validator
# ---------------------------------------------------------------------------
def validate_godot4_project(project_dir: str | Path) -> dict[str, Any]:
    """Validate Godot 4.3+ project structure, `.tscn` `gd_scene format=3` syntax, UIDs & resource references."""
    pdir = Path(project_dir)
    errors: list[str] = []
    warnings: list[str] = []

    proj_file = pdir / "project.godot"
    tscn_file = pdir / "scenes" / "main_showcase.tscn"
    if not proj_file.is_file():
        errors.append("Missing project.godot")
    if not tscn_file.is_file():
        errors.append("Missing scenes/main_showcase.tscn")
    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    proj_txt = proj_file.read_text(encoding="utf-8")
    if "config_version=5" not in proj_txt:
        errors.append("project.godot missing config_version=5 (Godot 4 format)")
    if 'run/main_scene="res://scenes/main_showcase.tscn"' not in proj_txt:
        errors.append("project.godot run/main_scene does not point to res://scenes/main_showcase.tscn")

    tscn_txt = tscn_file.read_text(encoding="utf-8")
    lines = tscn_txt.splitlines()
    if not lines:
        return {"passed": False, "errors": ["Empty main_showcase.tscn"], "warnings": warnings}

    # 1. Verify header `[gd_scene load_steps=N format=3 uid="uid://..."]`
    hdr_m = re.match(
        r'^\[gd_scene\s+load_steps=(\d+)\s+format=3\s+uid="(uid://[a-z0-9]{6,})"\s*\]$',
        lines[0].strip(),
    )
    if not hdr_m:
        errors.append(f"Invalid gd_scene header line: {lines[0]!r}")
        declared_load_steps = -1
        scene_uid = ""
    else:
        declared_load_steps = int(hdr_m.group(1))
        scene_uid = hdr_m.group(2)

    # 2. Parse ext_resource, sub_resource, and node declarations
    ext_ids: dict[str, dict[str, str]] = {}
    sub_ids: dict[str, str] = {}
    uids_seen: set[str] = {scene_uid} if scene_uid else set()
    nodes_found: list[tuple[str, str | None]] = []

    ext_re = re.compile(
        r'^\[ext_resource\s+type="([^"]+)"(?:\s+uid="(uid://[a-z0-9]+)")?\s+path="(res://[^"]+)"\s+id="([^"]+)"\s*\]$'
    )
    sub_re = re.compile(r'^\[sub_resource\s+type="([^"]+)"\s+id="([^"]+)"\s*\]$')
    node_re = re.compile(r'^\[node\s+name="([^"]+)"(?:\s+type="([^"]+)")?.*\]$')

    for ln_no, raw_ln in enumerate(lines[1:], 2):
        s = raw_ln.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[ext_resource"):
            m = ext_re.match(s)
            if not m:
                errors.append(f"Line {ln_no}: malformed ext_resource declaration: {s}")
                continue
            rtype, uid, rpath, rid = m.groups()
            if rid in ext_ids:
                errors.append(f"Line {ln_no}: duplicate ext_resource id '{rid}'")
            if uid:
                if uid in uids_seen:
                    errors.append(f"Line {ln_no}: duplicate uid '{uid}'")
                uids_seen.add(uid)
            rel_path = rpath[len("res://") :]
            if not (pdir / rel_path).is_file():
                errors.append(f"Line {ln_no}: ext_resource target missing on disk: {rpath}")
            ext_ids[rid] = {"type": rtype, "path": rpath, "uid": uid or ""}
        elif s.startswith("[sub_resource"):
            m = sub_re.match(s)
            if not m:
                errors.append(f"Line {ln_no}: malformed sub_resource declaration: {s}")
                continue
            stype, sid = m.groups()
            if sid in sub_ids:
                errors.append(f"Line {ln_no}: duplicate sub_resource id '{sid}'")
            sub_ids[sid] = stype
        elif s.startswith("[node"):
            m = node_re.match(s)
            if not m:
                errors.append(f"Line {ln_no}: malformed node declaration: {s}")
                continue
            nodes_found.append((m.group(1), m.group(2)))

    # 3. Verify `load_steps == len(ext_ids) + len(sub_ids) + 1` (Godot 4 convention)
    expected_steps = len(ext_ids) + len(sub_ids) + 1
    if declared_load_steps != expected_steps:
        errors.append(f"load_steps mismatch: declared {declared_load_steps}, expected {expected_steps}")

    # 4. Verify every ExtResource("...") & SubResource("...") reference resolves cleanly
    used_ext = set(re.findall(r'ExtResource\("([^"]+)"\)', tscn_txt))
    used_sub = set(re.findall(r'SubResource\("([^"]+)"\)', tscn_txt))
    for rid in sorted(used_ext):
        if rid not in ext_ids:
            errors.append(f'Unresolved ExtResource("{rid}")')
    for sid in sorted(used_sub):
        if sid not in sub_ids:
            errors.append(f'Unresolved SubResource("{sid}")')
    unused_ext = sorted(set(ext_ids) - used_ext)
    unused_sub = sorted(set(sub_ids) - used_sub)
    if unused_ext:
        warnings.append(f"Unused ext_resources: {unused_ext}")
    if unused_sub:
        warnings.append(f"Unused sub_resources: {unused_sub}")

    # 5. Check essential showcase nodes present
    node_names = {n[0] for n in nodes_found}
    for req_node in ("MainShowcase", "WorldEnvironment", "KeyLight", "Camera3D", "HeroAsset"):
        if req_node not in node_names:
            errors.append(f"Missing required scene node '{req_node}'")

    # 6. Check GDScript syntax basics
    gd_file = pdir / "scripts" / "orbit_walk_camera.gd"
    if not gd_file.is_file():
        errors.append("Missing scripts/orbit_walk_camera.gd")
    else:
        gd_txt = gd_file.read_text(encoding="utf-8")
        if not gd_txt.startswith("extends Camera3D"):
            errors.append("orbit_walk_camera.gd must extend Camera3D")
        for fn in ("func _ready()", "func _unhandled_input(", "func _process(", "AnimationPlayer"):
            if fn not in gd_txt:
                errors.append(f"orbit_walk_camera.gd missing expected symbol '{fn}'")

    return {
        "passed": len(errors) == 0,
        "project_dir": str(pdir),
        "scene_uid": scene_uid,
        "load_steps": declared_load_steps,
        "ext_resources": len(ext_ids),
        "sub_resources": len(sub_ids),
        "nodes": len(nodes_found),
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 1. Godot 4.3+ Project Exporter
# ---------------------------------------------------------------------------
def export_godot4_project(
    glb_path: str | Path,
    out_project_dir: str | Path,
    *,
    project_name: str | None = None,
    renderer: str = "forward_plus",  # "forward_plus" | "gl_compatibility"
    scene_kind: str = "auto",  # "auto" | "room" | "asset"
) -> dict[str, Any]:
    """Export a directly openable Godot 4.3+ studio showcase project for ANY Pocket3D `.glb`."""
    src_glb = Path(glb_path).resolve()
    if not src_glb.is_file():
        raise FileNotFoundError(f"Source GLB not found: {src_glb}")

    pdir = Path(out_project_dir)
    (pdir / "assets").mkdir(parents=True, exist_ok=True)
    (pdir / "scenes").mkdir(parents=True, exist_ok=True)
    (pdir / "scripts").mkdir(parents=True, exist_ok=True)

    # Audit source GLB for bounding box, dimensions, and animation clips
    qa = audit_glb(src_glb, check_grounding=False)
    geom = qa.get("geometry") or {}
    rig = qa.get("rigging") or {}
    dims = geom.get("dimensions_m") or [1.5, 1.5, 1.5]
    bb_min = geom.get("bbox_min_m") or [-0.75, 0.0, -0.75]
    bb_max = geom.get("bbox_max_m") or [0.75, 1.5, 0.75]
    anims = [a.get("name", "") for a in (rig.get("animations") or []) if a.get("name")]

    max_span = max(float(dims[0]), float(dims[1]), float(dims[2]), 0.5)
    is_room = (scene_kind == "room") or (scene_kind == "auto" and max_span >= 2.8)
    proj_title = project_name or f"Pocket3D_{src_glb.stem}"

    # Copy GLB into assets/
    dst_glb_name = src_glb.name
    dst_glb = pdir / "assets" / dst_glb_name
    shutil.copy2(src_glb, dst_glb)

    # Center + camera framing in Godot Y-up space (glTF is natively Y-up!)
    cx = 0.5 * (float(bb_min[0]) + float(bb_max[0]))
    cy = 0.5 * (float(bb_min[1]) + float(bb_max[1]))
    cz = 0.5 * (float(bb_min[2]) + float(bb_max[2]))
    radius = max(0.5 * math.sqrt(dims[0] ** 2 + dims[1] ** 2 + dims[2] ** 2), 0.35)
    orbit_dist = round(radius * (2.25 if is_room else 2.45), 4)
    cam_eye = (
        cx + orbit_dist * (0.64 if is_room else 0.40),
        cy + orbit_dist * (0.56 if is_room else 0.28),
        cz + orbit_dist * (0.64 if is_room else 0.88),
    )
    cam_xform = _look_at_transform3d(cam_eye, (cx, cy, cz))

    # Pick preferred default animation clip (`showcase_mix` > `explode_assemble` > first)
    default_clip = ""
    for pref in ("showcase_mix", "explode_assemble", "wave", "walk", "idle"):
        hit = next((c for c in anims if pref in c.lower()), None)
        if hit:
            default_clip = hit
            break
    if not default_clip and anims:
        default_clip = anims[0]

    # 1. Write `scripts/orbit_walk_camera.gd`
    gd_path = pdir / "scripts" / "orbit_walk_camera.gd"
    gd_path.write_text(
        _build_orbit_walk_gdscript(
            target_center=(cx, cy, cz),
            orbit_distance=orbit_dist,
            default_clip=default_clip,
            is_room=is_room,
        ),
        encoding="utf-8",
    )

    # 2. Write `project.godot` (Godot 4.3+ config_version=5)
    feat_rend = "Forward Plus" if renderer == "forward_plus" else "GL Compatibility"
    method_val = "forward_plus" if renderer == "forward_plus" else "gl_compatibility"
    project_godot = f'''; Engine configuration file.
; Generated by Pocket3D v11.1 Studio Project Exporter (Godot 4.3+)

config_version=5

[application]

config/name="{proj_title}"
config/description="Pocket3D v11.1 interactive 3D showcase exported from {dst_glb_name}"
run/main_scene="res://scenes/main_showcase.tscn"
config/features=PackedStringArray("4.3", "{feat_rend}")

[display]

window/size/viewport_width=1280
window/size/viewport_height=720
window/stretch/mode="canvas_items"

[rendering]

renderer/rendering_method="{method_val}"
anti_aliasing/quality/msaa_3d=2
lights_and_shadows/directional_shadow/soft_shadow_filter_quality=3
'''
    (pdir / "project.godot").write_text(project_godot, encoding="utf-8")

    # 3. Write `scenes/main_showcase.tscn` (strict gd_scene format=3)
    scene_uid = _make_godot_uid(f"scene:{proj_title}:{dst_glb_name}")
    glb_uid = _make_godot_uid(f"glb:{proj_title}:{dst_glb_name}")
    gd_uid = _make_godot_uid(f"gd:{proj_title}:orbit_walk_camera")

    key_xf = _look_at_transform3d((cx + radius * 1.8, cy + radius * 2.4, cz + radius * 1.6), (cx, cy, cz))
    fill_xf = _look_at_transform3d((cx - radius * 2.0, cy + radius * 1.1, cz + radius * 1.4), (cx, cy, cz))
    rim_xf = _look_at_transform3d((cx - radius * 0.4, cy + radius * 1.8, cz - radius * 2.2), (cx, cy, cz))

    # Optional subtle studio cyclorama pedestal ONLY for standalone character/prop assets (not rooms!)
    floor_block = ""
    n_sub = 3  # ProceduralSkyMaterial, Sky, Environment
    if not is_room:
        n_sub = 5  # + CylinderMesh + StandardMaterial3D
        ped_r = round(max(dims[0], dims[2]) * 1.35, 3)
        floor_block = f'''
[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.84, 0.85, 0.88, 1)
roughness = 0.72

[sub_resource type="CylinderMesh" id="CylinderMesh_pedestal"]
material = SubResource("StandardMaterial3D_floor")
top_radius = {ped_r:.3f}
bottom_radius = {ped_r * 1.04:.3f}
height = 0.04
radial_segments = 48
'''
        floor_node = '''
[node name="StudioPedestal" type="MeshInstance3D" parent="."]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -0.02, 0)
mesh = SubResource("CylinderMesh_pedestal")
'''
    else:
        floor_node = ""

    load_steps = 2 + n_sub + 1  # 2 ext_resources + n_sub sub_resources + 1
    # tonemap_mode = 3 (ACES) / 4 (AgX in Godot 4.3+; 3 ACES works universally across Godot 4.2–4.4!)
    tscn = f'''[gd_scene load_steps={load_steps} format=3 uid="{scene_uid}"]

[ext_resource type="PackedScene" uid="{glb_uid}" path="res://assets/{dst_glb_name}" id="1_hero"]
[ext_resource type="Script" uid="{gd_uid}" path="res://scripts/orbit_walk_camera.gd" id="2_cam"]

[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_1"]
sky_top_color = Color(0.68, 0.78, 0.90, 1)
sky_horizon_color = Color(0.86, 0.85, 0.84, 1)
ground_bottom_color = Color(0.24, 0.25, 0.28, 1)
ground_horizon_color = Color(0.76, 0.75, 0.74, 1)

[sub_resource type="Sky" id="Sky_1"]
sky_material = SubResource("ProceduralSkyMaterial_1")

[sub_resource type="Environment" id="Environment_1"]
background_mode = 2
sky = SubResource("Sky_1")
ambient_light_source = 3
ambient_light_energy = 0.65
tonemap_mode = 3
tonemap_exposure = 1.05
ssao_enabled = true
sdfgi_enabled = false
glow_enabled = true
glow_intensity = 0.25
{floor_block}
[node name="MainShowcase" type="Node3D"]

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_1")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
transform = {key_xf}
light_color = Color(1, 0.96, 0.90, 1)
light_energy = 1.45
shadow_enabled = true
shadow_bias = 0.03

[node name="FillLight" type="DirectionalLight3D" parent="."]
transform = {fill_xf}
light_color = Color(0.78, 0.87, 1, 1)
light_energy = 0.55
shadow_enabled = false

[node name="RimLight" type="DirectionalLight3D" parent="."]
transform = {rim_xf}
light_color = Color(1, 0.89, 0.76, 1)
light_energy = 0.45
shadow_enabled = false
{floor_node}
[node name="HeroAsset" parent="." instance=ExtResource("1_hero")]

[node name="Camera3D" type="Camera3D" parent="."]
transform = {cam_xform}
current = true
fov = {38.0 if is_room else 42.0:.1f}
near = 0.05
far = {max(120.0, radius * 30.0):.1f}
script = ExtResource("2_cam")
'''
    (pdir / "scenes" / "main_showcase.tscn").write_text(tscn, encoding="utf-8")

    # 4. Write `README_IMPORT.md`
    clips_md = ", ".join(f"`{c}`" for c in anims) if anims else "*None (static multi-mesh PBR scene)*"
    readme = f'''# {proj_title} — Godot 4.3+ Studio Showcase Project

Exported automatically by **Pocket3D v11.1** (`src/scene_3d/engine_project_exporter.py`).

## Quick Open (Godot 4.3+)
1. Open **Godot 4.3+** Project Manager → **Import** → select `project.godot` in this folder.
2. Godot automatically imports `assets/{dst_glb_name}` with all embedded PBR textures and animations.
3. Press **F5** (Run Project) or open `scenes/main_showcase.tscn`.

## Asset Summary
- **Source GLB:** `assets/{dst_glb_name}` (`{qa.get("file_mb", 0)} MB`, `{geom.get("mesh_count", 0)}` meshes, `{geom.get("faces", 0):,}` faces)
- **Dimensions (m):** `{dims[0]:.3f} × {dims[1]:.3f} × {dims[2]:.3f}`
- **Embedded Textures:** `{qa.get("materials", {}).get("embedded_images", 0)}` images (`baseColor={qa.get("materials", {}).get("baseColorTexture_count", 0)}`, `metallicRoughness={qa.get("materials", {}).get("metallicRoughnessTexture_count", 0)}`, `normal={qa.get("materials", {}).get("normalTexture_count", 0)}`)
- **Rigging / Animations:** `{rig.get("joint_count", 0)}` joints | Clips: {clips_md}

## Interactive Controls (`scripts/orbit_walk_camera.gd`)
| Key / Input | Action |
| :--- | :--- |
| **Mouse Drag (LMB/RMB)** | Orbit around showcase target / Look around |
| **Mouse Wheel** | Zoom in / out |
| **W / A / S / D + Q / E** | Pan target (Orbit mode) or Free-Fly Walk |
| **Space** | Toggle **Orbit** ↔ **Free-Walk** camera mode |
| **Tab** | Cycle embedded `AnimationPlayer` clips (loops automatically) |
| **R** | Reset camera to default studio framing |
'''
    (pdir / "README_IMPORT.md").write_text(readme, encoding="utf-8")

    # 5. Run built-in strict `.tscn` & project validation!
    val = validate_godot4_project(pdir)
    return {
        "ok": bool(val["passed"]),
        "project_name": proj_title,
        "project_dir": str(pdir),
        "renderer": renderer,
        "scene_kind": "room" if is_room else "asset",
        "asset_glb": str(dst_glb),
        "animations": anims,
        "default_clip": default_clip,
        "validation": val,
    }


# ---------------------------------------------------------------------------
# 2. Editable Blender `.blend` Studio Packager + Headless Reload & Preview QA
# ---------------------------------------------------------------------------
def export_editable_blend(
    glb_path: str | Path,
    out_blend_path: str | Path,
    *,
    preview_png_path: str | Path | None = None,
    scene_kind: str = "auto",  # "auto" | "room" | "asset"
    mood: str = "daylight",  # "daylight" | "cozy" | "gamer"
    samples: int = 32,
    res: int = 768,
    pose_clip: str | None = None,
    pose_frame: int = 12,
) -> dict[str, Any]:
    """Package any `.glb` into an editable Cycles AgX `.blend` with organized collections, packed textures & reload check."""
    src_glb = Path(glb_path).resolve()
    if not src_glb.is_file():
        raise FileNotFoundError(f"Source GLB not found: {src_glb}")
    if not SAND3D_PYTHON.is_file():
        raise RuntimeError(f"Blender venv python missing: {SAND3D_PYTHON}")

    out_blend = Path(out_blend_path).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    out_png = Path(preview_png_path).resolve() if preview_png_path else out_blend.with_name(f"{out_blend.stem}_preview.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    script = r'''
import json, math, sys, time
from pathlib import Path
import bpy
from mathutils import Vector

sys.path.insert(0, "/Volumes/A/AI Workshop II/src")
from scene_3d.render_isometric_room import MOOD_PRESETS, point_at

src_glb = Path(sys.argv[1])
out_blend = Path(sys.argv[2])
out_png = Path(sys.argv[3])
scene_kind = sys.argv[4]
mood = sys.argv[5]
samples = int(sys.argv[6])
res = int(sys.argv[7])
pose_clip = sys.argv[8]
pose_frame = int(sys.argv[9])

t0 = time.monotonic()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Create clean organized studio collections
col_model = bpy.data.collections.new("01_Scene_Or_Model")
col_lights = bpy.data.collections.new("02_Studio_Lighting")
col_cams = bpy.data.collections.new("03_Cameras")
scene.collection.children.link(col_model)
scene.collection.children.link(col_lights)
scene.collection.children.link(col_cams)

# Import GLB
before = set(scene.objects)
bpy.ops.import_scene.gltf(filepath=str(src_glb))
added = [o for o in scene.objects if o not in before]

# Strip hidden glTF_not_exported helper meshes (e.g. Icosphere) & stray cameras/lights
kept = []
for o in added:
    cnames = [c.name.lower() for c in o.users_collection]
    if o.type in ("CAMERA", "LIGHT") or any("gltf_not_exported" in cn for cn in cnames):
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    # Move cleanly into 01_Scene_Or_Model collection
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col_model.objects.link(o)
    kept.append(o)

# Remove empty glTF_not_exported collection if Blender created it
for c in list(bpy.data.collections):
    if "gltf_not_exported" in c.name.lower() and len(c.objects) == 0:
        bpy.data.collections.remove(c)

# If animated armature is present, set clean active action + timeline range so artists can hit Space to play!
armatures = [o for o in kept if o.type == "ARMATURE"]
actions = [a.name for a in bpy.data.actions]
active_action = None
if armatures and actions:
    arm = armatures[0]
    chosen = None
    if pose_clip:
        for a in bpy.data.actions:
            if pose_clip.lower() in a.name.lower():
                chosen = a
                break
    if chosen is None:
        for pref in ("showcase_mix", "wave", "walk", "idle"):
            chosen = next((a for a in bpy.data.actions if pref in a.name.lower()), None)
            if chosen:
                break
    if chosen is None:
        chosen = bpy.data.actions[0]
    if arm.animation_data is None:
        arm.animation_data_create()
    for tr in arm.animation_data.nla_tracks:
        tr.mute = True
    arm.animation_data.action = chosen
    f0, f1 = chosen.frame_range
    scene.frame_start = int(round(f0))
    scene.frame_end = max(int(round(f1)), int(round(f0)) + 1)
    scene.frame_set(min(max(pose_frame, scene.frame_start), scene.frame_end))
    active_action = chosen.name

bpy.context.view_layer.update()

# Measure exact evaluated mesh bounds
deps = bpy.context.evaluated_depsgraph_get()
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
meshes = [o for o in kept if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
if not meshes:
    raise RuntimeError("Imported GLB has zero valid meshes")
for m in meshes:
    ev = m.evaluated_get(deps)
    me = ev.to_mesh()
    mw = m.matrix_world
    step = max(1, len(me.vertices) // 8000)
    for vi in range(0, len(me.vertices), step):
        wc = mw @ me.vertices[vi].co
        mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
        maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)
    ev.to_mesh_clear()

dims = maxs - mins
center = (mins + maxs) * 0.5
radius = max(dims.length * 0.5, 0.25)
is_room = (scene_kind == "room") or (scene_kind == "auto" and max(dims.x, dims.y, dims.z) >= 2.8)

# Add clean matte studio floor disc for standalone character/prop assets
if not is_room:
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=max(dims.x, dims.y) * 1.45, depth=0.03, location=(center.x, center.y, mins.z - 0.015))
    disc = bpy.context.active_object
    disc.name = "Studio_Floor_Pedestal"
    for c in list(disc.users_collection):
        c.objects.unlink(disc)
    col_model.objects.link(disc)
    mat_fl = bpy.data.materials.new("StudioFloorMat")
    mat_fl.use_nodes = True
    bsdf = mat_fl.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.86, 0.87, 0.90, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.72
    disc.data.materials.append(mat_fl)

# Configure Cycles AgX Color Management
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.025
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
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
scene.view_settings.exposure = 0.14

# Studio World with Camera-Ray separation
preset = MOOD_PRESETS.get(mood, MOOD_PRESETS["daylight"])
world = bpy.data.worlds.new("Pocket3D_StudioWorld")
scene.world = world
world.use_nodes = True
nt = world.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputWorld")
mix_n = nt.nodes.new("ShaderNodeMixShader")
lp_n = nt.nodes.new("ShaderNodeLightPath")
bg_l = nt.nodes.new("ShaderNodeBackground")
bg_l.inputs[0].default_value = (*preset["bg"], 1.0)
bg_l.inputs[1].default_value = preset["world_strength"]
bg_c = nt.nodes.new("ShaderNodeBackground")
bg_c.inputs[0].default_value = (*preset["bg"], 1.0)
bg_c.inputs[1].default_value = 1.0
nt.links.new(lp_n.outputs["Is Camera Ray"], mix_n.inputs["Fac"])
nt.links.new(bg_l.outputs["Background"], mix_n.inputs[1])
nt.links.new(bg_c.outputs["Background"], mix_n.inputs[2])
nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])

# 3-Point Studio Area Lights inside 02_Studio_Lighting
r2 = max(radius * radius, 0.5)
for lname, loc, col, energy, sz in [
    ("KeySun", center + Vector((2.2, -1.8, 2.8)) * radius, preset["key_color"], preset["key_energy"] * r2 * 0.28, radius * 1.35),
    ("FillBounce", center + Vector((-2.4, -2.0, 1.5)) * radius, preset["fill_color"], preset["fill_energy"] * r2 * 0.26, radius * 2.0),
    ("WarmRim", center + Vector((0.8, 2.4, 2.2)) * radius, preset["rim_color"], preset["rim_energy"] * r2 * 0.25, radius * 1.6),
]:
    ld = bpy.data.lights.new(lname, type="AREA")
    ld.color = col
    ld.energy = energy
    ld.size = sz
    lo = bpy.data.objects.new(lname, ld)
    lo.location = loc
    point_at(lo, center)
    col_lights.objects.link(lo)

# Cameras inside 03_Cameras (Hero Cam + Secondary Perspective/Iso Cam)
if is_room:
    cam_d = bpy.data.cameras.new("IsoHeroCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = radius * 2.15
    cam_d.clip_start = 0.05
    cam_d.clip_end = max(200.0, radius * 20.0)
    cam_o = bpy.data.objects.new("IsoHeroCam", cam_d)
    cam_o.location = center + Vector((1.0, -1.0, 0.84)).normalized() * (radius * 4.2)
    point_at(cam_o, center - Vector((0.0, 0.0, radius * 0.04)))
else:
    cam_d = bpy.data.cameras.new("HeroCam_34")
    cam_d.type = "PERSP"
    cam_d.lens = 55.0
    cam_d.clip_start = 0.02
    cam_d.clip_end = max(100.0, radius * 25.0)
    cam_o = bpy.data.objects.new("HeroCam_34", cam_d)
    cam_o.location = center + Vector((0.95, -2.2, 0.65)).normalized() * (radius * 3.1)
    point_at(cam_o, center)
col_cams.objects.link(cam_o)
scene.camera = cam_o

# Pack ALL external/embedded PBR images inside the .blend so it is 100% self-contained!
try:
    bpy.ops.file.pack_all()
except Exception:
    pass
for im in bpy.data.images:
    try:
        if im.packed_file is None and im.has_data:
            im.pack()
    except Exception:
        pass

bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
build_s = round(time.monotonic() - t0, 2)

# HEADLESS RELOAD VERIFICATION: re-open saved .blend cleanly from scratch & render Cycles AgX preview!
t_rel = time.monotonic()
bpy.ops.wm.open_mainfile(filepath=str(out_blend))
rel_scene = bpy.context.scene
rel_cols = sorted(c.name for c in rel_scene.collection.children)
rel_meshes = [o for o in rel_scene.objects if o.type == "MESH"]
rel_armatures = [o for o in rel_scene.objects if o.type == "ARMATURE"]
rel_packed_imgs = sum(1 for im in bpy.data.images if im.packed_file is not None)
rel_total_imgs = len(bpy.data.images)
rel_vt = str(rel_scene.view_settings.view_transform)
rel_engine = str(rel_scene.render.engine)

rel_scene.render.filepath = str(out_png)
bpy.ops.render.render(write_still=True)
ren_s = round(time.monotonic() - t_rel, 2)

print("__BLEND_EXPORT__" + json.dumps({
    "ok": True,
    "blend_path": str(out_blend),
    "blend_bytes": out_blend.stat().st_size if out_blend.is_file() else 0,
    "preview_png": str(out_png),
    "scene_kind": "room" if is_room else "asset",
    "collections": rel_cols,
    "reload_verified": True,
    "render_engine": rel_engine,
    "view_transform": rel_vt,
    "mesh_count": len(rel_meshes),
    "armature_count": len(rel_armatures),
    "actions": sorted(a.name for a in bpy.data.actions),
    "active_action": active_action,
    "packed_images": rel_packed_imgs,
    "total_images": rel_total_imgs,
    "build_seconds": build_s,
    "reload_and_render_seconds": ren_s,
}, ensure_ascii=False))
'''
    proc = subprocess.run(
        [
            str(SAND3D_PYTHON), "-c", script,
            str(src_glb), str(out_blend), str(out_png),
            scene_kind, mood, str(samples), str(res),
            pose_clip or "", str(int(pose_frame)),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__BLEND_EXPORT__"):
            return json.loads(line[len("__BLEND_EXPORT__") :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-10:]
    return {"ok": False, "error": " | ".join(tail) or f"Exit {proc.returncode}"}


def export_studio_bundle(
    glb_path: str | Path,
    out_dir: str | Path,
    *,
    name: str,
    scene_kind: str = "auto",
    mood: str = "daylight",
    samples: int = 32,
    res: int = 768,
    pose_clip: str | None = None,
    pose_frame: int = 12,
) -> dict[str, Any]:
    """Export BOTH a validated Godot 4.3+ project AND a reload-verified packed `.blend` for one asset."""
    base = Path(out_dir) / name
    godot_res = export_godot4_project(
        glb_path,
        base / "godot4_project",
        project_name=f"Pocket3D_{name}",
        scene_kind=scene_kind,
    )
    blend_res = export_editable_blend(
        glb_path,
        base / "blender_studio" / f"{name}.blend",
        preview_png_path=base / "blender_studio" / f"{name}_preview.png",
        scene_kind=scene_kind,
        mood=mood,
        samples=samples,
        res=res,
        pose_clip=pose_clip,
        pose_frame=pose_frame,
    )
    return {
        "name": name,
        "source_glb": str(Path(glb_path).resolve()),
        "ok": bool(godot_res.get("ok") and blend_res.get("ok")),
        "godot4": godot_res,
        "blender": blend_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D v11.1 Godot 4 (.tscn) & Editable Blender (.blend) Exporter")
    ap.add_argument("--glb", type=Path, required=True)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "v11_engine_exports")
    ap.add_argument("--kind", choices=["auto", "room", "asset"], default="auto")
    ap.add_argument("--mood", choices=["daylight", "cozy", "gamer"], default="daylight")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--pose-clip", type=str, default=None)
    ap.add_argument("--pose-frame", type=int, default=12)
    ap.add_argument("--godot-only", action="store_true")
    args = ap.parse_args()

    nm = args.name or args.glb.stem
    if args.godot_only:
        res = export_godot4_project(args.glb, args.out_dir / nm / "godot4_project", project_name=f"Pocket3D_{nm}", scene_kind=args.kind)
    else:
        res = export_studio_bundle(
            args.glb,
            args.out_dir,
            name=nm,
            scene_kind=args.kind,
            mood=args.mood,
            samples=args.samples,
            res=args.res,
            pose_clip=args.pose_clip,
            pose_frame=args.pose_frame,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
