"""Pocket3D v11.1 — Auto Showcase Demo Reel & Turntable Video Engine (Blender Cycles AgX + ffmpeg + macOS TTS).

Inspired by MIT ``Moh4696/open-3d-skills`` (``render-reel`` / ``frame-capture``).
Deterministic, zero-CUDA, 100% local video reel generator on MacBook Air M4 16 GB:

  - Renders 4 crisp **Blender 5.2.5 LTS Cycles AgX** chapters with persistent scene data:
      1. **Ch 1 (0–4s):** ``E24`` 6K High→Low Normal-Baked PBR Vespa 360° studio turntable.
      2. **Ch 2 (4–8s):** ``E27`` Exploded-View PBR Vespa live ``explode_assemble`` reel.
      3. **Ch 3 (8–12s):** ``E25`` Garage v2 + Vespa PBR Hero-in-Room Fusion isometric sweep.
      4. **Ch 4 (12–18s):** ``E27`` Rigged Robot Hero ``showcase_mix`` (``idle → walk → run → wave``).
  - Composites crisp PIL broadcast lower-third chapter title bars (TrueType Helvetica/Arial)
    and upscales smoothly to ``1280×720`` @ ``24 fps``.
  - Optional offline Thai narration via macOS ``say`` (``Kanya`` voice, synced cleanly to chapter
    cues via ``ffmpeg`` ``adelay`` + ``amix``) muxed into H.264 (``libx264``, ``yuv420p``,
    ``+faststart``) + AAC ``.mp4`` (`<= 12 MB`).
  - Produces an 8-frame visual QA storyboard (``reel_storyboard_qa.png``, 2 frames/chapter)
    and structured ``reel_manifest.json`` verified with ``ffprobe``.

Cross-venv safe:
  - Pure-Python chapter planner, lower-third compositor, ffprobe verifier, and subprocess
    dispatcher import cleanly under ``/tmp python -I`` on both ``mesh3d`` (py3.11) and
    ``sand3d-bpy`` (py3.13) with zero eager ``bpy`` imports!
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parents[1]
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

DEFAULT_BPY_PYTHON = _REPO_ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"


@dataclass
class ReelChapterSpec:
    """Single showcase chapter specification in the demo reel."""

    chapter_id: str
    index: int
    title: str
    subtitle: str
    badge: str
    glb_path: str
    mode: str  # "turntable" | "animation_static_cam" | "isometric_sweep" | "animation_orbit"
    duration_sec: float
    clip_name: str | None = None
    anim_start_frame: int = 0
    anim_end_frame: int = 90
    camera_dir: tuple[float, float, float] = (0.72, -0.74, 0.34)
    cam_dist_mult: float = 2.85
    sweep_deg: float = 360.0
    is_room_scene: bool = False
    narration_th: str = ""


def default_v11_chapters(repo_root: Path | None = None) -> list[ReelChapterSpec]:
    """Return the canonical 4-chapter Pocket3D v11 Showcase Demo Reel specification (18.0s)."""
    root = repo_root or _REPO_ROOT
    return [
        ReelChapterSpec(
            chapter_id="ch1_e24_retopo_vespa",
            index=1,
            title="E24: 6K Game-Ready PBR Retopology",
            subtitle="55K -> 5,998 faces (-89.1%) | High->Low 2048px Normal + ORM Bake | Cycles AgX",
            badge="CH 1 / 4  |  E24 RETOPO",
            glb_path=str(root / "results/e24_retopo_triposg_pbr/retopo/vespa_retopo_baked_6k.glb"),
            mode="turntable",
            duration_sec=4.0,
            camera_dir=(0.76, -0.66, 0.28),
            cam_dist_mult=3.75,
            sweep_deg=360.0,
            is_room_scene=False,
            narration_th="บทที่หนึ่ง รีโทโพโลยีเวสป้าหกพันโพลีกอน พร้อมเบกนอร์มอลแมปพีบีอาร์",
        ),
        ReelChapterSpec(
            chapter_id="ch2_e27_exploded_vespa",
            index=2,
            title="E27: Interactive Exploded-View Assembly",
            subtitle="5 Multi-Mesh PBR Parts | Zero-Overlap Radial/Axial Disassembly | 3.0s Loop",
            badge="CH 2 / 4  |  E27 EXPLODED",
            glb_path=str(root / "web/assets/v11_public/e27_vespa_exploded.glb"),
            mode="animation_orbit",
            duration_sec=4.0,
            clip_name="explode_assemble",
            anim_start_frame=0,
            anim_end_frame=90,
            camera_dir=(0.76, -0.65, 0.34),
            cam_dist_mult=3.70,
            sweep_deg=30.0,
            is_room_scene=False,
            narration_th="บทที่สอง แยกชิ้นส่วนเวสป้าห้าชิ้นแบบอัตโนมัติ ไม่ทับซ้อนกัน",
        ),
        ReelChapterSpec(
            chapter_id="ch3_e25_garage_fusion",
            index=3,
            title="E25: Track A -> Track B Hero Room Fusion",
            subtitle="Garage v2 + AI Vespa PBR | Orient-Anything +40.7 deg | 0 Collisions",
            badge="CH 3 / 4  |  E25 FUSION",
            glb_path=str(root / "web/assets/v11_public/e25_garage_vespa_fusion.glb"),
            mode="isometric_sweep",
            duration_sec=4.0,
            camera_dir=(0.72, -0.72, 0.56),
            cam_dist_mult=2.45,
            sweep_deg=24.0,
            is_room_scene=True,
            narration_th="บทที่สาม นำเวสป้าไปวางในฉากโรงรถไอโซเมตริกอัตโนมัติ ไร้การชน",
        ),
        ReelChapterSpec(
            chapter_id="ch4_e27_robot_locomotion",
            index=4,
            title="E27: 21-Bone Auto-Rig & Quaternion-SLERP Mix",
            subtitle="showcase_mix (idle -> walk -> run -> wave) | minZ = 0.000m Grounded | 0 CUDA",
            badge="CH 4 / 4  |  E27 MOTION",
            glb_path=str(root / "web/assets/v11_public/e27_robot_locomotion_mix.glb"),
            mode="animation_orbit",
            duration_sec=6.0,
            clip_name="showcase_mix",
            anim_start_frame=0,
            anim_end_frame=180,
            camera_dir=(0.56, -0.83, 0.20),
            cam_dist_mult=4.45,
            sweep_deg=26.0,
            is_room_scene=False,
            narration_th="บทที่สี่ ใส่กระดูกหุ่นยนต์อัตโนมัติ เคลื่อนไหวครบทุกท่า เดิน วิ่ง และโบกมือ",
        ),
    ]


def _resolve_bpy_python() -> Path | None:
    env_p = os.environ.get("POCKET3D_BPY_PYTHON")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    if DEFAULT_BPY_PYTHON.is_file():
        return DEFAULT_BPY_PYTHON
    return None


def _has_bpy_in_process() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except Exception:
        return False


def _load_font(size: int, *, bold: bool = False) -> Any:
    from PIL import ImageFont

    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def composite_lower_third(
    frame_path: Path,
    out_path: Path,
    *,
    title: str,
    subtitle: str,
    badge: str,
    progress_frac: float,
    out_size: tuple[int, int] = (1280, 720),
) -> None:
    """Upscale rendered frame cleanly to 1280x720 and draw broadcast-grade lower-third HUD."""
    from PIL import Image, ImageDraw

    im = Image.open(frame_path).convert("RGBA")
    if im.size != out_size:
        im = im.resize(out_size, Image.Resampling.LANCZOS)
    w, h = im.size

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left clean Pocket3D watermark pill
    f_badge = _load_font(16, bold=True)
    f_brand = _load_font(15, bold=True)
    f_title = _load_font(26, bold=True)
    f_sub = _load_font(17, bold=False)

    draw.rounded_rectangle([26, 22, 344, 54], radius=8, fill=(14, 18, 28, 205), outline=(72, 180, 148, 220), width=1)
    draw.text((40, 29), "Pocket3D v11  |  Local M4 16 GB (0 CUDA)", font=f_brand, fill=(238, 245, 255, 255))

    # Top-right chapter badge pill
    tb = draw.textbbox((0, 0), badge, font=f_badge)
    bw = (tb[2] - tb[0]) + 28
    draw.rounded_rectangle([w - bw - 26, 22, w - 26, 54], radius=8, fill=(18, 28, 44, 215), outline=(92, 198, 255, 220), width=1)
    draw.text((w - bw - 12, 29), badge, font=f_badge, fill=(120, 228, 255, 255))

    # Broadcast lower-third bar
    bar_top = h - 98
    draw.rectangle([0, bar_top, w, h], fill=(12, 16, 24, 215))
    draw.rectangle([0, bar_top, 6, h], fill=(64, 214, 162, 255))  # Emerald accent stripe
    draw.text((28, bar_top + 14), title, font=f_title, fill=(246, 250, 255, 255))
    draw.text((28, bar_top + 50), subtitle, font=f_sub, fill=(186, 204, 226, 255))

    # Bottom chapter progress bar
    bar_y = h - 6
    draw.rectangle([0, bar_y, w, h], fill=(32, 40, 56, 255))
    fill_w = max(4, int(round(w * max(0.0, min(1.0, progress_frac)))))
    draw.rectangle([0, bar_y, fill_w, h], fill=(64, 214, 162, 255))

    comp = Image.alpha_composite(im, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp.save(out_path, quality=95)


def probe_video_ffprobe(video_path: Path | str) -> dict[str, Any]:
    """Run ``ffprobe`` to verify codec, resolution, fps, duration, and audio streams."""
    p = Path(video_path)
    if not p.is_file():
        return {"ok": False, "error": f"Video not found: {p}"}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip()}
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {})

    fps_val = 0.0
    if v_stream and v_stream.get("r_frame_rate"):
        num, _, den = str(v_stream["r_frame_rate"]).partition("/")
        if den and float(den) > 0:
            fps_val = round(float(num) / float(den), 3)

    return {
        "ok": v_stream is not None,
        "file_bytes": p.stat().st_size,
        "file_mb": round(p.stat().st_size / (1024 * 1024), 3),
        "duration_sec": round(float(fmt.get("duration", 0.0)), 3),
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "pix_fmt": v_stream.get("pix_fmt") if v_stream else None,
        "width": int(v_stream.get("width", 0)) if v_stream else 0,
        "height": int(v_stream.get("height", 0)) if v_stream else 0,
        "fps": fps_val,
        "nb_frames": int(v_stream.get("nb_frames", 0)) if (v_stream and str(v_stream.get("nb_frames", "")).isdigit()) else 0,
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_sample_rate": int(a_stream.get("sample_rate", 0)) if (a_stream and a_stream.get("sample_rate")) else 0,
    }


def synthesize_thai_narration_track(
    chapters: list[ReelChapterSpec],
    out_wav: Path,
    *,
    voice: str = "Kanya",
    speech_rate_wpm: int = 215,
) -> dict[str, Any]:
    """Synthesize per-chapter offline Thai narration via macOS ``say`` and align to chapter starts."""
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not say_bin or not ffmpeg_bin:
        return {"ok": False, "reason": "say or ffmpeg unavailable"}

    total_dur = sum(ch.duration_sec for ch in chapters)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        wav_entries: list[tuple[Path, float]] = []
        cursor_sec = 0.0
        for ch in chapters:
            text = ch.narration_th.strip()
            if text:
                aiff_p = td_p / f"{ch.chapter_id}.aiff"
                wav_p = td_p / f"{ch.chapter_id}.wav"
                proc = subprocess.run(
                    [say_bin, "-v", voice, "-r", str(speech_rate_wpm), "-o", str(aiff_p), text],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0 and aiff_p.is_file():
                    # Trim to fit cleanly inside chapter window (max duration_sec - 0.15s)
                    max_seg = max(0.5, ch.duration_sec - 0.15)
                    subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-v", "error", "-i", str(aiff_p),
                            "-t", f"{max_seg:.3f}",
                            "-af", f"afade=t=out:st={max(0.1, max_seg - 0.18):.3f}:d=0.15",
                            "-ar", "44100", "-ac", "1", str(wav_p),
                        ],
                        check=True,
                        timeout=30,
                    )
                    wav_entries.append((wav_p, cursor_sec + 0.12))
            cursor_sec += ch.duration_sec

        if not wav_entries:
            return {"ok": False, "reason": "no chapter narration synthesized"}

        # Mix all chapter narration clips onto a silent bed of exact total_dur
        cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-t", f"{total_dur:.3f}", "-i", "anullsrc=r=44100:cl=mono",
        ]
        for wp, _ in wav_entries:
            cmd.extend(["-i", str(wp)])
        filters = []
        mix_inputs = ["[0:a]"]
        for idx, (_wp, start_s) in enumerate(wav_entries, start=1):
            ms = int(round(start_s * 1000.0))
            filters.append(f"[{idx}:a]adelay={ms}|{ms},volume=1.15[a{idx}]")
            mix_inputs.append(f"[a{idx}]")
        filters.append(f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,alimiter=limit=0.95[outa]")
        cmd.extend(["-filter_complex", ";".join(filters), "-map", "[outa]", "-ar", "44100", "-ac", "1", str(out_wav)])
        subprocess.run(cmd, check=True, timeout=60)
        return {
            "ok": out_wav.is_file(),
            "voice": voice,
            "chapters_narrated": len(wav_entries),
            "duration_sec": round(total_dur, 3),
            "wav_path": str(out_wav),
        }


# ---------------------------------------------------------------------------
# Blender 5.2.5 LTS Cycles AgX Chapter Frame Renderer
# ---------------------------------------------------------------------------
def _blender_render_chapter_frames(
    ch: ReelChapterSpec,
    frames_dir: Path,
    *,
    render_fps: int = 12,
    samples: int = 8,
    render_res: tuple[int, int] = (960, 540),
    out_res: tuple[int, int] = (1280, 720),
    global_frame_offset: int = 0,
    total_reel_frames: int = 216,
) -> dict[str, Any]:
    """Render one chapter's Cycles AgX sequence and return paths + timing stats."""
    import bpy
    from mathutils import Matrix, Vector

    t0 = time.monotonic()
    glb_p = Path(ch.glb_path)
    if not glb_p.is_file():
        raise FileNotFoundError(f"Chapter {ch.chapter_id} input GLB missing: {glb_p}")

    n_frames = max(2, int(round(ch.duration_sec * render_fps)))
    frames_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(6, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.render.use_persistent_data = True
    scene.render.fps = 30
    scene.render.resolution_x = render_res[0]
    scene.render.resolution_y = render_res[1]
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
    scene.view_settings.exposure = -0.25 if ch.is_room_scene else -0.30

    # Clean studio world (warm-neutral backdrop for rooms, bright studio cyclorama for standalone assets)
    world = bpy.data.worlds.new("ReelStudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    mix_n = nt.nodes.new("ShaderNodeMixShader")
    lp_n = nt.nodes.new("ShaderNodeLightPath")
    bg_l = nt.nodes.new("ShaderNodeBackground")
    bg_c = nt.nodes.new("ShaderNodeBackground")
    if ch.is_room_scene:
        bg_l.inputs[0].default_value = (0.90, 0.92, 0.96, 1.0)
        bg_l.inputs[1].default_value = 0.55
        bg_c.inputs[0].default_value = (0.14, 0.17, 0.23, 1.0)
        bg_c.inputs[1].default_value = 1.0
    else:
        bg_l.inputs[0].default_value = (0.88, 0.90, 0.95, 1.0)
        bg_l.inputs[1].default_value = 0.34
        bg_c.inputs[0].default_value = (0.91, 0.92, 0.95, 1.0)
        bg_c.inputs[1].default_value = 1.0
    nt.links.new(lp_n.outputs["Is Camera Ray"], mix_n.inputs["Fac"])
    nt.links.new(bg_l.outputs["Background"], mix_n.inputs[1])
    nt.links.new(bg_c.outputs["Background"], mix_n.inputs[2])
    nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])

    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    # Exclude Blender glTF importer's hidden helper Icosphere (`glTF_not_exported`)
    meshes = [
        o
        for o in scene.objects
        if o.type == "MESH"
        and o.visible_get()
        and not o.hide_render
        and not any("gltf_not_exported" in c.name.lower() for c in o.users_collection)
    ]
    if not meshes:
        raise RuntimeError(f"No visible meshes imported from {glb_p}")

    # Activate requested animation cleanly (handles both Node NLA animations & Armature Slotted Actions!)
    if ch.clip_name:
        for o in scene.objects:
            if o.animation_data:
                matched_tr = None
                for tr in o.animation_data.nla_tracks:
                    if tr.name == ch.clip_name or any(s.action and s.action.name.startswith(ch.clip_name) for s in tr.strips):
                        matched_tr = tr
                        break
                if matched_tr is not None:
                    o.animation_data.action = None
                    for tr in o.animation_data.nla_tracks:
                        tr.mute = (tr != matched_tr)
                elif len(o.animation_data.nla_tracks) > 0:
                    o.animation_data.action = None
                    for idx, tr in enumerate(o.animation_data.nla_tracks):
                        tr.mute = (idx != 0)
                else:
                    for act in bpy.data.actions:
                        if act.name == ch.clip_name or act.name.startswith(ch.clip_name):
                            o.animation_data.action = act
                            if hasattr(act, "slots") and len(act.slots) > 0:
                                try:
                                    o.animation_data.action_slot = act.slots[0]
                                except Exception:
                                    pass
                            break

    # Measure union bounds across rest & midpoint frame (so exploded views stay 100% framed!)
    def _eval_bounds(fnum: int) -> tuple[Vector, Vector]:
        scene.frame_set(fnum)
        dg = bpy.context.evaluated_depsgraph_get()
        mn = Vector((1e9, 1e9, 1e9))
        mx = Vector((-1e9, -1e9, -1e9))
        for o in meshes:
            eo = o.evaluated_get(dg)
            me = eo.to_mesh()
            for v in me.vertices:
                wc = eo.matrix_world @ v.co
                mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
                mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
            eo.to_mesh_clear()
        return mn, mx

    mn0, mx0 = _eval_bounds(ch.anim_start_frame)
    if ch.clip_name and ch.anim_end_frame > ch.anim_start_frame:
        mid_f = int(round(0.5 * (ch.anim_start_frame + ch.anim_end_frame)))
        mn1, mx1 = _eval_bounds(mid_f)
        u_min = Vector((min(mn0.x, mn1.x), min(mn0.y, mn1.y), min(mn0.z, mn1.z)))
        u_max = Vector((max(mx0.x, mx1.x), max(mx0.y, mx1.y), max(mx0.z, mx1.z)))
    else:
        u_min, u_max = mn0, mx0

    center = (u_min + u_max) * 0.5
    # Aim slightly LOWER than vertical center so subject sits slightly HIGHER in frame above the 98px lower-third!
    target = Vector((center.x, center.y, center.z - 0.14 * (u_max.z - u_min.z)))
    radius = max((u_max - u_min).length * 0.5, 1e-3)

    if not ch.is_room_scene:
        bpy.ops.mesh.primitive_plane_add(size=radius * 12.0, location=(center.x, center.y, u_min.z - radius * 0.003))
        floor_obj = bpy.context.active_object
        floor_obj.name = "_ReelShadowFloor"
        floor_obj.is_shadow_catcher = True

    def _point_at(obj: Any, tgt: Vector) -> None:
        obj.rotation_euler = (tgt - obj.location).to_track_quat("-Z", "Y").to_euler()

    # 3-Point Studio Softbox Lighting
    r2 = max(radius * radius, 0.002)
    light_mult = 0.72 if ch.is_room_scene else 1.0
    for lname, offset, col, energy, sz in [
        ("KeySoftbox", Vector((2.2, -2.1, 2.5)), (1.0, 0.98, 0.95), 560.0 * r2 * light_mult, radius * 1.4),
        ("FillSoftbox", Vector((-2.4, -1.6, 1.5)), (0.86, 0.92, 1.0), 230.0 * r2 * light_mult, radius * 2.0),
        ("RimBacklight", Vector((0.3, 2.6, 2.1)), (1.0, 0.96, 0.90), 380.0 * r2 * light_mult, radius * 1.3),
    ]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.color = col
        ld.energy = energy
        ld.size = sz
        lo = bpy.data.objects.new(lname, ld)
        lo.location = center + offset * radius
        _point_at(lo, center)
        bpy.context.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("ReelCam")
    cam_d.lens = 45.0 if ch.is_room_scene else 46.0
    cam_d.clip_start = max(1e-4, radius * 0.01)
    cam_d.clip_end = max(80.0, radius * 40.0)
    cam_o = bpy.data.objects.new("ReelCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o

    base_dir = Vector(ch.camera_dir).normalized()
    # Account for 16:9 vertical FOV explicitly so tall full-body subjects never crop at top or bottom!
    aspect = float(render_res[0]) / float(max(1, render_res[1]))
    sensor_h = cam_d.sensor_width / aspect
    v_fov_half = math.atan2(0.5 * sensor_h, cam_d.lens)
    min_vert_dist = (0.5 * (u_max.z - u_min.z) * 1.48) / max(0.15, math.tan(v_fov_half))
    dist = max(radius * ch.cam_dist_mult, min_vert_dist)

    rendered_paths: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fi in range(n_frames):
            u = fi / float(max(1, n_frames - 1)) if n_frames > 1 else 0.0

            # Compute camera yaw sweep per chapter mode
            if ch.mode == "turntable":
                yaw_rad = math.radians(ch.sweep_deg * (fi / float(n_frames)))
            elif ch.mode == "isometric_sweep":
                # Smooth sinusoidal camera sweep across front-isometric cutaway angle (never hits back walls!)
                yaw_rad = math.radians(ch.sweep_deg * 0.5 * math.sin(u * math.tau - math.pi * 0.5))
            elif ch.mode == "animation_orbit":
                yaw_rad = math.radians(ch.sweep_deg * (u - 0.5))
            else:
                yaw_rad = 0.0

            rot_z = Matrix.Rotation(yaw_rad, 3, "Z")
            cdir = (rot_z @ base_dir).normalized()
            cam_o.location = target + cdir * dist
            _point_at(cam_o, target)

            if ch.clip_name:
                anim_f = int(round(ch.anim_start_frame + u * (ch.anim_end_frame - ch.anim_start_frame)))
                scene.frame_set(anim_f)
            else:
                scene.frame_set(0)

            raw_png = td_p / f"raw_{fi:04d}.png"
            scene.render.filepath = str(raw_png)
            bpy.ops.render.render(write_still=True)

            global_idx = global_frame_offset + fi
            final_png = frames_dir / f"frame_{global_idx:05d}.png"
            composite_lower_third(
                raw_png,
                final_png,
                title=ch.title,
                subtitle=ch.subtitle,
                badge=ch.badge,
                progress_frac=(global_idx + 1) / float(max(1, total_reel_frames)),
                out_size=out_res,
            )
            rendered_paths.append(str(final_png))

    return {
        "chapter_id": ch.chapter_id,
        "title": ch.title,
        "glb_path": ch.glb_path,
        "rendered_frames": n_frames,
        "duration_sec": ch.duration_sec,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "sample_frames": [rendered_paths[max(0, int(round(0.22 * (n_frames - 1))))], rendered_paths[max(0, int(round(0.68 * (n_frames - 1))))]],
    }


def _build_storyboard_sheet(sample_frame_paths: list[str], out_png: Path) -> dict[str, Any]:
    """Assemble an 8-frame (4x2) visual QA storyboard contact sheet (2 frames per chapter)."""
    from PIL import Image, ImageDraw

    imgs = [Image.open(p).convert("RGB") for p in sample_frame_paths[:8]]
    tw, th = 640, 360
    thumbs = [im.resize((tw, th), Image.Resampling.LANCZOS) for im in imgs]
    pad = 10
    hdr_h = 44
    cols = 2
    rows = max(1, (len(thumbs) + cols - 1) // cols)
    canvas = Image.new("RGB", (tw * cols + pad * (cols + 1), th * rows + pad * (rows + 1) + hdr_h), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(20, bold=True)
    draw.text(
        (16, 11),
        "Pocket3D v11.1 Showcase Demo Reel - 8-Frame Cycles AgX Visual QA Storyboard (2 Frames / Chapter)",
        font=f_hdr,
        fill=(242, 246, 255),
    )
    for idx, im in enumerate(thumbs):
        r, c = divmod(idx, cols)
        canvas.paste(im, (pad + c * (tw + pad), hdr_h + pad + r * (th + pad)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return {"path": str(out_png), "width": canvas.width, "height": canvas.height, "frames": len(thumbs)}


def render_demo_reel(
    out_dir: Path | str,
    *,
    chapters: list[ReelChapterSpec] | None = None,
    render_fps: int = 12,
    output_fps: int = 24,
    samples: int = 8,
    render_res: tuple[int, int] = (960, 540),
    out_res: tuple[int, int] = (1280, 720),
    enable_narration: bool = True,
    voice: str = "Kanya",
    crf: int = 20,
) -> dict[str, Any]:
    """Render full multi-chapter Cycles AgX demo reel + Thai narration + H.264 MP4 + 8-frame QA storyboard."""
    t_start = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    chs = chapters or default_v11_chapters()

    if not _has_bpy_in_process():
        bpy_py = _resolve_bpy_python()
        if bpy_py is None:
            raise RuntimeError("Blender sand3d-bpy python not found (set POCKET3D_BPY_PYTHON)")
        cmd = [
            str(bpy_py),
            str(_THIS_FILE),
            "--out-dir", str(out_p),
            "--render-fps", str(render_fps),
            "--output-fps", str(output_fps),
            "--samples", str(samples),
            "--crf", str(crf),
            "--voice", voice,
        ]
        if not enable_narration:
            cmd.append("--no-narration")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_SRC_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__REEL_MANIFEST__"):
                return json.loads(line[len("__REEL_MANIFEST__") :])
        raise RuntimeError(f"render_demo_reel subprocess failed (rc={proc.returncode}): {proc.stderr[-500:]}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH")

    total_render_frames = sum(max(2, int(round(ch.duration_sec * render_fps))) for ch in chs)
    frames_tmp = Path(tempfile.mkdtemp(prefix="p3d_v11_reel_"))
    try:
        chapter_stats: list[dict[str, Any]] = []
        storyboard_frames: list[str] = []
        cursor = 0
        for ch in chs:
            st = _blender_render_chapter_frames(
                ch,
                frames_tmp,
                render_fps=render_fps,
                samples=samples,
                render_res=render_res,
                out_res=out_res,
                global_frame_offset=cursor,
                total_reel_frames=total_render_frames,
            )
            chapter_stats.append(st)
            storyboard_frames.extend(st["sample_frames"])
            cursor += st["rendered_frames"]

        # Build 8-frame visual QA storyboard before temp cleanup!
        storyboard_png = out_p / "reel_storyboard_qa.png"
        sb_info = _build_storyboard_sheet(storyboard_frames, storyboard_png)

        # Optional offline Thai narration via macOS say
        narration_info: dict[str, Any] = {"ok": False, "enabled": enable_narration}
        narration_wav = frames_tmp / "narration_th.wav"
        if enable_narration:
            narration_info = synthesize_thai_narration_track(chs, narration_wav, voice=voice)

        # Encode H.264 (yuv420p, +faststart) @ output_fps (24 fps) + AAC audio!
        out_mp4 = out_p / "pocket3d_v11_demo_reel.mp4"
        ff_cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-framerate", str(render_fps),
            "-i", str(frames_tmp / "frame_%05d.png"),
        ]
        if narration_info.get("ok") and narration_wav.is_file():
            ff_cmd.extend(["-i", str(narration_wav)])

        # Use clean frame pacing at output_fps (exact 24 fps, crisp lower-thirds, zero morph ghosts)
        ff_cmd.extend([
            "-vf", f"fps={output_fps},format=yuv420p",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", str(crf),
            "-movflags", "+faststart",
        ])
        if narration_info.get("ok") and narration_wav.is_file():
            ff_cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        else:
            ff_cmd.append("-an")
        ff_cmd.append(str(out_mp4))
        subprocess.run(ff_cmd, check=True, timeout=180)
    finally:
        shutil.rmtree(frames_tmp, ignore_errors=True)

    probe = probe_video_ffprobe(out_mp4)
    manifest = {
        "tool": "pocket3d_demo_reel_engine",
        "version": "1.0",
        "hardware": "MacBook Air M4 16 GB (0 CUDA, 0 Colab Units)",
        "render_engine": "CYCLES (AgX, OpenImageDenoise)",
        "render_fps": render_fps,
        "output_fps": output_fps,
        "samples_per_frame": samples,
        "render_resolution": list(render_res),
        "output_resolution": list(out_res),
        "video_path": str(out_mp4),
        "storyboard_path": str(storyboard_png),
        "storyboard": sb_info,
        "narration": {k: v for k, v in narration_info.items() if k != "wav_path"},
        "ffprobe": probe,
        "chapters": [
            {
                **st,
                "glb_path": str(st["glb_path"]).replace(str(_REPO_ROOT) + "/", ""),
                "sample_frames": [Path(sf).name for sf in st.get("sample_frames", [])],
            }
            for st in chapter_stats
        ],
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "passed": bool(
            probe.get("ok")
            and probe.get("video_codec") == "h264"
            and probe.get("pix_fmt") == "yuv420p"
            and probe.get("width") == out_res[0]
            and probe.get("height") == out_res[1]
            and probe.get("file_mb", 999.0) <= 12.0
            and abs(probe.get("fps", 0.0) - output_fps) < 0.2
            and probe.get("duration_sec", 0.0) >= 15.0
        ),
    }
    manifest_path = out_p / "reel_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pocket3D v11.1 Auto Showcase Demo Reel & Turntable Video Engine")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "results/v11_demo_reel")
    ap.add_argument("--render-fps", type=int, default=12, help="Cycles keyframe render rate (upsampled cleanly to output-fps)")
    ap.add_argument("--output-fps", type=int, default=24, help="Final H.264 video framerate (default 24)")
    ap.add_argument("--samples", type=int, default=8, help="Cycles AgX samples per frame (default 8 with OIDN)")
    ap.add_argument("--crf", type=int, default=20, help="libx264 CRF quality (default 20)")
    ap.add_argument("--voice", type=str, default="Kanya", help="macOS say Thai voice (default Kanya)")
    ap.add_argument("--no-narration", action="store_true", help="Disable offline Thai voiceover narration")
    ap.add_argument("--dry-run", action="store_true", help="Print chapter plan & verify all input GLBs exist without rendering")
    args = ap.parse_args(argv)

    chs = default_v11_chapters()
    if args.dry_run:
        plan = {
            "chapters": [asdict(c) for c in chs],
            "total_duration_sec": sum(c.duration_sec for c in chs),
            "all_inputs_exist": all(Path(c.glb_path).is_file() for c in chs),
            "missing_inputs": [c.glb_path for c in chs if not Path(c.glb_path).is_file()],
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0 if plan["all_inputs_exist"] else 1

    manifest = render_demo_reel(
        args.out_dir,
        chapters=chs,
        render_fps=args.render_fps,
        output_fps=args.output_fps,
        samples=args.samples,
        enable_narration=not args.no_narration,
        voice=args.voice,
        crf=args.crf,
    )
    print("__REEL_MANIFEST__" + json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), flush=True)
    return 0 if manifest.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
