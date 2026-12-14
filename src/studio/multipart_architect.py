"""Pocket3D v5 (Track A) — 2-Stage High-Craft Multi-Part Local Code-to-3D Studio.

100% Local on MacBook Air M4 16 GB (strict sequential memory release between stages, Peak RAM <= 5.0 GiB):
  - Step 0: Extract exact dominant RGB Hex Palette from any uploaded 2D reference image (PIL + NumPy K-Means)
  - Stage 1 (VLM Part Architect): WePM-4B inspects Target 2D Image / Thai+EN prompt -> Structured Part Blueprint JSON
            (5–14 physical parts, exact dimensions, coordinates, materials, colors; unlocked 1,200 tokens)
  - Stage 2 (Multi-Part Code Synthesizer): Qwen2.5-Coder-7B (4-bit MLX) translates Blueprint + p3d_kit/sand3d API
            into clean, parametric multi-part Python (unlocked 2,600 tokens) + automatic traceback self-repair
  - Stage 3 (Cycles PBR Studio Render + Side-by-Side Vision-Diff Critic Loop, up to 3 visual rounds):
            Blender 5.2.5 Cycles PBR renders [TARGET 2D | 3D FRONT | 3D ISO] + 4-View + Hero Shot ->
            WePM-4B computes Mode E/J scores AND writes actionable part-level visual diff critique ->
            Qwen2.5-Coder-7B patches ONLY the discrepant parts; monotonic best selection!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.mlx_coder_client import MLXCoderClient  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from studio.color_audit import audit_color_fidelity  # noqa: E402
from studio.parametric import extract_parameters  # noqa: E402
from studio.visual_critic import evaluate_visual_fidelity  # noqa: E402
from verifier.verify_sand3d import extract_python_code, verify_code  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RENDER_PBR_SCRIPT = ROOT / "src" / "cad_3d" / "render_studio_pbr.py"
MODELS_DIR = ROOT / "models"
WEPM_4B_BASE = MODELS_DIR / "WePocketModel1.0-4B-MLX"
WEPM_4B_SFT = MODELS_DIR / "WePM-4B-MLX-Pocket3D-SFT"
ARCH_4B_V5 = MODELS_DIR / "Pocket3D-Architect-4B-v5-MLX"
WEPM_4B_VLM = ARCH_4B_V5 if ARCH_4B_V5.is_dir() else (WEPM_4B_BASE if WEPM_4B_BASE.is_dir() else WEPM_4B_SFT)
CODER_7B_V5 = MODELS_DIR / "Pocket3D-Coder-7B-v5-MLX-4bit"
QWEN25_CODER_7B = CODER_7B_V5 if CODER_7B_V5.is_dir() else (MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit")


# ---------------------------------------------------------------------------
# 0. Real Dominant Color Palette Extractor from 2D Reference Image
# ---------------------------------------------------------------------------
def extract_image_palette(image_path: Path, n_colors: int = 6) -> list[dict[str, Any]]:
    """Extract dominant non-background RGB hex colors from a 2D reference image via NumPy K-Means."""
    im = Image.open(image_path).convert("RGBA").resize((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    # Sample border pixels to detect background color (usually pure white or pure black)
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    bg_dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)

    fg_mask = (alpha > 128) & (bg_dist > 18.0)
    pts = rgb[fg_mask]
    if len(pts) < 80:
        pts = rgb[alpha > 128]
    if len(pts) < 20:
        return []

    # Deterministic K-Means++ style seeding
    rng = np.random.default_rng(42)
    sample = pts[rng.choice(len(pts), min(3000, len(pts)), replace=False)]
    k = min(n_colors, len(sample))
    centers = [sample[int(np.argmax(np.linalg.norm(sample - sample.mean(axis=0), axis=1)))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((sample - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(sample[int(np.argmax(d2))])
    centers_arr = np.stack(centers, axis=0)

    for _ in range(14):
        dists = np.sum((sample[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(k):
            members = sample[labels == ci]
            if len(members) > 0:
                centers_arr[ci] = members.mean(axis=0)

    dists = np.sum((sample[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1)
    out: list[dict[str, Any]] = []
    for ci in range(k):
        cnt = int((labels == ci).sum())
        if cnt < 10:
            continue
        r, g, b = [int(np.clip(round(x), 0, 255)) for x in centers_arr[ci]]
        hex_c = f"#{r:02x}{g:02x}{b:02x}"
        pct = round(100.0 * cnt / len(sample), 1)
        out.append({"hex": hex_c, "pct": pct, "rgb": [r, g, b]})
    out.sort(key=lambda x: x["pct"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# API Reference & Prompts for Stage 1 (Blueprint), Stage 2 (Coder), Stage 3 (Vision-Diff)
# ---------------------------------------------------------------------------
P3D_API_COOKBOOK = """AVAILABLE HIGH-CRAFT 3D GEOMETRY & CYCLES PBR API (`import sand3d as s3d` + `import p3d_kit as pk`, units = millimeters):
COORDINATE CONVENTION (CRITICAL — READ CAREFULLY!):
- `+Z` = UP, `-Y` = FRONT (facing camera), `+X` = RIGHT, `-X` = LEFT.
- To orient a Z-axis cylinder/ring (`pk.bevel_cyl`, `pk.rounded_ring`, `s3d.cylinder`) so its circular face points FRONT (`-Y`), rotate with `rx=90` at `y = -R` (e.g., `pk.place(btn, y=-R, z=0, rx=90)` or `pk.place(lens, y=-BODY_D/2 - LENS_L/2, z=BODY_H/2, rx=90)`)!
- `pk.dome(..., half="top"|"bottom")` ALREADY spans `z=[0..+r]` (top) or `z=[-r..0]` (bottom) around sphere center `(0, 0, 0)`!
  - NEVER call `pk.place(upper_dome, z=+R)` or `pk.place(lower_dome, z=-R)` — that DETACHES and explodes the sphere!
  - Keep `upper_dome`, `lower_dome`, `equator_band`, and `spherical_patch` ALL at `(0, 0, 0)`, put the front button at `y=-R, z=0, rx=90`, group them, then lift the final group with `pk.place(root, z=R)` so the ball rests on Z=0!
- Top-mounted parts (camera top plate, dials, shutter button, lamp top cap) go at `z = +BODY_H` (when `center_z=False`) or `z = +BODY_H/2` (when `center_z=True`) — NEVER negative Z!

PRIMITIVES (`p3d_kit as pk` — ALL smooth shaded & bevel-ready):
1. `pk.dome(name, r, half="top"|"bottom", start_deg=0.0, end_deg=90.0, thickness=0.0, segs=64)`
   - Hemisphere/cap centered at `(0,0,0)`. `start_deg=4.0` leaves a crisp equatorial seam groove!
2. `pk.spherical_patch(name, r, lat_min, lat_max, lon_min, lon_max, thickness=1.8)`
   - Conformal curved stripe/panel hugging a sphere of radius `r` at `(0,0,0)`!
   - `lat`: 0=equator, +90=top pole, -90=bottom pole. `lon`: 0=FRONT (`-Y`), +90=RIGHT (`+X`), -90=LEFT (`-X`), ±180=BACK (`+Y`).
   - Example: Ultra Ball raised yellow H-band on top dome:
     - Left bar: `pk.spherical_patch("h_left", R, lat_min=6, lat_max=78, lon_min=-50, lon_max=-22, thickness=1.5)`
     - Right bar: `pk.spherical_patch("h_right", R, lat_min=6, lat_max=78, lon_min=22, lon_max=50, thickness=1.5)`
     - Crossbar over top: `pk.spherical_patch("h_top", R, lat_min=55, lat_max=85, lon_min=-50, lon_max=50, thickness=1.5)`
3. `pk.torus(name, major_r, minor_r, segs=64, tube_segs=24, axis="z"|"x"|"y")`
   - Smooth torus ring at `(0,0,0)` (`axis="z"` horizontal ring, `axis="x"` ear cushion facing left/right, `axis="y"` front ring).
4. `pk.revolve(name, profile_rz, segs=64, cap_ends=True)`
   - Lathe a 2D list of `(radius_mm, z_mm)` pairs around Z! (NOT 3D points; e.g. `[(0, 0), (35, 0), (40, 80), (35, 80), (35, 5), (0, 5)]`).
5. `pk.tube_path(name, points_xyz, radius, segs=20, subdiv=6, closed=False)`
   - Smooth curved tube along 3D `(x, y, z)` points! (Handles, curved arches, headphone headband from `(-80, 0, 75)` up over `(0, 0, 175)` to `(80, 0, 75)`).
6. `pk.bevel_box(name, w, d, h, bevel=4.0, segments=4, center_z=False)`
   - Industrial-design rounded box (bottom at `Z=0` unless `center_z=True`). Use for camera bodies, top/bottom rectangular metal plates, bases, frames!
7. `pk.bevel_cyl(name, r, h, bevel=2.0, segments=3, segs=64, center_z=False)`
   - Smooth cylinder with beveled rims (bottom at `Z=0` unless `center_z=True`).
8. `pk.rounded_ring(name, outer_r, inner_r, h, bevel=0.8, segs=64, center_z=False)`
   - Hollow chamfered cylindrical bezel (button housing, circular lens barrel, earcup trim ring).
9. `sand3d` ops also available: `s3d.box`, `s3d.cylinder`, `s3d.sphere`, `s3d.cone`, `s3d.cut(a, b)`, `s3d.join(a, b)`, `s3d.fillet(obj, r)`.

CYCLES PBR MATERIALS (`pk.pbr(obj, preset, color="#rrggbb", roughness=..., metallic=..., clearcoat=...)`):
- Presets: `"glossy_plastic"`, `"satin_plastic"`, `"matte_plastic"`, `"matte_rubber"`, `"anodized_metal"`, `"brushed_steel"`, `"chrome"`, `"brass"`, `"copper"`, `"glass"`, `"tinted_glass"`, `"ceramic"`, `"wood_oak"`, `"wood_walnut"`, `"leather"`, `"fabric"`, `"emissive"`.
- Placement & Grouping: `pk.place(obj, x=0, y=0, z=0, rx=0, ry=0, rz=0)` (degrees!), `pk.group(name, *parts)`.

WORKED EXAMPLE (4-part Ceramic Espresso Mug + Saucer — note zero floating parts & exact mating math):
```python
import math
import sand3d as s3d
import p3d_kit as pk

CUP_R = 38.0
CUP_H = 72.0
SAUCER_R = 68.0
CERAMIC_HEX = "#f4efe6"
GOLD_HEX = "#d4a84f"

def build():
    saucer = pk.revolve("saucer", [(0, 0), (42, 0), (SAUCER_R, 12), (SAUCER_R - 3, 14), (40, 6), (0, 6)], segs=64)
    pk.pbr(saucer, "ceramic", color=CERAMIC_HEX)
    cup = pk.revolve("cup_body", [(0, 6), (30, 6), (CUP_R, 16), (CUP_R, 6 + CUP_H), (CUP_R - 4, 6 + CUP_H), (CUP_R - 4, 14), (0, 14)], segs=64)
    pk.pbr(cup, "ceramic", color=CERAMIC_HEX)
    rim = pk.torus("gold_rim", major_r=CUP_R - 2.0, minor_r=2.0, axis="z")
    pk.pbr(rim, "brass", color=GOLD_HEX)
    pk.place(rim, z=6 + CUP_H)
    handle = pk.tube_path("cup_handle", [(CUP_R - 2, 0, 24), (CUP_R + 22, 0, 32), (CUP_R + 24, 0, 52), (CUP_R - 2, 0, 62)], radius=5.0)
    pk.pbr(handle, "ceramic", color=CERAMIC_HEX)
    return pk.group("espresso_mug", saucer, cup, rim, handle)
```
"""

STAGE1_BLUEPRINT_PROMPT = """You are Pocket3D Stage-1 Vision Part Architect — an expert industrial designer.
Analyze the user's request (and 2D reference image + extracted dominant hex colors if provided) and decompose the object into **5 to 12 distinct, physical, tightly-connected 3D sub-parts** so a CAD programmer can build an ultra-crisp, realistic multi-part 3D model.

CRITICAL SPATIAL & PRIMITIVE RULES (OBEY STRICTLY!):
1. Coordinate frame: `+Z` = UP, `-Y` = FRONT (facing viewer), `+X` = RIGHT, `-X` = LEFT.
2. For spherical balls (Pokéball, Ultra Ball, etc.):
   - `pk.dome` (top & bottom hemispheres) and `pk.spherical_patch` (curved stripes/H-bands) are ALREADY centered at `(0,0,0)` -> their `position_mm` MUST be `[0, 0, 0]` (NEVER `[0, 0, +R]` or `[0, 0, -R]`!).
   - Equatorial groove/belt uses `pk.torus` (`axis="z"`) at `[0, 0, 0]`.
   - Front center button rings/discs (`pk.rounded_ring`, `pk.bevel_cyl`) sit at FRONT `[0, -R, 0]` with `rotation_deg: [90, 0, 0]` (NEVER at `[0, 0, -R]` bottom or `[0, 0, 0]` buried inside!).
3. For rectangular products (retro camera, radio, laptop, speaker):
   - Rectangular body AND rectangular top/bottom metal plates MUST use `pk.bevel_box` (NEVER `pk.rounded_ring` for a rectangular plate!).
   - Front-facing lenses (`pk.bevel_cyl`, `pk.rounded_ring`, `s3d.sphere`) point FRONT `-Y` with `rotation_deg: [90, 0, 0]` at `y = -BODY_D/2 - LENS_L/2`.
   - Top controls (shutter button, dials, viewfinder bump) sit ON TOP at `z = +BODY_H` (or `+BODY_H/2`), NEVER underneath at `-BODY_H/2`!
4. For over-ear headphones / arches / handles:
   - Curved headband MUST use `pk.tube_path` arching seamlessly from left earcup yoke `(-X, 0, Z_cup)` up over the top `(0, 0, Z_top)` to right earcup yoke `(+X, 0, Z_cup)` so EVERY part touches its neighbor with ZERO air gaps!
   - Left/right circular earcups & cushions face inward along `X` (`rotation_deg: [0, 90, 0]` or `pk.torus` with `axis="x"`).
5. Use the EXACT dominant hex colors from the reference image/prompt!

Return ONLY one valid compact ```json ... ``` block (NO extra prose before or after):
```json
{
  "object_name": "short_snake_case_name",
  "summary": "1-sentence visual description of key silhouette, colors, and signature details",
  "overall_mm": [90, 90, 90],
  "coordinate_note": "all parts touch cleanly with zero air gaps; bottom rests on z=0",
  "parts": [
    {
      "name": "part_name",
      "role": "physical role",
      "primitive": "pk.dome | pk.spherical_patch | pk.torus | pk.revolve | pk.tube_path | pk.bevel_box | pk.bevel_cyl | pk.rounded_ring | s3d.sphere",
      "params_note": "exact dimensions/angles/points in mm",
      "position_mm": [0, 0, 0],
      "rotation_deg": [0, 0, 0],
      "pbr_preset": "glossy_plastic",
      "color_hex": "#2a2c31"
    }
  ]
}
```"""

STAGE2_CODER_SYSTEM = f"""You are Pocket3D Stage-2 Multi-Part CAD Engineer.
Write ONE complete, self-contained, ultra-clean Python script using `sand3d as s3d` and `p3d_kit as pk` that builds the EXACT high-craft multi-part 3D model described in the Stage-1 Part Blueprint and User Request.

{P3D_API_COOKBOOK}

STRICT ENGINEERING RULES:
1. Start with `import math`, `import sand3d as s3d`, `import p3d_kit as pk`.
2. Define clean top-level uppercase parametric constants for key dimensions and colors (so live sliders & color pickers auto-detect them!).
3. Implement `def build():` returning ONE `pk.group("...", *parts)` assembly containing **every single sub-part as its own crisp named mesh** with appropriate `pk.pbr(...)` materials. Do NOT call `build()` at the bottom of the script (the verifier calls `build()` automatically).
4. VERIFY EVERY COORDINATE MATHEMATICALLY before outputting:
   - ZERO floating/detached parts! Every part MUST physically touch or overlap (`>= 1 mm`) its neighbor!
   - `pk.dome` & `pk.spherical_patch` stay at `(0, 0, 0)` (NEVER `z=+R` or `z=-R`!). Lift the assembled group once at the end with `pk.place(root, z=R)`.
   - Front buttons/lenses face `-Y` via `rx=90` at `y = -R` (sphere) or `y = -BODY_D/2 - LENS_L/2` (box).
   - Top dials/shutter/plates sit at TOP `+Z`, NEVER bottom `-Z`!
   - `pk.revolve` takes 2D `(radius, z)` pairs; `pk.tube_path` takes 3D `(x, y, z)` points!
5. NEVER use banned imports (`os`, `sys`, `subprocess`, `pathlib`, `open`, `eval`).
6. Output ONLY ONE ```python ... ``` code block — zero markdown chatter outside the code block."""


COMPACT_CODER_SYSTEM = """You are Pocket3D-Coder-v5, an expert multi-part 3D CAD engineer using `sand3d as s3d` and `p3d_kit as pk` (units: mm).
Coordinate frame: +Z=UP, -Y=FRONT (camera), +X=RIGHT. Bottom rests at Z=0. ZERO floating/detached parts (every part must physically mate >=1mm).
API:
- pk.dome(name, r, half="top"|"bottom", start_deg=0, end_deg=90, segs=64)  # centered at (0,0,0); NEVER place at z=+r/-r!
- pk.spherical_patch(name, r, lat_min, lat_max, lon_min, lon_max, thickness=1.6)  # lon=0 is FRONT -Y
- pk.torus(name, major_r, minor_r, axis="z"|"x"|"y")
- pk.revolve(name, profile_rz, segs=64, cap_ends=True)  # 2D (radius, z) points
- pk.tube_path(name, points_xyz, radius, segs=20, subdiv=6)  # 3D (x, y, z) points
- pk.bevel_box(name, w, d, h, bevel=4.0, center_z=False)
- pk.bevel_cyl(name, r, h, bevel=2.0, center_z=False)
- pk.rounded_ring(name, outer_r, inner_r, h, bevel=0.8, center_z=False)
- pk.pbr(obj, preset, color="#rrggbb")  # glossy_plastic, satin_plastic, matte_plastic, matte_rubber, anodized_metal, brushed_steel, chrome, brass, glass, tinted_glass, ceramic, wood_oak, wood_walnut, leather, fabric, emissive
- pk.place(obj, x=0, y=0, z=0, rx=0, ry=0, rz=0)  # rx=90 points Z-cylinders FRONT (-Y); ry=90 aligns along X
- pk.group(name, *parts)
Define uppercase parametric constants, implement `def build():` returning one `pk.group(...)` (or `s3d.assembly(...)`), do NOT call `build()` at module bottom. Output ONLY one ```python ... ``` block."""


def _extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    if not raw.startswith("{"):
        i, j = raw.find("{"), raw.rfind("}")
        if i != -1 and j > i:
            raw = raw[i : j + 1]
    try:
        return json.loads(raw)
    except Exception:
        return None


_PLACEHOLDER_GRAY_HEXES = {"#888888", "#808080", "#777777", "#999999", "#8a8a8a", "#cccccc", ""}


def _sanitize_blueprint_colors(
    blueprint: dict[str, Any] | None,
    palette: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, bool]:
    """Strip Pillar-2 '#888888' default hex poisoning from Stage-1 Blueprint JSON."""
    if not blueprint or not isinstance(blueprint, dict):
        return blueprint, False
    parts = blueprint.get("parts")
    if not isinstance(parts, list) or not parts or len(palette) < 2:
        return blueprint, False

    gray_hits = 0
    for p in parts:
        if isinstance(p, dict):
            hx = str(p.get("color_hex") or "").strip().lower()
            if hx in _PLACEHOLDER_GRAY_HEXES:
                gray_hits += 1

    if gray_hits < max(2, int(len(parts) * 0.5)):
        return blueprint, False

    cleaned = dict(blueprint)
    new_parts = []
    for p in parts:
        if isinstance(p, dict):
            pc = dict(p)
            hx = str(pc.get("color_hex") or "").strip().lower()
            if hx in _PLACEHOLDER_GRAY_HEXES:
                pc["color_hex"] = "ASSIGN_DISTINCT_HEX_FROM_PALETTE"
            new_parts.append(pc)
        else:
            new_parts.append(p)
    cleaned["parts"] = new_parts
    pal_list = ", ".join(f"{c['hex']} ({c['pct']}%)" for c in palette[:5])
    cleaned["color_assignment_warning"] = (
        f"Stage-1 emitted placeholder gray '#888888' on {gray_hits}/{len(parts)} parts. "
        f"IGNORE '#888888' and assign DISTINCT hex constants from the extracted 2D palette ({pal_list}) "
        f"to each separate sub-part (upper/lower/band/button/accents). NEVER paint all parts one color!"
    )
    return cleaned, True


def _render_cycles_studio(
    glb_path: Path,
    out_4view: Path,
    *,
    out_hero: Path | None = None,
    target_image: Path | None = None,
    out_diff: Path | None = None,
    samples: int = 18,
    res: int = 384,
) -> tuple[bool, float, str | None]:
    t0 = time.monotonic()
    cmd = [
        str(SAND3D_PYTHON),
        "-u",
        str(RENDER_PBR_SCRIPT),
        str(glb_path),
        str(out_4view),
        "--samples",
        str(samples),
        "--res",
        str(res),
    ]
    if out_hero is not None:
        cmd.extend(["--hero", str(out_hero)])
    if target_image is not None and target_image.is_file() and out_diff is not None:
        cmd.extend(["--target", str(target_image), "--diff", str(out_diff)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    elapsed = round(time.monotonic() - t0, 2)
    if proc.returncode == 0 and out_4view.is_file():
        return True, elapsed, None
    err = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-4:])
    return False, elapsed, err or f"Cycles render exited {proc.returncode}"


def _run_stage1_blueprint(
    *,
    prompt: str,
    image_path: Path | None,
    palette: list[dict[str, Any]],
    vlm_dir: Path = WEPM_4B_VLM,
) -> tuple[dict[str, Any] | None, str, float, float]:
    """Stage 1: WePM-4B decomposes target 2D image / Thai+EN prompt into a structured Multi-Part Blueprint JSON."""
    t0 = time.monotonic()
    pal_str = (
        "\nEXTRACTED REAL IMAGE DOMINANT HEX COLORS (use these exact colors!):\n"
        + "\n".join(f"  - {c['hex']} ({c['pct']}% of object)" for c in palette)
        if palette
        else ""
    )
    user_msg = (
        f"{STAGE1_BLUEPRINT_PROMPT}\n\n"
        f"USER REQUEST (Thai/English): {prompt}\n"
        f"{pal_str}\n\n"
        f"Inspect the reference carefully and output the detailed 5-to-14-part JSON Blueprint."
    )
    q_bits = 8 if "v5" in vlm_dir.name.lower() else 4
    with PocketVLM(model_dir=vlm_dir, quantize_bits=q_bits) as vlm:
        gen = vlm.generate(
            prompt=user_msg,
            images=[image_path] if (image_path and image_path.is_file()) else None,
            max_new_tokens=1400,
            temperature=0.12,
            seed=42,
        )
        peak = vlm.peak_memory_gib()
    raw_txt = str(gen.get("text") or "")
    bp = _extract_json(raw_txt)
    return bp, raw_txt, round(time.monotonic() - t0, 2), peak


def _run_stage3_vision_diff(
    *,
    prompt: str,
    target_image: Path | None,
    render_4view: Path,
    render_diff: Path | None,
    geom_reward: float,
    mesh_count: int,
    connected_ok: bool = True,
    detached_parts: list[str] | None = None,
    color_audit: dict[str, Any] | None = None,
    vlm_dir: Path = WEPM_4B_VLM,
) -> tuple[dict[str, Any], str, bool, float, float]:
    """Stage 3: WePM-4B evaluates Mode E/J visual fidelity AND generates strict non-sycophantic part-level visual diff critique."""
    t0 = time.monotonic()
    q_bits = 8 if "v5" in vlm_dir.name.lower() else 4
    color_ok = bool((color_audit or {}).get("passed", True))
    color_note = (
        "\nWARNING — DETERMINISTIC CIELAB COLOR AUDIT ALREADY FAILED:\n"
        + str((color_audit or {}).get("repair_instruction") or "")
        if not color_ok
        else ""
    )
    with PocketVLM(model_dir=vlm_dir, quantize_bits=q_bits) as vlm:
        verdict = evaluate_visual_fidelity(
            vlm,
            render_4view_path=render_4view,
            target_description=prompt,
            geom_reward=geom_reward,
            mesh_count=mesh_count,
            target_image_path=target_image,
        )
        # Side-by-side Vision-Diff strict 4-point audit (Mode G)
        inspect_img = render_diff if (render_diff and render_diff.is_file()) else render_4view
        detach_note = (
            "\nWARNING — 3D GEOMETRY CHECK ALREADY DETECTED FLOATING/DETACHED PARTS:\n"
            + "\n".join(f"  * {d}" for d in (detached_parts or []))
            if not connected_ok
            else "\nVERIFIED FACT — Deterministic 3D Connectivity Check PASSED (1 connected component, 0.0mm air gap — ZERO floating parts)."
        )
        mode_j_note = (
            f"\nNOTE — Automated structural verifier scored P(accurate_multipart)={verdict.p_accurate_multipart:.2f} (verdict={verdict.verdict})."
        )
        if render_diff and render_diff.is_file():
            diff_prompt = (
                f"You are a HARSH, perfectionist industrial-design 3D QA Inspector comparing this side-by-side strip:\n"
                f"- LEFT panel: TARGET 2D reference image of '{prompt}'\n"
                f"- CENTER panel: Our generated 3D model (FRONT view)\n"
                f"- RIGHT panel: Our generated 3D model (ISOMETRIC view)\n"
                f"{detach_note}{color_note}{mode_j_note}\n\n"
                f"Perform a strict 4-point visual audit (1 short line each):\n"
                f"1. CONNECTIVITY: Are ALL parts tightly touching with ZERO floating gaps or exploded pieces?\n"
                f"2. ORIENTATION: Do front features (buttons, stripes, lenses) face FRONT (CENTER panel) at the right height?\n"
                f"3. SHAPE & DETAILS: Does every signature shape/stripe/ring/part match the LEFT target?\n"
                f"4. COLORS & PROPORTIONS: Do the colors and proportions match the LEFT target?\n\n"
                f"End with EITHER:\n"
                f"- `VERDICT: PASS` ONLY if ALL 4 checks are truly spotless with zero floating/missing/misplaced parts and matching multi-region colors.\n"
                f"- OR `VERDICT: FIX` followed by 2–4 exact Python CAD coordinate/primitive/color fixes."
            )
        else:
            diff_prompt = (
                f"You are a HARSH, perfectionist industrial-design 3D QA Inspector auditing this 4-view Cycles PBR render for: '{prompt}'.\n"
                f"{detach_note}{color_note}{mode_j_note}\n\n"
                f"Perform a strict 4-point visual audit (1 short line each):\n"
                f"1. CONNECTIVITY: Are ALL parts physically joined with ZERO floating gaps?\n"
                f"2. ORIENTATION: Are front elements (lenses/buttons) facing FRONT (-Y), top controls on TOP (+Z), and bottom resting cleanly on ground?\n"
                f"3. SHAPE & DETAILS: Do the part shapes (rectangular vs circular plates, curved arches, rings, buttons) look truly like a real '{prompt}'?\n"
                f"4. COLORS & MATERIALS: Are material finishes and proportions accurate?\n\n"
                f"End with EITHER:\n"
                f"- `VERDICT: PASS` ONLY if ALL 4 checks are truly spotless and realistic.\n"
                f"- OR `VERDICT: FIX` followed by 2–4 exact Python CAD coordinate/primitive fixes."
            )
        diff_gen = vlm.generate(
            prompt=diff_prompt,
            images=[inspect_img],
            max_new_tokens=360,
            temperature=0.1,
            seed=77,
        )
        peak = vlm.peak_memory_gib()

    critique_text = str(diff_gen.get("text") or "").strip()
    v_dict = verdict.to_dict()
    verdict_pass = (
        ("VERDICT: PASS" in critique_text.upper() or "LOOKS_ACCURATE" in critique_text.upper())
        and "VERDICT: FIX" not in critique_text.upper()
    )
    looks_good = bool(
        verdict_pass
        and connected_ok
        and color_ok
        and float(v_dict.get("p_accurate_multipart") or 0.0) >= 0.72
    )
    # Never leave repair loop with an empty/sycophantic pass when deterministic geometry, color, or Mode J checks failed!
    if not looks_good:
        extras = []
        if not connected_ok and detached_parts:
            extras.append("CRITICAL GEOMETRY DETACHMENT TO FIX:\n" + "\n".join(f"- {d}" for d in detached_parts))
        if not color_ok and color_audit and color_audit.get("repair_instruction"):
            extras.append(str(color_audit["repair_instruction"]))
        if verdict_pass and float(v_dict.get("p_accurate_multipart") or 0.0) < 0.72:
            extras.append(f"STRUCTURAL CRITIC ISSUE: {v_dict.get('repair_advice')}")
        if extras:
            critique_text = "\n\n".join(extras) + "\n\nVisual inspector notes:\n" + critique_text
    return v_dict, critique_text, looks_good, round(time.monotonic() - t0, 2), peak


def run_multipart_architect(
    *,
    prompt: str,
    out_dir: Path,
    item_id: str,
    image_path: Path | None = None,
    coder_dir: Path = QWEN25_CODER_7B,
    vlm_dir: Path = WEPM_4B_VLM,
    max_visual_rounds: int = 3,
    max_code_retries: int = 3,
    cycles_samples: int = 16,
    time_budget_s: float = 340.0,
    progress_cb=None,
) -> dict[str, Any]:
    """Run full Track A 2-Stage Part Architect -> Specialist Coder -> Cycles Vision-Diff Repair Loop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_dir = out_dir / "glb"
    ren_dir = out_dir / "renders"
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def _prog(step: int, en: str, th: str, extra: dict[str, Any] | None = None) -> None:
        if progress_cb:
            p = {"status": "running", "step": step, "total_steps": 4, "stage_en": en, "stage_th": th}
            if extra:
                p.update(extra)
            progress_cb(p)

    # Step 0: Extract exact dominant hex palette from 2D reference image (if provided)
    palette = extract_image_palette(image_path, n_colors=6) if (image_path and image_path.is_file()) else []
    if palette:
        print(f"  [{item_id}] Extracted 2D palette: " + ", ".join(f"{c['hex']}({c['pct']}%)" for c in palette[:5]), flush=True)

    # Stage 1: VLM Part Architect (WePM-4B / Architect-4B-v5) — run ONLY when a 2D reference image is given
    # (OR when using an untuned coder). Fine-tuned Pocket3D-Coder-7B-v5 was trained directly on EN/TH text->3D!
    use_direct_text = (image_path is None or not image_path.is_file()) and ("pocket3d-coder" in coder_dir.name.lower())
    blueprint, bp_raw, s1_s, s1_peak = None, "", 0.0, 0.0
    if not use_direct_text:
        _prog(
            1,
            f"Stage 1 (VLM Part Architect): {vlm_dir.name} decomposing target into multi-part Blueprint JSON...",
            f"ขั้น 1 (VLM Part Architect): {vlm_dir.name} กำลังวิเคราะห์โครงสร้างและแตกชิ้นส่วน Blueprint JSON...",
            extra={"palette": palette},
        )
        blueprint, bp_raw, s1_s, s1_peak = _run_stage1_blueprint(
            prompt=prompt,
            image_path=image_path,
            palette=palette,
            vlm_dir=vlm_dir,
        )
        blueprint, bp_hex_sanitized = _sanitize_blueprint_colors(blueprint, palette)
        if bp_hex_sanitized:
            print(f"  [{item_id}] Sanitized Stage-1 '#888888' blueprint hex poisoning -> injecting real 2D palette assignment guard.", flush=True)
        if blueprint:
            (out_dir / f"{item_id}_blueprint.json").write_text(json.dumps(blueprint, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"  [{item_id}] Stage 1 Blueprint ({s1_s}s, {s1_peak:.2f} GiB): {blueprint.get('object_name')} | {len(blueprint.get('parts') or [])} parts",
                flush=True,
            )
        else:
            print(f"  [{item_id}] Stage 1 Blueprint non-JSON fallback ({s1_s}s) — passing raw visual description to Coder.", flush=True)
    else:
        print(f"  [{item_id}] Text-only prompt -> routing directly to fine-tuned {coder_dir.name} (p3d_direct_to_code mode)", flush=True)

    pal_txt = (
        "EXACT REFERENCE IMAGE HEX COLORS (MUST use DISTINCT hex constants for separate physical sub-parts — NEVER paint the whole object one single color!):\n"
        + "\n".join(f"  - {c['hex']} ({c['pct']}%)" for c in palette)
        if palette
        else ""
    )
    use_compact_bp = "pocket3d-coder" in coder_dir.name.lower()
    bp_txt = (
        json.dumps(blueprint, ensure_ascii=False, separators=(",", ":"))
        if (blueprint and use_compact_bp)
        else (json.dumps(blueprint, indent=2, ensure_ascii=False) if blueprint else bp_raw[:2500])
    )

    # Stages 2 & 3: Iterative Multi-Part Code Synthesis -> Cycles PBR Render -> Side-by-Side Vision-Diff Repair!
    rounds: list[dict[str, Any]] = []
    best_round: dict[str, Any] | None = None
    peak_mem = s1_peak
    prev_code = ""
    prev_critique = ""
    stopped_by_time_budget = False

    for vround in range(1, max(1, int(max_visual_rounds)) + 1):
        elapsed_now = time.monotonic() - t0
        if vround > 1 and best_round is not None and best_round.get("build_ok") and elapsed_now >= time_budget_s:
            stopped_by_time_budget = True
            print(
                f"  [{item_id}] [Soft Time-Budget Guard] Elapsed {elapsed_now:.1f}s >= {time_budget_s:.0f}s — "
                f"gracefully preserving monotonic best Round {best_round['round']} instead of timing out!",
                flush=True,
            )
            break
        _prog(
            2 if vround == 1 else 3,
            f"Stage 2 (Round {vround}/{max_visual_rounds}): {coder_dir.name} synthesizing high-craft multi-part p3d_kit+sand3d code...",
            f"ขั้น 2 (รอบ {vround}/{max_visual_rounds}): {coder_dir.name} กำลังเขียนโค้ด 3D แยกชิ้นส่วน p3d_kit+sand3d...",
            extra={"blueprint": blueprint, "palette": palette},
        )

        # Build prompt for Stage 2 Coder (Initial build OR Vision-Diff targeted repair)
        if vround == 1 or not prev_code:
            if use_direct_text:
                coder_user = (
                    f"USER REQUEST (Thai/English): {prompt}\n\n"
                    f"Design accurate real-world 3D proportions with zero floating parts and write the complete parametric `def build():` script using `p3d_kit as pk` and `sand3d as s3d`."
                )
            else:
                coder_user = (
                    f"USER REQUEST (Thai/English): {prompt}\n\n"
                    f"{pal_txt}\n\n"
                    f"STAGE-1 PART ARCHITECT BLUEPRINT:\n```json\n{bp_txt}\n```\n\n"
                    f"Write a clean, proportional, zero-floating-part parametric `def build():` script using `p3d_kit as pk` and `sand3d as s3d`."
                )
        else:
            coder_user = (
                f"USER REQUEST: {prompt}\n\n"
                f"{pal_txt}\n\n"
                f"YOUR PREVIOUS MULTI-PART CODE:\n```python\n{prev_code}\n```\n\n"
                f"VISUAL QUALITY INSPECTOR CRITIQUE (comparing Target 2D vs your rendered 3D views):\n"
                f"{prev_critique}\n\n"
                f"Fix EVERY discrepancy listed above while keeping all working parts intact. "
                f"Output ONLY the complete updated ```python ... ``` script."
            )

        # Compile + 3D Connectivity self-repair inside ONE loaded Coder session (zero extra model reload!)
        cand_code = ""
        verify_dict: dict[str, Any] = {}
        best_try_code = ""
        best_try_vr: dict[str, Any] = {}
        gen_s_total = 0.0
        glb_path = glb_dir / f"{item_id}_r{vround}.glb"
        tmp_try_glb = glb_dir / f"{item_id}_r{vround}_try.glb"

        use_compact_sys = "pocket3d-coder" in coder_dir.name.lower()
        coder_sys = COMPACT_CODER_SYSTEM if use_compact_sys else STAGE2_CODER_SYSTEM

        with MLXCoderClient(model_dir=coder_dir, enable_thinking=False) as coder:
            cur_prompt = coder_user
            for try_i in range(1, max(1, int(max_code_retries)) + 1):
                if try_i > 1 and (time.monotonic() - t0) >= time_budget_s and (best_try_vr.get("build_ok") or (best_round and best_round.get("build_ok"))):
                    stopped_by_time_budget = True
                    print(
                        f"  [{item_id}] [Soft Time-Budget Guard] Skipping retry #{try_i} at {time.monotonic()-t0:.1f}s to preserve compiled mesh.",
                        flush=True,
                    )
                    break
                temp_i = 0.08 if try_i == 1 else (0.45 if try_i == 2 else 0.72)
                gen = coder.generate(
                    cur_prompt,
                    system_prompt=coder_sys,
                    max_new_tokens=2200,
                    temperature=temp_i,
                    seed=100 * vround + 37 * try_i,
                )
                gen_s_total += float(gen.get("elapsed_seconds") or 0.0)
                cand_code = extract_python_code(str(gen.get("text") or ""))
                vr = verify_code(cand_code, save_glb_to=tmp_try_glb, timeout=45)
                verify_dict = vr.to_dict()
                print(
                    f"  [{item_id}] R{vround}.try#{try_i} | build={vr.build_ok} | conn={vr.connected_ok}({vr.component_count}c,gap={vr.max_part_gap_mm}mm) | "
                    f"meshes={vr.mesh_count} | faces={vr.faces} | {gen.get('elapsed_seconds', 0):.1f}s ({gen.get('n_tokens', 0)} tok)"
                    + (f" | ERR={vr.error}" if not vr.build_ok else ""),
                    flush=True,
                )
                # Keep best compiled candidate from this round even if a later repair retry regresses
                cand_rank = (int(vr.build_ok), int(vr.connected_ok), -float(vr.max_part_gap_mm), int(vr.mesh_count))
                best_rank = (
                    int(best_try_vr.get("build_ok", False)),
                    int(best_try_vr.get("connected_ok", False)),
                    -float(best_try_vr.get("max_part_gap_mm", 9999.0)),
                    int(best_try_vr.get("mesh_count", 0)),
                )
                if not best_try_vr or cand_rank > best_rank:
                    best_try_code = cand_code
                    best_try_vr = verify_dict
                    if vr.build_ok and tmp_try_glb.is_file():
                        shutil.copy2(tmp_try_glb, glb_path)

                if vr.build_ok and vr.connected_ok:
                    break
                if not vr.build_ok:
                    api_hint = ""
                    if "attribute" in str(vr.error or "").lower() or "has no attribute" in str(vr.error or "").lower():
                        api_hint = (
                            "\nVALID `pk` FUNCTIONS ONLY (NEVER invent nonexistent helpers!): "
                            "`pk.dome`, `pk.spherical_patch`, `pk.torus`, `pk.revolve`, `pk.tube_path`, "
                            "`pk.bevel_box`, `pk.bevel_cyl`, `pk.rounded_ring`, `pk.pbr`, `pk.place`, `pk.group`.\n"
                        )
                    cur_prompt = (
                        f"Your Python script failed to compile in Blender/sand3d with this EXACT error:\n"
                        f"{vr.error}\n"
                        f"{api_hint}\n"
                        f"Broken script:\n```python\n{cand_code}\n```\n\n"
                        f"Fix the bug using ONLY valid `p3d_kit as pk` and `sand3d as s3d` calls and output ONLY the fixed ```python ... ``` script."
                    )
                else:
                    # Compiled, BUT deterministic 3D Connectivity Verifier detected floating/detached parts!
                    det_txt = "\n".join(f"  - {d}" for d in vr.detached_parts)
                    print(f"    [3D Connectivity Guard] Triggering instant coordinate repair:\n{det_txt}", flush=True)
                    cur_prompt = (
                        f"Your script compiled, BUT our 3D Geometry Connectivity Verifier detected DETACHED FLOATING PARTS!\n"
                        f"{det_txt}\n\n"
                        f"REMEMBER:\n"
                        f"- `pk.dome` and `pk.spherical_patch` ALREADY span around `(0,0,0)` — NEVER place them at `z=+R` or `z=-R`!\n"
                        f"- Every sub-part MUST physically touch or slightly overlap (`>=1mm`) its neighbor with ZERO air gap.\n"
                        f"- Front buttons/lenses sit at `y = -R` (or `y = -BODY_D/2`) with `rx=90`.\n\n"
                        f"Broken floating script:\n```python\n{cand_code}\n```\n\n"
                        f"Fix ALL floating part coordinates now and output ONLY the complete fixed ```python ... ``` script."
                    )
            peak_mem = max(peak_mem, coder.peak_memory_gib())

        if tmp_try_glb.is_file():
            try:
                tmp_try_glb.unlink()
            except Exception:
                pass
        cand_code = best_try_code
        verify_dict = best_try_vr

        round_rec: dict[str, Any] = {
            "round": vround,
            "gen_seconds": round(gen_s_total, 2),
            "build_ok": bool(verify_dict.get("build_ok")),
            "connected_ok": bool(verify_dict.get("connected_ok", True)),
            "component_count": int(verify_dict.get("component_count") or 1),
            "max_part_gap_mm": float(verify_dict.get("max_part_gap_mm") or 0.0),
            "detached_parts": list(verify_dict.get("detached_parts") or []),
            "mesh_count": int(verify_dict.get("mesh_count") or 0),
            "faces": int(verify_dict.get("faces") or 0),
            "extents_mm": verify_dict.get("extents_mm") or verify_dict.get("extents"),
            "reward": float(verify_dict.get("reward") or 0.0),
            "error": verify_dict.get("error"),
            "code": cand_code,
            "glb_path": str(glb_path) if verify_dict.get("build_ok") and glb_path.is_file() else None,
            "render_4view": None,
            "render_hero": None,
            "render_diff": None,
            "critic": None,
            "vision_diff_critique": None,
            "looks_good": False,
            "composite": float(verify_dict.get("reward") or 0.0) * 0.5,
        }

        if round_rec["build_ok"] and round_rec["glb_path"]:
            p_4v = ren_dir / f"{item_id}_r{vround}_4view.png"
            p_hero = ren_dir / f"{item_id}_r{vround}_hero.png"
            p_diff = ren_dir / f"{item_id}_r{vround}_diff.png" if (image_path and image_path.is_file()) else None

            _prog(
                3,
                f"Stage 3 (Round {vround}/{max_visual_rounds}): Rendering Cycles PBR 4-View & running WePM-4B Side-by-Side Vision-Diff...",
                f"ขั้น 3 (รอบ {vround}/{max_visual_rounds}): กำลังเรนเดอร์ Cycles PBR 4 มุม และให้ WePM-4B ตรวจเทียบภาพรายชิ้น...",
                extra={"blueprint": blueprint, "palette": palette},
            )
            r_samples = max(12, cycles_samples - 2) if vround < max_visual_rounds else cycles_samples
            r_ok, ren_s, r_err = _render_cycles_studio(
                glb_path,
                p_4v,
                out_hero=p_hero,
                target_image=image_path,
                out_diff=p_diff,
                samples=r_samples,
                res=384,
            )
            round_rec["render_seconds"] = ren_s
            if r_ok:
                round_rec["render_4view"] = str(p_4v)
                round_rec["render_hero"] = str(p_hero) if p_hero.is_file() else None
                round_rec["render_diff"] = str(p_diff) if (p_diff and p_diff.is_file()) else None

                color_audit_res = (
                    audit_color_fidelity(
                        target_image_path=image_path,
                        render_4view_path=p_4v,
                        code=cand_code,
                        mesh_count=round_rec["mesh_count"],
                    )
                    if (image_path and image_path.is_file())
                    else None
                )
                round_rec["color_audit"] = color_audit_res
                color_ok = bool((color_audit_res or {}).get("passed", True))
                if color_audit_res and not color_ok:
                    print(
                        f"  [{item_id}] [Deterministic Color Audit FAIL] collapse={color_audit_res['monochrome_collapse']} "
                        f"cov={color_audit_res['color_coverage']} code_hex={color_audit_res['code_unique_hex_count']} "
                        f"missing={[m['hex'] for m in color_audit_res['missing_colors']]}",
                        flush=True,
                    )

                critic_dict, diff_text, looks_good, c_s, c_peak = _run_stage3_vision_diff(
                    prompt=prompt,
                    target_image=image_path,
                    render_4view=p_4v,
                    render_diff=p_diff,
                    geom_reward=round_rec["reward"],
                    mesh_count=round_rec["mesh_count"],
                    connected_ok=round_rec["connected_ok"],
                    detached_parts=round_rec["detached_parts"],
                    color_audit=color_audit_res,
                    vlm_dir=vlm_dir,
                )
                peak_mem = max(peak_mem, c_peak)
                round_rec["critic"] = critic_dict
                round_rec["critic_seconds"] = c_s
                round_rec["vision_diff_critique"] = diff_text
                round_rec["looks_good"] = looks_good
                # Reward connected multi-part craft; penalize floating/detached or monochrome-collapsed assemblies!
                mp_bonus = 0.04 if (round_rec["mesh_count"] >= 4 and round_rec["connected_ok"]) else 0.0
                conn_pen = 0.0 if round_rec["connected_ok"] else 0.35
                color_pen = 0.0 if color_ok else 0.22
                round_rec["composite"] = round(
                    max(0.0, min(1.0, float(critic_dict.get("composite_score") or 0.0) + mp_bonus - conn_pen - color_pen)),
                    4,
                )
                print(
                    f"  [{item_id}] R{vround} Cycles ({ren_s}s) + Vision-Diff ({c_s}s) | conn={round_rec['connected_ok']} | color={color_ok} | "
                    f"vis={critic_dict.get('visual_sim_256d')} | JEV={critic_dict.get('p_accurate_multipart')} | C={round_rec['composite']} | pass={looks_good}\n"
                    f"    Critique: {diff_text[:260].replace(chr(10), ' ')}",
                    flush=True,
                )
                prev_code = cand_code
                prev_critique = diff_text
            else:
                print(f"  [{item_id}] R{vround} Cycles render error: {r_err}", flush=True)
                prev_code = cand_code
                prev_critique = f"Render check failed: {r_err}"
        else:
            # Propagate compile failure into next round so we never repeat the identical failing script!
            prev_code = cand_code
            prev_critique = f"Previous build failed with error: {round_rec.get('error')}. Rewrite cleanly using valid p3d_kit/sand3d calls."

        rounds.append(round_rec)
        if best_round is None or (
            int(round_rec["build_ok"]),
            int(round_rec["connected_ok"]),
            round_rec["composite"],
            round_rec["mesh_count"],
        ) > (
            int(best_round["build_ok"]),
            int(best_round["connected_ok"]),
            best_round["composite"],
            best_round["mesh_count"],
        ):
            best_round = round_rec

        # Early exit ONLY if Cycles build succeeded, 100% CONNECTED, Color Audit PASSED, >=3 parts, high composite, AND Vision-Diff/JEV passed!
        jev_p = float((round_rec.get("critic") or {}).get("p_accurate_multipart") or 0.0)
        vis_s = float((round_rec.get("critic") or {}).get("visual_sim_256d") or 0.0)
        ca_ok = bool((round_rec.get("color_audit") or {}).get("passed", True))
        if (
            round_rec["build_ok"]
            and round_rec["connected_ok"]
            and ca_ok
            and round_rec["mesh_count"] >= 3
            and (
                (round_rec["composite"] >= 0.88 and round_rec.get("looks_good"))
                or (round_rec["composite"] >= 0.94 and jev_p >= 0.88 and vis_s >= 0.84)
            )
        ):
            break

    # Copy monotonic best outputs to canonical `*_best.*` paths
    best_glb = glb_dir / f"{item_id}_best.glb"
    best_4v = ren_dir / f"{item_id}_best_4view.png"
    best_hero = ren_dir / f"{item_id}_best_hero.png"
    best_diff = ren_dir / f"{item_id}_best_diff.png"
    best_code = (best_round or {}).get("code") or ""
    if best_round and best_round.get("glb_path") and Path(best_round["glb_path"]).is_file():
        shutil.copy2(best_round["glb_path"], best_glb)
    if best_round and best_round.get("render_4view") and Path(best_round["render_4view"]).is_file():
        shutil.copy2(best_round["render_4view"], best_4v)
    if best_round and best_round.get("render_hero") and Path(best_round["render_hero"]).is_file():
        shutil.copy2(best_round["render_hero"], best_hero)
    if best_round and best_round.get("render_diff") and Path(best_round["render_diff"]).is_file():
        shutil.copy2(best_round["render_diff"], best_diff)
    if best_code:
        (out_dir / f"{item_id}_best.py").write_text(best_code, encoding="utf-8")

    params = [p.to_public() for p in extract_parameters(best_code)] if best_code else []
    result = {
        "ok": bool(best_round and best_round.get("build_ok")),
        "item_id": item_id,
        "prompt": prompt,
        "engine_used": "multipart_architect_v5",
        "model": f"{vlm_dir.name} + {coder_dir.name} (Track A v5)",
        "palette": palette,
        "blueprint": blueprint,
        "best_round": (best_round or {}).get("round", 1),
        "best_build_ok": bool(best_round and best_round.get("build_ok")),
        "connected_ok": bool(best_round and best_round.get("connected_ok", True)),
        "component_count": int((best_round or {}).get("component_count") or 1),
        "max_part_gap_mm": float((best_round or {}).get("max_part_gap_mm") or 0.0),
        "detached_parts": list((best_round or {}).get("detached_parts") or []),
        "best_reward": float((best_round or {}).get("reward") or 0.0),
        "best_composite": float((best_round or {}).get("composite") or 0.0),
        "mesh_count": int((best_round or {}).get("mesh_count") or 0),
        "faces": int((best_round or {}).get("faces") or 0),
        "extents_mm": (best_round or {}).get("extents_mm"),
        "params_count": len(params),
        "params": params,
        "best_glb_path": str(best_glb) if best_glb.is_file() else None,
        "best_render_path": str(best_4v) if best_4v.is_file() else None,
        "best_hero_path": str(best_hero) if best_hero.is_file() else None,
        "best_diff_path": str(best_diff) if best_diff.is_file() else None,
        "code": best_code,
        "critic": (best_round or {}).get("critic"),
        "color_audit": (best_round or {}).get("color_audit"),
        "vision_diff_critique": (best_round or {}).get("vision_diff_critique"),
        "stopped_by_time_budget": stopped_by_time_budget,
        "peak_memory_gib": round(peak_mem, 3),
        "total_seconds": round(time.monotonic() - t0, 2),
        "rounds": [{k: v for k, v in r.items() if k != "code"} for r in rounds],
    }
    (out_dir / f"{item_id}_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--item-id", default="p3d_v5_obj")
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase9_track_a_poc")
    ap.add_argument("--coder-dir", type=Path, default=QWEN25_CODER_7B)
    ap.add_argument("--vlm-dir", type=Path, default=WEPM_4B_VLM)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--samples", type=int, default=18)
    args = ap.parse_args()

    res = run_multipart_architect(
        prompt=args.prompt,
        out_dir=args.out_dir / args.item_id,
        item_id=args.item_id,
        image_path=args.image,
        coder_dir=args.coder_dir,
        vlm_dir=args.vlm_dir,
        max_visual_rounds=args.rounds,
        cycles_samples=args.samples,
    )
    print("\n=== TRACK A MULTI-PART ARCHITECT RESULT ===")
    print(json.dumps({k: v for k, v in res.items() if k not in ("code", "params", "blueprint")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
