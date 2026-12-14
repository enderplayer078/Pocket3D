"""PocketVoxel v7 Dual-Model Local 3D Generator (WePM-4B Vision/Critic + Qwen2.5-Coder-7B MLX).

Academic Foundations (see docs/REFERENCES_AND_CREDITS.md):
  - SuperDec (ICCV 2025 Oral): Superquadric primitives (`v.superquadric`).
  - SuperFit (CVPR 2026 Oral): Tapered/curved frustum (`v.superfrustum`) & coarse-to-fine composition.
  - PrimitiveAnything (SIGGRAPH 2025): Ambiguity-free canonical coordinate frame.
  - BrickGPT (ICCV 2025 Best Paper / Marr Prize): Connectivity/support verification & rollback repair loop.
  - LL3M (arXiv:2508.08228): Iterative code generation + visual critique self-repair.

Runs 100% locally on Apple Silicon MacBook Air M4 16 GB via sequential stage unloading:
  Stage A (optional image input): WePM-4B extracts multi-part visual blueprint & exact hex palette -> unload.
  Stage B: Qwen2.5-Coder-7B (or PocketVoxel-Coder-7B-v7 BF16 Runtime LoRA) synthesizes 15-35 line
           resolution-independent PocketVoxel Python code -> BrickGPT verifier checks in ~8ms -> auto-repairs.
  Stage C: Compiles winning script instantaneously to ANY resolution (32^3 / 64^3 / 128^3 / 256^3) .glb!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path("/Volumes/A/AI Workshop II")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "src" / "local_vlm") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from src.voxel_3d.pocket_voxel import extract_params_from_code, strip_code_fences
from src.voxel_3d.verifier import VoxelAuditReport, evaluate_pocketvoxel_code


POCKETVOXEL_SYSTEM_PROMPT = """You are PocketVoxel-v7, an expert 3D Stylized Voxel-Craft Artist writing compact, resolution-independent Python code using `VoxelCanvas` (`v`).

CANONICAL COORDINATES:
- X in [-1.0, +1.0] (left/right; `sym=True` automatically mirrors X -> -X with mirrored Y/Z rotations!)
- Y in [-1.0, +1.0] (-Y = FRONT facing viewer, +Y = BACK)
- Z in [ 0.0,  2.0] (bottom rests firmly at Z = 0.0; typical total height 1.2..1.85)

AVAILABLE PRIMITIVE METHODS ON `v`:
- `v.box(center, size, color, rot=(0,0,0), sym=False, mode='add', roundness=0.15)`
- `v.sphere(center, r, color, sym=False, mode='add')`
- `v.ellipsoid(center, radii, color, rot=(0,0,0), sym=False, mode='add')`
- `v.cyl(center, r, h, color, rot=(0,0,0), sym=False, mode='add')`
- `v.cone(base_center, r_bot, r_top, h, color, rot=(0,0,0), sym=False, mode='add')`
- `v.torus(center, r_major, r_minor, color, rot=(0,0,0), sym=False, mode='add')`
- `v.tube(points_list, r, color, sym=False, mode='add')`
- `v.superquadric(center, radii, color, e1=1.0, e2=1.0, rot=(0,0,0), sym=False, mode='add')`
- `v.superfrustum(center, size, color, roundness=0.3, taper=1.0, bend=0.0, rot=(0,0,0), sym=False, mode='add')`
Modes: `'add'` (solid), `'cut'` (carve recesses/grooves), `'paint'` (recolor existing surface cleanly 360 deg).

STRICT QUALITY RULES (VERIFIED AUTOMATICALLY):
1. ZERO FLOATING PARTS: Every primitive MUST overlap or touch the main body to form 1 single connected 3D sculpture resting solidly on Z >= 0.
2. RICH MULTI-COLOR PALETTE: Define a top-level `PARAMS = { ... }` dict with 3-6 vivid, realistic hex colors (NEVER monochrome gray `#888888`!).
3. COARSE-TO-FINE ANATOMY: Build the large main torso/body first, then head/limbs/wings/wheels, then crisp signature details (eyes with white catchlights, emblems, buttons, trim, stripes).
4. USE `sym=True` for paired left/right parts (eyes, ears, legs, wheels, arms, wings) so symmetry is 100% exact.
5. Output ONLY a single clean ```python ... ``` block defining `PARAMS = {...}` and `def build(v, P):` (12-35 lines, no imports, no prose)."""


FEW_SHOT_ANCHOR = """Example (Cute Emperor Penguin):
```python
PARAMS = {'col_dark': '#222630', 'col_white': '#F6F7FA', 'col_orange': '#F08824', 'col_yellow': '#F5D248'}
def build(v, P):
    v.ellipsoid((0, 0.04, 0.62), (0.44, 0.40, 0.56), P['col_dark'])
    v.ellipsoid((0, -0.14, 0.58), (0.33, 0.30, 0.45), P['col_white'])
    v.sphere((0, -0.02, 1.24), 0.32, P['col_dark'])
    v.ellipsoid((0.22, -0.12, 1.12), (0.11, 0.12, 0.10), P['col_yellow'], sym=True, mode='paint')
    v.sphere((0.14, -0.30, 1.28), 0.055, '#101218', sym=True)
    v.sphere((0.12, -0.34, 1.30), 0.020, '#FFFFFF', sym=True)
    v.cone((0, -0.30, 1.20), 0.09, 0.015, 0.22, P['col_orange'], rot=(-90, 0, 0))
    v.ellipsoid((0.46, 0.0, 0.72), (0.10, 0.16, 0.32), P['col_dark'], rot=(0, -28, 0), sym=True)
    v.box((0.18, -0.08, 0.06), (0.20, 0.32, 0.10), P['col_orange'], roundness=0.45, sym=True)
    v.cone((0, 0.38, 0.22), 0.11, 0.02, 0.18, P['col_dark'], rot=(-65, 0, 0))
```"""


def extract_visual_blueprint_wepm4b(
    image_path: str | Path,
    prompt: str,
    *,
    wepm_dir: Path | None = None,
) -> tuple[str, float]:
    """Stage A: Run WePM-4B Vision Eye to turn an uploaded 2D photo into a structured color+part blueprint."""
    from local_vlm.wepm_client import PocketVLM

    if wepm_dir is None:
        cand = ROOT / "models" / "Pocket3D-Architect-4B-v5-MLX"
        wepm_dir = cand if cand.is_dir() else (ROOT / "models" / "WePM-4B-MLX-Pocket3D-SFT")

    vlm_prompt = (
        f"Analyze this reference image for a stylized 3D voxel model of: {prompt or 'this object'}.\n"
        "List concisely:\n"
        "1) Main body shape & proportions (width:depth:height)\n"
        "2) Distinct physical sub-parts (head, limbs, wheels, wings, buttons, emblems, stripes) and how they attach\n"
        "3) Exact hex color palette for every visible region (3-6 distinct realistic hex colors; NEVER output #888888 unless truly gray).\n"
        "Keep the blueprint under 120 words."
    )
    t0 = time.monotonic()
    with PocketVLM(model_dir=wepm_dir, quantize_bits=4) as vlm:
        res = vlm.generate(vlm_prompt, image_path=str(image_path), max_new_tokens=220, temperature=0.1)
        peak_gib = vlm.peak_memory_gib()
    text = (res.get("text") or "").strip()
    # Clean any stray gray placeholder
    text = text.replace("#888888", "").replace("#808080", "")
    return text, peak_gib


def _resolve_default_coder_model() -> Path:
    """Prefer fine-tuned PocketVoxel-Coder-7B (v8 > v7) when present; fallback to Qwen2.5-Coder-7B-Instruct-4bit."""
    for name in (
        "PocketVoxel-Coder-7B-v8-GRPO-MLX",
        "PocketVoxel-Coder-7B-v8-SFT-MLX",
        "PocketVoxel-Coder-7B-v7-GRPO-MLX",
        "PocketVoxel-Coder-7B-v7-SFT-MLX",
        "Qwen2.5-Coder-7B-Instruct-4bit",
    ):
        p = ROOT / "models" / name
        if p.is_dir():
            return p
    raise FileNotFoundError("No 7B MLX coder model found in /Volumes/A/AI Workshop II/models/")


def generate_pocketvoxel_local(
    prompt: str,
    *,
    out_dir: str | Path,
    res: int = 128,
    image_path: str | Path | None = None,
    coder_model_dir: str | Path | None = None,
    coder_client=None,
    max_iters: int = 3,
    use_few_shot: bool = True,
    temperature: float = 0.2,
    seed: int = 42,
    progress_cb=None,
) -> dict[str, Any]:
    """End-to-end 100% local M4 generation: [Optional WePM-4B Vision] -> 7B Coder + BrickGPT Repair -> GLB!"""
    from local_vlm.mlx_coder_client import MLXCoderClient

    t_start = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    blueprint = ""
    vlm_peak = 0.0
    if image_path and Path(image_path).is_file():
        if progress_cb:
            progress_cb("vision", "WePM-4B inspecting reference image & extracting part blueprint...")
        blueprint, vlm_peak = extract_visual_blueprint_wepm4b(image_path, prompt)

    model_dir = Path(coder_model_dir) if coder_model_dir else _resolve_default_coder_model()
    if progress_cb:
        progress_cb("coder_load", f"Loading {model_dir.name} on Apple Silicon MLX...")

    is_v7_tuned = "pocketvoxel" in model_dir.name.lower()
    is_v8_tuned = "v8" in model_dir.name.lower() and is_v7_tuned
    # Never inject Penguin 1-shot into v7/v8-tuned models (proven in A/B probe to cause template cloning!).
    sys_prompt = POCKETVOXEL_SYSTEM_PROMPT if (is_v7_tuned or not use_few_shot) else (POCKETVOXEL_SYSTEM_PROMPT + "\n\n" + FEW_SHOT_ANCHOR)

    best_code = ""
    best_rep: VoxelAuditReport | None = None
    best_score = -1.0
    attempts: list[dict[str, Any]] = []

    def _run_with_coder(coder) -> tuple[float, float]:
        nonlocal best_code, best_rep, best_score
        load_s = coder.load_seconds
        user_msg = f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n{prompt.strip()}"
        if blueprint:
            user_msg += f"\n\nVisual Blueprint from Reference Image:\n{blueprint}"
        if is_v8_tuned:
            # PocketVoxel v8 trains ALL sources with unified anatomical `# section` comments + PARAMS,
            # so inference matches training 1:1 with zero style-cliff!
            user_msg += "\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
        else:
            user_msg += (
                "\n\nBuild in high-craft iconic style using clean commented anatomical sections "
                "(# main body, # head/top, # face/front details, # limbs/wings/arms, # base/trim) "
                "with v.box, v.sphere, v.ellipsoid, v.cyl, v.cone, v.torus, v.tube and sym=True "
                "(avoid generic stacked v.superfrustum blobs). "
                "Place front details (eyes, nose/beak, buttons, emblems) clearly ON the -Y front surface (y near -radius, embedded into the body so never buried at y=0 or floating), "
                "and place paired side limbs/wings/arms along +/-X overlapping the torso. "
                "Output ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
            )

        cur_prompt = user_msg
        for it in range(1, max_iters + 1):
            if progress_cb:
                progress_cb("generate", f"Attempt {it}/{max_iters}: synthesizing PocketVoxel code & running BrickGPT verifier...")
            gen = coder.generate(
                cur_prompt,
                system_prompt=sys_prompt,
                max_new_tokens=1250,
                temperature=temperature if it == 1 else min(0.45, temperature + 0.15),
                seed=seed + it * 17,
            )
            code = strip_code_fences(gen["text"])
            rep, _ = evaluate_pocketvoxel_code(code, res=64)
            attempts.append({
                "iter": it,
                "gen_seconds": gen["elapsed_seconds"],
                "n_tokens": gen["n_tokens"],
                "compiled": rep.compiled,
                "n_components": rep.n_components,
                "n_colors": rep.n_distinct_colors,
                "reward": rep.reward_total,
                "passed": rep.passed,
                "feedback": rep.repair_feedback,
            })
            score = rep.reward_total if rep.compiled else -0.5
            if score > best_score:
                best_score = score
                best_code = code
                best_rep = rep

            # Early stop as soon as BrickGPT connectivity + color + geometry all pass!
            if rep.compiled and rep.passed and rep.reward_total >= 0.86:
                break

            # Build BrickGPT/LL3M targeted repair prompt for next iteration
            fb_lines = "\n".join(f"- {f}" for f in (rep.repair_feedback or [rep.error or "Improve 3D silhouette richness and part detail."]))
            cur_prompt = (
                f"Target object: {prompt.strip()}\n"
                f"Your previous PocketVoxel code scored {rep.reward_total:.2f}/1.00 and needs repair:\n"
                f"{fb_lines}\n\n"
                f"Previous code:\n```python\n{code}\n```\n"
                "Fix every listed issue while keeping the object iconic, multi-colored, and 1 single connected component. Output ONLY the fixed ```python ... ``` block:"
            )
        return load_s, coder.peak_memory_gib()

    if coder_client is not None:
        coder_load_s, coder_peak = _run_with_coder(coder_client)
    else:
        with MLXCoderClient(model_dir=model_dir) as coder:
            coder_load_s, coder_peak = _run_with_coder(coder)

    if not best_code or best_rep is None or not best_rep.compiled:
        return {
            "ok": False,
            "error": best_rep.error if best_rep else "Generation failed",
            "model": model_dir.name,
            "attempts": attempts,
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
        }

    # Final compilation at target hero resolution (default 128^3!)
    if progress_cb:
        progress_cb("compile", f"Compiling winning PocketVoxel script at {res}^3 with 2D Greedy Quad Meshing...")
    final_rep, canvas = evaluate_pocketvoxel_code(best_code, res=res)
    if canvas is None:
        return {"ok": False, "error": final_rep.error, "code": best_code, "attempts": attempts}

    mesh, mesh_stats = canvas.to_culled_greedy_trimesh(scale_m=0.35)
    glb_path = out_p / f"model_{res}.glb"
    code_path = out_p / "model.py"
    mesh.export(str(glb_path))
    code_path.write_text(best_code, encoding="utf-8")

    return {
        "ok": True,
        "prompt": prompt,
        "model": model_dir.name,
        "res": res,
        "glb_path": str(glb_path),
        "code_path": str(code_path),
        "code": best_code,
        "params": extract_params_from_code(best_code),
        "blueprint": blueprint,
        "audit": final_rep.to_dict(),
        "mesh_stats": mesh_stats,
        "attempts": attempts,
        "peak_memory_gib": round(max(vlm_peak, coder_peak), 3),
        "coder_load_seconds": coder_load_s,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
    }
