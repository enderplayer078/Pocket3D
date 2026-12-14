"""Pocket3D v3 Prototype — 100% Local LLM Isometric 3D Room Composer + Spatial Verifier Closed-Loop.

Uses our own Local MLX LLM (`Qwen2.5-Coder-7B-Instruct-4bit` or `WePM-4B-MLX-Pocket3D-SFT`) to design
a complete Isometric 3D Room Layout JSON from ANY Thai/English prompt -> verifies 0 collisions &
0 out-of-bounds via `spatial_verifier.py` (with automatic closed-loop LLM self-repair, k <= 3) ->
compiles real modular `sand3d` 3D geometry to `.glb` -> renders Cycles PBR Isometric beauty shot ->
evaluates with `WePM-4B` Mode E + Mode J Visual Critic!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.mlx_coder_client import MLXCoderClient  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from scene_3d.room_modules import ASSET_CATALOG  # noqa: E402
from scene_3d.spatial_verifier import SpatialVerifyResult, resolve_semantic_layout, verify_room_layout  # noqa: E402
from studio.visual_critic import evaluate_visual_fidelity  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RENDER_ISO_SCRIPT = ROOT / "src" / "scene_3d" / "render_isometric_room.py"
MODELS_DIR = ROOT / "models"
WEPM_4B_SFT = MODELS_DIR / "WePM-4B-MLX-Pocket3D-SFT"
QWEN25_CODER_7B = MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit"


def _build_catalog_text() -> str:
    lines = []
    for k, v in ASSET_CATALOG.items():
        tag = "walkable rug" if v["walkable"] else ("wall-aligned" if v["wall_prefer"] else "free-standing")
        lines.append(f"  - `{k}`: default {v['w']}x{v['d']}x{v['h']} mm ({tag}) — {v['desc']}")
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are Pocket3D Scene Director, an expert Isometric 3D Interior Architect.
Given a Thai or English room description, output a rich, harmonious Isometric Room Design JSON.
Our deterministic 2D Spatial Constraint Solver will resolve exact millimeter coordinates from your semantic `zone` choices with zero collisions!

SEMANTIC ZONES (use ONLY these exact `zone` values):
- Back Wall (+Y): `"back_left"`, `"back_center"`, `"back_right"`
- Left Wall (-X): `"left_back"`, `"left_center"`, `"left_front"`
- Open Floor: `"center"`, `"front_center"`, `"front_right"`, `"right_center"`
- Dependent Placement: `"in_front_of:<item_name>"` (e.g., `"in_front_of:desk_1"` for a chair facing a desk, or `"in_front_of:sofa_1"` for a coffee table in front of a sofa!)

AVAILABLE MODULAR 3D ASSETS (use ONLY these exact `type` names):
{_build_catalog_text()}

OUTPUT FORMAT — return ONLY one valid ```json ... ``` block:
```json
{{
  "room": {{
    "width_mm": 3600,
    "depth_mm": 3600,
    "height_mm": 2350,
    "lighting": "cozy",
    "wall_color": "#f3ead8",
    "floor_color": "#c59868",
    "floor_material": "oak",
    "trim_color": "#e8dcc6",
    "window_wall": "back",
    "neon_strip": false,
    "neon_color": "#8b5cf6"
  }},
  "items": [
    {{"type": "bed", "name": "bed_1", "zone": "back_left", "color": "#d9cbb8", "accent_color": "#9f7247"}},
    {{"type": "desk", "name": "desk_1", "zone": "back_right", "color": "#b58555", "accent_color": "#262a32"}},
    {{"type": "chair", "name": "chair_1", "zone": "in_front_of:desk_1", "color": "#d8cfc4", "accent_color": "#9c6f44"}}
  ]
}}
```
Allowed `lighting`: `"cozy"`, `"gamer"`, `"daylight"`. Allowed `window_wall`: `"back"`, `"left"`, `"both"`, `"none"`.
Choose 7 to 10 complementary furniture & decor items (include a rug and at least 1 lamp or plant) with harmonious hex colors matching the requested style!"""


def extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    if not raw.startswith("{"):
        i = raw.find("{")
        j = raw.rfind("}")
        if i != -1 and j != -1 and j > i:
            raw = raw[i : j + 1]
    try:
        return json.loads(raw)
    except Exception:
        return None


def compile_layout_to_glb(layout_json_path: Path, out_glb: Path) -> dict[str, Any]:
    runner = r'''
import json, sys, time
from pathlib import Path
import sand3d as s3d, trimesh
sys.path.insert(0, "/Volumes/A/AI Workshop II/src")
from scene_3d.room_modules import build_room_from_layout

t0 = time.monotonic()
layout = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_glb = Path(sys.argv[2])
out_glb.parent.mkdir(parents=True, exist_ok=True)
s3d.empty_scene()
root = build_room_from_layout(layout)
s3d.export(root, str(out_glb))
loaded = trimesh.load(str(out_glb))
geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
print("__ROOM_GLB__" + json.dumps({
    "ok": True,
    "glb_bytes": out_glb.stat().st_size,
    "mesh_count": len(geoms),
    "faces": sum(len(g.faces) for g in geoms if hasattr(g, "faces")),
    "build_seconds": round(time.monotonic() - t0, 2),
}))
'''
    proc = subprocess.run(
        [str(SAND3D_PYTHON), "-c", runner, str(layout_json_path), str(out_glb)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__ROOM_GLB__"):
            return json.loads(line[len("__ROOM_GLB__") :])
    err = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
    return {"ok": False, "error": " | ".join(err)}


def generate_isometric_room(
    *,
    prompt: str,
    out_dir: Path,
    item_id: str,
    model_dir: Path = QWEN25_CODER_7B,
    max_iters: int = 3,
    samples: int = 36,
    res: int = 896,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    is_coder = not (model_dir / "runtime").is_dir()
    llm_ctx = MLXCoderClient(model_dir=model_dir, enable_thinking=False) if is_coder else PocketVLM(model_dir=model_dir, quantize_bits=4)

    attempts: list[dict[str, Any]] = []
    best_layout: dict[str, Any] | None = None
    best_ver: SpatialVerifyResult | None = None
    best_idx = 0

    with llm_ctx as llm:
        for i in range(1, max_iters + 1):
            temp = [0.0, 0.25, 0.45][min(i - 1, 2)]
            if i == 1:
                user_msg = (
                    f"Design an Isometric 3D Room for this request (Thai/English):\n{prompt}\n\n"
                    f"Double-check all X/Y math so EVERY furniture item stays inside the room walls and ZERO items collide!"
                )
            else:
                prev = attempts[-1]
                err_txt = "\n".join(f"- {e}" for e in prev["verify"]["errors"][:8])
                user_msg = (
                    f"Original room request: {prompt}\n\n"
                    f"Your previous layout failed Spatial Physics Verification with these EXACT errors:\n{err_txt}\n\n"
                    f"Previous JSON:\n```json\n{json.dumps(prev['layout'], ensure_ascii=False, indent=2)[:3500]}\n```\n\n"
                    f"Fix EVERY collision and out-of-bounds error by adjusting `x_mm`, `y_mm`, `yaw_deg`, or sizes cleanly. "
                    f"Output ONLY the fixed ```json ... ``` block."
                )

            if is_coder:
                gen = llm.generate(user_msg, system_prompt=SYSTEM_PROMPT, max_new_tokens=1500, temperature=temp, seed=42 + i)
            else:
                gen = llm.generate(prompt=f"{SYSTEM_PROMPT}\n\n{user_msg}", max_new_tokens=1500, temperature=temp, seed=42 + i)

            raw_layout = extract_json_block(gen.get("text", ""))
            layout = resolve_semantic_layout(raw_layout) if raw_layout else None
            ver = verify_room_layout(layout) if layout else SpatialVerifyResult(False, 0.0, 0, 0, 0, 0, 0.0, errors=["Invalid JSON output"])
            attempts.append(
                {
                    "attempt": i,
                    "gen_seconds": float(gen.get("elapsed_seconds", 0.0)),
                    "verify": ver.to_dict(),
                    "layout": layout,
                }
            )
            print(
                f"  [{item_id}] try#{i} ({model_dir.name}) | valid={ver.valid_ok} | R_spatial={ver.reward:.3f} | "
                f"items={ver.n_items} | oob={ver.out_of_bounds_count} | col={ver.collision_count} | {gen.get('elapsed_seconds',0):.1f}s",
                flush=True,
            )
            if best_ver is None or (int(ver.valid_ok), ver.reward) > (int(best_ver.valid_ok), best_ver.reward):
                best_ver = ver
                best_layout = layout
                best_idx = i
            if ver.valid_ok and ver.reward >= 0.95:
                break
        llm_peak = llm.peak_memory_gib()

    if not best_layout:
        return {"ok": False, "error": "LLM failed to produce valid JSON layout", "attempts": attempts}

    layout_path = out_dir / f"{item_id}_layout.json"
    glb_path = out_dir / f"{item_id}.glb"
    png_path = out_dir / f"{item_id}_iso.png"
    layout_path.write_text(json.dumps(best_layout, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compile full multi-asset Isometric 3D Room via sand3d + Blender
    build_info = compile_layout_to_glb(layout_path, glb_path)
    if not build_info.get("ok"):
        return {"ok": False, "error": build_info.get("error"), "layout_path": str(layout_path), "attempts": attempts}

    mood = str((best_layout.get("room") or {}).get("lighting", "cozy")).lower()
    if mood not in ("cozy", "gamer", "daylight"):
        mood = "cozy"
    t_ren = time.monotonic()
    rproc = subprocess.run(
        [str(SAND3D_PYTHON), str(RENDER_ISO_SCRIPT), str(glb_path), str(png_path), "--mood", mood, "--samples", str(samples), "--res", str(res)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    ren_s = round(time.monotonic() - t_ren, 2)
    ren_ok = rproc.returncode == 0 and png_path.is_file()

    # Evaluate Isometric room render with WePM-4B Mode E + Mode J Visual Critic
    critic_dict = None
    if ren_ok and WEPM_4B_SFT.is_dir():
        with PocketVLM(model_dir=WEPM_4B_SFT, quantize_bits=4) as vlm:
            verdict = evaluate_visual_fidelity(
                vlm,
                render_4view_path=png_path,
                target_description=f"cozy isometric 3D diorama room interior: {prompt}",
                geom_reward=float(best_ver.reward if best_ver else 1.0),
                mesh_count=int(build_info.get("mesh_count") or 1),
            )
            critic_dict = verdict.to_dict()

    result = {
        "ok": True,
        "item_id": item_id,
        "prompt": prompt,
        "model": model_dir.name,
        "best_attempt": best_idx,
        "spatial_verify": best_ver.to_dict() if best_ver else None,
        "build": build_info,
        "render_path": str(png_path) if ren_ok else None,
        "render_seconds": ren_s,
        "glb_path": str(glb_path),
        "layout_path": str(layout_path),
        "critic": critic_dict,
        "peak_memory_gib": llm_peak,
        "total_seconds": round(time.monotonic() - t0, 2),
        "attempts_summary": [
            {"attempt": a["attempt"], "gen_seconds": a["gen_seconds"], "valid_ok": a["verify"]["valid_ok"], "reward": a["verify"]["reward"], "oob": a["verify"]["out_of_bounds_count"], "col": a["verify"]["collision_count"]}
            for a in attempts
        ],
    }
    (out_dir / f"{item_id}_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--item-id", default="iso_room")
    ap.add_argument("--model-dir", type=Path, default=QWEN25_CODER_7B)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase8_isometric_room_proto")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--res", type=int, default=896)
    args = ap.parse_args()

    res = generate_isometric_room(
        prompt=args.prompt,
        out_dir=args.out_dir,
        item_id=args.item_id,
        model_dir=args.model_dir,
        max_iters=args.max_iters,
        samples=args.samples,
        res=args.res,
    )
    print("\n=== ISOMETRIC 3D ROOM RESULT ===")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
