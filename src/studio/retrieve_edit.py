"""Approach A: Retrieve-then-Edit Code-to-3D Engine supporting Thai/EN prompts & 4B/7B/8B MLX models.

Replaces "hallucinate sand3d code from scratch" with:
  1. Retrieve top matching multi-part `sand3d` recipe from RAG-Rich (4,400+ assets incl. furniture)
  2. Instruct local MLX LLM (WePM-4B, Qwen2.5-Coder-7B, or Qwen3-8B) to EDIT dimensions, colors,
     materials, and requested sub-parts while preserving valid `sand3d 1.7.0` geometry & sliders
  3. Compile & verify deterministically via `sand3d-bpy` + iterative error-guided self-repair (k <= 3)
  4. Render 4-view contact sheet via Blender headless for WePM-4B Mode E + Mode J Visual Critique
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from rag_3d.retriever import AssetRAGRetriever, RAGHit, translate_query_for_retrieval  # noqa: E402
from verifier.verify_sand3d import VerifyResult, extract_python_code, verify_code  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RENDER_SCRIPT = ROOT / "src" / "cad_3d" / "render_4view.py"

SAND3D_SYSTEM_PROMPT = (
    "You are Pocket3D, an expert parametric 3D CAD engineer writing executable `sand3d` 1.7.0 Python scripts.\n"
    "Key `sand3d` rules:\n"
    "- Units are millimeters (1 cm = 10 mm, 1 m = 1000 mm).\n"
    "- Primitives (`s3d.box(name, w, d, h)`, `s3d.cylinder(name, d, h)`, `s3d.cone(name, d, h, d2=...)`, "
    "`s3d.sphere(name, d)`, `s3d.torus(name, d, d_wire)`) sit with their bottom at z=0, centered in X/Y.\n"
    "- Positioning: `s3d.at(obj, x=..., y=..., z=..., rx=..., ry=..., rz=...)`.\n"
    "- Operations: `s3d.join(...)`, `s3d.cut(a, b)`, `s3d.fillet(obj, r=...)`, `s3d.loft(name, s3d.station(...), ...)`.\n"
    "- Materials: `s3d.material(obj, kind, color='#rrggbb', roughness=0.4)` where `kind` is one of: "
    "oak, walnut, pine, birch, painted_metal, brushed_steel, steel, chrome, brass, copper, aluminium, "
    "plastic, glossy_plastic, rubber, glass, ceramic, fabric, velvet, leather, marble, concrete. "
    "ALWAYS assign realistic natural materials & hex colors to EVERY visible part (e.g. warm oak '#B8895A', "
    "kraft cardboard '#C29B6B', dark steel '#4A5058') — NEVER leave parts untextured default gray!\n"
    "- Always define a zero-argument entry function with clean default parameters returning `s3d.assembly(...)`.\n"
    "- Never import unsafe modules (os, sys, subprocess, pathlib, etc.). Only `import sand3d as s3d` and optionally `import math`.\n"
    "- Output ONLY one ```python ... ``` code block with no extra commentary."
)


def build_retrieve_then_edit_prompt(
    user_prompt: str,
    base_hit: RAGHit,
    *,
    en_hint: str | None = None,
) -> str:
    hint_line = f"\nTranslated English hint: {en_hint}" if en_hint else ""
    return (
        f"User request (may be Thai or English): {user_prompt}{hint_line}\n\n"
        f"Retrieved verified `sand3d` base recipe (`{base_hit.id}`, family: `{base_hit.family}`):\n"
        f"```python\n{base_hit.code.strip()}\n```\n\n"
        f"Task: Edit this working `sand3d` recipe to faithfully satisfy EVERY detail in the user request:\n"
        f"1. Convert any cm/m dimensions into millimeters (e.g., 150 cm -> 1500.0, 75 cm -> 750.0) and update the function default parameters cleanly.\n"
        f"2. ALWAYS assign realistic `s3d.material(...)` presets and `#rrggbb` colors to EVERY visible part (never leave default Blender gray), matching any user-requested wood/metal/fabric/plastic/ceramic finishes.\n"
        f"3. Add, modify, or remove sub-parts ONLY if requested (e.g., extra shelf, armrests, drawer, taller backrest, thicker legs), keeping all parts solidly connected without floating gaps.\n"
        f"4. Preserve clean Python syntax and return `s3d.assembly(...)`.\n"
        f"Output ONLY the complete updated ```python ... ``` code block."
    )


def build_from_scratch_prompt(user_prompt: str, *, en_hint: str | None = None) -> str:
    hint_line = f"\nTranslated English hint: {en_hint}" if en_hint else ""
    return (
        f"User request (may be Thai or English): {user_prompt}{hint_line}\n\n"
        f"Write a complete, multi-part, executable `sand3d` 1.7.0 Python program (`import sand3d as s3d`) "
        f"to model this 3D object from scratch in millimeters with clean default parameters, accurate materials/colors, "
        f"and a zero-argument entry function returning `s3d.assembly(...)`.\n"
        f"Output ONLY a single ```python ... ``` code block."
    )


def build_error_repair_prompt(
    user_prompt: str,
    failed_code: str,
    error_msg: str,
    base_hit: RAGHit | None = None,
) -> str:
    ref_section = ""
    if base_hit is not None:
        ref_section = (
            f"\nReference working base recipe (`{base_hit.id}`):\n"
            f"```python\n{base_hit.code.strip()[:3000]}\n```\n"
        )
    return (
        f"User request: {user_prompt}\n"
        f"Your previous `sand3d` code failed verification with error:\n`{error_msg}`\n\n"
        f"Previous failing code:\n```python\n{failed_code.strip()[:3500]}\n```\n"
        f"{ref_section}\n"
        f"Fix the bug cleanly while fulfilling all user requirements (dimensions in mm, colors, materials, parts). "
        f"Output ONLY the fixed complete ```python ... ``` code block."
    )


def render_glb_4view(glb_path: Path, out_png: Path, timeout: int = 35) -> tuple[bool, float]:
    t0 = time.monotonic()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(SAND3D_PYTHON), str(RENDER_SCRIPT), str(glb_path), str(out_png)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = round(time.monotonic() - t0, 3)
    return (proc.returncode == 0 and out_png.is_file()), elapsed


@dataclass
class RetrieveEditResult:
    item_id: str
    prompt: str
    en_hint: str
    model_name: str
    mode: str  # "retrieve_edit" | "from_scratch"
    retrieved_top3: list[dict[str, Any]]
    base_recipe_id: str | None
    attempts: list[dict[str, Any]]
    best_attempt_idx: int
    pass1_build_ok: bool
    best_build_ok: bool
    best_reward: float
    best_mesh_count: int
    best_faces: int
    best_extents_mm: list[float]
    best_code: str
    best_glb_path: str | None
    best_render_path: str | None
    total_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_retrieve_then_edit(
    *,
    llm: Any,
    model_name: str,
    retriever: AssetRAGRetriever,
    item_id: str,
    prompt: str,
    out_dir: Path,
    mode: str = "retrieve_edit",
    max_iters: int = 3,
    max_new_tokens: int = 1152,
    vlm_for_rag: Any | None = None,
    base_hit_override: RAGHit | None = None,
) -> RetrieveEditResult:
    """Execute Retrieve-then-Edit (or From-Scratch ablation) using any PocketVLM or MLXCoderClient."""
    t0 = time.monotonic()
    glb_dir = out_dir / "glb"
    ren_dir = out_dir / "renders"
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)

    en_hint, keywords = translate_query_for_retrieval(prompt)

    # 1. Retrieve candidate recipes from RAG-Rich
    if base_hit_override is not None:
        rag_hits = [base_hit_override]
    elif vlm_for_rag is not None:
        rag_hits = retriever.retrieve(
            vlm_for_rag,
            text=prompt,
            top_k=3,
            max_code_chars=8000,
            prefer_parametric=True,
        )
    else:
        rag_hits = retriever.retrieve_fast_lexical(
            prompt,
            top_k=3,
            max_code_chars=8000,
            prefer_parametric=True,
        )

    base_hit = rag_hits[0] if (mode == "retrieve_edit" and rag_hits) else None
    rag_summary = [
        {"id": h.id, "family": h.family, "source": h.source, "similarity": h.similarity, "chars": len(h.code)}
        for h in rag_hits
    ]

    is_coder_client = hasattr(llm, "_mlx_generate")
    temps = [0.0, 0.25, 0.45]
    seeds = [42, 101, 202]
    attempts: list[dict[str, Any]] = []

    for i in range(1, max_iters + 1):
        temp = temps[min(i - 1, len(temps) - 1)]
        seed = seeds[min(i - 1, len(seeds) - 1)]

        if i == 1:
            if base_hit is not None:
                user_msg = build_retrieve_then_edit_prompt(prompt, base_hit, en_hint=en_hint)
                strategy = "retrieve_then_edit_pass1"
            else:
                user_msg = build_from_scratch_prompt(prompt, en_hint=en_hint)
                strategy = "from_scratch_pass1"
        else:
            prev = attempts[-1]
            user_msg = build_error_repair_prompt(
                prompt,
                failed_code=prev["code"],
                error_msg=str(prev["verify"].get("error") or "Compilation error"),
                base_hit=base_hit,
            )
            strategy = f"error_repair_try{i}"

        if is_coder_client:
            gen = llm.generate(
                user_msg,
                system_prompt=SAND3D_SYSTEM_PROMPT,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                seed=seed,
            )
        else:
            # PocketVLM (WePM-4B) — compact system header inline
            full_prompt = f"{SAND3D_SYSTEM_PROMPT}\n\n{user_msg}"
            gen = llm.generate(
                prompt=full_prompt,
                images=None,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                seed=seed,
                stop_on_fence=True,
            )

        raw_text = gen.get("text", "")
        code = extract_python_code(raw_text)
        cand_glb = glb_dir / f"{item_id}_try{i}.glb"
        ver: VerifyResult = verify_code(code, save_glb_to=cand_glb, timeout=25)
        ver_dict = ver.to_dict()

        render_png: str | None = None
        render_s = 0.0
        if ver.build_ok and cand_glb.is_file():
            cand_png = ren_dir / f"{item_id}_try{i}_4view.png"
            r_ok, render_s = render_glb_4view(cand_glb, cand_png)
            if r_ok:
                render_png = str(cand_png)
        elif cand_glb.exists():
            cand_glb.unlink(missing_ok=True)

        attempts.append(
            {
                "attempt": i,
                "strategy": strategy,
                "temperature": temp,
                "gen_seconds": float(gen.get("elapsed_seconds", 0.0)),
                "n_tokens": int(gen.get("n_tokens", len(gen.get("token_ids", [])))),
                "finish_reason": str(gen.get("finish_reason", "unknown")),
                "verify": ver_dict,
                "render_path": render_png,
                "render_seconds": render_s,
                "code": code,
            }
        )

        # Early exit on clean multi-part build
        if ver.build_ok and ver.faces >= 24:
            break

    best_idx = max(
        range(len(attempts)),
        key=lambda idx: (
            1 if attempts[idx]["verify"]["build_ok"] else 0,
            float(attempts[idx]["verify"]["reward"]),
            int(attempts[idx]["verify"]["mesh_count"]),
        ),
    )
    best = attempts[best_idx]
    best_glb_final: str | None = None
    best_render_final: str | None = None
    if best["verify"]["build_ok"] and best["verify"].get("glb_path"):
        src_g = Path(best["verify"]["glb_path"])
        dst_g = glb_dir / f"{item_id}_best.glb"
        if src_g.is_file():
            shutil.copy2(src_g, dst_g)
            best_glb_final = str(dst_g)
    if best["render_path"] and Path(best["render_path"]).is_file():
        dst_r = ren_dir / f"{item_id}_best_4view.png"
        shutil.copy2(best["render_path"], dst_r)
        best_render_final = str(dst_r)

    ext_mm = [round(float(x) * 1000.0, 1) for x in (best["verify"].get("extents") or [])]

    return RetrieveEditResult(
        item_id=item_id,
        prompt=prompt,
        en_hint=en_hint,
        model_name=model_name,
        mode=mode,
        retrieved_top3=rag_summary,
        base_recipe_id=base_hit.id if base_hit else None,
        attempts=attempts,
        best_attempt_idx=best_idx + 1,
        pass1_build_ok=bool(attempts[0]["verify"]["build_ok"]),
        best_build_ok=bool(best["verify"]["build_ok"]),
        best_reward=round(float(best["verify"]["reward"]), 4),
        best_mesh_count=int(best["verify"]["mesh_count"]),
        best_faces=int(best["verify"]["faces"]),
        best_extents_mm=ext_mm,
        best_code=best["code"],
        best_glb_path=best_glb_final,
        best_render_path=best_render_final,
        total_seconds=round(time.monotonic() - t0, 2),
    )
