"""Pocket3D Phase 4 — End-to-End Local Closed-Loop 3D Studio on Apple Silicon (MacBook Air M4).

Runs 100% locally using a single 4-bit MLX model (`WePM-2B-MLX-Pocket3D-GRPO`, ~2.55 GiB Metal RAM)
across all 3 native WePocketModel modes:
  - Mode E (256-d MRL Embedding): Local 3D Asset RAG + Cross-View Visual Similarity
  - Mode G (Code Generation): Fine-tuned GRPO-RLVR policy + Error/Visual-Guided Self-Correction
  - Mode J (JEV Structured Decision): Visual-Semantic Fidelity Critic (catches Single-Loft Proxy Gaming)
Combined with deterministic `sand3d 1.7.0` -> `.glb` verification + Headless Blender `bpy 5.2.5` 4-view renders.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.wepm_client import PocketVLM
from rag_3d.retriever import AssetRAGRetriever, RAGHit
from studio.visual_critic import CriticVerdict, evaluate_visual_fidelity
from verifier.verify_sand3d import VerifyResult, extract_python_code, verify_code

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RENDER_SCRIPT = ROOT / "src" / "cad_3d" / "render_4view.py"
DEFAULT_GRPO_MLX = ROOT / "models" / "WePM-2B-MLX-Pocket3D-GRPO"
DATA_DIR = ROOT / "data" / "sand3d_simready"

SIMREADY_10_IDS = [
    "simready-testingTool_multimeter_c01",
    "simready-decor_candle_d01",
    "simready-decor_candle_h01",
    "simready-consumable_lubricant_grease_white_lithium_a01",
    "simready-food_beverage_beerBottle_h01",
    "simready-tool_hammer_a03",
    "simready-suspension_strut_assembly_b01",
    "simready-kitchenware_spatula_i02",
    "simready-kitchenware_spoon_k01",
    "simready-kitchenware_spatula_h01",
]

BASE_PROMPT_TEMPLATE = (
    "Write a concise, executable `sand3d` Python program (`import sand3d as s3d`) "
    "to model the {family} shown in the image. "
    "Keep functions short (at most 6 parameters each) and define a zero-argument entry function returning `s3d.assembly(...)`. "
    "Output ONLY a single ```python ... ``` code block."
)

TEXT_ONLY_PROMPT_TEMPLATE = (
    "Write a concise, executable `sand3d` Python program (`import sand3d as s3d`) "
    "to model: {family}. "
    "Keep functions short (at most 6 parameters each) and define a zero-argument entry function returning `s3d.assembly(...)`. "
    "Output ONLY a single ```python ... ``` code block."
)


@dataclass
class AttemptRecord:
    attempt: int
    strategy: str
    temperature: float
    seed: int
    gen_seconds: float
    n_tokens: int
    finish_reason: str
    verify: dict[str, Any]
    render_path: str | None = None
    render_seconds: float = 0.0
    critic: dict[str, Any] | None = None
    composite_score: float = 0.0
    code_preview: str = ""
    full_code: str = ""


@dataclass
class StudioRunResult:
    item_id: str
    family: str
    input_image: str | None
    rag_top3: list[dict[str, Any]]
    attempts: list[AttemptRecord]
    best_attempt_idx: int
    pass1_build_ok: bool
    best_build_ok: bool
    pass1_reward: float
    best_reward: float
    pass1_composite: float
    best_composite: float
    pass1_proxy_flagged: bool
    best_proxy_flagged: bool
    improved_by_loop: bool
    early_exited: bool
    best_glb_path: str | None
    best_render_path: str | None
    total_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render_glb_4view(glb_path: Path, out_png: Path, timeout: int = 30) -> tuple[bool, float]:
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


def _short_rag_snippet(hits: list[RAGHit], max_chars: int = 700) -> str:
    for h in hits:
        if h.code and len(h.code) <= max_chars:
            return h.code.strip()
    if hits and hits[0].code:
        lines = hits[0].code.strip().splitlines()[:18]
        return "\n".join(lines)
    return ""


def _build_repair_prompt(
    *,
    family: str,
    has_image: bool,
    attempt: int,
    prev_attempt: AttemptRecord,
    rag_hits: list[RAGHit],
) -> tuple[str, str]:
    base = (BASE_PROMPT_TEMPLATE if has_image else TEXT_ONLY_PROMPT_TEMPLATE).format(family=family)
    prev_ok = prev_attempt.verify.get("build_ok", False)
    prev_err = (prev_attempt.verify.get("error") or "unknown error")[:160]

    if not prev_ok:
        if attempt == 2:
            snippet = _short_rag_snippet(rag_hits, max_chars=650)
            rag_hint = (
                f"\nReference valid `sand3d` pattern (same domain `{rag_hits[0].family}`):\n```python\n{snippet}\n```"
                if snippet
                else ""
            )
            prompt = (
                f"{base}\n"
                f"Previous attempt failed verifier with: {prev_err}.\n"
                f"Fix the syntax/API error cleanly using valid `sand3d` calls (`s3d.box`, `s3d.cylinder`, "
                f"`s3d.station` + `s3d.loft`, `s3d.revolve`, `s3d.at`, `s3d.material`, `s3d.assembly`)."
                f"{rag_hint}"
            )
            return prompt, "error_guided_rag_repair"
        else:
            prompt = (
                f"{base}\n"
                f"Ensure every bracket and parenthesis is closed properly, keep code concise (< 25 lines), "
                f"and verify every variable is defined before use."
            )
            return prompt, "concise_syntax_recovery"

    # Previous attempt built a GLB, but Visual Critic flagged proxy gaming or low composite fidelity
    critic = prev_attempt.critic or {}
    advice = critic.get("repair_advice", "Add distinct sub-parts in s3d.assembly(...).")
    if attempt == 2:
        prompt = (
            f"{base}\n"
            f"Visual-Critic Feedback: {advice}\n"
            f"Do NOT collapse into a single loft. Build at least 2 distinct named parts "
            f"(combining primitives like `s3d.cylinder`, `s3d.box`, `s3d.revolve`, or `s3d.loft`) "
            f"and return them together in `s3d.assembly(...)`."
        )
        return prompt, "visual_critic_multipart_refinement"
    else:
        snippet = _short_rag_snippet(rag_hits, max_chars=600)
        rag_hint = f"\nStyle reference:\n```python\n{snippet}\n```" if snippet else ""
        prompt = (
            f"{base}\n"
            f"Visual-Critic Refinement: Model the {family} with clear silhouette proportions and "
            f"distinct parts positioned accurately via `s3d.at(...)` inside `s3d.assembly(...)`."
            f"{rag_hint}"
        )
        return prompt, "visual_rag_refinement"


def _candidate_rank(rec: AttemptRecord) -> tuple[int, float, float]:
    build_ok = 1 if rec.verify.get("build_ok") else 0
    return (build_ok, float(rec.composite_score), float(rec.verify.get("reward", 0.0)))


class Pocket3DStudio:
    """Closed-Loop Local 3D Generation, Verification & Visual-Critic Studio."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_GRPO_MLX,
        quantize_bits: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.vlm = PocketVLM(model_dir=self.model_dir, quantize_bits=quantize_bits)
        rag_npz = "simready_wepm4b.npz" if "4b" in self.model_dir.name.lower() else "simready_wepm2b.npz"
        self.rag = AssetRAGRetriever(npz_name=rag_npz)

    def close(self) -> None:
        self.vlm.close()

    def __enter__(self) -> "Pocket3DStudio":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def run_closed_loop(
        self,
        *,
        item_id: str,
        family: str,
        image_path: str | Path | None = None,
        out_glb_dir: Path,
        out_render_dir: Path,
        max_iters: int = 3,
        max_new_tokens: int = 448,
        gt_extents: list[float] | None = None,
    ) -> StudioRunResult:
        t0 = time.monotonic()
        img_p = Path(image_path) if image_path else None
        out_glb_dir.mkdir(parents=True, exist_ok=True)
        out_render_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Local 3D Asset RAG (Mode E, 256-d MRL) + cache target embedding
        if img_p is not None:
            t_emb = self.vlm.embed(images=[img_p], dims=[256])["embeddings"]["256"]
        else:
            t_emb = self.vlm.embed(text=f"3D CAD render of {family}", dims=[256])["embeddings"]["256"]
        rag_hits = self.rag._query_vec(t_emb, top_k=3, max_code_chars=1800)
        rag_summary = [
            {"id": h.id, "family": h.family, "similarity": h.similarity} for h in rag_hits
        ]

        attempts: list[AttemptRecord] = []
        temps = [0.0, 0.35, 0.55]
        seeds = [42, 101, 202]
        early_exited = False

        for i in range(1, max_iters + 1):
            temp = temps[min(i - 1, len(temps) - 1)]
            seed = seeds[min(i - 1, len(seeds) - 1)]
            if i == 1:
                prompt = (BASE_PROMPT_TEMPLATE if img_p else TEXT_ONLY_PROMPT_TEMPLATE).format(
                    family=family
                )
                strategy = "grpo_pass1_fast"
            else:
                prompt, strategy = _build_repair_prompt(
                    family=family,
                    has_image=img_p is not None,
                    attempt=i,
                    prev_attempt=attempts[-1],
                    rag_hits=rag_hits,
                )

            gen = self.vlm.generate(
                prompt=prompt,
                images=[img_p] if img_p else None,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=0.95,
                seed=seed,
                stop_on_fence=True,
            )
            raw_text = gen.get("text", "")
            cand_glb = out_glb_dir / f"{item_id}_try{i}.glb"
            ver: VerifyResult = verify_code(
                raw_text,
                save_glb_to=cand_glb,
                gt_extents=gt_extents,
                timeout=22,
            )
            ver_dict = ver.to_dict()

            render_png: Path | None = None
            render_s = 0.0
            critic_dict: dict[str, Any] | None = None
            composite = round(0.45 * ver.reward, 4)

            if ver.build_ok and cand_glb.is_file():
                cand_png = out_render_dir / f"{item_id}_try{i}_4view.png"
                r_ok, render_s = render_glb_4view(cand_glb, cand_png)
                if r_ok:
                    render_png = cand_png
                    verdict: CriticVerdict = evaluate_visual_fidelity(
                        self.vlm,
                        render_4view_path=cand_png,
                        target_description=family.replace("_", " "),
                        geom_reward=ver.reward,
                        mesh_count=ver.mesh_count,
                        target_emb_256=t_emb,
                    )
                    critic_dict = verdict.to_dict()
                    composite = verdict.composite_score
            elif cand_glb.exists():
                cand_glb.unlink(missing_ok=True)

            rec = AttemptRecord(
                attempt=i,
                strategy=strategy,
                temperature=temp,
                seed=seed,
                gen_seconds=float(gen.get("elapsed_seconds", 0.0)),
                n_tokens=len(gen.get("token_ids", [])),
                finish_reason=str(gen.get("finish_reason", "unknown")),
                verify=ver_dict,
                render_path=str(render_png) if render_png else None,
                render_seconds=render_s,
                critic=critic_dict,
                composite_score=composite,
                code_preview=extract_python_code(raw_text)[:600],
                full_code=extract_python_code(raw_text),
            )
            attempts.append(rec)

            # Early exit if built cleanly AND passed Visual-Semantic Critic with high fidelity
            if (
                ver.build_ok
                and critic_dict is not None
                and not critic_dict["proxy_gaming_suspected"]
                and composite >= 0.80
            ):
                early_exited = True
                break

        best_idx = max(range(len(attempts)), key=lambda idx: _candidate_rank(attempts[idx]))
        best = attempts[best_idx]
        p1 = attempts[0]

        best_glb_final: str | None = None
        best_render_final: str | None = None
        if best.verify.get("build_ok") and best.verify.get("glb_path"):
            src_glb = Path(best.verify["glb_path"])
            dst_glb = out_glb_dir / f"{item_id}_best.glb"
            if src_glb.is_file():
                shutil.copy2(src_glb, dst_glb)
                best_glb_final = str(dst_glb)
        if best.render_path and Path(best.render_path).is_file():
            dst_png = out_render_dir / f"{item_id}_best_4view.png"
            shutil.copy2(best.render_path, dst_png)
            best_render_final = str(dst_png)

        p1_proxy = bool((p1.critic or {}).get("proxy_gaming_suspected", False))
        best_proxy = bool((best.critic or {}).get("proxy_gaming_suspected", False))
        improved = (best_idx > 0) and (
            _candidate_rank(best) > _candidate_rank(p1)
        )

        return StudioRunResult(
            item_id=item_id,
            family=family,
            input_image=str(img_p) if img_p else None,
            rag_top3=rag_summary,
            attempts=attempts,
            best_attempt_idx=best_idx + 1,
            pass1_build_ok=bool(p1.verify.get("build_ok")),
            best_build_ok=bool(best.verify.get("build_ok")),
            pass1_reward=round(float(p1.verify.get("reward", 0.0)), 4),
            best_reward=round(float(best.verify.get("reward", 0.0)), 4),
            pass1_composite=round(float(p1.composite_score), 4),
            best_composite=round(float(best.composite_score), 4),
            pass1_proxy_flagged=p1_proxy,
            best_proxy_flagged=best_proxy,
            improved_by_loop=improved,
            early_exited=early_exited,
            best_glb_path=best_glb_final,
            best_render_path=best_render_final,
            total_seconds=round(time.monotonic() - t0, 2),
        )


def run_benchmark_simready10(
    *,
    model_dir: Path = DEFAULT_GRPO_MLX,
    max_iters: int = 3,
    max_new_tokens: int = 448,
    limit: int | None = None,
    out_json: Path | None = None,
    glb_dir: Path | None = None,
    render_dir: Path | None = None,
) -> dict[str, Any]:
    val_rows = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    target_ids = SIMREADY_10_IDS[:limit] if limit else SIMREADY_10_IDS

    glb_dir = glb_dir or (ROOT / "results" / "showcase_assets" / "phase4")
    render_dir = render_dir or (ROOT / "results" / "figures" / "phase4_renders")
    glb_dir.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    results: list[dict[str, Any]] = []

    with Pocket3DStudio(model_dir=model_dir, quantize_bits=4) as studio:
        load_s = studio.vlm.load_seconds
        print(
            f"Loaded Local Closed-Loop Studio ({model_dir.name}, MLX 4-bit) in {load_s}s | "
            f"Evaluating {len(target_ids)} held-out SimReady items (max_iters={max_iters}, max_new_tokens={max_new_tokens})...",
            flush=True,
        )
        for idx, item_id in enumerate(target_ids, 1):
            row = val_rows[item_id]
            img_path = DATA_DIR / row["render"]
            family = row["family"]
            res = studio.run_closed_loop(
                item_id=item_id,
                family=family,
                image_path=img_path,
                out_glb_dir=glb_dir,
                out_render_dir=render_dir,
                max_iters=max_iters,
                max_new_tokens=max_new_tokens,
            )
            results.append(res.to_dict())
            p1_tag = f"PASS(R={res.pass1_reward:.2f},C={res.pass1_composite:.2f})" if res.pass1_build_ok else f"FAIL(R={res.pass1_reward:.2f})"
            best_tag = f"PASS(R={res.best_reward:.2f},C={res.best_composite:.2f})" if res.best_build_ok else f"FAIL(R={res.best_reward:.2f})"
            print(
                f"  [{idx:02d}/{len(target_ids)}] {item_id:42s} | "
                f"P1={p1_tag:22s} -> Best(try#{res.best_attempt_idx})={best_tag:22s} | "
                f"proxy={int(res.pass1_proxy_flagged)}->{int(res.best_proxy_flagged)} | "
                f"impr={int(res.improved_by_loop)} | {res.total_seconds:.1f}s",
                flush=True,
            )
        peak_gib = studio.vlm.peak_memory_gib()

    n = max(len(results), 1)
    p1_pass = sum(1 for r in results if r["pass1_build_ok"])
    best_pass = sum(1 for r in results if r["best_build_ok"])
    p1_syn = sum(1 for r in results if r["attempts"][0]["verify"]["syntax_ok"])
    best_syn = sum(
        1 for r in results if r["attempts"][r["best_attempt_idx"] - 1]["verify"]["syntax_ok"]
    )
    p1_reward = round(sum(r["pass1_reward"] for r in results) / n, 4)
    best_reward = round(sum(r["best_reward"] for r in results) / n, 4)
    p1_comp = round(sum(r["pass1_composite"] for r in results) / n, 4)
    best_comp = round(sum(r["best_composite"] for r in results) / n, 4)
    proxy_caught = sum(1 for r in results if r["pass1_proxy_flagged"])
    improved_cnt = sum(1 for r in results if r["improved_by_loop"])
    early_exit_cnt = sum(1 for r in results if r["early_exited"])
    mean_iters = round(sum(len(r["attempts"]) for r in results) / n, 2)
    mean_lat = round(sum(r["total_seconds"] for r in results) / n, 2)

    built_vis_sims = [
        r["attempts"][r["best_attempt_idx"] - 1]["critic"]["visual_sim_256d"]
        for r in results
        if r["attempts"][r["best_attempt_idx"] - 1]["critic"]
    ]
    built_jev_acc = [
        r["attempts"][r["best_attempt_idx"] - 1]["critic"]["p_accurate_multipart"]
        for r in results
        if r["attempts"][r["best_attempt_idx"] - 1]["critic"]
    ]

    payload = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": "MacBook Air M4 16GB (100% Local Apple Silicon MLX 4-bit)",
        "model": str(model_dir.name),
        "split": f"SimReady_{len(target_ids)}",
        "max_iters": max_iters,
        "load_seconds": load_s,
        "peak_memory_gib": peak_gib,
        "total_wall_seconds": round(time.monotonic() - t_all, 2),
        "summary": {
            "n_items": len(results),
            "pass1_syntax_rate": round(p1_syn / n, 4),
            "closed_loop_syntax_rate": round(best_syn / n, 4),
            "pass1_glb_pass_rate": round(p1_pass / n, 4),
            "closed_loop_glb_pass_rate": round(best_pass / n, 4),
            "pass1_glb_count": p1_pass,
            "closed_loop_glb_count": best_pass,
            "pass1_mean_reward": p1_reward,
            "closed_loop_mean_reward": best_reward,
            "pass1_mean_composite": p1_comp,
            "closed_loop_mean_composite": best_comp,
            "proxy_gaming_caught_pass1": proxy_caught,
            "items_improved_by_loop": improved_cnt,
            "early_exit_count": early_exit_cnt,
            "mean_iterations": mean_iters,
            "mean_latency_seconds": mean_lat,
            "mean_visual_sim_built": round(sum(built_vis_sims) / max(len(built_vis_sims), 1), 4),
            "mean_jev_accurate_built": round(sum(built_jev_acc) / max(len(built_jev_acc), 1), 4),
        },
        "items": results,
    }
    if limit is None or out_json is not None:
        target_json = out_json or (ROOT / "results" / "phase4_closed_loop_results.json")
        target_json.parent.mkdir(parents=True, exist_ok=True)
        target_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved benchmark results: {target_json}", flush=True)
    print("\n=== LOCAL CLOSED-LOOP SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Local Closed-Loop 3D Studio")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_GRPO_MLX)
    ap.add_argument("--benchmark-simready10", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--glb-dir", type=Path, default=None)
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--item-id", type=str, default="custom_asset")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "showcase_assets" / "phase4_custom")
    args = ap.parse_args()

    if args.benchmark_simready10:
        run_benchmark_simready10(
            model_dir=args.model_dir,
            max_iters=args.max_iters,
            max_new_tokens=args.max_tokens,
            limit=args.limit,
            out_json=args.out_json,
            glb_dir=args.glb_dir,
            render_dir=args.render_dir,
        )
        return

    if not args.prompt and not args.image:
        ap.error("Provide --benchmark-simready10 OR (--prompt / --image).")

    with Pocket3DStudio(model_dir=args.model_dir, quantize_bits=4) as studio:
        res = studio.run_closed_loop(
            item_id=args.item_id,
            family=args.prompt or args.item_id,
            image_path=args.image,
            out_glb_dir=args.out_dir / "glb",
            out_render_dir=args.out_dir / "renders",
            max_iters=args.max_iters,
            max_new_tokens=args.max_tokens,
        )
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
