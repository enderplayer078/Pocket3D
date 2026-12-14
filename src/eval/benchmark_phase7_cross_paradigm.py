"""Phase 7 Cross-Paradigm Benchmark on MacBook Air M4 16 GB:
  Code-to-3D (`WePM-4B-SFT`, `WePM-4B-v2`, `Winning 7B/8B Retrieve-then-Edit`)
  vs
  Local Realistic Mesh Generators (`TripoSR`, `Hunyuan3D-2mini-turbo`)
  on the EXACT same 12-item matched benchmark suite:
    - SimReady-10 (10 held-out real multi-part objects from Phases 1-6)
    - OOD Pokéball (`colab/03_pocket3d_v2_4b/ood_pokeball.png`)
    - Wooden Dining Table (`data/rag_index/rag_rich/thumbs/curated-wooden_dining_table.jpg`)

Evaluates every generated `.glb` through the identical Blender 4-view studio renderer +
WePM-4B Mode E (256-d Visual Sim vs input image) + Mode J (`P(accurate)`) critic, plus
latency, peak RAM, face/mesh counts, file size, editability (parametric sliders), and
WePM-4B Mode J Hybrid Router accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.wepm_client import PocketVLM  # noqa: E402
from studio.hybrid_router import decide_hybrid_route  # noqa: E402
from studio.parametric import extract_parameters  # noqa: E402
from studio.pocket3d_studio import SIMREADY_10_IDS  # noqa: E402
from studio.visual_critic import evaluate_visual_fidelity  # noqa: E402

MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MESH_RUNNER = ROOT / "src" / "mesh_3d" / "run_mesh_engine.py"
RENDER_SCRIPT = ROOT / "src" / "cad_3d" / "render_4view.py"
DATA_DIR = ROOT / "data" / "sand3d_simready"
WEPM_4B_SFT = ROOT / "models" / "WePM-4B-MLX-Pocket3D-SFT"
OUT_ROOT = ROOT / "results" / "phase7_cross_paradigm"


def build_matched_12_items() -> list[dict[str, Any]]:
    val_rows = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    items: list[dict[str, Any]] = []
    for rid in SIMREADY_10_IDS:
        row = val_rows[rid]
        items.append(
            {
                "id": rid,
                "short_name": rid.replace("simready-", ""),
                "domain": "simready10",
                "family": row["family"],
                "prompt": f"3D model of {row['family']} ({rid.replace('simready-', '').replace('_', ' ')})",
                "image_path": str(DATA_DIR / row["render"]),
                "expected_route": "parametric_cad",
            }
        )
    items.append(
        {
            "id": "ood-pokeball",
            "short_name": "ood_pokeball",
            "domain": "ood_toy",
            "family": "Pokeball red and white sphere toy with dark equatorial band and front button",
            "prompt": "Pokeball red and white glossy sphere collectible toy with black band and center button",
            "image_path": str(ROOT / "colab" / "03_pocket3d_v2_4b" / "ood_pokeball.png"),
            "expected_route": "realistic_mesh",
        }
    )
    items.append(
        {
            "id": "furniture-dining_table",
            "short_name": "dining_table",
            "domain": "furniture",
            "family": "rectangular wooden dining table with 4 legs and apron frame",
            "prompt": "โต๊ะไม้ทานอาหารสี่เหลี่ยม กว้าง 150 ซม. ลึก 85 ซม. สูง 76 ซม. ท็อปสีไม้วอลนัท ขาเหล็กดำ",
            "image_path": str(ROOT / "data" / "rag_index" / "rag_rich" / "thumbs" / "curated-wooden_dining_table.jpg"),
            "expected_route": "parametric_cad",
        }
    )
    return items


def render_4view(glb_path: Path, out_png: Path) -> bool:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(SAND3D_PYTHON), str(RENDER_SCRIPT), str(glb_path), str(out_png)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    return proc.returncode == 0 and out_png.is_file()


def run_mesh_engine_on_items(
    engine: str,
    items: list[dict[str, Any]],
    *,
    mc_resolution: int = 256,
    octree_resolution: int = 256,
    steps: int = 5,
    timeout_total: int = 1800,
) -> list[dict[str, Any]]:
    eng_dir = OUT_ROOT / engine
    glb_dir = eng_dir / "glb"
    ren_dir = eng_dir / "renders"
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n============================================================", flush=True)
    print(f"Running Mesh Engine `{engine}` (warm batch) on {len(items)} matched items...", flush=True)
    print(f"============================================================", flush=True)

    pending_jobs: list[dict[str, str]] = []
    cached_by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        out_glb = glb_dir / f"{item['short_name']}.glb"
        meta_cache = eng_dir / f"{item['short_name']}_meta.json"
        if out_glb.is_file() and meta_cache.is_file():
            res = json.loads(meta_cache.read_text(encoding="utf-8"))
            if res.get("ok"):
                cached_by_id[item["id"]] = res
                continue
        pending_jobs.append(
            {
                "item_id": item["id"],
                "short_name": item["short_name"],
                "image": item["image_path"],
                "out_glb": str(out_glb),
            }
        )

    batch_results_by_id: dict[str, dict[str, Any]] = {}
    if pending_jobs:
        in_json = eng_dir / "_batch_in.json"
        out_json = eng_dir / "_batch_out.json"
        in_json.write_text(json.dumps(pending_jobs, indent=2, ensure_ascii=False), encoding="utf-8")
        cmd = [
            str(MESH_PYTHON),
            "-u",
            str(MESH_RUNNER),
            "--engine",
            engine,
            "--batch-json",
            str(in_json),
            "--out-batch-json",
            str(out_json),
            "--device",
            "mps",
            "--mc-resolution",
            str(mc_resolution),
            "--octree-resolution",
            str(octree_resolution),
            "--steps",
            str(steps),
        ]
        proc = subprocess.run(cmd, text=True, timeout=timeout_total)
        if out_json.is_file():
            for rec in json.loads(out_json.read_text(encoding="utf-8")):
                batch_results_by_id[rec["item_id"]] = rec
        elif proc.returncode != 0:
            print(f"[WARN] Batch `{engine}` exited with code {proc.returncode}", flush=True)

    records: list[dict[str, Any]] = []
    for item in items:
        rec = cached_by_id.get(item["id"]) or batch_results_by_id.get(item["id"]) or {
            "ok": False,
            "item_id": item["id"],
            "engine": engine,
            "error": "No result produced",
        }
        out_glb = glb_dir / f"{item['short_name']}.glb"
        out_png = ren_dir / f"{item['short_name']}_4view.png"
        if rec.get("ok") and out_glb.is_file():
            if not out_png.is_file():
                r_ok = render_4view(out_glb, out_png)
            else:
                r_ok = True
            rec["render_path"] = str(out_png) if r_ok else None
        else:
            rec["render_path"] = None
        rec["item_id"] = item["id"]
        rec["short_name"] = item["short_name"]
        rec["domain"] = item["domain"]
        (eng_dir / f"{item['short_name']}_meta.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        records.append(rec)
    return records


def collect_code3d_records(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Assemble matched Code-to-3D records from verified Phase 6 (SimReady-10 + Pokéball) & Phase 7 Approach A (Table)."""
    p6_sft = json.loads((ROOT / "results" / "phase6_4b_sft_local_closed_loop.json").read_text(encoding="utf-8"))
    p6_sft_poke = json.loads((ROOT / "results" / "phase6_4b_sft_pokeball.json").read_text(encoding="utf-8"))
    p6_v2 = json.loads((ROOT / "results" / "phase6_4b_v2_local_closed_loop.json").read_text(encoding="utf-8"))
    p6_v2_poke = json.loads((ROOT / "results" / "phase6_4b_v2_pokeball.json").read_text(encoding="utf-8"))

    # Also load Approach A benchmark if completed (for Table item!)
    app_a_path = ROOT / "results" / "phase7_approach_a_benchmark.json"
    app_a = json.loads(app_a_path.read_text(encoding="utf-8")) if app_a_path.is_file() else None

    sft_map = {r["item_id"]: r for r in p6_sft["items"]}
    v2_map = {r["item_id"]: r for r in p6_v2["items"]}

    def _from_p6_item(raw: dict[str, Any], item: dict[str, Any], peak_ram: float) -> dict[str, Any]:
        b_idx = int(raw.get("best_attempt_idx") or 1) - 1
        att = raw["attempts"][b_idx]
        ver = att["verify"]
        code = att.get("full_code") or att.get("code_preview") or ""
        n_params = len(extract_parameters(code)) if code else 0
        glb_p = raw.get("best_glb_path")
        return {
            "item_id": item["id"],
            "short_name": item["short_name"],
            "domain": item["domain"],
            "ok": bool(raw.get("best_build_ok")),
            "glb_path": glb_p,
            "glb_bytes": Path(glb_p).stat().st_size if glb_p and Path(glb_p).is_file() else 0,
            "render_path": raw.get("best_render_path"),
            "mesh_count": int(ver.get("mesh_count") or 0),
            "vertices": int(ver.get("vertices") or 0),
            "faces": int(ver.get("faces") or 0),
            "total_seconds": float(raw.get("total_seconds") or 0.0),
            "peak_memory_gib": peak_ram,
            "params_count": n_params,
            "editable_code": True,
        }

    out: dict[str, list[dict[str, Any]]] = {"wepm4b_sft_cl": [], "wepm4b_v2_cl": []}
    for item in items:
        if item["domain"] == "simready10":
            out["wepm4b_sft_cl"].append(_from_p6_item(sft_map[item["id"]], item, p6_sft["peak_memory_gib"]))
            out["wepm4b_v2_cl"].append(_from_p6_item(v2_map[item["id"]], item, p6_v2["peak_memory_gib"]))
        elif item["id"] == "ood-pokeball":
            out["wepm4b_sft_cl"].append(_from_p6_item(p6_sft_poke, item, p6_sft["peak_memory_gib"]))
            out["wepm4b_v2_cl"].append(_from_p6_item(p6_v2_poke, item, p6_v2["peak_memory_gib"]))
        elif item["id"] == "furniture-dining_table" and app_a:
            # Pull WePM-4B Retrieve-then-Edit AND winning 7B/8B model table record
            for run_key, target_list_key in [("wepm4b_retrieve_edit", "wepm4b_sft_cl")]:
                run_obj = next((r for r in app_a["runs"] if r["config_id"] == run_key), None)
                if run_obj:
                    t_item = next((x for x in run_obj["items"] if x["item_id"] == "th_dining_table"), None)
                    if t_item:
                        glb_p = t_item.get("best_glb_path")
                        out[target_list_key].append(
                            {
                                "item_id": item["id"],
                                "short_name": item["short_name"],
                                "domain": item["domain"],
                                "ok": bool(t_item.get("best_build_ok")),
                                "glb_path": glb_p,
                                "glb_bytes": Path(glb_p).stat().st_size if glb_p and Path(glb_p).is_file() else 0,
                                "render_path": t_item.get("best_render_path"),
                                "mesh_count": int(t_item.get("best_mesh_count") or 0),
                                "vertices": int(t_item["attempts"][t_item["best_attempt_idx"] - 1]["verify"].get("vertices") or 0),
                                "faces": int(t_item.get("best_faces") or 0),
                                "total_seconds": float(t_item.get("total_seconds") or 0.0),
                                "peak_memory_gib": float(run_obj["peak_memory_gib"]),
                                "params_count": int(t_item.get("params_count") or 0),
                                "editable_code": True,
                            }
                        )
            # Also add Winning 7B/8B Retrieve-then-Edit table record separately
            win_cfg = app_a.get("winner_config")
            win_run = next((r for r in app_a["runs"] if r["config_id"] == win_cfg), None)
            if win_run:
                t_item = next((x for x in win_run["items"] if x["item_id"] == "th_dining_table"), None)
                if t_item:
                    glb_p = t_item.get("best_glb_path")
                    out["winner_coder_table"] = [
                        {
                            "item_id": item["id"],
                            "short_name": item["short_name"],
                            "domain": item["domain"],
                            "model": win_run["model"],
                            "ok": bool(t_item.get("best_build_ok")),
                            "glb_path": glb_p,
                            "glb_bytes": Path(glb_p).stat().st_size if glb_p and Path(glb_p).is_file() else 0,
                            "render_path": t_item.get("best_render_path"),
                            "mesh_count": int(t_item.get("best_mesh_count") or 0),
                            "faces": int(t_item.get("best_faces") or 0),
                            "total_seconds": float(t_item.get("total_seconds") or 0.0),
                            "peak_memory_gib": float(win_run["peak_memory_gib"]),
                            "params_count": int(t_item.get("params_count") or 0),
                            "editable_code": True,
                        }
                    ]
    return out


def summarize_system(records: list[dict[str, Any]], *, domain_filter: str | None = None) -> dict[str, Any]:
    rows = [r for r in records if (domain_filter is None or r.get("domain") == domain_filter)]
    n = max(len(rows), 1)
    ok_rows = [r for r in rows if r.get("ok")]
    vis = [r["critic"]["visual_sim_256d"] for r in ok_rows if r.get("critic")]
    jev = [r["critic"]["p_accurate_multipart"] for r in ok_rows if r.get("critic")]
    prx = [r["critic"]["p_simplified_proxy"] for r in ok_rows if r.get("critic")]
    comp = [r["critic"]["composite_score"] for r in ok_rows if r.get("critic")]
    return {
        "n_items": len(rows),
        "pass_count": len(ok_rows),
        "pass_rate": round(len(ok_rows) / n, 4),
        "mean_visual_sim_256d": round(sum(vis) / max(len(vis), 1), 4) if vis else 0.0,
        "mean_jev_p_acc": round(sum(jev) / max(len(jev), 1), 4) if jev else 0.0,
        "mean_jev_p_proxy": round(sum(prx) / max(len(prx), 1), 4) if prx else 0.0,
        "mean_composite": round(sum(comp) / max(len(comp), 1), 4) if comp else 0.0,
        "mean_latency_s": round(sum(float(r.get("total_seconds") or 0.0) for r in ok_rows) / max(len(ok_rows), 1), 2) if ok_rows else 0.0,
        "mean_infer_s": round(sum(float(r.get("infer_seconds") or r.get("total_seconds") or 0.0) for r in ok_rows) / max(len(ok_rows), 1), 2) if ok_rows else 0.0,
        "peak_memory_gib": round(max((float(r.get("peak_memory_gib") or 0.0) for r in rows), default=0.0), 3),
        "mean_faces": round(sum(int(r.get("faces") or 0) for r in ok_rows) / max(len(ok_rows), 1), 1) if ok_rows else 0.0,
        "mean_meshes": round(sum(int(r.get("mesh_count") or 0) for r in ok_rows) / max(len(ok_rows), 1), 2) if ok_rows else 0.0,
        "mean_glb_kb": round(sum(int(r.get("glb_bytes") or 0) for r in ok_rows) / max(len(ok_rows), 1) / 1024.0, 1) if ok_rows else 0.0,
        "mean_parametric_sliders": round(sum(int(r.get("params_count") or 0) for r in ok_rows) / max(len(ok_rows), 1), 1) if ok_rows else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["triposr", "hunyuan3d"])
    ap.add_argument("--hunyuan-octree", type=int, default=256)
    ap.add_argument("--hunyuan-steps", type=int, default=5)
    ap.add_argument("--triposr-res", type=int, default=256)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    items = build_matched_12_items()
    item_by_id = {x["id"]: x for x in items}

    systems: dict[str, list[dict[str, Any]]] = collect_code3d_records(items)
    for eng in args.engines:
        recs = run_mesh_engine_on_items(
            eng,
            items,
            mc_resolution=args.triposr_res,
            octree_resolution=args.hunyuan_octree,
            steps=args.hunyuan_steps,
        )
        for r in recs:
            r["params_count"] = 0
            r["editable_code"] = False
        systems[eng] = recs

    # Unified blind 4-view evaluation + Mode J Hybrid Router evaluation using WePM-4B-SFT
    print("\n============================================================", flush=True)
    print("Evaluating ALL paradigms' 4-view renders + Mode J Router with WePM-4B-SFT...", flush=True)
    print("============================================================", flush=True)
    router_eval: list[dict[str, Any]] = []
    with PocketVLM(model_dir=WEPM_4B_SFT, quantize_bits=4) as vlm:
        # Pre-embed target images once for exact apples-to-apples Mode E 256-d cosine similarity
        target_embs: dict[str, list[float]] = {}
        for item in items:
            target_embs[item["id"]] = vlm.embed(images=[item["image_path"]], dims=[256])["embeddings"]["256"]

        for sys_name, recs in systems.items():
            for r in recs:
                rpath = r.get("render_path")
                item = item_by_id.get(r["item_id"])
                if r.get("ok") and rpath and Path(rpath).is_file() and item:
                    verdict = evaluate_visual_fidelity(
                        vlm,
                        render_4view_path=rpath,
                        target_description=item["family"].replace("_", " "),
                        geom_reward=1.0,
                        mesh_count=int(r.get("mesh_count") or 1),
                        target_emb_256=target_embs[item["id"]],
                    )
                    r["critic"] = verdict.to_dict()
                else:
                    r["critic"] = None

        # Evaluate WePM-4B Mode J Hybrid Director/Router on all 12 items + 4 Thai CAD/Furniture text cases
        router_cases = list(items) + [
            {
                "id": "th_router_chair",
                "short_name": "th_chair_text",
                "domain": "thai_text",
                "prompt": "เก้าอี้ไม้มีพนักพิง กว้าง 48 ซม. สูง 96 ซม. เบาะผ้าสีเขียว",
                "image_path": None,
                "expected_route": "parametric_cad",
            },
            {
                "id": "th_router_flange",
                "short_name": "th_flange_text",
                "domain": "thai_text",
                "prompt": "หน้าแปลนเครื่องกลเจาะรูโบลต์ 6 รู เส้นผ่านศูนย์กลาง 100 มม.",
                "image_path": None,
                "expected_route": "parametric_cad",
            },
        ]
        for case in router_cases:
            dec = decide_hybrid_route(
                vlm,
                prompt=case["prompt"],
                image_path=case.get("image_path"),
                requested_mode="auto",
            )
            router_eval.append(
                {
                    "id": case["id"],
                    "domain": case["domain"],
                    "expected_route": case["expected_route"],
                    "predicted_route": dec.route,
                    "correct": dec.route == case["expected_route"],
                    **dec.to_dict(),
                }
            )
            print(
                f"  Router [{case['short_name']:28s}] -> {dec.route:15s} "
                f"(P_cad={dec.p_parametric_cad:.2f}, P_mesh={dec.p_realistic_mesh:.2f}) | exp={case['expected_route']}",
                flush=True,
            )

    summaries_all = {k: summarize_system(v) for k, v in systems.items()}
    summaries_sim10 = {k: summarize_system(v, domain_filter="simready10") for k, v in systems.items() if k != "winner_coder_table"}
    router_acc = round(sum(1 for r in router_eval if r["correct"]) / max(len(router_eval), 1), 4)

    payload = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "MacBook Air M4 16GB (100% Local Apple Silicon MLX 4-bit + PyTorch MPS)",
        "n_matched_items": len(items),
        "matched_items": items,
        "summary_overall": summaries_all,
        "summary_simready10": summaries_sim10,
        "router_evaluation": {
            "n_cases": len(router_eval),
            "accuracy": router_acc,
            "mean_decision_seconds": round(sum(r["decision_seconds"] for r in router_eval) / max(len(router_eval), 1), 3),
            "cases": router_eval,
        },
        "systems": systems,
    }
    out_json = ROOT / "results" / "phase7_cross_paradigm_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ PHASE 7 CROSS-PARADIGM SUMMARY (SimReady-10) ================")
    for sys_name, s in summaries_sim10.items():
        print(
            f"  {sys_name:18s} | Pass={s['pass_count']:2d}/{s['n_items']} | "
            f"Vis={s['mean_visual_sim_256d']:.4f} | JEV={s['mean_jev_p_acc']:.4f} | "
            f"Lat={s['mean_latency_s']:6.1f}s | RAM={s['peak_memory_gib']:.2f}GiB | "
            f"Faces={s['mean_faces']:8.0f} | Sliders={s['mean_parametric_sliders']:4.1f}"
        )
    print(f"Router Accuracy: {router_acc*100:.1f}% ({sum(1 for r in router_eval if r['correct'])}/{len(router_eval)})")
    print(f"Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
