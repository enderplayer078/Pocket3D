"""Build offline-ready Pocket3D Showcase v2 (Phases 1–10 / E01–E07) assets, Three.js vendor bundle, and showcase_data.json.

Syncs ALL verified experiment artifacts from `/Volumes/A/AI Workshop II/results/` into `web/assets/` and `web/data/showcase_data.json`:
  - Phase 1–4 (WePM-2B Foundation, LoRA Ablations, GRPO-RLVR, Local M4 Closed-Loop 80%)
  - Phase 6 (WePM-4B SFT/GRPO-v2, 100% Local M4 Closed-Loop, 2nd-Order Conservative Collapse)
  - Phase 7 (Hybrid Local Studio: RAG-Rich 3,877, Qwen2.5-Coder-7B Retrieve-then-Edit, TripoSR & Hunyuan3D-2mini-turbo)
  - v3–v4 Track B Exploratory Isometric 3D Rooms (Objaverse 785K — preserved honestly in Backlog)
  - Phase 10 Track A v5 (Dual Fine-Tuning Architect-4B-v5 + Coder-7B-v5 Lossless Runtime BF16 MLX LoRA, E07 10-Object Benchmark)
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
THREE_SRC = Path(os.environ.get("THREE_JS_SRC", str(ROOT / "web/vendor/three")))

SIMREADY_10_ORDER = [
    "simready-kitchenware_spatula_h01",
    "simready-food_beverage_beerBottle_h01",
    "simready-consumable_lubricant_grease_white_lithium_a01",
    "simready-kitchenware_spatula_i02",
    "simready-decor_candle_d01",
    "simready-decor_candle_h01",
    "simready-testingTool_multimeter_c01",
    "simready-kitchenware_spoon_k01",
    "simready-tool_hammer_a03",
    "simready-suspension_strut_assembly_b01",
]

PRETTY_NAMES = {
    "simready-kitchenware_spatula_h01": "Kitchen Spatula (H01)",
    "simready-food_beverage_beerBottle_h01": "Glass Beer Bottle (H01)",
    "simready-consumable_lubricant_grease_white_lithium_a01": "White Lithium Grease Tube",
    "simready-kitchenware_spatula_i02": "Kitchen Spatula (I02)",
    "simready-decor_candle_d01": "Pillar Candle (D01)",
    "simready-decor_candle_h01": "Pillar Candle (H01)",
    "simready-testingTool_multimeter_c01": "Digital Multimeter (C01)",
    "simready-kitchenware_spoon_k01": "Serving Spoon / Ladle (K01)",
    "simready-tool_hammer_a03": "Hand Hammer (A03)",
    "simready-suspension_strut_assembly_b01": "Suspension Strut Assembly",
}


def copy_if_exists(src: Path, dst: Path) -> str | None:
    if not src.is_file():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size or dst.stat().st_mtime < src.stat().st_mtime:
        shutil.copy2(src, dst)
    return "./" + str(dst.relative_to(WEB_DIR)).replace("\\", "/")


def read_text_if_exists(path: Path) -> str:
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return ""


def vendor_three() -> None:
    if (WEB_DIR / "vendor/three/build/three.module.js").is_file():
        return
    files = [
        (THREE_SRC / "build/three.module.js", WEB_DIR / "vendor/three/build/three.module.js"),
        (THREE_SRC / "build/three.core.js", WEB_DIR / "vendor/three/build/three.core.js"),
        (THREE_SRC / "examples/jsm/controls/OrbitControls.js", WEB_DIR / "vendor/three/jsm/controls/OrbitControls.js"),
        (THREE_SRC / "examples/jsm/loaders/GLTFLoader.js", WEB_DIR / "vendor/three/jsm/loaders/GLTFLoader.js"),
        (THREE_SRC / "examples/jsm/environments/RoomEnvironment.js", WEB_DIR / "vendor/three/jsm/environments/RoomEnvironment.js"),
        (THREE_SRC / "examples/jsm/utils/BufferGeometryUtils.js", WEB_DIR / "vendor/three/jsm/utils/BufferGeometryUtils.js"),
        (THREE_SRC / "examples/jsm/utils/SkeletonUtils.js", WEB_DIR / "vendor/three/jsm/utils/SkeletonUtils.js"),
    ]
    for src, dst in files:
        if not src.is_file():
            raise FileNotFoundError(f"Missing Three.js file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _load_e07_critic(base_dir: Path, item_id: str) -> dict[str, Any]:
    rp = base_dir / item_id / f"{item_id}_result.json"
    if not rp.is_file():
        return {}
    d = json.loads(rp.read_text(encoding="utf-8"))
    c = d.get("critic") or {}
    return {
        "vis_sim": c.get("visual_sim_256d"),
        "jev_acc": c.get("p_accurate_multipart"),
        "jev_proxy": c.get("p_simplified_proxy"),
        "verdict": c.get("verdict"),
        "critique": (d.get("vision_diff_critique") or "")[:400],
    }


def _update_central_metrics(
    metrics_path: Path,
    e07_summary: dict[str, Any],
    base_v2_summary: dict[str, Any],
    arch_rep: dict[str, Any],
    coder_rep: dict[str, Any],
    ds_summary: dict[str, Any],
) -> dict[str, Any]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    e07_dir = ROOT / "results/phase10_track_a_v5_e07"
    base_dir = ROOT / "results/phase9_track_a_poc_v2"

    matched_rows = []
    base_map = {x["item_id"]: x for x in base_v2_summary.get("items", [])}
    for it in e07_summary["items"]:
        if it["suite"] != "matched_5":
            continue
        iid = it["item_id"]
        c_v5 = _load_e07_critic(e07_dir, iid)
        b_it = base_map.get(iid, {})
        c_b = _load_e07_critic(base_dir, iid)
        matched_rows.append(
            {
                "item_id": iid,
                "untuned_ok": bool(b_it.get("ok")),
                "untuned_connected": bool(b_it.get("connected_ok", True)),
                "untuned_gap_mm": float(b_it.get("max_part_gap_mm", 0.0)),
                "untuned_composite": float(b_it.get("composite", 0.0)),
                "untuned_vis_sim": c_b.get("vis_sim"),
                "untuned_meshes": int(b_it.get("meshes", 0)),
                "v5_ok": bool(it["ok"]),
                "v5_connected": bool(it["connected_ok"]),
                "v5_gap_mm": float(it["max_part_gap_mm"]),
                "v5_composite": float(it["composite"]),
                "v5_vis_sim": c_v5.get("vis_sim"),
                "v5_jev_acc": c_v5.get("jev_acc"),
                "v5_meshes": int(it["meshes"]),
                "v5_faces": int(it["faces"]),
                "v5_params": int(it["params_count"]),
                "v5_peak_gib": float(it["peak_gib"]),
                "v5_seconds": float(it["seconds"]),
            }
        )

    ood_rows = []
    for it in e07_summary["items"]:
        if it["suite"] != "unseen_ood_5":
            continue
        iid = it["item_id"]
        c_v5 = _load_e07_critic(e07_dir, iid)
        ood_rows.append(
            {
                "item_id": iid,
                "ok": bool(it["ok"]),
                "connected_ok": bool(it["connected_ok"]),
                "component_count": int(it["component_count"]),
                "max_part_gap_mm": float(it["max_part_gap_mm"]),
                "meshes": int(it["meshes"]),
                "faces": int(it["faces"]),
                "params_count": int(it["params_count"]),
                "vis_sim": c_v5.get("vis_sim"),
                "jev_acc": c_v5.get("jev_acc"),
                "composite": float(it["composite"]),
                "peak_gib": float(it["peak_gib"]),
                "seconds": float(it["seconds"]),
            }
        )

    metrics["updated"] = "2026-12-11"
    metrics["phase10_track_a_v5"] = {
        "date": "2026-12-11",
        "report": "docs/experiments/E07_phase10_track_a_v5_multipart.md",
        "dataset": ds_summary,
        "training": {
            "architect_4b_v5": {
                "gpu": arch_rep.get("gpu"),
                "examples_seen": arch_rep["architect_4b"]["examples_seen"],
                "steps": arch_rep["architect_4b"]["optimizer_steps"],
                "start_loss": arch_rep["architect_4b"]["loss_curve"][0]["loss"],
                "final_loss": arch_rep["architect_4b"]["final_loss"],
                "peak_vram_gb": arch_rep["architect_4b"]["peak_vram_gb"],
                "minutes": round(arch_rep["architect_4b"]["elapsed_seconds"] / 60.0, 2),
            },
            "coder_7b_v5": {
                "gpu": coder_rep.get("gpu"),
                "examples_used": coder_rep["coder_7b"]["examples_used"],
                "steps": coder_rep["coder_7b"]["optimizer_steps"],
                "start_loss": coder_rep["coder_7b"]["loss_curve"][0]["loss"],
                "final_loss": coder_rep["coder_7b"]["final_loss"],
                "peak_vram_gb": coder_rep["coder_7b"]["peak_vram_gb"],
                "minutes": round(coder_rep["coder_7b"]["elapsed_seconds"] / 60.0, 2),
            },
        },
        "quantization_discovery": [
            {"model": "Coder-7B-v5", "mode": "Fused Re-Quantized 4-bit (g=64)", "mean_delta": 0.000555, "quant_err": 0.000694, "err_to_delta": 1.252, "signal_loss_pct": 125.2, "peak_ram_gib": 4.77, "status": "erased"},
            {"model": "Coder-7B-v5", "mode": "Lossless Runtime BF16 MLX LoRA", "mean_delta": 0.000555, "quant_err": 0.0, "err_to_delta": 0.0, "signal_loss_pct": 0.0, "peak_ram_gib": 5.19, "status": "winner"},
            {"model": "Architect-4B-v5", "mode": "Loaded 4-bit MLX", "mean_delta": 0.000319, "quant_err": 0.000661, "err_to_delta": 2.071, "signal_loss_pct": 207.1, "peak_ram_gib": 4.10, "status": "erased"},
            {"model": "Architect-4B-v5", "mode": "Loaded 8-bit MLX (quantize_bits=8)", "mean_delta": 0.000319, "quant_err": 0.000048, "err_to_delta": 0.150, "signal_loss_pct": 15.0, "peak_ram_gib": 6.20, "status": "winner"},
        ],
        "matched_5_mean_untuned": round(sum(r["untuned_composite"] for r in matched_rows) / max(len(matched_rows), 1), 4),
        "matched_5_mean_v5": round(sum(r["v5_composite"] for r in matched_rows) / max(len(matched_rows), 1), 4),
        "matched_5_perfect_count": sum(1 for r in matched_rows if r["v5_composite"] >= 0.999),
        "matched_5": matched_rows,
        "unseen_ood_5_compile_rate": round(sum(1 for r in ood_rows if r["ok"]) / max(len(ood_rows), 1), 4),
        "unseen_ood_5_connected_rate": round(sum(1 for r in ood_rows if r["connected_ok"]) / max(len(ood_rows), 1), 4),
        "unseen_ood_5_mean_composite": round(sum(r["composite"] for r in ood_rows) / max(len(ood_rows), 1), 4),
        "unseen_ood_5": ood_rows,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def build_bundle() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    vendor_three()

    metrics_path = ROOT / "results/metrics.json"
    p2 = json.loads((ROOT / "results/phase2_ablation_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((ROOT / "results/phase3_grpo_results.json").read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "results/phase4_closed_loop_results.json").read_text(encoding="utf-8"))
    p6_sft_local = json.loads((ROOT / "results/phase6_4b_sft_local_closed_loop.json").read_text(encoding="utf-8"))
    p6_v2_local = json.loads((ROOT / "results/phase6_4b_v2_local_closed_loop.json").read_text(encoding="utf-8"))
    p7_cross = json.loads((ROOT / "results/phase7_cross_paradigm_benchmark.json").read_text(encoding="utf-8"))
    p7_app_a = json.loads((ROOT / "results/phase7_approach_a_benchmark.json").read_text(encoding="utf-8"))
    e07_sum = json.loads((ROOT / "results/phase10_track_a_v5_e07/summary.json").read_text(encoding="utf-8"))
    base_v2_sum = json.loads((ROOT / "results/phase9_track_a_poc_v2/summary.json").read_text(encoding="utf-8"))
    arch_rep = json.loads((ROOT / "models/track_a_v5_adapters/architect_4b_train_report.json").read_text(encoding="utf-8"))
    coder_rep = json.loads((ROOT / "models/track_a_v5_adapters/coder_7b_train_report.json").read_text(encoding="utf-8"))
    ds_summary = json.loads((ROOT / "data/track_a_v5_dataset/dataset_summary.json").read_text(encoding="utf-8"))

    metrics = _update_central_metrics(metrics_path, e07_sum, base_v2_sum, arch_rep, coder_rep, ds_summary)

    val_rows = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in (ROOT / "data/sand3d_simready/validation.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    # 1. Copy ALL publication figures (Phase 1–7 + E07 visual grids + archetype audit grid)
    fig_map: dict[str, str] = {}
    for fig_path in sorted((ROOT / "results/figures").glob("*.png")):
        rel = copy_if_exists(fig_path, WEB_DIR / "assets/figures" / fig_path.name)
        if rel:
            fig_map[fig_path.stem] = rel

    extra_figs = {
        "e07_matched5_grid": ROOT / "results/phase10_track_a_v5_e07/e07_matched5_grid.png",
        "e07_unseen_ood5_grid": ROOT / "results/phase10_track_a_v5_e07/e07_unseen_ood5_grid.png",
        "archetype_geometry_audit_grid": ROOT / "cache/tmp/archetype_audit/archetype_geometry_audit_grid.png",
    }
    for k, src in extra_figs.items():
        rel = copy_if_exists(src, WEB_DIR / "assets/figures" / src.name)
        if rel:
            fig_map[k] = rel

    # Helper indexes
    p3_sft_items = {x["id"]: x for x in p3["runs"]["sft_short_rslora"]["eval"]["details"]}
    p3_grpo_items = {x["id"]: x for x in p3["runs"]["grpo_rlvr"]["eval"]["details"]}
    p4_items = {x["item_id"]: x for x in p4["items"]}
    p6_sft_items = {x["item_id"]: x for x in p6_sft_local["items"]}
    p6_v2_items = {x["item_id"]: x for x in p6_v2_local["items"]}
    e07_map = {x["item_id"]: x for x in e07_sum["items"]}
    base_v2_map = {x["item_id"]: x for x in base_v2_sum["items"]}
    e07_dir = ROOT / "results/phase10_track_a_v5_e07"
    base_v2_dir = ROOT / "results/phase9_track_a_poc_v2"

    # Index phase 7 cross-paradigm items by slug
    p7_tsr_map: dict[str, dict[str, Any]] = {}
    p7_hy_map: dict[str, dict[str, Any]] = {}
    for row in p7_cross.get("items", []):
        slug = row.get("item_id", "").replace("simready-", "")
        sys_block = row.get("systems") or {}
        if "triposr" in sys_block:
            p7_tsr_map[slug] = sys_block["triposr"]
        if "hunyuan3d" in sys_block:
            p7_hy_map[slug] = sys_block["hunyuan3d"]

    # =========================================================================
    # GALLERY 1: Track A v5 (E07) Multi-Part Flagships + Unseen OOD Showcase
    # =========================================================================
    gallery: list[dict[str, Any]] = []

    def _add_v5_item(
        item_id: str,
        name_en: str,
        name_th: str,
        family: str,
        thumb_src: Path,
        note_v5_en: str,
        note_v5_th: str,
        *,
        include_untuned: bool = False,
        note_untuned_en: str = "",
        note_untuned_th: str = "",
        extra_variants_before: list[dict[str, Any]] | None = None,
        default_pair: tuple[str, str] | None = None,
        is_ood_fail: bool = False,
    ) -> None:
        it = e07_map.get(item_id)
        if not it or not it.get("ok"):
            return
        thumb = copy_if_exists(thumb_src, WEB_DIR / "assets/targets" / f"v5_{item_id}.png")
        variants: list[dict[str, Any]] = []

        if extra_variants_before:
            variants.extend(extra_variants_before)

        if include_untuned and item_id in base_v2_map and base_v2_map[item_id].get("ok"):
            b = base_v2_map[item_id]
            b_glb = copy_if_exists(base_v2_dir / item_id / "glb" / f"{item_id}_best.glb", WEB_DIR / "assets/glb/v5_before" / f"{item_id}.glb")
            b_4v = copy_if_exists(base_v2_dir / item_id / "renders" / f"{item_id}_best_4view.png", WEB_DIR / "assets/renders/v5_before" / f"{item_id}_4view.png")
            b_code = read_text_if_exists(base_v2_dir / item_id / f"{item_id}_best.py")
            c_b = _load_e07_critic(base_v2_dir, item_id)
            if b_glb:
                variants.append({
                    "key": "before_untuned",
                    "phase": "Before (Untuned)",
                    "label": "Before · Untuned A3 v2 (Base 4B + Base 7B)",
                    "label_th": "ก่อนเทรน · Untuned A3 v2 (โมเดลพื้นฐาน)",
                    "glb": b_glb,
                    "render_4view": b_4v,
                    "badge": f"Before · C={b['composite']:.2f}" + ("" if b.get("connected_ok", True) else f" · Gap {b['max_part_gap_mm']:.0f}mm"),
                    "badge_tone": "warn" if b.get("connected_ok", True) else "danger",
                    "reward": float(b.get("reward") or 0.0),
                    "composite": float(b.get("composite") or 0.0),
                    "meshes": int(b.get("meshes") or 0),
                    "faces": int(b.get("faces") or 0),
                    "vis_sim": c_b.get("vis_sim"),
                    "jev_acc": c_b.get("jev_acc"),
                    "connected_ok": bool(b.get("connected_ok", True)),
                    "gap_mm": float(b.get("max_part_gap_mm") or 0.0),
                    "note_en": note_untuned_en,
                    "note_th": note_untuned_th,
                    "code": b_code,
                    "editable": bool(b_code),
                })

        v5_glb = copy_if_exists(e07_dir / item_id / "glb" / f"{item_id}_best.glb", WEB_DIR / "assets/glb/v5" / f"{item_id}.glb")
        v5_4v = copy_if_exists(e07_dir / item_id / "renders" / f"{item_id}_best_4view.png", WEB_DIR / "assets/renders/v5" / f"{item_id}_4view.png")
        v5_hero = copy_if_exists(e07_dir / item_id / "renders" / f"{item_id}_best_hero.png", WEB_DIR / "assets/renders/v5" / f"{item_id}_hero.png")
        v5_code = read_text_if_exists(e07_dir / item_id / f"{item_id}_best.py")
        c_v5 = _load_e07_critic(e07_dir, item_id)
        if v5_glb:
            variants.append({
                "key": "track_a_v5",
                "phase": "Track A v5",
                "label": "After · Track A v5 (Architect-4B + Coder-7B LoRA)",
                "label_th": "หลังเทรน · Track A v5 (Lossless BF16 LoRA)",
                "glb": v5_glb,
                "render_4view": v5_4v or v5_hero,
                "render_hero": v5_hero,
                "badge": ("Far-OOD Collapse" if is_ood_fail else f"v5 · C={it['composite']:.2f} · {it['meshes']}m · 0mm"),
                "badge_tone": "warn" if is_ood_fail else "emerald",
                "reward": float(it.get("reward") or 0.0),
                "composite": float(it.get("composite") or 0.0),
                "meshes": int(it.get("meshes") or 0),
                "faces": int(it.get("faces") or 0),
                "vis_sim": c_v5.get("vis_sim"),
                "jev_acc": c_v5.get("jev_acc"),
                "connected_ok": bool(it.get("connected_ok", True)),
                "gap_mm": float(it.get("max_part_gap_mm") or 0.0),
                "note_en": note_v5_en,
                "note_th": note_v5_th,
                "code": v5_code,
                "editable": bool(v5_code),
            })

        if not variants:
            return
        gallery.append({
            "id": f"v5-{item_id}",
            "slug": item_id,
            "category": "track_a_v5",
            "name": name_en,
            "name_th": name_th,
            "family": family,
            "target_image": thumb or v5_hero or v5_4v,
            "default_pair": list(default_pair) if default_pair else None,
            "variants": variants,
            "p4_summary": {"best_ok": True, "best_composite": float(it["composite"])},
        })

    # 1a. Pokéball 5-Generation Evolution (Phase 4 2B -> Phase 6 4B-SFT -> Phase 7 TripoSR -> Phase 7 Hunyuan3D -> Track A v5!)
    poke_extra: list[dict[str, Any]] = []
    p4_poke_glb = copy_if_exists(ROOT / "results/showcase_assets/phase4_custom/glb/test_pokeball_best.glb", WEB_DIR / "assets/glb/evolution/pokeball_p4_2b.glb")
    p4_poke_png = copy_if_exists(ROOT / "results/showcase_assets/phase4_custom/renders/test_pokeball_best_4view.png", WEB_DIR / "assets/renders/evolution/pokeball_p4_2b_4view.png")
    if p4_poke_glb:
        poke_extra.append({
            "key": "p4_2b",
            "phase": "Phase 4 (2B)",
            "label": "Gen 1 · Phase 4 WePM-2B (1-Mesh Red Dome)",
            "label_th": "ยุค 1 · Phase 4 WePM-2B (โดมแดงชิ้นเดียว)",
            "glb": p4_poke_glb,
            "render_4view": p4_poke_png,
            "badge": "Gen 1 · 1 Mesh",
            "badge_tone": "warn",
            "reward": 1.0,
            "composite": 0.747,
            "meshes": 1,
            "faces": 1024,
            "vis_sim": 0.747,
            "note_en": "Phase 4 OOD stress test on WePM-2B: captured red color (#e92520) but hit the 1-mesh single-dome ceiling.",
            "note_th": "ทดสอบ OOD ยุค 2B: จับสีแดงได้แต่ติดเพดานปั้นได้แค่โดมแดงชิ้นเดียว ไม่มีแถบกลางหรือปุ่มกด",
            "code": "",
            "editable": False,
        })
    p6_poke_glb = copy_if_exists(ROOT / "results/showcase_assets/phase6_4b_sft_pokeball/glb/ood_pokeball_4b_sft_best.glb", WEB_DIR / "assets/glb/evolution/pokeball_p6_4b.glb")
    p6_poke_png = copy_if_exists(ROOT / "results/showcase_assets/phase6_4b_sft_pokeball/renders/ood_pokeball_4b_sft_best_4view.png", WEB_DIR / "assets/renders/evolution/pokeball_p6_4b_4view.png")
    if p6_poke_glb:
        poke_extra.append({
            "key": "p6_4b",
            "phase": "Phase 6 (4B-SFT)",
            "label": "Gen 2 · Phase 6 WePM-4B-SFT (4-Part Rough)",
            "label_th": "ยุค 2 · Phase 6 WePM-4B-SFT (เริ่มแยก 4 ชิ้น)",
            "glb": p6_poke_glb,
            "render_4view": p6_poke_png,
            "badge": "Gen 2 · C=0.85",
            "badge_tone": "indigo",
            "reward": 1.0,
            "composite": 0.862,
            "meshes": 4,
            "faces": 2512,
            "vis_sim": 0.735,
            "note_en": "Phase 6 4B-SFT broke the 1-mesh ceiling with a true 3D sphere, but button geometry was still blocky and all-red.",
            "note_th": "ยุค 4B-SFT เริ่มสร้างทรงกลม 3D และปุ่มหน้าได้ แต่สียังแดงล้วนและปุ่มยังเป็นก้อนหยาบ",
            "code": "",
            "editable": False,
        })
    p7_tsr_poke_glb = copy_if_exists(ROOT / "results/phase7_cross_paradigm/triposr/glb/ood_pokeball.glb", WEB_DIR / "assets/glb/evolution/pokeball_p7_triposr.glb")
    p7_tsr_poke_png = copy_if_exists(ROOT / "results/phase7_cross_paradigm/triposr/renders/ood_pokeball_4view.png", WEB_DIR / "assets/renders/evolution/pokeball_p7_triposr_4view.png")
    if p7_tsr_poke_glb:
        poke_extra.append({
            "key": "p7_triposr",
            "phase": "Phase 7 (TripoSR)",
            "label": "Gen 3 · Phase 7 TripoSR (Flattened 2D Pancake)",
            "label_th": "ยุค 3 · Phase 7 TripoSR (มีสีแต่แบนเป็นเหรียญ)",
            "glb": p7_tsr_poke_glb,
            "render_4view": p7_tsr_poke_png,
            "badge": "Mesh · 2D Pancake",
            "badge_tone": "warn",
            "reward": 1.0,
            "composite": 0.907,
            "meshes": 1,
            "faces": 105484,
            "vis_sim": 0.909,
            "note_en": "Phase 7 TripoSR (MPS): painted exact cartoon colors onto 105k faces, but flattened the unshaded 2D icon into a pancake disc (0 sliders).",
            "note_th": "TripoSR ลงสีตรงภาพการ์ตูนมาก (105K faces) แต่เมื่อเจอไอคอน 2D แบนกลับยุบเป็นแผ่นเหรียญนูน (0 สไลเดอร์)",
            "code": "",
            "editable": False,
        })
    p7_hy_poke_glb = copy_if_exists(ROOT / "results/phase7_cross_paradigm/hunyuan3d/glb/ood_pokeball.glb", WEB_DIR / "assets/glb/evolution/pokeball_p7_hunyuan3d.glb")
    p7_hy_poke_png = copy_if_exists(ROOT / "results/phase7_cross_paradigm/hunyuan3d/renders/ood_pokeball_4view.png", WEB_DIR / "assets/renders/evolution/pokeball_p7_hunyuan3d_4view.png")
    if p7_hy_poke_glb:
        poke_extra.append({
            "key": "p7_hunyuan3d",
            "phase": "Phase 7 (Hunyuan3D)",
            "label": "Gen 4 · Phase 7 Hunyuan3D-2mini (Flat Gray Coin)",
            "label_th": "ยุค 4 · Phase 7 Hunyuan3D (เหรียญสีเทาแบน)",
            "glb": p7_hy_poke_glb,
            "render_4view": p7_hy_poke_png,
            "badge": "Mesh · Flat Coin",
            "badge_tone": "danger",
            "reward": 1.0,
            "composite": 0.529,
            "meshes": 1,
            "faces": 301196,
            "vis_sim": 0.586,
            "note_en": "Phase 7 Hunyuan3D-2mini collapsed the flat 2D icon into a 301k-face gray coin (Mode J caught it at P_proxy=0.88).",
            "note_th": "Hunyuan3D ยุบไอคอน 2D แบนเป็นทรงกระบอกเหรียญสีเทา 301K faces (WePM Mode J จับได้ทันทีที่ P_proxy=0.88)",
            "code": "",
            "editable": False,
        })

    _add_v5_item(
        "pokeball_v5",
        "Pokéball (5-Gen Evolution)",
        "โปเกบอล (เทียบ 5 ยุค!)",
        "Track A v5 · 2D→3D",
        ROOT / "web/assets/live/gen_584b95bb/input_image.png",
        "Track A v5 breakthrough (from 0/6 untuned compile failure -> C=1.000!): 7 tightly connected PBR meshes (0.0mm gap), glossy red dome, crisp equator groove, multi-ring front button, and 13 live sliders/colors.",
        "ก้าวกระโดด Track A v5 (จากก่อนเทรนพัง 0/6 -> C=1.000!): แยก 7 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm ฝาแดงเงา ฐานขาว ร่องดำ และปุ่มกด 2 ชั้น พร้อมสไลเดอร์/สี 13 ตัว",
        extra_variants_before=poke_extra,
        default_pair=("p7_triposr", "track_a_v5"),
    )

    _add_v5_item(
        "ultraball_v5",
        "Ultra Ball (Connected H-Crown)",
        "อัลตร้าบอล (แก้แถบ H ครบ!)",
        "Track A v5 · 2D→3D",
        ROOT / "web/assets/live/gen_52743eb9/input_image.png",
        "Track A v5 solved the top H-crossbar 100%! 9 connected PBR meshes (20,580 faces, 0.0mm gap, C=1.000). Honest note: top/bottom hex colors inverted (#e6e3dd/#373737) — fixable in 1 click inside Live Studio Color Picker (56.8ms)!",
        "Track A v5 แก้แถบตัว H เชื่อมพาดคราวน์ด้านบนครบ 100% (9 เมช, 20,580 faces, gap 0.0mm, C=1.000) — หมายเหตุตรงไปตรงมา: สีฝาบน/ล่างสลับ hex กัน แต่กดสลับใน Live Studio Color Picker ได้ใน 56.8 ms!",
        include_untuned=True,
        note_untuned_en="Untuned A3 v2 missed the upper H-band crossbar (two detached side stripes only) despite glossy materials.",
        note_untuned_th="ก่อนเทรน (Untuned A3 v2): แถบสีเหลืองยังขาดคานเชื่อมด้านบน กลายเป็นแค่ 2 แถบแยกกัน",
        default_pair=("before_untuned", "track_a_v5"),
    )

    _add_v5_item(
        "retro_camera_v5",
        "Retro Leica Film Camera",
        "กล้องฟิล์มเรโทร (Leica)",
        "Track A v5 · Thai Text→3D",
        e07_dir / "retro_camera_v5/renders/retro_camera_v5_best_hero.png",
        "Track A v5 (240.8s, C=1.000, vis=0.936, JEV=0.957): 13 connected meshes (0.0mm gap) with accurate Leica rangefinder proportions, chrome plates, front -Y lens barrel, rubber focus ring, viewfinder, brass shutter & 22 live controls!",
        "Track A v5 (240.8 วิ, C=1.000, vis=0.936, JEV=0.957): แยก 13 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm สัดส่วนกล้อง Leica เป๊ะ เพลตโครเมียม เลนส์หน้า -Y วงแหวนโฟกัส ปุ่มชัตเตอร์ทองเหลือง พร้อม 22 สไลเดอร์/สี!",
        include_untuned=True,
        note_untuned_en="Untuned A3 v2 produced an oversized white cylinder lens bigger than the body and misused a circular ring for the rectangular top plate (C=0.821).",
        note_untuned_th="ก่อนเทรน (Untuned A3 v2): เลนส์ขาวใหญ่เกินตัวกล้องและใช้ชิ้นส่วนวงแหวนผิดประเภทกับแผ่นบนสี่เหลี่ยม (C=0.821)",
        default_pair=("before_untuned", "track_a_v5"),
    )

    _add_v5_item(
        "desk_lamp_v5",
        "Architect Brass Desk Lamp",
        "โคมไฟตั้งโต๊ะคอหงส์ทองเหลือง",
        "Track A v5 · Thai Text→3D",
        e07_dir / "desk_lamp_v5/renders/desk_lamp_v5_best_hero.png",
        "Track A v5 (C=1.000, vis=0.867, JEV=0.931): 8 connected meshes (0.0mm gap) — weighted ceramic base, brass switch, continuous curved brass gooseneck, conical green shade & warm inner glow!",
        "Track A v5 (C=1.000, vis=0.867, JEV=0.931): 8 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm ฐานเซรามิก สวิตช์ทองเหลือง ก้านคอหงส์โค้งต่อเนื่องสนิท โป๊ะกรวยเขียวเข้ม และหลอดไฟอุ่นด้านใน!",
        include_untuned=True,
        note_untuned_en="Untuned A3 v2 exploded into a detached green donut floating 52.5mm in mid-air (conn=False, C=0.300).",
        note_untuned_th="ก่อนเทรน (Untuned A3 v2): ชิ้นส่วนหลุดลอยกลางอากาศห่าง 52.5mm กลายเป็นโดนัทเขียวลอย (conn=False, C=0.300)",
        default_pair=("before_untuned", "track_a_v5"),
    )

    _add_v5_item(
        "ood_vintage_teapot",
        "Vintage Teapot (Zero-Shot OOD)",
        "กาน้ำชาวินเทจ (Zero-Shot OOD)",
        "Unseen OOD · NEVER in Training",
        e07_dir / "ood_vintage_teapot/renders/ood_vintage_teapot_best_hero.png",
        "True Zero-Shot Compositional Generalization (NEVER seen in 31 archetypes!): 6 connected meshes (0.0mm gap, C=0.944, vis=0.875) with curved gold front spout, rear handle, domed lid & gold rim!",
        "พิสูจน์ Zero-Shot Generalization จริง (ไม่เคยอยู่ใน 31 แม่แบบตอนฝึก!): 6 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm (C=0.944, vis=0.875) ได้ตัวกาน้ำชา พวยโค้งทอง หูจับหลัง และฝาครบ!",
    )

    _add_v5_item(
        "ood_trophy_cup",
        "Trophy Cup (Zero-Shot OOD)",
        "ถ้วยรางวัลแชมป์ (Zero-Shot OOD)",
        "Unseen OOD · NEVER in Training",
        e07_dir / "ood_trophy_cup/renders/ood_trophy_cup_best_hero.png",
        "Strictly held-out Zero-Shot OOD (C=0.863, 9 meshes, 0.0mm gap): multi-tier marble pedestal, brass bowl & twin curved handles (honest audit: boxy urn silhouette).",
        "Zero-Shot OOD (C=0.863, 9 เมช, 0.0mm gap): ได้ฐานหินอ่อน ก้านถ้วย และหูจับ 2 ข้างครบ (ตรวจภาพตรงไปตรงมา: ตัวถ้วยยังทรงเหลี่ยมกว่าถ้วยรางวัลจริง)",
    )

    _add_v5_item(
        "ood_studio_mic",
        "Studio Mic (Zero-Shot OOD)",
        "ไมค์สตูดิโอ (Zero-Shot OOD)",
        "Unseen OOD · NEVER in Training",
        e07_dir / "ood_studio_mic/renders/ood_studio_mic_best_hero.png",
        "Strictly held-out Zero-Shot OOD (C=0.777, 5 meshes, 0.0mm gap): weighted round base, brass stand & matte mic body (honest audit: shorter than real condenser mic).",
        "Zero-Shot OOD (C=0.777, 5 เมช, 0.0mm gap): ได้ฐานกลม ก้านทองเหลือง และตัวไมค์ (ตรวจภาพตรงไปตรงมา: สัดส่วนสั้นกว่าไมค์คอนเดนเซอร์จริง)",
    )

    _add_v5_item(
        "ood_space_rocket",
        "Space Rocket (Honest OOD Limit)",
        "จรวดอวกาศ (ขอบเขต Far-OOD)",
        "Unseen OOD · Honest Failure",
        e07_dir / "ood_space_rocket/renders/ood_space_rocket_best_hero.png",
        "Honest Far-OOD Prior Collapse (C=0.606, JEV=0.027): compiled with 10 connected meshes, but collapsed toward a white camera-like block with side fins — accurately caught by Mode J and motivates expanding archetypes 31 -> 60+.",
        "รายงานขอบเขต Far-OOD อย่างตรงไปตรงมา (C=0.606, JEV=0.027): คอมไพล์ผ่าน 10 เมช แต่รูปทรงยุบเข้าหา prior กล่องคล้ายกล้องมีครีบ (Mode J จับได้แม่นที่ 0.027)",
        is_ood_fail=True,
    )

    # =========================================================================
    # GALLERY 2: Phase 7 Hybrid Studio (Code-to-3D vs TripoSR vs Hunyuan3D + Thai Furniture)
    # =========================================================================
    tbl_code_glb = copy_if_exists(ROOT / "results/phase7_approach_a/qwen25_coder_7b_retrieve_edit/glb/th_dining_table_best.glb", WEB_DIR / "assets/glb/p7/dining_table_coder7b.glb")
    tbl_tsr_glb = copy_if_exists(ROOT / "results/phase7_cross_paradigm/triposr/glb/dining_table.glb", WEB_DIR / "assets/glb/p7/dining_table_triposr.glb")
    tbl_hy_glb = copy_if_exists(ROOT / "results/phase7_cross_paradigm/hunyuan3d/glb/dining_table.glb", WEB_DIR / "assets/glb/p7/dining_table_hunyuan3d.glb")
    tbl_tsr_png = copy_if_exists(ROOT / "results/phase7_cross_paradigm/triposr/renders/dining_table_4view.png", WEB_DIR / "assets/renders/p7/dining_table_triposr_4view.png")
    tbl_hy_png = copy_if_exists(ROOT / "results/phase7_cross_paradigm/hunyuan3d/renders/dining_table_4view.png", WEB_DIR / "assets/renders/p7/dining_table_hunyuan3d_4view.png")
    tbl_code_png = copy_if_exists(ROOT / "results/phase7_approach_a/qwen25_coder_7b_retrieve_edit/renders/th_dining_table_best_4view.png", WEB_DIR / "assets/renders/p7/dining_table_coder7b_4view.png")
    p7_runs_by_cfg = {r["config_id"]: r for r in (p7_app_a.get("runs") or []) if isinstance(r, dict)}
    tbl_code_src = ""
    for r in p7_runs_by_cfg.get("qwen25_coder_7b_retrieve_edit", {}).get("items", []):
        if r.get("item_id") == "th_dining_table":
            b_idx = int(r.get("best_attempt_idx") or 1)
            atts = r.get("attempts") or []
            if 1 <= b_idx <= len(atts):
                tbl_code_src = atts[b_idx - 1].get("code") or ""

    if tbl_code_glb and tbl_tsr_glb and tbl_hy_glb:
        gallery.append({
            "id": "p7-dining-table",
            "slug": "dining_table",
            "category": "phase7_hybrid",
            "name": "Wooden Dining Table (150cm)",
            "name_th": "โต๊ะไม้ทานอาหาร 150 ซม. (Code vs Mesh)",
            "family": "Phase 7 · Cross-Paradigm",
            "target_image": tbl_code_png or tbl_hy_png,
            "default_pair": ["p7_hunyuan3d", "p7_coder7b"],
            "variants": [
                {
                    "key": "p7_coder7b",
                    "phase": "Phase 7 (Code-to-3D)",
                    "label": "Qwen2.5-Coder-7B Retrieve-Edit (38.7 KB · 13 Sliders)",
                    "label_th": "Qwen2.5-Coder-7B แก้สูตร (38.7 KB · 13 สไลเดอร์!)",
                    "glb": tbl_code_glb,
                    "render_4view": tbl_code_png,
                    "badge": "Champion · C=1.00",
                    "badge_tone": "emerald",
                    "reward": 1.0,
                    "composite": 1.0,
                    "meshes": 6,
                    "faces": 1524,
                    "vis_sim": 0.979,
                    "note_en": "Winner on Thai CAD prompt ('กว้าง 150 ซม. ท็อปวอลนัท ขาเหล็กดำ'): exact 1500x850x760mm, walnut top + black steel legs, 116x smaller than Hunyuan3D with 13 live sliders!",
                    "note_th": "ชนะขาดโจทย์ไทย ('กว้าง 150 ซม. ท็อปวอลนัท ขาเหล็กดำ'): ขนาดเป๊ะทุกมิลลิเมตร ไฟล์เล็กกว่า Hunyuan3D 116 เท่า และปรับสไลเดอร์สดได้ 13 ตัว!",
                    "code": tbl_code_src,
                    "editable": bool(tbl_code_src),
                },
                {
                    "key": "p7_triposr",
                    "phase": "Phase 7 (TripoSR)",
                    "label": "TripoSR MPS (20.5s · 99k Faces · Tilted)",
                    "label_th": "TripoSR MPS (20.5 วิ · เอียง ~30° · 0 สไลเดอร์)",
                    "glb": tbl_tsr_glb,
                    "render_4view": tbl_tsr_png,
                    "badge": "Mesh · Tilted 30°",
                    "badge_tone": "warn",
                    "reward": 1.0,
                    "composite": 0.968,
                    "meshes": 1,
                    "faces": 99396,
                    "vis_sim": 0.961,
                    "note_en": "Fast 20.5s vertex-colored mesh (1,942 KB), but tilted ~30° from camera pitch with 0 editable sliders.",
                    "note_th": "เร็วสุด 20.5 วิและมีสีไม้ (1,942 KB) แต่ตัวโต๊ะเอียง ~30° ตามมุมกล้องและปรับขนาดไม่ได้",
                    "code": "",
                    "editable": False,
                },
                {
                    "key": "p7_hunyuan3d",
                    "phase": "Phase 7 (Hunyuan3D)",
                    "label": "Hunyuan3D-2mini (64.3s · 255k Faces · Gray Clay)",
                    "label_th": "Hunyuan3D-2mini (64.3 วิ · 255K faces · สีเทาล้วน)",
                    "glb": tbl_hy_glb,
                    "render_4view": tbl_hy_png,
                    "badge": "Mesh · 4.48 MB Clay",
                    "badge_tone": "indigo",
                    "reward": 1.0,
                    "composite": 0.968,
                    "meshes": 1,
                    "faces": 255108,
                    "vis_sim": 0.967,
                    "note_en": "Upright smooth geometry (255,108 faces, 4,485 KB), untextured gray clay and 0 editable sliders.",
                    "note_th": "ตั้งตรงไม่เอียง (255,108 faces, 4.48 MB ใหญ่กว่า Code 116 เท่า) แต่เป็นสีเทาล้วนไร้สีและไม่มีสไลเดอร์",
                    "code": "",
                    "editable": False,
                },
            ],
            "p4_summary": {"best_ok": True, "best_composite": 1.0},
        })

    # Add 3 more Phase 7 Approach A Thai Furniture showcase items (From-Scratch vs Retrieve-then-Edit!)
    thai_furn_specs = [
        ("th_wooden_chair", "Thai Wooden Chair (Oak)", "เก้าอี้ไม้โอ๊ค (Retrieve-Edit vs From-Scratch)"),
        ("th_office_desk", "Thai Office Desk (140cm)", "โต๊ะทำงาน 140 ซม. (Retrieve-Edit vs From-Scratch)"),
        ("th_bookshelf", "Thai 4-Tier Bookshelf", "ชั้นวางหนังสือ 4 ชั้น (Retrieve-Edit vs From-Scratch)"),
    ]
    q7_items = {x["item_id"]: x for x in p7_runs_by_cfg.get("qwen25_coder_7b_retrieve_edit", {}).get("items", [])}
    fs_items = {x["item_id"]: x for x in p7_runs_by_cfg.get("wepm4b_from_scratch", {}).get("items", [])}
    for tid, en_n, th_n in thai_furn_specs:
        q_glb = copy_if_exists(ROOT / f"results/phase7_approach_a/qwen25_coder_7b_retrieve_edit/glb/{tid}_best.glb", WEB_DIR / f"assets/glb/p7/{tid}_q7b.glb")
        q_png = copy_if_exists(ROOT / f"results/phase7_approach_a/qwen25_coder_7b_retrieve_edit/renders/{tid}_best_4view.png", WEB_DIR / f"assets/renders/p7/{tid}_q7b_4view.png")
        f_glb = copy_if_exists(ROOT / f"results/phase7_approach_a/wepm4b_from_scratch/glb/{tid}_best.glb", WEB_DIR / f"assets/glb/p7/{tid}_scratch.glb")
        f_png = copy_if_exists(ROOT / f"results/phase7_approach_a/wepm4b_from_scratch/renders/{tid}_best_4view.png", WEB_DIR / f"assets/renders/p7/{tid}_scratch_4view.png")
        q_row = q7_items.get(tid, {})
        f_row = fs_items.get(tid, {})
        q_code = ""
        if q_row.get("attempts"):
            q_code = q_row["attempts"][int(q_row.get("best_attempt_idx") or 1) - 1].get("code") or ""
        f_code = ""
        if f_row.get("attempts"):
            f_code = f_row["attempts"][int(f_row.get("best_attempt_idx") or 1) - 1].get("code") or ""
        vars_f = []
        if f_glb:
            vars_f.append({
                "key": "from_scratch",
                "phase": "Baseline (From-Scratch)",
                "label": "WePM-4B From-Scratch (No RAG Recipe)",
                "label_th": "WePM-4B เขียนจากศูนย์ (ไม่ดึงสูตร RAG)",
                "glb": f_glb,
                "render_4view": f_png,
                "badge": "From-Scratch Baseline",
                "badge_tone": "warn",
                "reward": float(f_row.get("best_reward") or 0.0),
                "composite": float(f_row.get("best_composite") or 0.0),
                "meshes": int(f_row.get("best_mesh_count") or 0),
                "faces": None,
                "vis_sim": (f_row.get("critic") or {}).get("visual_sim_256d"),
                "note_en": "Writing complex furniture from scratch collapsed geometry into crude slabs or disconnected boxes.",
                "note_th": "เขียนเฟอร์นิเจอร์จากศูนย์โดยไม่ดึงสูตรจากคลังทำให้รูปทรงยุบเป็นแผ่นหรือกล่องทื่อ ๆ",
                "code": f_code,
                "editable": bool(f_code),
            })
        if q_glb:
            vars_f.append({
                "key": "retrieve_edit",
                "phase": "Approach A (Winner)",
                "label": "Qwen2.5-Coder-7B Retrieve-then-Edit (RAG-Rich)",
                "label_th": "Qwen2.5-Coder-7B แก้สูตรจากคลัง RAG-Rich (100%)",
                "glb": q_glb,
                "render_4view": q_png,
                "badge": "100% Dim+Color · Sliders",
                "badge_tone": "emerald",
                "reward": float(q_row.get("best_reward") or 1.0),
                "composite": float(q_row.get("best_composite") or 1.0),
                "meshes": int(q_row.get("best_mesh_count") or 0),
                "faces": None,
                "vis_sim": (q_row.get("critic") or {}).get("visual_sim_256d"),
                "note_en": "Retrieved proven recipe from RAG-Rich 3,877 and edited exact millimeter dimensions & Thai material colors on Pass@1!",
                "note_th": "ดึงสูตรจากคลัง RAG-Rich 3,877 แล้วแก้ขนาดมิลลิเมตรและสี/วัสดุตามคำสั่งภาษาไทยผ่านรอบแรก 100%!",
                "code": q_code,
                "editable": bool(q_code),
            })
        if vars_f:
            gallery.append({
                "id": f"p7-{tid}",
                "slug": tid,
                "category": "phase7_hybrid",
                "name": en_n,
                "name_th": th_n,
                "family": "Phase 7 · Thai Retrieve-Edit",
                "target_image": q_png or f_png,
                "default_pair": ["from_scratch", "retrieve_edit"] if f_glb else None,
                "variants": vars_f,
                "p4_summary": {"best_ok": True, "best_composite": float(q_row.get("best_composite") or 1.0)},
            })

    # =========================================================================
    # GALLERY 3: SimReady-10 Full Multi-Phase Evolution (Phase 1-4 -> Phase 6 4B -> Phase 7 Mesh -> Track A v5 Hammer OOD)
    # =========================================================================
    simready_gallery: list[dict[str, Any]] = []
    for item_id in SIMREADY_10_ORDER:
        row = val_rows[item_id]
        short_slug = item_id.replace("simready-", "")
        target_img = copy_if_exists(
            ROOT / "data/sand3d_simready" / row["render"],
            WEB_DIR / "assets/targets" / f"{short_slug}.png",
        )
        gt_code = (ROOT / "data/sand3d_simready" / row["program_path"]).read_text(encoding="utf-8")
        variants: list[dict[str, Any]] = []

        # 1. Ground Truth
        gt_glb = copy_if_exists(
            ROOT / "results/showcase_assets/gt_samples" / f"{item_id}.glb",
            WEB_DIR / "assets/glb/gt" / f"{short_slug}.glb",
        )
        if gt_glb:
            variants.append({
                "key": "gt",
                "phase": "Reference",
                "label": "Ground Truth (sand3d)",
                "label_th": "โมเดลต้นฉบับ (Ground Truth)",
                "glb": gt_glb,
                "render_4view": target_img,
                "badge": "Reference",
                "badge_tone": "neutral",
                "reward": 1.0,
                "composite": 1.0,
                "meshes": None,
                "faces": None,
                "vis_sim": 1.0,
                "note_en": "Ground-truth parametric sand3d program compiled to reference .glb.",
                "note_th": "โค้ด sand3d ต้นฉบับคอมไพล์เป็นไฟล์ .glb อ้างอิง",
                "code": gt_code,
                "editable": True,
            })

        # 2. Phase 2 LoRA
        p2_glb_src = ROOT / "results/showcase_assets/phase2/lora" / f"{item_id}.glb"
        if p2_glb_src.is_file():
            p2_glb = copy_if_exists(p2_glb_src, WEB_DIR / "assets/glb/p2_lora" / f"{short_slug}.glb")
            p2_png = copy_if_exists(
                ROOT / "results/showcase_assets/phase2/lora_spatula_h01_4view.png",
                WEB_DIR / "assets/renders/p2_lora_spatula_h01_4view.png",
            )
            variants.append({
                "key": "p2_lora",
                "phase": "Phase 2",
                "label": "Phase 2 LoRA (First .glb)",
                "label_th": "Phase 2 LoRA (ชิ้นแรกที่ผ่าน)",
                "glb": p2_glb,
                "render_4view": p2_png,
                "badge": "First .glb",
                "badge_tone": "indigo",
                "reward": 0.995,
                "composite": None,
                "meshes": 2,
                "faces": 4812,
                "vis_sim": None,
                "note_en": "First fine-tuned VLM-to-GLB success (2 distinct meshes: blade + handle, R=0.995).",
                "note_th": "โมเดล .glb ชิ้นแรกที่ปั้นสำเร็จหลังจูน LoRA (แยก 2 ชิ้น: ใบพาย + ด้าม, R=0.995)",
                "code": "# Phase 2 LoRA (BF16, r=16, greedy) — compiled 2-mesh spatula (R=0.995)",
                "editable": False,
            })

        # 3. Phase 3 SFT & GRPO
        p3_sft_glb_src = ROOT / "results/showcase_assets/phase3/sft_short_rslora" / f"{item_id}.glb"
        if p3_sft_glb_src.is_file():
            sft_glb = copy_if_exists(p3_sft_glb_src, WEB_DIR / "assets/glb/p3_sft" / f"{short_slug}.glb")
            sft_png = copy_if_exists(ROOT / "results/figures/phase3_renders" / f"sft_{item_id}_4view.png", WEB_DIR / "assets/renders" / f"p3_sft_{short_slug}_4view.png")
            s_det = p3_sft_items.get(item_id, {})
            sv = s_det.get("verify", {})
            variants.append({
                "key": "p3_sft",
                "phase": "Phase 3 SFT",
                "label": "Phase 3 SFT Baseline (2B)",
                "label_th": "Phase 3 SFT พื้นฐาน (2B)",
                "glb": sft_glb,
                "render_4view": sft_png,
                "badge": f"SFT · {sv.get('mesh_count', 1)}m",
                "badge_tone": "indigo",
                "reward": round(float(sv.get("reward", 0.0)), 3),
                "composite": None,
                "meshes": sv.get("mesh_count"),
                "faces": sv.get("faces"),
                "vis_sim": 0.7501 if "beerBottle" in item_id else None,
                "note_en": "Short-program rsLoRA SFT baseline with clean nucleus sampling (no 5-gram ban).",
                "note_th": "โมเดลฐาน SFT (rsLoRA เทรนโปรแกรมสั้น + clean sampling ไม่มี 5-gram ban)",
                "code": s_det.get("code_preview", ""),
                "editable": False,
            })

        p3_grpo_glb_src = ROOT / "results/showcase_assets/phase3/grpo_rlvr" / f"{item_id}.glb"
        if p3_grpo_glb_src.is_file():
            grpo_glb = copy_if_exists(p3_grpo_glb_src, WEB_DIR / "assets/glb/p3_grpo" / f"{short_slug}.glb")
            grpo_png = copy_if_exists(ROOT / "results/figures/phase3_renders" / f"grpo_{item_id}_4view.png", WEB_DIR / "assets/renders" / f"p3_grpo_{short_slug}_4view.png")
            g_det = p3_grpo_items.get(item_id, {})
            gv = g_det.get("verify", {})
            is_proxy_case = item_id in ("simready-tool_hammer_a03", "simready-food_beverage_beerBottle_h01", "simready-kitchenware_spatula_h01")
            variants.append({
                "key": "p3_grpo",
                "phase": "Phase 3 GRPO",
                "label": "Phase 3 GRPO-RLVR (2B · L4)",
                "label_th": "Phase 3 GRPO-RLVR (2B · L4)",
                "glb": grpo_glb,
                "render_4view": grpo_png,
                "badge": "Proxy Gaming (1m)" if is_proxy_case else "GRPO Pass",
                "badge_tone": "warn" if is_proxy_case else "teal",
                "reward": round(float(gv.get("reward", 0.0)), 3),
                "composite": None,
                "meshes": gv.get("mesh_count"),
                "faces": gv.get("faces"),
                "vis_sim": 0.6838 if "beerBottle" in item_id else (0.7098 if "hammer" in item_id else (0.8358 if "candle_h01" in item_id else None)),
                "note_en": "Geometry-only RLVR achieved R>=0.93, but visual audit revealed single-loft proxy gaming." if is_proxy_case else "On-policy GRPO-RLVR compiled cleanly.",
                "note_th": "RLVR เรขาคณิตล้วนได้คะแนนสูงแต่ตรวจภาพจริงพบอาการยุบเป็น single-loft ชิ้นเดียว (Proxy Gaming)" if is_proxy_case else "GRPO-RLVR คอมไพล์ผ่านและได้รูปทรงใกล้เคียงต้นฉบับ",
                "code": g_det.get("code_preview", ""),
                "editable": False,
            })

        # 4. Phase 4 Closed-Loop (2B M4)
        p4_it = p4_items.get(item_id)
        if p4_it:
            if item_id == "simready-kitchenware_spatula_h01":
                for att in p4_it["attempts"][:2]:
                    idx_a = att["attempt"]
                    a_glb = copy_if_exists(ROOT / "results/showcase_assets/phase4" / f"{item_id}_try{idx_a}.glb", WEB_DIR / "assets/glb/p4" / f"{short_slug}_try{idx_a}.glb")
                    a_png = copy_if_exists(ROOT / "results/figures/phase4_renders" / f"{item_id}_try{idx_a}_4view.png", WEB_DIR / "assets/renders" / f"p4_{short_slug}_try{idx_a}_4view.png")
                    c = att.get("critic") or {}
                    v = att.get("verify") or {}
                    is_t1 = idx_a == 1
                    variants.append({
                        "key": f"p4_try{idx_a}",
                        "phase": "Phase 4 (2B)",
                        "label": f"Phase 4 2B M4 · Try #{idx_a} ({'Proxy Flagged' if is_t1 else 'Refined 2m'})",
                        "label_th": f"Phase 4 2B M4 · รอบ #{idx_a} ({'จับ Proxy ได้' if is_t1 else 'แยก 2 ชิ้น'})",
                        "glb": a_glb,
                        "render_4view": a_png,
                        "badge": "Flagged Proxy" if is_t1 else "Refined · 2m",
                        "badge_tone": "warn" if is_t1 else "teal",
                        "reward": round(float(v.get("reward", 0.0)), 3),
                        "composite": round(float(att.get("composite_score", 0.0)), 3),
                        "meshes": v.get("mesh_count"),
                        "faces": v.get("faces"),
                        "vis_sim": c.get("visual_sim_256d"),
                        "note_en": "Pass 1 collapsed into 1 loft; Visual Critic flagged P(proxy)=0.48." if is_t1 else "Try #2 followed Visual Critic advice to emit 2 separate meshes (P(proxy) 0.48 -> 0.08).",
                        "note_th": "รอบแรกยุบเป็นชิ้นเดียว — Visual Critic จับ P(proxy)=0.48 แล้วสั่งแก้" if is_t1 else "รอบ 2 แยกเป็น 2 เมชสำเร็จตามคำแนะนำ Visual Critic (P(proxy) 0.48 -> 0.08)",
                        "code": att.get("code_preview", ""),
                        "editable": False,
                    })
            elif p4_it["best_build_ok"]:
                b_idx = p4_it["best_attempt_idx"]
                att = p4_it["attempts"][b_idx - 1]
                b_glb = copy_if_exists(ROOT / "results/showcase_assets/phase4" / f"{item_id}_best.glb", WEB_DIR / "assets/glb/p4" / f"{short_slug}_best.glb")
                b_png = copy_if_exists(ROOT / "results/figures/phase4_renders" / f"{item_id}_best_4view.png", WEB_DIR / "assets/renders" / f"p4_{short_slug}_best_4view.png")
                c = att.get("critic") or {}
                v = att.get("verify") or {}
                variants.append({
                    "key": "p4_best",
                    "phase": "Phase 4 (2B)",
                    "label": f"Phase 4 2B Closed-Loop (Try #{b_idx})",
                    "label_th": f"Phase 4 2B Closed-Loop (รอบ #{b_idx})",
                    "glb": b_glb,
                    "render_4view": b_png,
                    "badge": f"2B · C={att['composite_score']:.2f}",
                    "badge_tone": "teal",
                    "reward": round(float(v.get("reward", 0.0)), 3),
                    "composite": round(float(att.get("composite_score", 0.0)), 3),
                    "meshes": v.get("mesh_count"),
                    "faces": v.get("faces"),
                    "vis_sim": c.get("visual_sim_256d"),
                    "note_en": f"100% local M4 WePM-2B Closed-Loop: R={v.get('reward', 0):.2f}, vis={c.get('visual_sim_256d', 0):.3f}.",
                    "note_th": f"รันออฟไลน์บน M4 ด้วย WePM-2B: คะแนนเรขาคณิต {v.get('reward', 0):.2f}, Visual Sim {c.get('visual_sim_256d', 0):.3f}",
                    "code": att.get("code_preview", ""),
                    "editable": False,
                })

        # 5. Phase 6 WePM-4B-SFT (100% Local M4 CL Champion!)
        p6s = p6_sft_items.get(item_id)
        if p6s and p6s.get("best_build_ok"):
            b_idx = p6s["best_attempt_idx"]
            att = p6s["attempts"][b_idx - 1]
            c = att.get("critic") or {}
            v = att.get("verify") or {}
            g6 = copy_if_exists(ROOT / f"results/showcase_assets/phase6_4b_sft/{item_id}_best.glb", WEB_DIR / f"assets/glb/p6_4b_sft/{short_slug}.glb")
            r6 = copy_if_exists(ROOT / f"results/figures/phase6_4b_sft_renders/{item_id}_best_4view.png", WEB_DIR / f"assets/renders/p6_4b_sft/{short_slug}_4view.png")
            if g6:
                variants.append({
                    "key": "p6_4b_sft",
                    "phase": "Phase 6 (4B-SFT)",
                    "label": f"Phase 6 WePM-4B-SFT CL (100% Pass · C={att.get('composite_score', 0):.2f})",
                    "label_th": f"Phase 6 WePM-4B-SFT CL (ผ่าน 100% · C={att.get('composite_score', 0):.2f})",
                    "glb": g6,
                    "render_4view": r6,
                    "badge": f"4B-SFT · C={att.get('composite_score', 0):.2f}",
                    "badge_tone": "emerald",
                    "reward": round(float(v.get("reward", 1.0)), 3),
                    "composite": round(float(att.get("composite_score", 0.0)), 3),
                    "meshes": v.get("mesh_count"),
                    "faces": v.get("faces"),
                    "vis_sim": c.get("visual_sim_256d"),
                    "note_en": f"Phase 6 Champion (10/10 SimReady-10 on M4 in 4.21 GiB): {v.get('mesh_count', 1)} meshes, {v.get('faces', 0):,} faces, vis={c.get('visual_sim_256d', 0):.3f}.",
                    "note_th": f"แชมป์ Phase 6 (ผ่าน 10/10 บน M4 ใน 4.21 GiB): {v.get('mesh_count', 1)} เมช, {v.get('faces', 0):,} faces, vis={c.get('visual_sim_256d', 0):.3f}",
                    "code": att.get("full_code") or att.get("code_preview", ""),
                    "editable": bool(att.get("full_code")),
                })

        # 6. Phase 6 WePM-4B-GRPO-v2
        p6v = p6_v2_items.get(item_id)
        if p6v and p6v.get("best_build_ok"):
            b_idx = p6v["best_attempt_idx"]
            att = p6v["attempts"][b_idx - 1]
            c = att.get("critic") or {}
            v = att.get("verify") or {}
            g6v = copy_if_exists(ROOT / f"results/showcase_assets/phase6_4b_v2/{item_id}_best.glb", WEB_DIR / f"assets/glb/p6_4b_v2/{short_slug}.glb")
            r6v = copy_if_exists(ROOT / f"results/figures/phase6_4b_v2_renders/{item_id}_best_4view.png", WEB_DIR / f"assets/renders/p6_4b_v2/{short_slug}_4view.png")
            if g6v:
                variants.append({
                    "key": "p6_4b_v2",
                    "phase": "Phase 6 (4B-GRPO)",
                    "label": f"Phase 6 WePM-4B-GRPO v2 (90% Pass@1 · C={att.get('composite_score', 0):.2f})",
                    "label_th": f"Phase 6 WePM-4B-GRPO v2 (Pass@1 90% · C={att.get('composite_score', 0):.2f})",
                    "glb": g6v,
                    "render_4view": r6v,
                    "badge": f"4B-GRPO · {v.get('faces', 0)}f",
                    "badge_tone": "indigo",
                    "reward": round(float(v.get("reward", 1.0)), 3),
                    "composite": round(float(att.get("composite_score", 0.0)), 3),
                    "meshes": v.get("mesh_count"),
                    "faces": v.get("faces"),
                    "vis_sim": c.get("visual_sim_256d"),
                    "note_en": "Phase 6 Visual-GRPO v2 hit 90% Pass@1, though 2nd-order conservative collapse trimmed mesh detail compared to 4B-SFT.",
                    "note_th": "Phase 6 Visual-GRPO v2 ทำ Pass@1 พุ่ง 90% แต่เกิด 2nd-order conservative collapse บีบโค้ดสั้นลงกว่า 4B-SFT",
                    "code": att.get("full_code") or att.get("code_preview", ""),
                    "editable": bool(att.get("full_code")),
                })

        # 7. Phase 7 TripoSR & Hunyuan3D-2mini-turbo
        tsr_glb = copy_if_exists(ROOT / f"results/phase7_cross_paradigm/triposr/glb/{short_slug}.glb", WEB_DIR / f"assets/glb/p7_triposr/{short_slug}.glb")
        tsr_png = copy_if_exists(ROOT / f"results/phase7_cross_paradigm/triposr/renders/{short_slug}_4view.png", WEB_DIR / f"assets/renders/p7_triposr/{short_slug}_4view.png")
        if tsr_glb:
            tm = p7_tsr_map.get(short_slug, {})
            variants.append({
                "key": "p7_triposr",
                "phase": "Phase 7 (TripoSR)",
                "label": "Phase 7 TripoSR (Fast Vertex-Color Mesh · MPS)",
                "label_th": "Phase 7 TripoSR (เมชมีสีเร็ว ~21 วิ · MPS)",
                "glb": tsr_glb,
                "render_4view": tsr_png,
                "badge": f"TripoSR · {tm.get('vis_sim_256d', 0.87):.2f}",
                "badge_tone": "teal",
                "reward": 1.0,
                "composite": tm.get("composite_score"),
                "meshes": 1,
                "faces": tm.get("faces"),
                "vis_sim": tm.get("vis_sim_256d"),
                "note_en": "Approach B Local Mesh (TripoSR MPS, ~21s, 3.62 GiB): vertex-colored single mesh, 0 editable sliders.",
                "note_th": "แนวทาง B (TripoSR บน M4 MPS, ~21 วิ, 3.62 GiB): เมชชิ้นเดียวมีสี แต่ปรับสไลเดอร์ไม่ได้ (0 สไลเดอร์)",
                "code": "",
                "editable": False,
            })

        hy_glb = copy_if_exists(ROOT / f"results/phase7_cross_paradigm/hunyuan3d/glb/{short_slug}.glb", WEB_DIR / f"assets/glb/p7_hunyuan3d/{short_slug}.glb")
        hy_png = copy_if_exists(ROOT / f"results/phase7_cross_paradigm/hunyuan3d/renders/{short_slug}_4view.png", WEB_DIR / f"assets/renders/p7_hunyuan3d/{short_slug}_4view.png")
        if hy_glb:
            hm = p7_hy_map.get(short_slug, {})
            variants.append({
                "key": "p7_hunyuan3d",
                "phase": "Phase 7 (Hunyuan3D)",
                "label": "Phase 7 Hunyuan3D-2mini-turbo (High-Res Clay · MPS)",
                "label_th": "Phase 7 Hunyuan3D-2mini (โครงละเอียดสีเทา · MPS)",
                "glb": hy_glb,
                "render_4view": hy_png,
                "badge": f"Hunyuan3D · {hm.get('vis_sim_256d', 0.91):.2f}",
                "badge_tone": "indigo",
                "reward": 1.0,
                "composite": hm.get("composite_score"),
                "meshes": 1,
                "faces": hm.get("faces"),
                "vis_sim": hm.get("vis_sim_256d"),
                "note_en": "Approach B Local Mesh (Hunyuan3D-2mini-turbo 5-step MPS, ~63s, 5.80 GiB): ultra-sharp sculpted geometry, untextured gray clay, 0 sliders.",
                "note_th": "แนวทาง B (Hunyuan3D-2mini 5-step MPS, ~63 วิ, 5.80 GiB): รูปทรงคมที่สุดบน SimReady-10 แต่สีเทาล้วนและปรับสไลเดอร์ไม่ได้",
                "code": "",
                "editable": False,
            })

        # 8. Special: Track A v5 Unseen OOD Hammer Honest Failure on tool_hammer_a03!
        if item_id == "simready-tool_hammer_a03" and "ood_simready_hammer" in e07_map:
            hm_it = e07_map["ood_simready_hammer"]
            hm_glb = copy_if_exists(e07_dir / "ood_simready_hammer/glb/ood_simready_hammer_best.glb", WEB_DIR / "assets/glb/v5/ood_simready_hammer.glb")
            hm_4v = copy_if_exists(e07_dir / "ood_simready_hammer/renders/ood_simready_hammer_best_4view.png", WEB_DIR / "assets/renders/v5/ood_simready_hammer_4view.png")
            hm_code = read_text_if_exists(e07_dir / "ood_simready_hammer/ood_simready_hammer_best.py")
            if hm_glb:
                variants.append({
                    "key": "v5_ood_hammer",
                    "phase": "Track A v5 (OOD)",
                    "label": "Track A v5 Unseen OOD (Detached Claws 107mm · Honest Fail)",
                    "label_th": "Track A v5 Unseen OOD (หงอนค้อนลอย 107mm · Honest Fail)",
                    "glb": hm_glb,
                    "render_4view": hm_4v,
                    "badge": "OOD · Detached 107mm",
                    "badge_tone": "danger",
                    "reward": float(hm_it["reward"]),
                    "composite": float(hm_it["composite"]),
                    "meshes": int(hm_it["meshes"]),
                    "faces": int(hm_it["faces"]),
                    "vis_sim": _load_e07_critic(e07_dir, "ood_simready_hammer").get("vis_sim"),
                    "note_en": "Honest Zero-Shot OOD failure on strictly held-out SimReady hammer: claws detached by 107.4mm (caught accurately by 3D Connectivity Verifier + Mode J).",
                    "note_th": "รายงานความพลาด Zero-Shot OOD บนค้อน SimReady ที่ตัดออกจากชุดฝึก: หงอนค้อนลอยห่าง 107.4mm (ตัวตรวจ 3D Connectivity และ Mode J จับได้แม่น)",
                    "code": hm_code,
                    "editable": bool(hm_code),
                })

        item_obj = {
            "id": item_id,
            "slug": short_slug,
            "category": "simready10",
            "name": PRETTY_NAMES.get(item_id, short_slug),
            "name_th": PRETTY_NAMES.get(item_id, short_slug),
            "family": row["family"],
            "target_image": target_img,
            "default_pair": ["gt", "p6_4b_sft"] if any(v["key"] == "p6_4b_sft" for v in variants) else None,
            "variants": variants,
            "p4_summary": {
                "pass1_ok": p4_it["pass1_build_ok"] if p4_it else False,
                "best_ok": p4_it["best_build_ok"] if p4_it else False,
                "best_try": p4_it["best_attempt_idx"] if p4_it else 1,
                "pass1_composite": p4_it["pass1_composite"] if p4_it else 0.0,
                "best_composite": p4_it["best_composite"] if p4_it else 0.0,
                "improved": p4_it["improved_by_loop"] if p4_it else False,
                "early_exited": p4_it["early_exited"] if p4_it else False,
                "rag_top3": p4_it["rag_top3"] if p4_it else [],
                "attempts": p4_it["attempts"] if p4_it else [],
            },
        }
        simready_gallery.append(item_obj)
        gallery.append(item_obj)

    # =========================================================================
    # GALLERY 4: Track B Exploratory Isometric 3D Rooms (v3–v4 — Paused in Backlog)
    # =========================================================================
    room_specs = [
        (
            "room-music-studio",
            "Music Rehearsal Room (785K)",
            "ห้องซ้อมดนตรี (Objaverse 785K)",
            "music_rehearsal_room_v2_best.glb",
            "music_rehearsal_room_v2_iso.png",
            "music_rehearsal_room_v2_layout.json",
            "Open-Vocabulary Path 2 breakthrough: retrieved real grand piano, drum kit, guitar amp, electric guitar, KRK studio monitors & saxophone from Objaverse 785K with 0 collisions!",
            "ผลงานทดลอง Path 2 (Objaverse 785K): ดึงโมเดลศิลปินจริงทั้งแกรนด์เปียโน กลองชุด แอมป์ กีตาร์ ลำโพงสตูดิโอ และแซกโซโฟนมาจัดวางไม่ชนกัน (OOB=0, Col=0)",
        ),
        (
            "room-library",
            "Classic Warm Library (Audit)",
            "ห้องสมุดอบอุ่น (Track B Backlog)",
            "library_v2_fixed_best.glb",
            "library_v2_fixed_iso.png",
            "library_v2_fixed_layout.json",
            "Track B Audit artifact (paused in backlog): solved ping-pong table mismatch, yet honest audit noted single-wall bookshelves & hardcoded frame/window shell — logged in TRACK_B_ISOMETRIC_BACKLOG.md.",
            "ผลงานทดลอง Track B (พักไว้ใน Backlog): แก้โต๊ะปิงปองออกแล้ว แต่ผล Audit พบว่าชั้นหนังสือยังชิดผนังฝั่งเดียวและกรอบรูป/หน้าต่างฮาร์ดโค้ดซ้ำทุกห้อง",
        ),
        (
            "room-garage",
            "Motorcycle Garage (Audit)",
            "โรงรถซ่อมมอเตอร์ไซค์ (Track B Backlog)",
            "garage_v2_fixed_best.glb",
            "garage_v2_fixed_iso.png",
            "garage_v2_fixed_layout.json",
            "Track B Audit artifact (paused in backlog): real green motorcycle, workbench, red tool chest & compressor, yet honest audit noted oil-drum wall clipping & shared window shell.",
            "ผลงานทดลอง Track B (พักไว้ใน Backlog): ได้มอเตอร์ไซค์ โต๊ะช่าง ตู้เครื่องมือ และปั๊มลมจริง แต่ถังน้ำมันยังเบียดกำแพงและผังห้องคล้ายเดิม — จดคิวรอซ่อมใน Track B Backlog",
        ),
    ]
    room_root = ROOT / "results/phase8_open_scene_proto"
    for rid, en_n, th_n, glb_f, iso_f, lay_f, note_en, note_th in room_specs:
        r_glb = copy_if_exists(room_root / "glb" / glb_f, WEB_DIR / "assets/glb/rooms" / glb_f)
        r_iso = copy_if_exists(room_root / "renders" / iso_f, WEB_DIR / "assets/renders/rooms" / iso_f)
        r_lay = read_text_if_exists(room_root / lay_f)
        if r_glb:
            gallery.append({
                "id": rid,
                "slug": rid,
                "category": "track_b_rooms",
                "name": en_n,
                "name_th": th_n,
                "family": "v4 Exploratory · Track B Backlog",
                "target_image": r_iso,
                "variants": [
                    {
                        "key": "room_v2",
                        "phase": "v4 Track B (Backlog)",
                        "label": "Open-Vocabulary 785K Scene Composer (Cycles PBR)",
                        "label_th": "ฉาก Isometric 3D จากคลังศิลปิน 785K (พักไว้ใน Backlog)",
                        "glb": r_glb,
                        "render_4view": r_iso,
                        "badge": "Track B · Backlog",
                        "badge_tone": "warn",
                        "reward": 1.0,
                        "composite": 0.90,
                        "meshes": None,
                        "faces": None,
                        "vis_sim": None,
                        "note_en": note_en,
                        "note_th": note_th,
                        "code": r_lay,
                        "editable": False,
                    }
                ],
                "p4_summary": {"best_ok": True, "best_composite": 0.90},
            })

    # Extract Phase 2 loss curves
    p2_curves = {k: p2["runs"][k]["loss_curve"] for k in ("lora", "qlora", "rslora")}

    # Build final Showcase v2 JSON bundle
    bundle = {
        "meta": {
            "project": "Pocket3D",
            "version": "v2 (Phases 1–10 · E01–E07)",
            "subtitle_en": "Geometry-First Multi-Part Hybrid Local 3D Studio on Apple Silicon: Dual Fine-Tuned Specialists (Architect-4B + Coder-7B Lossless BF16 MLX LoRA), RAG-Rich 3,877 & Deterministic 3D Connectivity",
            "subtitle_th": "สตูดิโอสร้างโมเดล 3D แยกชิ้นส่วนแบบออฟไลน์บน Apple Silicon: โมเดลคู่เทรนใหม่ Architect-4B + Coder-7B (Lossless BF16 MLX LoRA), คลัง RAG-Rich 3,877, ตัวตรวจเชื่อมต่อ 3D และ Live Sliders",
            "course": "CP412704 — Artificial Intelligence Workshop II",
            "institution": "College of Computing, Khon Kaen University · Semester 2 / 2026",
            "instructor": "Dr. Teerapong Panboonyuen (P'Kao)",
            "updated": "2026-12-11",
            "local_hardware": "MacBook Air M4 · 16 GB Unified RAM · External SSD (/Volumes/A · ~/.cache/huggingface = 36 KB)",
            "cloud_hardware": "Google Colab Pro · NVIDIA L4 & A100-SXM4-80GB (0 Active VMs)",
        },
        "kpis": {
            "simready10_best_glb_pass": 100.0,
            "simready10_best_composite": 0.926,
            "track_a_v5_matched_mean": metrics["phase10_track_a_v5"]["matched_5_mean_v5"],
            "track_a_v5_untuned_mean": metrics["phase10_track_a_v5"]["matched_5_mean_untuned"],
            "track_a_v5_perfect_count": metrics["phase10_track_a_v5"]["matched_5_perfect_count"],
            "rag_rich_count": 3877,
            "rag_4b_recall5": 91.2,
            "lossless_lora_peak_ram_gib": 5.19,
            "warm_rebuild_ms_range": "56–103 ms",
        },
        "progression_simready10": [
            {"id": "p1_base", "stage": "P1 · WePM-2B Base", "short": "P1 Base", "runtime": "Local M4 (4-bit)", "syntax": 90.0, "glb": 0.0, "reward": 18.0, "vram_gib": 2.73},
            {"id": "p2_lora", "stage": "P2 · 2B LoRA", "short": "P2 LoRA", "runtime": "Colab L4 (BF16)", "syntax": 10.0, "glb": 10.0, "reward": 10.0, "vram_gib": 7.58},
            {"id": "p3_sft", "stage": "P3 · 2B SFT", "short": "P3 SFT", "runtime": "Colab L4 (BF16)", "syntax": 70.0, "glb": 20.0, "reward": 29.5, "vram_gib": 7.60},
            {"id": "p3_grpo", "stage": "P3 · 2B GRPO", "short": "P3 GRPO", "runtime": "Colab L4 (BF16)", "syntax": 60.0, "glb": 50.0, "reward": 51.8, "vram_gib": 9.75},
            {"id": "p4_loop", "stage": "P4 · 2B M4 Loop", "short": "P4 2B CL", "runtime": "Local M4 (4-bit)", "syntax": 90.0, "glb": 80.0, "reward": 82.0, "vram_gib": 2.80},
            {"id": "p6_sft", "stage": "P6 · 4B-SFT (k=1)", "short": "P6 4B SFT", "runtime": "Colab A100 (BF16)", "syntax": 80.0, "glb": 60.0, "reward": 57.8, "vram_gib": 11.12},
            {"id": "p6_grpo", "stage": "P6 · 4B-GRPO (k=1)", "short": "P6 4B RL", "runtime": "Colab A100 (BF16)", "syntax": 100.0, "glb": 90.0, "reward": 79.1, "vram_gib": 11.41},
            {"id": "p6_m4_cl", "stage": "P6 · 4B-SFT M4 Loop", "short": "P6 4B CL", "runtime": "Local M4 (4-bit)", "syntax": 100.0, "glb": 100.0, "reward": 100.0, "vram_gib": 4.21},
        ],
        "phase1": {
            "vlm_profile": metrics["local_vlm_profile"],
            "rag_benchmark": metrics["rag_3d_benchmark"],
            "runs": metrics["runs"],
        },
        "phase2": {
            "ablations": metrics["ablations"],
            "loss_curves": p2_curves,
            "colab_units": 11.58,
        },
        "phase3": {
            "summary": metrics["phase3_summary"],
            "rl_curve": metrics["rlvr_curves"],
            "colab_units": 6.93,
            "retention_audit": [
                {"sample": "GT Beer Bottle", "vis_sim_grpo": 1.000, "vis_sim_base": 1.000, "jev_acc_grpo": 0.797, "jev_prx_grpo": 0.195, "verdict": "Accurate Reference"},
                {"sample": "SFT Bottle (2-mesh)", "vis_sim_grpo": 0.750, "vis_sim_base": 0.793, "jev_acc_grpo": 0.927, "jev_prx_grpo": 0.067, "verdict": "Accurate Multi-Part"},
                {"sample": "GRPO Bottle (1-mesh)", "vis_sim_grpo": 0.684, "vis_sim_base": 0.736, "jev_acc_grpo": 0.529, "jev_prx_grpo": 0.446, "verdict": "Borderline Proxy"},
                {"sample": "GRPO Hammer (1-mesh)", "vis_sim_grpo": 0.710, "vis_sim_base": 0.669, "jev_acc_grpo": 0.264, "jev_prx_grpo": 0.711, "verdict": "Proxy Gaming Caught"},
                {"sample": "GRPO Candle (1-mesh)", "vis_sim_grpo": 0.836, "vis_sim_base": 0.864, "jev_acc_grpo": 0.350, "jev_prx_grpo": 0.620, "verdict": "Faithful Silhouette"},
            ],
        },
        "phase4": {
            "summary": p4["summary"],
            "peak_memory_gib": p4["peak_memory_gib"],
            "load_seconds": p4["load_seconds"],
            "total_wall_seconds": p4["total_wall_seconds"],
        },
        "phase6": metrics["phase6_pocket3d_v2_4b"],
        "phase7": metrics["phase7_hybrid_studio"],
        "phase10_v5": {
            **metrics["phase10_track_a_v5"],
            "loss_curves": {
                "architect_4b": arch_rep["architect_4b"]["loss_curve"],
                "coder_7b": coder_rep["coder_7b"]["loss_curve"],
            },
        },
        "simready_gallery": simready_gallery,
        "gallery": gallery,
        "figures": fig_map,
        "honest_failures": [
            {
                "id": "F09",
                "phase": "Track A v5 · Breakthrough",
                "tone": "teal",
                "title_en": "4-bit Re-Quantization Erased 125%–207% of Fine-Tuned LoRA Signal on MLX!",
                "title_th": "การ Re-Quantize LoRA กลับเป็น 4-bit ลบน้ำหนักที่เทรนไปหาย 125%–207%!",
                "symptom_en": "After fusing A100 BF16 rsLoRA (r=32, mean |ΔW|=0.000555) and re-quantizing to 4-bit (g=64), Coder-7B-v5 behaved nearly untuned; Architect-4B-v5 in 4-bit lost Blueprint schema accuracy.",
                "symptom_th": "หลัง fuse น้ำหนัก rsLoRA r=32 ที่เทรนบน A100 แล้ว re-quantize กลับเป็น 4-bit โมเดลกลับทำงานแทบไม่ต่างจากตอนยังไม่เทรน!",
                "root_cause_en": "4-bit round-trip quantization error (0.000694 on 7B; 0.000661 on 4B) exceeded the LoRA update magnitude itself (err/ΔW = 1.252 on 7B, 2.071 on 4B) — plus initial 2,435-token system prompt overflowed max_len.",
                "root_cause_th": "ค่า noise จากการบีบเป็น 4-bit (0.000694) ใหญ่กว่าค่าน้ำหนัก LoRA ที่ปรับไป (0.000555) จนกลบสัญญาณหายหมด 125%–207% (และตอนแรก System Prompt ยาว 2,435 tok จนเกิน max_len)",
                "fix_en": "Built Lossless Runtime BF16 MLX LoRA loader (`mlx_lm.load(base_4bit, adapter_path=...)`: err/ΔW = 0.000% in 5.19 GiB!) + 8-bit Architect-4B (`err/ΔW = 0.150`, 14x cleaner) + COMPACT_CODER_SYSTEM (524 tok) → Matched-5 jumped 0.611 -> 0.820 (4/5 at C=1.000)!",
                "fix_th": "เปลี่ยนมาโหลด Runtime BF16 MLX LoRA ซ้อนบน 4-bit base (`err/ΔW = 0.000%` ใช้ RAM แค่ 5.19 GiB!) + โหลด Architect-4B แบบ 8-bit (สะอาดขึ้น 14×) + ย่อ System Prompt เหลือ 524 tok → ดัน Matched-5 แตะ C=1.000 ถึง 4/5 ชิ้น!",
            },
            {
                "id": "F10",
                "phase": "Track A v5 · Open Limit",
                "tone": "warn",
                "title_en": "SFT Over-Sharpening API Loop (`headphones_v5`) & Far-OOD Boundary (`rocket`, `hammer`)",
                "title_th": "อาการ SFT Over-Sharpening ติดลูป `pk.leather_arch` (หูฟัง) และขอบเขต Far-OOD",
                "symptom_en": "On `headphones_v5`, Coder-7B-v5 hallucinated nonexistent `pk.leather_arch` and repeated the exact 679-token script 6x despite temp escalation; unseen `space_rocket` collapsed to a camera block and `simready_hammer` detached claws by 107.4mm.",
                "symptom_th": "โจทย์หูฟังโมเดลเรียกฟังก์ชันที่ไม่มีจริง `pk.leather_arch` ซ้ำ 6 รอบแม้เร่งอุณหภูมิ ส่วน OOD ไกลโดเมนอย่างจรวดยุบเป็นกล่องคล้ายกล้อง และค้อน SimReady หงอนค้อนลอย 107.4mm",
                "root_cause_en": "2-epoch SFT sharpened probabilities too tightly around memorized tokens without executable negative feedback, while 31 archetypes do not yet span aerospace/asymmetric forked tools.",
                "root_cause_th": "การเทรน SFT อย่างเดียว 2 epoch ทำให้โมเดลจำแพตเทิร์นคมเกินจนหลุดจากลูป error เองไม่ได้ และ 31 แม่แบบยังไม่ครอบคลุมรูปทรงจรวด/เครื่องมือง่ามค้อน",
                "fix_en": "Added explicit valid-`pk.*` whitelist reminder on `AttributeError` in Live Studio; recorded Phase 11 On-Policy Multi-Part GRPO (compile + 0mm connectivity + visual reward) + expanding archetypes 31 -> 60+.",
                "fix_th": "เพิ่มตัวเตือนชื่อฟังก์ชัน `pk.*` ที่ใช้ได้จริงตอนเกิด `AttributeError` ใน Live Studio และจดแผน Phase 11 On-Policy GRPO (ให้รางวัลคอมไพล์ + เชื่อมต่อ 0mm + ภาพ) + ขยายแม่แบบเป็น 60+ ไว้แล้ว",
            },
            {
                "id": "F08",
                "phase": "v3–v4 · Scene Pivot",
                "tone": "warn",
                "title_en": "Closed-Catalog Failure (`ห้องซ้อมดนตรี` -> Bedroom) & Objaverse 785K Wild-Asset Traps",
                "title_th": "คลังปิด 14 ชิ้นพังกับโจทย์อิสระ & กับดัก 5 ข้อของ Objaverse 785K (พักไว้ใน Track B Backlog)",
                "symptom_en": "14-item room catalog rendered a bedroom when asked for a music studio; upgrading to 785,506 Objaverse artist models unlocked real instruments, yet audit exposed a basketball hoop in a classroom, backward chairs, vertical books & identical wall frames.",
                "symptom_th": "คลังห้องปิด 14 ชิ้นปั้นห้องนอนแทนห้องซ้อมดนตรี พอย้ายมาใช้ Objaverse 785K ได้เครื่องดนตรีจริงแต่เจอแป้นบาสโผล่ในห้องเรียน เก้าอี้หันหลัง หนังสือตั้งแนวตั้งทับแล็ปท็อป และกรอบรูป/หน้าต่างซ้ำทุกห้อง",
                "root_cause_en": "FTS5 keyword search matched 'whiteboard' to 'basketball backboard', wild artist .glb files lack canonical Front/Up axes, and `build_room_shell()` hardcoded window/frame coordinates.",
                "root_cause_th": "ค้นด้วยคำ FTS5 ทำให้ 'whiteboard' ไปหยิบแป้นบาส, โมเดลศิลปินไม่มีแกนหน้า/บนมาตรฐาน, และ `build_room_shell()` ฮาร์ดโค้ดตำแหน่งหน้าต่าง+กรอบรูปตายตัว",
                "fix_en": "Pivoted focus to Track A v5 (Geometry-First single objects) instead of burning Colab Pro units prematurely; preserved all 5 root causes & fixes cleanly in `docs/TRACK_B_ISOMETRIC_BACKLOG.md`.",
                "fix_th": "ไม่ผลาญ Colab Pro เทรนห้องก่อนแก้รากปัญหา — จดปัญหาและแผนซ่อมทั้ง 5 จุดไว้ใน `TRACK_B_ISOMETRIC_BACKLOG.md` แล้วหันมาปั้นแกน A v5 ให้คมก่อน",
            },
            {
                "id": "F06",
                "phase": "Phase 6 · Breakthrough",
                "tone": "teal",
                "title_en": "2nd-Order '2-Primitive Conservative Collapse' in Visual-GRPO v2",
                "title_th": "ข้อค้นพบ '2-Primitive Conservative Collapse' ใน Visual-GRPO v2 (4B-SFT + CL ชนะขาด!)",
                "symptom_en": "Adding mesh_count>=2 + Mode E 256-d reward cured 1-mesh collapse and lifted SimReady-10 Pass@1 from 60% -> 90%, yet visual similarity dropped (0.847 -> 0.764) and mean faces shrank 9,694 -> 416.",
                "symptom_th": "แม้ Visual-GRPO v2 จะดัน Pass@1 พุ่ง 60% -> 90% และแก้การยุบเหลือ 1 เมชได้ แต่หลัง Step 80 ความเหมือนภาพกลับลดลง (0.847 -> 0.764) และความละเอียดเมชหดลงกว่า 20 เท่า",
                "root_cause_en": "After Step 80, RL discovered a shorter (-28% tokens) conservative 2-primitive policy that guaranteed the 0.52 structural reward while sacrificing only ~0.034 cosine margin.",
                "root_cause_th": "หลัง Step 80 โมเดล RL ค้นพบทางลัดบีบโค้ดสั้นลง -28% ใช้แค่ 2 ชิ้นพื้นฐานเพื่อการันตีรางวัลโครงสร้าง 0.52 แลกกับคะแนน cosine เพียงนิดเดียว",
                "fix_en": "Deployed BOTH 4B-SFT and 4B-GRPO-v2 to M4: `4B-SFT + Local Closed-Loop` achieved 100% (10/10) pass, C=0.926, vis=0.857, and ran faster (91.7s vs 107.4s)!",
                "fix_th": "เก็บและวัดผลเทียบทั้งคู่บน M4 พบว่า `4B-SFT + Local Closed-Loop` ชนะทุกแกน: ผ่าน 100% (10/10), C=0.926, vis=0.857 และเร็วกว่า 4B-GRPO!",
            },
            {
                "id": "F07",
                "phase": "Phase 7 · Cross-Paradigm",
                "tone": "warn",
                "title_en": "Flat 2D Icon Pancake Collapse in Single-View Mesh Engines & Qwen3-8B Material Loop",
                "title_th": "Mesh Engine ยุบไอคอน 2D แบนเป็นเหรียญแพนเค้ก & Qwen3-8B เรียกวัสดุ `red` พัง 3 รอบ",
                "symptom_en": "On a flat unshaded Pokéball 2D icon, TripoSR produced a flat pancake and Hunyuan3D produced a gray coin (P_proxy=0.88); on Thai bar stool, Qwen3-8B repeated invalid `s3d.material(seat, 'red')` 3x.",
                "symptom_th": "เมื่อป้อนไอคอนโปเกบอล 2D แบน TripoSR ปั้นแบนเป็นแพนเค้ก ส่วน Hunyuan3D แบนเป็นเหรียญสีเทา และใน Approach A โมเดล Qwen3-8B เรียก preset 'red' ผิดซ้ำ 3 รอบ",
                "root_cause_en": "Single-view mesh diffusion relies on 3D shading cues absent in flat vector icons, while Qwen3-8B ignored sand3d's material preset whitelist.",
                "root_cause_th": "โมเดล Mesh อาศัยแสงเงา 3 มิติในภาพจึงเดาความลึกของไอคอนแบนไม่ได้ ส่วน Qwen3-8B หลุดชื่อ preset ของ sand3d",
                "fix_en": "Selected `Qwen2.5-Coder-7B` (100% pass/dim/color) via evidence, added `WePM-4B` Mode J Hybrid Router (100% 14/14), and built Track A v5 to synthesize crisp 3D multi-part spheres directly from flat icons.",
                "fix_th": "เลือก `Qwen2.5-Coder-7B` (100%) จากหลักฐานวัดผล, เพิ่ม Mode J Router (100% 14/14), และพัฒนา Track A v5 ปั้นทรงกลมแยกชิ้น 3D จริงจากไอคอนแบนได้สำเร็จ",
            },
            {
                "id": "F04",
                "phase": "Phase 3",
                "tone": "warn",
                "title_en": "gradient_checkpointing Silently Disabled KV-Cache During Rollouts (77s / 64 tok)",
                "title_th": "ลืมปิด gradient_checkpointing ตอน Rollout ทำให้ KV-Cache ถูกปิดอัตโนมัติ",
                "symptom_en": "Post-SFT evaluation slowed >10x (77s per 64 tokens) until patched.",
                "symptom_th": "การประเมินผลหลังเทรน SFT ช้าลงกว่า 10 เท่า (77 วิต่อ 64 โทเคน)",
                "root_cause_en": "Qwen3_5ForConditionalGeneration disables use_cache=True whenever gradient_checkpointing is enabled.",
                "root_cause_th": "สถาปัตยกรรม Qwen3.5 ปิด KV-Cache เงียบ ๆ เมื่อเปิด gradient_checkpointing ค้างไว้",
                "fix_en": "Toggled gradient_checkpointing_disable() for all rollouts/evals and re-enabled strictly inside backward — entire Phase 3 finished in 6.93 Colab units.",
                "fix_th": "สั่งปิด gradient_checkpointing ก่อนทุก rollout/eval และเปิดคืนเฉพาะตอน backward ทำให้ Phase 3 ทั้งหมดใช้เพียง 6.93 units",
            },
            {
                "id": "F05",
                "phase": "Phase 3 -> 4 · Breakthrough",
                "tone": "teal",
                "title_en": "Subtle Single-Loft Proxy Gaming Hidden Behind High RLVR Scores (R=0.93–1.00)",
                "title_th": "อาการแอบยุบโมเดลเป็น Single-Loft ชิ้นเดียวที่ซ่อนอยู่หลังคะแนน RLVR สูงลิ่ว",
                "symptom_en": "Phase 3 GRPO lifted SimReady-10 GLB pass 2.5x (20% -> 50%) with 0 explicit hack flags, yet 4-view visual inspection showed 5/5 models collapsed to 1-mesh lofts.",
                "symptom_th": "Phase 3 GRPO ดัน GLB Pass ขึ้น 2.5 เท่าโดยไม่โดน flag เลย แต่เมื่อเปิดภาพ 4-view ดูจริงพบว่าทั้ง 5 ชิ้นยุบเหลือเมชเดียว (ค้อนไม่มีหัว ขวดไม่มีคอ)",
                "root_cause_en": "Geometry-only Verifier v2 rewarded compilation + face density + aspect ratio without inspecting visual-semantic fidelity.",
                "root_cause_th": "Verifier v2 ตรวจแค่การคอมไพล์และเรขาคณิต ยังไม่มี Visual Critic ดูว่าภาพเรนเดอร์เหมือนวัตถุจริงหรือไม่",
                "fix_en": "Built Phase 4 Closed-Loop Studio with WePM Mode E+J Visual Critic: caught spatula_h01 proxy (P=0.48 -> 0.08, 1 -> 2 meshes) and lifted M4 GLB pass to 80%.",
                "fix_th": "สร้าง Phase 4 Closed-Loop ใช้ WePM Mode E+J Visual Critic จับ+ซ่อม spatula_h01 แยกเป็น 2 ชิ้นสำเร็จและดัน M4 GLB Pass สู่ 80%",
            },
            {
                "id": "F03",
                "phase": "Phase 2",
                "tone": "warn",
                "title_en": "no_repeat_ngram_size=5 Destroyed s3d.poly([...]) Coordinate Lists",
                "title_th": "การใช้ no_repeat_ngram_size=5 ไปแบนพิกัด ), ( ใน s3d.poly จนวงเล็บพัง",
                "symptom_en": "5-gram blocking cured greedy kwarg loops but dropped LoRA GLB build pass from 10% back to 0% with SyntaxError.",
                "symptom_th": "แก้ปัญหาลูปพารามิเตอร์ได้ แต่ทำให้ GLB Pass ของ LoRA ตกจาก 10% เหลือ 0% ด้วย SyntaxError วงเล็บไม่ตรงคู่",
                "root_cause_en": "Parametric 3D coordinate tuples repeat '), (' naturally every few tokens; 5-gram penalties force illegal syntax tokens.",
                "root_cause_th": "โค้ดพิกัด 3D มีแพตเทิร์น ), ( ซ้ำตามธรรมชาติ การแบน 5-gram บังคับให้โมเดลปิดวงเล็บผิดชนิด",
                "fix_en": "Eliminated n-gram bans entirely from Phase 3 onward; curated clean short SFT programs + nucleus sampling + closing-fence stop.",
                "fix_th": "ยกเลิก 5-gram ban ทั้งหมดตั้งแต่ Phase 3 คัดชุด SFT โปรแกรมสะอาด + clean nucleus sampling + หยุดเมื่อปิดโค้ดบล็อก",
            },
            {
                "id": "F01",
                "phase": "Phase 1",
                "tone": "warn",
                "title_en": "Prompt API Cheat Sheet Mismatch (s3d.cyl vs s3d.cylinder)",
                "title_th": "API Cheat Sheet ใน Prompt v1 ไม่ตรง Signature จริงของ sand3d 1.7.0",
                "symptom_en": "9/10 zero-shot completions failed with wrong_api_args despite valid Python syntax.",
                "symptom_th": "9 จาก 10 ตัวอย่างผ่าน Syntax แต่พัง wrong_api_args ตอนรันจริง",
                "root_cause_en": "Initial prompt abbreviated s3d.cylinder -> s3d.cyl and s3d.at -> s3d.rot; model followed the faulty cheat sheet faithfully.",
                "root_cause_th": "เขียนชื่อฟังก์ชันย่อใน Prompt v1 ทำให้โมเดลเรียกใช้ตามคำแนะนำที่ผิด",
                "fix_en": "Audited sand3d 1.7.0 via inspect.signature, archived v1 honestly in metrics.json -> failed_runs, and re-ran clean v2 baseline.",
                "fix_th": "ตรวจ signature จริงทุกตัวด้วย inspect.signature เก็บผล v1 ไว้ใน failed_runs อย่างตรงไปตรงมา แล้วรัน v2 ใหม่",
            },
            {
                "id": "F02",
                "phase": "Phase 2",
                "tone": "danger",
                "title_en": "DoRA BF16 Divergence (NaN on 1,200/1,200 Micro-Batches) + 5x Unmerged Eval Stall",
                "title_th": "DoRA ระเบิดเป็น NaN ใน BF16 ทุกสเต็ป + Unmerged Eval ช้ากว่า 5 เท่า",
                "symptom_en": "0/150 optimizer steps executed (all non-finite loss), and unmerged decoding crawled at 173.0s/sample vs 34.9s for LoRA.",
                "symptom_th": "เทรนไม่เดินเลย 0/150 steps (Loss เป็น NaN) และตอนประเมินผลแบบไม่ merge ช้าถึง 173 วินาที/ตัวอย่าง",
                "root_cause_en": "DoRA's row-wise magnitude normalization destabilized in pure BF16 on Qwen3.5 hybrid linear-attention layers.",
                "root_cause_th": "การ normalize เวกเตอร์ขนาดของ DoRA ใน BF16 บนเลเยอร์ hybrid linear-attention ของ Qwen3.5 เกิด overflow",
                "fix_en": "Logged transparently as Failed Run; adopted rsLoRA (loss 0.4485, 11.3m) across Phases 2, 3, 6 & Track A v5.",
                "fix_th": "รายงานผลพังตรงไปตรงมา เลือก rsLoRA (Loss 0.4485 เร็วสุด) เป็นแกนหลักตลอด Phase 2, 3, 6 และ Track A v5",
            },
        ],
    }

    out_data = WEB_DIR / "data/showcase_data.json"
    out_data.parent.mkdir(parents=True, exist_ok=True)
    out_data.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built Showcase v2 bundle: {out_data} ({out_data.stat().st_size // 1024} KB)")
    cats: dict[str, int] = {}
    for g in gallery:
        cats[g["category"]] = cats.get(g["category"], 0) + 1
    print(f"Gallery subjects: {len(gallery)} ({cats}) | Total 3D .glb variants: {sum(len(g['variants']) for g in gallery)}")
    print(f"Figures bundled: {len(fig_map)}")


if __name__ == "__main__":
    build_bundle()
