"""Build offline-ready Pocket3D Phase 5 Showcase assets, Three.js vendor bundle, and showcase_data.json."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
WEB_DIR = ROOT / "web"
THREE_SRC = Path("/Users/macbook/Downloads/Blender/node_modules/three")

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
    shutil.copy2(src, dst)
    return str(dst.relative_to(WEB_DIR)).replace("\\", "/")


def vendor_three() -> None:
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
    print(f"Vendored {len(files)} Three.js ESM files -> {WEB_DIR / 'vendor/three'}")


def build_bundle() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    vendor_three()

    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "results/phase2_ablation_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((ROOT / "results/phase3_grpo_results.json").read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "results/phase4_closed_loop_results.json").read_text(encoding="utf-8"))

    val_rows = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in (ROOT / "data/sand3d_simready/validation.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    # Copy publication figures
    fig_map: dict[str, str] = {}
    for fig_path in sorted((ROOT / "results/figures").glob("*.png")):
        rel = copy_if_exists(fig_path, WEB_DIR / "assets/figures" / fig_path.name)
        if rel:
            fig_map[fig_path.stem] = rel

    # Index phase 3 details by id
    p3_sft_items = {x["id"]: x for x in p3["runs"]["sft_short_rslora"]["eval"]["details"]}
    p3_grpo_items = {x["id"]: x for x in p3["runs"]["grpo_rlvr"]["eval"]["details"]}
    p4_items = {x["item_id"]: x for x in p4["items"]}

    # Build curated 3D comparison gallery (ordered by storytelling impact!)
    ordered_ids = [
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

    gallery: list[dict[str, Any]] = []
    for item_id in ordered_ids:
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
                "jev_acc": None,
                "jev_proxy": None,
                "note_en": "Ground-truth parametric sand3d program compiled to reference .glb.",
                "note_th": "โค้ด sand3d ต้นฉบับคอมไพล์เป็นไฟล์ .glb อ้างอิง",
                "code": gt_code[:1200],
            })

        # 2. Phase 2 LoRA (spatula_h01)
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
                "label": "Phase 2 LoRA (Greedy)",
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
                "jev_acc": None,
                "jev_proxy": None,
                "note_en": "First fine-tuned VLM-to-GLB success (2 distinct meshes: blade + handle, R=0.995).",
                "note_th": "โมเดล .glb ชิ้นแรกที่ปั้นสำเร็จหลังจูน LoRA (แยก 2 ชิ้น: ใบพาย + ด้าม, R=0.995)",
                "code": "# Phase 2 LoRA (BF16, r=16, greedy) — compiled 2-mesh spatula (blade + handle, R=0.995)",
            })

        # 3. Phase 3 SFT Baseline
        p3_sft_glb_src = ROOT / "results/showcase_assets/phase3/sft_short_rslora" / f"{item_id}.glb"
        if p3_sft_glb_src.is_file():
            sft_glb = copy_if_exists(p3_sft_glb_src, WEB_DIR / "assets/glb/p3_sft" / f"{short_slug}.glb")
            sft_png = copy_if_exists(
                ROOT / "results/figures/phase3_renders" / f"sft_{item_id}_4view.png",
                WEB_DIR / "assets/renders" / f"p3_sft_{short_slug}_4view.png",
            )
            s_det = p3_sft_items.get(item_id, {})
            sv = s_det.get("verify", {})
            variants.append({
                "key": "p3_sft",
                "phase": "Phase 3 SFT",
                "label": "Phase 3 SFT Baseline",
                "label_th": "Phase 3 SFT (rsLoRA)",
                "glb": sft_glb,
                "render_4view": sft_png,
                "badge": f"SFT · {sv.get('mesh_count', 1)} mesh",
                "badge_tone": "indigo",
                "reward": round(float(sv.get("reward", 0.0)), 3),
                "composite": None,
                "meshes": sv.get("mesh_count"),
                "faces": sv.get("faces"),
                "vis_sim": 0.7501 if "beerBottle" in item_id else None,
                "jev_acc": 0.927 if "beerBottle" in item_id else None,
                "jev_proxy": 0.067 if "beerBottle" in item_id else None,
                "note_en": "Short-program rsLoRA SFT baseline with clean nucleus sampling (no 5-gram ban).",
                "note_th": "โมเดลฐาน SFT (rsLoRA เทรนโปรแกรมสั้น + clean sampling ไม่มี 5-gram ban)",
                "code": s_det.get("code_preview", ""),
            })

        # 4. Phase 3 GRPO-RLVR (Colab L4)
        p3_grpo_glb_src = ROOT / "results/showcase_assets/phase3/grpo_rlvr" / f"{item_id}.glb"
        if p3_grpo_glb_src.is_file():
            grpo_glb = copy_if_exists(p3_grpo_glb_src, WEB_DIR / "assets/glb/p3_grpo" / f"{short_slug}.glb")
            grpo_png = copy_if_exists(
                ROOT / "results/figures/phase3_renders" / f"grpo_{item_id}_4view.png",
                WEB_DIR / "assets/renders" / f"p3_grpo_{short_slug}_4view.png",
            )
            g_det = p3_grpo_items.get(item_id, {})
            gv = g_det.get("verify", {})
            is_proxy_case = item_id in (
                "simready-tool_hammer_a03",
                "simready-food_beverage_beerBottle_h01",
                "simready-kitchenware_spatula_h01",
            )
            variants.append({
                "key": "p3_grpo",
                "phase": "Phase 3 GRPO",
                "label": "Phase 3 GRPO-RLVR (L4)",
                "label_th": "Phase 3 GRPO-RLVR (Colab L4)",
                "glb": grpo_glb,
                "render_4view": grpo_png,
                "badge": "Proxy Gaming (1 mesh)" if is_proxy_case else "GRPO Pass",
                "badge_tone": "warn" if is_proxy_case else "teal",
                "reward": round(float(gv.get("reward", 0.0)), 3),
                "composite": None,
                "meshes": gv.get("mesh_count"),
                "faces": gv.get("faces"),
                "vis_sim": 0.6838 if "beerBottle" in item_id else (0.7098 if "hammer" in item_id else (0.8358 if "candle_h01" in item_id else None)),
                "jev_acc": 0.529 if "beerBottle" in item_id else (0.264 if "hammer" in item_id else None),
                "jev_proxy": 0.446 if "beerBottle" in item_id else (0.711 if "hammer" in item_id else None),
                "note_en": (
                    "Geometry-only RLVR achieved R>=0.93, but visual audit revealed single-loft proxy gaming (missing distinct parts)."
                    if is_proxy_case
                    else "On-policy GRPO-RLVR compiled cleanly with high silhouette fidelity."
                ),
                "note_th": (
                    "RLVR สายเรขาคณิตล้วนได้คะแนนสูง (R>=0.93) แต่ตรวจภาพจริงพบอาการยุบเป็น single-loft ชิ้นเดียว (Proxy Gaming)"
                    if is_proxy_case
                    else "GRPO-RLVR คอมไพล์ผ่านและได้รูปทรงใกล้เคียงต้นฉบับ"
                ),
                "code": g_det.get("code_preview", ""),
            })

        # 4b. Phase 3 Local M4 MLX Smoke Test (candle_h01)
        if item_id == "simready-decor_candle_h01":
            m4_glb = copy_if_exists(
                ROOT / "results/showcase_assets/phase3/local_m4_mlx_grpo_candle_h01.glb",
                WEB_DIR / "assets/glb/p3_local_m4/decor_candle_h01.glb",
            )
            m4_png = copy_if_exists(
                ROOT / "results/figures/phase3_renders/local_m4_mlx_grpo_candle_h01_4view.png",
                WEB_DIR / "assets/renders/p3_local_m4_candle_h01_4view.png",
            )
            if m4_glb:
                variants.append({
                    "key": "p3_local_m4",
                    "phase": "Phase 3 Local",
                    "label": "Merged GRPO MLX 4-bit (M4)",
                    "label_th": "GRPO MLX 4-bit บน M4 (100% Local)",
                    "glb": m4_glb,
                    "render_4view": m4_png,
                    "badge": "Local M4 · R=1.00",
                    "badge_tone": "emerald",
                    "reward": 1.0,
                    "composite": None,
                    "meshes": 1,
                    "faces": 5756,
                    "vis_sim": None,
                    "jev_acc": None,
                    "jev_proxy": None,
                    "note_en": "100% offline Apple Silicon MLX 4-bit generation (10.84s gen + 1.45s compile, 2.54 GiB Metal RAM).",
                    "note_th": "รันออฟไลน์ 100% บน MacBook Air M4 (เจน 10.84 วิ + คอมไพล์ 1.45 วิ, Peak RAM 2.54 GiB)",
                    "code": "# Local MacBook Air M4 MLX 4-bit (WePM-2B-MLX-Pocket3D-GRPO): 5,756 faces, R=1.000",
                })

        # 5. Phase 4 Closed-Loop (including try#1 vs try#2 for spatula_h01!)
        p4_it = p4_items.get(item_id)
        if p4_it:
            if item_id == "simready-kitchenware_spatula_h01":
                # Include BOTH try#1 (proxy flagged) and try#2 (refined 2-mesh) for interactive A/B!
                for att in p4_it["attempts"][:2]:
                    idx_a = att["attempt"]
                    a_glb = copy_if_exists(
                        ROOT / "results/showcase_assets/phase4" / f"{item_id}_try{idx_a}.glb",
                        WEB_DIR / "assets/glb/p4" / f"{short_slug}_try{idx_a}.glb",
                    )
                    a_png = copy_if_exists(
                        ROOT / "results/figures/phase4_renders" / f"{item_id}_try{idx_a}_4view.png",
                        WEB_DIR / "assets/renders" / f"p4_{short_slug}_try{idx_a}_4view.png",
                    )
                    c = att.get("critic") or {}
                    v = att.get("verify") or {}
                    is_t1 = idx_a == 1
                    variants.append({
                        "key": f"p4_try{idx_a}",
                        "phase": "Phase 4",
                        "label": f"Phase 4 M4 · Try #{idx_a} ({'Proxy Flagged' if is_t1 else 'Visual Refined'})",
                        "label_th": f"Phase 4 M4 · รอบ #{idx_a} ({'ถูกจับ Proxy' if is_t1 else 'แยก 2 ชิ้นสำเร็จ'})",
                        "glb": a_glb,
                        "render_4view": a_png,
                        "badge": "Flagged Proxy" if is_t1 else "Refined · 2 Meshes",
                        "badge_tone": "warn" if is_t1 else "emerald",
                        "reward": round(float(v.get("reward", 0.0)), 3),
                        "composite": round(float(att.get("composite_score", 0.0)), 3),
                        "meshes": v.get("mesh_count"),
                        "faces": v.get("faces"),
                        "vis_sim": c.get("visual_sim_256d"),
                        "jev_acc": c.get("p_accurate_multipart"),
                        "jev_proxy": c.get("p_simplified_proxy"),
                        "note_en": (
                            "Pass 1 collapsed into 1 tapered loft; WePM Visual Critic flagged P(proxy)=0.48 and triggered multi-part repair."
                            if is_t1
                            else "Try #2 followed Visual Critic advice to emit 2 separate s3d.box meshes (P(proxy): 0.48 -> 0.08, C: 0.72 -> 0.79; honest caveat: slight offset between parts)."
                        ),
                        "note_th": (
                            "รอบแรกยุบเป็นกรวยชิ้นเดียว — WePM Visual Critic จับ P(proxy)=0.48 แล้วสั่งให้แยกชิ้นในรอบถัดไป"
                            if is_t1
                            else "รอบ 2 ทำตามคำแนะนำ Visual Critic แยกเป็น 2 เมชสำเร็จ (P(proxy): 0.48 -> 0.08, C: 0.72 -> 0.79; ข้อจำกัดตรงไปตรงมา: ชิ้นส่วนยังเยื้องกันเล็กน้อย)"
                        ),
                        "code": att.get("code_preview", ""),
                    })
            elif p4_it["best_build_ok"]:
                b_idx = p4_it["best_attempt_idx"]
                att = p4_it["attempts"][b_idx - 1]
                b_glb = copy_if_exists(
                    ROOT / "results/showcase_assets/phase4" / f"{item_id}_best.glb",
                    WEB_DIR / "assets/glb/p4" / f"{short_slug}_best.glb",
                )
                b_png = copy_if_exists(
                    ROOT / "results/figures/phase4_renders" / f"{item_id}_best_4view.png",
                    WEB_DIR / "assets/renders" / f"p4_{short_slug}_best_4view.png",
                )
                c = att.get("critic") or {}
                v = att.get("verify") or {}
                variants.append({
                    "key": "p4_best",
                    "phase": "Phase 4",
                    "label": f"Phase 4 Closed-Loop (Try #{b_idx})",
                    "label_th": f"Phase 4 Closed-Loop M4 (รอบ #{b_idx})",
                    "glb": b_glb,
                    "render_4view": b_png,
                    "badge": f"C={att['composite_score']:.2f} · {v.get('mesh_count', 1)}m",
                    "badge_tone": "emerald" if not c.get("proxy_gaming_suspected") else "teal",
                    "reward": round(float(v.get("reward", 0.0)), 3),
                    "composite": round(float(att.get("composite_score", 0.0)), 3),
                    "meshes": v.get("mesh_count"),
                    "faces": v.get("faces"),
                    "vis_sim": c.get("visual_sim_256d"),
                    "jev_acc": c.get("p_accurate_multipart"),
                    "jev_proxy": c.get("p_simplified_proxy"),
                    "note_en": f"100% local M4 Closed-Loop ({att['strategy'].replace('_', ' ')}): R_geom={v.get('reward', 0):.2f}, vis_sim={c.get('visual_sim_256d', 0):.3f}, JEV P(acc)={c.get('p_accurate_multipart', 0):.3f}.",
                    "note_th": f"รันออฟไลน์บน M4 ด้วยกลยุทธ์ {att['strategy'].replace('_', ' ')}: คะแนนเรขาคณิต {v.get('reward', 0):.2f}, Visual Sim {c.get('visual_sim_256d', 0):.3f}, JEV {c.get('p_accurate_multipart', 0):.3f}",
                    "code": att.get("code_preview", ""),
                })

        gallery.append({
            "id": item_id,
            "slug": short_slug,
            "name": PRETTY_NAMES.get(item_id, short_slug),
            "family": row["family"],
            "target_image": target_img,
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
        })

    # Extract Phase 2 loss curves cleanly
    p2_curves = {}
    for k in ("lora", "qlora", "rslora"):
        p2_curves[k] = p2["runs"][k]["loss_curve"]

    # Build final unified JSON payload
    bundle = {
        "meta": {
            "project": "Pocket3D",
            "subtitle_en": "Local Multimodal VLM + Verifiable Code-to-3D via SFT Ablations, GRPO-RLVR & Visual-Critic Self-Correction",
            "subtitle_th": "สตูดิโอสร้างโมเดล 3D เชิงโค้ดแบบออฟไลน์บน Apple Silicon ผสาน SFT/LoRA Ablations, GRPO-RLVR และวงจร Visual Critic ตรวจซ่อมอัตโนมัติ",
            "course": "CP412704 — Artificial Intelligence Workshop II",
            "institution": "College of Computing, Khon Kaen University · Semester 2 / 2026",
            "instructor": "Dr. Teerapong Panboonyuen (P'Kao)",
            "updated": "2026-12-08",
            "local_hardware": "MacBook Air M4 · 16 GB Unified RAM · External SSD (/Volumes/A)",
            "cloud_hardware": "Google Colab Pro · NVIDIA L4 (23.7 GB VRAM) · 18.51 / 591.40 units spent",
            "base_model": "tencent/WePocketModel1.0-2B (MLX 4-bit · 2.55–2.80 GiB Peak Metal RAM)",
        },
        "kpis": {
            "base_glb_pass": 0.0,
            "sft_glb_pass": 20.0,
            "grpo_l4_glb_pass": 50.0,
            "local_m4_pass1_glb_pass": 30.0,
            "local_m4_closed_loop_glb_pass": 80.0,
            "closed_loop_mean_reward": 0.820,
            "closed_loop_mean_composite": 0.661,
            "peak_metal_ram_gib": p4["peak_memory_gib"],
            "colab_units_spent_total": 18.51,
            "colab_units_remaining": 572.89,
            "rag_text_recall5": 85.3,
            "rag_image_recall5": 67.7,
        },
        "progression_simready10": [
            {"id": "p1_base", "stage": "Phase 1 · Base", "short": "P1 Base", "runtime": "Local M4 (4-bit)", "syntax": 90.0, "glb": 0.0, "reward": 18.0, "composite": None, "vram_gib": 2.73},
            {"id": "p2_lora", "stage": "Phase 2 · LoRA", "short": "P2 LoRA", "runtime": "Colab L4 (BF16)", "syntax": 10.0, "glb": 10.0, "reward": 10.0, "composite": None, "vram_gib": 7.58},
            {"id": "p3_sft", "stage": "Phase 3 · SFT", "short": "P3 SFT", "runtime": "Colab L4 (BF16)", "syntax": 70.0, "glb": 20.0, "reward": 29.5, "composite": None, "vram_gib": 7.60},
            {"id": "p3_grpo", "stage": "Phase 3 · GRPO", "short": "P3 GRPO", "runtime": "Colab L4 (BF16)", "syntax": 60.0, "glb": 50.0, "reward": 51.8, "composite": None, "vram_gib": 9.75},
            {"id": "p4_p1", "stage": "Phase 4 · M4 Pass-1", "short": "P4 M4 (k=1)", "runtime": "Local M4 (4-bit)", "syntax": 30.0, "glb": 30.0, "reward": 30.0, "composite": 25.7, "vram_gib": 2.54},
            {"id": "p4_loop", "stage": "Phase 4 · Closed-Loop", "short": "P4 Loop (k<=3)", "runtime": "Local M4 (4-bit)", "syntax": 90.0, "glb": 80.0, "reward": 82.0, "composite": 66.1, "vram_gib": 2.80},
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
        "gallery": gallery,
        "figures": fig_map,
        "honest_failures": [
            {
                "id": "F01",
                "phase": "Phase 1",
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
                "title_en": "DoRA BF16 Divergence (NaN on 1,200/1,200 Micro-Batches) + 5x Unmerged Eval Stall",
                "title_th": "DoRA ระเบิดเป็น NaN ใน BF16 ทุกสเต็ป + Unmerged Eval ช้ากว่า 5 เท่า",
                "symptom_en": "0/150 optimizer steps executed (all non-finite loss), and unmerged decoding crawled at 173.0s/sample vs 34.9s for LoRA.",
                "symptom_th": "เทรนไม่เดินเลย 0/150 steps (Loss เป็น NaN) และตอนประเมินผลแบบไม่ merge ช้าถึง 173 วินาที/ตัวอย่าง",
                "root_cause_en": "DoRA's row-wise magnitude normalization destabilized in pure BF16 on Qwen3.5 hybrid linear-attention layers and recomputed norms every token.",
                "root_cause_th": "การ normalize เวกเตอร์ขนาดของ DoRA ใน BF16 บนเลเยอร์ hybrid linear-attention ของ Qwen3.5 เกิด overflow และคำนวณซ้ำทุก token",
                "fix_en": "Logged transparently as Failed Run; adopted rsLoRA (loss 0.4485, 11.3m) and enforced merge_and_unload() before all downstream evals.",
                "fix_th": "รายงานผลพังตรงไปตรงมา เลือก rsLoRA (Loss 0.4485 เร็วสุด) และบังคับ merge_and_unload() ก่อนประเมินทุกครั้ง",
            },
            {
                "id": "F03",
                "phase": "Phase 2",
                "title_en": "no_repeat_ngram_size=5 Destroyed s3d.poly([...]) Coordinate Lists",
                "title_th": "การใช้ no_repeat_ngram_size=5 ไปแบนพิกัด ), ( ใน s3d.poly จนวงเล็บพัง",
                "symptom_en": "Adding 5-gram blocking cured greedy kwarg loops but dropped LoRA GLB build pass from 10% back to 0% with SyntaxError: ')' does not match '['.",
                "symptom_th": "แก้ปัญหาลูปพารามิเตอร์ได้ แต่ทำให้ GLB Pass ของ LoRA ตกจาก 10% เหลือ 0% ด้วย SyntaxError วงเล็บไม่ตรงคู่",
                "root_cause_en": "Parametric 3D coordinate tuples repeat '), (' naturally every few tokens; 5-gram penalties force illegal syntax tokens.",
                "root_cause_th": "โค้ดพิกัด 3D มีแพตเทิร์น ), ( ซ้ำตามธรรมชาติ การแบน 5-gram บังคับให้โมเดลปิดวงเล็บผิดชนิด",
                "fix_en": "Eliminated n-gram bans entirely in Phase 3; curated short clean SFT programs (max_fn_params <= 8) + clean nucleus sampling + closing-fence stop.",
                "fix_th": "ยกเลิก 5-gram ban ทั้งหมด คัดชุด SFT โปรแกรมสั้นสะอาด + ใช้ clean nucleus sampling + หยุดเมื่อปิดโค้ดบล็อก",
            },
            {
                "id": "F04",
                "phase": "Phase 3",
                "title_en": "gradient_checkpointing Silently Disabled KV-Cache During Rollouts (77s / 64 tok)",
                "title_th": "ลืมปิด gradient_checkpointing ตอน Rollout ทำให้ KV-Cache ถูกปิดอัตโนมัติ",
                "symptom_en": "Post-SFT evaluation slowed >10x (77s per 64 tokens) until patched.",
                "symptom_th": "การประเมินผลหลังเทรน SFT ช้าลงกว่า 10 เท่า (77 วิต่อ 64 โทเคน)",
                "root_cause_en": "Qwen3_5ForConditionalGeneration disables use_cache=True whenever gradient_checkpointing is enabled.",
                "root_cause_th": "สถาปัตยกรรม Qwen3.5 ปิด KV-Cache เงียบ ๆ เมื่อเปิด gradient_checkpointing ค้างไว้",
                "fix_en": "Toggled gradient_checkpointing_disable() for all rollouts/evals and re-enabled strictly inside GRPO backward — entire Phase 3 finished in 6.93 Colab units.",
                "fix_th": "สั่งปิด gradient_checkpointing ก่อนทุก rollout/eval และเปิดคืนเฉพาะตอน backward ทำให้ Phase 3 ทั้งหมดใช้เพียง 6.93 units",
            },
            {
                "id": "F05",
                "phase": "Phase 3 -> 4",
                "title_en": "Subtle Single-Loft Proxy Gaming Hidden Behind High RLVR Scores (R=0.93-1.00)",
                "title_th": "อาการแอบยุบโมเดลเป็น Single-Loft ชิ้นเดียวที่ซ่อนอยู่หลังคะแนน RLVR สูงลิ่ว",
                "symptom_en": "GRPO lifted SimReady-10 GLB pass 2.5x (20% -> 50%) with 0 explicit hack flags, yet 4-view visual inspection showed 5/5 models collapsed to 1-mesh lofts (hammer without head, bottle without neck).",
                "symptom_th": "GRPO ดัน GLB Pass ขึ้น 2.5 เท่าโดยไม่โดน flag เลย แต่เมื่อเปิดภาพ 4-view ดูจริงพบว่าทั้ง 5 ชิ้นยุบเหลือเมชเดียว (ค้อนไม่มีหัว ขวดไม่มีคอ)",
                "root_cause_en": "Geometry-only Verifier v2 rewarded compilation + face density + aspect ratio without inspecting visual-semantic fidelity.",
                "root_cause_th": "Verifier v2 ตรวจแค่การคอมไพล์และเรขาคณิต ยังไม่มี Visual Critic ดูว่าภาพเรนเดอร์เหมือนวัตถุจริงหรือไม่",
                "fix_en": "Built Phase 4 Closed-Loop Studio with WePM Mode E (256-d) + Mode J (JEV) Visual Critic: caught spatula_h01 proxy (P=0.48 -> 0.08, 1 -> 2 meshes) and lifted M4 GLB pass to 80% — noting honest future work to place Visual Critic inside RLVR training.",
                "fix_th": "สร้าง Phase 4 Closed-Loop ใช้ WePM Mode E+J Visual Critic จับ+ซ่อม spatula_h01 แยกเป็น 2 ชิ้นสำเร็จและดัน M4 GLB Pass สู่ 80% พร้อมชี้ทิศทางวิจัยต่อยอดนำ Visual Critic เข้าสู่รางวัล RLVR ตอนเทรน",
            },
        ],
    }

    out_data = WEB_DIR / "data/showcase_data.json"
    out_data.parent.mkdir(parents=True, exist_ok=True)
    out_data.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built showcase bundle: {out_data} ({out_data.stat().st_size // 1024} KB)")
    print(f"Gallery assets: {len(gallery)} items | Total variants: {sum(len(g['variants']) for g in gallery)}")


if __name__ == "__main__":
    build_bundle()
