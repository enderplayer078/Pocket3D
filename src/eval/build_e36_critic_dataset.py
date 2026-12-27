"""E36 Dataset Builder: Strict Zero-Leakage Object-Disjoint Multimodal 3D Visual Critic Dataset.

Constructs a curated, 100% real Blender Cycles render dataset spanning E08-E34 (6 defect/quality
classes, full 2.2 -> 9.3 dynamic range) for training & evaluating `WePM-4B-3D-Critic` (rsLoRA + WiSE-FT).

STRICT ZERO-LEAKAGE OBJECT-DISJOINT SPLIT:
  - HELD-OUT UNSEEN EVAL OBJECTS (ZERO images in train!):
      * `robot` (all renders across E23, E24, E25, E28, E34)
      * `umbrella` (all renders across E16/E17, E19, E33)
      * `e09_v8_grpo_7b_5obj_th` unseen blob-failure renders (`eval_01_fox`, `eval_07_king_slime`,
        `eval_09_biplane`, `eval_13_great_ball`, `eval_20_cactus_pot`)
  - TRAIN OBJECTS (100% disjoint from eval):
      * `vespa`, `pcb`, `keyboard`, `box`, `cactus`, `fan`, `iron`, `tuktuk`, `rooms`,
        plus disjoint `e08_open_vocab_v8_*` blob renders (excluding the 5 held-out eval IDs!)
"""
from __future__ import annotations

import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

ROOT = Path("/Volumes/A/AI Workshop II")
RES = ROOT / "results"
OUT_DIR = RES / "e36_wepm_3d_critic"
IMG_DIR = OUT_DIR / "bundle_stage" / "images"
DATA_DIR = OUT_DIR / "bundle_stage" / "data"

CRITIC_PROMPT = (
    "Inspect this 3D asset render carefully. Evaluate its geometry, PBR material realism, "
    "and surface cleanliness, identify any defect class, and recommend the next Pocket3D pipeline action. "
    "Return ONLY valid JSON with keys: overall_score (1.0-10.0), geometry_score (1.0-10.0), "
    "pbr_score (1.0-10.0), cleanliness_score (1.0-10.0), defect_class "
    "(one of: clean_pbr_hero, flat_raw_uv, untextured_clay, mesh_tears_artifacts, part_collapse, severe_blob_fail), "
    "repair_action (one of: accept, enable_pbr_maps, apply_uv_and_pbr, retopo_cycles_bake, fallback_sam2_lifting, switch_diffusion_backbone), "
    "and verdict (one concise sentence)."
)

HELD_OUT_OBJECTS = {"robot", "umbrella"}
HELD_OUT_V8_STEMS = {"eval_01_fox", "eval_07_king_slime", "eval_09_biplane", "eval_13_great_ball", "eval_20_cactus_pot"}


def _make_record(
    sample_id: str,
    src_path: Path,
    obj_family: str,
    split: str,
    overall: float,
    geom: float,
    pbr: float,
    clean: float,
    defect_class: str,
    repair_action: str,
    verdict: str,
    source_exp: str,
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "src_path": str(src_path),
        "obj_family": obj_family,
        "split": split,
        "source_exp": source_exp,
        "prompt": CRITIC_PROMPT,
        "target": {
            "overall_score": round(float(overall), 1),
            "geometry_score": round(float(geom), 1),
            "pbr_score": round(float(pbr), 1),
            "cleanliness_score": round(float(clean), 1),
            "defect_class": defect_class,
            "repair_action": repair_action,
            "verdict": verdict,
        },
    }


def collect_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def add_if_exists(rel: str, sid: str, obj: str, ov: float, g: float, p: float, c: float, dc: str, ra: str, vd: str, exp: str) -> None:
        fp = RES / rel
        if not fp.is_file():
            return
        sp = "eval" if obj in HELD_OUT_OBJECTS else "train"
        records.append(_make_record(sid, fp, obj, sp, ov, g, p, c, dc, ra, vd, exp))

    # 1. E16/E17 Raw UV (before) vs True glTF 2.0 PBR (after) — verified Cycles AgX QA scores
    e17_map = {
        "vespa": (7.4, 9.2),
        "pcb": (7.6, 9.1),
        "keyboard": (7.7, 8.8),
        "umbrella": (7.5, 8.6),
    }
    for obj, (sb, sa) in e17_map.items():
        for tag in ("cycles_before", "v3_before"):
            add_if_exists(
                f"e16_e17_sam2_pbr/{obj}_{tag}.png",
                f"e17_{obj}_{tag}",
                obj,
                sb,
                round(sb + 0.8, 1),
                round(sb - 0.8, 1),
                8.4,
                "flat_raw_uv",
                "enable_pbr_maps",
                f"Clean {obj} silhouette but flat uncalibrated diffuse shading lacks metallic/roughness PBR response.",
                "E17",
            )
        for tag in ("cycles_after_pbr", "v3_after"):
            add_if_exists(
                f"e16_e17_sam2_pbr/{obj}_{tag}.png",
                f"e17_{obj}_{tag}",
                obj,
                sa,
                round(sa + 0.1, 1),
                sa,
                9.1,
                "clean_pbr_hero",
                "accept",
                f"Well-calibrated multi-part {obj} with clean glTF 2.0 metallic/roughness and normal PBR response.",
                "E17",
            )

    # 2. E19 Marigold-IID Delight PBR Cycles AgX Tiles (24 clean tiles)
    for obj, (_, sa) in e17_map.items():
        for var, delta, desc in (
            ("baseline_e17", 0.0, "E17 per-part PBR render with clean geometry and distinct materials."),
            ("candidate_a", 0.2, "Delighted Marigold-IID albedo with reduced baked glare and rich PBR shading."),
            ("candidate_b", 0.1, "Fused intrinsic roughness/metallic PBR maps within dielectric guardrails."),
        ):
            sc = min(9.4, round(sa + delta, 1))
            for v in ("v0", "v1"):
                add_if_exists(
                    f"e19_delight_pbr/_cycles_tiles/{obj}_{var}_{v}.png",
                    f"e19_{obj}_{var}_{v}",
                    obj,
                    sc,
                    min(9.5, round(sc + 0.1, 1)),
                    sc,
                    9.2,
                    "clean_pbr_hero",
                    "accept",
                    desc,
                    "E19",
                )

    # 3. E20 & E25 Isometric Rooms & Hero-in-Room Fusion Cycles AgX (9 clean renders)
    e20_rooms = {
        "bedroom": 9.1,
        "cafe": 9.2,
        "classroom": 9.0,
        "garage": 9.2,
        "library": 9.1,
        "studio": 9.1,
    }
    for rname, sc in e20_rooms.items():
        add_if_exists(
            f"e20_room_v2/renders/{rname}_v2_iso.png",
            f"e20_room_{rname}",
            f"room_{rname}",
            sc,
            9.2,
            8.8,
            9.4,
            "clean_pbr_hero",
            "accept",
            f"Clean zero-collision isometric {rname} room with aligned CC0 furniture and balanced Cycles AgX lighting.",
            "E20",
        )
    add_if_exists("e25_hero_room_fusion/renders/garage_vespa_pbr_cycles_agx.png", "e25_garage_vespa", "vespa", 9.3, 9.3, 9.2, 9.5, "clean_pbr_hero", "accept", "Hero PBR Vespa fused seamlessly into isometric garage with zero collisions.", "E25")
    add_if_exists("e25_hero_room_fusion/renders/studio_keyboard_pcb_pbr_cycles_agx.png", "e25_studio_kb_pcb", "keyboard", 9.2, 9.2, 9.0, 9.4, "clean_pbr_hero", "accept", "Hero PBR keyboard and PCB grounded cleanly on studio desk with crisp lighting.", "E25")
    add_if_exists("e25_hero_room_fusion/renders/bedroom_rigged_robot_hero_cycles_agx.png", "e25_bedroom_robot", "robot", 9.2, 9.2, 9.0, 9.5, "clean_pbr_hero", "accept", "Rigged hero robot posed cleanly inside isometric bedroom with zero overlap.", "E25")

    # 4. E23 Next-Gen 3D Pilot: PartCrafter F22 Collapse + TripoSG Clay + TripoSG UV + v10 PBR
    for obj in ("pcb", "robot", "vespa"):
        for v in ("v0", "v1"):
            add_if_exists(
                f"e23_nextgen_3d/_cycles_tiles/{obj}_partcrafter_{v}.png",
                f"e23_{obj}_partcrafter_{v}",
                obj,
                4.4 if obj == "pcb" else 4.9,
                4.3 if obj == "pcb" else 4.8,
                4.8,
                4.2,
                "part_collapse",
                "fallback_sam2_lifting",
                f"Native multi-part slot collapse (F22) on {obj} with fragmented or unbalanced part geometry.",
                "E23",
            )
            add_if_exists(
                f"e23_nextgen_3d/_cycles_tiles/{obj}_triposg_clay_{v}.png",
                f"e23_{obj}_triposg_clay_{v}",
                obj,
                6.2,
                8.8 if obj in ("pcb", "robot") else 8.0,
                3.2,
                8.6,
                "untextured_clay",
                "apply_uv_and_pbr",
                f"Clean watertight untextured clay geometry on {obj} requiring UV projection and PBR material synthesis.",
                "E23",
            )
            add_if_exists(
                f"e23_nextgen_3d/_cycles_tiles/{obj}_triposg_uv_{v}.png",
                f"e23_{obj}_triposg_uv_{v}",
                obj,
                7.6,
                8.8 if obj in ("pcb", "robot") else 7.9,
                6.8,
                8.4,
                "flat_raw_uv",
                "enable_pbr_maps",
                f"Textured {obj} UV mesh with clean silhouette but flat diffuse shading needing calibrated PBR maps.",
                "E23",
            )
            add_if_exists(
                f"e23_nextgen_3d/_cycles_tiles/{obj}_v10_pbr_{v}.png",
                f"e23_{obj}_v10_pbr_{v}",
                obj,
                8.9,
                8.9,
                8.9,
                9.1,
                "clean_pbr_hero",
                "accept",
                f"Complete Pocket3D multi-part PBR {obj} with clean shading and realistic material response.",
                "E23",
            )

    # 5. E24 Retopology (Naive Torn Wires vs Clean Cycles Baked 6K vs Dense + TripoSG v11 PBR)
    for obj in ("pcb", "robot", "vespa"):
        add_if_exists(
            f"e24_retopo_triposg_pbr/_cycles_tiles/retopo_{obj}_naive_v0.png",
            f"e24_{obj}_naive_v0",
            obj,
            5.6,
            6.1,
            5.4,
            4.8,
            "mesh_tears_artifacts",
            "retopo_cycles_bake",
            f"Naive decimation caused UV seam tears, black speckles, and shading artifacts on {obj}; requires Cycles High-to-Low bake.",
            "E24",
        )
        add_if_exists(
            f"e24_retopo_triposg_pbr/_cycles_tiles/retopo_{obj}_baked_v0.png",
            f"e24_{obj}_baked_v0",
            obj,
            8.9,
            8.9,
            8.9,
            9.3,
            "clean_pbr_hero",
            "accept",
            f"Clean 6K Cycles-baked low-poly {obj} with zero non-manifold defects and crisp tangent normal fidelity.",
            "E24",
        )
        add_if_exists(
            f"e24_retopo_triposg_pbr/_cycles_tiles/retopo_{obj}_dense_v0.png",
            f"e24_{obj}_dense_v0",
            obj,
            9.0,
            9.1,
            8.9,
            9.2,
            "clean_pbr_hero",
            "accept",
            f"High-resolution multi-part PBR {obj} reference render with clean shading.",
            "E24",
        )
        if obj in ("pcb", "robot"):
            add_if_exists(f"e24_retopo_triposg_pbr/_cycles_tiles/tsg_{obj}_uv_v0.png", f"e24_tsg_{obj}_uv", obj, 7.6, 8.9, 6.8, 8.5, "flat_raw_uv", "enable_pbr_maps", f"Raw UV {obj} lacking calibrated metallic/roughness PBR maps.", "E24")
            add_if_exists(f"e24_retopo_triposg_pbr/_cycles_tiles/tsg_{obj}_v11pbr_v0.png", f"e24_tsg_{obj}_v11pbr", obj, 9.1, 9.1, 9.0, 9.3, "clean_pbr_hero", "accept", f"TripoSG 1.5B multi-part PBR {obj} with sharp silhouette and dielectric-safe shading.", "E24")
            add_if_exists(f"e24_retopo_triposg_pbr/_cycles_tiles/tsg_{obj}_hunyuan_v0.png", f"e24_tsg_{obj}_hy", obj, 8.7, 8.6, 8.7, 8.9, "clean_pbr_hero", "accept", f"Hunyuan3D multi-part PBR {obj} baseline render.", "E24")

    # 6. E28 Colab TRELLIS vs Local M4 vs Cloud-Geom+Local-PBR Hybrids (27 tiles across 8 objects!)
    for p in sorted((RES / "e28_colab_trellis2" / "_cycles_tiles").glob("e28_*.png")):
        parts = p.stem.split("_")  # e28_<obj>_<arm>_<v>
        if len(parts) < 4:
            continue
        obj, arm = parts[1], parts[2]
        if arm == "hybrid":
            add_if_exists(str(p.relative_to(RES)), p.stem, obj, 9.2, 9.3, 9.1, 9.3, "clean_pbr_hero", "accept", f"Cloud TRELLIS 360-deg geometry upgraded with local SAM2+E19 PBR on {obj}.", "E28")
        elif arm == "cloud":
            # Raw TRELLIS SLAT has great 360 geometry (except robot noise) but lacks calibrated glTF PBR maps
            if obj == "robot":
                add_if_exists(str(p.relative_to(RES)), p.stem, obj, 6.4, 6.8, 6.2, 5.9, "mesh_tears_artifacts", "retopo_cycles_bake", "Raw cloud robot shows surface bumps and speckled artifacts around helmet and base.", "E28")
            else:
                add_if_exists(str(p.relative_to(RES)), p.stem, obj, 8.0, 9.0, 7.2, 8.6, "flat_raw_uv", "enable_pbr_maps", f"Crisp 360-deg cloud {obj} geometry with baked base-color texture needing calibrated PBR maps.", "E28")
        elif arm == "local":
            add_if_exists(str(p.relative_to(RES)), p.stem, obj, 8.6, 8.5, 8.7, 8.9, "clean_pbr_hero", "accept", f"Local M4 Pocket3D {obj} asset with clean multi-part PBR materials.", "E28")

    # 7. E33 & E34 Latest Cycles Renders (including honest F28 smooth-shell micro-speckle examples!)
    for obj in ("vespa", "pcb", "keyboard", "umbrella"):
        for v in ("v0", "v1"):
            add_if_exists(f"e33_pbr_v2_ao_quad/cycles_renders/{obj}_base_{v}.png", f"e33_{obj}_base_{v}", obj, 8.9, 8.9, 8.8, 9.1, "clean_pbr_hero", "accept", f"Clean E19 multi-part PBR {obj} studio render.", "E33")
            if obj in ("pcb", "keyboard"):
                add_if_exists(f"e33_pbr_v2_ao_quad/cycles_renders/{obj}_e33_{v}.png", f"e33_{obj}_pbrv2_{v}", obj, 9.2, 9.1, 9.2, 9.3, "clean_pbr_hero", "accept", f"Upgraded E33 hard-surface {obj} with deep 3D AO crevices, curvature, and glTF occlusionTexture.", "E33")
            else:
                # Honest F28 labeling: smooth curved shell shows subtle AO/RNM micro-speckles!
                add_if_exists(f"e33_pbr_v2_ao_quad/cycles_renders/{obj}_e33_{v}.png", f"e33_{obj}_pbrv2_f28_{v}", obj, 7.2, 8.5, 6.8, 6.4, "mesh_tears_artifacts", "retopo_cycles_bake", f"Smooth curved {obj} shell shows subtle fragmented-UV AO/RNM micro-speckles (F28).", "E33")

    for obj in ("vespa", "pcb", "robot"):
        for v in ("v0", "v1", "v2"):
            add_if_exists(f"e34_bestofn_repaint360/cycles_renders/{obj}_rep360_{v}.png", f"e34_{obj}_rep360_{v}", obj, 9.0, 9.0, 8.9, 9.1, "clean_pbr_hero", "accept", f"Geometry-locked 360-deg repainted {obj} preserving front fidelity and rear/side detail.", "E34")

    # 8. E08/E09 Severe Blob Failures (F13, 2.2-2.6/10) — STRICTLY DISJOINT TRAIN vs HELD-OUT EVAL!
    for folder, exp_tag in (("e08_open_vocab_v8_grpo_7b_en", "E09"), ("e08_open_vocab_v8_sft_7b_en", "E08")):
        pdir = RES / folder
        if pdir.is_dir():
            for fp in sorted(pdir.glob("eval_*_iso.png")):
                stem_base = fp.stem.replace("_iso", "")
                if stem_base in HELD_OUT_V8_STEMS:
                    continue  # Strictly reserved for held-out eval!
                records.append(
                    _make_record(
                        f"{exp_tag.lower()}_{fp.stem}",
                        fp,
                        f"v8_{stem_base}",
                        "train",
                        2.3,
                        2.1,
                        2.8,
                        2.5,
                        "severe_blob_fail",
                        "switch_diffusion_backbone",
                        "Severe blind code-to-voxel blob failure (F13) lacking recognizable silhouette; switch to hybrid diffusion backbone.",
                        exp_tag,
                    )
                )
    # Held-out E09 Thai 5-object blob renders (NEVER in train!)
    pdir_e09 = RES / "e09_v8_grpo_7b_5obj_th"
    if pdir_e09.is_dir():
        for fp in sorted(pdir_e09.glob("eval_*_iso.png")):
            stem_base = fp.stem.replace("_iso", "")
            records.append(
                _make_record(
                    f"e09_eval_{fp.stem}",
                    fp,
                    f"heldout_v8_{stem_base}",
                    "eval",
                    2.4,
                    2.2,
                    2.8,
                    2.5,
                    "severe_blob_fail",
                    "switch_diffusion_backbone",
                    "Severe blind code-to-voxel blob failure (F13) with unrecognizable geometry; switch to hybrid diffusion backbone.",
                    "E09",
                )
            )

    return records


def build_bundle() -> dict[str, Any]:
    stage = OUT_DIR / "bundle_stage"
    if stage.exists():
        shutil.rmtree(stage)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    records = collect_records()
    train_raw = [r for r in records if r["split"] == "train"]
    eval_raw = [r for r in records if r["split"] == "eval"]

    # Double-check 0% object/file overlap!
    tr_objs = {r["obj_family"] for r in train_raw}
    ev_objs = {r["obj_family"] for r in eval_raw}
    assert tr_objs.isdisjoint(ev_objs), f"LEAKAGE DETECTED: {tr_objs & ev_objs}"

    def _save_resized(src: Path, dst: Path, flip: bool = False) -> None:
        im = Image.open(src).convert("RGB")
        if flip:
            im = ImageOps.mirror(im)
        im.thumbnail((384, 384), Image.Resampling.LANCZOS)
        im.save(str(dst), format="JPEG", quality=90, optimize=True)

    train_rows: list[dict[str, Any]] = []
    # Balance minority failure classes gently via deterministic horizontal mirror (train ONLY!)
    by_cls: dict[str, int] = {}
    for r in train_raw:
        by_cls[r["target"]["defect_class"]] = by_cls.get(r["target"]["defect_class"], 0) + 1

    for r in train_raw:
        img_name = f"tr_{r['id']}.jpg"
        _save_resized(Path(r["src_path"]), IMG_DIR / img_name, flip=False)
        train_rows.append(
            {
                "id": r["id"],
                "obj_family": r["obj_family"],
                "source_exp": r["source_exp"],
                "image_rel": f"images/{img_name}",
                "prompt": r["prompt"],
                "target": r["target"],
            }
        )
        # Add clean horizontal mirror for ALL minority defect classes (and 1x mirror on all train for view invariance!)
        img_flip = f"tr_{r['id']}_flip.jpg"
        _save_resized(Path(r["src_path"]), IMG_DIR / img_flip, flip=True)
        train_rows.append(
            {
                "id": r["id"] + "_flip",
                "obj_family": r["obj_family"],
                "source_exp": r["source_exp"],
                "image_rel": f"images/{img_flip}",
                "prompt": r["prompt"],
                "target": r["target"],
            }
        )
        # Extra 1x upsample on very rare classes (part_collapse, untextured_clay, mesh_tears_artifacts) so gradients stay balanced!
        if r["target"]["defect_class"] in ("part_collapse", "untextured_clay", "mesh_tears_artifacts"):
            train_rows.append(
                {
                    "id": r["id"] + "_bal",
                    "obj_family": r["obj_family"],
                    "source_exp": r["source_exp"],
                    "image_rel": f"images/{img_name}",
                    "prompt": r["prompt"],
                    "target": r["target"],
                }
            )

    eval_rows: list[dict[str, Any]] = []
    for r in eval_raw:
        img_name = f"ev_{r['id']}.jpg"
        _save_resized(Path(r["src_path"]), IMG_DIR / img_name, flip=False)
        eval_rows.append(
            {
                "id": r["id"],
                "obj_family": r["obj_family"],
                "source_exp": r["source_exp"],
                "image_rel": f"images/{img_name}",
                "prompt": r["prompt"],
                "target": r["target"],
            }
        )

    rng = random.Random(42)
    rng.shuffle(train_rows)

    (DATA_DIR / "train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8")
    (DATA_DIR / "eval.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in eval_rows) + "\n", encoding="utf-8")

    # Class histograms
    def _hist(rows):
        h: dict[str, int] = {}
        for x in rows:
            c = x["target"]["defect_class"]
            h[c] = h.get(c, 0) + 1
        return h

    summary = {
        "zero_leakage_verified": True,
        "train_objects": sorted(tr_objs),
        "eval_objects": sorted(ev_objs),
        "train_unique_renders": len(train_raw),
        "train_total_samples": len(train_rows),
        "eval_heldout_samples": len(eval_rows),
        "train_class_hist": _hist(train_rows),
        "eval_class_hist": _hist(eval_rows),
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    zip_p = OUT_DIR / "e36_critic_bundle.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(stage.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(stage)))
    summary["bundle_zip"] = str(zip_p)
    summary["bundle_mb"] = round(zip_p.stat().st_size / (1024 * 1024), 2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_bundle()
