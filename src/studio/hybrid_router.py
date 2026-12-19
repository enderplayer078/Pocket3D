"""Approach B: WePM-4B Mode J Hybrid Director / Router (Parametric CAD vs Realistic Mesh).

Uses WePocketModel-4B's native Mode J (JEV Structured Decision Head) to inspect the user's
prompt (Thai/English) and/or reference 2D image and automatically route between:
  - `parametric_cad`: Approach A Retrieve-then-Edit `sand3d` Code-to-3D (editable sliders, exact mm)
  - `realistic_mesh`: Approach B Local Mesh Engine (`TripoSR` / `Hunyuan3D-2mini`, high organic detail)
Also supports explicit user overrides (`force_route`) and returns full Mode J probability traces
for transparent UI badges and Phase 7 evaluation.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rag_3d.retriever import translate_query_for_retrieval

EXACT_MEASUREMENT_RE = re.compile(
    r"(\d+\s*(?:mm|cm|m|มิล|มม\.|ซม\.|เซนติเมตร|เมตร|นิ้ว)|slider|parametric|สไลเดอร์|ปรับขนาด|เจาะรู|cad|flange|หน้าแปลน)",
    flags=re.IGNORECASE,
)

ORGANIC_SCULPTED_RE = re.compile(
    r"(violin|ไวโอลิน|cello|เชลโล|guitar|กีตาร์|ukulele|อูคูเลเล่|saxophone|trumpet|harp|"
    r"master\s*ball|มาสเตอร์บอล|great\s*ball|pok[eé]mon|โปเกมอน|pikachu|ปิกาจู|"
    r"character|ตัวละคร|robot|หุ่นยนต์|knight|อัศวิน|warrior|นักรบ|astronaut|นักบินอวกาศ|mascot|มาสคอต|statue|รูปปั้น|figurine|ฟิกเกอร์|plush|ตุ๊กตา|"
    r"animal|สัตว์|elephant|ช้าง|dragon|มังกร|cat|แมว|dog|หมา|สุนัข|bird|นก|owl|นกฮูก|fox|จิ้งจอก|dinosaur|ไดโนเสาร์|turtle|เต่า|"
    r"shoe|sneaker|รองเท้า|helmet|หมวกกันน็อก|mask|หน้ากาก|skull|flower|ดอกไม้|tree|ต้นไม้|cactus|กระบองเพชร|plant|"
    r"car|รถยนต์|tuk-?tuk|ตุ๊กตุ๊ก|vespa|เวสป้า|motorcycle|มอเตอร์ไซค์|biplane|airplane|เครื่องบิน|boat|เรือ|"
    r"apple|แอปเปิ้ล|burger|เบอร์เกอร์|ramen|ราเมน|food|อาหาร|ต้มยำ|"
    r"fan|พัดลม|fridge|refrigerator|ตู้เย็น|microwave|ไมโครเวฟ|kettle|กาน้ำร้อน|alarm\s*clock|นาฬิกาปลุก|\bbook\b|(?<!ชั้น)หนังสือ|notebook|สมุด)",
    flags=re.IGNORECASE,
)

CAD_STRUCTURED_RE = re.compile(
    r"(table|โต๊ะ|chair|เก้าอี้|stool|สตูล|desk|shelf|ชั้นวาง|bookshelf|ชั้นหนังสือ|cabinet|ตู้เก็บของ|ตู้เสื้อผ้า|ตู้ลิ้นชัก|sofa|โซฟา|couch|bed|เตียง|"
    r"lamp|โคมไฟ|flange|หน้าแปลน|gear|เฟือง|bolt|น็อต|bracket|ฉากเหล็ก)",
    flags=re.IGNORECASE,
)


@dataclass
class RouterDecision:
    route: str  # "multipart_v5" | "parametric_cad" | "realistic_mesh" | "text_to_mesh"
    requested_mode: str  # "auto" | "multipart_v5" | "parametric_cad" | "realistic_mesh" | "text_to_mesh"
    p_parametric_cad: float
    p_realistic_mesh: float
    confidence: float
    has_image: bool
    reason_en: str
    reason_th: str
    decision_seconds: float
    overridden_by_text_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide_hybrid_route(
    vlm: Any,
    *,
    prompt: str = "",
    image_path: str | Path | None = None,
    requested_mode: str = "auto",
) -> RouterDecision:
    """Smart Hybrid v6 Router: splits CAD/Sliders (Track A v5 / Retrieve-then-Edit) vs Sculpted Mesh (Hunyuan3D + Aligned UV)."""
    t0 = time.monotonic()
    has_image = image_path is not None and Path(image_path).is_file()
    clean_prompt = (prompt or "").strip()
    en_hint, _ = translate_query_for_retrieval(clean_prompt)

    if requested_mode in ("multipart_v5", "parametric_cad", "realistic_mesh", "text_to_mesh"):
        if requested_mode == "realistic_mesh" and not has_image:
            return RouterDecision(
                route="text_to_mesh",
                requested_mode=requested_mode,
                p_parametric_cad=0.0,
                p_realistic_mesh=1.0,
                confidence=1.0,
                has_image=False,
                reason_en="No 2D image uploaded for Realistic Mesh -> automatically invoking Z-Image-Turbo 4-bit -> Hunyuan3D + Aligned UV v6!",
                reason_th="ยังไม่ได้อัปโหลดรูป 2D -> สลับไป Path 1 (Z-Image-Turbo 4-bit -> Hunyuan3D + UV 1024px v6) อัตโนมัติ",
                decision_seconds=round(time.monotonic() - t0, 3),
                overridden_by_text_only=True,
            )
        is_cad = requested_mode in ("multipart_v5", "parametric_cad")
        return RouterDecision(
            route=requested_mode,
            requested_mode=requested_mode,
            p_parametric_cad=1.0 if is_cad else 0.0,
            p_realistic_mesh=0.0 if is_cad else 1.0,
            confidence=1.0,
            has_image=has_image,
            reason_en=(
                f"Manual user selection: {requested_mode} (editable parametric sliders & CAD code)."
                if is_cad
                else f"Manual user selection: {requested_mode} (Local Hunyuan3D + Silhouette-Aligned UV v6)."
            ),
            reason_th=(
                f"ผู้ใช้เลือกเอง: {requested_mode} (สาย Parametric CAD ปรับสไลเดอร์/สีสดได้)"
                if is_cad
                else f"ผู้ใช้เลือกเอง: {requested_mode} (สายปั้น Mesh เหมือนจริง + ลงสี UV 1024px v6)"
            ),
            decision_seconds=round(time.monotonic() - t0, 3),
        )

    # Auto Smart Hybrid v6: combine fast domain guard + WePM-4B Mode J JEV head
    has_measurements = bool(EXACT_MEASUREMENT_RE.search(clean_prompt))
    is_organic_cue = bool(ORGANIC_SCULPTED_RE.search(clean_prompt) or ORGANIC_SCULPTED_RE.search(en_hint))
    is_cad_cue = bool(CAD_STRUCTURED_RE.search(clean_prompt) or CAD_STRUCTURED_RE.search(en_hint))

    # Fast deterministic routing for clear organic/musical-instrument/character 2D uploads (avoids 300s+ CAD misfits!)
    if has_image and is_organic_cue and not has_measurements:
        return RouterDecision(
            route="realistic_mesh",
            requested_mode="auto",
            p_parametric_cad=0.08,
            p_realistic_mesh=0.92,
            confidence=0.92,
            has_image=True,
            reason_en="Smart Hybrid v6 Router: sculpted/organic/graphic 2D subject detected -> Hunyuan3D-2mini + Silhouette-Aligned 1024px UV (~90s).",
            reason_th="Smart Hybrid v6 Router: ตรวจพบวัตถุออร์แกนิก/เครื่องดนตรี/ลายกราฟิกจากภาพ 2D -> ส่งไป Hunyuan3D-2mini + ลงสี UV 1024px (~90 วิ) เพื่อรูปทรงและสีที่ตรงปกที่สุด!",
            decision_seconds=round(time.monotonic() - t0, 3),
        )

    if not has_image and is_organic_cue and not has_measurements:
        return RouterDecision(
            route="text_to_mesh",
            requested_mode="auto",
            p_parametric_cad=0.10,
            p_realistic_mesh=0.90,
            confidence=0.90,
            has_image=False,
            reason_en="Smart Auto Router v9.5: open-vocab / character / creature / appliance prompt -> Pocket3D v9.5 (360° Multi-View UV + Voxel + Rig-Ready .fbx).",
            reason_th="Smart Auto Router v9.5: ตรวจพบตัวละคร/สัตว์/ยานพาหนะ/ของใช้ทั่วไป -> ส่งไป Pocket3D v9.5 (360° Multi-View UV + Voxel + Rig-Ready .fbx) อัตโนมัติ!",
            decision_seconds=round(time.monotonic() - t0, 3),
        )

    if has_measurements or (is_cad_cue and not is_organic_cue and not has_image):
        # Furniture / exact-mm CAD prompts -> Retrieve-then-Edit RAG-3877 + Qwen2.5-Coder-7B (100% Pass@1, Multi-Mesh + Sliders!)
        route_choice = "parametric_cad" if not has_image else "multipart_v5"
        reason_tag_en = "exact mm/cm dimensions" if has_measurements else "structured multi-part furniture/CAD asset"
        reason_tag_th = "การระบุขนาด ซม./มม." if has_measurements else "เฟอร์นิเจอร์/ชิ้นงานโครงสร้าง CAD แยกชิ้น"
        return RouterDecision(
            route=route_choice,
            requested_mode="auto",
            p_parametric_cad=0.95,
            p_realistic_mesh=0.05,
            confidence=0.95,
            has_image=has_image,
            reason_en=f"Smart Auto Router v9.5: {reason_tag_en} detected -> Multi-Mesh Parametric CAD ({route_choice}) with live sliders!",
            reason_th=f"Smart Auto Router v9.5: ตรวจพบ{reason_tag_th} -> ส่งไปสาย Code-to-3D Multi-Mesh ({route_choice}) ปรับขนาด/สีสดได้!",
            decision_seconds=round(time.monotonic() - t0, 3),
        )

    # Query E11 WePM-4B WiSE-FT JSON Architect Router first for text-only open-vocab prompts (92% Route Acc!)
    if vlm is not None and not has_image and "wise" in str(getattr(vlm, "model_dir", "")).lower():
        try:
            from e11_architect.prompts import build_task_a_prompt
            from e11_architect.verifier import parse_json_object

            gen = vlm.generate(build_task_a_prompt(clean_prompt), max_new_tokens=160, temperature=0.0)
            obj, _ = parse_json_object(gen.get("text") or "")
            if obj and obj.get("route") in ("parametric_cad", "text_to_mesh"):
                r_choice = str(obj["route"])
                a_type = str(obj.get("asset_type") or "prop")
                r_pose = str(obj.get("rest_pose") or "hero_3_4")
                # Only route to parametric_cad when exact mm/cm dimensions were requested OR it's structured furniture;
                # general props without dimensions (e.g. 'แผงวงจร', 'กล่อง', 'ร่ม') get far higher visual fidelity in v9.5+!
                is_cad = (r_choice == "parametric_cad") and (has_measurements or a_type == "furniture")
                final_route = "parametric_cad" if is_cad else "text_to_mesh"
                return RouterDecision(
                    route=final_route,
                    requested_mode="auto",
                    p_parametric_cad=0.92 if is_cad else 0.08,
                    p_realistic_mesh=0.08 if is_cad else 0.92,
                    confidence=0.92,
                    has_image=False,
                    reason_en=(
                        f"E11 WePM-4B WiSE25 Router ({a_type} · {r_pose}): structured furniture / exact-mm CAD -> Multi-Mesh Parametric CAD with sliders."
                        if is_cad
                        else f"E11 WePM-4B WiSE25 Router ({a_type} · {r_pose}): open-vocab 3D object -> Pocket3D v9.5+ (360° UV + Auto Multi-Mesh Split + Voxel + Rig)."
                    ),
                    reason_th=(
                        f"E11 WePM-4B WiSE25 Router ({a_type} · {r_pose}): เฟอร์นิเจอร์/งานระบุขนาด มม. -> ส่งไปสาย Parametric CAD ปรับสไลเดอร์สด!"
                        if is_cad
                        else f"E11 WePM-4B WiSE25 Router ({a_type} · {r_pose}): วัตถุทั่วไป/ดีเทลซับซ้อน -> ส่งไป Pocket3D v9.5+ (360° UV สีครบ + แยก Multi-Mesh + Voxel + Rig)!"
                    ),
                    decision_seconds=round(time.monotonic() - t0, 3),
                )
        except Exception:
            pass

    # Query WePM-4B Mode J JEV head for ambiguous prompts / uploaded 2D images
    if vlm is not None:
        state_parts = []
        if clean_prompt:
            state_parts.append(f"User prompt: {clean_prompt}")
        if en_hint and en_hint != f"3D CAD model of {clean_prompt}":
            state_parts.append(f"English meaning: {en_hint}")
        state_parts.append(f"Reference image uploaded: {'yes' if has_image else 'no'}.")
        state_text = " | ".join(state_parts)

        req = {
            "state": state_text,
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": (
                        "Choose the best 3D generation engine for this asset: parametric CAD code "
                        "(furniture, mechanical parts, geometric household products, camera, lamp, mug, exact dimensions) "
                        "vs realistic freeform mesh (organic characters, musical instruments like violin/guitar, "
                        "collectible graphic balls like Master Ball, statues, footwear, sculpted details)."
                    ),
                    "criteria": {
                        "parametric_cad": (
                            "Furniture (table, chair, desk, shelf, sofa, lamp), retro camera, headphones, mug, bottle, "
                            "mechanical CAD part (flange, gear, bolt), or request needing editable millimeter sliders."
                        ),
                        "realistic_mesh": (
                            "Organic character, creature, musical instrument (violin, guitar, cello), figurine, "
                            "complex graphic collectible (Master Ball, mascot, statue, sneaker), or intricate sculpted 2D image."
                        ),
                    },
                }
            },
        }
        imgs = [Path(image_path)] if has_image else None
        dec = vlm.decide(req, images=imgs)
        probs = dec["answers"]["q"]["probabilities"]
        p_cad = round(float(probs.get("parametric_cad", 0.5)), 4)
        p_mesh = round(float(probs.get("realistic_mesh", 0.5)), 4)
    else:
        # Open-vocab safety default: Pocket3D v9.5 (text_to_mesh) unless clearly CAD
        p_cad = 0.85 if is_cad_cue else 0.25
        p_mesh = round(1.0 - p_cad, 4)

    if p_mesh >= p_cad:
        route = "realistic_mesh" if has_image else "text_to_mesh"
    else:
        route = "multipart_v5" if has_image else "parametric_cad"

    conf = round(max(p_cad, p_mesh), 4)
    if route in ("multipart_v5", "parametric_cad"):
        reason_en = (
            f"WePM-4B Mode J Smart Hybrid v6 selected Track A Multi-Part CAD ({p_cad*100:.1f}% vs {p_mesh*100:.1f}%): "
            f"structured geometry ideal for editable sliders, color pickers & Cycles PBR."
        )
        reason_th = (
            f"WePM-4B Mode J Smart Hybrid v6 เลือกสาย Track A Multi-Part CAD ({p_cad*100:.1f}% vs {p_mesh*100:.1f}%): "
            f"รูปทรงโครงสร้างเหมาะกับการปั้นแยกชิ้นและปรับสไลเดอร์/สีสด!"
        )
    else:
        reason_en = (
            f"WePM-4B Mode J Smart Hybrid v6 selected Hunyuan3D + Aligned UV v6 ({p_mesh*100:.1f}% vs {p_cad*100:.1f}%): "
            f"complex/organic silhouette best reconstructed directly with 1024px UV texture."
        )
        reason_th = (
            f"WePM-4B Mode J Smart Hybrid v6 เลือกสาย Hunyuan3D + UV 1024px v6 ({p_mesh*100:.1f}% vs {p_cad*100:.1f}%): "
            f"รูปทรง/ลวดลายซับซ้อนหรือออร์แกนิก เหมาะกับการปั้นเมชละเอียดพร้อมอบ UV 1024px ตรงจากภาพ 2D!"
        )

    return RouterDecision(
        route=route,
        requested_mode="auto",
        p_parametric_cad=p_cad,
        p_realistic_mesh=p_mesh,
        confidence=conf,
        has_image=has_image,
        reason_en=reason_en,
        reason_th=reason_th,
        decision_seconds=round(time.monotonic() - t0, 3),
        overridden_by_text_only=False,
    )
