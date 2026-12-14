"""Live Studio v7 Bridge for PocketVoxel (Instant 32^3 / 64^3 / 128^3 / 256^3 Live Rebuild + Sliders).

Connects `src/voxel_3d/pocket_voxel.py`, `src/voxel_3d/verifier.py`, and `src/voxel_3d/iconic_catalog.py`
directly into `src/studio/live_backend.py` & `web/serve.py` with zero Blender overhead!
"""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any

from src.voxel_3d.iconic_catalog_v8 import ALL_ICONIC_V8_RECIPES
from src.voxel_3d.iconic_catalog import _substitute_params
from src.voxel_3d.pocket_voxel import extract_params_from_code
from src.voxel_3d.verifier import evaluate_pocketvoxel_code


_VOXEL_CODE_RE = re.compile(
    r"def\s+build\s*\(\s*v\b|v\.(?:superquadric|superfrustum|sphere|ellipsoid|box|cyl|cone|torus|tube)\s*\("
)


def is_pocketvoxel_code(code: str) -> bool:
    return bool(_VOXEL_CODE_RE.search(code or ""))


def extract_voxel_ui_params(code: str) -> list[dict[str, Any]]:
    """Return parameter descriptors matching `web/js/live_studio.js` slider & color-picker schema."""
    raw = extract_params_from_code(code)
    out: list[dict[str, Any]] = []
    for k, val in raw.items():
        nice = k.replace("col_", "").replace("_", " ").title()
        if isinstance(val, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", val.strip()):
            out.append({
                "id": k,
                "group": nice,
                "label": nice,
                "kind": "color",
                "value": val.strip().upper(),
            })
        elif isinstance(val, (int, float)):
            is_int = isinstance(val, int)
            v_f = float(val)
            lo = max(0.05, round(v_f * 0.55, 2))
            hi = round(max(v_f * 1.45, lo + 0.2), 2)
            step = 1 if is_int else 0.02
            out.append({
                "id": k,
                "group": "Proportion",
                "label": nice,
                "kind": "number",
                "value": val,
                "min": int(lo) if is_int else lo,
                "max": int(hi) if is_int else hi,
                "step": step,
                "is_int": is_int,
            })
    return out


def apply_voxel_ui_overrides(code: str, overrides: dict[str, Any] | None) -> str:
    if not overrides:
        return code
    return _substitute_params(code, overrides)


def compile_pocketvoxel_to_live_glb(
    code: str,
    *,
    cache_dir: Path,
    web_dir: Path,
    res: int = 128,
) -> dict[str, Any]:
    """Compile PocketVoxel Python code directly to `.glb` at 32/64/128/256^3 in pure NumPy."""
    res_clean = res if res in (32, 64, 128, 256) else 128
    t0 = time.monotonic()
    rep, canvas = evaluate_pocketvoxel_code(code, res=res_clean)
    if not rep.compiled or canvas is None:
        return {"ok": False, "error": rep.error or "PocketVoxel compile failed", "is_voxel": True, "voxel_res": res_clean}

    mesh, mstats = canvas.to_culled_greedy_trimesh(scale_m=0.35)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fn = f"pvox_{res_clean}_{uuid.uuid4().hex[:8]}.glb"
    glb_path = cache_dir / fn
    mesh.export(str(glb_path))

    # Keep cache tidy (max 40 files)
    glbs = sorted(cache_dir.glob("pvox_*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in glbs[40:]:
        old.unlink(missing_ok=True)

    ext_mm = [round(float(x) * 1000.0, 1) for x in (mesh.bounds[1] - mesh.bounds[0])]
    rel = glb_path.relative_to(web_dir)
    total_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "is_voxel": True,
        "voxel_res": res_clean,
        "build_ms": total_ms,
        "mesh_count": int(rep.n_calls),
        "faces": int(mstats["triangles"]),
        "occupied_voxels": int(mstats["occupied_voxels"]),
        "greedy_quads": int(mstats["greedy_quads"]),
        "extents_mm": ext_mm,
        "glb_url": f"./{rel.as_posix()}?t={int(time.time() * 1000)}",
        "audit": rep.to_dict(),
    }


def get_pocketvoxel_presets() -> list[dict[str, Any]]:
    """Return curated PocketVoxel v8 presets (Toys, Living Creatures, Vehicles, Instruments, Architecture)."""
    featured_ids = [
        ("master_ball", "v8 Voxel · Master Ball (128³)", "v8 Voxel · มาสเตอร์บอล (128³)"),
        ("panda_bear", "v8 Voxel · Giant Panda & Bamboo", "v8 Voxel · แพนด้ายักษ์ถือไผ่"),
        ("orange_cat", "v8 Voxel · Orange Tabby Cat", "v8 Voxel · แมวส้มลายสลิด"),
        ("baby_dragon", "v8 Voxel · Baby Fire Dragon", "v8 Voxel · มังกรน้อยสีแดง"),
        ("propeller_helicopter", "v8 Voxel · Rescue Helicopter", "v8 Voxel · เฮลิคอปเตอร์กู้ภัย"),
        ("golden_crown", "v8 Voxel · Royal Golden Crown", "v8 Voxel · มงกุฎพระราชาสีทอง"),
        ("mushroom_house", "v8 Voxel · Fairy Mushroom House", "v8 Voxel · บ้านเห็ดแฟนตาซี"),
        ("arcade_cabinet", "v8 Voxel · Retro Arcade Cabinet", "v8 Voxel · ตู้เกมอาเขตเรโทร"),
        ("cheeseburger", "v8 Voxel · Gourmet Cheeseburger", "v8 Voxel · ชีสเบอร์เกอร์"),
        ("brass_saxophone", "v8 Voxel · Golden Saxophone", "v8 Voxel · แซกโซโฟนทองเหลือง"),
        ("shiba_dog", "v8 Voxel · Shiba Inu Puppy", "v8 Voxel · น้องหมาชิบะอินุ"),
        ("cute_robot", "v8 Voxel · Retro Toy Robot", "v8 Voxel · หุ่นยนต์เรโทร"),
        ("classical_violin", "v8 Voxel · Classical Violin", "v8 Voxel · ไวโอลินไม้"),
        ("sports_car", "v8 Voxel · Red Sports Car", "v8 Voxel · รถสปอร์ตสีแดง"),
        ("space_rocket", "v8 Voxel · Space Rocket", "v8 Voxel · จรวดอวกาศ"),
        ("birthday_cake", "v8 Voxel · Birthday Cake", "v8 Voxel · เค้กวันเกิด"),
        ("potted_bonsai", "v8 Voxel · Sakura Bonsai", "v8 Voxel · บอนไซซากุระ"),
        ("torii_gate", "v8 Voxel · Japanese Torii Gate", "v8 Voxel · เสาโทริอิญี่ปุ่น"),
    ]
    by_id = {r["id"]: r for r in ALL_ICONIC_V8_RECIPES}
    out = []
    for rid, name_en, name_th in featured_ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        code = rec["code"].strip()
        out.append({
            "id": f"pvox-{rid}",
            "name_en": name_en,
            "name_th": name_th,
            "family": f"PocketVoxel v7 · {rec['domain'].replace('_', ' ').title()}",
            "category": "pocketvoxel_v7",
            "is_voxel": True,
            "desc_en": f"{rec['en']} Switch 32³/64³/128³/256³ live & customize colors in ~40–200ms!",
            "desc_th": f"{rec['th']} — สลับความละเอียด 32³/64³/128³/256³ และเปลี่ยนสีสดได้ใน 40–200ms!",
            "code": code,
            "params": extract_voxel_ui_params(code),
            "thumb_url": None,
        })
    return out
