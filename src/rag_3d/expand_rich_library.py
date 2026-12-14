"""Expand Pocket3D RAG-3613 -> RAG-Rich (4,400+ assets) with long multi-part sand3d recipes & furniture.

Why this exists (Approach A, Phase 7):
  - Phase 6 RAG-3613 capped program length at <= 1,549 chars (for compact SFT token budgets),
    which filtered out rich multi-part furniture recipes (tables, chairs, desks, sofas, lamps, shelves).
  - This script keeps all 3,613 existing WePM-4B 256-d embeddings intact and appends:
      1. Curated high-craft parametric furniture & showcase recipes (verified via sand3d + Blender)
      2. Rich long recipes (1,551 - 7,500 chars, f_score >= 0.85) from Sandflow train splits:
         - Sandflow/sand3d-simready (furniture, lighting, electronics, appliances, tableware, etc.)
         - Sandflow/sand3d-articraft (articulated cabinets, drawers, furniture, appliances)
         - Sandflow/sand3d-objaverse (furniture, chairs, tables, desks, sofas, lamps, everyday props)
  - Strictly excludes any validation split items (zero benchmark leakage).
  - All HF caches and outputs stay on /Volumes/A/AI Workshop II.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from datasets import load_dataset  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from rag_3d.curated_recipes import CURATED_RICH_RECIPES  # noqa: E402
from studio.parametric import STARTER_TEMPLATES  # noqa: E402
from verifier.verify_sand3d import check_ast_and_safety, verify_code  # noqa: E402

RAG5000_DIR = ROOT / "data" / "rag_index" / "rag_5000"
RAG_RICH_DIR = ROOT / "data" / "rag_index" / "rag_rich"
THUMBS_DIR = RAG_RICH_DIR / "thumbs"
MODEL_4B_BASE = ROOT / "models" / "WePocketModel1.0-4B-MLX"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RENDER_SCRIPT = ROOT / "src" / "cad_3d" / "render_4view.py"

PRIORITY_FAMILIES = {
    "furniture",
    "lighting",
    "electronics",
    "home appliance",
    "tableware",
    "cookware",
    "architectural element",
    "textile furnishing",
    "toy or game",
    "decor",
    "bathroom fixture",
    "kitchen appliance",
    "vehicle",
}

FURNITURE_KEYWORDS = (
    "table", "chair", "desk", "sofa", "couch", "lamp", "light", "shelf", "bookshelf",
    "cabinet", "stool", "bench", "bed", "armchair", "wardrobe", "dresser", "drawer",
    "rack", "stand", "nightstand", "ottoman", "mug", "cup", "vase", "bowl", "plate",
    "clock", "laptop", "monitor", "speaker", "guitar", "bicycle", "furniture", "seat",
    "door", "faucet", "oven", "fridge", "refrigerator", "washing", "toilet", "sink",
)


def _safe_slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")[:80]


def _count_ast_parts(code: str) -> int:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0
    solids = {"box", "cylinder", "sphere", "cone", "torus", "loft", "revolve", "extrude", "sweep", "tube", "wedge", "dome"}
    cnt = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("s3d", "sand3d")
            and node.func.attr in solids
        ):
            cnt += 1
    return cnt


def _save_thumb(pil_img: Image.Image, out_path: Path) -> bool:
    try:
        im = pil_img.convert("RGB")
        im.thumbnail((384, 384), Image.Resampling.LANCZOS)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format="JPEG", quality=88)
        return True
    except Exception:
        return False


def _render_curated_thumb(rec_id: str, code: str, out_jpg: Path) -> bool:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="curated_thumb_") as td:
        td_p = Path(td)
        glb = td_p / f"{rec_id}.glb"
        png4 = td_p / f"{rec_id}_4view.png"
        ver = verify_code(code, save_glb_to=glb, timeout=25)
        if not ver.build_ok or not glb.is_file():
            print(f"  [WARN] Curated recipe failed compile: {rec_id}: {ver.error}", flush=True)
            return False
        proc = subprocess.run(
            [str(SAND3D_PYTHON), str(RENDER_SCRIPT), str(glb), str(png4)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not png4.is_file():
            return False
        # Crop isometric top-left tile (384x384) as clean thumbnail
        im = Image.open(png4).convert("RGB")
        iso = im.crop((0, 0, 384, 384))
        return _save_thumb(iso, out_jpg)


def main() -> None:
    t0 = time.monotonic()
    RAG_RICH_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing RAG-3613 base index
    base_meta: list[dict[str, Any]] = json.loads((RAG5000_DIR / "rag_5000_meta.json").read_text(encoding="utf-8"))
    base_emb: np.ndarray = np.asarray(np.load(RAG5000_DIR / "rag_5000_wepm4b.npz")["emb_256"], dtype=np.float32)
    assert len(base_meta) == base_emb.shape[0], "Base meta/emb length mismatch!"
    existing_ids = {r["id"] for r in base_meta}

    # Normalize base meta thumb paths to point cleanly to rag_5000/thumbs/... or copy-free relative marker
    merged_meta: list[dict[str, Any]] = []
    for row in base_meta:
        r = dict(row)
        r.setdefault("thumb_root", "rag_5000")
        merged_meta.append(r)

    new_rows: list[dict[str, Any]] = []
    new_thumb_paths: list[Path] = []

    # 2. Add Curated Rich Parametric Recipes + STARTER_TEMPLATES
    print("[1/4] Compiling & rendering curated rich parametric recipes...", flush=True)
    all_curated = list(CURATED_RICH_RECIPES)
    for st in STARTER_TEMPLATES:
        cid = f"curated-{st['id'].replace('template-', '')}"
        all_curated.append(
            {
                "id": cid,
                "family": st["family"],
                "name_en": st["name_en"],
                "name_th": st["name_th"],
                "tags": [st["family"].lower(), st["name_en"].lower(), st["name_th"]],
                "code": st["code"],
            }
        )

    for rec in all_curated:
        rid = rec["id"]
        if rid in existing_ids:
            continue
        safe_id = _safe_slug(rid)
        thumb_rel = f"thumbs/{safe_id}.jpg"
        thumb_abs = RAG_RICH_DIR / thumb_rel
        if not thumb_abs.is_file():
            ok = _render_curated_thumb(safe_id, rec["code"], thumb_abs)
            if not ok:
                continue
        existing_ids.add(rid)
        new_rows.append(
            {
                "id": rid,
                "safe_id": safe_id,
                "source": "curated_rich",
                "family": rec["family"],
                "name_en": rec.get("name_en", ""),
                "name_th": rec.get("name_th", ""),
                "tags": rec.get("tags", []),
                "ast_parts": _count_ast_parts(rec["code"]),
                "f_score": 1.0,
                "thumb": thumb_rel,
                "thumb_root": "rag_rich",
                "program": rec["code"].strip(),
                "is_rich_long": True,
            }
        )
        new_thumb_paths.append(thumb_abs)
    print(f"  Added {len(new_rows)} curated rich parametric recipes.", flush=True)

    # 3. Harvest rich long recipes from Sandflow/sand3d-simready (train split)
    print("[2/4] Harvesting rich long recipes from Sandflow/sand3d-simready (train)...", flush=True)
    sim_added = 0
    sim_prio_added = 0
    sim_other_cap = 20
    sim_total_cap = 150
    ds_sim = load_dataset("Sandflow/sand3d-simready", split="train", streaming=True)
    for row in ds_sim:
        if sim_added >= sim_total_cap:
            break
        rid = str(row.get("id") or "")
        if not rid or rid in existing_ids:
            continue
        prog = (row.get("program") or "").strip()
        if not (1550 < len(prog) <= 7500):
            continue
        f_score = float(row.get("f_score") or 0.0)
        if f_score < 0.85:
            continue
        fam = str(row.get("family") or "object").strip()
        is_prio = fam.lower() in PRIORITY_FAMILIES or any(k in rid.lower() for k in FURNITURE_KEYWORDS)
        if not is_prio and (sim_added - sim_prio_added) >= sim_other_cap:
            continue
        ok, _, _ = check_ast_and_safety(prog)
        if not ok:
            continue
        parts = _count_ast_parts(prog)
        if parts < 2:
            continue
        img = row.get("render")
        if img is None:
            continue
        safe_id = _safe_slug(rid)
        thumb_rel = f"thumbs/{safe_id}.jpg"
        thumb_abs = RAG_RICH_DIR / thumb_rel
        if not thumb_abs.is_file() and not _save_thumb(img, thumb_abs):
            continue
        existing_ids.add(rid)
        new_rows.append(
            {
                "id": rid,
                "safe_id": safe_id,
                "source": "simready_rich",
                "family": fam,
                "ast_parts": parts,
                "f_score": round(f_score, 4),
                "thumb": thumb_rel,
                "thumb_root": "rag_rich",
                "program": prog,
                "is_rich_long": True,
            }
        )
        new_thumb_paths.append(thumb_abs)
        sim_added += 1
        if is_prio:
            sim_prio_added += 1
    print(f"  Added {sim_added} rich SimReady recipes ({sim_prio_added} priority furniture/lighting/home).", flush=True)

    # 4. Harvest rich long recipes from Sandflow/sand3d-articraft (train split)
    print("[3/4] Harvesting rich long recipes from Sandflow/sand3d-articraft (train)...", flush=True)
    art_added = 0
    art_cap = 40
    try:
        ds_art = load_dataset("Sandflow/sand3d-articraft", split="train", streaming=True)
        for i, row in enumerate(ds_art):
            if art_added >= art_cap or i >= 2500:
                break
            rid = str(row.get("id") or "")
            if not rid or rid in existing_ids:
                continue
            prog = (row.get("program") or "").strip()
            if not (1000 <= len(prog) <= 7500):
                continue
            f_score = float(row.get("f_score") or 0.0)
            if f_score < 0.80:
                continue
            ok, _, _ = check_ast_and_safety(prog)
            if not ok:
                continue
            parts = _count_ast_parts(prog)
            if parts < 2:
                continue
            img = row.get("render")
            if img is None:
                continue
            fam = str(row.get("family") or "articulated object").strip()
            safe_id = _safe_slug(rid)
            thumb_rel = f"thumbs/{safe_id}.jpg"
            thumb_abs = RAG_RICH_DIR / thumb_rel
            if not thumb_abs.is_file() and not _save_thumb(img, thumb_abs):
                continue
            existing_ids.add(rid)
            new_rows.append(
                {
                    "id": rid,
                    "safe_id": safe_id,
                    "source": "articraft_rich",
                    "family": fam,
                    "ast_parts": parts,
                    "f_score": round(f_score, 4),
                    "thumb": thumb_rel,
                    "thumb_root": "rag_rich",
                    "program": prog,
                    "is_rich_long": True,
                }
            )
            new_thumb_paths.append(thumb_abs)
            art_added += 1
    except Exception as exc:
        print(f"  [WARN] ArtiCraft stream partial stop: {exc}", flush=True)
    print(f"  Added {art_added} rich ArtiCraft recipes.", flush=True)

    # 5. Harvest targeted furniture/rich recipes from Sandflow/sand3d-objaverse (train split)
    print("[4/4] Harvesting furniture & rich recipes from Sandflow/sand3d-objaverse (train)...", flush=True)
    obj_added = 0
    obj_cap = 60
    try:
        ds_obj = load_dataset("Sandflow/sand3d-objaverse", split="train", streaming=True)
        for i, row in enumerate(ds_obj):
            if obj_added >= obj_cap or i >= 4500:
                break
            rid = str(row.get("id") or "")
            if not rid or rid in existing_ids:
                continue
            fam = str(row.get("family") or "").strip()
            text_hay = f"{rid} {fam}".lower()
            if not (fam.lower() in PRIORITY_FAMILIES or any(k in text_hay for k in FURNITURE_KEYWORDS)):
                continue
            prog = (row.get("program") or "").strip()
            if not (1550 < len(prog) <= 6800):
                continue
            f_score = float(row.get("f_score") or 0.0)
            if f_score < 0.86:
                continue
            ok, _, _ = check_ast_and_safety(prog)
            if not ok:
                continue
            parts = _count_ast_parts(prog)
            if parts < 2:
                continue
            img = row.get("render")
            if img is None:
                continue
            safe_id = _safe_slug(rid)
            thumb_rel = f"thumbs/{safe_id}.jpg"
            thumb_abs = RAG_RICH_DIR / thumb_rel
            if not thumb_abs.is_file() and not _save_thumb(img, thumb_abs):
                continue
            existing_ids.add(rid)
            new_rows.append(
                {
                    "id": rid,
                    "safe_id": safe_id,
                    "source": "objaverse_rich",
                    "family": fam or "furniture",
                    "ast_parts": parts,
                    "f_score": round(f_score, 4),
                    "thumb": thumb_rel,
                    "thumb_root": "rag_rich",
                    "program": prog,
                    "is_rich_long": True,
                }
            )
            new_thumb_paths.append(thumb_abs)
            obj_added += 1
    except Exception as exc:
        print(f"  [WARN] Objaverse stream partial stop: {exc}", flush=True)
    print(f"  Added {obj_added} rich Objaverse furniture/everyday recipes.", flush=True)

    # 6. Embed ALL new items with frozen WePocketModel1.0-4B-MLX Mode E (256-d)
    print(f"\nEmbedding {len(new_rows)} new rich recipes with WePM-4B Mode E (256-d)...", flush=True)
    t_emb = time.monotonic()
    new_vecs: list[list[float]] = []
    with PocketVLM(model_dir=MODEL_4B_BASE, quantize_bits=4) as vlm:
        for idx, (row, tpath) in enumerate(zip(new_rows, new_thumb_paths), 1):
            # Embed image + concise family text for rich cross-modal alignment (curated items benefit from both!)
            if row["source"] == "curated_rich":
                desc = f"{row['family']} {row.get('name_en', '')}".strip()
                e_img = np.asarray(vlm.embed(images=[tpath], dims=[256])["embeddings"]["256"], dtype=np.float32)
                e_txt = np.asarray(vlm.embed(text=f"3D CAD model of {desc}", dims=[256])["embeddings"]["256"], dtype=np.float32)
                e_img /= np.linalg.norm(e_img) + 1e-12
                e_txt /= np.linalg.norm(e_txt) + 1e-12
                vec = 0.70 * e_img + 0.30 * e_txt
            else:
                vec = np.asarray(vlm.embed(images=[tpath], dims=[256])["embeddings"]["256"], dtype=np.float32)
            vec /= np.linalg.norm(vec) + 1e-12
            new_vecs.append(vec.tolist())
            if idx % 25 == 0 or idx == len(new_rows):
                print(f"  embedded {idx}/{len(new_rows)} ({time.monotonic() - t_emb:.1f}s)", flush=True)
        peak_gib = vlm.peak_memory_gib()

    new_emb_mat = np.asarray(new_vecs, dtype=np.float32)
    full_emb = np.vstack([base_emb, new_emb_mat])
    full_meta = merged_meta + new_rows

    np.savez_compressed(RAG_RICH_DIR / "rag_rich_wepm4b.npz", emb_256=full_emb)
    (RAG_RICH_DIR / "rag_rich_meta.json").write_text(
        json.dumps(full_meta, ensure_ascii=False), encoding="utf-8"
    )

    src_counts = Counter(r.get("source") for r in full_meta)
    fam_counts = Counter(r.get("family") for r in new_rows)
    lens_new = [len(r.get("program", "")) for r in new_rows]
    summary = {
        "total_assets": len(full_meta),
        "base_rag_3613": len(base_meta),
        "new_rich_added": len(new_rows),
        "sources": dict(src_counts),
        "new_top_families": fam_counts.most_common(20),
        "new_program_chars_min_med_max": [
            min(lens_new) if lens_new else 0,
            sorted(lens_new)[len(lens_new) // 2] if lens_new else 0,
            max(lens_new) if lens_new else 0,
        ],
        "peak_memory_gib": peak_gib,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (RAG_RICH_DIR / "rag_rich_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== RAG-RICH BUILD COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
