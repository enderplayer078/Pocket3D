"""Local M4 WePM-4B VLM Captioner for Top Visually-Verified SuperFit Toys4K / Objaverse Assemblies.

Renders crisp 2x2 studio sheets (`fast_render.py`, ~25ms) and uses local 4-bit MLX
`WePocketModel1.0-4B-MLX` (~3.8 GiB RAM, 0 Colab Units) to generate concise, grounded
1-sentence visual descriptions naming actual visible colors & sub-parts!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/Volumes/A/AI Workshop II/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.local_vlm.wepm_client import PocketVLM
from src.voxel_3d.fast_render import render_2x2_grid
from src.voxel_3d.pocket_voxel import execute_pocketvoxel_code, strip_code_fences


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="Number of top Toys4K EN assemblies to caption with WePM-4B")
    ap.add_argument("--min-vis", type=float, default=0.25)
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "WePocketModel1.0-4B-MLX"))
    args = ap.parse_args()

    v7_dir = ROOT / "data" / "pocketvoxel_v7"
    v8_dir = ROOT / "data" / "pocketvoxel_v8"
    audit_path = v8_dir / "v7_siglip_audit.jsonl"
    out_path = v8_dir / "wepm_vlm_captions.jsonl"

    audit_map = {}
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            audit_map[r["id"]] = r

    # Resume cleanly if captions already exist
    done_ids = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    # Load all EN superfit_toys4k rows sorted by highest SigLIP R_vis, stratified across categories!
    by_cat: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for fn in ("train.jsonl", "val.jsonl"):
        for line in (v7_dir / fn).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") != "superfit_toys4k" or r.get("lang") != "en":
                continue
            if r["id"] in done_ids:
                continue
            aud = audit_map.get(r["id"])
            if not aud or float(aud.get("r_vis", 0.0)) < args.min_vis:
                continue
            by_cat.setdefault(str(r.get("category", "object")), []).append((float(aud["r_vis"]), r))

    for c in by_cat:
        by_cat[c].sort(key=lambda x: x[0], reverse=True)

    # Round-robin pick across all categories so every Toys4K class gets rich VLM captions!
    selected: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    idx_map = {c: 0 for c in cats}
    while len(selected) < args.limit:
        progressed = False
        for c in cats:
            if idx_map[c] < len(by_cat[c]):
                selected.append(by_cat[c][idx_map[c]][1])
                idx_map[c] += 1
                progressed = True
                if len(selected) >= args.limit:
                    break
        if not progressed:
            break

    print(f"[WePM-4B VLM Captioning] Captioning {len(selected)} top Toys4K objects across {len(cats)} categories...", flush=True)
    if not selected:
        return

    t0 = time.monotonic()
    with PocketVLM(model_dir=args.model_dir, quantize_bits=4) as vlm, tempfile.TemporaryDirectory() as tmpd:
        print(f"  Loaded WePM-4B in {vlm.load_seconds}s ({vlm.peak_memory_gib()} GiB)", flush=True)
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, r in enumerate(selected, 1):
                cat_clean = str(r.get("category", "object")).replace("_", " ")
                code = strip_code_fences(r["messages"][2]["content"])
                try:
                    canvas, _ = execute_pocketvoxel_code(code, res=64, track_parts=False)
                    sheet = render_2x2_grid(canvas, tile_size=192)
                    img_p = Path(tmpd) / "view.png"
                    sheet.save(img_p)
                    prompt = (
                        f"Look at this 4-view 3D stylized voxel model of a {cat_clean}. "
                        f"Write ONE concise descriptive English sentence (18-32 words) describing its visible shape, "
                        f"distinct body parts, and exact main colors. Do not mention 'four views' or 'image'."
                    )
                    res = vlm.generate(prompt, images=[img_p], max_new_tokens=64, temperature=0.0)
                    cap = " ".join((res.get("text") or "").strip().split())
                    if len(cap) >= 12 and "four view" not in cap.lower():
                        fh.write(json.dumps({"id": r["id"], "category": r["category"], "caption": cap}, ensure_ascii=False) + "\n")
                        fh.flush()
                except Exception as exc:
                    print(f"  [Warn] {r['id']}: {exc}", flush=True)
                if idx % 20 == 0 or idx == len(selected):
                    el = time.monotonic() - t0
                    print(f"  ... {idx}/{len(selected)} captioned ({el:.1f}s, {el/idx:.2f}s/obj, peak={vlm.peak_memory_gib()} GiB)", flush=True)


if __name__ == "__main__":
    main()
