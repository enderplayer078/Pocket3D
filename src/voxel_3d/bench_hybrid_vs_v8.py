"""E10 Head-to-Head Proof: Blind 7B Text->Code (`v8-GRPO`) vs Hybrid Local Diffusion (`Z-Image-Turbo -> Hunyuan3D-2mini -> UV v6.4 + Direct Voxel 96^3`).

Runs 100% locally on MacBook Air M4 16 GB (0 Colab Units) on 6 hard E09 prompts where
Blind 7B Text->Code failed (`biplane`, `elephant`, `vespa`, `trumpet`, `ramen_bowl`,
and Pure Thai `cactus_pot`), rendering a 4-column Cycles comparison sheet!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))
os.environ.setdefault("HY3DGEN_MODELS", str(ROOT / "models"))

# Ensure src/ precedes script directory so `src/verifier` isn't shadowed by `src/voxel_3d/verifier.py`
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from src.mesh_3d.text_to_3d_pipeline import run_text_to_3d


HARD_6_SPECS = [
    ("eval_09_biplane", "en"),
    ("eval_04_elephant", "en"),
    ("eval_10_vespa", "en"),
    ("eval_12_trumpet", "en"),
    ("eval_17_ramen_bowl", "en"),
    ("eval_20_cactus_pot", "th"),  # Pure Thai test!
]


def _fit_tile(img_path: Path | None, size: int, header: str, missing_text: str = "FAIL (No GLB)") -> Image.Image:
    tile = Image.new("RGB", (size, size + 24), (24, 28, 36))
    draw = ImageDraw.Draw(tile)
    draw.text((8, 5), header[:44], fill=(242, 245, 250))
    if img_path and img_path.is_file():
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (235, 238, 242))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        tile.paste(canvas, (0, 24))
    else:
        body = Image.new("RGB", (size, size), (42, 34, 38))
        d2 = ImageDraw.Draw(body)
        d2.text((size // 4, size // 2 - 8), missing_text, fill=(235, 110, 110))
        tile.paste(body, (0, 24))
    return tile


def main() -> None:
    eval_items = {it["id"]: it for it in json.loads((ROOT / "data/pocketvoxel_v7/eval_20_open_vocab.json").read_text())}
    out_root = ROOT / "results" / "e10_hybrid_diffusion_vs_v8"
    out_root.mkdir(parents=True, exist_ok=True)
    mesh_py = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
    bpy_py = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

    summary_rows: list[dict[str, Any]] = []
    mesh_manifest: list[dict[str, Any]] = []
    voxel_manifest: list[dict[str, Any]] = []

    env = dict(os.environ)
    env["HF_HOME"] = str(ROOT / "cache" / "hf")

    for idx, (eid, lang) in enumerate(HARD_6_SPECS, 1):
        item = eval_items[eid]
        prompt = item[lang]
        item_dir = out_root / eid
        item_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        print(f"\n[{idx}/6] Running Hybrid Pipeline on {eid} ({lang})...", flush=True)

        res = run_text_to_3d(
            prompt=prompt,
            out_dir=item_dir,
            item_id=eid,
            engine="aligned_uv",
            img_size=512,
            steps=8,
            seed=42,
        )
        vox_glb = item_dir / "glb" / f"{eid}_voxel96.glb"
        vox_stats: dict[str, Any] = {}
        if res.get("ok") and res.get("best_glb_path"):
            p_vox = subprocess.run(
                [
                    str(mesh_py), "-u", str(ROOT / "src/voxel_3d/mesh_to_voxel.py"),
                    "--in-glb", str(res["best_glb_path"]),
                    "--out-glb", str(vox_glb),
                    "--res", "96",
                    "--n-colors", "48",
                ],
                capture_output=True, text=True, timeout=120, env=env,
            )
            for ln in p_vox.stdout.splitlines():
                if ln.startswith("__MESH_TO_VOXEL__"):
                    vox_stats = json.loads(ln[len("__MESH_TO_VOXEL__"):])
            mesh_manifest.append({"slug": f"{eid}_mesh", "label": f"{eid[8:]} Mesh", "glb": res["best_glb_path"]})
            if vox_glb.is_file():
                voxel_manifest.append({"slug": f"{eid}_vox96", "label": f"{eid[8:]} Voxel96", "glb": str(vox_glb)})

        dt = round(time.monotonic() - t0, 1)
        row = {
            "id": eid,
            "lang": lang,
            "ok": bool(res.get("ok")),
            "total_seconds": dt,
            "peak_memory_gib": res.get("peak_memory_gib"),
            "ref_image": res.get("ref_image_path"),
            "mesh_glb": res.get("best_glb_path"),
            "mesh_4view": res.get("best_render_path"),
            "voxel_glb": str(vox_glb) if vox_glb.is_file() else None,
            "voxel_stats": vox_stats,
            "error": res.get("error"),
        }
        summary_rows.append(row)
        print(
            f"  -> {eid}: ok={row['ok']} | total={dt}s | peak={row['peak_memory_gib']} GiB | "
            f"vox={vox_stats.get('occupied_voxels', 0)} ({vox_stats.get('voxelize_seconds', 0)}s)",
            flush=True,
        )

    # Render clean Cycles AgX iso shots for both Mesh & Voxel96 using exact same studio camera!
    all_render_manifest = mesh_manifest + voxel_manifest
    manifest_p = out_root / "cycles_manifest.json"
    manifest_p.write_text(json.dumps(all_render_manifest, indent=2), encoding="utf-8")
    subprocess.run(
        [str(bpy_py), str(ROOT / "src/voxel_3d/render_studio.py"), str(manifest_p), str(out_root / "all_hybrid_raw.png"), "6"],
        check=True,
    )

    # Assemble 4-column x 6-row Side-by-Side Comparison Sheet:
    # Col 1: v8-GRPO (Blind 7B) | Col 2: Z-Image-Turbo 2D Ref | Col 3: Hybrid Mesh (UV v6.4) | Col 4: Hybrid Direct Voxel 96^3
    tile_sz = 320
    grid = Image.new("RGB", (tile_sz * 4, (tile_sz + 24) * len(HARD_6_SPECS)), (18, 20, 26))
    for ri, (eid, lang) in enumerate(HARD_6_SPECS):
        v8_dir = ROOT / ("results/e09_v8_grpo_7b_5obj_th" if lang == "th" else "results/e08_open_vocab_v8_grpo_7b_en")
        v8_img = v8_dir / f"{eid}_iso.png"
        ref_img = out_root / eid / "shaded_ref.png"
        mesh_img = out_root / f"{eid}_mesh_iso.png"
        vox_img = out_root / f"{eid}_vox96_iso.png"

        tag = f"{eid[8:]} ({lang.upper()})"
        c1 = _fit_tile(v8_img if v8_img.is_file() else None, tile_sz, f"1. v8-GRPO 7B Blind | {tag}")
        c2 = _fit_tile(ref_img if ref_img.is_file() else None, tile_sz, f"2. Z-Image-Turbo 2D | {tag}")
        c3 = _fit_tile(mesh_img if mesh_img.is_file() else None, tile_sz, f"3. Hybrid Mesh UV v6 | {tag}")
        c4 = _fit_tile(vox_img if vox_img.is_file() else None, tile_sz, f"4. Hybrid Voxel 96^3 | {tag}")

        y0 = ri * (tile_sz + 24)
        for ci, im in enumerate((c1, c2, c3, c4)):
            grid.paste(im, (ci * tile_sz, y0))

    comp_png = out_root / "e10_side_by_side_comparison.png"
    grid.save(comp_png)
    (out_root / "summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED 4-COLUMN COMPARISON -> {comp_png}", flush=True)


if __name__ == "__main__":
    main()
