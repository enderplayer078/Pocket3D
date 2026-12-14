"""Approach B: Local Realistic Image-to-3D Mesh Engine Runner on Apple Silicon M4 16 GB.

Runs inside `.venvs/mesh3d` (Python 3.11 + PyTorch MPS) with ALL caches locked on `/Volumes/A/AI Workshop II/cache/`.
Supports:
  - `triposr`: stabilityai/TripoSR (feed-forward LRM, vertex-colored mesh, ~1.6 GB weights)
  - `hunyuan3d`: tencent/Hunyuan3D-2mini-turbo (0.6B Flow-Matching DiT + VAE turbo, 5 steps, ~4.0 GB fp16)

Usage:
  "/Volumes/A/AI Workshop II/.venvs/mesh3d/bin/python" src/mesh_3d/run_mesh_engine.py \
      --engine triposr --image input.png --out-glb out.glb
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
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
os.environ.setdefault("HY3DGEN_MODELS", str(ROOT / "models"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

TRIPOSR_REPO = ROOT / "models" / "TripoSR_repo"
TRIPOSR_WEIGHTS = ROOT / "models" / "TripoSR-weights"
HUNYUAN_REPO = ROOT / "models" / "Hunyuan3D_repo"
HUNYUAN_WEIGHTS = ROOT / "models" / "Hunyuan3D-2mini"


def _peak_memory_gib() -> float:
    # macOS ru_maxrss is in bytes
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    mps_gib = 0.0
    if torch.backends.mps.is_available():
        try:
            mps_gib = max(
                torch.mps.current_allocated_memory() / (1024**3),
                torch.mps.driver_allocated_memory() / (1024**3),
            )
        except Exception:
            pass
    return round(max(rss_gib, mps_gib), 3)


def _prepare_rgba_foreground(image_path: Path, *, remove_bg: bool = True, fg_ratio: float = 0.85) -> Image.Image:
    im = Image.open(image_path)
    if remove_bg:
        # Check if already has meaningful transparency
        has_alpha = im.mode == "RGBA" and np.array(im.getchannel("A")).min() < 240
        if not has_alpha:
            import rembg

            session = rembg.new_session("u2net")
            im = rembg.remove(im.convert("RGB"), session=session)
        im = im.convert("RGBA")
        # Crop tightly around non-transparent foreground and pad to square
        arr = np.asarray(im)
        alpha = arr[:, :, 3]
        ys, xs = np.where(alpha > 15)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            crop = im.crop((x0, y0, x1, y1))
            cw, ch = crop.size
            side = int(max(cw, ch) / max(fg_ratio, 0.5))
            canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
            im = canvas
        return im
    return im.convert("RGBA")


def _normalize_and_export_glb(mesh: trimesh.Trimesh, out_glb: Path, *, rotate_z_up_to_y_up: bool = False) -> dict[str, Any]:
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    if rotate_z_up_to_y_up:
        # TripoSR outputs Z-up facing +X; transform to glTF Y-up facing +Z (Blender FRONT = -Y)
        rot_x = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0])
        rot_y = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0, 1, 0])
        mesh.apply_transform(rot_y @ rot_x)
    # Center on ground plane nicely (unit scale ~0.5m) for clean Three.js & Blender 4-view inspection
    bounds = mesh.bounds
    if bounds is not None and np.all(np.isfinite(bounds)):
        ext = bounds[1] - bounds[0]
        max_dim = float(np.max(ext))
        if max_dim > 1e-6:
            scale = 0.35 / max_dim
            mesh.apply_scale(scale)
        b2 = mesh.bounds
        center_xz = (b2[0] + b2[1]) * 0.5
        mesh.apply_translation([-center_xz[0], -b2[0][1], -center_xz[2]])

    mesh.export(str(out_glb))
    loaded = trimesh.load(str(out_glb))
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        mesh_count = len(geoms)
        verts = sum(len(g.vertices) for g in geoms if hasattr(g, "vertices"))
        faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
        b = loaded.bounds
    else:
        mesh_count = 1
        verts = len(loaded.vertices)
        faces = len(loaded.faces)
        b = loaded.bounds
    extents_mm = [round(float(x) * 1000.0, 1) for x in (b[1] - b[0]).tolist()] if b is not None else []
    return {
        "glb_path": str(out_glb),
        "glb_bytes": out_glb.stat().st_size,
        "mesh_count": int(mesh_count),
        "vertices": int(verts),
        "faces": int(faces),
        "extents_mm": extents_mm,
        "watertight": bool(getattr(mesh, "is_watertight", False)),
    }


def run_triposr(
    image_path: Path,
    out_glb: Path,
    *,
    device: str = "mps",
    mc_resolution: int = 256,
    chunk_size: int = 8192,
    remove_bg: bool = True,
) -> dict[str, Any]:
    if str(TRIPOSR_REPO) not in sys.path:
        sys.path.insert(0, str(TRIPOSR_REPO))
    from tsr.system import TSR

    t0 = time.monotonic()
    dev = device
    if dev == "mps" and not torch.backends.mps.is_available():
        dev = "cpu"

    t_load = time.monotonic()
    model = TSR.from_pretrained(
        str(TRIPOSR_WEIGHTS),
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(dev)
    load_s = round(time.monotonic() - t_load, 2)

    t_prep = time.monotonic()
    rgba = _prepare_rgba_foreground(image_path, remove_bg=remove_bg, fg_ratio=0.85)
    # TripoSR expects 50% gray background composite
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    rgb_img = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))
    prep_s = round(time.monotonic() - t_prep, 2)

    t_inf = time.monotonic()
    with torch.no_grad():
        scene_codes = model([rgb_img], device=dev)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=mc_resolution)
    if dev == "mps":
        torch.mps.synchronize()
    inf_s = round(time.monotonic() - t_inf, 2)

    mesh = meshes[0]
    stats = _normalize_and_export_glb(mesh, out_glb, rotate_z_up_to_y_up=True)
    peak_gib = _peak_memory_gib()

    del model, scene_codes, meshes
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()

    return {
        "ok": True,
        "engine": "triposr",
        "device": dev,
        "mc_resolution": mc_resolution,
        "has_vertex_color": True,
        "load_seconds": load_s,
        "prep_seconds": prep_s,
        "infer_seconds": inf_s,
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_memory_gib": peak_gib,
        **stats,
    }


def run_hunyuan3d(
    image_path: Path,
    out_glb: Path,
    *,
    device: str = "mps",
    steps: int = 5,
    octree_resolution: int = 256,
    num_chunks: int = 12000,
    remove_bg: bool = True,
) -> dict[str, Any]:
    if str(HUNYUAN_REPO) not in sys.path:
        sys.path.insert(0, str(HUNYUAN_REPO))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    t0 = time.monotonic()
    dev = device
    if dev == "mps" and not torch.backends.mps.is_available():
        dev = "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32

    t_load = time.monotonic()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(HUNYUAN_WEIGHTS),
        subfolder="hunyuan3d-dit-v2-mini-turbo",
        use_safetensors=True,
        variant="fp16",
        device=dev,
        dtype=dtype,
    )
    # FlashVDM speeds up VAE surface extraction cleanly without CUDA-only ops when using default topk
    try:
        pipeline.enable_flashvdm(topk_mode="merge")
    except Exception:
        pass
    load_s = round(time.monotonic() - t_load, 2)

    t_prep = time.monotonic()
    rgba = _prepare_rgba_foreground(image_path, remove_bg=remove_bg, fg_ratio=0.85)
    prep_s = round(time.monotonic() - t_prep, 2)

    t_inf = time.monotonic()
    gen = torch.Generator(device="cpu").manual_seed(42)
    with torch.no_grad():
        mesh = pipeline(
            image=rgba,
            num_inference_steps=steps,
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            generator=gen,
            output_type="trimesh",
        )[0]
    if dev == "mps":
        torch.mps.synchronize()
    inf_s = round(time.monotonic() - t_inf, 2)

    stats = _normalize_and_export_glb(mesh, out_glb, rotate_z_up_to_y_up=False)
    peak_gib = _peak_memory_gib()

    del pipeline, mesh
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()

    return {
        "ok": True,
        "engine": "hunyuan3d_2mini_turbo",
        "device": dev,
        "steps": steps,
        "octree_resolution": octree_resolution,
        "has_vertex_color": False,
        "load_seconds": load_s,
        "prep_seconds": prep_s,
        "infer_seconds": inf_s,
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_memory_gib": peak_gib,
        **stats,
    }


def run_batch(
    engine: str,
    jobs: list[dict[str, str]],
    *,
    device: str = "mps",
    mc_resolution: int = 256,
    steps: int = 5,
    octree_resolution: int = 256,
    remove_bg: bool = True,
) -> list[dict[str, Any]]:
    """Load mesh model ONCE on Apple Silicon MPS and process a batch of images cleanly."""
    dev = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
    t_load = time.monotonic()

    if engine == "triposr":
        if str(TRIPOSR_REPO) not in sys.path:
            sys.path.insert(0, str(TRIPOSR_REPO))
        from tsr.system import TSR

        model = TSR.from_pretrained(str(TRIPOSR_WEIGHTS), config_name="config.yaml", weight_name="model.ckpt")
        model.renderer.set_chunk_size(8192)
        model.to(dev)
        load_s = round(time.monotonic() - t_load, 2)
    else:
        if str(HUNYUAN_REPO) not in sys.path:
            sys.path.insert(0, str(HUNYUAN_REPO))
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        dtype = torch.float16 if dev == "mps" else torch.float32
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            str(HUNYUAN_WEIGHTS),
            subfolder="hunyuan3d-dit-v2-mini-turbo",
            use_safetensors=True,
            variant="fp16",
            device=dev,
            dtype=dtype,
        )
        try:
            pipeline.enable_flashvdm(topk_mode="merge")
        except Exception:
            pass
        load_s = round(time.monotonic() - t_load, 2)

    print(f"[Batch {engine}] Loaded model on `{dev}` in {load_s}s | processing {len(jobs)} items...", flush=True)
    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, 1):
        img_p = Path(job["image"])
        out_glb = Path(job["out_glb"])
        item_id = job.get("item_id", img_p.stem)
        t_item = time.monotonic()
        try:
            t_prep = time.monotonic()
            rgba = _prepare_rgba_foreground(img_p, remove_bg=remove_bg, fg_ratio=0.85)
            prep_s = round(time.monotonic() - t_prep, 2)

            t_inf = time.monotonic()
            if engine == "triposr":
                arr = np.asarray(rgba, dtype=np.float32) / 255.0
                rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
                rgb_img = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))
                with torch.no_grad():
                    scene_codes = model([rgb_img], device=dev)
                    meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=mc_resolution)
                if dev == "mps":
                    torch.mps.synchronize()
                inf_s = round(time.monotonic() - t_inf, 2)
                stats = _normalize_and_export_glb(meshes[0], out_glb, rotate_z_up_to_y_up=True)
                del scene_codes, meshes
                eng_tag = "triposr"
                has_vc = True
            else:
                gen = torch.Generator(device="cpu").manual_seed(42)
                with torch.no_grad():
                    mesh = pipeline(
                        image=rgba,
                        num_inference_steps=steps,
                        octree_resolution=octree_resolution,
                        num_chunks=12000,
                        generator=gen,
                        output_type="trimesh",
                    )[0]
                if dev == "mps":
                    torch.mps.synchronize()
                inf_s = round(time.monotonic() - t_inf, 2)
                stats = _normalize_and_export_glb(mesh, out_glb, rotate_z_up_to_y_up=False)
                del mesh
                eng_tag = "hunyuan3d_2mini_turbo"
                has_vc = False

            gc.collect()
            if dev == "mps":
                torch.mps.empty_cache()

            rec = {
                "ok": True,
                "item_id": item_id,
                "engine": eng_tag,
                "device": dev,
                "has_vertex_color": has_vc,
                "load_seconds": load_s,
                "prep_seconds": prep_s,
                "infer_seconds": inf_s,
                "total_seconds": round(time.monotonic() - t_item, 2),
                "peak_memory_gib": _peak_memory_gib(),
                **stats,
            }
            print(
                f"  [{idx:02d}/{len(jobs)}] {item_id:38s} | PASS | faces={rec['faces']:6d} | "
                f"infer={inf_s:5.1f}s | tot={rec['total_seconds']:5.1f}s | RAM={rec['peak_memory_gib']:.2f}GiB",
                flush=True,
            )
        except Exception as exc:
            rec = {
                "ok": False,
                "item_id": item_id,
                "engine": engine,
                "device": dev,
                "load_seconds": load_s,
                "error": f"{type(exc).__name__}: {exc}",
                "peak_memory_gib": _peak_memory_gib(),
            }
            print(f"  [{idx:02d}/{len(jobs)}] {item_id:38s} | FAIL | {rec['error'][:90]}", flush=True)
        results.append(rec)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Local Realistic Mesh Engine Runner (TripoSR / Hunyuan3D-2mini)")
    ap.add_argument("--engine", choices=["triposr", "hunyuan3d"], required=True)
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--out-glb", type=Path, default=None)
    ap.add_argument("--batch-json", type=Path, default=None)
    ap.add_argument("--out-batch-json", type=Path, default=None)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--mc-resolution", type=int, default=256)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--octree-resolution", type=int, default=256)
    ap.add_argument("--no-remove-bg", action="store_true")
    args = ap.parse_args()

    if args.batch_json:
        jobs = json.loads(args.batch_json.read_text(encoding="utf-8"))
        res_list = run_batch(
            args.engine,
            jobs,
            device=args.device,
            mc_resolution=args.mc_resolution,
            steps=args.steps,
            octree_resolution=args.octree_resolution,
            remove_bg=not args.no_remove_bg,
        )
        if args.out_batch_json:
            args.out_batch_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_batch_json.write_text(json.dumps(res_list, indent=2, ensure_ascii=False), encoding="utf-8")
        print("__MESH_BATCH_DONE__", flush=True)
        return

    if not args.image or not args.out_glb:
        ap.error("Provide --image and --out-glb, OR --batch-json.")

    try:
        if args.engine == "triposr":
            res = run_triposr(
                args.image,
                args.out_glb,
                device=args.device,
                mc_resolution=args.mc_resolution,
                remove_bg=not args.no_remove_bg,
            )
        else:
            res = run_hunyuan3d(
                args.image,
                args.out_glb,
                device=args.device,
                steps=args.steps,
                octree_resolution=args.octree_resolution,
                remove_bg=not args.no_remove_bg,
            )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        res = {
            "ok": False,
            "engine": args.engine,
            "error": f"{type(exc).__name__}: {exc}",
            "peak_memory_gib": _peak_memory_gib(),
        }

    print("__MESH_JSON__" + json.dumps(res, ensure_ascii=False), flush=True)
    if not res.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
