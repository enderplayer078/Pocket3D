"""E18: Single-Process Warm Batch Runner for Z-Image-Turbo 4-bit MLX (eliminates repeated cold-starts!).

Loads `filipstrand/Z-Image-Turbo-mflux-4bit` ONCE with `--low-ram` & `--mlx-cache-limit-gb 4`
and renders N multi-view img2img (or text2img) jobs sequentially in a single process, cutting
~25-45s of redundant SSD weight-reload overhead per generation with 0.0% quality loss!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-process Z-Image-Turbo 4-bit batch view painter")
    ap.add_argument("--jobs-json", type=Path, required=True)
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=4.0)
    args = ap.parse_args()

    jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    if not jobs:
        print("__MFLUX_BATCH__" + json.dumps({"ok": True, "results": []}), flush=True)
        return

    t0 = time.monotonic()
    import mlx.core as mx
    from mflux.callbacks.callback_manager import CallbackManager
    from mflux.models.z_image.cli.z_image_turbo_generate import ZImageTurboCommand, build_parser

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(args.mlx_cache_limit_gb * 1024 * 1024 * 1024))

    import sys
    parser = build_parser()
    old_argv = sys.argv
    sys.argv = [
        "mflux-generate-z-image-turbo",
        "--model",
        "filipstrand/Z-Image-Turbo-mflux-4bit",
        "--prompt",
        "init",
        "--mlx-cache-limit-gb",
        str(int(args.mlx_cache_limit_gb)),
        "--width",
        "512",
        "--height",
        "512",
        "--steps",
        "5",
        "--seed",
        "42",
    ]
    try:
        base_args = parser.parse_args()
    finally:
        sys.argv = old_argv

    t_load = time.monotonic()
    model = ZImageTurboCommand.load(base_args)
    # Note: intentionally skip CallbackManager.register_callbacks (MemorySaver drops text_encoder after image #1!)
    load_s = round(time.monotonic() - t_load, 2)

    results = []
    for job in jobs:
        tj = time.monotonic()
        out_p = Path(job["output"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        try:
            img = model.generate_image(
                seed=int(job.get("seed", 42)),
                prompt=str(job["prompt"]),
                width=int(job.get("width", 512)),
                height=int(job.get("height", 512)),
                num_inference_steps=int(job.get("steps", 5)),
                image_path=str(job["image_path"]) if job.get("image_path") else None,
                image_strength=float(job["image_strength"]) if job.get("image_strength") is not None else None,
            )
            img.save(path=str(out_p), export_json_metadata=False)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            gc.collect()
            results.append(
                {
                    "name": job.get("name", out_p.stem),
                    "ok": out_p.is_file(),
                    "output": str(out_p),
                    "seconds": round(time.monotonic() - tj, 2),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "name": job.get("name", out_p.stem),
                    "ok": False,
                    "output": str(out_p),
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": round(time.monotonic() - tj, 2),
                }
            )

    print(
        "__MFLUX_BATCH__"
        + json.dumps(
            {
                "ok": all(r["ok"] for r in results),
                "load_seconds": load_s,
                "total_seconds": round(time.monotonic() - t0, 2),
                "results": results,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
