"""Merge a Colab-trained PEFT LoRA / DoRA / rsLoRA / QLoRA adapter into local WePM-1.0-2B-MLX weights.

Because PyTorch `model.language_model.layers.*` maps 1-to-1 to MLX `language_model.model.layers.*`
with identical [out, in] 2D matrix layouts, merging delta weights requires ZERO PyTorch on Mac!

Usage:
  "/Volumes/A/AI Workshop II/.venvs/wepm-mlx/bin/python" src/local_vlm/merge_lora_to_mlx.py \
      --adapter /path/to/adapters/dora \
      --out "/Volumes/A/AI Workshop II/models/WePM-2B-MLX-Pocket3D-DoRA"
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

ROOT = Path("/Volumes/A/AI Workshop II")
BASE_MLX_DIR = ROOT / "models" / "WePocketModel1.0-2B-MLX"


def map_peft_key_to_mlx(peft_prefix: str) -> str:
    """Convert PEFT base prefix like 'base_model.model.model.language_model.layers.0.mlp.up_proj' -> MLX key."""
    key = peft_prefix
    for strip in ("base_model.model.", "base_model."):
        if key.startswith(strip):
            key = key[len(strip):]
    if key.startswith("model.language_model."):
        key = "language_model.model." + key[len("model.language_model."):]
    elif key.startswith("language_model.layers."):
        key = "language_model.model." + key[len("language_model."):]
    elif key.startswith("layers."):
        key = "language_model.model." + key
    return key + ".weight"


def load_adapter_deltas(adapter_dir: Path) -> tuple[dict[str, dict], float, bool]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    use_rslora = bool(cfg.get("use_rslora", False))
    use_dora = bool(cfg.get("use_dora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)

    weights = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for k, v in weights.items():
        arr = np.asarray(v.astype(mx.float32))
        if ".lora_A." in k:
            prefix = k.split(".lora_A.")[0]
            grouped.setdefault(prefix, {})["A"] = arr
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.")[0]
            grouped.setdefault(prefix, {})["B"] = arr
        elif ".lora_magnitude_vector" in k:
            prefix = k.split(".lora_magnitude_vector")[0]
            grouped.setdefault(prefix, {})["mag"] = arr

    mapped = {map_peft_key_to_mlx(pref): parts for pref, parts in grouped.items()}
    print(f"Loaded adapter ({adapter_dir.name}): r={r}, alpha={alpha}, scale={scale:.4f}, dora={use_dora}, rslora={use_rslora}, layers={len(mapped)}")
    return mapped, scale, use_dora


def merge_into_mlx(adapter_dir: Path, out_dir: Path, base_dir: Path = BASE_MLX_DIR, scale_mult: float = 1.0) -> None:
    mapped, scale, use_dora = load_adapter_deltas(adapter_dir)
    scale = scale * float(scale_mult)
    if scale_mult != 1.0:
        print(f"Applying WiSE-FT scale multiplier: lambda={scale_mult:.3f} (effective scale={scale:.4f})")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy lightweight metadata & runtime files (symlink or copy)
    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors") and item.name.startswith("model-"):
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    merged_count = 0
    max_delta = 0.0
    for shard in sorted(base_dir.glob("model-*.safetensors")):
        print(f"Processing shard {shard.name}...")
        tensors = mx.load(str(shard))
        out_tensors = {}
        for k, v in tensors.items():
            if k in mapped:
                parts = mapped[k]
                W = np.asarray(v.astype(mx.float32))
                delta = scale * (parts["B"] @ parts["A"])
                if W.shape != delta.shape:
                    raise ValueError(f"Shape mismatch on {k}: base={W.shape} vs delta={delta.shape}")
                W_new = W + delta
                if use_dora and "mag" in parts:
                    # DoRA: W' = m * (W + s*B@A) / ||W + s*B@A||_row
                    row_norm = np.linalg.norm(W_new, axis=1, keepdims=True) + 1e-12
                    mag = parts["mag"].reshape(-1, 1)
                    W_new = mag * (W_new / row_norm)
                max_delta = max(max_delta, float(np.max(np.abs(W_new - W))))
                out_tensors[k] = mx.array(W_new, dtype=mx.bfloat16)
                merged_count += 1
            else:
                out_tensors[k] = v
        mx.save_safetensors(str(out_dir / shard.name), out_tensors)

    if merged_count != len(mapped):
        raise RuntimeError(f"Merged {merged_count}/{len(mapped)} adapter layers — key mapping incomplete!")

    (out_dir / "pocket3d_merge_manifest.json").write_text(
        json.dumps(
            {
                "base_mlx_dir": str(base_dir),
                "adapter_dir": str(adapter_dir),
                "merged_layers": merged_count,
                "max_abs_weight_delta": round(max_delta, 6),
                "use_dora": use_dora,
                "wise_ft_lambda": float(scale_mult),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"SUCCESS! Merged {merged_count}/{len(mapped)} layers (max |dW|={max_delta:.5f}) -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=BASE_MLX_DIR)
    ap.add_argument("--scale-mult", type=float, default=1.0, help="WiSE-FT interpolation lambda (0..1)")
    args = ap.parse_args()
    merge_into_mlx(args.adapter, args.out, args.base, scale_mult=args.scale_mult)
