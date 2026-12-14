"""Fuse a Colab-trained PEFT LoRA/rsLoRA adapter into local 4-bit MLX Qwen2.5-Coder-7B weights.

Dequantizes each targeted 4-bit layer (group_size=64, bits=4), adds exact `scale * (B @ A)`
delta in float32, and re-quantizes cleanly back to 4-bit MLX — ZERO PyTorch or 15 GB BF16
model download required on MacBook Air M4!

Usage:
  "/Volumes/A/AI Workshop II/.venvs/wepm-mlx/bin/python" src/local_vlm/merge_qwen_lora_to_mlx4bit.py \
      --adapter /path/to/pocket3d_coder_7b_v5_adapter \
      --out "/Volumes/A/AI Workshop II/models/Pocket3D-Coder-7B-v5-MLX-4bit"
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
DEFAULT_BASE = ROOT / "models" / "Qwen2.5-Coder-7B-Instruct-4bit"


def map_peft_prefix(raw_prefix: str) -> str:
    p = raw_prefix
    for strip in ("base_model.model.", "base_model."):
        if p.startswith(strip):
            p = p[len(strip):]
    return p


def load_peft_deltas(adapter_dir: Path) -> tuple[dict[str, dict[str, mx.array]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)

    weights = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    grouped: dict[str, dict[str, mx.array]] = {}
    for k, v in weights.items():
        if ".lora_A." in k:
            pref = map_peft_prefix(k.split(".lora_A.")[0])
            grouped.setdefault(pref, {})["A"] = v.astype(mx.float32)
        elif ".lora_B." in k:
            pref = map_peft_prefix(k.split(".lora_B.")[0])
            grouped.setdefault(pref, {})["B"] = v.astype(mx.float32)

    print(
        f"Loaded PEFT adapter ({adapter_dir.name}): r={r}, alpha={alpha}, rslora={use_rslora}, "
        f"scale={scale:.4f}, layers={len(grouped)}"
    )
    return grouped, scale


def fuse_into_mlx4bit(adapter_dir: Path, out_dir: Path, base_dir: Path = DEFAULT_BASE) -> None:
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization") or {"group_size": 64, "bits": 4}
    group_size = int(qcfg.get("group_size", 64))
    bits = int(qcfg.get("bits", 4))

    deltas, scale = load_peft_deltas(adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer, config, index metadata
    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors"):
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

    fused_count = 0
    max_delta = 0.0
    shards = sorted(base_dir.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model*.safetensors found in {base_dir}")

    for shard in shards:
        print(f"Processing shard {shard.name}...", flush=True)
        tensors = mx.load(str(shard))
        out_tensors = dict(tensors)

        # Find all prefixes in this shard that have LoRA deltas
        shard_prefixes = {k[:-7] for k in tensors.keys() if k.endswith(".weight")}
        for pref in sorted(shard_prefixes):
            if pref not in deltas:
                continue
            parts = deltas[pref]
            if "A" not in parts or "B" not in parts:
                continue
            w_key, s_key, b_key = f"{pref}.weight", f"{pref}.scales", f"{pref}.biases"
            delta = scale * (parts["B"] @ parts["A"])
            if s_key in tensors and b_key in tensors:
                W = mx.dequantize(tensors[w_key], tensors[s_key], tensors[b_key], group_size=group_size, bits=bits).astype(mx.float32)
                if W.shape != delta.shape:
                    raise ValueError(f"Shape mismatch on {pref}: base={W.shape} vs delta={delta.shape}")
                W_new = W + delta
                md = float(mx.max(mx.abs(delta)).item())
                max_delta = max(max_delta, md)
                wq, sc, bi = mx.quantize(W_new.astype(mx.bfloat16), group_size=group_size, bits=bits)
                out_tensors[w_key] = wq
                out_tensors[s_key] = sc
                out_tensors[b_key] = bi
            else:
                W = tensors[w_key].astype(mx.float32)
                if W.shape != delta.shape:
                    raise ValueError(f"Shape mismatch on {pref}: base={W.shape} vs delta={delta.shape}")
                W_new = W + delta
                max_delta = max(max_delta, float(mx.max(mx.abs(delta)).item()))
                out_tensors[w_key] = W_new.astype(tensors[w_key].dtype)
            mx.eval(out_tensors[w_key])
            fused_count += 1

        mx.save_safetensors(str(out_dir / shard.name), out_tensors)

    if fused_count != len(deltas):
        raise RuntimeError(f"Fused {fused_count}/{len(deltas)} adapter layers — key mapping incomplete!")

    (out_dir / "pocket3d_fuse_manifest.json").write_text(
        json.dumps(
            {
                "base_mlx_dir": str(base_dir),
                "adapter_dir": str(adapter_dir),
                "fused_layers": fused_count,
                "max_abs_delta": round(max_delta, 6),
                "bits": bits,
                "group_size": group_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"SUCCESS! Fused {fused_count}/{len(deltas)} layers (max |dW|={max_delta:.5f}) -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    args = ap.parse_args()
    fuse_into_mlx4bit(args.adapter, args.out, args.base)
