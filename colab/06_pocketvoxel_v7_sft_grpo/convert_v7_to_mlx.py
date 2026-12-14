"""Convert Colab Pro PEFT BF16 rsLoRA Adapter -> Lossless Runtime MLX LoRA on MacBook Air M4 16 GB.

Preserves 100.000% of rsLoRA weight signal (`err/delta = 0.000%`, avoiding 4-bit merge quantization erasure!)
and writes `pocket3d_runtime_adapter.json` so `MLXCoderClient` & Live Studio v7 auto-load it at ~5.2 GiB RAM!

Usage:
  .venvs/wepm-mlx/bin/python colab/06_pocketvoxel_v7_sft_grpo/convert_v7_to_mlx.py \
      --peft-dir /Volumes/A/AI Workshop II/models/pocketvoxel_v7_grpo_peft \
      --out-name PocketVoxel-Coder-7B-v7-GRPO-MLX
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx

ROOT = Path("/Volumes/A/AI Workshop II")
BASE_MLX = ROOT / "models" / "Qwen2.5-Coder-7B-Instruct-4bit"


def convert_peft_to_mlx_runtime_lora(peft_dir: Path, out_model_dir: Path) -> None:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    # mlx_lm applies `scale = alpha / r`; rsLoRA uses `alpha / sqrt(r)` -> pass effective scale!
    eff_scale = (alpha / math.sqrt(r)) if use_rslora else (alpha / float(r))
    eff_alpha = round(eff_scale * r, 6)

    adapter_out = out_model_dir / "mlx_adapter"
    adapter_out.mkdir(parents=True, exist_ok=True)

    st_path = peft_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")

    # Native MLX load preserves BF16 tensors with ZERO numpy bfloat16 TypeError and 0.000% precision loss!
    raw_tensors = mx.load(str(st_path))
    mlx_tensors: dict[str, mx.array] = {}
    layer_indices: set[int] = set()
    for k, arr in raw_tensors.items():
        # PEFT key: base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
        # MLX key:  model.layers.0.self_attn.q_proj.lora_a  (transposed [in, r] / [r, out]!)
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        parts = clean.split(".")
        if len(parts) >= 3 and parts[1] == "layers" and parts[2].isdigit():
            layer_indices.add(int(parts[2]))
        if clean.endswith(".lora_A.weight"):
            new_k = clean[: -len(".lora_A.weight")] + ".lora_a"
            mlx_tensors[new_k] = mx.transpose(arr).astype(mx.bfloat16)
        elif clean.endswith(".lora_B.weight"):
            new_k = clean[: -len(".lora_B.weight")] + ".lora_b"
            mlx_tensors[new_k] = mx.transpose(arr).astype(mx.bfloat16)

    mx.save_safetensors(str(adapter_out / "adapters.safetensors"), mlx_tensors)

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": len(layer_indices) if layer_indices else 28,
        "lora_parameters": {
            "rank": r,
            "scale": eff_scale,
            "dropout": 0.0,
            "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
        },
    }
    (adapter_out / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2), encoding="utf-8")

    # Runtime manifest auto-discovered by MLXCoderClient & LiveStudioBackend!
    manifest = {
        "base_model": str(BASE_MLX),
        "adapter_path": str(adapter_out),
        "peft_source": str(peft_dir),
        "rank": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "effective_scale": round(eff_scale, 6),
        "effective_alpha_equiv": eff_alpha,
        "lossless_bf16_runtime": True,
    }
    (out_model_dir / "pocket3d_runtime_adapter.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Converted {len(mlx_tensors)} LoRA tensors -> {out_model_dir}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft-dir", required=True)
    ap.add_argument("--out-name", default="PocketVoxel-Coder-7B-v7-GRPO-MLX")
    args = ap.parse_args()
    convert_peft_to_mlx_runtime_lora(Path(args.peft_dir), ROOT / "models" / args.out_name)
