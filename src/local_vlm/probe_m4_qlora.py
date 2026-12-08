"""30-second MacBook Air M4 16GB feasibility probe for local 4-bit MLX rsLoRA on WePM-1.0-4B.

Measures:
  1. Peak Metal RAM (GiB) during forward + backward + AdamW on real image + sand3d code
  2. Seconds per training example (with layer-wise mx.checkpoint activation checkpointing)
  3. Loss drop over 5 steps (proving gradients flow cleanly through 4-bit QuantizedLinear + rsLoRA)
  4. Exact Frozen Mode E invariance when toggling rsLoRA adapters OFF (cos == 1.000000)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
MODEL_DIR = ROOT / "models" / "WePocketModel1.0-4B-MLX"
DATA_DIR = ROOT / "data" / "sand3d_simready"

sys.path.insert(0, str(MODEL_DIR / "runtime"))
from wepm_mlx.runtime import WePMRuntime  # noqa: E402

TARGET_NAMES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
}


class RSLoRAWrapper(nn.Module):
    """Wraps a frozen nn.Linear or nn.QuantizedLinear with trainable rsLoRA (B @ A) matrices."""

    def __init__(self, base: nn.Module, in_dim: int, out_dim: int, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = float(alpha) / math.sqrt(float(r))
        self.adapter_enabled = True
        std = 1.0 / math.sqrt(in_dim)
        self.lora_a = mx.random.normal((in_dim, r), dtype=mx.bfloat16) * std
        self.lora_b = mx.zeros((r, out_dim), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self.adapter_enabled:
            return y
        delta = (x.astype(mx.bfloat16) @ self.lora_a) @ self.lora_b
        return y + (self.scale * delta).astype(y.dtype)


def _infer_dims(mod: nn.Module) -> tuple[int, int]:
    if isinstance(mod, nn.QuantizedLinear):
        out_dim = mod.weight.shape[0]
        # Packed weight last dim * 32 // bits
        in_dim = mod.weight.shape[1] * (32 // mod.bits)
        return in_dim, out_dim
    out_dim, in_dim = mod.weight.shape
    return in_dim, out_dim


def attach_rslora(rt: WePMRuntime, r: int = 16, alpha: float = 32.0) -> list[RSLoRAWrapper]:
    rt.model.freeze()
    wrappers: list[RSLoRAWrapper] = []
    layers = rt.language_model.model.layers
    for layer in layers:
        for container_name in ("self_attn", "linear_attn", "mlp"):
            sub = getattr(layer, container_name, None)
            if sub is None:
                continue
            for proj_name in list(TARGET_NAMES):
                mod = getattr(sub, proj_name, None)
                if mod is not None and isinstance(mod, (nn.Linear, nn.QuantizedLinear)):
                    in_d, out_d = _infer_dims(mod)
                    w = RSLoRAWrapper(mod, in_d, out_d, r=r, alpha=alpha)
                    w.base.freeze()
                    setattr(sub, proj_name, w)
                    wrappers.append(w)
    # Enable gradient checkpointing on every decoder layer to keep Peak Metal RAM tiny!
    for layer in layers:
        orig_cls_call = type(layer).__call__
        # Wrap via instance-level checkpointed forward helper
        if not getattr(layer, "_ckpt_wrapped", False):
            layer._orig_call = layer.__call__
            layer._ckpt_wrapped = True
    return wrappers


def set_adapters_enabled(wrappers: list[RSLoRAWrapper], enabled: bool) -> None:
    for w in wrappers:
        w.adapter_enabled = enabled


def forward_lm_checkpointed(rt: WePMRuntime, full_emb: mx.array, full_pos: mx.array) -> mx.array:
    """Forward through Qwen3.5 language model with per-layer mx.checkpoint for ultra-low Metal RAM."""
    import mlx_vlm.models.qwen3_5.language as q35

    lm = rt.language_model.model
    h = full_emb
    position_ids = full_pos[:, None, :]
    layers = lm.execution_layers
    fa_mask = q35._create_qwen3_5_attention_mask(h, None)
    ssm_mask = q35._create_qwen3_5_ssm_mask(h, None)

    position_embeddings = None
    for layer in layers:
        if not layer.is_linear:
            if not layer.self_attn.rotary_emb.fused_apply:
                position_embeddings = layer.self_attn.rotary_emb(h, position_ids)
            break

    for layer in layers:
        m = ssm_mask if layer.is_linear else fa_mask
        t_params = layer.trainable_parameters()

        def _run_layer(params, x, _layer=layer, _m=m):
            _layer.update(params)
            return _layer(x, mask=_m, cache=None, position_ids=position_ids, position_embeddings=position_embeddings)

        h = mx.checkpoint(_run_layer)(t_params, h)

    return lm.norm(h)


def main() -> None:
    mx.reset_peak_memory()
    t0 = time.monotonic()
    rt = WePMRuntime(MODEL_DIR, quantize_bits=4)
    print(f"Loaded WePM-4B-MLX 4-bit in {time.monotonic()-t0:.2f}s | mem={mx.get_active_memory()/(2**30):.2f} GiB", flush=True)

    # Pick one real SimReady example (image + sand3d program)
    rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text().splitlines() if l.strip()]
    sample = next(r for r in rows if r.get("render") and 400 < len((DATA_DIR / r["program_path"]).read_text()) < 1400)
    img_path = DATA_DIR / sample["render"]
    code = (DATA_DIR / sample["program_path"]).read_text().strip()
    print(f"Probe item: {sample['id']} | family={sample['family']} | code_chars={len(code)}", flush=True)

    # Pre-LoRA frozen Mode E embedding
    emb_before = np.asarray(rt.embed([{"type": "image", "path": img_path}], dims=[256])["embeddings"]["256"], dtype=np.float32)

    wrappers = attach_rslora(rt, r=16, alpha=32.0)
    n_trainable = sum(v.size for _, v in nn.utils.tree_flatten(rt.model.trainable_parameters()))
    print(f"Attached rsLoRA to {len(wrappers)} projections | trainable={n_trainable:,}", flush=True)

    # Prepare prompt + target once
    prompt = (
        f"Write a concise, executable `sand3d` Python program (`import sand3d as s3d`) "
        f"to accurately model the {sample['family']} shown in the image. Output ONLY a single ```python ... ``` code block."
    )
    ids, emb, pos, _ = rt._prepare_inputs(
        [{"type": "image", "path": img_path}, {"type": "text", "text": prompt}], task="generate"
    )
    ans = rt.tokenizer.encode(f"```python\n{code}\n```", add_special_tokens=False)
    eos = next(iter(rt.eos_token_ids))
    if not ans or ans[-1] != eos:
        ans.append(eos)
    tgt = mx.array(ans, dtype=mx.int32)
    ans_emb = rt.embed_tokens(tgt[None])
    prompt_len = int(ids.shape[0])
    ans_len = len(ans)
    start_mrope = int(pos.max()) + 1
    cont = np.broadcast_to(np.arange(ans_len, dtype=np.int32)[None, :] + start_mrope, (3, ans_len)).copy()
    full_pos = mx.array(np.concatenate([pos.astype(np.int32), cont], axis=1))
    full_emb = mx.stop_gradient(mx.concatenate([emb, ans_emb], axis=1))
    mx.eval(full_emb, full_pos, tgt)
    print(f"Sequence len: prompt={prompt_len} + ans={ans_len} = {prompt_len + ans_len} tokens", flush=True)

    # Check lm_head weight tying
    def compute_logits(h: mx.array) -> mx.array:
        if hasattr(rt.language_model, "lm_head") and rt.language_model.lm_head is not None:
            return rt.language_model.lm_head(h)
        return rt.embed_tokens.as_linear(h)

    def loss_fn(model):
        h = forward_lm_checkpointed(rt, full_emb, full_pos)
        pred_h = h[:, prompt_len - 1 : -1, :]
        logits = compute_logits(pred_h).astype(mx.float32)
        return nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt, reduction="mean")

    loss_and_grad = nn.value_and_grad(rt.model, loss_fn)
    opt = optim.AdamW(learning_rate=1.5e-4, weight_decay=0.01)

    rt.model.train()  # Enables differentiable gated_delta_chunked (use_kernel=not self.training)!
    mx.reset_peak_memory()
    step_times = []
    for step in range(1, 6):
        ts = time.monotonic()
        loss, grads = loss_and_grad(rt.model)
        opt.update(rt.model, grads)
        mx.eval(loss, rt.model.trainable_parameters(), opt.state)
        dt = time.monotonic() - ts
        step_times.append(dt)
        print(
            f"  [M4-QLoRA step {step}/5] loss={float(loss.item()):.4f} | dt={dt:.2f}s | "
            f"active={mx.get_active_memory()/(2**30):.2f}G | peak={mx.get_peak_memory()/(2**30):.2f}G",
            flush=True,
        )

    # Verify frozen Mode E invariance after training steps!
    rt.model.eval()
    set_adapters_enabled(wrappers, False)
    emb_after = np.asarray(rt.embed([{"type": "image", "path": img_path}], dims=[256])["embeddings"]["256"], dtype=np.float32)
    cos = float(np.dot(emb_before, emb_after) / (np.linalg.norm(emb_before) * np.linalg.norm(emb_after) + 1e-12))
    print(f"Frozen Mode E invariance check: cos = {cos:.6f} (expected 1.000000)", flush=True)
    print(f"Mean steady-state step time (steps 2-5): {np.mean(step_times[1:]):.2f}s | Peak Metal RAM: {mx.get_peak_memory()/(2**30):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
