"""Reusable Apple Silicon MLX client for WePocketModel (WePM 1.0) across G/E/J modes."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
DEFAULT_MODEL_DIR = ROOT / "models" / "WePocketModel1.0-2B-MLX"


class PocketVLM:
    """Thin wrapper around WePMRuntime supporting Generation, Embedding, and Decision (JEV)."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        quantize_bits: int | None = 4,
        quantize_group_size: int = 64,
    ) -> None:
        self.model_dir = Path(model_dir)
        runtime_dir = str(self.model_dir / "runtime")
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)

        import mlx.core as mx
        from wepm_mlx.runtime import WePMRuntime

        self.mx = mx
        self.quantize_bits = quantize_bits
        t0 = time.monotonic()
        self.runtime = WePMRuntime(
            self.model_dir,
            dtype=mx.bfloat16,
            quantize_bits=quantize_bits,
            quantize_group_size=quantize_group_size,
        )
        self.load_seconds = round(time.monotonic() - t0, 3)

    def peak_memory_gib(self) -> float:
        return round(self.mx.get_peak_memory() / (2**30), 3)

    def generate(
        self,
        prompt: str,
        images: list[str | Path] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
        stop_on_fence: bool = False,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "image", "path": Path(img).resolve()})
        if prompt:
            content.append({"type": "text", "text": prompt})
        t0 = time.monotonic()
        if temperature <= 0.0 and not stop_on_fence:
            out = self.runtime.generate(content, max_new_tokens=max_new_tokens)
            out["elapsed_seconds"] = round(time.monotonic() - t0, 3)
            return out

        import numpy as np

        rt = self.runtime
        mx = self.mx
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        ids, embeddings, positions, metadata = rt._prepare_inputs(content, task="generate")
        cache = rt.language_model.make_cache()
        hidden = rt._forward(ids, embeddings, positions, cache=cache)
        rope_start = int(positions.max()) + 1
        stop_ids = rt.eos_token_ids
        generated: list[int] = []
        finish = "length"
        top_k_shortlist = 64
        for index in range(max_new_tokens):
            logits_1d = rt.embed_tokens.as_linear(hidden[:, -1:, :])[0, -1, :].astype(mx.float32)
            if temperature <= 0.0:
                token_id = int(mx.argmax(logits_1d, axis=-1).item())
            else:
                # Fast GPU top-64 shortlist via MLX before tiny CPU top-p selection (avoids sorting 248K vocab)
                top_idx = mx.argpartition(-logits_1d, kth=top_k_shortlist)[:top_k_shortlist]
                top_vals = logits_1d[top_idx]
                idx_np = np.asarray(top_idx, dtype=np.int64)
                vals_np = np.asarray(top_vals, dtype=np.float32)
                if not np.all(np.isfinite(vals_np)):
                    vals_np = np.nan_to_num(vals_np, nan=-1e9, posinf=1e4, neginf=-1e9)
                order = np.argsort(-vals_np)
                idx_np = idx_np[order]
                vals_np = vals_np[order]
                scaled = (vals_np - vals_np[0]) / max(float(temperature), 1e-4)
                probs = np.exp(scaled)
                probs /= probs.sum() + 1e-12
                if 0.0 < top_p < 1.0:
                    cdf = np.cumsum(probs)
                    cutoff = int(np.searchsorted(cdf, top_p)) + 1
                    idx_np = idx_np[: max(1, cutoff)]
                    probs = probs[: max(1, cutoff)]
                    probs /= probs.sum() + 1e-12
                token_id = int(rng.choice(idx_np, p=probs))

            generated.append(token_id)
            if token_id in stop_ids:
                finish = "eos"
                break
            if stop_on_fence and index >= 36 and (index % 8 == 0 or token_id in (74694, 14196, 198, 271)):
                partial = rt.tokenizer.decode(generated, skip_special_tokens=True)
                if partial.count("```") >= 2:
                    finish = "fence"
                    break
            if index + 1 == max_new_tokens:
                break
            step = rope_start + index
            step_positions = np.full((3, 1, 1), step, dtype=np.int32)
            hidden = rt._forward_step(
                np.asarray([[token_id]], dtype=np.int64), step_positions, cache
            )

        elapsed = time.monotonic() - t0
        return {
            "text": rt.tokenizer.decode(generated, skip_special_tokens=True),
            "token_ids": generated,
            "finish_reason": finish,
            "seconds": round(elapsed, 3),
            "elapsed_seconds": round(elapsed, 3),
            "input": metadata,
        }

    def embed(
        self,
        text: str | None = None,
        images: list[str | Path] | None = None,
        dims: list[int] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "image", "path": Path(img).resolve()})
        if text:
            content.append({"type": "text", "text": text})
        dims = dims or [256, 2048]
        t0 = time.monotonic()
        out = self.runtime.embed(content, dims=dims)
        elapsed = time.monotonic() - t0
        out["elapsed_seconds"] = round(elapsed, 3)
        return out

    def decide(
        self,
        request: dict[str, Any],
        images: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        img_paths = [Path(p).resolve() for p in (images or [])]
        t0 = time.monotonic()
        out = self.runtime.decide(request, img_paths)
        elapsed = time.monotonic() - t0
        out["elapsed_seconds"] = round(elapsed, 3)
        return out

    def close(self) -> None:
        self.runtime.close()

    def __enter__(self) -> "PocketVLM":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
