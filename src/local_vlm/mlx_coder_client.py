"""Lightweight Apple Silicon MLX-LM client for 7B-8B 4-bit coding models (Qwen2.5-Coder-7B, Qwen3-8B)."""
from __future__ import annotations

import gc
import re
import time
from pathlib import Path
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove optional Qwen3 <think>...</think> reasoning wrapper before code extraction."""
    cleaned = THINK_BLOCK_RE.sub("", text or "")
    # If truncated mid-think tag, strip up to first ```python if available
    if "<think>" in cleaned and "```" in cleaned:
        cleaned = cleaned[cleaned.find("```") :]
    return cleaned.strip()


class MLXCoderClient:
    """Unified generation wrapper around mlx_lm matching PocketVLM's generate() return schema."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        adapter_path: str | Path | None = None,
        enable_thinking: bool = False,
    ) -> None:
        import json as _json
        import mlx.core as mx
        from mlx_lm import generate as mlx_generate
        from mlx_lm import load as mlx_load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self._mlx_generate = mlx_generate
        self._make_sampler = make_sampler
        self.model_dir = Path(model_dir)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.enable_thinking = enable_thinking

        # Auto-resolve lossless runtime BF16 LoRA adapter manifest (avoids 4-bit re-quantization signal erasure!)
        rt_manifest = self.model_dir / "pocket3d_runtime_adapter.json"
        load_dir = self.model_dir
        if self.adapter_path is None and rt_manifest.is_file():
            meta = _json.loads(rt_manifest.read_text(encoding="utf-8"))
            if meta.get("base_model") and meta.get("adapter_path"):
                load_dir = Path(meta["base_model"])
                self.adapter_path = Path(meta["adapter_path"])

        mx.reset_peak_memory()
        t0 = time.monotonic()
        if self.adapter_path and self.adapter_path.is_dir():
            self.model, self.tokenizer = mlx_load(str(load_dir), adapter_path=str(self.adapter_path))
        else:
            self.model, self.tokenizer = mlx_load(str(load_dir))
        self.load_seconds = round(time.monotonic() - t0, 3)

    def peak_memory_gib(self) -> float:
        return round(self.mx.get_peak_memory() / (2**30), 3)

    def _format_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template"):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            # Qwen3 supports enable_thinking kwarg; older tokenizers ignore or raise TypeError
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    enable_thinking=self.enable_thinking,
                    **kwargs,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(messages, **kwargs)
        return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if seed is not None:
            self.mx.random.seed(seed)
        formatted = self._format_prompt(prompt, system_prompt=system_prompt)
        sampler = self._make_sampler(temp=float(temperature), top_p=float(top_p))

        t0 = time.monotonic()
        raw_out = self._mlx_generate(
            self.model,
            self.tokenizer,
            prompt=formatted,
            max_tokens=max_new_tokens,
            sampler=sampler,
            verbose=False,
        )
        elapsed = round(time.monotonic() - t0, 3)
        cleaned = strip_thinking(raw_out)
        n_tokens = len(self.tokenizer.encode(raw_out)) if raw_out else 0
        finish = "length" if n_tokens >= max_new_tokens - 2 else "eos"
        return {
            "text": cleaned,
            "raw_text": raw_out,
            "n_tokens": n_tokens,
            "finish_reason": finish,
            "elapsed_seconds": elapsed,
            "seconds": elapsed,
        }

    def close(self) -> None:
        try:
            del self.model
            del self.tokenizer
        except Exception:
            pass
        gc.collect()
        try:
            self.mx.clear_cache()
        except Exception:
            pass

    def __enter__(self) -> "MLXCoderClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
