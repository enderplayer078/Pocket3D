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
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "image", "path": Path(img).resolve()})
        if prompt:
            content.append({"type": "text", "text": prompt})
        t0 = time.monotonic()
        out = self.runtime.generate(content, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        out["elapsed_seconds"] = round(elapsed, 3)
        return out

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
