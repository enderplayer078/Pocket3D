"""Fast frozen SigLIP text-to-text cosine scorer for E11 Task A semantic reward (M4 MPS / Colab CUDA)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))


class SigLIPTextScorer:
    """Caches normalized text embeddings for anchors/hard-negatives so GRPO rollouts run in ~2-5ms."""

    def __init__(self, model_id: str = "google/siglip-base-patch16-224", device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._cache: dict[str, "torch.Tensor"] = {}

    def _encode_uncached(self, texts: Sequence[str]):
        torch = self.torch
        missing = [t for t in texts if t not in self._cache]
        if missing:
            inp = self.processor(
                text=list(missing),
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.no_grad():
                f = self.model.get_text_features(input_ids=inp["input_ids"])
                f = f.pooler_output if hasattr(f, "pooler_output") else f
                f = f.float()
                f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            for idx, txt in enumerate(missing):
                self._cache[txt] = f[idx].detach()
        return torch.stack([self._cache[t] for t in texts], dim=0)

    def similarity(self, query: str, targets: list[str]) -> list[float]:
        """Return cosine similarity between query and each target string."""
        torch = self.torch
        tgt_emb = self._encode_uncached(targets)
        inp = self.processor(
            text=[query[:300]],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            qf = self.model.get_text_features(input_ids=inp["input_ids"])
            qf = qf.pooler_output if hasattr(qf, "pooler_output") else qf
            qf = qf.float()
            qf = qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sims = (qf @ tgt_emb.T)[0].cpu().tolist()
        return [float(x) for x in sims]
