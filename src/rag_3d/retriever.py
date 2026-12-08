"""Reusable Local 3D Asset RAG Retriever backed by WePM-1.0-2B 256-d MRL embeddings."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"


@dataclass
class RAGHit:
    id: str
    family: str
    similarity: float
    program_path: str
    render_path: str | None
    code: str


class AssetRAGRetriever:
    """Queries the local 120-asset / 22-family 256-d MRL 3D Asset RAG index."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        data_dir: Path = DATA_DIR,
        npz_name: str = "simready_wepm2b.npz",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.data_dir = Path(data_dir)
        npz_path = self.index_dir / npz_name
        if not npz_path.is_file():
            npz_path = self.index_dir / "simready_wepm2b.npz"
        npz = np.load(npz_path)
        self.emb_256 = np.asarray(npz["emb_256"], dtype=np.float32)
        self.meta: list[dict[str, Any]] = json.loads(
            (self.index_dir / "simready_meta.json").read_text(encoding="utf-8")
        )

    def _query_vec(self, vec_256: list[float] | np.ndarray, top_k: int = 3, max_code_chars: int = 1600) -> list[RAGHit]:
        q = np.asarray(vec_256, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        sims = self.emb_256 @ q
        order = np.argsort(-sims)
        hits: list[RAGHit] = []
        for idx in order:
            row = self.meta[int(idx)]
            prog_file = self.data_dir / row["program_path"]
            code = prog_file.read_text(encoding="utf-8") if prog_file.is_file() else ""
            if max_code_chars and len(code) > max_code_chars:
                continue
            render_rel = row.get("render")
            hits.append(
                RAGHit(
                    id=row["id"],
                    family=row["family"],
                    similarity=round(float(sims[int(idx)]), 4),
                    program_path=str(prog_file),
                    render_path=str(self.data_dir / render_rel) if render_rel else None,
                    code=code,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def retrieve(
        self,
        vlm: Any,
        *,
        image_path: str | Path | None = None,
        text: str | None = None,
        top_k: int = 3,
        max_code_chars: int = 1600,
    ) -> list[RAGHit]:
        imgs = [Path(image_path)] if image_path else None
        out = vlm.embed(text=text if not imgs else None, images=imgs, dims=[256])
        return self._query_vec(out["embeddings"]["256"], top_k=top_k, max_code_chars=max_code_chars)
