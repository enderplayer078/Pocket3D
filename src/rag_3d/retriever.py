"""Reusable Local 3D Asset RAG Retriever backed by WePM-1.0 (2B/4B) 256-d MRL embeddings.

Supports both:
  - Phase 6 `rag_5000` (`3,613` curated A+ multi-domain assets: SimReady + ArtiCraft + Objaverse + CAD, WePM-4B 256-d)
  - Phase 1 `simready` (`120` SimReady assets / 22 families, WePM-2B or WePM-4B 256-d)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"
RAG5000_DIR = INDEX_DIR / "rag_5000"


@dataclass
class RAGHit:
    id: str
    family: str
    similarity: float
    program_path: str
    render_path: str | None
    code: str
    source: str = "simready"


class AssetRAGRetriever:
    """Queries the local 256-d MRL 3D Asset RAG index (auto-supports RAG-3613 & SimReady-120)."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        data_dir: Path = DATA_DIR,
        npz_name: str = "simready_wepm2b.npz",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.data_dir = Path(data_dir)
        self.is_rag5000 = False

        # Auto-resolve Phase 6 RAG-3613 (rag_5000) when requested
        rag5000_npz = RAG5000_DIR / "rag_5000_wepm4b.npz"
        rag5000_meta = RAG5000_DIR / "rag_5000_meta.json"
        if npz_name in ("rag_5000", "rag_5000_wepm4b.npz", "auto_4b") and rag5000_npz.is_file() and rag5000_meta.is_file():
            npz_path = rag5000_npz
            meta_path = rag5000_meta
            self.is_rag5000 = True
            self.index_name = "rag_5000_wepm4b.npz"
        else:
            if npz_name == "auto_4b":
                npz_name = "simready_wepm4b.npz"
            npz_path = self.index_dir / npz_name
            if not npz_path.is_file():
                npz_path = self.index_dir / "simready_wepm2b.npz"
            meta_path = self.index_dir / "simready_meta.json"
            self.index_name = npz_path.name

        npz = np.load(npz_path)
        self.emb_256 = np.asarray(npz["emb_256"], dtype=np.float32)
        self.meta: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))

    def _query_vec(self, vec_256: list[float] | np.ndarray, top_k: int = 3, max_code_chars: int = 1600) -> list[RAGHit]:
        q = np.asarray(vec_256, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        sims = self.emb_256 @ q
        order = np.argsort(-sims)
        hits: list[RAGHit] = []
        for idx in order:
            row = self.meta[int(idx)]
            if self.is_rag5000:
                code = str(row.get("program", "")).strip()
                prog_str = f"rag_5000:{row.get('safe_id', row.get('id', ''))}"
                thumb_rel = row.get("thumb")
                render_str = str(RAG5000_DIR / thumb_rel) if thumb_rel and (RAG5000_DIR / thumb_rel).is_file() else None
                source = str(row.get("source", "rag_5000"))
            else:
                prog_file = self.data_dir / row["program_path"]
                code = prog_file.read_text(encoding="utf-8") if prog_file.is_file() else ""
                prog_str = str(prog_file)
                render_rel = row.get("render")
                render_str = str(self.data_dir / render_rel) if render_rel else None
                source = "simready"
            if not code or (max_code_chars and len(code) > max_code_chars):
                continue
            hits.append(
                RAGHit(
                    id=row["id"],
                    family=row.get("family", "object"),
                    similarity=round(float(sims[int(idx)]), 4),
                    program_path=prog_str,
                    render_path=render_str,
                    code=code,
                    source=source,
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
