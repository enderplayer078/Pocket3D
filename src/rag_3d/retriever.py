"""Reusable Local 3D Asset RAG Retriever backed by WePM-1.0 (2B/4B) 256-d MRL embeddings + Thai/EN Hybrid Search.

Supports (auto-prioritizing newest richest index):
  - Phase 7 `rag_rich` (`4,400+` assets: RAG-3613 + rich long SimReady/ArtiCraft/Objaverse + Curated Parametric Furniture)
  - Phase 6 `rag_5000` (`3,613` curated A+ multi-domain assets: SimReady + ArtiCraft + Objaverse + CAD, WePM-4B 256-d)
  - Phase 1 `simready` (`120` SimReady assets / 22 families, WePM-2B or WePM-4B 256-d)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"
RAG5000_DIR = INDEX_DIR / "rag_5000"
RAG_RICH_DIR = INDEX_DIR / "rag_rich"

# Comprehensive Thai -> English 3D object & furniture synonym bridge for Retrieval + Retrieve-then-Edit
THAI_TO_EN_LEXICON: dict[str, list[str]] = {
    "โต๊ะทานอาหาร": ["dining table", "wooden_dining_table", "table", "furniture"],
    "โต๊ะอาหาร": ["dining table", "wooden_dining_table", "table", "furniture"],
    "โต๊ะทำงาน": ["office desk", "modern_office_desk", "desk", "table", "furniture"],
    "โต๊ะคอม": ["office desk", "modern_office_desk", "desk", "table"],
    "โต๊ะกลาง": ["coffee table", "round_coffee_table", "table", "furniture"],
    "โต๊ะกาแฟ": ["coffee table", "round_coffee_table", "table"],
    "โต๊ะกลม": ["round table", "round_coffee_table", "coffee table", "table"],
    "โต๊ะไม้": ["wooden_dining_table", "table", "dining table", "wood", "furniture"],
    "โต๊ะ": ["table", "wooden_dining_table", "desk", "coffee table", "furniture"],
    "เก้าอี้บาร์": ["bar stool", "bar_stool", "stool", "chair", "furniture"],
    "สตูล": ["bar stool", "bar_stool", "stool", "chair"],
    "เก้าอี้ไม้": ["wooden_dining_chair", "dining chair", "chair", "furniture"],
    "เก้าอี้นวม": ["sofa", "armchair", "modern_sofa", "chair", "furniture"],
    "เก้าอี้": ["chair", "wooden_dining_chair", "dining chair", "stool", "seat", "furniture"],
    "โซฟา": ["sofa", "modern_sofa", "couch", "seating", "furniture"],
    "ชั้นวางหนังสือ": ["bookshelf", "bookshelf_rack", "shelf", "bookcase", "furniture"],
    "ชั้นหนังสือ": ["bookshelf", "bookshelf_rack", "shelf", "bookcase"],
    "ชั้นวาง": ["shelf", "bookshelf", "rack", "cabinet", "storage", "furniture"],
    "ตู้ลิ้นชัก": ["cabinet", "drawer", "dresser", "office desk", "furniture"],
    "ตู้": ["cabinet", "wardrobe", "drawer", "shelf", "storage", "furniture"],
    "เตียงนอน": ["bed", "platform_bed", "bed_frame", "mattress", "furniture"],
    "เตียง": ["bed", "platform_bed", "bed_frame", "furniture"],
    "โคมไฟตั้งพื้น": ["floor lamp", "floor_lamp", "lighting", "lamp"],
    "โคมไฟตั้งโต๊ะ": ["desk lamp", "architect-lamp", "lamp", "lighting"],
    "โคมไฟ": ["lamp", "desk lamp", "floor lamp", "lighting", "light"],
    "แก้วกาแฟ": ["coffee mug", "ceramic_coffee_mug", "mug", "cup", "tableware"],
    "แก้ว": ["mug", "cup", "ceramic_coffee_mug", "glass", "bottle", "tableware"],
    "ถ้วย": ["cup", "mug", "bowl", "tableware"],
    "แจกัน": ["vase", "decorative_vase", "ceramic_vase", "pot", "decor"],
    "โปเกบอล": ["pokeball", "pokeball-multipart", "sphere", "ball"],
    "ขวดเบียร์": ["beerbottle", "bottle", "beverage"],
    "ขวดแก้ว": ["bottle", "beerbottle", "glass", "beverage"],
    "ขวด": ["bottle", "beerbottle", "beverage", "drink", "jar"],
    "เบียร์": ["beerbottle", "bottle", "beverage"],
    "ตะหลิว": ["spatula", "kitchenware"],
    "ช้อน": ["spoon", "kitchenware"],
    "เทียน": ["candle", "decor"],
    "ค้อน": ["hammer", "tool"],
    "กระป๋อง": ["canister", "lubricant", "grease", "can", "consumable"],
    "สเปรย์": ["lubricant", "grease", "canister", "spray"],
    "ไม้บรรทัด": ["ruler", "measurement", "speedsquare"],
    "มิเตอร์": ["multimeter", "testingtool"],
    "โช้ค": ["strut", "suspension"],
    "เครื่องมือ": ["tool", "hammer", "wrench", "screwdriver"],
    "ครัว": ["kitchenware", "spatula", "spoon", "bowl", "pot"],
    "จาน": ["plate", "dish", "bowl", "tableware"],
    "กล่อง": ["box", "container", "case"],
    "หน้าแปลน": ["flange", "flange-cad", "mechanical", "cad"],
    "น็อต": ["bolt", "nut", "screw", "flange", "mechanical", "cad"],
    "เฟือง": ["gear", "mechanical", "cad", "wheel"],
    "ลูกบอล": ["ball", "sphere", "orb", "pokeball"],
    "หุ่นยนต์": ["robot", "articraft", "axis", "module", "joint"],
    "มีด": ["knife", "blade", "cutlery", "kitchenware"],
    "ส้อม": ["fork", "cutlery", "kitchenware"],
    "หม้อ": ["pot", "pan", "cookware", "kitchenware"],
    "รองเท้า": ["shoe", "boot", "footwear"],
    "แว่นตา": ["glasses", "eyewear"],
    "นาฬิกา": ["clock", "watch"],
    "กล้อง": ["camera", "lens"],
    "รถ": ["car", "vehicle", "truck", "wheel"],
    "ประตู": ["door", "gate", "frame"],
    "เฟอร์นิเจอร์": ["furniture", "table", "chair", "desk", "sofa", "shelf"],
}


def translate_query_for_retrieval(query: str) -> tuple[str, list[str]]:
    """Expand Thai/English prompt into English retrieval text + normalized keyword list."""
    raw = (query or "").strip()
    low = raw.lower()
    matched_en: list[str] = []
    # Match longer Thai phrases first so "โต๊ะทำงาน" beats generic "โต๊ะ"
    for th_key in sorted(THAI_TO_EN_LEXICON.keys(), key=len, reverse=True):
        if th_key in low:
            matched_en.extend(THAI_TO_EN_LEXICON[th_key])
    # Extract ASCII words from original prompt too
    ascii_words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{1,}", low)
    keywords = list(dict.fromkeys(matched_en + ascii_words))
    if matched_en:
        en_query = f"3D CAD model of {' '.join(dict.fromkeys(matched_en[:6]))}"
        if ascii_words:
            en_query += " " + " ".join(ascii_words[:6])
    else:
        en_query = f"3D CAD model of {raw}" if raw else "3D CAD model"
    return en_query, keywords


@dataclass
class RAGHit:
    id: str
    family: str
    similarity: float
    program_path: str
    render_path: str | None
    code: str
    source: str = "simready"
    ast_parts: int = 1


class AssetRAGRetriever:
    """Queries local 256-d MRL 3D Asset RAG index (auto-supports RAG-Rich, RAG-3613 & SimReady-120)."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        data_dir: Path = DATA_DIR,
        npz_name: str = "auto_4b",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.data_dir = Path(data_dir)
        self.is_embedded_code = False

        rag_rich_npz = RAG_RICH_DIR / "rag_rich_wepm4b.npz"
        rag_rich_meta = RAG_RICH_DIR / "rag_rich_meta.json"
        rag5000_npz = RAG5000_DIR / "rag_5000_wepm4b.npz"
        rag5000_meta = RAG5000_DIR / "rag_5000_meta.json"

        if npz_name in ("rag_rich", "rag_rich_wepm4b.npz", "auto_4b") and rag_rich_npz.is_file() and rag_rich_meta.is_file():
            npz_path = rag_rich_npz
            meta_path = rag_rich_meta
            self.is_embedded_code = True
            self.index_name = "rag_rich_wepm4b.npz"
        elif npz_name in ("rag_5000", "rag_5000_wepm4b.npz", "auto_4b") and rag5000_npz.is_file() and rag5000_meta.is_file():
            npz_path = rag5000_npz
            meta_path = rag5000_meta
            self.is_embedded_code = True
            self.index_name = "rag_5000_wepm4b.npz"
        else:
            if npz_name == "auto_4b":
                npz_name = "simready_wepm4b.npz"
            npz_path = self.index_dir / npz_name
            if not npz_path.is_file():
                npz_path = self.index_dir / "simready_wepm2b.npz"
            meta_path = self.index_dir / "simready_meta.json"
            self.index_name = npz_path.name

        self.is_rag5000 = self.is_embedded_code  # backward compatibility alias
        npz = np.load(npz_path)
        self.emb_256 = np.asarray(npz["emb_256"], dtype=np.float32)
        self.meta: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))

    def _resolve_row(self, row: dict[str, Any]) -> tuple[str, str, str | None, str]:
        if self.is_embedded_code:
            code = str(row.get("program", "")).strip()
            prog_str = f"{self.index_name}:{row.get('safe_id', row.get('id', ''))}"
            thumb_rel = row.get("thumb")
            render_str = None
            if thumb_rel:
                root_tag = row.get("thumb_root", "rag_5000")
                cand = (RAG_RICH_DIR if root_tag == "rag_rich" else RAG5000_DIR) / thumb_rel
                if not cand.is_file():
                    alt = (RAG5000_DIR if root_tag == "rag_rich" else RAG_RICH_DIR) / thumb_rel
                    cand = alt if alt.is_file() else cand
                if cand.is_file():
                    render_str = str(cand)
            source = str(row.get("source", "rag_rich"))
            return code, prog_str, render_str, source

        prog_file = self.data_dir / row["program_path"]
        code = prog_file.read_text(encoding="utf-8") if prog_file.is_file() else ""
        prog_str = str(prog_file)
        render_rel = row.get("render")
        render_str = str(self.data_dir / render_rel) if render_rel else None
        return code, prog_str, render_str, "simready"

    def _query_vec(
        self,
        vec_256: list[float] | np.ndarray,
        top_k: int = 3,
        max_code_chars: int = 8000,
        lexical_keywords: list[str] | None = None,
        prefer_parametric: bool = False,
    ) -> list[RAGHit]:
        q = np.asarray(vec_256, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        sims = (self.emb_256 @ q).astype(np.float32)

        # Optional hybrid lexical + curated-parametric boost for Text-to-3D Retrieve-then-Edit
        scores = sims.copy()
        if lexical_keywords:
            kws = [k.lower() for k in lexical_keywords if k]
            # Primary keywords (first 2) get stronger weight so exact object type wins cleanly
            primary = kws[:2]
            for idx, row in enumerate(self.meta):
                tags_str = " ".join(row.get("tags", [])) if isinstance(row.get("tags"), list) else ""
                hay = f"{row.get('id', '')} {row.get('family', '')} {row.get('name_en', '')} {tags_str}".lower().replace("_", " ").replace("-", " ")
                hits_all = sum(1 for k in kws if k in hay)
                if hits_all > 0:
                    hits_pri = sum(1 for k in primary if k in hay)
                    lex_bonus = 0.14 * (hits_all / max(len(kws), 1)) + 0.18 * (hits_pri / max(len(primary), 1))
                    if prefer_parametric and row.get("source") == "curated_rich" and hits_pri > 0:
                        lex_bonus += 0.12
                    scores[idx] += lex_bonus

        order = np.argsort(-scores)
        hits: list[RAGHit] = []
        for idx in order:
            row = self.meta[int(idx)]
            code, prog_str, render_str, source = self._resolve_row(row)
            if not code or (max_code_chars and len(code) > max_code_chars):
                continue
            hits.append(
                RAGHit(
                    id=row["id"],
                    family=row.get("family", "object"),
                    similarity=round(float(scores[int(idx)]), 4),
                    program_path=prog_str,
                    render_path=render_str,
                    code=code,
                    source=source,
                    ast_parts=int(row.get("ast_parts") or 1),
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
        max_code_chars: int = 8000,
        prefer_parametric: bool = False,
    ) -> list[RAGHit]:
        imgs = [Path(image_path)] if image_path else None
        keywords: list[str] | None = None
        query_text = text
        if not imgs and text:
            query_text, keywords = translate_query_for_retrieval(text)
        out = vlm.embed(text=query_text if not imgs else None, images=imgs, dims=[256])
        return self._query_vec(
            out["embeddings"]["256"],
            top_k=top_k,
            max_code_chars=max_code_chars,
            lexical_keywords=keywords,
            prefer_parametric=prefer_parametric,
        )

    def retrieve_fast_lexical(
        self,
        text: str,
        *,
        top_k: int = 3,
        max_code_chars: int = 8000,
        prefer_parametric: bool = True,
    ) -> list[RAGHit]:
        """Ultra-fast (<25ms) Thai/EN lexical retrieval without loading WePM VLM."""
        _, kws = translate_query_for_retrieval(text)
        primary = kws[:2]
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in self.meta:
            code, _, _, _ = self._resolve_row(row)
            if not code or (max_code_chars and len(code) > max_code_chars):
                continue
            tags_str = " ".join(row.get("tags", [])) if isinstance(row.get("tags"), list) else ""
            hay = f"{row.get('id', '')} {row.get('family', '')} {row.get('name_en', '')} {row.get('name_th', '')} {tags_str}".lower().replace("_", " ").replace("-", " ")
            if not kws:
                continue
            hits_all = sum(1 for k in kws if k in hay)
            if hits_all == 0:
                continue
            hits_pri = sum(1 for k in primary if k in hay)
            sc = 0.50 + 0.25 * (hits_all / len(kws)) + 0.25 * (hits_pri / max(len(primary), 1))
            if prefer_parametric and row.get("source") == "curated_rich" and hits_pri > 0:
                sc += 0.20
            elif row.get("is_rich_long"):
                sc += 0.05
            scored.append((min(sc, 0.999), row))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[RAGHit] = []
        for sc, row in scored[:top_k]:
            code, prog_str, render_str, source = self._resolve_row(row)
            hits.append(
                RAGHit(
                    id=row["id"],
                    family=row.get("family", "object"),
                    similarity=round(float(sc), 4),
                    program_path=prog_str,
                    render_path=render_str,
                    code=code,
                    source=source,
                    ast_parts=int(row.get("ast_parts") or 1),
                )
            )
        return hits
