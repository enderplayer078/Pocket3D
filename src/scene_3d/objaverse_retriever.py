"""Open-Vocabulary 785,506+ Real Artist-Made 3D Asset Retriever (Objaverse + Cap3D + LVIS + SigLIP Reranker).

E20 Track B v2 Upgrade (fixes Root Cause #3):
  - Replaces pure FTS5 top-1 selection with `FTS5 top-25 -> SigLIP semantic + negative-keyword reranking`
    via `src/scene_3d/semantic_reranker.py` (`google/siglip-base-patch16-224` on external SSD).
  - Guarantees `"whiteboard"` NEVER matches `"basketball backboard"`, `"oil barrel"` NEVER matches
    `"drum (musical instrument)"`, and `"tool chest"` NEVER matches `"treasure chest"`.
  - 100% free, zero API keys, cached strictly on External SSD `/Volumes/A/AI Workshop II/`.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sqlite3
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

INDEX_DIR = ROOT / "data" / "objaverse_index"
CACHE_GLB_DIR = ROOT / "cache" / "objaverse" / "glbs"
DB_PATH = INDEX_DIR / "objaverse_660k.sqlite"
HF_BASE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"

from scene_3d.semantic_reranker import (  # noqa: E402
    SCENE_NOISE_TERMS,
    check_negative_mismatch,
    rerank_candidates,
)

# Leading room-context words that poison FTS5 queries (e.g. "library table" -> "table")
ROOM_PREFIX_WORDS = {
    "library", "garage", "bedroom", "kitchen", "office", "classroom",
    "cafe", "restaurant", "living", "modern", "minimalist", "cozy", "vintage",
}


@dataclass
class ObjaverseHit:
    uid: str
    glb_rel_path: str
    lvis: str
    caption: str
    score: float
    local_glb_path: Path | None = None
    semantic_score: float = 0.0
    rerank_backend: str = "fts5"

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "glb_rel_path": self.glb_rel_path,
            "lvis": self.lvis,
            "caption": self.caption,
            "score": round(self.score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "rerank_backend": self.rerank_backend,
            "local_glb_path": str(self.local_glb_path) if self.local_glb_path else None,
        }


def build_sqlite_index(force: bool = False) -> Path:
    """Build SQLite FTS5 index over Objaverse object-paths + LVIS + Cap3D (~785K models)."""
    if DB_PATH.is_file() and not force and DB_PATH.stat().st_size > 10_000_000:
        return DB_PATH

    paths_gz = INDEX_DIR / "object-paths.json.gz"
    lvis_gz = INDEX_DIR / "lvis-annotations.json.gz"
    cap3d_csv = INDEX_DIR / "Cap3D_automated_Objaverse_full.csv"
    for p in (paths_gz, lvis_gz, cap3d_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Objaverse index file: {p}")

    t0 = time.monotonic()
    with gzip.open(paths_gz, "rt", encoding="utf-8") as f:
        uid_to_path: dict[str, str] = json.load(f)

    uid_to_lvis: dict[str, str] = {}
    with gzip.open(lvis_gz, "rt", encoding="utf-8") as f:
        lvis_map: dict[str, list[str]] = json.load(f)
    for cat, uids in lvis_map.items():
        clean_cat = cat.replace("_", " ").lower()
        for u in uids:
            if u not in uid_to_lvis:
                uid_to_lvis[u] = clean_cat

    tmp_db = DB_PATH.with_suffix(".tmp.sqlite")
    tmp_db.unlink(missing_ok=True)
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE objects (uid TEXT PRIMARY KEY, glb_path TEXT NOT NULL, lvis TEXT, caption TEXT)")
    conn.execute("CREATE VIRTUAL TABLE objects_fts USING fts5(uid UNINDEXED, lvis, caption, tokenize='porter unicode61')")

    rows_obj: list[tuple[str, str, str, str]] = []
    rows_fts: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    with cap3d_csv.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            uid, cap = row[0].strip(), row[1].strip()
            glb_rel = uid_to_path.get(uid)
            if not glb_rel or uid in seen:
                continue
            seen.add(uid)
            lv = uid_to_lvis.get(uid, "")
            rows_obj.append((uid, glb_rel, lv, cap))
            rows_fts.append((uid, lv, cap))
            if len(rows_obj) >= 50000:
                conn.executemany("INSERT INTO objects VALUES (?, ?, ?, ?)", rows_obj)
                conn.executemany("INSERT INTO objects_fts VALUES (?, ?, ?)", rows_fts)
                rows_obj.clear()
                rows_fts.clear()

    for uid, lv in uid_to_lvis.items():
        if uid in seen:
            continue
        glb_rel = uid_to_path.get(uid)
        if not glb_rel:
            continue
        seen.add(uid)
        cap = f"a 3D model of a {lv}"
        rows_obj.append((uid, glb_rel, lv, cap))
        rows_fts.append((uid, lv, cap))

    if rows_obj:
        conn.executemany("INSERT INTO objects VALUES (?, ?, ?, ?)", rows_obj)
        conn.executemany("INSERT INTO objects_fts VALUES (?, ?, ?)", rows_fts)

    conn.commit()
    conn.close()
    tmp_db.replace(DB_PATH)
    print(f"[Objaverse] Indexed {len(seen):,} real 3D .glb assets into {DB_PATH.name} in {time.monotonic()-t0:.1f}s!", flush=True)
    return DB_PATH


def _sanitize_query(text: str) -> tuple[str, list[str]]:
    stop = {"a", "an", "the", "of", "with", "and", "in", "on", "for", "style", "3d", "model", "realistic", "small", "large", "big", "tall"}
    raw_toks = [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) >= 2 and t not in stop]
    stripped = [t for t in raw_toks if t not in ROOM_PREFIX_WORDS]
    toks = list(dict.fromkeys(stripped if stripped else raw_toks))
    return " ".join(toks), toks


def search_assets_fts_raw(
    query: str,
    *,
    lvis_hint: str | None = None,
    pool_size: int = 25,
    exclude_uids: set[str] | None = None,
    apply_negative_filter: bool = False,
) -> list[ObjaverseHit]:
    """Raw SQLite FTS5 top-N candidate retrieval (stage 1 before SigLIP reranking, or baseline ablation)."""
    if not DB_PATH.is_file():
        build_sqlite_index()

    clean_q, tokens = _sanitize_query(query)
    if not tokens and lvis_hint:
        clean_q, tokens = _sanitize_query(lvis_hint)
    if not tokens:
        return []

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    excl = exclude_uids or set()
    lvis_clean = (lvis_hint or "").strip().lower().replace("_", " ")
    q_lower = clean_q.lower()

    cand_rows: list[sqlite3.Row] = []
    and_expr = " AND ".join(f'"{t}"' for t in tokens[:5])
    try:
        cand_rows = conn.execute(
            """
            SELECT o.uid, o.glb_path, o.lvis, o.caption, bm25(objects_fts) AS rank
            FROM objects_fts
            JOIN objects o ON o.uid = objects_fts.uid
            WHERE objects_fts MATCH ?
            ORDER BY rank
            LIMIT 250
            """,
            (and_expr,),
        ).fetchall()
    except Exception:
        cand_rows = []

    if len(cand_rows) < pool_size * 2:
        head_noun = tokens[-1]
        fb_terms = list(dict.fromkeys([head_noun] + ([lvis_clean.split()[-1]] if lvis_clean else [])))
        or_expr = " OR ".join(f'"{t}"' for t in fb_terms if len(t) >= 2)
        if or_expr:
            try:
                more = conn.execute(
                    """
                    SELECT o.uid, o.glb_path, o.lvis, o.caption, bm25(objects_fts) AS rank
                    FROM objects_fts
                    JOIN objects o ON o.uid = objects_fts.uid
                    WHERE objects_fts MATCH ?
                    ORDER BY rank
                    LIMIT 250
                    """,
                    (or_expr,),
                ).fetchall()
                seen_u = {r["uid"] for r in cand_rows}
                cand_rows.extend([r for r in more if r["uid"] not in seen_u])
            except Exception:
                pass
    conn.close()

    head_noun = tokens[-1]
    scored: list[ObjaverseHit] = []
    for r in cand_rows:
        uid = r["uid"]
        if uid in excl:
            continue
        cap = (r["caption"] or "").strip()
        lv = (r["lvis"] or "").strip().lower()
        cap_l = cap.lower()

        if apply_negative_filter and check_negative_mismatch(q_lower, lv, cap_l) is not None:
            continue

        head_match = (head_noun in cap_l) or (head_noun in lv) or (lvis_clean and lvis_clean in lv)
        if not head_match:
            continue

        hit_cnt = sum(1 for t in tokens if t in cap_l or t in lv)
        score = 0.45 * (hit_cnt / len(tokens))
        if q_lower and q_lower in cap_l:
            score += 0.30
        if lv:
            score += 0.14
            if lvis_clean and (lvis_clean == lv or lvis_clean in lv):
                score += 0.24
            elif head_noun == lv or head_noun in lv:
                score += 0.18

        if 15 <= len(cap) <= 125:
            score += 0.08
        elif len(cap) > 210:
            score -= 0.12

        if " and a " in cap_l and " and " not in q_lower:
            score -= 0.18

        for bad in SCENE_NOISE_TERMS:
            if bad in cap_l and bad not in q_lower:
                score -= 0.30

        if score < 0.20:
            continue

        scored.append(
            ObjaverseHit(
                uid=uid,
                glb_rel_path=r["glb_path"],
                lvis=lv,
                caption=cap,
                score=score,
                rerank_backend="fts5_raw",
            )
        )

    scored.sort(key=lambda h: h.score, reverse=True)
    return scored[:pool_size]


def search_assets(
    query: str,
    *,
    lvis_hint: str | None = None,
    top_k: int = 16,
    exclude_uids: set[str] | None = None,
    use_semantic_rerank: bool = True,
    rerank_backend: str = "auto",
    rerank_pool: int = 25,
) -> list[ObjaverseHit]:
    """Two-stage Open-Vocabulary retrieval: FTS5 top-25 -> SigLIP semantic + negative-keyword reranking."""
    pool_n = max(rerank_pool, top_k)
    stage1 = search_assets_fts_raw(
        query,
        lvis_hint=lvis_hint,
        pool_size=pool_n * 2,  # Pull extra so even after hard-negative drops we have >=25 valid candidates
        exclude_uids=exclude_uids,
        apply_negative_filter=use_semantic_rerank,
    )
    if not stage1:
        return []
    if not use_semantic_rerank:
        return stage1[:top_k]

    pool = stage1[:pool_n]
    reranked = rerank_candidates(
        query=query,
        candidates=[
            {
                "uid": h.uid,
                "glb_rel_path": h.glb_rel_path,
                "lvis": h.lvis,
                "caption": h.caption,
                "score": h.score,
            }
            for h in pool
        ],
        lvis_hint=lvis_hint,
        top_k=top_k,
        backend=rerank_backend,
    )
    return [
        ObjaverseHit(
            uid=r.uid,
            glb_rel_path=r.glb_rel_path,
            lvis=r.lvis,
            caption=r.caption,
            score=r.final_score,
            semantic_score=r.semantic_score,
            rerank_backend=r.backend,
        )
        for r in reranked
        if r.rejected_reason is None
    ]


def download_glb(hit: ObjaverseHit, *, max_file_mb: float = 10.0, timeout: int = 30) -> Path | None:
    """Download a single Objaverse .glb directly from HuggingFace CDN into /Volumes/A cache."""
    CACHE_GLB_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_GLB_DIR / f"{hit.uid}.glb"
    if dst.is_file() and dst.stat().st_size > 1024:
        hit.local_glb_path = dst
        return dst

    url = HF_BASE_URL + hit.glb_rel_path.lstrip("/")
    req = urllib.request.Request(url, headers={"User-Agent": "Pocket3D-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            clen = resp.headers.get("Content-Length")
            if clen and int(clen) > int(max_file_mb * 1024 * 1024):
                return None
            data = resp.read(int(max_file_mb * 1024 * 1024) + 1)
            if len(data) > int(max_file_mb * 1024 * 1024) or len(data) < 512:
                return None
            if data[:4] != b"glTF":
                return None
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            hit.local_glb_path = dst
            return dst
    except Exception:
        return None


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--build-index":
        build_sqlite_index(force="--force" in sys.argv)
    else:
        q = " ".join(sys.argv[1:]) or "whiteboard"
        build_sqlite_index()
        t0 = time.monotonic()
        res = search_assets(q, top_k=5)
        print(f"Query: '{q}' ({(time.monotonic()-t0)*1000:.1f}ms, backend={res[0].rerank_backend if res else 'none'})")
        for h in res:
            print(f"  [{h.score:.3f} | sem={h.semantic_score:.3f}] {h.uid} (lvis={h.lvis or '-'}) :: {h.caption[:110]}")
