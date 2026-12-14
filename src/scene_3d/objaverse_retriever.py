"""Open-Vocabulary 785,506+ Real Artist-Made 3D Asset Retriever (Objaverse + Cap3D + LVIS).

100% free, zero API keys, cached strictly on External SSD `/Volumes/A/AI Workshop II/`.
- Indexes 785K Objaverse .glb models with GPT-4 Cap3D captions + 1,156 LVIS categories in SQLite FTS5 (<15ms).
- Strict single-object filtering (blocks nested rooms/dioramas/scenes & incompatible LVIS mismatches like
  table-tennis tables in a library, oil lamps for modern lamps, or folding chairs for reading armchairs).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sqlite3
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
INDEX_DIR = ROOT / "data" / "objaverse_index"
CACHE_GLB_DIR = ROOT / "cache" / "objaverse" / "glbs"
DB_PATH = INDEX_DIR / "objaverse_660k.sqlite"
HF_BASE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"

# Strongly penalize whole rooms/scenes/packs/scans when retrieving a SINGLE standalone 3D prop
SCENE_PENALTY_TERMS = (
    "room", "interior", "building", "house", "street", "city", "landscape", "terrain",
    "island", "mountain", "forest", "map", "dungeon", "arena", "stage", "pack",
    "collection", "bundle", "assortment", "pile", "heap", "group of", "multiple",
    "photogrammetry", "scan", "point cloud", "screenshot", "logo", "text", "signboard",
    "banner", "poster", "flat", "2d", "sprite", "wall", "floor", "ceiling",
    "library", "office", "classroom", "kitchen", "bedroom", "garage", "workshop",
    "featuring", "scene", "diorama", "furnished", "warehouse", "hall", "shop", "store",
    "cafe", "restaurant", "set of", "surrounded by", "layout", "architecture",
    "pixel", "voxel", "minecraft", "blocky", "low-poly pack",
)

# Leading room-context words that poison FTS5 queries (e.g. "library table" -> "table")
ROOM_PREFIX_WORDS = {
    "library", "garage", "bedroom", "kitchen", "office", "classroom",
    "cafe", "restaurant", "living", "modern", "minimalist", "cozy", "vintage",
}

# Hard negative filters: (query_keyword, forbidden_candidate_terms, allowed_if_query_contains)
INCOMPATIBLE_RULES: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
    (
        ("table", "desk"),
        ("table-tennis", "ping pong", "ping-pong", "pool table", "billiard", "foosball", "air hockey", "operating table", "picnic", "sawhorse", "conveyor"),
        ("ping", "pong", "tennis", "pool", "billiard", "foosball", "hockey", "picnic"),
    ),
    (
        ("bookshelf", "bookcase", "shelf", "shelving"),
        ("library featuring", "bookshop", "bookstore", "classroom", "office", "rug", "carpet", "sofa", "bed"),
        ("scene", "room"),
    ),
    (
        ("lamp",),
        ("oil lamp", "kerosene", "street lamp", "streetlight", "lamppost", "traffic", "lantern", "genie"),
        ("oil", "lantern", "street", "genie"),
    ),
    (
        ("chair", "armchair", "stool"),
        ("folding", "wheelchair", "dentist", "dental", "barber", "electric chair", "toilet", "highchair", "car seat", "stadium"),
        ("folding", "wheel", "dentist", "barber", "toilet"),
    ),
    (
        ("workbench",),
        ("conveyor", "ladder", "factory", "sawhorse", "sewing machine"),
        ("conveyor", "ladder", "sawhorse", "sewing"),
    ),
    (
        ("oil drum", "barrel", "fuel drum"),
        ("musical instrument", "drum set", "drum kit", "cymbal", "snare", "bongo"),
        ("musical", "kit", "cymbal"),
    ),
    (
        ("cabinet", "tool chest", "toolbox"),
        ("checkered", "checkerboard"),
        ("checkered",),
    ),
]


@dataclass
class ObjaverseHit:
    uid: str
    glb_rel_path: str
    lvis: str
    caption: str
    score: float
    local_glb_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "glb_rel_path": self.glb_rel_path,
            "lvis": self.lvis,
            "caption": self.caption,
            "score": round(self.score, 4),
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
    # Strip room-context prefix words when other concrete object words remain (e.g. "library table" -> "table")
    stripped = [t for t in raw_toks if t not in ROOM_PREFIX_WORDS]
    toks = list(dict.fromkeys(stripped if stripped else raw_toks))
    return " ".join(toks), toks


def _is_hard_mismatch(q_lower: str, lvis: str, cap_l: str) -> bool:
    hay = f"{lvis} {cap_l}"
    for q_triggers, bad_terms, allow_terms in INCOMPATIBLE_RULES:
        if any(t in q_lower for t in q_triggers) and not any(a in q_lower for a in allow_terms):
            if any(b in hay for b in bad_terms):
                return True
    return False


def search_assets(
    query: str,
    *,
    lvis_hint: str | None = None,
    top_k: int = 16,
    exclude_uids: set[str] | None = None,
) -> list[ObjaverseHit]:
    """Sub-15ms Open-Vocabulary search across 785K+ Objaverse artist-made .glb assets with strict quality filtering."""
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
            LIMIT 220
            """,
            (and_expr,),
        ).fetchall()
    except Exception:
        cand_rows = []

    # Fallback: try last noun (head noun in English phrases, e.g. "wooden reading table" -> "table") + lvis_hint
    if len(cand_rows) < top_k * 2:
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
                    LIMIT 220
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

        if _is_hard_mismatch(q_lower, lv, cap_l):
            continue

        # Require the core head noun (or lvis_hint) to actually appear!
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

        # Prefer clean, concise single-object captions (e.g. "A wooden bookcase filled with books.")
        if 15 <= len(cap) <= 125:
            score += 0.08
        elif len(cap) > 210:
            score -= 0.12

        # Penalize captions mentioning multiple different furniture pieces ("and a ...", "with a table and chairs")
        if " and a " in cap_l and " and " not in q_lower:
            score -= 0.18

        for bad in SCENE_PENALTY_TERMS:
            if bad in cap_l and bad not in q_lower:
                score -= 0.32

        if score < 0.25:
            continue

        scored.append(
            ObjaverseHit(
                uid=uid,
                glb_rel_path=r["glb_path"],
                lvis=lv,
                caption=cap,
                score=score,
            )
        )

    scored.sort(key=lambda h: h.score, reverse=True)
    return scored[:top_k]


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
        q = " ".join(sys.argv[1:]) or "library table"
        build_sqlite_index()
        t0 = time.monotonic()
        res = search_assets(q, top_k=6)
        print(f"Query: '{q}' ({(time.monotonic()-t0)*1000:.1f}ms)")
        for h in res:
            print(f"  [{h.score:.3f}] {h.uid} (lvis={h.lvis or '-'}) :: {h.caption[:110]}")
