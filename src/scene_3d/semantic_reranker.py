"""Multimodal Semantic Reranker (`SigLIP` + Negative-Keyword Disambiguation) for Objaverse 785K.

Fixes Root Cause #3 from `docs/TRACK_B_ISOMETRIC_BACKLOG.md`:
  Pure FTS5 keyword matching selected `lvis=basketball backboard ("A basketball hoop with a whiteboard")`
  for query `"whiteboard"` in a classroom, and `lvis=drum (musical instrument)` for `"oil barrel"`.

Upgrades retrieval from FTS5 top-1 -> `FTS5 top-25 -> SigLIP semantic embedding + negative-keyword
disambiguation reranking` using our locally cached `google/siglip-base-patch16-224` on external SSD
(`/Volumes/A/AI Workshop II/cache/hf`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
MESH3D_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"

# Comprehensive domain disambiguation rules:
# (query_triggers, forbidden_candidate_terms, allow_if_query_contains)
NEGATIVE_DISAMBIGUATION_RULES: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
    (
        ("whiteboard", "chalkboard", "blackboard", "dry erase", "dry-erase"),
        (
            "basketball", "backboard", "hoop", "rim", "net", "court",
            "skateboard", "surfboard", "snowboard", "ironing board", "cutting board",
            "chessboard", "checkerboard", "dartboard", "circuit board", "motherboard",
            "billboard", "keyboard", "signpost", "road sign", "street sign", "paddle",
        ),
        ("basketball", "skate", "surf", "snow", "chess", "circuit"),
    ),
    (
        ("oil barrel", "oil drum", "metal barrel", "steel barrel", "fuel drum", "barrel"),
        (
            "musical instrument", "drum set", "drum kit", "snare", "bongo", "conga",
            "tambourine", "cymbal", "timpani", "percussion", "djembe",
            "gun barrel", "rifle", "pistol", "shotgun", "cannon", "firearm", "weapon",
        ),
        ("musical", "kit", "snare", "bongo", "gun", "cannon"),
    ),
    (
        ("tool chest", "tool cabinet", "toolbox", "tool box"),
        (
            "treasure chest", "pirate", "human chest", "torso", "ribcage", "armor", "armour",
            "breastplate", "checkered", "checkerboard", "chest of drawers",
        ),
        ("treasure", "pirate", "armor"),
    ),
    (
        ("table", "desk", "workbench"),
        (
            "table-tennis", "ping pong", "ping-pong", "pool table", "billiard", "snooker",
            "foosball", "air hockey", "operating table", "picnic table", "sawhorse",
            "conveyor", "sewing machine", "roulette", "poker", "casino", "altar",
        ),
        ("ping", "pong", "tennis", "pool", "billiard", "foosball", "hockey", "picnic", "poker"),
    ),
    (
        ("bookshelf", "bookcase", "shelf", "shelving"),
        (
            "library featuring", "bookshop", "bookstore", "classroom", "office room",
            "rug", "carpet", "sofa", "bed", "diorama", "interior scene", "living room",
        ),
        ("scene", "room", "diorama"),
    ),
    (
        ("chair", "armchair", "stool"),
        (
            "folding", "wheelchair", "dentist", "dental", "barber", "electric chair",
            "toilet", "highchair", "car seat", "stadium", "throne", "beach chair", "lawn chair",
        ),
        ("folding", "wheel", "dentist", "barber", "toilet", "throne", "beach"),
    ),
    (
        ("lamp",),
        ("oil lamp", "kerosene", "street lamp", "streetlight", "lamppost", "traffic", "lantern", "genie", "lava lamp"),
        ("oil", "lantern", "street", "genie", "lava"),
    ),
    (
        ("coffee mug", "mug", "cup"),
        ("trophy", "world cup", "measuring cup", "cupcake", "cupboard", "helmet", "bra"),
        ("trophy", "cupcake", "cupboard"),
    ),
    (
        ("laptop", "notebook computer"),
        ("desktop monitor", "crt", "television", "tv", "server rack", "arcade", "typewriter"),
        ("crt", "arcade", "typewriter"),
    ),
    (
        ("stack of books", "books", "book"),
        ("bookshelf", "bookcase", "library room", "bookstore", "notebook computer", "macbook", "comic shop"),
        ("bookshelf", "bookcase", "shelf"),
    ),
    (
        ("motorcycle", "motorbike"),
        ("bicycle", "tricycle", "scooter", "wheelchair", "skateboard", "stroller", "car", "truck"),
        ("bicycle", "scooter"),
    ),
]

SCENE_NOISE_TERMS = (
    "room", "interior", "building", "house", "street", "city", "landscape", "terrain",
    "island", "mountain", "forest", "map", "dungeon", "arena", "stage", "pack",
    "collection", "bundle", "assortment", "pile of", "group of", "multiple",
    "photogrammetry", "point cloud", "screenshot", "logo", "banner", "poster",
    "sprite", "diorama", "furnished", "warehouse", "hall", "store", "featuring",
    "set of", "surrounded by", "layout", "architecture", "pixel", "voxel", "minecraft",
)

# Canonical positive descriptions to sharpen SigLIP text embedding similarity
CATEGORY_ANCHOR_EXPANSIONS: dict[str, str] = {
    "whiteboard": "a standalone rectangular classroom dry-erase whiteboard on a metal frame or stand for writing with markers",
    "chalkboard": "a standalone classroom green or black slate chalkboard in a wooden frame for writing with chalk",
    "bookshelf": "a standalone wooden bookcase shelf filled with neatly arranged books",
    "bookcase": "a standalone wooden bookcase shelf filled with neatly arranged books",
    "student desk": "a single school classroom student desk with four legs and flat wooden top",
    "teacher desk": "a wooden office or classroom teacher desk with drawers",
    "tool chest": "a red metal mechanic rolling tool chest cabinet with multiple drawers",
    "toolbox": "a handheld red metal mechanic toolbox with carrying handle",
    "oil barrel": "a cylindrical industrial metal 55-gallon steel oil drum barrel for garage workshop",
    "coffee mug": "a single ceramic coffee mug cup with a handle for hot drinks",
    "workbench": "a sturdy wooden garage workshop workbench table for tools",
    "motorcycle": "a realistic two-wheeled street or cruiser motorcycle motorbike",
    "reading table": "a rectangular wooden library study reading table with four legs",
    "armchair": "a comfortable upholstered single-person reading armchair with armrests",
    "laptop": "an open modern folding laptop computer with screen and keyboard",
    "stack of books": "a neat horizontal stack of hardcover books lying flat",
    "floor lamp": "a tall standing electric floor lamp with pole and lampshade",
}


@dataclass
class RerankCandidate:
    uid: str
    caption: str
    lvis: str = ""
    glb_rel_path: str = ""
    fts_score: float = 0.0
    semantic_score: float = 0.0
    penalty: float = 0.0
    final_score: float = 0.0
    rejected_reason: str | None = None
    backend: str = "lexical"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_negative_mismatch(query: str, lvis: str, caption: str) -> str | None:
    """Return reason string if candidate triggers a hard semantic mismatch rule, else None."""
    q = (query or "").strip().lower()
    hay = f"{lvis or ''} {caption or ''}".lower()
    for q_triggers, bad_terms, allow_terms in NEGATIVE_DISAMBIGUATION_RULES:
        if any(t in q for t in q_triggers) and not any(a in q for a in allow_terms):
            for bad in bad_terms:
                if re.search(rf"\b{re.escape(bad)}\b", hay):
                    return f"negative_rule:{bad}"
    return None


def _expand_query(query: str, lvis_hint: str | None = None) -> str:
    ql = (query or "").strip().lower()
    for key, desc in CATEGORY_ANCHOR_EXPANSIONS.items():
        if key in ql:
            return f"a 3D model of {desc}"
    hint = f" ({lvis_hint})" if lvis_hint else ""
    return f"a standalone 3D model of a {query}{hint}"


def _lexical_overlap_score(query: str, lvis: str, caption: str, lvis_hint: str | None = None) -> float:
    stop = {"a", "an", "the", "of", "with", "and", "in", "on", "for", "3d", "model", "style"}
    q_toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2 and t not in stop]
    if not q_toks:
        return 0.0
    cap_l = (caption or "").lower()
    lv_l = (lvis or "").lower()
    hay = f"{lv_l} {cap_l}"
    hits = sum(1 for t in q_toks if t in hay)
    score = 0.45 * (hits / len(q_toks))
    if query.lower() in cap_l:
        score += 0.28
    head = q_toks[-1]
    if head in lv_l:
        score += 0.22
    elif lvis_hint and lvis_hint.lower() in lv_l:
        score += 0.18
    if 12 <= len(caption or "") <= 130:
        score += 0.08
    elif len(caption or "") > 220:
        score -= 0.12
    return max(0.0, min(1.0, score))


def _scene_noise_penalty(query: str, caption: str) -> float:
    ql = (query or "").lower()
    cl = (caption or "").lower()
    pen = 0.0
    for term in SCENE_NOISE_TERMS:
        if term in cl and term not in ql:
            pen += 0.28
    if " and a " in cl and " and " not in ql:
        pen += 0.16
    return pen


_SIGLIP_CACHE: dict[str, Any] = {}


def _load_siglip(device: str = "auto") -> tuple[Any, Any, str]:
    import torch
    from transformers import SiglipModel, SiglipProcessor

    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
    key = f"siglip_{dev}"
    if key in _SIGLIP_CACHE:
        return _SIGLIP_CACHE[key]

    try:
        proc = SiglipProcessor.from_pretrained(SIGLIP_MODEL_ID, local_files_only=True)
        model = SiglipModel.from_pretrained(SIGLIP_MODEL_ID, local_files_only=True)
    except Exception:
        proc = SiglipProcessor.from_pretrained(SIGLIP_MODEL_ID)
        model = SiglipModel.from_pretrained(SIGLIP_MODEL_ID)
    model.eval()
    model.to(dev)
    _SIGLIP_CACHE[key] = (model, proc, dev)
    return model, proc, dev


def _siglip_text_similarities(
    query_text: str,
    candidate_texts: list[str],
    *,
    device: str = "auto",
) -> list[float]:
    import torch

    if not candidate_texts:
        return []
    model, proc, dev = _load_siglip(device=device)
    all_texts = [query_text] + candidate_texts
    inputs = proc(text=all_texts, padding="max_length", truncation=True, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = getattr(feats, "pooler_output", None)
            if feats is None:
                feats = getattr(feats, "last_hidden_state")[:, 0, :]
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        q_emb = feats[0:1]
        c_embs = feats[1:]
        sims = (c_embs @ q_emb.T).squeeze(-1).cpu().numpy().tolist()
    # Map cosine similarity (~0.2..0.95) cleanly to [0, 1]
    return [float(max(0.0, min(1.0, (s + 0.1) / 1.1))) for s in sims]


def _siglip_image_text_similarity(
    query_text: str,
    image_paths: list[Path],
    *,
    device: str = "auto",
) -> list[float]:
    """Optional multimodal SigLIP image-to-text score when candidate thumbnails exist."""
    import torch
    from PIL import Image

    if not image_paths:
        return []
    model, proc, dev = _load_siglip(device=device)
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = proc(text=[query_text], images=imgs, padding="max_length", truncation=True, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        # logits_per_image: [N_img, 1]
        probs = torch.sigmoid(out.logits_per_image).squeeze(-1).float().cpu().numpy().tolist()
    return [float(p) for p in probs]


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    lvis_hint: str | None = None,
    top_k: int = 12,
    backend: str = "auto",  # "auto" | "siglip" | "lexical"
    device: str = "auto",
    keep_rejected: bool = False,
) -> list[RerankCandidate]:
    """Rerank top-N Objaverse FTS5 candidates via SigLIP semantic + negative-keyword filtering."""
    if not candidates:
        return []

    use_siglip = backend in ("auto", "siglip")
    has_torch = False
    if use_siglip:
        try:
            import torch  # noqa: F401
            has_torch = True
        except ImportError:
            has_torch = False

    # Cross-venv SigLIP dispatch when called from `.venvs/wepm-mlx` or `.venvs/sand3d-bpy`
    if use_siglip and not has_torch and MESH3D_PYTHON.is_file():
        try:
            payload = {
                "query": query,
                "lvis_hint": lvis_hint,
                "top_k": top_k,
                "device": device,
                "keep_rejected": keep_rejected,
                "candidates": candidates,
            }
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src")
            env["HF_HOME"] = str(ROOT / "cache" / "hf")
            proc = subprocess.run(
                [str(MESH3D_PYTHON), "-m", "scene_3d.semantic_reranker", "--stdin-json"],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=90,
                env=env,
            )
            for line in proc.stdout.splitlines():
                if line.startswith("__RERANK_JSON__"):
                    rows = json.loads(line[len("__RERANK_JSON__") :])
                    return [RerankCandidate(**r) for r in rows]
        except Exception:
            pass

    # Pre-filter hard negative mismatches first so SigLIP only scores plausible candidates
    expanded_q = _expand_query(query, lvis_hint=lvis_hint)
    valid_indices: list[int] = []
    cand_texts: list[str] = []
    prelim: list[RerankCandidate] = []

    for idx, c in enumerate(candidates):
        uid = str(c.get("uid", ""))
        cap = str(c.get("caption", "")).strip()
        lv = str(c.get("lvis", "")).strip().lower()
        rel = str(c.get("glb_rel_path", c.get("glb_path", "")))
        fts_s = float(c.get("score", c.get("fts_score", 0.0)))
        reason = check_negative_mismatch(query, lv, cap)
        pen = _scene_noise_penalty(query, cap)
        rc = RerankCandidate(
            uid=uid,
            caption=cap,
            lvis=lv,
            glb_rel_path=rel,
            fts_score=round(fts_s, 4),
            penalty=round(pen, 4),
            rejected_reason=reason,
            backend="siglip" if (use_siglip and has_torch) else "lexical",
        )
        prelim.append(rc)
        if reason is None:
            valid_indices.append(idx)
            desc = f"a 3D model of a {lv}: {cap}" if lv else f"a 3D model: {cap}"
            cand_texts.append(desc)

    sem_scores: dict[int, float] = {}
    if use_siglip and has_torch and cand_texts:
        try:
            sims = _siglip_text_similarities(expanded_q, cand_texts, device=device)
            for vi, sim in zip(valid_indices, sims):
                sem_scores[vi] = sim
        except Exception:
            for vi in valid_indices:
                prelim[vi].backend = "lexical"

    # Compute final blended score
    out: list[RerankCandidate] = []
    for idx, rc in enumerate(prelim):
        if rc.rejected_reason is not None:
            rc.semantic_score = 0.0
            rc.final_score = -1.0
            if keep_rejected:
                out.append(rc)
            continue
        lex = _lexical_overlap_score(query, rc.lvis, rc.caption, lvis_hint=lvis_hint)
        if idx in sem_scores:
            sem = sem_scores[idx]
            rc.semantic_score = round(sem, 4)
            rc.final_score = round(0.58 * sem + 0.30 * lex + 0.12 * min(1.0, max(0.0, rc.fts_score)) - rc.penalty, 4)
        else:
            rc.semantic_score = round(lex, 4)
            rc.final_score = round(0.65 * lex + 0.35 * min(1.0, max(0.0, rc.fts_score)) - rc.penalty, 4)
        out.append(rc)

    out.sort(key=lambda r: r.final_score, reverse=True)
    return out[:top_k]


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Multimodal SigLIP Semantic Reranker")
    ap.add_argument("--stdin-json", action="store_true", help="Read rerank payload JSON from stdin")
    args = ap.parse_args()
    if args.stdin_json:
        payload = json.loads(sys.stdin.read())
        res = rerank_candidates(
            query=payload["query"],
            candidates=payload["candidates"],
            lvis_hint=payload.get("lvis_hint"),
            top_k=int(payload.get("top_k", 12)),
            backend="siglip",
            device=payload.get("device", "auto"),
            keep_rejected=bool(payload.get("keep_rejected", False)),
        )
        print("__RERANK_JSON__" + json.dumps([r.to_dict() for r in res], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
