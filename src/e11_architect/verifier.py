"""Verifiable multi-term RLVR rewards & evaluation metrics for E11 (Task A + Task B).

Pure Python + NumPy (no torch/Blender dependency inside core math) so this exact module
runs identically in local M4 MLX evaluation and Colab Pro L4 GRPO-RLVR training.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

import numpy as np

ALLOWED_ROUTES = frozenset({"parametric_cad", "text_to_mesh"})
ALLOWED_ASSET_TYPES = frozenset({"character", "creature", "vehicle", "furniture", "prop"})
ALLOWED_REST_POSES = frozenset({"a_pose_front", "neutral_standing", "hero_3_4"})

_HEX_RE = re.compile(r"^#[0-9A-F]{6}$")
_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")

_BOILERPLATE_PHRASES = (
    "white background",
    "studio background",
    "pure white",
    "studio lighting",
    "diffuse lighting",
    "soft lighting",
    "3/4 view",
    "front view",
    "isometric view",
    "camera",
    "no glare",
    "no text",
    "centered with",
    "3d product render",
    "white margin",
)

_WISPY_PLANT_TERMS = (
    "wispy",
    "scattered",
    "transparent",
    "floating",
    "tiny leaves",
    "sparse leaves",
    "delicate thin leaves",
)

_SOLID_PLANT_TERMS = (
    "solid",
    "cohesive",
    "sculpted",
    "dense",
    "lush",
    "thick",
    "rounded",
    "clustered",
    "chunky",
    "sturdy",
    "compact",
    "ribbed",
    "fleshy",
)

_PHYSICAL_MATERIAL_PARTS = (
    "wood", "wooden", "oak", "walnut", "bamboo", "metal", "metallic", "steel", "brass", "gold", "golden",
    "silver", "chrome", "iron", "aluminum", "plastic", "ceramic", "porcelain", "terracotta", "clay", "stone", "granite",
    "fabric", "cloth", "leather", "rubber", "glass", "enamel", "matte", "glossy", "painted", "woven", "satin", "fur", "scales",
    "handle", "handles", "base", "legs", "frame", "body", "head", "arms", "wheels", "wheel", "tires", "seat", "canopy",
    "lid", "spout", "door", "doors", "blade", "blades", "grille", "shell", "shells", "trunk", "pot", "roof", "wings",
    "armor", "visor", "ears", "tail", "eyes", "crown", "tiers", "shelves", "shade", "cushion", "cushions", "dial",
    "bells", "buttons", "cord", "hull", "propeller", "soleplate", "motor", "stand", "rim", "bezel", "hinge", "rings",
    "fins", "petals", "feathers", "foliage", "leaves", "fronds", "straps", "buckles", "drawers", "teeth", "nozzle",
    "hose", "lens", "screen", "keys", "strings", "flippers", "beak", "horns", "mane", "stripes", "paws", "boots",
    "helmet", "hat", "robe", "coat", "jacket", "gloves", "sash", "stems", "caps", "snout", "neck", "ridges", "sole", "laces",
    "bowl", "plate", "glazed", "sculpted", "plinth", "trunk", "stalks", "pot", "jar", "basket",
    "red", "blue", "green", "yellow", "orange", "brown", "black", "white", "pink", "purple", "gray", "beige", "cream", "tan",
    "crimson", "cobalt", "emerald", "ivory", "bun", "patty", "cheese", "noodles", "rice", "mango", "shrimp", "ribbon", "box",
    "deck", "staves", "hoops", "globe", "meridian", "tripod", "burner", "knobs", "pitcher", "chuck", "battery", "shackle", "needle",
    "shorts", "wraps", "headband", "vest", "belt", "pants", "trousers", "shirt", "cloak", "hood", "mask", "apron", "tunic", "bandages",
    "flange", "bolt", "holes", "collar", "disk", "brushed", "stainless", "drawer", "shelf", "hub", "jaw", "nut", "cap", "flask", "wax", "wick", "mesh", "cup", "gear", "bracket", "claw", "hammer", "wrench",
)


def hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = str(hx).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (128, 128, 128)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_lab(rgb: tuple[int, int, int] | np.ndarray) -> np.ndarray:
    """Convert single sRGB uint8/int triple to CIELAB (D65, L in [0..100], a,b in [-128..127])."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    r, g, b = lin[0], lin[1], lin[2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps, kappa = 0.008856, 903.3
    fx = math.cbrt(max(float(x), 0.0)) if x > eps else (kappa * float(x) + 16.0) / 116.0
    fy = math.cbrt(max(float(y), 0.0)) if y > eps else (kappa * float(y) + 16.0) / 116.0
    fz = math.cbrt(max(float(z), 0.0)) if z > eps else (kappa * float(z) + 16.0) / 116.0
    return np.array([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dtype=np.float32)


def hex_to_lab(hx: str) -> np.ndarray:
    return rgb_to_lab(hex_to_rgb(hx))


def delta_e(hx1: str, hx2: str) -> float:
    return float(np.linalg.norm(hex_to_lab(hx1) - hex_to_lab(hx2)))


def _strip_code_fences(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def parse_json_object(raw: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed_dict, was_clean_raw_json)."""
    s = (raw or "").strip()
    if not s:
        return None, False
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    cleaned = _strip_code_fences(s)
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return None, False
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj, False
    except Exception:
        pass
    return None, False


def parse_json_array(raw: str) -> tuple[list[Any] | None, bool]:
    """Return (parsed_list, was_clean_raw_json)."""
    s = (raw or "").strip()
    if not s:
        return None, False
    try:
        arr = json.loads(s)
        if isinstance(arr, list):
            return arr, True
    except Exception:
        pass
    cleaned = _strip_code_fences(s)
    m = re.search(r"\[.*\]", cleaned, flags=re.S)
    if not m:
        return None, False
    try:
        arr = json.loads(m.group(0))
        if isinstance(arr, list):
            return arr, False
    except Exception:
        pass
    return None, False


def _contains_term(text_low: str, term: str) -> bool:
    t = term.strip().lower()
    if not t:
        return False
    if " " in t or "-" in t:
        return t in text_low
    return re.search(rf"\b{re.escape(t)}\b", text_low) is not None


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def score_task_a(
    raw_text: str,
    gt: dict[str, Any],
    *,
    siglip_sim_fn: Callable[[str, list[str]], list[float]] | None = None,
) -> dict[str, Any]:
    """Score a Task A (Thai/EN -> 3D Blueprint JSON) prediction.

    gt keys:
      route, asset_type, rest_pose, gt_en_anchor,
      required_any_terms (list[str]), forbidden_trap_terms (list[str]),
      hard_negatives (list[str]), is_plant (bool)
    """
    obj, clean_raw = parse_json_object(raw_text)
    if obj is None:
        return {
            "reward": 0.0,
            "r_json": 0.0,
            "r_route_pose": 0.0,
            "r_semantic": 0.0,
            "r_sculptability": 0.0,
            "json_valid": False,
            "route_ok": False,
            "asset_type_ok": False,
            "rest_pose_ok": False,
            "route_pose_exact": False,
            "homonym_noun_ok": False,
            "trap_hit": False,
            "siglip_pos": None,
            "siglip_neg_max": None,
            "word_count": 0,
            "parsed": None,
        }

    route = str(obj.get("route", "")).strip()
    asset_type = str(obj.get("asset_type", "")).strip()
    rest_pose = str(obj.get("rest_pose", "")).strip()
    desc = str(obj.get("core_3d_desc", "")).strip()
    words = [w for w in re.split(r"\s+", desc) if w]
    n_words = len(words)
    desc_low = desc.lower()

    # 1. R_json (0.20)
    enum_score = (
        (0.25 if route in ALLOWED_ROUTES else 0.0)
        + (0.25 if asset_type in ALLOWED_ASSET_TYPES else 0.0)
        + (0.25 if rest_pose in ALLOWED_REST_POSES else 0.0)
        + (0.25 if n_words >= 6 else 0.0)
    )
    extra_keys = set(obj.keys()) - {"route", "asset_type", "rest_pose", "core_3d_desc"}
    r_json = enum_score * (1.0 if not extra_keys else 0.90) * (1.0 if clean_raw else 0.92)
    json_valid = enum_score == 1.0

    # 2. R_route_pose (0.25)
    route_ok = route == gt["route"]
    asset_ok = asset_type == gt["asset_type"]
    pose_ok = rest_pose == gt["rest_pose"]
    r_route_pose = (0.45 if route_ok else 0.0) + (0.30 if asset_ok else 0.0) + (0.25 if pose_ok else 0.0)
    route_pose_exact = route_ok and asset_ok and pose_ok

    # 3. R_semantic (0.35)
    req_terms = gt.get("required_any_terms") or []
    forb_terms = gt.get("forbidden_trap_terms") or []
    has_req = (not req_terms) or any(_contains_term(desc_low, t) for t in req_terms)
    trap_hit = any(_contains_term(desc_low, t) for t in forb_terms)
    has_thai_leak = bool(_THAI_RE.search(desc))
    homonym_noun_ok = bool(has_req and not trap_hit and not has_thai_leak and n_words >= 6)

    siglip_pos = None
    siglip_neg_max = None
    if siglip_sim_fn is not None and n_words >= 3:
        anchor = str(gt["gt_en_anchor"])
        hard_negs = list(gt.get("hard_negatives") or ["unrelated abstract random blob"])
        sims = siglip_sim_fn(desc, [anchor] + hard_negs)
        siglip_pos = float(sims[0])
        siglip_neg_max = float(max(sims[1:])) if len(sims) > 1 else 0.0
        # Empirically calibrated on google/siglip-base-patch16-224 text-to-text cosines:
        # Good 3D descriptions: pos ~0.66-0.85, margin ~+0.25..+0.40; homonym traps: margin <= 0.
        pos_norm = _clamp01((siglip_pos - 0.42) / 0.32)
        margin_norm = _clamp01(((siglip_pos - siglip_neg_max) - 0.02) / 0.24)
        r_sem = 0.50 * pos_norm + 0.50 * margin_norm
        if trap_hit:
            r_sem *= 0.10
        if has_thai_leak:
            r_sem *= 0.40
    else:
        # Deterministic lexical fallback when SigLIP is unavailable
        anchor_tokens = {w for w in re.findall(r"[a-z]{3,}", str(gt["gt_en_anchor"]).lower())}
        desc_tokens = set(re.findall(r"[a-z]{3,}", desc_low))
        overlap = len(anchor_tokens & desc_tokens) / max(len(anchor_tokens), 1)
        r_sem = (0.60 if has_req else 0.0) + 0.40 * _clamp01(overlap * 2.2)
        if trap_hit:
            r_sem *= 0.10
        if has_thai_leak:
            r_sem *= 0.40

    # 4. R_sculptability (0.20)
    if 15 <= n_words <= 38:
        wc_score = 1.0
    elif n_words < 15:
        wc_score = _clamp01((n_words - 6) / 9.0)
    else:
        wc_score = _clamp01(1.0 - (n_words - 38) / 22.0)

    boiler_hits = sum(1 for p in _BOILERPLATE_PHRASES if p in desc_low)
    boiler_score = max(0.0, 1.0 - 0.40 * boiler_hits)

    phys_hits = sum(1 for kw in _PHYSICAL_MATERIAL_PARTS if _contains_term(desc_low, kw))
    phys_score = _clamp01(phys_hits / 3.0)

    if gt.get("is_plant"):
        wispy_hit = any(t in desc_low for t in _WISPY_PLANT_TERMS)
        solid_hit = any(t in desc_low for t in _SOLID_PLANT_TERMS)
        plant_score = 0.0 if wispy_hit else (1.0 if solid_hit else 0.5)
        r_sculpt = 0.30 * wc_score + 0.25 * boiler_score + 0.20 * phys_score + 0.25 * plant_score
    else:
        r_sculpt = 0.40 * wc_score + 0.30 * boiler_score + 0.30 * phys_score
    if has_thai_leak:
        r_sculpt *= 0.30

    # Gate sculptability on semantic relevance so sculpting the wrong homonym object isn't rewarded
    effective_sculpt = r_sculpt * (0.25 + 0.75 * r_sem)
    reward = 0.20 * r_json + 0.25 * r_route_pose + 0.35 * r_sem + 0.20 * effective_sculpt
    if trap_hit:
        reward *= 0.50
    return {
        "reward": round(float(reward), 4),
        "r_json": round(float(r_json), 4),
        "r_route_pose": round(float(r_route_pose), 4),
        "r_semantic": round(float(r_sem), 4),
        "r_sculptability": round(float(r_sculpt), 4),
        "json_valid": json_valid,
        "route_ok": route_ok,
        "asset_type_ok": asset_ok,
        "rest_pose_ok": pose_ok,
        "route_pose_exact": route_pose_exact,
        "homonym_noun_ok": homonym_noun_ok,
        "trap_hit": trap_hit,
        "siglip_pos": round(siglip_pos, 4) if siglip_pos is not None else None,
        "siglip_neg_max": round(siglip_neg_max, 4) if siglip_neg_max is not None else None,
        "word_count": n_words,
        "parsed": {"route": route, "asset_type": asset_type, "rest_pose": rest_pose, "core_3d_desc": desc},
    }


def score_task_b(raw_text: str, gt: dict[str, Any]) -> dict[str, Any]:
    """Score a Task B (CIELAB Semantic 3D Recolor JSON Array) prediction.

    gt keys:
      clusters: list[{hex, name_en, name_th, area_pct}]
      expected_edits: list[{from_hex, to_hex, part}]
      target_parts_groups (optional): list[list[str]] of from_hex grouped by edited part
    """
    arr, clean_raw = parse_json_array(raw_text)
    palette_hexes = {str(c["hex"]).strip().upper() for c in gt["clusters"]}
    gt_edits = [
        {
            "from_hex": str(e["from_hex"]).strip().upper(),
            "to_hex": str(e["to_hex"]).strip().upper(),
            "part": str(e.get("part") or "region"),
        }
        for e in gt["expected_edits"]
    ]
    gt_map = {e["from_hex"]: e for e in gt_edits}
    gt_target_set = set(gt_map.keys())
    untouched_set = palette_hexes - gt_target_set

    if arr is None:
        return {
            "reward": 0.0,
            "r_json_subset": 0.0,
            "r_cluster_f1": 0.0,
            "r_color_lab": 0.0,
            "r_shading_mono": 0.0,
            "json_valid": False,
            "exact_cluster_match": False,
            "untouched_leakage_rate": 0.0,
            "mean_target_delta_e": None,
            "parsed_count": 0,
            "parsed": None,
        }

    pred_map: dict[str, str] = {}
    valid_items = 0
    in_palette_items = 0
    dup_count = 0
    for item in arr:
        if not isinstance(item, dict):
            continue
        fh = str(item.get("from_hex", "")).strip().upper()
        th = str(item.get("to_hex", "")).strip().upper()
        if not _HEX_RE.match(fh) or not _HEX_RE.match(th):
            continue
        valid_items += 1
        if fh in palette_hexes:
            in_palette_items += 1
            if fh in pred_map:
                dup_count += 1
            else:
                pred_map[fh] = th

    # 1. R_json_subset (0.20)
    if len(arr) == 0:
        r_json_subset = 0.0
    else:
        valid_ratio = valid_items / len(arr)
        subset_ratio = in_palette_items / max(valid_items, 1)
        dup_pen = max(0.0, 1.0 - 0.25 * dup_count)
        r_json_subset = valid_ratio * subset_ratio * dup_pen * (1.0 if clean_raw else 0.92)
    json_valid = (len(arr) > 0) and (valid_items == len(arr)) and (in_palette_items == len(arr)) and (dup_count == 0)

    # 2. R_cluster_f1 (0.40) + Untouched Leakage Rate
    pred_set = set(pred_map.keys())
    tp = len(pred_set & gt_target_set)
    fp = len(pred_set - gt_target_set)
    fn = len(gt_target_set - pred_set)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    r_cluster_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    untouched_leakage = (len(pred_set & untouched_set) / len(untouched_set)) if untouched_set else 0.0

    # 3. R_color_lab (0.25): perceptual deltaE accuracy across ALL gt target clusters
    lab_scores: list[float] = []
    matched_des: list[float] = []
    for fh, ge in gt_map.items():
        if fh not in pred_map:
            lab_scores.append(0.0)
            continue
        de = delta_e(pred_map[fh], ge["to_hex"])
        matched_des.append(de)
        # Allow natural shade nuance (<=14 dE = 1.0), smooth exponential decay beyond
        lab_scores.append(1.0 if de <= 14.0 else math.exp(-(de - 14.0) / 26.0))
    r_color_lab = float(np.mean(lab_scores)) if lab_scores else 0.0

    # 4. R_shading_mono (0.15): darker input L* -> darker output L* within each target part
    groups: dict[str, list[str]] = {}
    for ge in gt_edits:
        groups.setdefault(ge["part"], []).append(ge["from_hex"])

    mono_scores: list[float] = []
    for part_hexes in groups.values():
        present = [h for h in part_hexes if h in pred_map]
        if not present:
            mono_scores.append(0.0)
            continue
        if len(part_hexes) == 1:
            fh = part_hexes[0]
            l_diff = abs(float(hex_to_lab(pred_map[fh])[0]) - float(hex_to_lab(gt_map[fh]["to_hex"])[0]))
            mono_scores.append(_clamp01(1.0 - max(0.0, l_diff - 12.0) / 30.0))
            continue
        in_L = {h: float(hex_to_lab(h)[0]) for h in present}
        out_L = {h: float(hex_to_lab(pred_map[h])[0]) for h in present}
        pair_scores: list[float] = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                hi, hj = present[i], present[j]
                diff_in = in_L[hi] - in_L[hj]
                if abs(diff_in) < 5.0:
                    continue
                diff_out = out_L[hi] - out_L[hj]
                if diff_in * diff_out > 0 and abs(diff_out) >= 2.0:
                    pair_scores.append(1.0)
                elif abs(diff_out) < 2.0:
                    # Collapsed to flat identical color (loses 3D shading contrast)
                    pair_scores.append(0.25)
                else:
                    # Inverted shading (highlight darker than shadow)
                    pair_scores.append(0.0)
        if pair_scores:
            coverage = len(present) / len(part_hexes)
            mono_scores.append(float(np.mean(pair_scores)) * coverage)
        else:
            # All input shades had near-identical L*; credit coverage if output L* is close
            l_errs = [abs(out_L[h] - float(hex_to_lab(gt_map[h]["to_hex"])[0])) for h in present]
            coverage = len(present) / len(part_hexes)
            mono_scores.append(_clamp01(1.0 - max(0.0, float(np.mean(l_errs)) - 12.0) / 30.0) * coverage)
    r_shading_mono = float(np.mean(mono_scores)) if mono_scores else 0.0

    reward = 0.20 * r_json_subset + 0.40 * r_cluster_f1 + 0.25 * r_color_lab + 0.15 * r_shading_mono
    return {
        "reward": round(float(reward), 4),
        "r_json_subset": round(float(r_json_subset), 4),
        "r_cluster_f1": round(float(r_cluster_f1), 4),
        "r_color_lab": round(float(r_color_lab), 4),
        "r_shading_mono": round(float(r_shading_mono), 4),
        "json_valid": json_valid,
        "exact_cluster_match": (pred_set == gt_target_set),
        "untouched_leakage_rate": round(float(untouched_leakage), 4),
        "mean_target_delta_e": round(float(np.mean(matched_des)), 2) if matched_des else None,
        "parsed_count": len(pred_map),
        "parsed": [{"from_hex": fh, "to_hex": th} for fh, th in pred_map.items()],
    }
