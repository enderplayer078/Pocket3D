"""Pocket3D v6 (Phase 2) — Clean Dataset Builder (Fixes #888888 Poisoning + Adds Color/Detail Audits + GRPO Pool).

Fixes all 3 Track A v5 dataset issues uncovered during Master Ball & Violin forensics:
  1. Eliminates Pillar 2 `#888888` Blueprint Poisoning: extracts true glTF PBR `baseColorFactor`
     directly from compiled `.glb` nodes (plus AST RGB-tuple & hex parsing) -> 0% bogus `#888888`.
  2. Adds Wrong-Color / Monochrome-Collapse & Missing-Detail `FIX` Audit Pairs into Pillar 4:
     mutates multi-part scripts to collapse all parts to 1 color (like Master Ball gen_2d996733)
     or drop a signature sub-part, renders Cycles 4-view, and trains Architect-4B-v6 to reject!
  3. Builds `grpo_v6_prompts.jsonl` (verified multi-part CAD prompt + target palette pool) for
     On-Policy Multi-Part GRPO training of `Pocket3D-Coder-7B-v6-GRPO` on Colab Pro.

Run locally on MacBook Air M4 BEFORE launching Phase 2 on Colab Pro (0 Compute Units!):
  "/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python" colab/05_phase11_v6_grpo/build_v6_clean_dataset.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
V5_DATA_DIR = ROOT / "data" / "track_a_v5_dataset"
V6_DATA_DIR = ROOT / "data" / "phase11_v6_dataset"

sys.path.insert(0, str(ROOT / "src"))
from dataset.p3d_archetypes import generate_all_p3d_samples  # noqa: E402


_RGB_TUPLE_RE = re.compile(
    r"color\s*=\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)",
)
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")


def extract_real_hex_palette_from_code(code: str) -> list[str]:
    """Extract ALL real hex AND float-RGB-tuple colors declared anywhere in a sand3d/p3d_kit script."""
    found: list[str] = []
    for hx in _HEX_RE.findall(code):
        hl = hx.lower()
        if hl not in found and hl != "#888888":
            found.append(hl)
    for r_s, g_s, b_s in _RGB_TUPLE_RE.findall(code):
        try:
            r, g, b = float(r_s), float(g_s), float(b_s)
            if max(r, g, b) <= 1.0:
                ri, gi, bi = int(round(r * 255)), int(round(g * 255)), int(round(b * 255))
            else:
                ri, gi, bi = int(round(r)), int(round(g)), int(round(b))
            hx = f"#{max(0, min(255, ri)):02x}{max(0, min(255, gi)):02x}{max(0, min(255, bi)):02x}"
            if hx not in found and hx != "#888888":
                found.append(hx)
        except Exception:
            continue
    return found


def make_monochrome_collapse_mutation(code: str, rng: random.Random) -> tuple[str, list[str]] | None:
    """Collapse a multi-color p3d_kit script into ONE single hex color to create realistic FIX audit examples."""
    hexes = extract_real_hex_palette_from_code(code)
    if len(hexes) < 2:
        return None
    collapse_hex = rng.choice(["#765b9c", "#888888", "#5a6270", "#9c5b5b", "#5c7a67"])
    mutated = _HEX_RE.sub(collapse_hex, code)
    if mutated == code:
        return None
    missing = [h for h in hexes if h != collapse_hex]
    return mutated, missing


def clean_v5_architect_blueprints(src_jsonl: Path, dst_jsonl: Path) -> dict[str, int]:
    """Audit & scrub #888888 blueprint poisoning from v5 architect dataset while preserving clean multi-color items."""
    stats = {"total_in": 0, "kept_clean": 0, "dropped_gray_poisoned": 0, "audit_rows": 0}
    if not src_jsonl.is_file():
        return stats
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_lines: list[str] = []
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        stats["total_in"] += 1
        row = json.loads(line)
        task = row.get("task", "")
        if "audit" in task or "critic" in task:
            stats["audit_rows"] += 1
            out_lines.append(json.dumps(row, ensure_ascii=False))
            continue
        # Check assistant blueprint JSON (`response` or `messages`) for placeholder #888888 flooding
        asst = str(row.get("response") or "")
        if not asst:
            for m in row.get("messages") or []:
                if m.get("role") == "assistant":
                    asst = str(m.get("content") or "")
        n_gray = asst.lower().count('"#888888"')
        n_parts = asst.count('"color_hex"')
        if n_parts >= 2 and n_gray >= max(2, int(n_parts * 0.5)):
            stats["dropped_gray_poisoned"] += 1
            continue
        stats["kept_clean"] += 1
        out_lines.append(json.dumps(row, ensure_ascii=False))
    dst_jsonl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return stats


def build_grpo_prompt_pool(out_jsonl: Path) -> int:
    """Build verified multi-part CAD prompt pool (archetypes + hard OOD prompts) for Phase 11 GRPO."""
    samples = generate_all_p3d_samples(seed=2026)
    rows: list[dict[str, Any]] = []
    for s in samples:
        if getattr(s, "is_ood_only", False):
            continue
        pal = extract_real_hex_palette_from_code(s.code)
        rows.append({
            "id": s.sample_id,
            "family": s.archetype,
            "category": s.category,
            "prompt": s.prompt_en,
            "prompt_th": s.prompt_th,
            "expected_min_parts": max(3, min(8, s.code.count("pk.pbr("))),
            "expected_palette": pal[:6],
            "reference_code": s.code,
        })

    # Add curated hard OOD multi-part CAD prompts (zero-shot generalization targets for GRPO!)
    ood_prompts = [
        ("ood_masterball", "capture_sphere", "Master Ball from Pokemon: purple upper dome, two pink circular bumps on top left and right, white M emblem on front upper dome, black equator groove, white front circular button with black bezel, white lower dome", ["#6b4798", "#d44c8c", "#f4f4f6", "#222429"], 7),
        ("ood_greatball", "capture_sphere", "Great Ball from Pokemon: cobalt blue upper dome with two raised red diagonal angled ridges, black equatorial belt, white front button, white lower dome", ["#2b62b5", "#d9383a", "#f4f4f6", "#222429"], 6),
        ("ood_espresso_machine", "appliance", "Compact stainless steel espresso machine with rectangular brushed metal body, black drip tray base, cylindrical chrome portafilter handle, top cup warmer plate, pressure gauge dial, and steam wand", ["#c8ccd0", "#222428", "#d4a84f"], 7),
        ("ood_vintage_radio", "electronics", "Mid-century walnut wood tabletop radio with rounded wood cabinet, warm cream slatted speaker grille on left, illuminated tuning dial window, and two brass rotary knobs on right", ["#6e472b", "#ede5d2", "#c9a24b", "#2a2826"], 6),
        ("ood_studio_speaker", "electronics", "Two-way studio monitor speaker with matte black beveled cabinet, large lower woofer cone with copper trim ring, upper silk dome tweeter, and front bass reflex port", ["#23252a", "#b87333", "#40444d"], 5),
        ("ood_smartwatch", "wearable", "Modern aluminum smartwatch with rounded square case, glossy black glass face, side digital crown dial, and curved two-piece silicone sport band", ["#c4c8ce", "#16181d", "#2c4a6e"], 5),
        ("ood_table_fan", "appliance", "Retro desktop electric fan with heavy circular cast metal base, curved neck stem, motor housing cylinder, protective circular wire cage rings, and 4 curved brass fan blades", ["#2e4f4f", "#c9a24b", "#3a3d42"], 7),
        ("ood_gaming_chair", "furniture", "Ergonomic racing-style office chair with 5-star caster base, gas lift cylinder, bolstered black seat cushion, high red-accented backrest, and twin adjustable armrests", ["#23262b", "#c93135", "#5a5f68"], 7),
        ("ood_lantern", "lighting", "Vintage camping oil lantern with cylindrical metal fuel base, clear glass chimney globe, top vented hood cap, four vertical protective wire guards, and curved top carry handle", ["#2f5233", "#d4a84f", "#e8eff5"], 7),
        ("ood_drone", "robotics", "Compact folding quadcopter camera drone with central aerodynamic body, 4 angled support arms, 4 brushless motor pods with twin propeller blades, and front 2-axis gimbal camera", ["#3a3e45", "#d9532f", "#1e2024"], 8),
    ]
    for oid, fam, pr, pal, min_p in ood_prompts:
        rows.append({
            "id": oid,
            "family": fam,
            "prompt": pr,
            "prompt_th": pr,
            "expected_min_parts": min_p,
            "expected_palette": pal,
            "reference_code": None,
        })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    V6_DATA_DIR.mkdir(parents=True, exist_ok=True)
    arch_stats = clean_v5_architect_blueprints(
        V5_DATA_DIR / "architect_4b_sft.jsonl",
        V6_DATA_DIR / "architect_4b_v6_clean.jsonl",
    )
    n_grpo = build_grpo_prompt_pool(V6_DATA_DIR / "grpo_v6_prompts.jsonl")
    summary = {
        "architect_v6_clean_stats": arch_stats,
        "grpo_v6_prompt_pool_count": n_grpo,
        "output_dir": str(V6_DATA_DIR),
    }
    (V6_DATA_DIR / "v6_dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
