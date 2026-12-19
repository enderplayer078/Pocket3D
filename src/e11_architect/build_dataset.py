"""Build strictly leak-free E11-Bench-50 + Training Dataset (2,000 SFT + 350 GRPO) on External SSD.

Outputs under /Volumes/A/AI Workshop II/data/e11_wepm4b_architect/:
  - e11_bench_50.json       (25 Thai3D-Hard-25 + 25 Recolor-25 from real v9.5 GLBs)
  - sft_train.jsonl         (1,850 verified SFT rows: Task A + Task B)
  - sft_val.jsonl           (150 verified SFT rows: Task A + Task B)
  - grpo_prompts.jsonl      (350 RLVR prompts: 200 Task A + 150 Task B)
  - dataset_audit.json      (0% leakage & 100% verifier integrity audit)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.e11_architect.catalog_task_a import (  # noqa: E402
    HELD_OUT_EN_STEMS,
    HELD_OUT_THAI_STEMS,
    TASK_A_CATALOG,
)
from src.e11_architect.prompts import build_task_a_prompt, build_task_b_prompt  # noqa: E402
from src.e11_architect.verifier import hex_to_lab, score_task_a, score_task_b  # noqa: E402
from src.mesh_3d.mesh_color_editor import (  # noqa: E402
    _lab_to_srgb_u8,
    _perceptual_color_name,
    _rgb_to_hex,
    extract_dominant_uv_clusters,
)

OUT_DIR = ROOT / "data" / "e11_wepm4b_architect"


# ---------------------------------------------------------------------------
# Color Target Library (Perceptually Grounded CIELAB Midtones)
# ---------------------------------------------------------------------------

COLOR_TARGETS: dict[str, dict[str, Any]] = {
    "ferrari_red": {"th": "สีแดงเฟอร์รารี่", "en": "vivid Ferrari red", "hex": "#D91E18"},
    "crimson_red": {"th": "สีแดงสด", "en": "bright crimson red", "hex": "#C92424"},
    "cobalt_blue": {"th": "สีน้ำเงินโคบอลต์", "en": "cobalt blue", "hex": "#1B52B8"},
    "pastel_sky": {"th": "สีฟ้าพาสเทล", "en": "pastel sky blue", "hex": "#8AC4E8"},
    "navy_blue": {"th": "สีน้ำเงินเข้ม", "en": "deep navy blue", "hex": "#1B3566"},
    "emerald_green": {"th": "สีเขียวมรกต", "en": "bright emerald green", "hex": "#1F9D55"},
    "mint_green": {"th": "สีเขียวมิ้นต์", "en": "pastel mint green", "hex": "#72C8A8"},
    "olive_green": {"th": "สีเขียวมะกอก", "en": "matte olive green", "hex": "#5E7332"},
    "sunny_yellow": {"th": "สีเหลืองสด", "en": "bright sunshine yellow", "hex": "#E6B81E"},
    "golden_gold": {"th": "สีทอง", "en": "metallic gold", "hex": "#D4A438"},
    "tangerine_orange": {"th": "สีส้มสด", "en": "vibrant tangerine orange", "hex": "#E66B1F"},
    "royal_purple": {"th": "สีม่วงเข้ม", "en": "royal purple", "hex": "#6D32A8"},
    "lavender": {"th": "สีม่วงลาเวนเดอร์", "en": "soft lavender purple", "hex": "#A989D6"},
    "coral_pink": {"th": "สีชมพูสด", "en": "vivid coral pink", "hex": "#E65C8A"},
    "pastel_pink": {"th": "สีชมพูพาสเทล", "en": "soft pastel pink", "hex": "#ED9FB2"},
    "matte_black": {"th": "สีดำด้าน", "en": "matte charcoal black", "hex": "#222428"},
    "pearl_white": {"th": "สีขาวมุก", "en": "clean pearl white", "hex": "#E8EAEE"},
    "silver_gray": {"th": "สีเงินเทา", "en": "brushed silver gray", "hex": "#9CA4AD"},
    "walnut_brown": {"th": "สีน้ำตาลวอลนัท", "en": "rich walnut brown", "hex": "#6E4325"},
    "cream_beige": {"th": "สีครีมเบจ", "en": "warm cream beige", "hex": "#DECBB0"},
    "turquoise": {"th": "สีฟ้าเทอร์ควอยซ์", "en": "vivid turquoise", "hex": "#22A6B3"},
    "burgundy": {"th": "สีแดงเบอร์กันดี", "en": "deep burgundy red", "hex": "#7D1A2B"},
}

# Material/color modifiers for Task A diversity
TASK_A_STYLE_MODS: list[tuple[str, str, str]] = [
    ("สีแดงสด", "bright crimson red", "glossy crimson red painted surfaces"),
    ("สีน้ำเงินโคบอลต์", "cobalt blue", "satin cobalt blue painted surfaces"),
    ("สีเขียวมรกต", "emerald green", "matte emerald green material"),
    ("สีเหลืองมัสตาร์ด", "warm mustard yellow", "matte mustard yellow material"),
    ("สีดำด้าน", "matte charcoal black", "matte charcoal black surfaces"),
    ("สีขาวมินิมอล", "minimalist matte white", "clean matte white material"),
    ("สีทองเหลืองวินเทจ", "vintage antique brass", "aged brushed brass metal"),
    ("สีพาสเทลฟ้า", "soft pastel sky blue", "smooth pastel sky blue matte coating"),
    ("สีชมพูพาสเทล", "soft pastel pink", "smooth pastel pink matte coating"),
    ("สีส้มคอรัล", "vibrant coral orange", "matte coral orange painted surfaces"),
]


def _lab_to_hex(lab: np.ndarray) -> str:
    clipped = np.array([
        np.clip(float(lab[0]), 6.0, 96.0),
        np.clip(float(lab[1]), -110.0, 110.0),
        np.clip(float(lab[2]), -110.0, 110.0),
    ], dtype=np.float32)
    rgb = _lab_to_srgb_u8(clipped)
    return _rgb_to_hex(rgb)


def shaded_targets_for_clusters(from_hexes: list[str], target_base_hex: str) -> list[str]:
    """Compute shading-monotonic target hexes preserving highlight-to-shadow order without clipping."""
    t_lab = hex_to_lab(target_base_hex)
    in_Ls = [float(hex_to_lab(h)[0]) for h in from_hexes]
    if len(in_Ls) == 1:
        return [target_base_hex.upper()]

    lo_in, hi_in = min(in_Ls), max(in_Ls)
    span_in = hi_in - lo_in
    # Map input L* span smoothly into a realistic non-clipped target L* band around target_base_hex
    t_L = float(t_lab[0])
    if t_L >= 84.0:
        band_lo, band_hi = max(68.0, t_L - 22.0), 96.0
    elif t_L <= 22.0:
        band_lo, band_hi = 6.0, min(36.0, t_L + 22.0)
    else:
        half = min(22.0, max(10.0, 0.55 * span_in))
        band_lo, band_hi = max(12.0, t_L - half), min(90.0, t_L + half)

    out: list[str] = []
    for l_in in in_Ls:
        frac = (l_in - lo_in) / span_in if span_in > 1e-3 else 0.5
        new_L = band_lo + frac * (band_hi - band_lo)
        c_scale = 0.80 if new_L < 22.0 else (0.88 if new_L > 84.0 else 1.0)
        new_lab = np.array([new_L, float(t_lab[1]) * c_scale, float(t_lab[2]) * c_scale], dtype=np.float32)
        out.append(_lab_to_hex(new_lab))
    return out


# ---------------------------------------------------------------------------
# 1. Held-Out Suite A: Thai3D-Hard-25 (EXACTLY 25 prompts from E11 Plan)
# ---------------------------------------------------------------------------

def build_thai3d_hard_25() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [
        # --- 5 Thai Homonym Traps ---
        {
            "id": "th_hom_01_fan", "group": "homonym_trap", "prompt": "พัดลม",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "modern electric table cooling fan with round protective wire mesh grille, three curved blades, motor housing, neck stand, and stable base with speed buttons",
            "required_any_terms": ["fan", "blades", "grille", "electric"],
            "forbidden_trap_terms": ["flower", "petal", "sunflower", "paper fan", "hand fan", "pinwheel"],
            "hard_negatives": ["yellow blooming flower with wide petals", "traditional folding paper hand fan", "toy paper pinwheel"],
            "is_plant": False,
        },
        {
            "id": "th_hom_02_cactus", "group": "homonym_trap", "prompt": "ต้นกระบองเพชร",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "solid sculpted ribbed green saguaro cactus plant with curved side arms and tiny spines planted in a matte terracotta clay pot",
            "required_any_terms": ["cactus", "saguaro", "succulent"],
            "forbidden_trap_terms": ["banana", "club", "weapon", "diamond", "mace"],
            "hard_negatives": ["tropical banana tree with broad leaves", "wooden medieval war club weapon", "sparkling faceted diamond gemstone"],
            "is_plant": True,
        },
        {
            "id": "th_hom_03_snail", "group": "homonym_trap", "prompt": "หอยทาก",
            "route": "text_to_mesh", "asset_type": "creature", "rest_pose": "neutral_standing",
            "gt_en_anchor": "cute garden land snail creature with a coiled spiral brown shell on its back, soft tan elongated body, and two upright eyestalk antennae",
            "required_any_terms": ["snail", "spiral", "shell"],
            "forbidden_trap_terms": ["clam", "oyster", "scallop", "slug"],
            "hard_negatives": ["flat ocean scallop bivalve seashell", "raw oyster on half shell"],
            "is_plant": False,
        },
        {
            "id": "th_hom_04_bench", "group": "homonym_trap", "prompt": "ม้านั่ง",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "sturdy outdoor wooden park bench with horizontal slatted wood seat, angled wooden backrest slats, curved dark iron armrests, and four legs",
            "required_any_terms": ["bench", "seat", "slatted"],
            "forbidden_trap_terms": ["horse", "pony", "stallion", "hooves", "saddle"],
            "hard_negatives": ["galloping brown farm horse animal with saddle", "wooden rocking horse toy"],
            "is_plant": False,
        },
        {
            "id": "th_hom_05_iron", "group": "homonym_trap", "prompt": "เตารีด",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "modern electric steam clothing iron with a pointed metallic stainless soleplate, ergonomic curved plastic handle, water tank window, and rotary temperature dial",
            "required_any_terms": ["iron", "soleplate", "steam"],
            "forbidden_trap_terms": ["barbell", "ingot", "stove", "oven", "anvil"],
            "hard_negatives": ["heavy cast iron metal ingot bar", "double burner kitchen gas stove", "blacksmith iron anvil"],
            "is_plant": False,
        },

        # --- 5 Thai Cultural Objects ---
        {
            "id": "th_cul_01_tuktuk", "group": "thai_cultural", "prompt": "รถตุ๊กตุ๊ก",
            "route": "text_to_mesh", "asset_type": "vehicle", "rest_pose": "hero_3_4",
            "gt_en_anchor": "iconic Thai three-wheeled tuk-tuk auto-rickshaw with blue painted metal cab, striped yellow canopy roof, front handlebar windshield, passenger bench, and black rubber wheels",
            "required_any_terms": ["tuk-tuk", "tuktuk", "auto-rickshaw", "rickshaw", "three-wheeled"],
            "forbidden_trap_terms": ["sedan", "boat", "bicycle"],
            "hard_negatives": ["modern four-door passenger sedan car", "wooden river sailboat"],
            "is_plant": False,
        },
        {
            "id": "th_cul_02_chada", "group": "thai_cultural", "prompt": "ชฎา",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "ornate traditional golden Thai Chada royal dance crown headdress with tiered tapering spire peak, intricate embossed filigree bands, ear ornaments, and jeweled accents",
            "required_any_terms": ["chada", "crown", "headdress", "spire"],
            "forbidden_trap_terms": ["helmet", "straw hat", "baseball cap"],
            "hard_negatives": ["modern motorcycle racing helmet", "woven farmer straw sun hat"],
            "is_plant": False,
        },
        {
            "id": "th_cul_03_kratib", "group": "thai_cultural", "prompt": "กระติ๊บข้าวเหนียว",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "traditional Thai Kratib cylindrical woven bamboo sticky rice basket with tight-fitting domed lid, flared woven base pedestal, and braided shoulder cord",
            "required_any_terms": ["kratib", "bamboo", "basket", "sticky rice"],
            "forbidden_trap_terms": ["bowl", "plate", "rice cooker"],
            "hard_negatives": ["white electric kitchen rice cooker", "ceramic ramen noodle bowl"],
            "is_plant": False,
        },
        {
            "id": "th_cul_04_pinto", "group": "thai_cultural", "prompt": "ปิ่นโต",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "traditional Thai Pinto stacked multi-tier enamel metal tiffin food carrier with four nested cylindrical containers, top lid, locking side frame, and arched carry handle",
            "required_any_terms": ["pinto", "tiffin", "carrier", "stacked"],
            "forbidden_trap_terms": ["basket", "kettle", "pot"],
            "hard_negatives": ["woven bamboo basket", "electric water kettle with spout"],
            "is_plant": False,
        },
        {
            "id": "th_cul_05_longtail", "group": "thai_cultural", "prompt": "เรือหางยาว",
            "route": "text_to_mesh", "asset_type": "vehicle", "rest_pose": "hero_3_4",
            "gt_en_anchor": "traditional Thai wooden longtail river boat with slender curved planked hull, high upturned bow wrapped in colorful ribbons, wooden bench seats, and long rear propeller shaft",
            "required_any_terms": ["longtail", "boat", "hull"],
            "forbidden_trap_terms": ["submarine", "sailboat", "yacht"],
            "hard_negatives": ["yellow deep-sea research submarine", "tall-masted canvas sailboat"],
            "is_plant": False,
        },

        # --- 5 Everyday Appliances & Sculptable Foliage ---
        {
            "id": "th_app_01_fridge", "group": "appliance_foliage", "prompt": "ตู้เย็น",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "tall upright modern kitchen refrigerator with brushed stainless steel double doors, upper freezer compartment, vertical metallic bar handles, and rounded edges",
            "required_any_terms": ["refrigerator", "fridge", "freezer"],
            "forbidden_trap_terms": ["wardrobe", "bookshelf", "washing machine"],
            "hard_negatives": ["wooden bedroom wardrobe closet", "open wooden bookshelf cabinet"],
            "is_plant": False,
        },
        {
            "id": "th_app_02_microwave", "group": "appliance_foliage", "prompt": "ไมโครเวฟ",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "compact rectangular countertop microwave oven with dark tinted glass viewing door, vertical grip handle, right-side digital LED display, and tactile keypad buttons",
            "required_any_terms": ["microwave", "oven", "door"],
            "forbidden_trap_terms": ["television", "radio", "toaster"],
            "hard_negatives": ["vintage wooden box television with antennas", "two-slice chrome bread toaster"],
            "is_plant": False,
        },
        {
            "id": "th_app_03_kettle", "group": "appliance_foliage", "prompt": "กาน้ำร้อน",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "modern electric water kettle with brushed stainless cylindrical body, pointed pouring spout, hinged top lid, ergonomic curved black handle, and round power base",
            "required_any_terms": ["kettle", "spout", "handle"],
            "forbidden_trap_terms": ["blender", "mug", "rice cooker"],
            "hard_negatives": ["ceramic coffee mug", "electric countertop rice cooker"],
            "is_plant": False,
        },
        {
            "id": "th_app_04_tree", "group": "appliance_foliage", "prompt": "ต้นไม้",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "stylized 3D deciduous tree with a sturdy textured brown trunk, spreading thick roots, and a lush dense solid rounded green foliage canopy of cohesive sculpted leaf clusters",
            "required_any_terms": ["tree", "trunk", "canopy", "foliage"],
            "forbidden_trap_terms": ["wispy", "scattered", "transparent", "floating", "cactus"],
            "hard_negatives": ["spiky desert saguaro cactus in pot", "sparse transparent floating green dots"],
            "is_plant": True,
        },
        {
            "id": "th_app_05_alarm", "group": "appliance_foliage", "prompt": "นาฬิกาปลุก",
            "route": "text_to_mesh", "asset_type": "prop", "rest_pose": "hero_3_4",
            "gt_en_anchor": "classic retro twin-bell bedside alarm clock with round painted metal casing, clear white numbered dial face with black hands, two chrome top bells, hammer, and twin feet",
            "required_any_terms": ["alarm", "clock", "bells", "dial"],
            "forbidden_trap_terms": ["compass", "radio", "wristwatch"],
            "hard_negatives": ["pocket brass navigation compass", "vintage wooden tabletop radio"],
            "is_plant": False,
        },

        # --- 5 Rig-Ready Characters & Creatures ---
        {
            "id": "th_chr_01_robot", "group": "rig_character_creature", "prompt": "ตัวละครหุ่นยนต์นักผจญภัย",
            "route": "text_to_mesh", "asset_type": "character", "rest_pose": "a_pose_front",
            "gt_en_anchor": "stylized humanoid adventurer robot hero with blue metallic armored chest, rounded helmet head with glowing visor, articulated shoulder joints, utility backpack, and sturdy boots",
            "required_any_terms": ["robot", "visor", "armor", "metallic"],
            "forbidden_trap_terms": ["knight", "astronaut", "wizard"],
            "hard_negatives": ["medieval steel knight with plume", "arcane wizard in blue robe"],
            "is_plant": False,
        },
        {
            "id": "th_chr_02_knight", "group": "rig_character_creature", "prompt": "อัศวินเกราะเงิน",
            "route": "text_to_mesh", "asset_type": "character", "rest_pose": "a_pose_front",
            "gt_en_anchor": "medieval humanoid knight warrior clad in polished silver steel plate armor, visored closed helmet, broad shoulder pauldrons, belted tabard tunic, armored gauntlets, and sabaton boots",
            "required_any_terms": ["knight", "armor", "silver", "steel"],
            "forbidden_trap_terms": ["robot", "samurai", "astronaut"],
            "hard_negatives": ["futuristic blue sci-fi robot", "crimson Japanese samurai warrior"],
            "is_plant": False,
        },
        {
            "id": "th_chr_03_elephant", "group": "rig_character_creature", "prompt": "ลูกช้างหูชมพู",
            "route": "text_to_mesh", "asset_type": "creature", "rest_pose": "neutral_standing",
            "gt_en_anchor": "cute sculpted gray baby elephant creature with large floppy ears lined in soft pastel pink, curved flexible trunk, gentle dark eyes, four sturdy rounded legs, and tiny tail",
            "required_any_terms": ["elephant", "trunk", "ears", "pink"],
            "forbidden_trap_terms": ["panda", "koala", "hippo"],
            "hard_negatives": ["black and white giant panda bear", "fluffy gray Australian koala"],
            "is_plant": False,
        },
        {
            "id": "th_chr_04_owl", "group": "rig_character_creature", "prompt": "นกฮูก",
            "route": "text_to_mesh", "asset_type": "creature", "rest_pose": "neutral_standing",
            "gt_en_anchor": "plump woodland barn owl creature with layered warm brown and cream sculpted plumage, large round golden eyes framed by facial disks, small hooked beak, folded wings, and talons",
            "required_any_terms": ["owl", "beak", "wings", "eyes"],
            "forbidden_trap_terms": ["penguin", "parrot", "duck"],
            "hard_negatives": ["colorful scarlet macaw parrot", "black and white Antarctic penguin"],
            "is_plant": False,
        },
        {
            "id": "th_chr_05_fox", "group": "rig_character_creature", "prompt": "สุนัขจิ้งจอก",
            "route": "text_to_mesh", "asset_type": "creature", "rest_pose": "neutral_standing",
            "gt_en_anchor": "slender stylized woodland red fox creature with vibrant orange-red fur, pointed triangular black-tipped ears, cream cheeks and chest, slender dark paws, and thick white-tipped bushy tail",
            "required_any_terms": ["fox", "ears", "tail"],
            "forbidden_trap_terms": ["corgi", "cat", "shiba"],
            "hard_negatives": ["short-legged Welsh Corgi dog", "striped orange house cat"],
            "is_plant": False,
        },

        # --- 5 Exact-mm Multi-Mesh CAD Furniture Prompts ---
        {
            "id": "th_cad_01_table", "group": "cad_furniture", "prompt": "โต๊ะไม้กว้าง 150 ซม.",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "sturdy rectangular solid oak wooden dining table measuring 150 cm wide with beveled tabletop plank, clean structural apron rails, and four straight tapered wooden legs",
            "required_any_terms": ["table", "wood", "wooden", "legs"],
            "forbidden_trap_terms": ["chair", "sofa", "bed"],
            "hard_negatives": ["upholstered three-seat sofa", "wooden dining chair with backrest"],
            "is_plant": False,
        },
        {
            "id": "th_cad_02_chair", "group": "cad_furniture", "prompt": "เก้าอี้ไม้",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "classic minimalist wooden dining chair featuring a contoured flat seat, curved slatted vertical backrest, reinforcing side stretchers, and four sturdy angled timber legs",
            "required_any_terms": ["chair", "seat", "backrest"],
            "forbidden_trap_terms": ["stool", "sofa", "table"],
            "hard_negatives": ["backless tall bar stool", "four-legged rectangular dining table"],
            "is_plant": False,
        },
        {
            "id": "th_cad_03_bookshelf", "group": "cad_furniture", "prompt": "ชั้นหนังสือ 4 ชั้น",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "upright four-tier wooden bookshelf cabinet with tall rectangular outer frame, four evenly spaced horizontal shelves, solid wooden back panel, and recessed bottom plinth",
            "required_any_terms": ["bookshelf", "shelf", "shelves", "four"],
            "forbidden_trap_terms": ["wardrobe", "fridge", "desk"],
            "hard_negatives": ["two-door closed bedroom wardrobe", "kitchen stainless steel refrigerator"],
            "is_plant": False,
        },
        {
            "id": "th_cad_04_lamp", "group": "cad_furniture", "prompt": "โคมไฟตั้งโต๊ะ",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "modern tabletop desk lamp with angled conical matte metal lampshade, articulated hinged support arm, vertical stem, and weighted round base with power switch",
            "required_any_terms": ["lamp", "shade", "lampshade", "base"],
            "forbidden_trap_terms": ["lantern", "flashlight", "candle"],
            "hard_negatives": ["handheld metal LED flashlight", "vintage hurricane oil camp lantern"],
            "is_plant": False,
        },
        {
            "id": "th_cad_05_sofa", "group": "cad_furniture", "prompt": "โซฟา 3 ที่นั่ง",
            "route": "parametric_cad", "asset_type": "furniture", "rest_pose": "hero_3_4",
            "gt_en_anchor": "modern three-seater upholstered fabric sofa featuring three plush seat cushions, matching padded back cushions, squared supportive armrests, and four tapered wooden legs",
            "required_any_terms": ["sofa", "couch", "cushions", "armrests"],
            "forbidden_trap_terms": ["bed", "chair", "bench"],
            "hard_negatives": ["wooden queen bedroom platform bed", "outdoor slatted wooden park bench"],
            "is_plant": False,
        },
    ]
    for it in items:
        it["prompt_full"] = build_task_a_prompt(it["prompt"])
    return items


# ---------------------------------------------------------------------------
# 2. Held-Out Suite B: Recolor-25 (25 Real Multi-Part Tasks from v9.5 GLBs!)
# ---------------------------------------------------------------------------

def build_recolor_25() -> list[dict[str, Any]]:
    asset_paths = {
        "vespa": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_10_vespa/glb/eval_10_vespa_best.glb",
        "biplane": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_09_biplane/glb/eval_09_biplane_best.glb",
        "elephant": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_04_elephant/glb/eval_04_elephant_best.glb",
        "cactus_th": ROOT / "results/e10_pocket3d_v9_thai/v9_cactus_th/glb/v9_cactus_th_best.glb",
        "cactus_pot": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_20_cactus_pot/glb/eval_20_cactus_pot_best.glb",
        "tuktuk": ROOT / "results/e10_pocket3d_v9_thai/v9_tuktuk_th/glb/v9_tuktuk_th_best.glb",
        "robot": ROOT / "results/e10_rig_ready_test/v95_robot_hero_th/glb/v95_robot_hero_th_best.glb",
        "apple": ROOT / "results/e10_v95_multiview_test/apple/apple_pass2_multiview.glb",
        "trumpet": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_12_trumpet/glb/eval_12_trumpet_best.glb",
        "ramen": ROOT / "results/e10_hybrid_diffusion_vs_v8/eval_17_ramen_bowl/glb/eval_17_ramen_bowl_best.glb",
        "fan": ROOT / "results/e10_v95_fan_fix/v95_fan_th/glb/v95_fan_th_best.glb",
        "bookshelf": ROOT / "results/e10_v95_multiview_test/bookshelf/bookshelf_pass2_multiview.glb",
    }
    palettes = {k: extract_dominant_uv_clusters(p) for k, p in asset_paths.items()}

    # Helper to select clusters by color name_en set
    def by_names(asset_key: str, names: set[str]) -> list[str]:
        return [c["hex"].upper() for c in palettes[asset_key] if c["name_en"] in names]

    def make_edits(part_specs: list[tuple[str, list[str], str]]) -> list[dict[str, str]]:
        edits: list[dict[str, str]] = []
        for part_name, f_hexes, color_key in part_specs:
            assert f_hexes, f"Empty cluster selection for {part_name}"
            t_hexes = shaded_targets_for_clusters(f_hexes, COLOR_TARGETS[color_key]["hex"])
            for fh, th in zip(f_hexes, t_hexes):
                edits.append({"from_hex": fh, "to_hex": th, "part": part_name})
        return edits

    specs: list[tuple[str, str, str, str, list[tuple[str, list[str], str]]]] = [
        # --- Single-part Thai & EN (12) ---
        ("rc_01_vespa_red_th", "single_th", "vespa",
         "เปลี่ยนสีตัวรถเวสป้าสีเขียวมิ้นต์ทั้งหมดให้เป็นสีแดงเฟอร์รารี่",
         [("body", by_names("vespa", {"mint green", "dark mint green", "teal green"}), "ferrari_red")]),
        ("rc_02_vespa_yellow_en", "single_en", "vespa",
         "Change all mint green and teal scooter body panels to bright sunshine yellow.",
         [("body", by_names("vespa", {"mint green", "dark mint green", "teal green"}), "sunny_yellow")]),
        ("rc_03_biplane_cobalt_th", "single_th", "biplane",
         "เปลี่ยนตัวเครื่องบินสีแดงทั้งหมดให้เป็นสีน้ำเงินโคบอลต์",
         [("fuselage", by_names("biplane", {"red", "dark red"}), "cobalt_blue")]),
        ("rc_04_biplane_emerald_en", "single_en", "biplane",
         "Repaint the red biplane fuselage and wings in bright emerald green.",
         [("fuselage", by_names("biplane", {"red", "dark red"}), "emerald_green")]),
        ("rc_05_tuktuk_red_th", "single_th", "tuktuk",
         "เปลี่ยนสีตัวรถตุ๊กตุ๊กสีน้ำเงินเป็นสีแดงสด",
         [("cab", by_names("tuktuk", {"blue", "navy blue"}), "crimson_red")]),
        ("rc_06_tuktuk_purple_en", "single_en", "tuktuk",
         "Recolor the yellow trim stripes on the tuk-tuk to royal purple.",
         [("trim", by_names("tuktuk", {"yellow"}), "royal_purple")]),
        ("rc_07_robot_crimson_th", "single_th", "robot",
         "เปลี่ยนเกราะหุ่นยนต์สีน้ำเงินทั้งหมดให้เป็นสีแดงสด คงส่วนสีขาวไว้",
         [("armor", by_names("robot", {"blue", "sky blue"}), "crimson_red")]),
        ("rc_08_robot_gold_en", "single_en", "robot",
         "Change the blue robot armor to metallic gold, leaving the white visor untouched.",
         [("armor", by_names("robot", {"blue", "sky blue"}), "golden_gold")]),
        ("rc_09_apple_green_th", "single_th", "apple",
         "เปลี่ยนผิวแอปเปิ้ลสีแดงทั้งหมดให้เป็นสีเขียวมรกต",
         [("skin", by_names("apple", {"red"}), "emerald_green")]),
        ("rc_10_cactus_pot_blue_th", "single_th", "cactus_th",
         "เปลี่ยนกระถางดินเผาสีส้มแดงและน้ำตาลให้เป็นสีน้ำเงินโคบอลต์",
         [("pot", by_names("cactus_th", {"orange-red", "brown"}), "cobalt_blue")]),
        ("rc_11_trumpet_silver_th", "single_th", "trumpet",
         "เปลี่ยนสีตัวทรัมเป็ตทองเหลืองสีส้มเหลืองเบจให้เป็นสีเงินเทา",
         [("brass_body", by_names("trumpet", {"orange", "beige", "yellow"}), "silver_gray")]),
        ("rc_12_bookshelf_white_th", "single_th", "bookshelf",
         "เปลี่ยนเนื้อไม้สีน้ำตาลและส้มของชั้นหนังสือให้เป็นสีขาวมุก",
         [("wood_frame", by_names("bookshelf", {"brown", "orange-red", "orange", "dark red"}), "pearl_white")]),

        # --- Multi-part Simultaneous Swaps (7) ---
        ("rc_13_vespa_red_black_th", "multi_th", "vespa",
         "เปลี่ยนตัวรถเวสป้าสีเขียวมิ้นต์เป็นสีแดงสด และเปลี่ยนเบาะสีน้ำตาลเป็นสีดำด้าน",
         [("body", by_names("vespa", {"mint green", "dark mint green", "teal green"}), "crimson_red"),
          ("seat", by_names("vespa", {"brown"}), "matte_black")]),
        ("rc_14_tuktuk_green_orange_th", "multi_th", "tuktuk",
         "เปลี่ยนตัวถังตุ๊กตุ๊กสีน้ำเงินเป็นสีเขียวมรกต และเปลี่ยนแถบสีเหลืองเป็นสีส้มสด",
         [("cab", by_names("tuktuk", {"blue", "navy blue"}), "emerald_green"),
          ("trim", by_names("tuktuk", {"yellow"}), "tangerine_orange")]),
        ("rc_15_cactus_gold_pot_pink_flower_th", "multi_th", "cactus_th",
         "เปลี่ยนกระถางสีส้มแดงน้ำตาลเป็นสีขาวมุก และเปลี่ยนดอกกระบองเพชรสีแดงเป็นสีเหลืองสด",
         [("pot", by_names("cactus_th", {"orange-red", "brown"}), "pearl_white"),
          ("flower", by_names("cactus_th", {"red"}), "sunny_yellow")]),
        ("rc_16_apple_yellow_stem_black_en", "multi_en", "apple",
         "Recolor the red apple skin to bright sunshine yellow and the orange-brown stem to rich walnut brown.",
         [("skin", by_names("apple", {"red"}), "sunny_yellow"),
          ("stem", by_names("apple", {"orange"}), "walnut_brown")]),
        ("rc_17_ramen_bowl_red_scallion_en", "multi_en", "ramen",
         "Change the black and gray ceramic ramen bowl to cobalt blue and the dark red toppings to vibrant tangerine orange.",
         [("bowl", by_names("ramen", {"black", "gray"}), "cobalt_blue"),
          ("toppings", by_names("ramen", {"dark red", "orange-red"}), "tangerine_orange")]),
        ("rc_18_fan_mint_white_th", "multi_th", "fan",
         "เปลี่ยนสีฟ้าและน้ำเงินของพัดลมเป็นสีชมพูพาสเทล และเปลี่ยนส่วนสีเทาอ่อนเป็นสีครีมเบจ",
         [("blades_body", by_names("fan", {"cyan", "blue"}), "pastel_pink"),
          ("trim", by_names("fan", {"light gray"}), "cream_beige")]),
        ("rc_19_cactus_pot_purple_yellow_en", "multi_en", "cactus_pot",
         "Change the green cactus body to vivid turquoise and the red flower on top to bright sunshine yellow.",
         [("cactus", by_names("cactus_pot", {"green", "dark green"}), "turquoise"),
          ("flower", by_names("cactus_pot", {"red"}), "sunny_yellow")]),

        # --- Explicit Negative Constraints (Keep X Untouched!) (6) ---
        ("rc_20_elephant_blue_keep_pink_th", "neg_th", "elephant",
         "เปลี่ยนตัวช้างสีเทาทั้งหมดให้เป็นสีฟ้าพาสเทล แต่คงหูสีชมพูอ่อนและสีแดงอมชมพูไว้เหมือนเดิม",
         [("body", by_names("elephant", {"gray", "dark gray", "light gray"}), "pastel_sky")]),
        ("rc_21_elephant_lavender_keep_pink_en", "neg_en", "elephant",
         "Recolor the gray elephant body to soft lavender purple while keeping the pastel pink and reddish inner ears untouched.",
         [("body", by_names("elephant", {"gray", "dark gray", "light gray"}), "lavender")]),
        ("rc_22_biplane_yellow_keep_black_th", "neg_th", "biplane",
         "เปลี่ยนสีเครื่องบินสีแดงทั้งหมดเป็นสีเหลืองสด แต่ห้ามเปลี่ยนสีดำของล้อและใบพัด",
         [("fuselage", by_names("biplane", {"red", "dark red"}), "sunny_yellow")]),
        ("rc_23_apple_purple_keep_leaf_en", "neg_en", "apple",
         "Change only the red apple skin to royal purple, keeping the green leaf and orange stem unchanged.",
         [("skin", by_names("apple", {"red"}), "royal_purple")]),
        ("rc_24_vespa_coral_keep_black_gray_th", "neg_th", "vespa",
         "เปลี่ยนเฉพาะสีเขียวมิ้นต์และเขียวอมฟ้าของเวสป้าเป็นสีชมพูสด โดยคงสีดำ สีเทา และสีน้ำตาลไว้เหมือนเดิม",
         [("body", by_names("vespa", {"mint green", "dark mint green", "teal green"}), "coral_pink")]),
        ("rc_25_cactus_keep_green_recolor_pot_en", "neg_en", "cactus_th",
         "Keep the green cactus and red flower untouched, and recolor only the orange-red and brown terracotta pot to matte charcoal black.",
         [("pot", by_names("cactus_th", {"orange-red", "brown"}), "matte_black")]),
    ]

    bench_b: list[dict[str, Any]] = []
    for item_id, group, asset_key, instr, part_specs in specs:
        clusters = palettes[asset_key]
        expected_edits = make_edits(part_specs)
        rec = {
            "id": item_id,
            "group": group,
            "asset_key": asset_key,
            "glb_path": str(asset_paths[asset_key].relative_to(ROOT)),
            "instruction": instr,
            "clusters": clusters,
            "expected_edits": expected_edits,
            "prompt_full": build_task_b_prompt(instr, clusters),
        }
        # Self-verify ground truth scores 1.0!
        gt_json = json.dumps(expected_edits, ensure_ascii=False)
        chk = score_task_b(gt_json, rec)
        assert chk["reward"] >= 0.99 and chk["untouched_leakage_rate"] == 0.0, (item_id, chk)
        bench_b.append(rec)
    return bench_b


# ---------------------------------------------------------------------------
# 3. Leak-Free Task A Training & GRPO Synthesis (1,200 SFT + 200 GRPO)
# ---------------------------------------------------------------------------

def _assert_zero_leakage_task_a(prompt_text: str, desc_text: str, slug: str) -> None:
    p_low = prompt_text.lower()
    for th in HELD_OUT_THAI_STEMS:
        assert th not in prompt_text, f"LEAKAGE DETECTED in Task A ({slug}): Thai stem '{th}' in '{prompt_text}'"
    for en in HELD_OUT_EN_STEMS:
        # Exact word boundary check for short English stems like owl/fox
        if len(en) <= 4:
            import re
            assert re.search(rf"\b{re.escape(en)}\b", p_low) is None, f"LEAKAGE ({slug}): '{en}' in '{prompt_text}'"
        else:
            assert en not in p_low, f"LEAKAGE ({slug}): '{en}' in '{prompt_text}'"


def build_task_a_dataset(rng: random.Random, n_sft: int = 1200, n_grpo: int = 200) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    th_wrappers = [
        "{name}",
        "ช่วยสร้างโมเดล 3D {name}",
        "ปั้นโมเดล {name}",
        "อยากได้ {name} แบบ 3D สมจริง",
        "ออกแบบ {name} {color_th}",
        "{name} {color_th}",
        "สร้าง {name} สไตล์สมจริง {color_th}",
    ]
    en_wrappers = [
        "{name}",
        "3D model of a {name}",
        "Create a realistic {name}",
        "{color_en} {name}",
        "Design a stylized {color_en} {name}",
    ]
    cad_dim_th = [
        "{name} กว้าง {w} ซม.",
        "{name} ขนาดกว้าง {w} ซม. สูง {h} ซม.",
        "{name} {color_th} กว้าง {w} ซม. ลึก {d} ซม.",
        "ออกแบบ {name} ขนาด {mm} มม. ปรับขนาดได้",
    ]
    cad_dim_en = [
        "{name}, {w} cm wide",
        "parametric {color_en} {name} measuring {w} cm wide by {h} cm tall",
        "precision {name} with {mm} mm outer diameter",
    ]

    pool: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    # Generate rich variations across all catalog objects
    for entry in TASK_A_CATALOG:
        slug = entry["slug"]
        is_cad = entry["route"] == "parametric_cad"
        is_fur = entry["asset_type"] == "furniture"

        # 1) Bare & styled Thai prompts
        for th_name in entry["th"]:
            # Bare prompt (critical for 1-word Thai robustness!)
            for tmpl in th_wrappers[:4]:
                u_prompt = tmpl.format(name=th_name, color_th="")
                if u_prompt in seen_prompts:
                    continue
                seen_prompts.add(u_prompt)
                desc = _compose_desc(entry, en_name=entry["en"][0])
                pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="th"))

            # Color-styled Thai prompts
            chosen_mods = rng.sample(TASK_A_STYLE_MODS, k=3)
            for c_th, c_en, c_mat in chosen_mods:
                tmpl = rng.choice(th_wrappers[4:])
                u_prompt = tmpl.format(name=th_name, color_th=c_th)
                if u_prompt in seen_prompts:
                    continue
                seen_prompts.add(u_prompt)
                desc = _compose_desc(entry, en_name=entry["en"][0], style_en=c_en, mat_en=c_mat)
                pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="th"))

            # CAD dimensional Thai prompts
            if is_cad:
                for _ in range(2):
                    c_th, c_en, c_mat = rng.choice(TASK_A_STYLE_MODS)
                    if is_fur:
                        w = rng.choice([60, 80, 90, 100, 120, 140, 160, 180, 200])
                        h = rng.choice([45, 75, 85, 110, 180, 200])
                        d = rng.choice([35, 45, 55, 60, 80])
                        tmpl = rng.choice(cad_dim_th[:3])
                        u_prompt = tmpl.format(name=th_name, color_th=c_th, w=w, h=h, d=d, mm=w * 10)
                        dim_str = f"measuring {w} cm wide"
                    else:
                        mm = rng.choice([40, 60, 80, 100, 120, 150, 200])
                        u_prompt = cad_dim_th[3].format(name=th_name, color_th=c_th, w=mm // 10, h=mm // 10, d=mm // 10, mm=mm)
                        dim_str = f"measuring {mm} mm"
                    if u_prompt in seen_prompts:
                        continue
                    seen_prompts.add(u_prompt)
                    mat_txt = c_mat if "{color_th}" in tmpl else entry["default_mat"]
                    desc = _compose_desc(entry, en_name=entry["en"][0], mat_en=mat_txt, dim_str=dim_str)
                    pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="th"))

        # 2) English prompts
        for en_name in entry["en"]:
            for tmpl in en_wrappers[:3]:
                u_prompt = tmpl.format(name=en_name, color_en="")
                if u_prompt in seen_prompts:
                    continue
                seen_prompts.add(u_prompt)
                desc = _compose_desc(entry, en_name=en_name)
                pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="en"))

            c_th, c_en, c_mat = rng.choice(TASK_A_STYLE_MODS)
            tmpl = rng.choice(en_wrappers[3:])
            u_prompt = tmpl.format(name=en_name, color_en=c_en)
            if u_prompt not in seen_prompts:
                seen_prompts.add(u_prompt)
                desc = _compose_desc(entry, en_name=en_name, style_en=c_en, mat_en=c_mat)
                pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="en"))

            if is_cad:
                c_th, c_en, c_mat = rng.choice(TASK_A_STYLE_MODS)
                if is_fur:
                    w = rng.choice([80, 100, 120, 140, 160, 180])
                    h = rng.choice([75, 90, 120, 180])
                    tmpl = rng.choice(cad_dim_en[:2])
                    u_prompt = tmpl.format(name=en_name, color_en=c_en, w=w, h=h, mm=w * 10)
                    dim_str = f"measuring {w} cm wide"
                else:
                    mm = rng.choice([50, 75, 100, 125, 160])
                    u_prompt = cad_dim_en[2].format(name=en_name, color_en=c_en, w=10, h=10, mm=mm)
                    dim_str = f"measuring {mm} mm"
                if u_prompt not in seen_prompts:
                    seen_prompts.add(u_prompt)
                    desc = _compose_desc(entry, en_name=en_name, dim_str=dim_str)
                    pool.append(_pack_task_a_row(entry, u_prompt, desc, lang="en"))

    # Verify every single row passes 0-leakage & strict verifier!
    verified: list[dict[str, Any]] = []
    for row in pool:
        _assert_zero_leakage_task_a(row["user_prompt"], row["target_obj"]["core_3d_desc"], row["slug"])
        chk = score_task_a(row["completion"], row["gt"], siglip_sim_fn=None)
        assert chk["r_json"] == 1.0 and chk["r_route_pose"] == 1.0 and chk["homonym_noun_ok"] and chk["r_sculptability"] >= 0.85, (
            row["slug"], chk, row["target_obj"]["core_3d_desc"]
        )
        verified.append(row)

    rng.shuffle(verified)
    # Prioritize Thai (~70%) and English (~30%) balance
    th_rows = [r for r in verified if r["lang"] == "th"]
    en_rows = [r for r in verified if r["lang"] == "en"]
    assert len(verified) >= n_sft + n_grpo, f"Only {len(verified)} Task A rows; need {n_sft + n_grpo}"

    n_th_total = min(len(th_rows), int((n_sft + n_grpo) * 0.72))
    n_en_total = (n_sft + n_grpo) - n_th_total
    selected = th_rows[:n_th_total] + en_rows[:n_en_total]
    rng.shuffle(selected)

    sft_rows = selected[:n_sft]
    grpo_rows = selected[n_sft : n_sft + n_grpo]
    return sft_rows, grpo_rows


def _trim_desc_words(desc: str, max_words: int = 37) -> str:
    words = desc.split()
    if len(words) <= max_words:
        return desc
    for sep in (", crafted in ", ", finished in "):
        if sep in desc:
            head = desc.split(sep, 1)[0]
            if len(head.split()) <= max_words:
                return head
    return " ".join(words[:max_words]).rstrip(",;:")


def _compose_desc(entry: dict[str, Any], *, en_name: str, style_en: str = "", mat_en: str = "", dim_str: str = "") -> str:
    mat = mat_en or entry["default_mat"]
    parts = entry["parts"]
    # Characters/creatures already start with their subject phrase ("stylized humanoid ... wearing ...")
    if entry["asset_type"] == "character" and "wearing" in parts:
        prefix = f"A {style_en} " if style_en else "A "
        base = f"{prefix}{parts}"
    else:
        lead = f"A {style_en} {en_name}" if style_en else f"A realistic {en_name}"
        if dim_str:
            lead = f"{lead} {dim_str}"
        base = f"{lead} with {parts}"
    full = f"{base}, crafted in {mat}"
    return _trim_desc_words(full, max_words=37)


def _pack_task_a_row(entry: dict[str, Any], user_prompt: str, desc: str, *, lang: str) -> dict[str, Any]:
    desc_clean = _trim_desc_words(desc, max_words=38)
    target_obj = {
        "route": entry["route"],
        "asset_type": entry["asset_type"],
        "rest_pose": entry["rest_pose"],
        "core_3d_desc": desc_clean,
    }
    completion = json.dumps(target_obj, ensure_ascii=False)
    gt = {
        "route": entry["route"],
        "asset_type": entry["asset_type"],
        "rest_pose": entry["rest_pose"],
        "gt_en_anchor": f"{entry['en'][0]} with {entry['parts']}",
        "required_any_terms": entry["req"],
        "forbidden_trap_terms": entry["forb"],
        "hard_negatives": entry["negs"],
        "is_plant": entry["is_plant"],
    }
    return {
        "task": "task_a",
        "slug": entry["slug"],
        "lang": lang,
        "user_prompt": user_prompt,
        "prompt": build_task_a_prompt(user_prompt),
        "completion": completion,
        "target_obj": target_obj,
        "gt": gt,
    }


# ---------------------------------------------------------------------------
# 4. Leak-Free Task B Training & GRPO Synthesis (800 SFT + 150 GRPO)
# ---------------------------------------------------------------------------

# Distinct perceptual base color families with well-separated CIELAB centroids
# Ensures generated synthetic multi-part palettes NEVER accidentally collide across parts!
PALETTE_FAMILIES: dict[str, dict[str, Any]] = {
    "red": {"th": "สีแดง", "en": "red", "lab": (46.0, 62.0, 40.0), "L_spread": (-16, -5, 7, 16)},
    "blue": {"th": "สีน้ำเงิน", "en": "blue", "lab": (42.0, 12.0, -56.0), "L_spread": (-15, -4, 9, 20)},
    "green": {"th": "สีเขียว", "en": "green", "lab": (50.0, -48.0, 34.0), "L_spread": (-16, -4, 10, 18)},
    "mint": {"th": "สีเขียวมิ้นต์", "en": "mint green", "lab": (68.0, -28.0, 6.0), "L_spread": (-24, -10, 4, 10)},
    "yellow": {"th": "สีเหลือง", "en": "yellow", "lab": (80.0, 4.0, 74.0), "L_spread": (-16, -6, 4, 9)},
    "orange": {"th": "สีส้ม", "en": "orange", "lab": (62.0, 44.0, 62.0), "L_spread": (-15, -4, 7, 14)},
    "purple": {"th": "สีม่วง", "en": "purple", "lab": (38.0, 46.0, -46.0), "L_spread": (-12, -3, 10, 22)},
    "pink": {"th": "สีชมพู", "en": "pink", "lab": (74.0, 34.0, 6.0), "L_spread": (-12, -4, 5, 10)},
    "brown": {"th": "สีน้ำตาล", "en": "brown", "lab": (36.0, 16.0, 26.0), "L_spread": (-12, -4, 8, 16)},
    "gray": {"th": "สีเทา", "en": "gray", "lab": (54.0, 0.0, 0.0), "L_spread": (-20, -6, 12, 24)},
    "black": {"th": "สีดำ", "en": "black", "lab": (14.0, 0.0, 0.0), "L_spread": (-4, 0, 5)},
    "white": {"th": "สีขาว", "en": "white", "lab": (91.0, 0.0, 2.0), "L_spread": (-5, 0, 3)},
    "cyan": {"th": "สีฟ้า", "en": "sky blue", "lab": (66.0, -20.0, -28.0), "L_spread": (-16, -5, 6, 14)},
}

# Compatible non-colliding pairs/triples of families (minimum pairwise dE > 32)
DISTINCT_FAMILY_GROUPS: list[tuple[str, str, str]] = [
    ("mint", "black", "brown"),
    ("red", "black", "white"),
    ("blue", "yellow", "black"),
    ("green", "brown", "pink"),
    ("gray", "pink", "black"),
    ("orange", "blue", "white"),
    ("purple", "yellow", "gray"),
    ("red", "yellow", "black"),
    ("blue", "white", "orange"),
    ("green", "orange", "white"),
    ("cyan", "brown", "white"),
    ("brown", "green", "yellow"),
    ("gray", "blue", "red"),
    ("pink", "mint", "white"),
    ("purple", "cyan", "black"),
    ("yellow", "green", "brown"),
    ("red", "cyan", "gray"),
    ("orange", "purple", "black"),
]

# Multi-part object archetypes for realistic Task B instructions (disjoint from Recolor-25 exact combos)
RECOLOR_OBJECTS: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("หมวกกันน็อก", "motorcycle helmet", [("เปลือกหมวก", "shell"), ("แถบข้าง", "stripe"), ("ชิลด์หน้า", "visor")]),
    ("กระเป๋าเป้", "hiking backpack", [("ตัวกระเป๋า", "body"), ("สายสะพาย", "straps"), ("กระเป๋าหน้า", "pocket")]),
    ("รองเท้าผ้าใบ", "sneaker", [("ตัวรองเท้า", "upper"), ("พื้นรองเท้า", "sole"), ("เชือกรองเท้า", "laces")]),
    ("จักรยาน", "city bicycle", [("เฟรมรถ", "frame"), ("เบาะนั่ง", "saddle"), ("ยางล้อ", "tires")]),
    ("เฮลิคอปเตอร์", "rescue helicopter", [("ตัวลำเครื่อง", "fuselage"), ("แถบข้างลำ", "stripe"), ("ใบพัดและขาตั้ง", "skids")]),
    ("จรวดอวกาศ", "space rocket", [("ลำตัวจรวด", "hull"), ("หัวและครีบจรวด", "fins"), ("ท่อไอพ่น", "nozzle")]),
    ("รถแคมป์ปิ้ง", "camper van", [("ตัวถังส่วนล่าง", "lower body"), ("หลังคา", "roof"), ("ล้อและกันชน", "wheels")]),
    ("เครื่องชงกาแฟ", "espresso machine", [("ตัวเครื่อง", "housing"), ("ด้ามชง", "handle"), ("ถาดรอง", "tray")]),
    ("กีตาร์โปร่ง", "acoustic guitar", [("ลำตัวกีตาร์", "body"), ("แผ่นกันรอย", "pickguard"), ("คอกีตาร์", "neck")]),
    ("ซามูไร", "samurai warrior", [("ชุดเกราะ", "armor"), ("ผ้าคาดเอว", "sash"), ("หมวกเกราะ", "helmet")]),
    ("นักบินอวกาศ", "astronaut", [("ชุดอวกาศ", "spacesuit"), ("แถบตกแต่ง", "trim"), ("หน้ากากหมวก", "visor")]),
    ("พ่อมด", "fantasy wizard", [("เสื้อคลุม", "robe"), ("หมวกแหลม", "hat"), ("เข็มขัด", "belt")]),
    ("มังกร", "fantasy dragon", [("เกล็ดลำตัว", "scales"), ("แผงท้อง", "belly"), ("ปีก", "wings")]),
    ("เต่าทะเล", "sea turtle", [("กระดอง", "shell"), ("ครีบและลำตัว", "body"), ("ขอบกระดอง", "rim")]),
    ("กระถางบอนไซ", "bonsai planter", [("พุ่มใบ", "foliage"), ("กระถางเซรามิก", "pot"), ("ลำต้น", "trunk")]),
    ("ตู้ลิ้นชัก", "dresser chest", [("ตัวตู้", "cabinet"), ("หน้าลิ้นชัก", "drawers"), ("มือจับ", "knobs")]),
    ("กล่องเครื่องมือ", "steel toolbox", [("ตัวกล่อง", "box"), ("ฝาปิด", "lid"), ("หูหิ้ว", "handle")]),
    ("วิทยุโบราณ", "vintage radio", [("ตัวตู้วิทยุ", "cabinet"), ("ตะแกรงลำโพง", "grille"), ("ปุ่มหมุน", "knobs")]),
    ("รถไฟไอน้ำ", "steam locomotive", [("หม้อไอน้ำ", "boiler"), ("ล้อรถไฟ", "wheels"), ("ห้องคนขับ", "cab")]),
    ("รถแทรกเตอร์", "farm tractor", [("ตัวถังและฝากระโปรง", "hood"), ("กระทะล้อ", "rims"), ("ยางล้อ", "tires")]),
    ("หีบสมบัติ", "treasure chest", [("ตัวหีบไม้", "chest"), ("แถบโลหะรัดขอบ", "straps"), ("ตัวล็อก", "latch")]),
    ("ร่มบ่อสร้าง", "painted umbrella", [("ผ้าร่ม", "canopy"), ("โครงไม้ไผ่", "ribs"), ("ด้ามจับ", "handle")]),
    ("หูฟังสตูดิโอ", "studio headphones", [("ครอบหู", "earcups"), ("แถบคาดหัว", "headband"), ("ฟองน้ำรองหู", "cushions")]),
    ("กล้องฟิล์ม", "retro camera", [("ตัวบอดี้หนัง", "body"), ("ฝาบนโลหะ", "top plate"), ("กระบอกเลนส์", "lens")]),
]


def _sample_part_clusters(fam_key: str, n_shades: int, rng: random.Random) -> list[dict[str, Any]]:
    fam = PALETTE_FAMILIES[fam_key]
    base_L, base_a, base_b = fam["lab"]
    spreads = list(fam["L_spread"])
    chosen_dL = sorted(rng.sample(spreads, k=min(n_shades, len(spreads))), reverse=True)
    out: list[dict[str, Any]] = []
    used_hex: set[str] = set()
    for dL in chosen_dL:
        L = float(np.clip(base_L + dL + rng.uniform(-2.0, 2.0), 8.0, 95.0))
        a = float(base_a + rng.uniform(-4.5, 4.5))
        b = float(base_b + rng.uniform(-4.5, 4.5))
        hx = _lab_to_hex(np.array([L, a, b], dtype=np.float32))
        if hx in used_hex:
            continue
        used_hex.add(hx)
        en_n, th_n = _perceptual_color_name(hx)
        out.append({"hex": hx, "name_en": en_n, "name_th": th_n, "fam": fam_key})
    return out


def _pick_distinct_target(exclude_fams: set[str], rng: random.Random) -> str:
    # Avoid mapping a family back onto itself
    fam_to_keys = {
        "red": {"ferrari_red", "crimson_red", "burgundy"},
        "blue": {"cobalt_blue", "navy_blue"},
        "green": {"emerald_green", "olive_green"},
        "mint": {"mint_green", "emerald_green"},
        "yellow": {"sunny_yellow", "golden_gold"},
        "orange": {"tangerine_orange"},
        "purple": {"royal_purple", "lavender"},
        "pink": {"coral_pink", "pastel_pink"},
        "brown": {"walnut_brown"},
        "gray": {"silver_gray"},
        "black": {"matte_black"},
        "white": {"pearl_white", "cream_beige"},
        "cyan": {"pastel_sky", "turquoise"},
    }
    blocked: set[str] = set()
    for f in exclude_fams:
        blocked |= fam_to_keys.get(f, set())
    cands = [k for k in COLOR_TARGETS if k not in blocked]
    return rng.choice(cands)


def build_task_b_dataset(
    rng: random.Random,
    bench_b: list[dict[str, Any]],
    n_sft: int = 800,
    n_grpo: int = 150,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bench_hex_sets = {frozenset(c["hex"].upper() for c in b["clusters"]) for b in bench_b}
    bench_instrs = {b["instruction"].strip().lower() for b in bench_b}

    total_need = n_sft + n_grpo
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    modes = ["single_th"] * 30 + ["single_en"] * 15 + ["multi_th"] * 20 + ["multi_en"] * 10 + ["neg_th"] * 17 + ["neg_en"] * 8

    attempts = 0
    while len(rows) < total_need and attempts < total_need * 10:
        attempts += 1
        mode = rng.choice(modes)
        f0, f1, f2 = rng.choice(DISTINCT_FAMILY_GROUPS)
        obj_th, obj_en, parts = rng.choice(RECOLOR_OBJECTS)
        (p0_th, p0_en), (p1_th, p1_en), (p2_th, p2_en) = parts

        # Sample realistic multi-shade counts (total K in 5..8)
        n0 = rng.choice([2, 3, 4])
        n1 = rng.choice([1, 2, 2])
        n2 = rng.choice([1, 2])
        c0 = _sample_part_clusters(f0, n0, rng)
        c1 = _sample_part_clusters(f1, n1, rng)
        c2 = _sample_part_clusters(f2, n2, rng)
        if not (c0 and c1 and c2):
            continue

        all_c = c0 + c1 + c2
        # Verify distinct hexes & distinct color names between parts so the task is 100% unambiguous!
        hex_list = [c["hex"] for c in all_c]
        if len(set(hex_list)) != len(hex_list):
            continue
        if frozenset(hex_list) in bench_hex_sets:
            continue
        names0 = {c["name_en"] for c in c0}
        names1 = {c["name_en"] for c in c1}
        names2 = {c["name_en"] for c in c2}
        if (names0 & names1) or (names0 & names2) or (names1 & names2):
            continue

        # Assign realistic surface area percentages summing to 100.0
        raw_w = (
            [rng.uniform(12, 28) for _ in c0]
            + [rng.uniform(5, 16) for _ in c1]
            + [rng.uniform(3, 10) for _ in c2]
        )
        w_sum = sum(raw_w)
        clusters_clean = []
        for idx, (c, w) in enumerate(zip(all_c, raw_w)):
            clusters_clean.append({
                "id": f"col_{idx}",
                "hex": c["hex"],
                "name_en": c["name_en"],
                "name_th": c["name_th"],
                "area_pct": round(100.0 * w / w_sum, 1),
            })
        # Shuffle cluster presentation order (prevent positional shortcuts!)
        rng.shuffle(clusters_clean)

        f0_th, f0_en = PALETTE_FAMILIES[f0]["th"], PALETTE_FAMILIES[f0]["en"]
        f1_th, f1_en = PALETTE_FAMILIES[f1]["th"], PALETTE_FAMILIES[f1]["en"]
        f2_th, f2_en = PALETTE_FAMILIES[f2]["th"], PALETTE_FAMILIES[f2]["en"]

        t0_key = _pick_distinct_target({f0, f1, f2}, rng)
        t1_key = _pick_distinct_target({f0, f1, f2, t0_key}, rng)
        t0 = COLOR_TARGETS[t0_key]
        t1 = COLOR_TARGETS[t1_key]

        expected_edits: list[dict[str, str]] = []
        if mode == "single_th":
            instr = rng.choice([
                f"เปลี่ยนสี{p0_th}ของ{obj_th}ที่เป็น{f0_th}ทั้งหมดให้เป็น{t0['th']}",
                f"เปลี่ยน{p0_th}{f0_th}ของ{obj_th}เป็น{t0['th']}",
                f"ทำสี{p0_th}({f0_th})ของ{obj_th}ใหม่เป็น{t0['th']}",
            ])
            f_hexes = [c["hex"] for c in c0]
            for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, t0["hex"])):
                expected_edits.append({"from_hex": fh, "to_hex": th, "part": p0_en})
        elif mode == "single_en":
            instr = rng.choice([
                f"Change the {f0_en} {p0_en} of the {obj_en} to {t0['en']}.",
                f"Repaint all {f0_en} shades on the {obj_en} {p0_en} in {t0['en']}.",
            ])
            f_hexes = [c["hex"] for c in c0]
            for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, t0["hex"])):
                expected_edits.append({"from_hex": fh, "to_hex": th, "part": p0_en})
        elif mode == "multi_th":
            instr = rng.choice([
                f"เปลี่ยน{p0_th}{f0_th}ของ{obj_th}เป็น{t0['th']} และเปลี่ยน{p1_th}{f1_th}เป็น{t1['th']}",
                f"ปรับสี{obj_th}: {p0_th}{f0_th}เป็น{t0['th']} ส่วน{p1_th}{f1_th}เป็น{t1['th']}",
            ])
            for p_en, cs, tk in ((p0_en, c0, t0), (p1_en, c1, t1)):
                f_hexes = [c["hex"] for c in cs]
                for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, tk["hex"])):
                    expected_edits.append({"from_hex": fh, "to_hex": th, "part": p_en})
        elif mode == "multi_en":
            instr = (
                f"Recolor the {obj_en}: change the {f0_en} {p0_en} to {t0['en']} "
                f"and the {f1_en} {p1_en} to {t1['en']}."
            )
            for p_en, cs, tk in ((p0_en, c0, t0), (p1_en, c1, t1)):
                f_hexes = [c["hex"] for c in cs]
                for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, tk["hex"])):
                    expected_edits.append({"from_hex": fh, "to_hex": th, "part": p_en})
        elif mode == "neg_th":
            instr = rng.choice([
                f"เปลี่ยนเฉพาะ{p0_th}{f0_th}ของ{obj_th}เป็น{t0['th']} แต่คง{p1_th}{f1_th}และ{p2_th}{f2_th}ไว้เหมือนเดิม",
                f"เปลี่ยนสี{p0_th}({f0_th})เป็น{t0['th']} ห้ามเปลี่ยน{p1_th}{f1_th}",
            ])
            f_hexes = [c["hex"] for c in c0]
            for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, t0["hex"])):
                expected_edits.append({"from_hex": fh, "to_hex": th, "part": p0_en})
        else:  # neg_en
            instr = (
                f"Change only the {f0_en} {p0_en} of the {obj_en} to {t0['en']}, "
                f"keeping the {f1_en} {p1_en} and {f2_en} {p2_en} completely unchanged."
            )
            f_hexes = [c["hex"] for c in c0]
            for fh, th in zip(f_hexes, shaded_targets_for_clusters(f_hexes, t0["hex"])):
                expected_edits.append({"from_hex": fh, "to_hex": th, "part": p0_en})

        if instr.strip().lower() in bench_instrs:
            continue
        dedup_key = (obj_en, instr)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        gt = {"clusters": clusters_clean, "expected_edits": expected_edits}
        completion = json.dumps(expected_edits, ensure_ascii=False)
        chk = score_task_b(completion, gt)
        assert chk["reward"] >= 0.99 and chk["untouched_leakage_rate"] == 0.0 and chk["r_shading_mono"] == 1.0, chk

        rows.append({
            "task": "task_b",
            "mode": mode,
            "object": obj_en,
            "instruction": instr,
            "prompt": build_task_b_prompt(instr, clusters_clean),
            "completion": completion,
            "gt": gt,
        })

    assert len(rows) == total_need, f"Generated {len(rows)} / {total_need} Task B rows"
    rng.shuffle(rows)
    return rows[:n_sft], rows[n_sft : n_sft + n_grpo]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(20261219)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench_a = build_thai3d_hard_25()
    bench_b = build_recolor_25()
    assert len(bench_a) == 25 and len(bench_b) == 25

    bench_payload = {
        "benchmark": "E11-Bench-50",
        "thai3d_hard_25": bench_a,
        "recolor_25": bench_b,
    }
    (OUT_DIR / "e11_bench_50.json").write_text(
        json.dumps(bench_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sft_a, grpo_a = build_task_a_dataset(rng, n_sft=1200, n_grpo=200)
    sft_b, grpo_b = build_task_b_dataset(rng, bench_b, n_sft=800, n_grpo=150)

    # Stratified train/val split: 1,850 train (1,110 A + 740 B) / 150 val (90 A + 60 B)
    sft_val = sft_a[:90] + sft_b[:60]
    sft_train = sft_a[90:] + sft_b[60:]
    rng.shuffle(sft_train)
    rng.shuffle(sft_val)

    grpo_all = grpo_a + grpo_b
    rng.shuffle(grpo_all)

    # Write slim SFT rows (prompt + completion + task metadata) and full GRPO rows (with verifiable gt)
    _write_jsonl(
        OUT_DIR / "sft_train.jsonl",
        [{"task": r["task"], "prompt": r["prompt"], "completion": r["completion"]} for r in sft_train],
    )
    _write_jsonl(
        OUT_DIR / "sft_val.jsonl",
        [{"task": r["task"], "prompt": r["prompt"], "completion": r["completion"]} for r in sft_val],
    )
    _write_jsonl(
        OUT_DIR / "grpo_prompts.jsonl",
        [{"task": r["task"], "prompt": r["prompt"], "gt": r["gt"]} for r in grpo_all],
    )

    audit = {
        "status": "PASS_ZERO_LEAKAGE",
        "bench_thai3d_hard_25": len(bench_a),
        "bench_recolor_25": len(bench_b),
        "sft_train_total": len(sft_train),
        "sft_train_task_a": sum(1 for r in sft_train if r["task"] == "task_a"),
        "sft_train_task_b": sum(1 for r in sft_train if r["task"] == "task_b"),
        "sft_val_total": len(sft_val),
        "sft_val_task_a": sum(1 for r in sft_val if r["task"] == "task_a"),
        "sft_val_task_b": sum(1 for r in sft_val if r["task"] == "task_b"),
        "grpo_total": len(grpo_all),
        "grpo_task_a": len(grpo_a),
        "grpo_task_b": len(grpo_b),
        "task_a_catalog_categories": len(TASK_A_CATALOG),
        "task_a_held_out_thai_stems_checked": len(HELD_OUT_THAI_STEMS),
        "task_a_leakage_hits": 0,
        "task_b_leakage_hits": 0,
        "recolor_25_real_glb_sources": len({b["asset_key"] for b in bench_b}),
    }
    (OUT_DIR / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
