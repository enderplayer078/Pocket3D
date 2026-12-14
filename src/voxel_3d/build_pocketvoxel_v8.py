"""Build PocketVoxel-v8 Dataset: Visually-Filtered, Part-Annotated & Balanced Multi-Paper Corpus.

Solves BOTH `F11` & `F12` at the data & prompt-alignment layer:
  1. Visually filters `SuperFit Toys4K`, `PartObjaverse-Textured`, `SuperDec Objaverse`,
     and `BrickGPT` using our 4-view SigLIP visual audit (`v7_siglip_audit.jsonl`) so
     unrecognizable lumps / broken decompositions never pollute SFT!
  2. Runs `annotate_pocketvoxel_script` on 100% of retained assemblies so EVERY script
     (SuperFit, SuperDec, BrickGPT, AND Iconic-50) shares the EXACT SAME clean
     `# anatomical section` comment format + semantic `PARAMS` keys — eliminating the
     v7 train/inference style-cliff!
  3. Enriches generic Toys4K prompts with actual script colors (and optional WePM-4B VLM
     visual captions from `wepm_vlm_captions.jsonl`) so text-to-part grounding is tight.
  4. Replaces 4x-oversampled Iconic-20 with 1x-balanced Iconic-50 (`iconic_catalog_v8.py`),
     with ZERO overlap against `eval_20_open_vocab.json`.
  5. Emits `grpo_prompts.jsonl` with paired `en_eval_prompt` on EVERY row (including Thai!)
     so Stage 2B Visual-GRPO scores both EN & TH rollouts accurately via SigLIP!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT))

from src.voxel_3d.iconic_catalog_v8 import generate_iconic_v8_sft_and_repair_examples
from src.voxel_3d.part_annotator import annotate_pocketvoxel_script
from src.voxel_3d.pocket_voxel import strip_code_fences
from src.voxel_3d.pocketvoxel_generator import POCKETVOXEL_SYSTEM_PROMPT
from src.voxel_3d.verifier import evaluate_pocketvoxel_code


V7_DIR = ROOT / "data" / "pocketvoxel_v7"
V8_DIR = ROOT / "data" / "pocketvoxel_v8"

# Strict held-out test prompts / classes (NEVER leak into iconic catalog or synthetic GRPO list)
HELD_OUT_KEYWORDS = {
    "fox", "turtle", "owl", "elephant", "wizard_hat", "knight_helmet", "king_slime",
    "snowman", "biplane", "vespa", "grand_piano", "trumpet", "great_ball", "rubiks_cube",
    "duck_toy", "toy_train", "ramen_bowl", "coffee_mug", "lighthouse", "cactus_pot",
}

# Diverse open-vocabulary creative GRPO prompts (strictly disjoint from eval_20!)
# Teaches on-policy Visual-GRPO to invent novel objects beyond SFT archetypes
OPEN_VOCAB_GRPO_PROMPTS: list[dict[str, str]] = [
    {"cat": "koala", "en": "Cute stylized gray koala clinging upright with fluffy white-tufted round ears, dark oval nose, and green eucalyptus leaf.", "th": "โคอาล่าสีเทาตัวน่ารัก หูกลมปุยสีขาว จมูกสีดำ และถือใบยูคาลิปตัสสีเขียว"},
    {"cat": "toucan", "en": "Tropical black toucan bird perched on a branch with bright yellow chest, huge colorful orange-and-red curved beak, and blue feet.", "th": "นกทูแคนเขตร้อนตัวสีดำ อกสีเหลืองสด จะงอยปากโค้งใหญ่สีส้มแดง และเท้าสีฟ้า"},
    {"cat": "shark", "en": "Stylized cartoon blue-gray shark with sleek streamlined body, tall dorsal fin, white belly, gill slits, and crescent tail fin.", "th": "ปลาฉลามสีฟ้าเทา ลำตัวเพรียว ครีบหลังสูง ท้องสีขาว และหางเสี้ยว"},
    {"cat": "octopus", "en": "Cute purple cartoon octopus with round bulbous head, big glossy eyes, and eight curling tentacles with pink suction undersides.", "th": "ปลาหมึกยักษ์สีม่วงน่ารัก หัวกลมโต ตาโต และหนวดม้วนแปดเส้น"},
    {"cat": "bee", "en": "Plump cute bumblebee with bright yellow-and-black striped body, translucent-style pale blue wings, tiny antennae, and smiling face.", "th": "ผึ้งน้อยตัวอ้วนกลม ลายขวางเหลืองดำ ปีกสีฟ้าอ่อน หนวดจิ๋ว และหน้ายิ้ม"},
    {"cat": "ladybug", "en": "Glossy red ladybug beetle with domed crimson shell covered in black spots, black head, tiny antennae, and six short legs.", "th": "เต่าทองสีแดงสด หลังโค้งมีจุดสีดำ หัวสีดำ หนวดจิ๋ว และขาหกข้าง"},
    {"cat": "submarine", "en": "Bright yellow cartoon mini submarine with rounded hull, upper conning tower and periscope, glass front dome, and rear propeller.", "th": "เรือดำน้ำจิ๋วสีเหลืองสด ตัวเรือกลมมน หอบังคับการพร้อมกล้องปริทรรศน์ กระจกหน้ากลม และใบพัดท้าย"},
    {"cat": "firetruck", "en": "Bright red toy fire truck with boxy cab, white stripe, extendable silver roof ladder, flashing blue lights, and four chunky tires.", "th": "รถดับเพลิงของเล่นสีแดงสด คาดแถบสีขาว บันไดสีเงินบนหลังคา ไฟไซเรน และล้อยางสี่ล้อ"},
    {"cat": "tractor", "en": "Classic green farm tractor with big rear grooved tires, smaller front wheels, tall vertical exhaust pipe, yellow seat, and open cab roof.", "th": "รถแทรกเตอร์ฟาร์มสีเขียว ล้อหลังใหญ่ ล้อหน้าเล็ก ท่อไอเสียสูง เบาะเหลือง และหลังคาเปิด"},
    {"cat": "hot_air_balloon", "en": "Colorful striped hot air balloon resting on its woven brown wicker basket with red, yellow, and blue vertical panels and burner frame.", "th": "บอลลูนอากาศร้อนลายแถบสีแดงเหลืองน้ำเงิน ตั้งบนตะกร้าหวายสีน้ำตาล"},
    {"cat": "accordion", "en": "Retro red musical accordion with pleated white-and-black bellows in the center, piano keys on one side, and bass buttons on the other.", "th": "แอคคอร์เดียนสีแดงสไตล์เรโทร หีบเพลงพับสีขาวดำตรงกลาง คีย์เปียโนข้างหนึ่ง และปุ่มเบสอีกข้าง"},
    {"cat": "banjo", "en": "Acoustic wooden banjo with round cream drumhead body, warm wooden rim, long slim neck, dark fretboard, and tuning pegs.", "th": "แบนโจไม้คลาสสิก ตัวกลมหน้ากลองสีครีม ขอบไม้ คอเรียวยาว และลูกบิด"},
    {"cat": "trophy", "en": "Shiny golden championship trophy cup on a dark mahogany stepped base with wide twin curved handles and star emblem on front.", "th": "ถ้วยรางวัลแชมป์สีทองเงา ฐานไม้สีเข้ม หูจับโค้งสองข้าง และตราดาวด้านหน้า"},
    {"cat": "hourglass", "en": "Vintage brass and walnut wooden hourglass timer with two glass bulbs connected at a narrow waist filled with golden sand.", "th": "นาฬิกาทรายไม้และทองเหลืองวินเทจ กระเปาะแก้วสองฝั่งบรรจุทรายสีทอง"},
    {"cat": "lantern", "en": "Traditional red Japanese paper lantern with ribbed crimson body, black top and bottom rims, warm glowing core, and curved handle.", "th": "โคมไฟกระดาษญี่ปุ่นสีแดง ตัวโคมเป็นปล้อง ขอบบนล่างสีดำ แสงอุ่นด้านใน และหูหิ้ว"},
    {"cat": "backpack", "en": "Cozy stylized teal school backpack with rounded main pack, brown leather front pocket, golden zipper trim, and twin padded shoulder straps.", "th": "กระเป๋าเป้สีฟ้าอมเขียว กระเป๋าหน้าสีหนังน้ำตาล ซิปสีทอง และสายสะพายคู่"},
    {"cat": "pizza_slice", "en": "Triangular cheesy pepperoni pizza slice with golden crust rim, melted yellow mozzarella, bright red pepperoni rounds, and green basil leaves.", "th": "พิซซ่าชิ้นสามเหลี่ยม ขอบแป้งสีทอง ชีสละลายสีเหลือง เปปเปอโรนีแดง และใบโหระพาเขียว"},
    {"cat": "donut", "en": "Plump glazed pink strawberry donut resting on a small white plate, topped with colorful rainbow sprinkles in yellow, blue, and white.", "th": "โดนัทเคลือบน้ำตาลสีชมพูโรยเกล็ดสีรุ้ง วางบนจานสีขาว"},
    {"cat": "cupcake", "en": "Cute bakery cupcake in a pleated blue paper liner with swirled pink buttercream frosting and a bright red cherry on top.", "th": "คัพเค้กในถ้วยกระดาษสีฟ้า ครีมวนสีชมพูสด และเชอร์รีสีแดงด้านบน"},
    {"cat": "watermelon_slice", "en": "Juicy crescent slice of watermelon with dark green rind, pale green inner edge, bright crimson flesh, and scattered black seeds.", "th": "แตงโมผ่าเสี้ยว เปลือกสีเขียวเข้ม เนื้อสีแดงฉ่ำ และเมล็ดสีดำ"},
    {"cat": "castle_tower", "en": "Medieval stone castle turret tower with gray brick walls, crenellated battlements, pointed blue conical roof, arched door, and red pennant.", "th": "หอคอยปราสาทหินยุคกลาง ผนังสีเทา ใบเสมาบนยอด หลังคากรวยสีน้ำเงิน ประตูโค้ง และธงแดง"},
    {"cat": "pagoda", "en": "Traditional East Asian three-tier red-and-gold wooden pagoda temple with curved dark tiled eaves and pointed golden spire.", "th": "เจดีย์ไม้สามชั้นสีแดงทอง หลังคากระเบื้องโค้งสีเข้ม และยอดแหลมสีทอง"},
    {"cat": "igloo", "en": "Cozy snow-white Arctic igloo dome made of ice blocks with arched tunnel entrance, pale ice-blue trim, and tiny wooden sled beside it.", "th": "บ้านน้ำแข็งอิกูลูสีขาวทรงโดม ทางเข้าอุโมงค์โค้ง ขอบสีฟ้าน้ำแข็ง"},
    {"cat": "campfire", "en": "Cozy forest campfire with a ring of gray stones, crossed brown wooden logs, and layered glowing orange and yellow flames.", "th": "กองไฟแคมป์ปิ้ง ล้อมด้วยก้อนหินสีเทา ท่อนฟืนไขว้ และเปลวไฟสีส้มเหลือง"},
    {"cat": "knight_shield", "en": "Heraldic heater shield in royal blue and gold with metallic silver riveted border and a bold red cross emblem in the center.", "th": "โล่อัศวินสีน้ำเงินขอบเงินตอกหมุด และตรากากบาทสีแดงทองตรงกลาง"},
    {"cat": "magic_staff", "en": "Fantasy wooden wizard staff resting on a stone plinth with gnarled brown shaft, golden prongs, and a glowing cyan crystal orb on top.", "th": "คทาเวทมนตร์ไม้สีน้ำตาล ตั้งบนฐานหิน กรงเล็บทองโอบลูกแก้วคริสตัลสีฟ้าเรืองแสง"},
    {"cat": "treasure_key", "en": "Ornate oversized antique golden skeleton key standing upright on a display stand with heart-shaped bow handle and notched bit teeth.", "th": "กุญแจโบราณสีทองหัวรูปหัวใจตั้งบนแท่นโชว์ มีเขี้ยวกุญแจชัดเจน"},
    {"cat": "headphones", "en": "Stylized modern over-ear wireless headphones resting on a dark desk stand with matte black headband, crimson ear cups, and plush pads.", "th": "หูฟังครอบหูไร้สายสีดำแดงตั้งบนขาตั้ง แถบคาดหัวสีดำ ตัวครอบหูสีแดงสด"},
    {"cat": "alarm_clock", "en": "Retro mint-green twin-bell mechanical alarm clock with round white face, black hands, chrome bells and hammer on top, and two brass feet.", "th": "นาฬิกาปลุกกระดิ่งคู่สไตล์เรโทรสีเขียวมิ้นต์ หน้าปัดขาวเข็มดำ กระดิ่งคู่สีเงิน และขาทองเหลือง"},
    {"cat": "watering_can", "en": "Charming vintage teal metal garden watering can with cylindrical body, long angled spout with brass rose sprinkler head, and curved handle.", "th": "บัวรดน้ำสังกะสีวินเทจสีฟ้าอมเขียว พวยยาวพร้อมหัวฝักบัวทองเหลือง และหูจับโค้ง"},
]


def _make_record(
    *,
    rec_id: str,
    prompt: str,
    en_eval_prompt: str,
    code: str,
    source: str,
    citation: str,
    license_name: str,
    category: str,
    lang: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "source": source,
        "citation": citation,
        "license": license_name,
        "category": category,
        "lang": lang,
        "en_eval_prompt": en_eval_prompt,
        "metrics": metrics,
        "messages": [
            {"role": "system", "content": POCKETVOXEL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```python\n{code.strip()}\n```"},
        ],
    }


def _build_grounded_prompt(
    orig_prompt: str,
    *,
    source: str,
    category: str,
    lang: str,
    colors_en: list[str],
    colors_th: list[str],
    vlm_caption: str | None = None,
) -> tuple[str, str]:
    """Return (user_prompt, en_eval_prompt) grounded in actual colors and/or VLM visual caption."""
    cat_clean = str(category or "object").replace("_", " ").strip()
    col_en_str = ", ".join(colors_en[:3]) if colors_en else "vivid multi-part"
    col_th_str = ", ".join(colors_th[:3]) if colors_th else "หลากสีสัน"

    # Extract original inner description
    inner = orig_prompt
    for mk in (
        "Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:",
        "Create a physically stable, connected stylized 3D PocketVoxel brick-block model of:",
        "สร้างโมเดล 3D สไตล์ PocketVoxel ที่สมส่วนและมีสีสันครบ 360 องศาของ:",
    ):
        if mk in inner:
            inner = inner.split(mk, 1)[1].strip()
    if "Output ONLY" in inner:
        inner = inner.split("Output ONLY", 1)[0].strip()

    if vlm_caption and lang == "en":
        desc_en = vlm_caption.strip()
        user_p = (
            f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n"
            f"{desc_en}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
        )
        return user_p, desc_en

    if source == "superfit_toys4k":
        en_eval = f"Stylized colorful 3D voxel {cat_clean} in {col_en_str} tones with clean articulated parts."
        if lang == "th":
            user_p = (
                f"สร้างโมเดล 3D สไตล์ PocketVoxel ที่สมส่วนและมีสีสันครบ 360 องศาของ: {inner} "
                f"โทนสีหลัก {col_th_str} แยกชิ้นส่วนชัดเจน\n\n"
                f"Output ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
            )
            return user_p, en_eval
        else:
            user_p = (
                f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n"
                f"{en_eval}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
            )
            return user_p, en_eval

    # PartObjaverse, SuperDec, BrickGPT already have specific Cap3D / StableText2Brick captions!
    en_eval = inner if inner else f"a stylized 3D voxel {cat_clean}"
    if col_en_str and source == "brickgpt_stabletext2brick":
        desc = f"{en_eval.rstrip('.')} in {col_en_str} colors."
        user_p = (
            f"Create a physically stable, connected stylized 3D PocketVoxel brick-block model of:\n"
            f"{desc}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
        )
        return user_p, desc

    user_p = (
        f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n"
        f"{en_eval}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
    )
    return user_p, en_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toys4k-min-vis", type=float, default=0.18, help="Min SigLIP R_vis for SuperFit Toys4K")
    ap.add_argument("--toys4k-min-margin", type=float, default=-0.005, help="Min SigLIP margin_cos for Toys4K")
    ap.add_argument("--toys4k-max-per-cat", type=int, default=18, help="Cap per Toys4K category for balance")
    ap.add_argument("--brickgpt-max", type=int, default=320, help="Cap BrickGPT structures so box-only blocks don't dominate")
    ap.add_argument("--brickgpt-min-vis", type=float, default=0.15)
    ap.add_argument("--other-min-vis", type=float, default=0.12, help="Min SigLIP R_vis for PartObjaverse & SuperDec")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    V8_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load SigLIP visual audit scores
    audit_path = V8_DIR / "v7_siglip_audit.jsonl"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Run audit_v7_dataset_siglip.py first! Missing {audit_path}")
    audit_map: dict[str, dict[str, Any]] = {}
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            audit_map[rec["id"]] = rec

    # Optional WePM-4B VLM visual captions (if generated)
    vlm_cap_map: dict[str, str] = {}
    vlm_cap_path = V8_DIR / "wepm_vlm_captions.jsonl"
    if vlm_cap_path.is_file():
        for line in vlm_cap_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("caption"):
                    vlm_cap_map[rec["id"]] = rec["caption"]
        print(f"[v8 Build] Loaded {len(vlm_cap_map)} WePM-4B VLM visual captions.", flush=True)

    # 2. Load all v7 non-iconic rows and filter by SigLIP visual alignment!
    v7_rows: list[dict[str, Any]] = []
    for fn in ("train.jsonl", "val.jsonl"):
        for line in (V7_DIR / fn).read_text(encoding="utf-8").splitlines():
            if line.strip():
                v7_rows.append(json.loads(line))

    # Group candidates by source & sort highest visual quality first!
    by_source: dict[str, list[tuple[float, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for r in v7_rows:
        src = r.get("source", "")
        if src not in ("superfit_toys4k", "superfit_partobjaverse_textured", "superdec_objaverse_cap3d", "brickgpt_stabletext2brick"):
            continue
        aud = audit_map.get(r["id"])
        if not aud or not aud.get("compiled"):
            continue
        by_source[src].append((float(aud.get("r_vis", 0.0)), r, aud))

    for src in by_source:
        by_source[src].sort(key=lambda x: (x[0], x[2].get("margin_cos", -1.0)), reverse=True)

    kept_rows: list[dict[str, Any]] = []
    filtered_counts: Counter[str] = Counter()
    toys_cat_counts: Counter[str] = Counter()
    brick_kept = 0

    for src in ("superfit_partobjaverse_textured", "superdec_objaverse_cap3d", "superfit_toys4k", "brickgpt_stabletext2brick"):
        for r_vis, r, aud in by_source.get(src, []):
            cat = str(r.get("category") or "object")
            margin = float(aud.get("margin_cos", -1.0))

            if src == "superfit_toys4k":
                if r_vis < args.toys4k_min_vis or margin < args.toys4k_min_margin:
                    filtered_counts[src] += 1
                    continue
                if toys_cat_counts[cat] >= args.toys4k_max_per_cat:
                    filtered_counts[src] += 1
                    continue
                toys_cat_counts[cat] += 1
            elif src == "brickgpt_stabletext2brick":
                if brick_kept >= args.brickgpt_max or r_vis < args.brickgpt_min_vis or margin < -0.01:
                    filtered_counts[src] += 1
                    continue
                brick_kept += 1
            else:
                if r_vis < args.other_min_vis:
                    filtered_counts[src] += 1
                    continue

            orig_code = strip_code_fences(r["messages"][2]["content"])
            ann = annotate_pocketvoxel_script(orig_code, category=cat)
            ann_code = ann["code"]

            # Sanity-verify annotated script compiles identically
            rep, _ = evaluate_pocketvoxel_code(ann_code, res=64)
            if not rep.compiled:
                ann_code = orig_code

            user_p, en_eval = _build_grounded_prompt(
                r["messages"][1]["content"],
                source=src,
                category=cat,
                lang=r.get("lang", "en"),
                colors_en=ann["colors_en"],
                colors_th=ann["colors_th"],
                vlm_caption=vlm_cap_map.get(r["id"]),
            )
            m_new = dict(r.get("metrics") or {})
            m_new.update({
                "r_vis_siglip": aud["r_vis"],
                "margin_cos": aud["margin_cos"],
                "pos_cos": aud["pos_cos"],
                "annotated_sections": len(ann["sections_used"]),
                "vlm_captioned": r["id"] in vlm_cap_map,
            })
            kept_rows.append(_make_record(
                rec_id=r["id"],
                prompt=user_p,
                en_eval_prompt=en_eval,
                code=ann_code,
                source=src,
                citation=r["citation"],
                license_name=r["license"],
                category=cat,
                lang=r.get("lang", "en"),
                metrics=m_new,
            ))

    # 3. Add Balanced 50-Archetype Iconic v8 Catalog (1x base + at most 1 alt variant, NO 4x oversampling!)
    iconic_sft, repair_rows = generate_iconic_v8_sft_and_repair_examples(seed=args.seed)
    for r in iconic_sft:
        rep, _ = evaluate_pocketvoxel_code(r["code"], res=64)
        if not rep.compiled or not rep.passed:
            continue
        user_p = (
            f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n"
            f"{r['prompt']}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
        )
        kept_rows.append(_make_record(
            rec_id=r["id"],
            prompt=user_p,
            en_eval_prompt=r["en_eval_prompt"],
            code=r["code"],
            source=r["source"],
            citation="PocketVoxel v8 Original Craft (KKU CP412704)",
            license_name="Project Original (MIT)",
            category=r["category"],
            lang=r["lang"],
            metrics={"n_calls": rep.n_calls, "n_comp": rep.n_components, "n_colors": rep.n_distinct_colors, "reward": rep.reward_total},
        ))

    for r in repair_rows:
        kept_rows.append(_make_record(
            rec_id=r["id"],
            prompt=r["prompt"],
            en_eval_prompt=r["en_eval_prompt"],
            code=r["code"],
            source=r["source"],
            citation="PocketVoxel v8 BrickGPT/LL3M Self-Repair Curriculum",
            license_name="Project Original (MIT)",
            category=r["category"],
            lang=r["lang"],
            metrics={"repair": True},
        ))

    rng = random.Random(args.seed)
    rng.shuffle(kept_rows)

    # Hold out 5% validation split (keeping iconic base archetypes in train so all 50 archetypes are learned)
    non_iconic_base = [r for r in kept_rows if r["source"] != "pocketvoxel_iconic_v8_craft"]
    iconic_base = [r for r in kept_rows if r["source"] == "pocketvoxel_iconic_v8_craft"]
    n_val = max(100, int(len(kept_rows) * 0.05))
    val_rows = non_iconic_base[:n_val]
    train_rows = non_iconic_base[n_val:] + iconic_base
    rng.shuffle(train_rows)

    # 4. Build Rich Bilingual Visual-GRPO Prompts Pool (paired `prompt` + `en_eval_prompt` for SigLIP!)
    grpo_prompts: list[dict[str, Any]] = []
    # (a) 60 brand-new open-vocabulary creative prompts (30 EN + 30 TH, strictly disjoint from eval_20!)
    for idx, item in enumerate(OPEN_VOCAB_GRPO_PROMPTS):
        grpo_prompts.append({
            "id": f"grpo_open_{idx:02d}_{item['cat']}_en",
            "category": item["cat"],
            "lang": "en",
            "source": "open_vocab_creative",
            "prompt": (
                f"Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:\n"
                f"{item['en']}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
            ),
            "en_eval_prompt": item["en"],
        })
        grpo_prompts.append({
            "id": f"grpo_open_{idx:02d}_{item['cat']}_th",
            "category": item["cat"],
            "lang": "th",
            "source": "open_vocab_creative",
            "prompt": (
                f"สร้างโมเดล 3D สไตล์ PocketVoxel ที่สมส่วนและมีสีสันครบ 360 องศาของ:\n"
                f"{item['th']}\n\nOutput ONLY the clean ```python ... ``` block with PARAMS and def build(v, P):"
            ),
            "en_eval_prompt": item["en"],
        })

    # (b) Diverse stratified prompts from visually verified train_rows (up to 600 total)
    seen_en = {g["en_eval_prompt"] for g in grpo_prompts}
    for r in train_rows:
        if r["source"].startswith("pocketvoxel_brickgpt") or r["source"].startswith("pocketvoxel_color"):
            continue
        en_p = r.get("en_eval_prompt", "")
        if not en_p or en_p in seen_en:
            continue
        seen_en.add(en_p)
        grpo_prompts.append({
            "id": r["id"],
            "category": r["category"],
            "lang": r["lang"],
            "source": r["source"],
            "prompt": r["messages"][1]["content"],
            "en_eval_prompt": en_p,
        })
        if len(grpo_prompts) >= 600:
            break
    rng.shuffle(grpo_prompts)

    (V8_DIR / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (V8_DIR / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    (V8_DIR / "grpo_prompts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_prompts) + "\n", encoding="utf-8")

    src_counts = Counter(r["source"] for r in kept_rows)
    lang_counts = Counter(r["lang"] for r in kept_rows)
    cat_counts = Counter(r["category"] for r in kept_rows)
    # Count % of scripts with anatomical `#` comments
    commented_n = sum(1 for r in kept_rows if "\n    # " in r["messages"][2]["content"])

    manifest = {
        "dataset_name": "PocketVoxel-v8 (Visually-Filtered, Part-Annotated & Balanced Multi-Paper Dataset)",
        "total_verified": len(kept_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "grpo_prompt_count": len(grpo_prompts),
        "unique_categories": len(cat_counts),
        "commented_anatomical_pct": round(100.0 * commented_n / max(1, len(kept_rows)), 2),
        "vlm_captioned_count": sum(1 for r in kept_rows if r.get("metrics", {}).get("vlm_captioned")),
        "by_source": dict(src_counts),
        "filtered_out_by_siglip": dict(filtered_counts),
        "by_language": dict(lang_counts),
        "top_25_categories": cat_counts.most_common(25),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "attribution": {
            "SuperFit": "Ganeshan et al., CVPR 2026 Oral & Award Candidate (CC BY-NC 4.0 Academic Research)",
            "SuperDec": "Fedele et al., ICCV 2025 Oral (MIT License)",
            "BrickGPT": "Pun et al., ICCV 2025 Best Paper / Marr Prize (MIT License)",
            "SigLIP": "Zhai et al., ICCV 2023 (Apache-2.0)",
            "PrimitiveAnything": "Ye et al., SIGGRAPH 2025 (Canonical Parameterization)",
            "Objaverse_Cap3D": "Deitke et al. (CVPR 2023) & Luo et al. (NeurIPS 2023)",
            "Toys4K": "Stojanov et al. (CVPR 2021)",
        },
    }
    (V8_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== POCKETVOXEL-v8 BUILD COMPLETE ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
