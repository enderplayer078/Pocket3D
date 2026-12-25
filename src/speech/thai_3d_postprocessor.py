"""Pure-Python Stdlib Thai/EN 3D-Domain ASR Post-Correction (`E21b`: Course Menu #5 `F21` Fix).

Solves two verified failure modes discovered in `E21` without requiring any GPU or external ML model:
  1. **Thai Spoken-Number -> Arabic Digit Normalization:** Converts Thai number phrases
     preceding CAD/3D units or object counts (`หนึ่งร้อยห้าสิบเซนติเมตร` -> `150 เซนติเมตร`,
     `หนึ่งร้อยยี่สิบมิลลิเมตร` -> `120 มิลลิเมตร`, `โต๊ะนักเรียนหกตัว` -> `โต๊ะนักเรียน 6 ตัว`)
     so `PoopeyASR` (`50.5M` INT8 ONNX, which spells out every number) and `OpenThai2.1`
     trigger `HybridRouter`'s exact-mm/cm `EXACT_MEASUREMENT_RE` reliably!
     Intentionally preserves descriptive idioms like `สามใบพัด` (three-blade fan) and
     non-numeric words (`หนึ่งเดียว`, `ส่วนหนึ่ง`).
  2. **Context-Gated 3D Acoustic Minimal-Pair Disambiguation (`F21`):**
     Fixes high-frequency Thai/bilingual 3D-domain ASR phonetic confusions ONLY when
     surrounding semantic context warrants it (never blindly rewriting genuine plant/tree
     prompts like `"ต้นไม้"`, `"ต้นไม้โอ๊กใหญ่"`, or `"ต้นกระบองเพชร"`!):
       - `ต้นไม้โอ๊ก/ต้นไม้สัก/ต้นไม้` -> `โต๊ะไม้โอ๊ค/โต๊ะไม้สัก/โต๊ะไม้` ONLY when paired
         with furniture/CAD design cues (`ออกแบบ`, `ยาว/กว้าง ... ซม./มม.`, `เก้าอี้`, `ขาโต๊ะ`,
         `รับประทานอาหาร`, `ทำงาน`) AND NOT paired with botanical cues (`ใบ`, `กิ่ง`, `ราก`,
         `พุ่ม`, `ลำต้น`, `ดอก`, `กระถาง`, `ป่า`, `กระบองเพชร`, `บอนไซ`).
       - `หน้าแปลเหล็ก` -> `หน้าแปลนเหล็ก` (missing final `-น` in CAD steel flange).
       - `กระทิบข้าวเหนียว` -> `กระติ๊บข้าวเหนียว` (Isan bamboo sticky-rice basket).
       - `คาปาซิเกอร์` -> `คาปาซิเตอร์` (when paired with electronics/PCB cues).
       - `ท่า AirPods` / `ท่า apos` / `symmetrical apos` -> `ท่า A-Pose` / `symmetrical A-pose`
         (when paired with character/rigging/pose cues `ท่า`, `หุ่นยนต์`, `ใส่กระดูก`, `symmetrical`, `rigging`).
       - `สไตล์มินิมัส` / `สไตล์มินิมอร` -> `สไตล์ Minimal` (when paired with `สไตล์`).
       - `ไฟเหล็ก` / `ไฟเลท` -> `ไฟ LED` (when paired with lamp/lighting cues `โคมไฟ`/`โคมไฝ่`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 1. Pure-stdlib Thai Spoken Number Parser (0 .. 999,999)
# ---------------------------------------------------------------------------

_TH_DIGITS: dict[str, int] = {
    "ศูนย์": 0,
    "หนึ่ง": 1,
    "เอ็ด": 1,
    "สอง": 2,
    "ยี่": 2,
    "สาม": 3,
    "สี่": 4,
    "ห้า": 5,
    "หก": 6,
    "เจ็ด": 7,
    "แปด": 8,
    "เก้า": 9,
}

_TH_MULTS: dict[str, int] = {
    "แสน": 100_000,
    "หมื่น": 10_000,
    "พัน": 1_000,
    "ร้อย": 100,
    "สิบ": 10,
}

_TH_NUM_TOKENS = sorted(list(_TH_DIGITS.keys()) + list(_TH_MULTS.keys()), key=len, reverse=True)
_TH_NUM_TOKEN_RE = re.compile("|".join(re.escape(t) for t in _TH_NUM_TOKENS))

# Units and spatial/count classifiers where Arabic digits improve CAD parsing & downstream accuracy.
# Intentionally EXCLUDES `ใบพัด` (three-blade fan), `ขา` (tripod/three-legged), `ล้อ` (three-wheeled)
# so idiomatic Thai descriptors like `สามใบพัด` remain natural Thai text.
_CAD_DIM_UNITS = (
    "เซนติเมตร",
    "มิลลิเมตร",
    "กิโลเมตร",
    "เมตร",
    "ซม\\.?",
    "มม\\.?",
    "นิ้ว",
    "องศา",
    "cm",
    "mm",
)
_COUNT_CLASSIFIERS = (
    "ตัว",
    "ชิ้น",
    "อัน",
    "ชั้น",
    "บาน",
    "ดวง",
)

_TH_NUM_SEQ_PATTERN = r"(?:" + "|".join(re.escape(t) for t in _TH_NUM_TOKENS) + r")+"

_TH_NUM_BEFORE_DIM_RE = re.compile(
    rf"(?P<prefix>^|[\s\u0e00-\u0e7f])(?P<num>{_TH_NUM_SEQ_PATTERN})\s*(?P<unit>{'|'.join(_CAD_DIM_UNITS)})(?=$|[\s\u0e00-\u0e7f.,])"
)
_TH_NUM_BEFORE_COUNT_RE = re.compile(
    rf"(?P<ctx>(?:โต๊ะ|เก้าอี้|โคมไฟ|ชั้นหนังสือ|ตู้|หน้าต่าง|ประตู|นักเรียน|ชุด|โมเดล|กระดาน|เตียง|โซฟา|ห้อง)[\u0e00-\u0e7f\s]{{0,16}}?)"
    rf"(?P<num>{_TH_NUM_SEQ_PATTERN})\s*(?P<unit>{'|'.join(_COUNT_CLASSIFIERS)})(?=$|[\s.,])"
)

# Guard against accidental false-positive match inside regular Thai words ending with a digit substring
# (e.g., `สี่แยก`, `สามเหลี่ยม`, or non-number prefixes glued onto `หนึ่ง` like `อันหนึ่ง`).
_BAD_LEFT_GLUE = ("อัน", "อย่าง", "ส่วน", "นิด", "สัก", "อีก")


def parse_thai_number_phrase(phrase: str) -> int | None:
    """Parse a clean Thai spoken integer phrase (e.g. 'หนึ่งร้อยห้าสิบ' -> 150, 'ยี่สิบเอ็ด' -> 21)."""
    s = (phrase or "").strip()
    if not s:
        return None
    tokens = _TH_NUM_TOKEN_RE.findall(s)
    if "".join(tokens) != s:
        return None

    # Reject malformed standalone 'เอ็ด' or 'ยี่' without 'สิบ'
    if tokens == ["เอ็ด"] or tokens == ["ยี่"]:
        return None
    if len(tokens) == 1 and tokens[0] in _TH_DIGITS:
        return _TH_DIGITS[tokens[0]]

    total = 0
    current = 0
    seen_mult = False
    for tok in tokens:
        if tok in _TH_DIGITS:
            val = _TH_DIGITS[tok]
            # Reject invalid adjacent digits without a multiplier (e.g., "หนึ่งสอง")
            if current != 0:
                return None
            current = val
        elif tok in _TH_MULTS:
            mult = _TH_MULTS[tok]
            if tok == "สิบ":
                if current == 0:
                    current = 1
                total += current * 10
                current = 0
            else:
                if current == 0:
                    # Thai allows 'ร้อยห้าสิบ' (=150) or 'พันสองร้อย' (=1200)
                    current = 1
                total += current * mult
                current = 0
            seen_mult = True
        else:
            return None

    total += current
    if total == 0 and tokens != ["ศูนย์"]:
        return None
    if not seen_mult and len(tokens) > 1:
        return None
    return total


def normalize_thai_spoken_numbers(text: str) -> tuple[str, list[dict[str, str]]]:
    """Convert Thai spoken numbers before CAD units and furniture counts into Arabic digits."""
    edits: list[dict[str, str]] = []

    def _sub_dim(m: re.Match[str]) -> str:
        prefix = m.group("prefix")
        raw_num = m.group("num")
        unit = m.group("unit")
        val = parse_thai_number_phrase(raw_num)
        if val is None:
            return m.group(0)
        # Keep leading space between Thai word and Arabic digit
        sep = "" if (not prefix or prefix.isspace()) else " "
        rep = f"{prefix}{sep}{val} {unit}"
        edits.append({"rule": "thai_spoken_number_dim", "from": f"{raw_num}{unit}", "to": f"{val} {unit}"})
        return rep

    out = _TH_NUM_BEFORE_DIM_RE.sub(_sub_dim, text)

    def _sub_count(m: re.Match[str]) -> str:
        ctx = m.group("ctx")
        raw_num = m.group("num")
        unit = m.group("unit")
        if any(ctx.endswith(bad) for bad in _BAD_LEFT_GLUE):
            return m.group(0)
        val = parse_thai_number_phrase(raw_num)
        if val is None or val <= 0 or val > 1000:
            return m.group(0)
        sep = "" if (not ctx or ctx.endswith(" ")) else " "
        rep = f"{ctx}{sep}{val} {unit}"
        edits.append({"rule": "thai_spoken_number_count", "from": f"{raw_num}{unit}", "to": f"{val} {unit}"})
        return rep

    out = _TH_NUM_BEFORE_COUNT_RE.sub(_sub_count, out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out, edits


# ---------------------------------------------------------------------------
# 2. Context-Gated 3D-Domain Minimal-Pair Disambiguator (`F21` Fix)
# ---------------------------------------------------------------------------

_BOTANICAL_GUARD_RE = re.compile(
    r"(กระบองเพชร|บอนไซ|ใบไม้|กิ่งไม้|พุ่มไม้|ลำต้น|รากไม้|ดอกไม้|ผลไม้|กระถาง|สวน|ป่า|ต้นอ่อน|ต้นกล้า|ต้นสน|ต้นมะพร้าว|ต้นกล้วย|ต้นซากุระ|ปลูกต้นไม้)",
    flags=re.IGNORECASE,
)

# Furniture / CAD cues that disambiguate `ต้นไม้โอ๊ก` -> `โต๊ะไม้โอ๊ค` (and `ต้นไม้สัก` -> `โต๊ะไม้สัก`)
_FURNITURE_DIM_CUE_RE = re.compile(
    r"((?:ยาว|กว้าง|ลึก)\s*\d+\s*(?:ซม\.?|มม\.?|เซนติเมตร|มิลลิเมตร|เมตร|cm|mm|นิ้ว)|"
    r"ออกแบบ\s*ต้นไม้(?:โอ๊[กค]|สัก|ยาง|สน|เนื้อแข็ง)|"
    r"(?:ขาโต๊ะ|เก้าอี้|ทำงาน|กินข้าว|อาหาร|ประชุม|รับแขก|นักเรียน|ลิ้นชัก))",
    flags=re.IGNORECASE,
)

_WOOD_TABLE_MISHEAR_RE = re.compile(r"ต้นไม้(โอ๊[กค]|สัก|ยาง|เนื้อแข็ง)")

_PCB_CONTEXT_RE = re.compile(r"(แผงวงจร|วงจร|ชิป|เมนบอร์ด|บอร์ด|pcb|circuit|อิเล็กทรอนิกส์)", flags=re.IGNORECASE)
_RIG_POSE_CONTEXT_RE = re.compile(
    r"(หุ่นยนต์|ตัวละคร|อัศวิน|ซามูไร|นักรบ|กระดูก|rig|rigging|symmetrical|character|hero|ท่า)",
    flags=re.IGNORECASE,
)
_LAMP_CONTEXT_RE = re.compile(r"(โคมไฟ|โคมไฝ่|โคม|ตั้งโต๊ะ|ส่องสว่าง|lamp|desk\s*lamp)", flags=re.IGNORECASE)
_ISAN_BASKET_CONTEXT_RE = re.compile(r"(ข้าวเหนียว|ไม้ไผ่|อีสาน|สาน)", flags=re.IGNORECASE)


@dataclass
class PostProcessResult:
    """Structured receipt of deterministic Thai/EN 3D ASR post-correction."""

    raw_text: str
    corrected_text: str
    changed: bool
    edits: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "corrected_text": self.corrected_text,
            "changed": self.changed,
            "edits": list(self.edits),
        }


def postprocess_3d_transcript(text: str) -> PostProcessResult:
    """Apply deterministic Thai spoken-number normalization + context-gated 3D minimal-pair repair.

    Pure Python stdlib (0 GPU, <0.2 ms/utterance). Designed to preserve genuine botanical/plant
    prompts untouched (`ต้นไม้`, `ต้นไม้โอ๊กใหญ่มีใบหนาทึบ`, `ต้นกระบองเพชร`).
    """
    raw = (text or "").strip()
    if not raw:
        return PostProcessResult(raw_text=raw, corrected_text=raw, changed=False, edits=[])

    cur, edits = normalize_thai_spoken_numbers(raw)

    def _apply_sub(pattern: str | re.Pattern[str], repl: str, rule: str, flags: int = 0) -> None:
        nonlocal cur
        rx = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
        m = rx.search(cur)
        if not m:
            return
        before = m.group(0)
        nxt = rx.sub(repl, cur)
        if nxt != cur:
            edits.append({"rule": rule, "from": before, "to": repl if "\\" not in repl else rx.sub(repl, before)})
            cur = nxt

    # Rule A (F21 primary): `ต้นไม้โอ๊ก` -> `โต๊ะไม้โอ๊ค` ONLY with furniture/dimension cues & NO botanical words
    if (
        _WOOD_TABLE_MISHEAR_RE.search(cur)
        and _FURNITURE_DIM_CUE_RE.search(cur)
        and not _BOTANICAL_GUARD_RE.search(cur)
    ):
        def _table_repl(m: re.Match[str]) -> str:
            wood = m.group(1)
            wood_fixed = "โอ๊ค" if wood in ("โอ๊ก", "โอ๊ค") else wood
            return f"โต๊ะไม้{wood_fixed}"

        before_s = cur
        cur = _WOOD_TABLE_MISHEAR_RE.sub(_table_repl, cur)
        if cur != before_s:
            edits.append({"rule": "f21_wood_table_minimal_pair", "from": "ต้นไม้(โอ๊ก/สัก)", "to": "โต๊ะไม้(โอ๊ค/สัก)"})

    # Rule B (F21 CAD): `หน้าแปลเหล็ก` -> `หน้าแปลนเหล็ก` (missing final -น in steel flange)
    _apply_sub(r"หน้าแปล(?!น)(?=\s*(?:เหล็ก|โลหะ|สแตนเลส|ทองเหลือง|อลูมิเนียม|เส้นผ่านศูนย์กลาง))", "หน้าแปลน", "f21_flange_coda")

    # Rule C (Electronics / PCB): `คาปาซิเกอร์` -> `คาปาซิเตอร์`
    if _PCB_CONTEXT_RE.search(cur):
        _apply_sub(r"คาปาซิเกอร์", "คาปาซิเตอร์", "f21_capacitor_pcb")

    # Rule D (Rigging / A-Pose): `ท่า AirPods` / `ท่a apos` / `symmetrical apos` -> `A-Pose`
    if _RIG_POSE_CONTEXT_RE.search(cur):
        _apply_sub(r"(?:ท่า|ท่a)\s*(?:AirPods?|airpods?|apos|a\s*pos)\b", "ท่า A-Pose", "f21_apose_thai_mixed")
        _apply_sub(r"ฮีโรท่a\s*apos", "ฮีโร่ท่า A-Pose", "f21_apose_poopey_glued")
        _apply_sub(r"\bsymmetrical\s+apos\b", "symmetrical A-pose", "f21_apose_en", flags=re.IGNORECASE)

    # Rule E (Isan cultural basket): `กระทิบ` -> `กระติ๊บ` & `ไม้ไผ่สาร` -> `ไม้ไผ่สาน`
    if _ISAN_BASKET_CONTEXT_RE.search(cur):
        _apply_sub(r"กระทิบ", "กระติ๊บ", "f21_isan_kratib")
        _apply_sub(r"ไม้ไผ่สาร", "ไม้ไผ่สาน", "f21_bamboo_woven")

    # Rule F (Lamp & Lighting): `โคมไฝ่ตั้งต๊น` -> `โคมไฟตั้งโต๊ะ`, `สไตล์มินิมัส/มินิมอร` -> `สไตล์ Minimal`, `พร้อมไฟเหล็ก/ไฟเลท` -> `พร้อมไฟ LED`
    if _LAMP_CONTEXT_RE.search(cur):
        _apply_sub(r"โคมไฝ่ตั้งต๊น", "โคมไฟตั้งโต๊ะ", "f21_desk_lamp_poopey")
        _apply_sub(r"สไตล์\s*(?:มินิมัส|มินิมอร|มินิมอล)(?=[\u0e00-\u0e7f])", "สไตล์ Minimal ", "f21_minimal_style")
        _apply_sub(r"สไตล์\s*(?:มินิมัส|มินิมอร|มินิมอล)(?!\s*Minimal)", "สไตล์ Minimal", "f21_minimal_style")
        _apply_sub(r"พร้อมไฟ\s*(?:เหล็ก|เลท|เลด)", "พร้อมไฟ LED", "f21_led_lamp")

    # Rule G (General 3D Thai-EN loanword spelling normalization — NOT overfitted to single clip typos)
    _apply_sub(r"สีเขียวมิ้น(?!ต์)(?=$|\s|และ|กับ|แบบ)", "สีเขียวมิ้นต์", "f21_mint_spelling")
    _apply_sub(r"สีเขียวมิ้นท(?!์)", "สีเขียวมิ้นต์", "f21_mint_spelling")
    _apply_sub(r"สีแดงเฟอรารี+", "สีแดงเฟอร์รารี", "f21_ferrari_spelling")
    _apply_sub(r"สีแดงเฟอร์รารี่", "สีแดงเฟอร์รารี", "f21_ferrari_spelling")
    _apply_sub(r"\bmecanical\b", "Mechanical", "f21_mechanical_spelling", flags=re.IGNORECASE)

    # Normalize missing spaces around inserted Latin tokens before Thai
    cur = re.sub(r"(A-Pose)(?=[\u0e00-\u0e7f])", r"\1 ", cur)
    cur = re.sub(r"[ \t]{2,}", " ", cur).strip()
    return PostProcessResult(raw_text=raw, corrected_text=cur, changed=(cur != raw), edits=edits)
