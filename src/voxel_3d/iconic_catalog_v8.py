"""PocketVoxel v8 Expanded High-Craft Bilingual Catalog (+30 New Verified Archetypes -> 50 Total).

Solves `F12` (Iconic-20 Oversampling Prior Bleed) by expanding commented high-craft archetypes
from 20 -> 50 diverse classes across ALL domains with ZERO 4x oversampling AND ZERO overlap
with the 20 strictly held-out test classes in `eval_20_open_vocab.json`!

Held-out test classes (STRICTLY EXCLUDED):
  fox, turtle, owl, elephant, wizard_hat, knight_helmet, king_slime, snowman, biplane, vespa,
  grand_piano, trumpet, great_ball, rubiks_cube, duck_toy, toy_train, ramen_bowl, coffee_mug,
  lighthouse, cactus_pot.
"""
from __future__ import annotations

import random
from typing import Any

from src.voxel_3d.iconic_catalog import ICONIC_RECIPES, _substitute_params


ICONIC_V8_EXTRA_RECIPES: list[dict[str, Any]] = [
    # ==================== LIVING CREATURES (+6) ====================
    {
        "id": "panda_bear",
        "domain": "living_creature",
        "en": "Cute stylized sitting giant panda with plump white belly, black shoulders and limbs, round white head with black eye patches, black round ears, tiny black nose, and green bamboo stalk.",
        "th": "แพนด้ายักษ์นั่งตัวอ้วนกลมน่ารัก ท้องสีขาว ไหล่และแขนขาสีดำ หัวกลมสีขาวมีขอบตาดำ หูกลมสีดำ จมูกดำ และถือต้นไผ่สีเขียว",
        "code": """PARAMS = {'col_white': '#F5F6F8', 'col_black': '#1D1F26', 'col_bamboo': '#4EA046'}
def build(v, P):
    # main body and torso
    v.ellipsoid((0, 0.06, 0.48), (0.44, 0.40, 0.44), P['col_white'])
    v.ellipsoid((0, 0.04, 0.72), (0.42, 0.36, 0.16), P['col_black'])
    # upper head, ears, and face detail
    v.sphere((0, -0.04, 1.12), 0.35, P['col_white'])
    v.sphere((0.26, -0.02, 1.42), 0.12, P['col_black'], sym=True)
    v.ellipsoid((0.15, -0.34, 1.15), (0.10, 0.07, 0.12), P['col_black'], rot=(0, 0, -14), sym=True)
    v.sphere((0.14, -0.39, 1.17), 0.032, '#FFFFFF', sym=True)
    v.ellipsoid((0, -0.37, 1.04), (0.075, 0.06, 0.05), P['col_black'])
    # paired side arms and legs
    v.ellipsoid((0.38, -0.14, 0.62), (0.14, 0.24, 0.16), P['col_black'], rot=(20, 0, -18), sym=True)
    v.ellipsoid((0.28, -0.20, 0.18), (0.16, 0.26, 0.16), P['col_black'], sym=True)
    v.ellipsoid((0.28, -0.36, 0.16), (0.10, 0.06, 0.10), '#3B3F4A', sym=True)
    # green bamboo stalk held on right side
    v.cyl((0.40, -0.30, 0.68), 0.042, 0.88, P['col_bamboo'], rot=(8, -10, 0))
    v.ellipsoid((0.48, -0.32, 1.04), (0.12, 0.05, 0.06), '#66BA58', rot=(0, -25, 0))
    # rear puff tail
    v.sphere((0, 0.44, 0.24), 0.10, P['col_black'])""",
        "color_variants": [
            {"col_black": "#1D1F26", "en_mod": "classic black and white panda", "th_mod": "แพนด้าขาวดำคลาสสิก"},
            {"col_black": "#6B442A", "en_mod": "rare brown and white Qinling panda", "th_mod": "แพนด้าสีน้ำตาลขาว"},
        ],
    },
    {
        "id": "green_frog",
        "domain": "living_creature",
        "en": "Cute stylized sitting green tree frog with plump emerald body, pale yellow-cream belly, two big bulging eyes on top of the head, rosy cheeks, wide mouth line, and folded webbed legs.",
        "th": "กบต้นไม้สีเขียวตัวกลมน่ารัก ท้องสีเหลืองครีม ตาโตนูนสองข้างบนหัว แก้มสีชมพู ปากยิ้มกว้าง และขาพับสองข้าง",
        "code": """PARAMS = {'col_skin': '#48A846', 'col_belly': '#E8E4A0', 'col_eye': '#F5D038', 'col_cheek': '#EE8498'}
def build(v, P):
    # main body and cream belly
    v.ellipsoid((0, 0.06, 0.46), (0.48, 0.46, 0.38), P['col_skin'])
    v.ellipsoid((0, -0.18, 0.40), (0.34, 0.26, 0.26), P['col_belly'])
    # wide flat frog head and bulging top eyes
    v.ellipsoid((0, -0.12, 0.84), (0.46, 0.40, 0.26), P['col_skin'])
    v.sphere((0.24, -0.24, 1.12), 0.16, P['col_skin'], sym=True)
    v.sphere((0.24, -0.34, 1.13), 0.10, P['col_eye'], sym=True)
    v.sphere((0.24, -0.41, 1.13), 0.055, '#14161C', sym=True)
    v.sphere((0.22, -0.44, 1.16), 0.022, '#FFFFFF', sym=True)
    # rosy cheeks and smile line
    v.sphere((0.32, -0.38, 0.80), 0.075, P['col_cheek'], sym=True)
    v.box((0, -0.49, 0.78), (0.36, 0.06, 0.04), '#255E28', roundness=0.25)
    # front legs and folded hind thighs with webbed feet
    v.cyl((0.24, -0.26, 0.20), 0.075, 0.34, P['col_skin'], rot=(-12, 0, 0), sym=True)
    v.box((0.26, -0.34, 0.05), (0.18, 0.22, 0.08), '#3A8E3A', roundness=0.40, sym=True)
    v.ellipsoid((0.46, 0.16, 0.28), (0.16, 0.28, 0.22), '#3E963E', rot=(14, 0, -12), sym=True)
    v.box((0.44, 0.06, 0.05), (0.24, 0.30, 0.08), '#3A8E3A', roundness=0.40, sym=True)""",
        "color_variants": [
            {"col_skin": "#48A846", "en_mod": "bright emerald green", "th_mod": "สีเขียวสด"},
            {"col_skin": "#3A94C8", "col_eye": "#F59824", "en_mod": "blue poison dart frog", "th_mod": "กบสีฟ้าสด"},
        ],
    },
    {
        "id": "white_bunny",
        "domain": "living_creature",
        "en": "Cute stylized sitting white rabbit with plump fluffy body, tall upright ears with pink inner lining, dark glossy eyes, tiny pink nose, soft front paws, and round cotton puff tail.",
        "th": "กระต่ายสีขาวนั่งตัวน่ารัก ตัวกลมฟู หูยาวตั้งตรงด้านในสีชมพู ตาดำมีประกาย จมูกสีชมพูจิ๋ว อุ้งเท้าหน้า และหางปุยกลมด้านหลัง",
        "code": """PARAMS = {'col_fur': '#F4EFE8', 'col_pink': '#F094A8', 'col_shade': '#DFD6CA'}
def build(v, P):
    # main sitting body and haunches
    v.superfrustum((0, 0.06, 0.42), (0.62, 0.68, 0.72), P['col_fur'], roundness=0.95, taper=0.72)
    v.ellipsoid((0.26, 0.12, 0.24), (0.18, 0.24, 0.20), P['col_shade'], sym=True)
    # round head, cheeks, eyes, and pink nose
    v.sphere((0, -0.08, 0.96), 0.33, P['col_fur'])
    v.ellipsoid((0.14, -0.34, 0.90), (0.12, 0.10, 0.09), P['col_fur'], sym=True)
    v.sphere((0, -0.40, 0.94), 0.05, P['col_pink'])
    v.sphere((0.15, -0.36, 1.00), 0.062, '#1A1C24', sym=True)
    v.sphere((0.13, -0.40, 1.02), 0.022, '#FFFFFF', sym=True)
    # tall upright bunny ears with pink inner
    v.ellipsoid((0.15, -0.02, 1.50), (0.10, 0.08, 0.34), P['col_fur'], rot=(-6, 10, 0), sym=True)
    v.ellipsoid((0.15, -0.07, 1.48), (0.055, 0.04, 0.24), P['col_pink'], rot=(-6, 10, 0), sym=True)
    # paws and fluffy cotton tail
    v.ellipsoid((0.16, -0.24, 0.12), (0.10, 0.18, 0.10), P['col_fur'], sym=True)
    v.ellipsoid((0.24, -0.02, 0.08), (0.11, 0.22, 0.09), P['col_fur'], sym=True)
    v.sphere((0, 0.44, 0.22), 0.15, '#FFFFFF')""",
        "color_variants": [
            {"col_fur": "#F4EFE8", "en_mod": "snow white rabbit", "th_mod": "กระต่ายสีขาว"},
            {"col_fur": "#C49464", "col_shade": "#9E7044", "en_mod": "caramel lop bunny", "th_mod": "กระต่ายสีคาราเมล"},
        ],
    },
    {
        "id": "blue_whale",
        "domain": "living_creature",
        "en": "Cute stylized blue whale with smooth rounded ocean-blue body, grooved white underside belly, wide pectoral side flippers, forked horizontal tail flukes, dark eyes, and a light blue water spout.",
        "th": "ปลาวาฬสีน้ำเงินตัวน่ารัก ลำตัวกลมมนสีน้ำเงิน ท้องสีขาวมีร่อง ครีบข้างสองข้าง หางแฉกแนวนอน ตาดำ และน้ำพุสีฟ้าพุ่งบนหลัง",
        "code": """PARAMS = {'col_body': '#3674B5', 'col_belly': '#F2F5FA', 'col_spout': '#84D4F8'}
def build(v, P):
    # main whale body and grooved white belly
    v.ellipsoid((0, -0.10, 0.46), (0.48, 0.68, 0.40), P['col_body'])
    v.ellipsoid((0, -0.16, 0.28), (0.42, 0.58, 0.22), P['col_belly'])
    # tapered rear tail stock and wide horizontal tail flukes
    v.superfrustum((0, 0.56, 0.42), (0.38, 0.32, 0.62), P['col_body'], roundness=0.95, taper=0.35, rot=(82, 0, 0))
    v.ellipsoid((0.24, 0.88, 0.46), (0.28, 0.16, 0.06), P['col_body'], rot=(0, 0, -24), sym=True)
    # paired pectoral flippers
    v.ellipsoid((0.52, -0.10, 0.30), (0.26, 0.16, 0.06), P['col_body'], rot=(0, 22, 18), sym=True)
    # cute side eyes
    v.sphere((0.40, -0.48, 0.44), 0.062, '#14161E', sym=True)
    v.sphere((0.42, -0.52, 0.46), 0.022, '#FFFFFF', sym=True)
    # twin arching water spout on top blowhole
    v.tube([(0, -0.20, 0.84), (0, -0.20, 1.24), (0.20, -0.20, 1.38)], 0.052, P['col_spout'], sym=True)
    v.sphere((0.22, -0.20, 1.38), 0.075, P['col_spout'], sym=True)""",
        "color_variants": [
            {"col_body": "#3674B5", "en_mod": "ocean blue whale", "th_mod": "วาฬสีน้ำเงิน"},
            {"col_body": "#20242E", "en_mod": "black and white orca", "th_mod": "วาฬเพชฌฆาตดำขาว"},
        ],
    },
    {
        "id": "goldfish",
        "domain": "living_creature",
        "en": "Stylized bright orange goldfish with plump oval body, flowing translucent-style fan tail fin, tall dorsal fin, paired side pectoral fins, big round eyes, and tiny coral pedestal base.",
        "th": "ปลาทองสีส้มสด ตัวอ้วนกลม ครีบหางแผ่บานสวย ครีบหลังสูง ครีบข้างสองข้าง ตากลมโต ตั้งบนฐานปะการังเล็ก",
        "code": """PARAMS = {'col_fish': '#F27C22', 'col_fin': '#F7BA48', 'col_white': '#FFF6E8', 'col_base': '#4A8CA8'}
def build(v, P):
    # small ocean pedestal base for solid ground support
    v.cyl((0, 0.04, 0.06), 0.34, 0.12, P['col_base'])
    v.cyl((0, 0.04, 0.22), 0.10, 0.24, P['col_base'])
    # plump goldfish body and white belly patch
    v.ellipsoid((0, -0.06, 0.62), (0.30, 0.56, 0.34), P['col_fish'])
    v.ellipsoid((0, -0.10, 0.46), (0.22, 0.42, 0.18), P['col_white'])
    # tall dorsal fin and flowing forked fan tail
    v.box((0, 0.04, 1.00), (0.07, 0.42, 0.26), P['col_fin'], roundness=0.45, rot=(-16, 0, 0))
    v.superfrustum((0, 0.56, 0.64), (0.10, 0.34, 0.52), P['col_fin'], roundness=0.45, taper=1.65, rot=(90, 0, 0))
    v.ellipsoid((0, 0.72, 0.80), (0.06, 0.26, 0.16), P['col_fin'], rot=(-28, 0, 0))
    v.ellipsoid((0, 0.72, 0.48), (0.06, 0.26, 0.16), P['col_fin'], rot=(28, 0, 0))
    # paired side pectoral fins
    v.ellipsoid((0.32, -0.14, 0.52), (0.16, 0.22, 0.06), P['col_fin'], rot=(0, 32, -20), sym=True)
    # big glossy eyes and cute mouth
    v.sphere((0.20, -0.46, 0.68), 0.075, '#FFFFFF', sym=True)
    v.sphere((0.23, -0.50, 0.68), 0.045, '#14161E', sym=True)
    v.torus((0, -0.60, 0.56), 0.06, 0.032, '#E05A18', rot=(90, 0, 0))""",
        "color_variants": [
            {"col_fish": "#F27C22", "col_fin": "#F7BA48", "en_mod": "golden orange", "th_mod": "สีส้มทอง"},
            {"col_fish": "#D93232", "col_fin": "#F7EFE6", "en_mod": "red and white koi", "th_mod": "ปลาคาร์ปแดงขาว"},
        ],
    },
    {
        "id": "teddy_bear",
        "domain": "collectible_toy",
        "en": "Cute stylized plush brown teddy bear sitting upright with round stitched belly patch, big round ears, tan muzzle with black button nose, dark button eyes, red bow tie, and outstretched arms and legs.",
        "th": "ตุ๊กตาหมีเท็ดดี้สีน้ำตาลนั่งตัวน่ารัก ท้องปะผ้าสีครีม หูกลมโต ปากสีครีมจมูกกระดุมดำ ตากระดุมดำ หูกระต่ายสีแดง และแขนขานุ่มน่ารัก",
        "code": """PARAMS = {'col_fur': '#9C6438', 'col_tan': '#E6C8A0', 'col_bow': '#D63238'}
def build(v, P):
    # main plush body and oval tan belly
    v.ellipsoid((0, 0.04, 0.48), (0.42, 0.36, 0.44), P['col_fur'])
    v.ellipsoid((0, -0.18, 0.48), (0.26, 0.16, 0.28), P['col_tan'])
    # round teddy head, ears, tan muzzle, and button eyes
    v.sphere((0, -0.02, 1.12), 0.36, P['col_fur'])
    v.sphere((0.28, 0.0, 1.42), 0.14, P['col_fur'], sym=True)
    v.sphere((0.28, -0.06, 1.42), 0.08, P['col_tan'], sym=True)
    v.ellipsoid((0, -0.34, 1.04), (0.16, 0.14, 0.13), P['col_tan'])
    v.ellipsoid((0, -0.46, 1.08), (0.065, 0.045, 0.05), '#1A181C')
    v.sphere((0.14, -0.34, 1.18), 0.052, '#181A20', sym=True)
    v.sphere((0.13, -0.38, 1.20), 0.018, '#FFFFFF', sym=True)
    # red neck bow tie
    v.cone((0.06, -0.30, 0.80), 0.08, 0.02, 0.14, P['col_bow'], rot=(0, 90, 0), sym=True)
    v.sphere((0, -0.31, 0.80), 0.055, P['col_bow'])
    # paired arms and sitting feet with tan paw pads
    v.ellipsoid((0.44, -0.06, 0.62), (0.16, 0.16, 0.24), P['col_fur'], rot=(14, -22, 0), sym=True)
    v.ellipsoid((0.26, -0.26, 0.18), (0.17, 0.26, 0.17), P['col_fur'], sym=True)
    v.ellipsoid((0.26, -0.46, 0.18), (0.11, 0.06, 0.12), P['col_tan'], sym=True)""",
        "color_variants": [
            {"col_fur": "#9C6438", "en_mod": "warm chocolate brown", "th_mod": "สีน้ำตาลอบอุ่น"},
            {"col_fur": "#E8D2B4", "col_tan": "#FFF6EA", "col_bow": "#3872C4", "en_mod": "cream beige with blue bow", "th_mod": "สีครีมหูกระต่ายน้ำเงิน"},
        ],
    },
    # ==================== FANTASY & HEADGEAR (+5) ====================
    {
        "id": "golden_crown",
        "domain": "fantasy_character",
        "en": "Royal golden king crown with thick ornate gold circlet band, five tall pointed golden spires topped with pearl orbs, crimson velvet inner cap, and sparkling red and sapphire gemstones around the rim.",
        "th": "มงกุฎพระราชาสีทองอร่าม ขอบมงกุฎทองหนา ยอดแหลมห้ายอดประดับไข่มุก ผ้ากำมะหยี่สีแดงเข้มด้านใน และอัญมณีทับทิมกับไพลินรอบขอบ",
        "code": """PARAMS = {'col_gold': '#E8B832', 'col_velvet': '#9E1E2C', 'col_ruby': '#E82C3C', 'col_sapphire': '#2E6CD8'}
def build(v, P):
    # base velvet cap and gold circlet ring
    v.cyl((0, 0, 0.34), 0.64, 0.56, P['col_velvet'])
    v.sphere((0, 0, 0.64), 0.60, P['col_velvet'])
    v.torus((0, 0, 0.14), 0.66, 0.12, P['col_gold'])
    v.torus((0, 0, 0.44), 0.68, 0.10, P['col_gold'])
    # 6 tall crown spires with golden pearl finials around perimeter
    for i in range(6):
        ang = i * 1.0472
        x, y = 0.64 * math.sin(ang), -0.64 * math.cos(ang)
        v.cone((x, y, 0.44), 0.18, 0.03, 0.54, P['col_gold'])
        v.sphere((x, y, 1.02), 0.085, '#FFF2C2')
        gem_col = P['col_ruby'] if (i % 2 == 0) else P['col_sapphire']
        v.sphere((0.72 * math.sin(ang), -0.72 * math.cos(ang), 0.28), 0.085, gem_col)
    # top cross finial orb
    v.sphere((0, 0, 1.24), 0.14, P['col_gold'])
    v.box((0, 0, 1.44), (0.07, 0.07, 0.24), P['col_gold'])
    v.box((0, 0, 1.46), (0.20, 0.07, 0.07), P['col_gold'])""",
        "color_variants": [
            {"col_gold": "#E8B832", "col_velvet": "#9E1E2C", "en_mod": "royal gold and crimson", "th_mod": "สีทองและกำมะหยี่แดง"},
            {"col_gold": "#D0D8E4", "col_velvet": "#2B468C", "en_mod": "silver and royal blue", "th_mod": "สีเงินและน้ำเงิน"},
        ],
    },
    {
        "id": "viking_helmet",
        "domain": "fantasy_character",
        "en": "Stylized Norse Viking iron helmet with riveted steel dome, bronze brow band, vertical nose guard, and two large upward-curving ivory horns mounted on the sides.",
        "th": "หมวกไวกิ้งเหล็กนอร์ส ทรงกลมสีเหล็กตอกหมุด ขอบคิ้วสีบรอนซ์ แผ่นกันจมูก และเขาสีงาช้างโค้งขึ้นสองข้าง",
        "code": """PARAMS = {'col_iron': '#6E7886', 'col_bronze': '#B88442', 'col_horn': '#F2E8D2', 'col_dark': '#2C3038'}
def build(v, P):
    # domed iron helmet shell with dark inner base
    v.sphere((0, 0, 0.54), 0.56, P['col_iron'])
    v.box((0, 0, 0.20), (1.30, 1.30, 0.44), P['col_iron'], mode='cut')
    v.cyl((0, 0, 0.46), 0.54, 0.14, P['col_dark'])
    # bronze brow band, cross ridge, and nasal guard
    v.torus((0, 0, 0.48), 0.56, 0.068, P['col_bronze'])
    v.box((0, 0, 0.78), (0.10, 1.14, 0.66), P['col_bronze'], roundness=0.25, mode='paint')
    v.box((0, -0.56, 0.26), (0.13, 0.08, 0.42), P['col_bronze'], roundness=0.18)
    # bronze horn sockets and large curved ivory Viking horns
    v.cyl((0.54, 0.0, 0.66), 0.15, 0.14, P['col_bronze'], rot=(0, 72, 0), sym=True)
    v.tube([(0.54, 0.0, 0.66), (0.78, -0.04, 0.80), (0.88, -0.06, 1.08), (0.76, -0.04, 1.34)], 0.11, P['col_horn'], sym=True)
    v.cone((0.76, -0.04, 1.32), 0.10, 0.02, 0.26, '#38322E', rot=(0, -24, 0), sym=True)""",
        "color_variants": [
            {"col_iron": "#6E7886", "col_bronze": "#B88442", "en_mod": "forged iron and bronze", "th_mod": "เหล็กกล้าและบรอนซ์"},
        ],
    },
    {
        "id": "pirate_hat",
        "domain": "fantasy_character",
        "en": "Classic black captain pirate bicorne hat with wide upturned curved brim, gold trim piping, white skull and crossbones emblem on the front, and bright red side feather plume.",
        "th": "หมวกกัปตันโจรสลัดสีดำ ปีกหมวกพับขึ้นกว้าง ขอบขลิบสีทอง ลายหัวกะโหลกไขว้สีขาวด้านหน้า และขนนกสีแดงประดับด้านข้าง",
        "code": """PARAMS = {'col_hat': '#22242C', 'col_gold': '#E8B634', 'col_skull': '#F4F2EC', 'col_feather': '#D63038'}
def build(v, P):
    # dark velvet base crown
    v.ellipsoid((0, 0.02, 0.46), (0.50, 0.44, 0.42), P['col_hat'])
    v.box((0, 0.02, 0.10), (1.20, 1.20, 0.22), P['col_hat'], mode='cut')
    # wide dramatic upturned front and back bicorne flaps
    v.ellipsoid((0, -0.26, 0.60), (0.86, 0.14, 0.46), P['col_hat'], rot=(-12, 0, 0))
    v.ellipsoid((0, 0.30, 0.56), (0.82, 0.14, 0.42), P['col_hat'], rot=(14, 0, 0))
    v.box((0, 0.02, 0.18), (1.52, 0.68, 0.14), P['col_hat'], roundness=0.45)
    # gold rim accents along top edge
    v.tube([(-0.74, -0.24, 0.56), (-0.42, -0.34, 0.94), (0.0, -0.36, 1.04), (0.42, -0.34, 0.94), (0.74, -0.24, 0.56)], 0.048, P['col_gold'])
    # crisp white skull and crossbones on front flap
    v.sphere((0, -0.40, 0.66), 0.14, P['col_skull'])
    v.sphere((0.055, -0.52, 0.68), 0.036, '#14161C', sym=True)
    v.tube([(-0.22, -0.40, 0.48), (0.22, -0.40, 0.72)], 0.036, P['col_skull'])
    v.tube([(0.22, -0.40, 0.48), (-0.22, -0.40, 0.72)], 0.036, P['col_skull'])
    # red captain feather plume on left side
    v.tube([(-0.46, 0.02, 0.76), (-0.64, 0.08, 1.14), (-0.50, 0.14, 1.42)], 0.09, P['col_feather'])""",
        "color_variants": [
            {"col_hat": "#22242C", "col_feather": "#D63038", "en_mod": "black velvet with red plume", "th_mod": "สีดำขนนกแดง"},
        ],
    },
    {
        "id": "magic_potion",
        "domain": "fantasy_character",
        "en": "Fantasy RPG glowing health potion bottle with spherical glass flask filled with bright ruby-red elixir, narrow glass neck with rolled lip, brown cork stopper, leather neck wrap, and parchment label.",
        "th": "ขวดยาฟื้นพลังแฟนตาซี ขวดแก้วทรงกลมบรรจุน้ำยาสีแดงทับทิม คอขวดแคบมีขอบ จุกไม้ก๊อกสีน้ำตาล สายหนังพันคอขวด และฉลากกระดาษด้านหน้า",
        "code": """PARAMS = {'col_elixir': '#E02848', 'col_glass': '#CBE6F5', 'col_cork': '#A67242', 'col_leather': '#5E381E'}
def build(v, P):
    # spherical glass flask filled with glowing red potion
    v.sphere((0, 0, 0.58), 0.56, P['col_elixir'])
    v.box((0, 0, 0.04), (0.76, 0.76, 0.10), P['col_glass'], roundness=0.45)
    # glass shoulder rim and narrow neck
    v.box((0, 0, 0.94), (1.20, 1.20, 0.34), P['col_glass'], mode='paint')
    v.cyl((0, 0, 1.22), 0.19, 0.38, P['col_glass'])
    v.torus((0, 0, 1.38), 0.21, 0.055, P['col_glass'])
    # cork stopper and leather tie with golden charm
    v.superfrustum((0, 0, 1.54), (0.30, 0.30, 0.26), P['col_cork'], roundness=0.95, taper=1.18)
    v.torus((0, 0, 1.14), 0.21, 0.048, P['col_leather'])
    v.sphere((0, -0.24, 1.12), 0.065, '#E8B832')
    # parchment front label with red heart icon
    v.box((0, -0.54, 0.54), (0.38, 0.08, 0.30), '#F5E8CE', roundness=0.14)
    v.sphere((0.05, -0.58, 0.58), 0.055, P['col_elixir'], sym=True)
    v.cone((0, -0.58, 0.48), 0.02, 0.09, 0.10, P['col_elixir'])""",
        "color_variants": [
            {"col_elixir": "#E02848", "en_mod": "ruby health potion", "th_mod": "ยาแดงฟื้นพลังชีวิต"},
            {"col_elixir": "#2E7CE8", "en_mod": "sapphire mana potion", "th_mod": "ยาฟ้าฟื้นมานา"},
            {"col_elixir": "#42C458", "en_mod": "emerald stamina elixir", "th_mod": "ยาเขียวฟื้นพลังกาย"},
        ],
    },
    {
        "id": "cute_ghost",
        "domain": "fantasy_character",
        "en": "Cute friendly white sheet ghost floating slightly on wavy scalloped bottom folds, with big glossy dark eyes, happy oval mouth, rosy pink cheeks, and tiny outstretched arms.",
        "th": "ผีน้อยสีขาวสุดน่ารัก ชายผ้าหยักโค้งรอบล่าง ตาโตสีดำมีประกาย ปากยิ้มน่ารัก แก้มสีชมพู และแขนจิ๋วกางออกสองข้าง",
        "code": """PARAMS = {'col_ghost': '#F4F6FA', 'col_shade': '#DCE4F0', 'col_cheek': '#F294AC'}
def build(v, P):
    # domed ghost head and flowing draped body
    v.sphere((0, 0, 1.06), 0.46, P['col_ghost'])
    v.superfrustum((0, 0, 0.60), (0.94, 0.90, 0.92), P['col_ghost'], roundness=0.95, taper=0.94)
    # wavy scalloped bottom hem lobes around base
    for i in range(6):
        ang = i * 1.0472
        v.sphere((0.40 * math.cos(ang), 0.40 * math.sin(ang), 0.16), 0.18, P['col_shade'])
    # friendly outstretched stubby arms
    v.ellipsoid((0.54, -0.10, 0.78), (0.20, 0.12, 0.12), P['col_ghost'], rot=(0, -24, 14), sym=True)
    # glossy dark eyes, catchlights, rosy cheeks, and happy mouth
    v.ellipsoid((0.18, -0.44, 1.08), (0.075, 0.05, 0.10), '#161822', sym=True)
    v.sphere((0.16, -0.48, 1.12), 0.025, '#FFFFFF', sym=True)
    v.ellipsoid((0.28, -0.40, 0.96), (0.08, 0.04, 0.05), P['col_cheek'], sym=True)
    v.ellipsoid((0, -0.46, 0.92), (0.08, 0.05, 0.10), '#2A2230')""",
        "color_variants": [
            {"col_ghost": "#F4F6FA", "en_mod": "classic snow white", "th_mod": "สีขาวคลาสสิก"},
            {"col_ghost": "#C8F0E8", "col_shade": "#9AD8CC", "en_mod": "glowing mint spirit", "th_mod": "สีเขียวมิ้นต์เรืองแสง"},
        ],
    },
    # ==================== VEHICLES & INSTRUMENTS (+7) ====================
    {
        "id": "propeller_helicopter",
        "domain": "instrument_vehicle",
        "en": "Stylized rescue helicopter with bright yellow rounded fuselage, tinted blue cockpit windshield, twin black landing skids, long rear tail boom with red stabilizer and tail rotor, and wide spinning main rotor blades on top.",
        "th": "เฮลิคอปเตอร์กู้ภัยสีเหลืองสด ลำตัวโค้งมน กระจกห้องนักบินสีฟ้า ขาตั้งสกีสีดำสองข้าง หางยาวพร้อมใบพัดท้ายสีแดง และใบพัดหลักขนาดใหญ่ด้านบน",
        "code": """PARAMS = {'col_hull': '#EAB424', 'col_stripe': '#D63232', 'col_glass': '#3878B8', 'col_dark': '#242830'}
def build(v, P):
    # lower landing skids and vertical support struts
    v.cyl((0.36, -0.14, 0.06), 0.048, 1.06, P['col_dark'], rot=(90, 0, 0), sym=True)
    v.cyl((0.28, -0.34, 0.22), 0.038, 0.30, P['col_dark'], rot=(0, -18, 0), sym=True)
    v.cyl((0.28, 0.12, 0.22), 0.038, 0.30, P['col_dark'], rot=(0, -18, 0), sym=True)
    # main rounded helicopter fuselage cabin and blue windshield
    v.ellipsoid((0, -0.14, 0.56), (0.38, 0.58, 0.34), P['col_hull'])
    v.ellipsoid((0, -0.44, 0.62), (0.32, 0.30, 0.24), P['col_glass'])
    v.box((0, -0.14, 0.44), (0.78, 0.90, 0.10), P['col_stripe'], mode='paint')
    # rear tail boom, vertical fin, and side tail rotor
    v.superfrustum((0, 0.62, 0.64), (0.22, 0.22, 0.72), P['col_hull'], roundness=0.90, taper=0.45, rot=(90, 0, 0))
    v.box((0, 0.94, 0.78), (0.07, 0.24, 0.38), P['col_stripe'], roundness=0.22, rot=(-16, 0, 0))
    v.cyl((0.10, 0.94, 0.80), 0.16, 0.04, P['col_dark'], rot=(0, 90, 0))
    # top engine housing, rotor mast, and crossed main rotor blades
    v.box((0, -0.06, 0.92), (0.26, 0.42, 0.16), P['col_stripe'], roundness=0.35)
    v.cyl((0, -0.10, 1.08), 0.055, 0.20, P['col_dark'])
    v.box((0, -0.10, 1.18), (1.66, 0.12, 0.045), P['col_dark'], roundness=0.18)
    v.box((0, -0.10, 1.18), (0.12, 1.66, 0.045), P['col_dark'], roundness=0.18)""",
        "color_variants": [
            {"col_hull": "#EAB424", "col_stripe": "#D63232", "en_mod": "rescue yellow and red", "th_mod": "เหลืองแดงกู้ภัย"},
            {"col_hull": "#3E6B48", "col_stripe": "#2B362E", "en_mod": "olive utility green", "th_mod": "สีเขียวทหาร"},
        ],
    },
    {
        "id": "sailboat",
        "domain": "instrument_vehicle",
        "en": "Stylized classic wooden sailboat with sleek white-and-navy hull, warm teak deck, tall wooden mast, billowing cream mainsail and red-striped jib sail, and a small red pennant flag at the masthead.",
        "th": "เรือใบคลาสสิก ตัวเรือสีขาวคาดน้ำเงิน ดาดฟ้าไม้สัก เสาไม้สูง ใบเรือหลักสีครีมและใบหน้าลายแดง พร้อมธงสามเหลี่ยมสีแดงบนยอดเสา",
        "code": """PARAMS = {'col_hull': '#F4F6FA', 'col_navy': '#244A84', 'col_wood': '#A86E3E', 'col_sail': '#FFF8EB', 'col_red': '#D63232'}
def build(v, P):
    # sleek boat hull resting flat on waterline + teak deck
    v.superfrustum((0, 0.04, 0.22), (0.64, 1.48, 0.34), P['col_hull'], roundness=0.65, taper=1.18)
    v.box((0, 0.04, 0.12), (0.72, 1.56, 0.16), P['col_navy'], mode='paint')
    v.ellipsoid((0, -0.68, 0.26), (0.24, 0.26, 0.16), P['col_hull'])
    v.box((0, 0.06, 0.40), (0.56, 1.26, 0.08), P['col_wood'], roundness=0.35)
    v.box((0, 0.18, 0.50), (0.38, 0.44, 0.18), P['col_hull'], roundness=0.22)
    # tall wooden mast and horizontal boom
    v.cyl((0, -0.06, 1.12), 0.045, 1.42, P['col_wood'])
    v.cyl((0, 0.28, 0.62), 0.036, 0.68, P['col_wood'], rot=(90, 0, 0))
    # billowing cream mainsail + red stripe and front jib sail (connected via forestay)
    v.superfrustum((0.06, 0.24, 1.14), (0.12, 0.62, 1.00), P['col_sail'], roundness=0.30, taper=0.14, bend=0.16)
    v.box((0.06, 0.24, 0.94), (0.24, 0.54, 0.12), P['col_red'], mode='paint')
    v.superfrustum((-0.02, -0.26, 0.98), (0.12, 0.48, 0.86), P['col_sail'], roundness=0.30, taper=0.14, bend=-0.10)
    v.tube([(0, -0.06, 1.56), (0, -0.64, 0.36)], 0.030, P['col_wood'])
    # red pennant flag at masthead
    v.box((0, 0.06, 1.80), (0.05, 0.24, 0.10), P['col_red'], roundness=0.15)""",
        "color_variants": [
            {"col_navy": "#244A84", "col_red": "#D63232", "en_mod": "nautical white, navy, and red", "th_mod": "ขาวน้ำเงินแดง"},
        ],
    },
    {
        "id": "classic_bicycle",
        "domain": "instrument_vehicle",
        "en": "Stylized vintage red city bicycle with twin rubber wheels and silver hubs, tubular diamond metal frame, brown leather saddle, curved chrome handlebars with grips, pedal crank, and front wicker basket.",
        "th": "จักรยานวินเทจสีแดง ล้อยางสองล้อดุมสีเงิน โครงท่อเหล็กทรงเพชร เบาะหนังสีน้ำตาล แฮนด์โค้งสีเงิน บันไดปั่น และตะกร้าหวายด้านหน้า",
        "code": """PARAMS = {'col_frame': '#C83232', 'col_tire': '#20222A', 'col_chrome': '#D4DCE4', 'col_leather': '#7A4824'}
def build(v, P):
    # front and rear rubber wheels with silver hubs
    for yw in (-0.54, 0.54):
        v.torus((0, yw, 0.34), 0.28, 0.068, P['col_tire'], rot=(0, 90, 0))
        v.cyl((0, yw, 0.34), 0.08, 0.14, P['col_chrome'], rot=(0, 90, 0))
        v.box((0, yw, 0.34), (0.04, 0.52, 0.04), P['col_chrome'])
        v.box((0, yw, 0.34), (0.04, 0.04, 0.52), P['col_chrome'])
    # tubular diamond bicycle frame and front fork
    v.tube([(0, 0.54, 0.34), (0, 0.04, 0.34), (0, -0.34, 0.78), (0, 0.14, 0.78), (0, 0.54, 0.34)], 0.045, P['col_frame'])
    v.tube([(0, 0.04, 0.34), (0, 0.16, 0.88)], 0.045, P['col_frame'])
    v.tube([(0, -0.54, 0.34), (0, -0.34, 0.96)], 0.045, P['col_frame'])
    # leather saddle and handlebars with grips
    v.box((0, 0.18, 0.94), (0.20, 0.30, 0.09), P['col_leather'], roundness=0.40)
    v.tube([(0, -0.34, 0.96), (0.28, -0.26, 0.98)], 0.038, P['col_chrome'], sym=True)
    v.cyl((0.28, -0.26, 0.98), 0.048, 0.12, P['col_leather'], rot=(0, 90, 0), sym=True)
    # front wicker basket and pedal hub
    v.box((0, -0.52, 0.84), (0.34, 0.26, 0.24), '#C49254', roundness=0.16)
    v.cyl((0, 0.04, 0.34), 0.11, 0.14, P['col_chrome'], rot=(0, 90, 0))""",
        "color_variants": [
            {"col_frame": "#C83232", "en_mod": "cherry red city bike", "th_mod": "จักรยานสีแดงเชอร์รี"},
            {"col_frame": "#4AA898", "en_mod": "mint pastel cruiser", "th_mod": "จักรยานสีเขียวมิ้นต์"},
        ],
    },
    {
        "id": "school_bus",
        "domain": "instrument_vehicle",
        "en": "Classic yellow American school bus with long rectangular body, black safety stripe, row of dark side windows, stubby front engine hood with chrome grille and headlights, roof flashers, and four black tires.",
        "th": "รถบัสโรงเรียนสีเหลืองคลาสสิก ตัวถังยาวคาดแถบดำ กระจกหน้าต่างเรียงด้านข้าง ฝากระโปรงหน้าพร้อมกระจังสีเงินและไฟหน้า และล้อยางสี่ล้อ",
        "code": """PARAMS = {'col_bus': '#F0B824', 'col_stripe': '#1E2028', 'col_glass': '#2E4058', 'col_chrome': '#D4DCE4'}
def build(v, P):
    # main long yellow bus body and front engine hood
    v.box((0, 0.14, 0.56), (0.76, 1.32, 0.68), P['col_bus'], roundness=0.16)
    v.box((0, -0.66, 0.40), (0.64, 0.36, 0.36), P['col_bus'], roundness=0.18)
    # black safety stripes and dark cabin windows
    v.box((0, 0.14, 0.44), (0.80, 1.34, 0.08), P['col_stripe'], mode='paint')
    v.box((0, -0.50, 0.68), (0.64, 0.10, 0.28), P['col_glass'], roundness=0.12)
    v.box((0, 0.18, 0.68), (0.80, 1.12, 0.24), P['col_glass'], mode='paint')
    # chrome front grille, headlights, and roof warning lights
    v.box((0, -0.84, 0.36), (0.38, 0.06, 0.20), P['col_chrome'], roundness=0.10)
    v.sphere((0.24, -0.84, 0.36), 0.065, '#FFF288', sym=True)
    v.box((0, -0.86, 0.22), (0.70, 0.08, 0.08), P['col_stripe'], roundness=0.10)
    v.sphere((0.22, -0.48, 0.90), 0.055, '#E83030', sym=True)
    # four sturdy black wheels with silver hubs
    for yw in (-0.48, 0.46):
        v.cyl((0.39, yw, 0.20), 0.19, 0.12, P['col_stripe'], rot=(0, 90, 0), sym=True)
        v.cyl((0.41, yw, 0.20), 0.09, 0.12, P['col_chrome'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_bus": "#F0B824", "en_mod": "classic school bus yellow", "th_mod": "รถบัสโรงเรียนสีเหลือง"},
            {"col_bus": "#D63038", "en_mod": "London crimson bus", "th_mod": "รถเมล์ลอนดอนสีแดง"},
        ],
    },
    {
        "id": "brass_saxophone",
        "domain": "instrument_vehicle",
        "en": "Polished golden brass alto saxophone with J-curved main body tube, wide upward-flared bell with gold rim, dark mouthpiece on curved neck crook, pearl tone keys along the shaft, and compact display stand.",
        "th": "แซกโซโฟนทองเหลืองสีทองเงา ท่อโค้งรูปตัว J ปากลำโพงบานกว้างหันขึ้น ปากเป่าสีดำบนคอโค้ง ปุ่มกดมุกสีขาวตามลำท่อ และขาตั้งโชว์",
        "code": """PARAMS = {'col_brass': '#E6B638', 'col_dark': '#22242C', 'col_pearl': '#F7F4EC', 'col_stand': '#3A3E48'}
def build(v, P):
    # display base stand supporting bottom bow
    v.cyl((0, 0, 0.06), 0.32, 0.10, P['col_stand'])
    v.cyl((0, 0.06, 0.20), 0.06, 0.24, P['col_stand'])
    # J-shaped golden brass saxophone body + curved neck crook
    v.tube([(0, 0.22, 1.38), (0, 0.18, 0.42), (0, 0.0, 0.24), (0, -0.22, 0.36), (0, -0.28, 0.72)], 0.095, P['col_brass'])
    v.tube([(0, 0.22, 1.38), (0, 0.14, 1.56), (0, -0.08, 1.62)], 0.055, P['col_brass'])
    # black mouthpiece on top crook
    v.cone((0, -0.08, 1.62), 0.052, 0.025, 0.20, P['col_dark'], rot=(84, 0, 0))
    # wide upward-flared golden bell with dark interior
    v.superfrustum((0, -0.32, 0.90), (0.22, 0.22, 0.42), P['col_brass'], roundness=0.98, taper=2.10, rot=(-10, 0, 0))
    v.cyl((0, -0.36, 1.09), 0.18, 0.06, '#7A5416', rot=(-10, 0, 0))
    # pearl key buttons along the main brass shaft
    for kz in (0.58, 0.76, 0.94, 1.12):
        v.sphere((0.10, 0.16, kz), 0.048, P['col_pearl'])""",
        "color_variants": [
            {"col_brass": "#E6B638", "en_mod": "polished gold brass", "th_mod": "ทองเหลืองสีทอง"},
        ],
    },
    {
        "id": "snare_drum",
        "domain": "instrument_vehicle",
        "en": "Stylized red marching snare drum with gleaming silver chrome rims and tension lugs, crisp cream drumhead, three-legged metal stand, and a pair of wooden drumsticks resting across the top.",
        "th": "กลองสแนร์สีแดงสด ขอบเหล็กสีเงินพร้อมตัวปรับสาย หนังกลองสีครีม ขาตั้งโลหะสามขา และไม้ตีกลองสองอันวางพาดด้านบน",
        "code": """PARAMS = {'col_shell': '#C93030', 'col_chrome': '#D4DCE4', 'col_head': '#F5EFE2', 'col_wood': '#D6A464'}
def build(v, P):
    # tripod metal drum stand
    v.cyl((0, 0, 0.56), 0.055, 0.72, P['col_chrome'])
    for i in range(3):
        ang = i * 2.0944
        v.tube([(0, 0, 0.34), (0.42 * math.cos(ang), 0.42 * math.sin(ang), 0.04)], 0.042, '#2B2E36')
    # cylindrical red snare drum shell + chrome top/bottom hoops
    v.cyl((0, 0, 1.04), 0.54, 0.40, P['col_shell'])
    v.torus((0, 0, 1.24), 0.55, 0.048, P['col_chrome'])
    v.torus((0, 0, 0.84), 0.55, 0.048, P['col_chrome'])
    v.cyl((0, 0, 1.24), 0.52, 0.05, P['col_head'])
    # silver vertical tension lugs around drum shell
    for i in range(6):
        ang = i * 1.0472
        v.cyl((0.55 * math.cos(ang), 0.55 * math.sin(ang), 1.04), 0.032, 0.38, P['col_chrome'])
    # crossed wooden drumsticks resting on top drumhead
    v.tube([(-0.46, -0.32, 1.30), (0.36, 0.24, 1.30)], 0.028, P['col_wood'])
    v.tube([(0.46, -0.32, 1.34), (-0.36, 0.24, 1.34)], 0.028, P['col_wood'])""",
        "color_variants": [
            {"col_shell": "#C93030", "en_mod": "crimson red and chrome", "th_mod": "สีแดงสดขอบเงิน"},
            {"col_shell": "#2C5CA8", "en_mod": "cobalt blue and chrome", "th_mod": "สีน้ำเงินขอบเงิน"},
        ],
    },
    {
        "id": "wooden_ukulele",
        "domain": "instrument_vehicle",
        "en": "Warm honey-wood soprano ukulele with figure-8 acoustic body, dark circular sound hole with cream rosette ring, wooden bridge, slim fretboard neck with white fret markers, and four side tuning pegs.",
        "th": "อูคูเลเล่ไม้สีน้ำผึ้ง บอดี้เลข 8 ช่องเสียงกลมสีดำขอบครีม สะพานสาย คอฟิงเกอร์บอร์ดสีเข้ม และหัวลูกบิดสี่ข้าง",
        "code": """PARAMS = {'col_wood': '#C88442', 'col_dark': '#3B2618', 'col_trim': '#F4E8D0'}
def build(v, P):
    # figure-8 acoustic ukulele body
    v.ellipsoid((0, 0, 0.36), (0.40, 0.16, 0.34), P['col_wood'])
    v.ellipsoid((0, 0, 0.78), (0.30, 0.16, 0.26), P['col_wood'])
    v.box((0, 0, 0.58), (0.44, 0.30, 0.22), P['col_wood'], roundness=0.40)
    # circular sound hole with cream rosette and bridge
    v.torus((0, -0.15, 0.64), 0.13, 0.028, P['col_trim'], rot=(90, 0, 0))
    v.cyl((0, -0.14, 0.64), 0.11, 0.08, '#1A1410', rot=(90, 0, 0))
    v.box((0, -0.16, 0.36), (0.24, 0.06, 0.07), P['col_dark'], roundness=0.12)
    # slim neck, dark fretboard, and pegbox headstock
    v.box((0, 0.02, 1.24), (0.12, 0.09, 0.64), P['col_wood'], roundness=0.25)
    v.box((0, -0.06, 1.18), (0.11, 0.05, 0.74), P['col_dark'], roundness=0.12)
    v.box((0, 0.02, 1.66), (0.18, 0.08, 0.26), P['col_wood'], roundness=0.22)
    for zt in (1.60, 1.72):
        v.cyl((0.12, 0.02, zt), 0.028, 0.14, P['col_trim'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_wood": "#C88442", "en_mod": "warm honey mahogany", "th_mod": "สีไม้น้ำผึ้ง"},
        ],
    },
    # ==================== COLLECTIBLES, FURNITURE & EVERYDAY (+6) ====================
    {
        "id": "arcade_cabinet",
        "domain": "collectible_toy",
        "en": "Retro 1980s upright video game arcade cabinet with royal blue side panels, glowing marquee header, recessed CRT monitor screen showing pixel colors, slanted control deck with red joystick and buttons, and coin slot.",
        "th": "ตู้เกมอาเขตเรโทรยุค 80 ตัวตู้สีน้ำเงิน ป้ายไฟด้านบน จอเกมสีเข้มแสดงภาพพิกเซล แผงควบคุมพร้อมจอยสติ๊กสีแดงปุ่มกด และช่องหยอดเหรียญ",
        "code": """PARAMS = {'col_cab': '#2A54A8', 'col_trim': '#E8B828', 'col_screen': '#182438', 'col_red': '#E03232'}
def build(v, P):
    # main upright arcade cabinet lower base and tall back housing
    v.box((0, 0.08, 0.42), (0.76, 0.72, 0.80), P['col_cab'], roundness=0.10)
    v.box((0, 0.20, 1.22), (0.76, 0.48, 0.88), P['col_cab'], roundness=0.10)
    # angled monitor bezel and glowing pixel CRT screen
    v.box((0, -0.02, 1.18), (0.64, 0.16, 0.48), '#1A1C22', roundness=0.12, rot=(-14, 0, 0))
    v.box((0, -0.08, 1.18), (0.54, 0.08, 0.38), P['col_screen'], roundness=0.10, rot=(-14, 0, 0))
    v.box((-0.10, -0.12, 1.22), (0.14, 0.04, 0.12), '#48E068', rot=(-14, 0, 0))
    v.box((0.12, -0.12, 1.14), (0.12, 0.04, 0.10), '#F5D038', rot=(-14, 0, 0))
    # top illuminated marquee canopy
    v.box((0, -0.04, 1.62), (0.78, 0.56, 0.24), P['col_cab'], roundness=0.12)
    v.box((0, -0.32, 1.62), (0.68, 0.06, 0.18), P['col_trim'], roundness=0.08)
    # control deck with red joystick and colorful buttons
    v.box((0, -0.24, 0.84), (0.76, 0.40, 0.12), '#242832', roundness=0.12)
    v.cyl((-0.18, -0.28, 0.94), 0.024, 0.12, '#D4DCE4')
    v.sphere((-0.18, -0.28, 1.02), 0.058, P['col_red'])
    for bx, col in [(0.08, P['col_red']), (0.19, P['col_trim']), (0.28, '#38C868')]:
        v.cyl((bx, -0.28, 0.91), 0.042, 0.05, col)
    # front coin door
    v.box((0, -0.28, 0.40), (0.34, 0.06, 0.34), '#20222A', roundness=0.08)
    v.box((0.06, -0.31, 0.44), (0.06, 0.04, 0.08), P['col_red'], sym=True)""",
        "color_variants": [
            {"col_cab": "#2A54A8", "col_trim": "#E8B828", "en_mod": "classic blue and yellow", "th_mod": "สีน้ำเงินเหลืองคลาสสิก"},
            {"col_cab": "#B82838", "col_trim": "#42E0D0", "en_mod": "crimson and neon cyan", "th_mod": "สีแดงนีออนฟ้า"},
        ],
    },
    {
        "id": "spinning_top",
        "domain": "collectible_toy",
        "en": "Colorful painted wooden spinning top toy with conical red-and-yellow striped body, wide turquoise equator band, sturdy pointed metal tip on bottom, and rounded wooden twirling handle on top.",
        "th": "ลูกข่างไม้ของเล่นสีสด ตัวกรวยลายแถบแดงเหลือง คาดกลางสีฟ้าอมเขียว ปลายเหล็กแหลมด้านล่าง และแกนจับหมุนสีไม้ด้านบน",
        "code": """PARAMS = {'col_red': '#D93838', 'col_yellow': '#F2C638', 'col_teal': '#3298A8', 'col_wood': '#C48E54'}
def build(v, P):
    # pointed metal spin tip at ground
    v.cone((0, 0, 0.02), 0.04, 0.16, 0.24, '#B8C2CE')
    # wide tapered spinning top body with vivid color bands
    v.cone((0, 0, 0.24), 0.16, 0.72, 0.56, P['col_red'])
    v.cyl((0, 0, 0.62), 0.58, 0.16, P['col_yellow'], mode='paint')
    v.cyl((0, 0, 0.84), 0.74, 0.16, P['col_teal'])
    v.cone((0, 0, 0.92), 0.72, 0.20, 0.30, P['col_yellow'])
    # top wooden twirling stem handle
    v.cyl((0, 0, 1.36), 0.11, 0.42, P['col_wood'])
    v.sphere((0, 0, 1.58), 0.14, P['col_red'])""",
        "color_variants": [
            {"col_red": "#D93838", "col_teal": "#3298A8", "en_mod": "bright circus colors", "th_mod": "สีสันสดใสสไตล์ของเล่นไม้"},
        ],
    },
    {
        "id": "wooden_bookshelf",
        "domain": "furniture",
        "en": "Cozy tall wooden bookcase filled with colorful upright and leaning hardcover books in red, blue, green, and yellow across three shelves, with a small potted plant on top.",
        "th": "ชั้นวางหนังสือไม้สีน้ำตาลอบอุ่น เต็มไปด้วยหนังสือปกแข็งหลากสี แดง น้ำเงิน เขียว เหลือง เรียงสามชั้น พร้อมกระถางต้นไม้เล็กด้านบน",
        "code": """PARAMS = {'col_wood': '#8C5832', 'col_back': '#6B4224', 'col_b1': '#C83838', 'col_b2': '#3268A8', 'col_b3': '#48964A'}
def build(v, P):
    # bookcase outer frame, back panel, and 3 shelves
    v.box((0, 0.16, 0.78), (1.06, 0.08, 1.52), P['col_back'], roundness=0.08)
    v.box((0.50, 0.0, 0.78), (0.09, 0.42, 1.52), P['col_wood'], roundness=0.10, sym=True)
    for zs in (0.06, 0.54, 1.02, 1.52):
        v.box((0, 0.0, zs), (1.08, 0.44, 0.08), P['col_wood'], roundness=0.10)
    # colorful hardcover books arranged across the 3 shelves
    book_rows = [
        (0.28, [(-0.36, P['col_b1'], 0.34), (-0.22, '#E8B834', 0.36), (-0.08, P['col_b2'], 0.32), (0.10, P['col_b3'], 0.36), (0.28, '#9A48A8', 0.30)]),
        (0.76, [(-0.34, P['col_b2'], 0.34), (-0.18, P['col_b3'], 0.36), (0.0, P['col_b1'], 0.32), (0.22, '#E88032', 0.36), (0.36, P['col_b2'], 0.30)]),
        (1.24, [(-0.32, '#E8B834', 0.32), (-0.16, P['col_b1'], 0.36), (0.04, P['col_b2'], 0.34), (0.24, P['col_b3'], 0.32)]),
    ]
    for bz, items in book_rows:
        for bx, col, bh in items:
            v.box((bx, -0.02, bz), (0.11, 0.30, bh), col, roundness=0.10)
    # small ceramic pot and green plant on top shelf
    v.cyl((0.28, 0.0, 1.66), 0.12, 0.18, '#D46E42')
    v.sphere((0.28, 0.0, 1.80), 0.14, '#4EA448')""",
        "color_variants": [
            {"col_wood": "#8C5832", "en_mod": "warm walnut wood", "th_mod": "ไม้วอลนัท"},
        ],
    },
    {
        "id": "ceramic_teapot",
        "domain": "everyday_prop",
        "en": "Traditional glazed cobalt-blue ceramic teapot with plump rounded belly, curved S-shaped pouring spout on one side, graceful C-shaped handle on the opposite side, golden rim band, and domed lid with round finial knob.",
        "th": "กาน้ำชาเซรามิกสีน้ำเงินเคลือบเงา ตัวกากลมป้อม พวยรินน้ำโค้งด้านข้าง หูจับโค้งอีกฝั่ง ขอบคาดสีทอง และฝาโดมพร้อมจุกจับกลมด้านบน",
        "code": """PARAMS = {'col_pot': '#2E62A4', 'col_gold': '#E6B838', 'col_accent': '#F4F2EC'}
def build(v, P):
    # foot ring and plump rounded ceramic teapot body
    v.cyl((0, 0, 0.08), 0.34, 0.12, P['col_pot'])
    v.ellipsoid((0, 0, 0.56), (0.52, 0.52, 0.46), P['col_pot'])
    v.cyl((0, 0, 0.56), 0.54, 0.10, P['col_gold'], mode='paint')
    # domed lid with gold trim and spherical finial knob
    v.torus((0, 0, 0.98), 0.28, 0.048, P['col_gold'])
    v.ellipsoid((0, 0, 1.04), (0.26, 0.26, 0.12), P['col_pot'])
    v.sphere((0, 0, 1.20), 0.095, P['col_gold'])
    # S-curved pouring spout on +X side
    v.tube([(0.44, 0, 0.44), (0.68, 0, 0.54), (0.82, 0, 0.84), (0.90, 0, 0.94)], 0.085, P['col_pot'])
    v.torus((0.90, 0, 0.94), 0.075, 0.025, P['col_gold'], rot=(0, 35, 0))
    # graceful curved C-handle on -X side
    v.tube([(-0.44, 0, 0.80), (-0.74, 0, 0.82), (-0.78, 0, 0.54), (-0.66, 0, 0.34), (-0.42, 0, 0.36)], 0.068, P['col_pot'])""",
        "color_variants": [
            {"col_pot": "#2E62A4", "en_mod": "cobalt porcelain and gold", "th_mod": "เซรามิกน้ำเงินขลิบทอง"},
            {"col_pot": "#B83E32", "en_mod": "clay red terracotta", "th_mod": "ดินเผาสีแดงอิฐ"},
        ],
    },
    {
        "id": "vintage_radio",
        "domain": "everyday_prop",
        "en": "Retro 1960s tabletop transistor radio with warm walnut wooden cabinet, cream fabric front speaker grille, illuminated tuning frequency dial, two chrome control knobs, arched carrying handle, and angled telescoping antenna.",
        "th": "วิทยุเรโทรยุค 60 ตัวเครื่องไม้สีวอลนัท ตะแกรงลำโพงหน้าสีครีม หน้าปัดคลื่นความถี่ ปุ่มหมุนสีเงินสองปุ่ม หูหิ้วโค้ง และเสาอากาศยืดเอียงด้านบน",
        "code": """PARAMS = {'col_wood': '#8C542C', 'col_grille': '#EFE4CE', 'col_chrome': '#D4DCE4', 'col_dial': '#243040'}
def build(v, P):
    # main rectangular wooden radio cabinet and rubber feet
    v.cyl((0.46, 0.0, 0.05), 0.08, 0.08, '#22242A', sym=True)
    v.box((0, 0.04, 0.48), (1.32, 0.52, 0.80), P['col_wood'], roundness=0.16)
    # cream front speaker grille with horizontal slats
    v.box((-0.24, -0.22, 0.44), (0.68, 0.08, 0.54), P['col_grille'], roundness=0.12)
    for zs in (0.30, 0.44, 0.58):
        v.box((-0.24, -0.26, zs), (0.60, 0.04, 0.04), '#A89474')
    # right-side frequency tuning window and twin chrome control knobs
    v.box((0.36, -0.22, 0.62), (0.38, 0.08, 0.24), P['col_dial'], roundness=0.10)
    v.box((0.34, -0.26, 0.62), (0.04, 0.04, 0.18), '#E84232')
    v.cyl((0.28, -0.26, 0.30), 0.09, 0.10, P['col_chrome'], rot=(90, 0, 0))
    v.cyl((0.48, -0.26, 0.30), 0.09, 0.10, P['col_chrome'], rot=(90, 0, 0))
    # top carrying handle and angled telescoping chrome antenna
    v.tube([(-0.46, 0.04, 0.88), (-0.46, 0.04, 1.10), (0.46, 0.04, 1.10), (0.46, 0.04, 0.88)], 0.045, P['col_chrome'])
    v.tube([(0.54, 0.16, 0.88), (0.82, 0.22, 1.62)], 0.026, P['col_chrome'])
    v.sphere((0.82, 0.22, 1.64), 0.045, P['col_chrome'])""",
        "color_variants": [
            {"col_wood": "#8C542C", "en_mod": "classic walnut wood", "th_mod": "ไม้วอลนัทคลาสสิก"},
            {"col_wood": "#4494A4", "en_mod": "retro pastel teal", "th_mod": "สีฟ้าอมเขียววินเทจ"},
        ],
    },
    {
        "id": "umbrella_open",
        "domain": "everyday_prop",
        "en": "Stylized open striped beach umbrella with bright red-and-white domed octagonal canopy, wooden center shaft, curved brown J-shaped handle at the bottom, and pointed tip ferrule on top.",
        "th": "ร่มกางลายสลับขาวแดง ทรงโดมแปดเหลี่ยม แกนกลางไม้สีน้ำตาล ด้ามจับโค้งรูปตัว J ด้านล่าง และจุกแหลมด้านบน",
        "code": """PARAMS = {'col_red': '#D63038', 'col_white': '#F6F7FA', 'col_wood': '#7A4A26'}
def build(v, P):
    # domed striped umbrella canopy (red base + alternating white wedges)
    v.ellipsoid((0, 0, 1.12), (0.82, 0.82, 0.44), P['col_red'])
    v.box((0, 0, 0.82), (1.80, 1.80, 0.56), P['col_red'], mode='cut')
    v.box((0, 0, 1.34), (0.36, 1.72, 0.50), P['col_white'], mode='paint')
    v.box((0, 0, 1.34), (1.72, 0.36, 0.50), P['col_white'], mode='paint')
    # curved J-handle base resting solidly on ground + tall shaft (added after canopy cut!)
    v.tube([(0.16, 0, 0.20), (0.14, 0, 0.08), (0.04, 0, 0.05), (0.0, 0, 0.14), (0.0, 0, 1.46)], 0.050, P['col_wood'])
    # top wooden finial tip
    v.cone((0, 0, 1.54), 0.06, 0.015, 0.20, P['col_wood'])""",
        "color_variants": [
            {"col_red": "#D63038", "en_mod": "red and white stripes", "th_mod": "ลายสลับขาวแดง"},
            {"col_red": "#2E72C4", "en_mod": "blue and white beach stripes", "th_mod": "ลายสลับขาวน้ำเงิน"},
        ],
    },
    # ==================== FOOD & ARCHITECTURE (+6) ====================
    {
        "id": "cheeseburger",
        "domain": "food_everyday",
        "en": "Delicious stylized gourmet cheeseburger stacked high with toasted golden bottom bun, thick grilled brown beef patty, melted yellow cheddar cheese square, crisp green lettuce leaf, juicy red tomato slice, and domed sesame-seed top bun.",
        "th": "ชีสเบอร์เกอร์กูร์เมต์น่ากิน ขนมปังล่างสีทอง เนื้อบดย่างสีน้ำตาลหนา ชีสแผ่นสีเหลืองละลาย ผักกาดแก้วสีเขียว มะเขือเทศสีแดง และขนมปังโดมโรยงาขาว",
        "code": """PARAMS = {'col_bun': '#DCA04C', 'col_patty': '#5C321E', 'col_cheese': '#F5C428', 'col_lettuce': '#54B046', 'col_tomato': '#DC3430'}
def build(v, P):
    # domed golden top bun shaped first so cut never detaches lower layers
    v.ellipsoid((0, 0, 0.78), (0.70, 0.70, 0.38), P['col_bun'])
    v.box((0, 0, 0.54), (1.50, 1.50, 0.34), P['col_bun'], mode='cut')
    # stacked burger layers overlapping cleanly from bottom bun -> top bun
    v.cyl((0, 0, 0.14), 0.68, 0.26, P['col_bun'])
    v.cyl((0, 0, 0.36), 0.72, 0.24, P['col_patty'])
    v.box((0, 0, 0.50), (1.14, 1.14, 0.11), P['col_cheese'], roundness=0.14, rot=(0, 0, 22))
    v.cyl((0, 0, 0.60), 0.75, 0.12, P['col_lettuce'])
    v.cyl((0, 0, 0.70), 0.66, 0.12, P['col_tomato'])
    for sx, sy, sz in [(0.0, -0.28, 1.10), (0.28, -0.14, 1.06), (-0.28, -0.14, 1.06), (0.18, 0.22, 1.08), (-0.18, 0.22, 1.08), (0.0, 0.0, 1.14)]:
        v.ellipsoid((sx, sy, sz), (0.045, 0.065, 0.032), '#FFF5D8')""",
        "color_variants": [
            {"col_bun": "#DCA04C", "en_mod": "classic golden sesame cheeseburger", "th_mod": "ชีสเบอร์เกอร์คลาสสิก"},
        ],
    },
    {
        "id": "ice_cream_cone",
        "domain": "food_everyday",
        "en": "Stylized double-scoop ice cream cone standing upright on a flat waffle base, featuring a crispy tan waffle cone, creamy pink strawberry scoop, mint-chocolate upper scoop, chocolate drizzle, and glossy red cherry on top.",
        "th": "ไอศกรีมโคนสองลูกตั้งตรง โคนวาฟเฟิลสีน้ำตาลกรอบ ไอศกรีมสตรอว์เบอร์รีสีชมพูและรสมิ้นต์สีเขียวอ่อน ราดช็อกโกแลต และเชอร์รีสีแดงด้านบน",
        "code": """PARAMS = {'col_cone': '#D29650', 'col_scoop1': '#F28CA8', 'col_scoop2': '#8CE0B8', 'col_cherry': '#D92434'}
def build(v, P):
    # crisp waffle cone with sturdy flat cup tip
    v.cone((0, 0, 0.02), 0.14, 0.44, 0.88, P['col_cone'])
    v.torus((0, 0, 0.88), 0.42, 0.06, '#BA7C3C')
    # lower strawberry scoop with ruffled collar
    v.sphere((0, 0, 1.08), 0.42, P['col_scoop1'])
    for i in range(6):
        ang = i * 1.0472
        v.sphere((0.36 * math.cos(ang), 0.36 * math.sin(ang), 0.94), 0.12, P['col_scoop1'])
    # upper mint scoop + chocolate chips + bright red cherry
    v.sphere((0, 0, 1.48), 0.34, P['col_scoop2'])
    for cx, cy, cz in [(0.16, -0.26, 1.48), (-0.20, -0.22, 1.54), (0.22, 0.18, 1.46), (-0.14, 0.24, 1.52)]:
        v.sphere((cx, cy, cz), 0.045, '#4A2818')
    v.sphere((0, 0, 1.82), 0.11, P['col_cherry'])
    v.tube([(0, 0, 1.86), (0.07, 0, 1.98)], 0.032, '#5C3820')""",
        "color_variants": [
            {"col_scoop1": "#F28CA8", "col_scoop2": "#8CE0B8", "en_mod": "strawberry and mint", "th_mod": "สตรอว์เบอร์รีและมิ้นต์"},
            {"col_scoop1": "#FFF2DC", "col_scoop2": "#6B3C22", "en_mod": "vanilla and chocolate", "th_mod": "วานิลลาและช็อกโกแลต"},
        ],
    },
    {
        "id": "sushi_nigiri",
        "domain": "food_everyday",
        "en": "Japanese salmon nigiri sushi served on a traditional raised wooden geta board, featuring a plump oval white rice cushion, vibrant orange-striped salmon fillet draped over top, dark green nori seaweed wrap band, and a dollop of green wasabi.",
        "th": "ซูชิหน้าแซลมอนเสิร์ฟบนเขียงไม้เกี๊ยะญี่ปุ่น ข้าวปั้นสีขาวทรงรี เนื้อปลาแซลมอนสีส้มลายขาววางด้านบน คาดสาหร่ายโนริสีดำเขียว พร้อมวาซาบิสีเขียว",
        "code": """PARAMS = {'col_wood': '#C4945A', 'col_rice': '#F7F6F2', 'col_salmon': '#F06E38', 'col_nori': '#1E2A20'}
def build(v, P):
    # traditional raised wooden sushi geta board
    v.box((0.46, 0, 0.10), (0.14, 0.72, 0.18), '#9E703E', roundness=0.10, sym=True)
    v.box((0, 0, 0.24), (1.36, 0.78, 0.12), P['col_wood'], roundness=0.10)
    # plump white sushi rice cushion
    v.ellipsoid((-0.06, 0, 0.46), (0.48, 0.28, 0.20), P['col_rice'])
    # vibrant orange salmon fillet draped cleanly over rice + white fat stripes
    v.ellipsoid((-0.06, 0, 0.62), (0.58, 0.31, 0.14), P['col_salmon'])
    for sx in (-0.34, -0.18, 0.16, 0.32):
        v.box((sx, 0, 0.68), (0.045, 0.64, 0.18), '#F8C4A4', rot=(0, 0, 22), mode='paint')
    # crisp black nori seaweed belt wrapping center
    v.box((-0.06, 0, 0.54), (0.18, 0.64, 0.44), P['col_nori'], roundness=0.12)
    # bright green wasabi mound + pink pickled ginger on side of board
    v.cone((0.50, -0.16, 0.30), 0.12, 0.02, 0.18, '#7CC448')
    v.ellipsoid((0.48, 0.18, 0.36), (0.14, 0.12, 0.08), '#F4B4B8')""",
        "color_variants": [
            {"col_salmon": "#F06E38", "en_mod": "orange salmon nigiri", "th_mod": "ซูชิหน้าแซลมอน"},
            {"col_salmon": "#C82834", "en_mod": "crimson tuna maguro nigiri", "th_mod": "ซูชิหน้าทูน่ามากุโระ"},
        ],
    },
    {
        "id": "windmill_tower",
        "domain": "architecture",
        "en": "Charming Dutch countryside windmill with tapered cream stone tower, conical red tiled roof, arched wooden front door, cozy small window, and four large spinning brown wooden lattice sails mounted on the front hub.",
        "th": "กังหันลมสไตล์ดัตช์ หอคอยหินสีครีมทรงเรียว หลังคากรวยกระเบื้องสีแดง ประตูไม้โค้งด้านหน้า หน้าต่างจิ๋ว และใบพัดไม้สี่แฉกขนาดใหญ่ด้านหน้า",
        "code": """PARAMS = {'col_wall': '#EFE4D0', 'col_roof': '#C43830', 'col_wood': '#6E4222', 'col_sail': '#E6D6B4'}
def build(v, P):
    # stone base plinth and tapered windmill tower
    v.cyl((0, 0.08, 0.08), 0.52, 0.14, '#7E848E')
    v.superfrustum((0, 0.08, 0.72), (0.94, 0.94, 1.18), P['col_wall'], roundness=0.96, taper=0.66)
    # conical red tiled roof cap
    v.cone((0, 0.08, 1.28), 0.42, 0.03, 0.50, P['col_roof'])
    # arched wooden front door and upper window
    v.box((0, -0.34, 0.32), (0.24, 0.14, 0.38), P['col_wood'], roundness=0.22)
    v.box((0, -0.28, 0.86), (0.18, 0.12, 0.20), '#4A82B4', roundness=0.12)
    # front rotor axle hub and 4 large cross-arm lattice sails (tilted 45 deg X)
    v.cyl((0, -0.30, 1.28), 0.10, 0.28, P['col_wood'], rot=(90, 0, 0))
    for ang in (35, 125, 215, 305):
        rad = math.radians(ang)
        sx, sz = 0.42 * math.cos(rad), 1.28 + 0.42 * math.sin(rad)
        v.box((sx, -0.42, sz), (0.76, 0.05, 0.07), P['col_wood'], rot=(0, -ang, 0))
        v.box((sx, -0.44, sz), (0.64, 0.04, 0.22), P['col_sail'], rot=(0, -ang, 0))""",
        "color_variants": [
            {"col_roof": "#C43830", "en_mod": "cream plaster and red roof", "th_mod": "หอคอยสีครีมหลังคาแดง"},
            {"col_roof": "#3A5A8C", "en_mod": "white wall and slate blue roof", "th_mod": "ผนังขาวหลังคาน้ำเงิน"},
        ],
    },
    {
        "id": "red_barn",
        "domain": "architecture",
        "en": "Classic American countryside red wooden barn with two-slope dark gray gambrel roof, crisp white trim, large white X-braced double barn doors, upper hayloft window, and a round stone silo attached on the side.",
        "th": "โรงนาไม้สีแดงสไตล์ฟาร์มอเมริกัน หลังคาทรงจั่วสองชั้นสีเทาเข้ม ขอบสีขาว ประตูโรงนาคู่คาดกากบาทสีขาว หน้าต่างห้องเก็บฟาง และไซโลหินทรงกระบอกข้างโรงนา",
        "code": """PARAMS = {'col_red': '#B82C28', 'col_roof': '#363C46', 'col_white': '#F4F5F8', 'col_silo': '#B8B4AC'}
def build(v, P):
    # main rectangular red barn structure
    v.box((-0.14, 0, 0.46), (1.02, 0.96, 0.88), P['col_red'], roundness=0.08)
    # two-tier gambrel barn roof
    v.superfrustum((-0.14, 0, 1.04), (1.14, 1.04, 0.34), P['col_roof'], roundness=0.10, taper=0.66)
    v.superfrustum((-0.14, 0, 1.30), (0.76, 1.04, 0.24), P['col_roof'], roundness=0.10, taper=0.15)
    # front white X-braced barn door + upper hayloft frame
    v.box((-0.14, -0.49, 0.34), (0.48, 0.06, 0.56), P['col_white'], roundness=0.08)
    v.box((-0.14, -0.50, 0.34), (0.38, 0.06, 0.46), P['col_red'], roundness=0.06)
    v.tube([(-0.34, -0.51, 0.12), (0.06, -0.51, 0.56)], 0.032, P['col_white'])
    v.tube([(0.06, -0.51, 0.12), (-0.34, -0.51, 0.56)], 0.032, P['col_white'])
    v.box((-0.14, -0.49, 0.92), (0.24, 0.06, 0.24), P['col_white'], roundness=0.08)
    v.box((-0.14, -0.50, 0.92), (0.16, 0.06, 0.16), '#242220')
    # attached cylindrical stone silo with domed silver cap
    v.cyl((0.54, 0.12, 0.72), 0.26, 1.40, P['col_silo'])
    v.sphere((0.54, 0.12, 1.42), 0.26, '#8E98A6')""",
        "color_variants": [
            {"col_red": "#B82C28", "en_mod": "classic farmhouse red", "th_mod": "โรงนาสีแดงคลาสสิก"},
        ],
    },
    {
        "id": "mushroom_house",
        "domain": "architecture",
        "en": "Whimsical fairy-tale toadstool mushroom cottage with plump cream stem walls, large domed red cap covered in white spots, cozy arched wooden front door, warm glowing yellow round window, and tiny crooked stone chimney.",
        "th": "บ้านเห็ดแฟนตาซีในเทพนิยาย ตัวบ้านก้านเห็ดสีครีม หลังคาหมวกเห็ดสีแดงจุดขาวขนาดใหญ่ ประตูไม้โค้งสีน้ำตาล หน้าต่างกลมแสงสีเหลืองอบอุ่น และปล่องไฟหินจิ๋ว",
        "code": """PARAMS = {'col_cap': '#D43030', 'col_stem': '#F2E6D0', 'col_spot': '#FAF8F4', 'col_door': '#7A4826'}
def build(v, P):
    # large overhanging red toadstool mushroom roof cap shaped first (before stem!)
    v.ellipsoid((0, 0, 1.06), (0.78, 0.78, 0.48), P['col_cap'])
    v.box((0, 0, 0.72), (1.70, 1.70, 0.42), P['col_cap'], mode='cut')
    v.cyl((0, 0, 0.94), 0.72, 0.10, '#E6D6B8')
    # grassy base mound and plump cream cottage stem overlapping solidly into cap
    v.cyl((0, 0, 0.06), 0.72, 0.12, '#4EA046')
    v.superfrustum((0, 0, 0.54), (0.86, 0.86, 0.90), P['col_stem'], roundness=0.95, taper=0.80)
    # iconic white toadstool spots on the red dome
    for sx, sy, sz in [(0.0, -0.58, 1.24), (0.50, -0.34, 1.22), (-0.50, -0.34, 1.22), (0.44, 0.42, 1.22), (-0.44, 0.42, 1.22), (0.0, 0.0, 1.50)]:
        v.sphere((sx, sy, sz), 0.13, P['col_spot'])
    # arched wooden front door + warm glowing round window + stone chimney
    v.box((0, -0.38, 0.34), (0.26, 0.14, 0.44), P['col_door'], roundness=0.28)
    v.sphere((0.08, -0.46, 0.34), 0.032, '#E8B832')
    v.torus((0.34, -0.26, 0.56), 0.12, 0.034, P['col_door'], rot=(90, 0, -42))
    v.cyl((0.32, -0.24, 0.56), 0.10, 0.08, '#FFE478', rot=(90, 0, -42))
    v.cyl((0.36, 0.18, 1.50), 0.10, 0.36, '#8E929A')""",
        "color_variants": [
            {"col_cap": "#D43030", "en_mod": "red spotted toadstool", "th_mod": "เห็ดแดงจุดขาว"},
            {"col_cap": "#7A48B8", "en_mod": "enchanted purple mushroom", "th_mod": "เห็ดม่วงเวทมนตร์"},
        ],
    },
]


ALL_ICONIC_V8_RECIPES: list[dict[str, Any]] = ICONIC_RECIPES + ICONIC_V8_EXTRA_RECIPES


def generate_iconic_v8_sft_and_repair_examples(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate BALANCED (1x, NO 4x oversampling!) bilingual SFT & self-repair pairs across all 50 archetypes."""
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []

    for rec in ALL_ICONIC_V8_RECIPES:
        base_code = rec["code"].strip()
        # 1x EN + 1x TH base (no excessive oversampling!)
        sft_rows.append({
            "id": f"iconic_v8_{rec['id']}_en",
            "source": "pocketvoxel_iconic_v8_craft",
            "category": rec["id"],
            "domain": rec["domain"],
            "lang": "en",
            "prompt": rec["en"],
            "en_eval_prompt": rec["en"],
            "code": base_code,
        })
        sft_rows.append({
            "id": f"iconic_v8_{rec['id']}_th",
            "source": "pocketvoxel_iconic_v8_craft",
            "category": rec["id"],
            "domain": rec["domain"],
            "lang": "th",
            "prompt": rec["th"],
            "en_eval_prompt": rec["en"],
            "code": base_code,
        })

        # Keep at most 1 non-default color variant per archetype (EN + TH) for color controllability without prior bleed
        variants = rec.get("color_variants", [])
        alt_variants = variants[1:2] if len(variants) > 1 else []
        for vi, var in enumerate(alt_variants):
            overrides = {k: v for k, v in var.items() if k not in ("en_mod", "th_mod")}
            vcode = _substitute_params(base_code, overrides)
            sft_rows.append({
                "id": f"iconic_v8_{rec['id']}_v{vi}_en",
                "source": "pocketvoxel_iconic_v8_variant",
                "category": rec["id"],
                "domain": rec["domain"],
                "lang": "en",
                "prompt": f"{rec['en']} Color palette: {var['en_mod']}.",
                "en_eval_prompt": f"{rec['en']} Color palette: {var['en_mod']}.",
                "code": vcode,
            })
            sft_rows.append({
                "id": f"iconic_v8_{rec['id']}_v{vi}_th",
                "source": "pocketvoxel_iconic_v8_variant",
                "category": rec["id"],
                "domain": rec["domain"],
                "lang": "th",
                "prompt": f"{rec['th']} โทนสี: {var['th_mod']}",
                "en_eval_prompt": f"{rec['en']} Color palette: {var['en_mod']}.",
                "code": vcode,
            })

    # Balanced self-repair subset (25 floating + 25 color = 50 repair pairs)
    sample_repair = list(ALL_ICONIC_V8_RECIPES)
    rng.shuffle(sample_repair)
    import re as _re

    for rec in sample_repair[:25]:
        base_code = rec["code"].strip()
        broken_float = base_code + "\n    v.sphere((0.88, 0.0, 1.82), 0.09, '#888888')"
        repair_rows.append({
            "id": f"repair_v8_float_{rec['id']}",
            "source": "pocketvoxel_brickgpt_repair",
            "category": rec["id"],
            "lang": "en",
            "prompt": (
                f"Target object: {rec['en']}\n"
                f"Previous PocketVoxel script failed BrickGPT connectivity check:\n"
                f"- Floating detached geometry detected (2 components) near (0.88, 0.0, 1.82). "
                f"Remove or reconnect detached parts so all voxels form 1 solid connected sculpture.\n"
                f"Broken code:\n```python\n{broken_float}\n```\nReturn the fixed PocketVoxel Python code:"
            ),
            "en_eval_prompt": rec["en"],
            "code": base_code,
        })
    for rec in sample_repair[25:50]:
        base_code = rec["code"].strip()
        broken_gray = _re.sub(r"#[0-9A-Fa-f]{6}", "#888888", base_code)
        repair_rows.append({
            "id": f"repair_v8_color_{rec['id']}",
            "source": "pocketvoxel_color_repair",
            "category": rec["id"],
            "lang": "en",
            "prompt": (
                f"Target object: {rec['en']}\n"
                f"Previous PocketVoxel script failed Color Audit:\n"
                f"- Too monochrome (1 color, gray #888888). Restore rich, realistic multi-part hex colors.\n"
                f"Broken code:\n```python\n{broken_gray}\n```\nReturn the fixed PocketVoxel Python code:"
            ),
            "en_eval_prompt": rec["en"],
            "code": base_code,
        })

    rng.shuffle(sft_rows)
    return sft_rows, repair_rows
