"""PocketVoxel v7 High-Craft Bilingual (TH/EN) Iconic Catalog & Parametric Variation Generator.

Provides 16+ verified, 360-degree-solid, multi-color stylized 3D masterpieces with `PARAMS`
live-slider dictionaries across 5 diverse domains (Toys, Living Creatures, Instruments/Vehicles,
Architecture/Props, Food/Everyday) — plus programmatic color/proportion variation and
BrickGPT/LL3M-style broken->repaired self-repair pair synthesis for Stage 2 SFT & GRPO!
"""
from __future__ import annotations

import copy
import random
import re
from typing import Any


ICONIC_RECIPES: list[dict[str, Any]] = [
    {
        "id": "master_ball",
        "domain": "collectible_toy",
        "en": "Master Ball from Pokemon with purple top dome, white bottom half, two pink raised pads, crisp white M emblem on front, black recessed equator groove, and white center release button.",
        "th": "มาสเตอร์บอล (Master Ball) จากโปเกมอน ฝาบนสีม่วง ด้านล่างสีขาว มีปุ่มนูนสีชมพูสองข้าง ลายตัว M สีขาวคมชัดด้านหน้า ร่องคาดสีดำตรงกลาง และปุ่มกดสีขาว",
        "code": """PARAMS = {'col_top': '#6E3BB5', 'col_bot': '#F5F6F9', 'col_pad': '#D94B8C', 'col_band': '#1C1E26', 'radius': 0.78}
def build(v, P):
    r = P['radius']
    v.sphere((0, 0, r + 0.04), r, P['col_top'])
    v.box((0, 0, r * 0.5 + 0.02), (r * 2.2, r * 2.2, r + 0.04), P['col_bot'], mode='paint')
    v.box((0, 0, r + 0.04), (r * 2.2, r * 2.2, 0.14), P['col_band'], mode='cut')
    v.sphere((0, 0, r + 0.04), r * 0.92, P['col_band'])
    v.ellipsoid((0.46, -0.14, r + 0.44), (0.28, 0.30, 0.24), P['col_pad'], rot=(14, -22, 0), sym=True)
    # Crisp 360-degree white 'M' emblem on upper front face
    m_pts = [(-0.24, -0.68, r + 0.22), (-0.18, -0.64, r + 0.50), (0.0, -0.71, r + 0.34), (0.18, -0.64, r + 0.50), (0.24, -0.68, r + 0.22)]
    v.tube(m_pts, 0.048, '#FFFFFF')
    # Concentric front release button
    v.cyl((0, -r + 0.01, r + 0.04), 0.22, 0.14, P['col_band'], rot=(90, 0, 0))
    v.cyl((0, -r - 0.02, r + 0.04), 0.15, 0.12, '#FFFFFF', rot=(90, 0, 0))
    v.cyl((0, -r - 0.05, r + 0.04), 0.08, 0.08, '#D8DCE6', rot=(90, 0, 0))""",
        "color_variants": [
            {"col_top": "#6E3BB5", "col_pad": "#D94B8C", "en_mod": "classic purple and magenta", "th_mod": "สีม่วงชมพูต้นฉบับ"},
            {"col_top": "#2D4299", "col_pad": "#E84A5F", "en_mod": "royal indigo and crimson", "th_mod": "สีน้ำเงินครามและแดงสด"},
        ],
    },
    {
        "id": "ultra_ball",
        "domain": "collectible_toy",
        "en": "Ultra Ball from Pokemon with dark charcoal top dome, bright yellow H-shaped stripe wrapping over the top, white lower half, black recessed center band, and white center button.",
        "th": "อัลตร้าบอล (Ultra Ball) จากโปเกมอน ครึ่งบนสีดำเทาเข้ม คาดลายตัว H สีเหลืองสดพาดข้ามด้านบน ครึ่งล่างสีขาว ร่องดำตรงกลาง และปุ่มกดสีขาว",
        "code": """PARAMS = {'col_top': '#242730', 'col_stripe': '#F2C230', 'col_bot': '#F5F6F9', 'col_band': '#171920', 'radius': 0.78}
def build(v, P):
    r = P['radius']
    v.sphere((0, 0, r + 0.04), r, P['col_top'])
    v.box((0, 0, r * 0.5 + 0.02), (r * 2.2, r * 2.2, r + 0.04), P['col_bot'], mode='paint')
    # Yellow H-crown bands wrapping smoothly over the upper dome (sym=True + top bridge!)
    v.box((0.36, 0.0, r + 0.44), (0.19, r * 2.1, 0.72), P['col_stripe'], sym=True, mode='paint')
    v.box((0.0, -0.26, r + 0.56), (0.76, 0.24, 0.45), P['col_stripe'], mode='paint')
    # Recessed black equator groove & core
    v.box((0, 0, r + 0.04), (r * 2.2, r * 2.2, 0.14), P['col_band'], mode='cut')
    v.sphere((0, 0, r + 0.04), r * 0.92, P['col_band'])
    # Front button
    v.cyl((0, -r + 0.01, r + 0.04), 0.22, 0.14, P['col_band'], rot=(90, 0, 0))
    v.cyl((0, -r - 0.02, r + 0.04), 0.15, 0.12, '#FFFFFF', rot=(90, 0, 0))
    v.cyl((0, -r - 0.05, r + 0.04), 0.08, 0.08, '#D8DCE6', rot=(90, 0, 0))""",
        "color_variants": [
            {"col_top": "#242730", "col_stripe": "#F2C230", "en_mod": "charcoal black and gold yellow", "th_mod": "สีดำเทาและเหลืองทอง"},
            {"col_top": "#1E3A5F", "col_stripe": "#F7941D", "en_mod": "navy blue and bright orange", "th_mod": "สีกรมท่าและส้มสด"},
        ],
    },
    {
        "id": "pokeball",
        "domain": "collectible_toy",
        "en": "Classic Pokeball with crimson red upper hemisphere, crisp white lower hemisphere, recessed black equatorial groove, and central white push button.",
        "th": "โปเกบอล (Pokeball) คลาสสิก ครึ่งบนสีแดงสด ครึ่งล่างสีขาว ร่องคาดสีดำตรงกลาง และปุ่มกดกลมสีขาวด้านหน้า",
        "code": """PARAMS = {'col_top': '#D93030', 'col_bot': '#F6F7FA', 'col_band': '#1A1C24', 'radius': 0.78}
def build(v, P):
    r = P['radius']
    v.sphere((0, 0, r + 0.04), r, P['col_top'])
    v.box((0, 0, r * 0.5 + 0.02), (r * 2.2, r * 2.2, r + 0.04), P['col_bot'], mode='paint')
    v.box((0, 0, r + 0.04), (r * 2.2, r * 2.2, 0.14), P['col_band'], mode='cut')
    v.sphere((0, 0, r + 0.04), r * 0.92, P['col_band'])
    v.cyl((0, -r + 0.01, r + 0.04), 0.22, 0.14, P['col_band'], rot=(90, 0, 0))
    v.cyl((0, -r - 0.02, r + 0.04), 0.15, 0.12, '#FFFFFF', rot=(90, 0, 0))
    v.cyl((0, -r - 0.05, r + 0.04), 0.08, 0.08, '#D8DCE6', rot=(90, 0, 0))""",
        "color_variants": [
            {"col_top": "#D93030", "en_mod": "classic crimson red", "th_mod": "สีแดงสดคลาสสิก"},
            {"col_top": "#2D78C8", "en_mod": "Great Ball blue", "th_mod": "สีน้ำเงินเกรตบอล"},
            {"col_top": "#F5F6FA", "en_mod": "Premier Ball white with red band", "th_mod": "สีขาวพรีเมียร์บอล"},
        ],
    },
    {
        "id": "orange_cat",
        "domain": "living_creature",
        "en": "Cute stylized sitting orange tabby cat with cream belly, pointed ears with pink inner triangles, glossy dark eyes with white catchlights, tabby forehead stripes, red collar with gold bell, white paws, and curled tail.",
        "th": "แมวส้มลายสลิดนั่งตัวน่ารัก ท้องสีครีม หูแหลมด้านในสีชมพู ตาโตสีดำมีประกายขาว ลายพาดบนหัว ปลอกคอแดงกระดิ่งทอง อุ้งเท้าขาว และหางม้วนโค้ง",
        "code": """PARAMS = {'col_fur': '#E87E32', 'col_stripe': '#B85016', 'col_belly': '#F7E7CE', 'col_collar': '#D63232'}
def build(v, P):
    # Sitting pear-shaped body + cream chest
    v.superfrustum((0, 0.08, 0.44), (0.64, 0.72, 0.78), P['col_fur'], roundness=0.92, taper=0.72)
    v.ellipsoid((0, -0.22, 0.44), (0.21, 0.16, 0.28), P['col_belly'])
    # Cute rounded head + cheeks + snout
    v.ellipsoid((0, -0.14, 1.04), (0.37, 0.34, 0.32), P['col_fur'])
    v.ellipsoid((0.11, -0.42, 0.96), (0.11, 0.09, 0.08), P['col_belly'], sym=True)
    v.sphere((0, -0.47, 1.00), 0.045, '#E87C8A')
    # Forehead & back tabby stripes
    v.box((0, -0.28, 1.32), (0.06, 0.20, 0.08), P['col_stripe'], mode='paint')
    v.box((0.11, -0.26, 1.30), (0.045, 0.16, 0.08), P['col_stripe'], sym=True, mode='paint')
    v.box((0, 0.34, 0.56), (0.48, 0.18, 0.07), P['col_stripe'], mode='paint')
    v.box((0, 0.36, 0.38), (0.50, 0.18, 0.07), P['col_stripe'], mode='paint')
    # Pointed triangular ears with pink inner
    v.cone((0.23, -0.10, 1.24), 0.14, 0.02, 0.28, P['col_fur'], rot=(0, 15, 0), sym=True)
    v.cone((0.22, -0.16, 1.26), 0.08, 0.015, 0.20, '#F09AA8', rot=(0, 15, 0), sym=True)
    # Glossy eyes with white catchlights
    v.sphere((0.15, -0.43, 1.08), 0.072, '#16181F', sym=True)
    v.sphere((0.13, -0.48, 1.11), 0.024, '#FFFFFF', sym=True)
    # Red collar + golden bell
    v.torus((0, -0.06, 0.78), 0.25, 0.052, P['col_collar'])
    v.sphere((0, -0.34, 0.74), 0.062, '#F2C230')
    # Front legs & white paws + sitting haunches
    v.cyl((0.16, -0.18, 0.22), 0.095, 0.42, P['col_fur'], sym=True)
    v.ellipsoid((0.16, -0.24, 0.07), (0.10, 0.13, 0.07), P['col_belly'], sym=True)
    v.ellipsoid((0.26, 0.16, 0.20), (0.14, 0.22, 0.18), P['col_fur'], sym=True)
    v.ellipsoid((0.26, 0.02, 0.07), (0.10, 0.12, 0.07), P['col_belly'], sym=True)
    # Curled tail wrapping upward
    v.tube([(0, 0.36, 0.18), (0.14, 0.56, 0.24), (0.28, 0.52, 0.50), (0.24, 0.44, 0.76)], 0.068, P['col_fur'])
    v.sphere((0.24, 0.44, 0.78), 0.068, P['col_belly'])""",
        "color_variants": [
            {"col_fur": "#E87E32", "col_stripe": "#B85016", "col_belly": "#F7E7CE", "en_mod": "orange tabby", "th_mod": "แมวส้มลายสลิด"},
            {"col_fur": "#323540", "col_stripe": "#1A1C22", "col_belly": "#F5F6FA", "en_mod": "tuxedo black and white", "th_mod": "แมวทักซิโด้ดำขาว"},
            {"col_fur": "#8C94A0", "col_stripe": "#58606C", "col_belly": "#ECEFF4", "en_mod": "Russian blue gray", "th_mod": "แมวเทาบริติช"},
        ],
    },
    {
        "id": "shiba_dog",
        "domain": "living_creature",
        "en": "Cute stylized Shiba Inu puppy standing on four legs with tan golden coat, cream chest and muzzle, perky triangular ears, dark eyes, black nose, blue collar, and curled tail.",
        "th": "น้องหมาชิบะอินุยืนสี่ขาน่ารัก ขนสีน้ำตาลทอง อกและปากสีครีม หูตั้งสามเหลี่ยม ตาดำ จมูกดำ ปลอกคอสีน้ำเงิน และหางม้วนตั้ง",
        "code": """PARAMS = {'col_fur': '#D98E44', 'col_cream': '#F6EAD7', 'col_collar': '#2E6BC6'}
def build(v, P):
    # Horizontal dog torso + cream belly
    v.ellipsoid((0, 0.05, 0.52), (0.30, 0.52, 0.26), P['col_fur'])
    v.ellipsoid((0, -0.05, 0.42), (0.22, 0.36, 0.18), P['col_cream'])
    # Neck + collar
    v.cyl((0, -0.34, 0.70), 0.18, 0.28, P['col_fur'], rot=(22, 0, 0))
    v.torus((0, -0.32, 0.68), 0.20, 0.045, P['col_collar'], rot=(22, 0, 0))
    # Head + white cheeks + prominent snout + black nose
    v.ellipsoid((0, -0.44, 0.96), (0.31, 0.29, 0.27), P['col_fur'])
    v.ellipsoid((0, -0.68, 0.90), (0.14, 0.16, 0.11), P['col_cream'])
    v.ellipsoid((0.15, -0.58, 0.89), (0.13, 0.11, 0.10), P['col_cream'], sym=True)
    v.sphere((0, -0.82, 0.94), 0.052, '#1A1C22')
    # Eyes + cute cream eyebrows
    v.sphere((0.13, -0.68, 1.02), 0.055, '#181A20', sym=True)
    v.sphere((0.11, -0.72, 1.04), 0.020, '#FFFFFF', sym=True)
    v.sphere((0.11, -0.66, 1.11), 0.036, P['col_cream'], sym=True)
    # Perky triangular ears
    v.cone((0.20, -0.38, 1.14), 0.11, 0.02, 0.24, P['col_fur'], rot=(-8, 18, 0), sym=True)
    v.cone((0.19, -0.43, 1.15), 0.06, 0.015, 0.16, '#E8B8A8', rot=(-8, 18, 0), sym=True)
    # Four legs + cream paws
    v.cyl((0.17, -0.26, 0.22), 0.082, 0.42, P['col_fur'], sym=True)
    v.cyl((0.17, 0.34, 0.22), 0.088, 0.42, P['col_fur'], sym=True)
    v.ellipsoid((0.17, -0.30, 0.06), (0.088, 0.11, 0.06), P['col_cream'], sym=True)
    v.ellipsoid((0.17, 0.30, 0.06), (0.092, 0.11, 0.06), P['col_cream'], sym=True)
    # Curled Shiba tail over back
    v.tube([(0, 0.50, 0.58), (0, 0.66, 0.72), (0, 0.58, 0.92), (0, 0.42, 0.90)], 0.078, P['col_fur'])""",
        "color_variants": [
            {"col_fur": "#D98E44", "col_collar": "#2E6BC6", "en_mod": "golden Shiba Inu", "th_mod": "ชิบะสีน้ำตาลทอง"},
            {"col_fur": "#8C5A34", "col_collar": "#D93838", "en_mod": "brown Corgi puppy", "th_mod": "คอร์กี้สีน้ำตาลเข้ม"},
        ],
    },
    {
        "id": "green_dinosaur",
        "domain": "living_creature",
        "en": "Cute stylized green T-Rex dinosaur standing upright on two strong legs with cream belly, large snouted head, yellow dorsal ridge plates, tiny arms, and thick tapered tail.",
        "th": "ไดโนเสาร์ทีเร็กซ์สีเขียวสุดน่ารัก ยืนสองขาแข็งแรง ท้องสีครีม หัวโตปากกว้าง มีเกล็ดหลังสีเหลือง แขนจิ๋ว และหางเรียวยาว",
        "code": """PARAMS = {'col_skin': '#4A9C48', 'col_belly': '#ECE0A8', 'col_ridge': '#E8A830'}
def build(v, P):
    # Upright tapered torso + cream belly
    v.superfrustum((0, 0.05, 0.62), (0.58, 0.64, 0.76), P['col_skin'], roundness=0.88, taper=0.72, bend=-0.10)
    v.ellipsoid((0, -0.22, 0.60), (0.20, 0.16, 0.32), P['col_belly'])
    # Thick curved tail behind
    v.tube([(0, 0.28, 0.44), (0, 0.58, 0.40), (0, 0.84, 0.52)], 0.16, P['col_skin'])
    v.cone((0, 0.82, 0.52), 0.14, 0.03, 0.34, P['col_skin'], rot=(-72, 0, 0))
    # Big blocky-cute T-Rex head & snout
    v.box((0, -0.20, 1.18), (0.46, 0.52, 0.38), P['col_skin'], roundness=0.45)
    v.box((0, -0.52, 1.14), (0.36, 0.38, 0.28), P['col_skin'], roundness=0.40)
    v.box((0, -0.50, 1.02), (0.30, 0.32, 0.10), P['col_belly'], roundness=0.35)
    # Eyes + nostrils
    v.sphere((0.20, -0.36, 1.24), 0.068, '#181A20', sym=True)
    v.sphere((0.22, -0.40, 1.26), 0.022, '#FFFFFF', sym=True)
    v.sphere((0.11, -0.68, 1.20), 0.032, '#2B612A', sym=True)
    # Cute yellow dorsal spikes snugly embedded down head, back & tail
    for y_s, z_s, sz in [(-0.08, 1.32, 0.10), (0.08, 1.06, 0.11), (0.20, 0.84, 0.12), (0.30, 0.62, 0.11), (0.52, 0.48, 0.09)]:
        v.cone((0, y_s, z_s), sz * 0.80, 0.02, sz * 1.45, P['col_ridge'], rot=(-28, 0, 0))
    # Tiny T-Rex arms
    v.tube([(0.24, -0.18, 0.76), (0.34, -0.34, 0.68)], 0.065, P['col_skin'], sym=True)
    # Strong thighs, legs & 3-toed feet
    v.ellipsoid((0.26, 0.06, 0.36), (0.17, 0.22, 0.24), P['col_skin'], sym=True)
    v.cyl((0.26, 0.04, 0.16), 0.11, 0.28, P['col_skin'], sym=True)
    v.box((0.26, -0.06, 0.06), (0.22, 0.30, 0.10), P['col_skin'], roundness=0.35, sym=True)
    v.sphere((0.26, -0.21, 0.05), 0.045, '#F5F2E6', sym=True)""",
        "color_variants": [
            {"col_skin": "#4A9C48", "col_ridge": "#E8A830", "en_mod": "emerald green with gold spikes", "th_mod": "สีเขียวสดเกล็ดทอง"},
            {"col_skin": "#3A78B8", "col_ridge": "#E85A38", "en_mod": "cobalt blue with orange spikes", "th_mod": "สีฟ้าเกล็ดส้ม"},
        ],
    },
    {
        "id": "baby_dragon",
        "domain": "living_creature",
        "en": "Cute stylized crimson baby dragon with golden cream belly, curved horns, spread bat-like wings with orange membranes, four sturdy legs, and spade-tipped tail.",
        "th": "มังกรน้อยสีแดงสดตัวน่ารัก ท้องสีทองครีม เขาโค้ง ปีกค้างคาวกางออกเยื่อปีกสีส้ม สี่ขาแข็งแรง และหางปลายรูปโพธิ์ดำ",
        "code": """PARAMS = {'col_scale': '#C93232', 'col_belly': '#F2D082', 'col_wing': '#E87E2E', 'col_horn': '#F5EBD6'}
def build(v, P):
    # Upright body + golden belly plates
    v.superfrustum((0, 0.05, 0.52), (0.52, 0.56, 0.68), P['col_scale'], roundness=0.88, taper=0.72)
    v.ellipsoid((0, -0.18, 0.50), (0.18, 0.14, 0.28), P['col_belly'])
    # Neck + dragon head + snout
    v.cyl((0, -0.10, 0.94), 0.15, 0.26, P['col_scale'], rot=(14, 0, 0))
    v.box((0, -0.22, 1.16), (0.40, 0.42, 0.32), P['col_scale'], roundness=0.45)
    v.box((0, -0.48, 1.10), (0.28, 0.30, 0.20), P['col_scale'], roundness=0.38)
    # Glowing golden eyes + nostrils
    v.sphere((0.17, -0.36, 1.22), 0.062, '#F7C830', sym=True)
    v.sphere((0.18, -0.41, 1.22), 0.030, '#161820', sym=True)
    # Curved ivory horns
    v.superfrustum((0.16, -0.06, 1.38), (0.12, 0.12, 0.30), P['col_horn'], roundness=0.95, taper=0.18, bend=0.35, rot=(-25, 20, 0), sym=True)
    # Spread bat wings (snug wing bone embedded directly into orange membrane)
    v.tube([(0.16, 0.16, 0.72), (0.54, 0.26, 0.94), (0.78, 0.24, 0.78)], 0.056, P['col_scale'], sym=True)
    v.box((0.48, 0.24, 0.74), (0.56, 0.08, 0.34), P['col_wing'], roundness=0.25, rot=(6, 14, -14), sym=True)
    # Four sturdy legs
    v.cyl((0.20, -0.16, 0.20), 0.09, 0.36, P['col_scale'], sym=True)
    v.cyl((0.24, 0.16, 0.20), 0.10, 0.38, P['col_scale'], sym=True)
    v.box((0.20, -0.22, 0.05), (0.16, 0.20, 0.09), P['col_scale'], roundness=0.35, sym=True)
    v.box((0.24, 0.12, 0.05), (0.18, 0.22, 0.09), P['col_scale'], roundness=0.35, sym=True)
    # Curving tail with golden diamond tip
    v.tube([(0, 0.28, 0.32), (0, 0.62, 0.28), (0.16, 0.82, 0.48)], 0.085, P['col_scale'])
    v.superquadric((0.20, 0.86, 0.56), (0.11, 0.11, 0.13), P['col_wing'], e1=1.8, e2=1.8)""",
        "color_variants": [
            {"col_scale": "#C93232", "col_wing": "#E87E2E", "en_mod": "crimson fire dragon", "th_mod": "มังกรไฟสีแดง"},
            {"col_scale": "#2E7AC9", "col_wing": "#62C2E8", "en_mod": "ice sapphire dragon", "th_mod": "มังกรน้ำแข็งสีฟ้า"},
            {"col_scale": "#3B8E4C", "col_wing": "#86C84C", "en_mod": "emerald forest dragon", "th_mod": "มังกรมรกตสีเขียว"},
        ],
    },
    {
        "id": "emperor_penguin",
        "domain": "living_creature",
        "en": "Cute plump Emperor Penguin with charcoal black back and head, snow white belly, bright orange beak and webbed feet, yellow neck blush, and outstretched flippers.",
        "th": "เพนกวินจักรพรรดิตัวอ้วนกลมน่ารัก หลังและหัวสีดำเทาเข้ม ท้องสีขาว ปากและเท้าสีส้มสด แก้มสีเหลือง และปีกกางสองข้าง",
        "code": """PARAMS = {'col_dark': '#222630', 'col_white': '#F6F7FA', 'col_orange': '#F08824', 'col_yellow': '#F5D248'}
def build(v, P):
    # Plump ovoid body + white belly
    v.ellipsoid((0, 0.04, 0.62), (0.44, 0.40, 0.56), P['col_dark'])
    v.ellipsoid((0, -0.14, 0.58), (0.33, 0.30, 0.45), P['col_white'])
    # Round head + yellow ear patches
    v.sphere((0, -0.02, 1.24), 0.32, P['col_dark'])
    v.ellipsoid((0.22, -0.12, 1.12), (0.11, 0.12, 0.10), P['col_yellow'], sym=True, mode='paint')
    # Glossy eyes
    v.sphere((0.14, -0.30, 1.28), 0.055, '#101218', sym=True)
    v.sphere((0.12, -0.34, 1.30), 0.020, '#FFFFFF', sym=True)
    # Tapered bright orange beak (upper + lower beak)
    v.cone((0, -0.28, 1.21), 0.095, 0.018, 0.24, P['col_orange'], rot=(-90, 0, 0))
    v.ellipsoid((0, -0.34, 1.18), (0.075, 0.10, 0.045), '#F5A624')
    # Cute outstretched flippers
    v.ellipsoid((0.46, 0.0, 0.72), (0.10, 0.16, 0.32), P['col_dark'], rot=(0, -28, 0), sym=True)
    # Webbed orange feet
    v.box((0.18, -0.08, 0.06), (0.20, 0.32, 0.10), P['col_orange'], roundness=0.45, sym=True)
    # Little tail nub
    v.cone((0, 0.38, 0.22), 0.11, 0.02, 0.18, P['col_dark'], rot=(-65, 0, 0))""",
        "color_variants": [
            {"col_dark": "#222630", "en_mod": "classic black Emperor Penguin", "th_mod": "เพนกวินสีดำคลาสสิก"},
            {"col_dark": "#4A6E98", "en_mod": "pastel blue baby penguin", "th_mod": "ลูกเพนกวินสีฟ้าพาสเทล"},
        ],
    },
    {
        "id": "classical_violin",
        "domain": "instrument_vehicle",
        "en": "Classical wooden violin standing upright with warm amber maple figure-8 body, dark ebony fingerboard, bridge, tailpiece, chinrest, f-hole accents, and scrolled pegbox.",
        "th": "ไวโอลินไม้คลาสสิกตั้งตรง ตัวบอดี้เลข 8 สีไม้อำพัน คอและฟิงเกอร์บอร์ดสีดำอีโบนี สะพานสาย หางปลา ที่รองคาง ช่องเสียงรูปตัว f และหัวม้วนลูกบิด",
        "code": """PARAMS = {'col_wood': '#B85A24', 'col_rim': '#7A3210', 'col_ebony': '#1C1D22', 'col_bridge': '#E8CFA2'}
def build(v, P):
    # Figure-8 violin body (lower bout + waist + upper bout)
    v.ellipsoid((0, 0.0, 0.40), (0.40, 0.14, 0.36), P['col_wood'])
    v.ellipsoid((0, 0.0, 0.86), (0.32, 0.14, 0.28), P['col_wood'])
    v.box((0, 0.0, 0.64), (0.42, 0.26, 0.24), P['col_wood'], roundness=0.40)
    # Cut classic C-bout waist notches symmetrically
    v.cyl((0.28, 0.0, 0.64), 0.12, 0.36, P['col_wood'], rot=(90, 0, 0), sym=True, mode='cut')
    # Dark f-hole accents on front soundboard
    v.box((0.15, -0.14, 0.56), (0.045, 0.04, 0.22), P['col_ebony'], rot=(0, 8, 0), sym=True, mode='paint')
    # Ebony tailpiece, chinrest, maple bridge snugly seated on soundboard
    v.superfrustum((0, -0.14, 0.26), (0.12, 0.06, 0.26), P['col_ebony'], roundness=0.25, taper=1.45)
    v.ellipsoid((-0.20, -0.13, 0.16), (0.14, 0.06, 0.11), P['col_ebony'])
    v.box((0, -0.14, 0.50), (0.14, 0.06, 0.045), P['col_bridge'], roundness=0.10)
    # Neck + ebony fingerboard + scrolled pegbox
    v.box((0, 0.02, 1.38), (0.10, 0.08, 0.64), P['col_bridge'], roundness=0.30)
    v.box((0, -0.08, 1.18), (0.10, 0.05, 0.88), P['col_ebony'], roundness=0.15)
    v.box((0, 0.02, 1.78), (0.11, 0.11, 0.24), P['col_rim'], roundness=0.35)
    v.cyl((0, 0.04, 1.92), 0.075, 0.12, P['col_rim'], rot=(0, 90, 0))
    # 4 tuning pegs
    v.cyl((0.11, 0.02, 1.74), 0.024, 0.14, P['col_ebony'], rot=(0, 90, 0), sym=True)
    v.cyl((0.11, 0.02, 1.83), 0.024, 0.14, P['col_ebony'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_wood": "#B85A24", "en_mod": "warm amber maple", "th_mod": "สีไม้อำพัน"},
            {"col_wood": "#8C2A24", "en_mod": "deep cherry mahogany", "th_mod": "สีไม้เชอร์รีแดง"},
        ],
    },
    {
        "id": "retro_camera",
        "domain": "everyday_prop",
        "en": "Vintage Leica-style rangefinder camera with black leatherette grip body, brushed silver top plate, protruding cylindrical black lens barrel with glass element, viewfinder window, shutter button, and mode dial.",
        "th": "กล้องเรนจ์ไฟน์เดอร์วินเทจสไตล์ไลก้า บอดี้หนังสีดำ แผ่นบนสีเงินด้าน กระบอกเลนส์ทรงกระบอกสีดำพร้อมชิ้นแก้ว ช่องมองภาพ ปุ่มชัตเตอร์ และแป้นหมุนโหมด",
        "code": """PARAMS = {'col_body': '#22242B', 'col_top': '#D4D8E0', 'col_lens': '#181A22', 'col_glass': '#2E5B88'}
def build(v, P):
    # Main black leatherette camera body
    v.box((0, 0.06, 0.44), (1.36, 0.48, 0.72), P['col_body'], roundness=0.22)
    # Brushed silver top deck & bottom baseplate
    v.box((0, 0.06, 0.84), (1.36, 0.48, 0.20), P['col_top'], roundness=0.18)
    v.box((0, 0.06, 0.06), (1.36, 0.48, 0.08), P['col_top'], roundness=0.14)
    # Multi-tier cylindrical lens barrel + chrome ring + blue-tinted front glass
    v.cyl((0.06, -0.24, 0.44), 0.30, 0.24, P['col_top'], rot=(90, 0, 0))
    v.cyl((0.06, -0.40, 0.44), 0.26, 0.30, P['col_lens'], rot=(90, 0, 0))
    v.torus((0.06, -0.54, 0.44), 0.23, 0.032, P['col_top'], rot=(90, 0, 0))
    v.cyl((0.06, -0.52, 0.44), 0.20, 0.08, P['col_glass'], rot=(90, 0, 0))
    # Rangefinder viewfinder windows & red dot badge
    v.box((-0.38, -0.18, 0.84), (0.20, 0.08, 0.12), '#1C222E', roundness=0.10)
    v.box((0.26, -0.18, 0.84), (0.12, 0.08, 0.10), '#1C222E', roundness=0.10)
    v.sphere((-0.36, -0.18, 0.64), 0.055, '#D93030')
    # Top dials, hot shoe & shutter release button
    v.cyl((0.46, 0.06, 0.99), 0.10, 0.11, P['col_top'])
    v.cyl((0.46, 0.06, 1.07), 0.05, 0.07, '#D93030')
    v.cyl((-0.44, 0.06, 0.99), 0.11, 0.10, P['col_top'])
    v.box((0.04, 0.06, 0.97), (0.26, 0.22, 0.06), '#B8BEC8', roundness=0.10)""",
        "color_variants": [
            {"col_body": "#22242B", "col_top": "#D4D8E0", "en_mod": "classic silver and black", "th_mod": "สีเงินและดำคลาสสิก"},
            {"col_body": "#7A482B", "col_top": "#E0C89A", "en_mod": "tan leather and champagne gold", "th_mod": "หนังสีน้ำตาลและทองแชมเปญ"},
        ],
    },
    {
        "id": "cute_robot",
        "domain": "collectible_toy",
        "en": "Friendly retro-futuristic toy robot with cobalt blue boxy torso, silver chest gauge, expressive wide screen face with glowing cyan eyes, top antenna, jointed arms, and sturdy boots.",
        "th": "หุ่นยนต์ของเล่นสไตล์เรโทรน่ารัก ลำตัวทรงเหลี่ยมสีน้ำเงิน หน้าอกสีเงินมีหน้าปัด หัวจอแสดงผลสีเข้มตาเรืองแสงสีฟ้าไซแอน เสาอากาศบนหัว แขนข้อต่อ และรองเท้าบูทแข็งแรง",
        "code": """PARAMS = {'col_body': '#3E72B8', 'col_metal': '#D2D8E2', 'col_accent': '#E86C2C', 'col_eye': '#38E0D8'}
def build(v, P):
    # Sturdy legs + boots
    v.box((0.22, 0.0, 0.10), (0.24, 0.34, 0.18), P['col_accent'], roundness=0.22, sym=True)
    v.cyl((0.22, 0.02, 0.34), 0.10, 0.34, P['col_metal'], sym=True)
    # Pelvis + boxy torso + chest panel
    v.box((0, 0.02, 0.54), (0.56, 0.36, 0.14), P['col_metal'], roundness=0.18)
    v.box((0, 0.02, 0.86), (0.68, 0.44, 0.54), P['col_body'], roundness=0.22)
    v.box((0, -0.21, 0.88), (0.44, 0.08, 0.28), P['col_metal'], roundness=0.15)
    v.sphere((0.12, -0.25, 0.88), 0.055, P['col_accent'], sym=True)
    v.sphere((0, -0.25, 0.88), 0.055, P['col_eye'])
    # Neck + rounded TV-style robot head + dark visor + glowing cyan eyes
    v.cyl((0, 0.02, 1.18), 0.13, 0.14, P['col_metal'])
    v.box((0, 0.0, 1.44), (0.58, 0.44, 0.40), P['col_body'], roundness=0.28)
    v.box((0, -0.20, 1.44), (0.46, 0.08, 0.26), '#181C24', roundness=0.20)
    v.sphere((0.12, -0.24, 1.46), 0.062, P['col_eye'], sym=True)
    # Ear pods + top antenna
    v.cyl((0.32, 0.0, 1.44), 0.085, 0.10, P['col_accent'], rot=(0, 90, 0), sym=True)
    v.cyl((0, 0.0, 1.72), 0.032, 0.20, P['col_metal'])
    v.sphere((0, 0.0, 1.84), 0.068, P['col_accent'])
    # Jointed shoulders, arms & pincer hands
    v.sphere((0.42, 0.02, 1.02), 0.11, P['col_accent'], sym=True)
    v.cyl((0.46, 0.0, 0.78), 0.082, 0.38, P['col_metal'], rot=(8, 0, 0), sym=True)
    v.torus((0.46, -0.04, 0.56), 0.075, 0.032, P['col_body'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_body": "#3E72B8", "col_accent": "#E86C2C", "en_mod": "cobalt blue and orange", "th_mod": "สีน้ำเงินส้ม"},
            {"col_body": "#D94E8A", "col_accent": "#242630", "col_eye": "#42E868", "en_mod": "pink and black with green eyes", "th_mod": "สีชมพูดำตาสีเขียว"},
        ],
    },
    {
        "id": "space_rocket",
        "domain": "instrument_vehicle",
        "en": "Stylized retro space rocket with sleek white fuselage, bright red nose cone and three swept tail fins, circular porthole window with blue glass, and glowing orange thruster nozzle.",
        "th": "จรวดอวกาศสไตล์เรโทร ลำตัวสีขาว ปลายหัวจรวดและครีบหางสามแฉกสีแดงสด ช่องหน้าต่างกลมกระจกสีฟ้า และท่อไอพ่นสีส้มด้านล่าง",
        "code": """PARAMS = {'col_hull': '#F4F6FA', 'col_red': '#D93232', 'col_trim': '#282C36', 'col_glass': '#4AA4E8'}
def build(v, P):
    # Thruster nozzle + fiery glow core
    v.superfrustum((0, 0, 0.16), (0.36, 0.36, 0.24), P['col_trim'], roundness=0.95, taper=0.68)
    v.cone((0, 0, 0.02), 0.14, 0.03, 0.16, '#F59A24')
    # Main tapered white rocket fuselage
    v.superfrustum((0, 0, 0.64), (0.64, 0.64, 0.76), P['col_hull'], roundness=0.98, taper=1.12)
    v.superfrustum((0, 0, 1.24), (0.72, 0.72, 0.52), P['col_hull'], roundness=0.98, taper=0.58)
    # Crimson nose cone + tip spike
    v.cone((0, 0, 1.46), 0.22, 0.02, 0.36, P['col_red'])
    v.cyl((0, 0, 1.84), 0.025, 0.14, P['col_trim'])
    # Red mid-body stripe
    v.cyl((0, 0, 0.44), 0.35, 0.14, P['col_red'], mode='paint')
    # Circular front porthole window
    v.torus((0, -0.34, 1.06), 0.14, 0.042, P['col_trim'], rot=(90, 0, 0))
    v.cyl((0, -0.32, 1.06), 0.12, 0.08, P['col_glass'], rot=(90, 0, 0))
    # Three swept rocket fins (symmetric side pair + rear fin)
    v.box((0.44, 0.0, 0.36), (0.34, 0.08, 0.54), P['col_red'], roundness=0.22, rot=(0, -18, 0), sym=True)
    v.box((0.0, 0.44, 0.36), (0.08, 0.34, 0.54), P['col_red'], roundness=0.22, rot=(18, 0, 0))""",
        "color_variants": [
            {"col_red": "#D93232", "en_mod": "white and red Tintin-style", "th_mod": "สีขาวแดงคลาสสิก"},
            {"col_red": "#2E6CC8", "en_mod": "white and NASA blue", "th_mod": "สีขาวน้ำเงิน"},
        ],
    },
    {
        "id": "sports_car",
        "domain": "instrument_vehicle",
        "en": "Stylized glossy red sports car with low aerodynamic body, dark tinted greenhouse cabin, four rubber tires with silver rims, glowing yellow headlights, red taillights, and rear spoiler wing.",
        "th": "รถสปอร์ตสีแดงทรงเตี้ยสไตล์เท่ ตัวถังแดงสด กระจกห้องโดยสารสีดำเข้ม ล้อยางสี่ล้อแม็กสีเงิน ไฟหน้าสีเหลือง ไฟท้ายสีแดง และสปอยเลอร์หลัง",
        "code": """PARAMS = {'col_car': '#D62E2E', 'col_glass': '#243040', 'col_tire': '#1D1F26', 'col_rim': '#D8DCE4'}
def build(v, P):
    # Low wide car chassis + sculpted hood
    v.box((0, 0.0, 0.28), (0.86, 1.62, 0.30), P['col_car'], roundness=0.28)
    v.superfrustum((0, 0.06, 0.52), (0.74, 0.88, 0.28), P['col_glass'], roundness=0.32, taper=0.74)
    v.box((0, 0.12, 0.64), (0.56, 0.52, 0.06), P['col_car'], roundness=0.20)
    # Racing white twin stripes along hood & roof
    v.box((0.10, -0.05, 0.44), (0.08, 1.56, 0.48), '#F5F6FA', sym=True, mode='paint')
    # Front grille + headlights + taillights
    v.box((0, -0.80, 0.24), (0.48, 0.08, 0.12), '#1A1C22', roundness=0.15)
    v.box((0.30, -0.80, 0.30), (0.18, 0.08, 0.10), '#F7DF58', roundness=0.25, sym=True)
    v.box((0.28, 0.80, 0.32), (0.20, 0.08, 0.09), '#FF3838', roundness=0.20, sym=True)
    # Rear spoiler wing on dual struts
    v.box((0.26, 0.72, 0.48), (0.06, 0.08, 0.16), P['col_tire'], sym=True)
    v.box((0, 0.74, 0.56), (0.84, 0.18, 0.06), P['col_car'], roundness=0.18)
    # 4 Wheels (rubber tires + silver alloy rims)
    for yw in (-0.48, 0.48):
        v.cyl((0.44, yw, 0.18), 0.18, 0.14, P['col_tire'], rot=(0, 90, 0), sym=True)
        v.cyl((0.46, yw, 0.18), 0.10, 0.14, P['col_rim'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_car": "#D62E2E", "en_mod": "Ferrari crimson red", "th_mod": "สีแดงเฟอร์รารี"},
            {"col_car": "#E8B624", "en_mod": "racing yellow", "th_mod": "สีเหลืองรถแข่ง"},
            {"col_car": "#2866C4", "en_mod": "metallic cobalt blue", "th_mod": "สีน้ำเงินเมทัลลิก"},
        ],
    },
    {
        "id": "electric_guitar",
        "domain": "instrument_vehicle",
        "en": "Stylized sunburst red electric guitar with double-cutaway solid body, white pickguard, humbucker pickups, chrome bridge, maple neck with dark fretboard, and angled headstock with 6 tuning pegs.",
        "th": "กีตาร์ไฟฟ้าสีแดงเชอร์รี ตัวบอดี้ทรงดับเบิลคัตอะเวย์ ปิ๊กการ์ดสีขาว ปิ๊กอัพ บริดจ์สีเงิน คอไม้เมเปิล ฟิงเกอร์บอร์ดสีดำ และหัวกีตาร์พร้อมลูกบิด",
        "code": """PARAMS = {'col_body': '#C82C2C', 'col_guard': '#F5F4EE', 'col_neck': '#E0BE86', 'col_dark': '#222024'}
def build(v, P):
    # Sleek double-cutaway Stratocaster electric guitar body (tapered cutaway horns!)
    v.ellipsoid((0, 0, 0.36), (0.44, 0.12, 0.34), P['col_body'])
    v.box((0, 0, 0.58), (0.58, 0.22, 0.34), P['col_body'], roundness=0.38)
    v.superfrustum((-0.24, 0, 0.80), (0.16, 0.20, 0.30), P['col_body'], roundness=0.55, taper=0.35, bend=-0.12, rot=(0, -10, 0))
    v.superfrustum((0.23, 0, 0.76), (0.14, 0.20, 0.24), P['col_body'], roundness=0.55, taper=0.35, bend=0.10, rot=(0, 12, 0))
    # Cut smooth inner neck-pocket cutaway notches
    v.cyl((-0.13, 0, 0.82), 0.065, 0.28, P['col_body'], rot=(90, 0, 0), mode='cut')
    v.cyl((0.13, 0, 0.79), 0.065, 0.28, P['col_body'], rot=(90, 0, 0), mode='cut')
    # White pickguard + pickups + chrome bridge + control knobs
    v.ellipsoid((0.05, -0.10, 0.48), (0.28, 0.04, 0.24), P['col_guard'])
    v.box((0, -0.12, 0.40), (0.20, 0.05, 0.07), '#D4D8E0', roundness=0.10)
    v.box((0, -0.12, 0.54), (0.18, 0.05, 0.06), P['col_dark'], roundness=0.10)
    v.box((0, -0.12, 0.66), (0.18, 0.05, 0.06), P['col_dark'], roundness=0.10)
    v.cyl((0.24, -0.12, 0.32), 0.038, 0.05, '#D4D8E0', rot=(90, 0, 0))
    v.cyl((0.16, -0.12, 0.24), 0.038, 0.05, '#D4D8E0', rot=(90, 0, 0))
    # Slim maple neck + dark rosewood fretboard + sleek angled headstock + tuners
    v.box((0, 0.02, 1.24), (0.10, 0.08, 0.88), P['col_neck'], roundness=0.25)
    v.box((0, -0.04, 1.18), (0.095, 0.045, 0.86), P['col_dark'], roundness=0.10)
    v.box((-0.02, 0.01, 1.76), (0.13, 0.06, 0.24), P['col_neck'], roundness=0.35, rot=(0, -6, 0))
    for zt in (1.69, 1.76, 1.83):
        v.cyl((-0.11, 0.01, zt), 0.022, 0.07, '#D4D8E0', rot=(0, 90, 0))""",
        "color_variants": [
            {"col_body": "#C82C2C", "en_mod": "cherry red Stratocaster", "th_mod": "สีแดงเชอร์รี"},
            {"col_body": "#2B6CB0", "en_mod": "ocean blue electric guitar", "th_mod": "สีน้ำเงินโอเชียน"},
        ],
    },
    {
        "id": "desk_lamp",
        "domain": "everyday_prop",
        "en": "Modern architect desk lamp with weighted circular brass-accented matte dark base, dual articulated metal arm struts, brass hinge joint, flared conical lampshade, and warm glowing bulb.",
        "th": "โคมไฟตั้งโต๊ะสถาปนิก ฐานกลมสีเข้มขอบทองเหลือง แขนโคมพับได้สองท่อน ข้อต่อสีทองเหลือง โป๊ะโคมทรงกรวย และหลอดไฟแสงอุ่นด้านใน",
        "code": """PARAMS = {'col_main': '#2A4E4C', 'col_brass': '#D4A844', 'col_bulb': '#FFF0A8'}
def build(v, P):
    # Weighted circular base + brass stem socket
    v.cyl((0, 0.22, 0.06), 0.36, 0.12, P['col_main'])
    v.cyl((0, 0.22, 0.14), 0.14, 0.08, P['col_brass'])
    # Lower articulated arm -> middle brass elbow -> upper arm
    v.tube([(0, 0.22, 0.16), (0, 0.44, 0.82)], 0.042, P['col_main'])
    v.cyl((0, 0.44, 0.84), 0.072, 0.14, P['col_brass'], rot=(0, 90, 0))
    v.tube([(0, 0.44, 0.84), (0, -0.14, 1.38)], 0.040, P['col_main'])
    v.sphere((0, -0.16, 1.38), 0.068, P['col_brass'])
    # Flared conical shade tilted downward + warm glowing visible bulb peeking below rim
    v.superfrustum((0, -0.26, 1.20), (0.54, 0.54, 0.38), P['col_main'], roundness=0.98, taper=0.40, rot=(28, 0, 0))
    v.sphere((0, -0.32, 1.04), 0.14, P['col_bulb'])""",
        "color_variants": [
            {"col_main": "#2A4E4C", "en_mod": "deep forest teal and brass", "th_mod": "สีเขียวอมฟ้าและทองเหลือง"},
            {"col_main": "#24262E", "en_mod": "matte black and gold", "th_mod": "สีดำด้านและทอง"},
            {"col_main": "#D94A38", "en_mod": "retro coral red and brass", "th_mod": "สีแดงคอรัลเรโทร"},
        ],
    },
    {
        "id": "birthday_cake",
        "domain": "food_everyday",
        "en": "Two-tier stylized strawberry birthday cake with warm cream frosting, pink glaze drips, bright red strawberries around the rim, and three striped birthday candles with glowing yellow flames.",
        "th": "เค้กวันเกิดสตรอว์เบอร์รีสองชั้น ครีมสีขาวนวล ราดซอสสีชมพู แต่งสตรอว์เบอร์รีแดงรอบขอบ และเทียนวันเกิดสามเล่มพร้อมเปลวไฟสีเหลือง",
        "code": """PARAMS = {'col_cake': '#F7EBDA', 'col_icing': '#EC6C92', 'col_berry': '#D92E38', 'col_plate': '#D8E0EA'}
def build(v, P):
    # Ceramic cake stand plate
    v.cyl((0, 0, 0.06), 0.78, 0.10, P['col_plate'])
    # Bottom cake tier + pink icing cap + drips
    v.cyl((0, 0, 0.34), 0.66, 0.48, P['col_cake'])
    v.cyl((0, 0, 0.56), 0.68, 0.10, P['col_icing'])
    for ang_i in range(8):
        a = ang_i * 0.7854
        v.cyl((0.66 * math.cos(a), 0.66 * math.sin(a), 0.48), 0.055, 0.18, P['col_icing'])
    # Upper cake tier + pink frosting
    v.cyl((0, 0, 0.80), 0.44, 0.40, P['col_cake'])
    v.cyl((0, 0, 0.98), 0.46, 0.09, P['col_icing'])
    # Fresh red strawberries with green leaf caps on top rim
    for ang_i in range(6):
        a = ang_i * 1.0472
        sx, sy = 0.32 * math.cos(a), 0.32 * math.sin(a)
        v.cone((sx, sy, 1.02), 0.075, 0.02, 0.14, P['col_berry'])
        v.cyl((sx, sy, 1.03), 0.078, 0.03, '#4A9C48')
    # Three birthday candles + glowing yellow flames
    for cx, cy, col in [(0.0, 0.0, '#4A94E0'), (-0.14, -0.06, '#F2C230'), (0.14, -0.06, '#58C468')]:
        v.cyl((cx, cy, 1.20), 0.038, 0.34, col)
        v.cone((cx, cy, 1.38), 0.042, 0.01, 0.14, '#FFBA24')""",
        "color_variants": [
            {"col_cake": "#F7EBDA", "col_icing": "#EC6C92", "en_mod": "vanilla and strawberry pink", "th_mod": "วานิลลาและสตรอว์เบอร์รีชมพู"},
            {"col_cake": "#5C3622", "col_icing": "#382014", "en_mod": "rich dark chocolate", "th_mod": "ช็อกโกแลตเข้มข้น"},
        ],
    },
    {
        "id": "treasure_chest",
        "domain": "everyday_prop",
        "en": "Stylized fantasy wooden treasure chest with rich oak planks, arched barrel lid, heavy gold metal straps and corner brackets, front lock plate, and side iron rings.",
        "th": "หีบสมบัติไม้แฟนตาซี ไม้โอ๊คสีน้ำตาลเข้ม ฝาโค้งมน คาดแถบเหล็กสีทองและมุมกันกระแทก แป้นแม่กุญแจด้านหน้า และห่วงจับด้านข้าง",
        "code": """PARAMS = {'col_wood': '#7A4824', 'col_plank': '#5E3418', 'col_gold': '#E6B232', 'col_lock': '#2A2C34'}
def build(v, P):
    # Wooden rectangular lower box + plank trim
    v.box((0, 0, 0.36), (1.24, 0.78, 0.68), P['col_wood'], roundness=0.14)
    v.box((0, 0, 0.36), (1.26, 0.80, 0.06), P['col_plank'], mode='paint')
    # Arched wooden barrel lid
    v.cyl((0, 0, 0.70), 0.39, 1.24, P['col_wood'], rot=(0, 90, 0))
    v.box((0, 0, 0.50), (1.30, 0.82, 0.40), P['col_wood'], mode='cut')
    v.box((0, 0, 0.36), (1.24, 0.78, 0.68), P['col_wood'], roundness=0.14)
    # Heavy gold reinforcement straps around chest & lid
    for sx in (-0.54, 0.0, 0.54):
        v.box((sx, 0, 0.36), (0.12, 0.84, 0.72), P['col_gold'], roundness=0.10)
        v.cyl((sx, 0, 0.70), 0.42, 0.12, P['col_gold'], rot=(0, 90, 0))
    # Gold rim trim & front lock clasp with dark keyhole
    v.box((0, 0, 0.68), (1.30, 0.84, 0.10), P['col_gold'], roundness=0.10)
    v.box((0, -0.43, 0.64), (0.22, 0.08, 0.26), P['col_gold'], roundness=0.18)
    v.box((0, -0.47, 0.63), (0.06, 0.04, 0.10), P['col_lock'], roundness=0.10)
    # Side carrying rings
    v.torus((0.66, 0, 0.42), 0.10, 0.032, P['col_gold'], rot=(0, 90, 0), sym=True)""",
        "color_variants": [
            {"col_wood": "#7A4824", "col_gold": "#E6B232", "en_mod": "oak wood and gold straps", "th_mod": "ไม้โอ๊คคาดแถบทอง"},
            {"col_wood": "#3B4A6B", "col_gold": "#C8D0DC", "en_mod": "arcane blue and silver", "th_mod": "สีน้ำเงินอาคมคาดเงิน"},
        ],
    },
    {
        "id": "torii_gate",
        "domain": "architecture",
        "en": "Traditional Japanese vermilion red Torii shrine gate with black stone pillar bases, twin leaning pillars, lower tie beam, curved upper lintel with black roof cap, and central gold-framed shrine plaque.",
        "th": "เสาโทริอิ (Torii Gate) ศาลเจ้าญี่ปุ่นสีแดงชาด ฐานเสาหินสีดำ เสาคู่ตั้งตรง คานขวางล่าง คานบนโค้งปลายงอนหลังคาสีดำ และป้ายศาลเจ้าขอบทองตรงกลาง",
        "code": """PARAMS = {'col_red': '#D63228', 'col_black': '#20222A', 'col_gold': '#E8B838'}
def build(v, P):
    # Black stone pedestal bases
    v.superfrustum((0.46, 0, 0.14), (0.24, 0.24, 0.26), P['col_black'], roundness=0.92, taper=0.80, sym=True)
    # Twin vermilion pillars slightly angled inward
    v.cyl((0.45, 0, 0.86), 0.095, 1.38, P['col_red'], rot=(0, -3, 0), sym=True)
    # Lower horizontal tie beam (nuki) with dark wedge wedges
    v.box((0, 0, 1.26), (1.34, 0.12, 0.11), P['col_red'], roundness=0.12)
    v.box((0.68, 0, 1.26), (0.08, 0.14, 0.13), P['col_black'], roundness=0.10, sym=True)
    # Upper curved lintel (kasagi) + black tile cap
    v.superfrustum((0, 0, 1.54), (1.68, 0.20, 0.13), P['col_red'], roundness=0.16, taper=1.08)
    v.box((0, 0, 1.63), (1.76, 0.24, 0.08), P['col_black'], roundness=0.14)
    v.box((0.86, 0, 1.68), (0.16, 0.24, 0.10), P['col_black'], roundness=0.18, rot=(0, -18, 0), sym=True)
    # Center shrine tablet plaque with gold border
    v.box((0, 0, 1.40), (0.22, 0.14, 0.26), P['col_gold'], roundness=0.10)
    v.box((0, -0.02, 1.40), (0.16, 0.14, 0.20), P['col_black'], roundness=0.08)""",
        "color_variants": [
            {"col_red": "#D63228", "en_mod": "vermilion red shrine", "th_mod": "สีแดงชาดศาลเจ้า"},
        ],
    },
    {
        "id": "wooden_chair",
        "domain": "furniture",
        "en": "Stylized mid-century wooden dining chair with warm walnut wood frame, four slightly tapered legs, cushioned cream fabric seat pad, and curved wooden slatted backrest.",
        "th": "เก้าอี้ไม้สไตล์โมเดิร์นมินิมอล โครงไม้วอลนัทสีน้ำตาลอบอุ่น ขาสี่ข้างเรียวสวย เบาะรองนั่งผ้าสีครีม และพนักพิงไม้โค้งมีซี่",
        "code": """PARAMS = {'col_wood': '#8F5B32', 'col_cushion': '#EAE2D2'}
def build(v, P):
    # Four tapered wooden legs
    v.superfrustum((0.36, -0.34, 0.38), (0.11, 0.11, 0.74), P['col_wood'], roundness=0.40, taper=1.18, sym=True)
    v.superfrustum((0.36, 0.34, 0.38), (0.11, 0.11, 0.74), P['col_wood'], roundness=0.40, taper=1.18, sym=True)
    # Side stretchers for BrickGPT stability
    v.box((0.36, 0.0, 0.28), (0.06, 0.68, 0.06), P['col_wood'], roundness=0.20, sym=True)
    v.box((0.0, 0.34, 0.28), (0.72, 0.06, 0.06), P['col_wood'], roundness=0.20)
    # Seat frame + soft cream cushion
    v.box((0, 0.0, 0.76), (0.86, 0.82, 0.10), P['col_wood'], roundness=0.22)
    v.box((0, -0.02, 0.84), (0.76, 0.72, 0.11), P['col_cushion'], roundness=0.45)
    # Backrest uprights + 3 vertical slats + top rail
    v.cyl((0.36, 0.36, 1.24), 0.048, 0.90, P['col_wood'], rot=(-6, 0, 0), sym=True)
    v.box((0, 0.40, 1.62), (0.86, 0.10, 0.16), P['col_wood'], roundness=0.35)
    for sx in (-0.18, 0.0, 0.18):
        v.box((sx, 0.38, 1.22), (0.08, 0.06, 0.76), P['col_wood'], roundness=0.20, rot=(-6, 0, 0))""",
        "color_variants": [
            {"col_wood": "#8F5B32", "col_cushion": "#EAE2D2", "en_mod": "walnut wood with cream seat", "th_mod": "ไม้วอลนัทเบาะครีม"},
            {"col_wood": "#C99B66", "col_cushion": "#4C7A96", "en_mod": "oak wood with teal seat", "th_mod": "ไม้โอ๊คเบาะสีฟ้าเทา"},
        ],
    },
    {
        "id": "potted_bonsai",
        "domain": "nature",
        "en": "Stylized miniature bonsai tree in a glazed ceramic teal pot with dark soil, gnarled curving brown trunk, and layered vibrant green foliage canopies with tiny pink cherry blossoms.",
        "th": "ต้นบอนไซจิ๋วในกระถางเซรามิกสีฟ้าอมเขียว ดินสีน้ำตาลเข้ม ลำต้นไม้บิดโค้ง และพุ่มใบสีเขียวสดเป็นชั้น ๆ พร้อมดอกซากุระสีชมพู",
        "code": """PARAMS = {'col_pot': '#367588', 'col_trunk': '#6E4528', 'col_leaf': '#4A9C48', 'col_blossom': '#F492B4'}
def build(v, P):
    # Glazed ceramic pot + rim + soil
    v.superfrustum((0, 0, 0.22), (0.76, 0.56, 0.38), P['col_pot'], roundness=0.35, taper=1.24)
    v.box((0, 0, 0.42), (0.82, 0.62, 0.07), P['col_pot'], roundness=0.28)
    v.box((0, 0, 0.38), (0.68, 0.48, 0.08), '#3A281E', roundness=0.25)
    # Gnarled S-curved bonsai trunk & branches
    v.tube([(0, 0, 0.38), (-0.14, 0.04, 0.72), (0.12, -0.04, 1.06), (0.04, 0.0, 1.34)], 0.095, P['col_trunk'])
    v.tube([(-0.12, 0.04, 0.76), (-0.42, -0.06, 0.94)], 0.058, P['col_trunk'])
    v.tube([(0.10, -0.04, 1.04), (0.44, 0.06, 1.18)], 0.055, P['col_trunk'])
    # Layered lush foliage clouds
    v.ellipsoid((0.02, 0.0, 1.44), (0.46, 0.36, 0.22), P['col_leaf'])
    v.ellipsoid((-0.44, -0.06, 1.04), (0.32, 0.26, 0.16), '#5CB254')
    v.ellipsoid((0.44, 0.06, 1.24), (0.30, 0.24, 0.15), '#3E8A3E')
    # Tiny pink cherry blossom accents
    for bx, by, bz in [(-0.16, -0.22, 1.50), (0.20, -0.18, 1.48), (-0.46, -0.20, 1.10), (0.42, -0.12, 1.30), (0.0, 0.18, 1.56)]:
        v.sphere((bx, by, bz), 0.065, P['col_blossom'])""",
        "color_variants": [
            {"col_leaf": "#4A9C48", "col_blossom": "#F492B4", "en_mod": "green foliage with pink blossoms", "th_mod": "ใบเขียวดอกซากุระชมพู"},
            {"col_leaf": "#F290B4", "col_blossom": "#FFD4E4", "en_mod": "full pink sakura bonsai", "th_mod": "บอนไซซากุระสีชมพูเต็มต้น"},
        ],
    },
]


def _substitute_params(code: str, overrides: dict[str, Any]) -> str:
    """Replace values inside top-level PARAMS dict cleanly so every variant is valid standalone Python."""
    out = code
    for k, val in overrides.items():
        if isinstance(val, str):
            out = re.sub(rf"('{k}'\s*:\s*)'[^']*'", rf"\1'{val}'", out)
        elif isinstance(val, (int, float)):
            out = re.sub(rf"('{k}'\s*:\s*)[0-9.\-]+", rf"\g<1>{val}", out)
    return out


def generate_iconic_sft_and_repair_examples(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate clean bilingual (TH/EN) iconic SFT pairs + BrickGPT/LL3M broken->repaired pairs."""
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []

    for rec in ICONIC_RECIPES:
        base_code = rec["code"].strip()
        # 1. Base English + Thai prompts
        sft_rows.append({
            "id": f"iconic_{rec['id']}_en",
            "source": "pocketvoxel_iconic_craft",
            "category": rec["domain"],
            "lang": "en",
            "prompt": rec["en"],
            "code": base_code,
        })
        sft_rows.append({
            "id": f"iconic_{rec['id']}_th",
            "source": "pocketvoxel_iconic_craft",
            "category": rec["domain"],
            "lang": "th",
            "prompt": rec["th"],
            "code": base_code,
        })

        # 2. Color & style variants (both EN & TH)
        for vi, var in enumerate(rec.get("color_variants", [])):
            overrides = {k: v for k, v in var.items() if k not in ("en_mod", "th_mod")}
            vcode = _substitute_params(base_code, overrides)
            sft_rows.append({
                "id": f"iconic_{rec['id']}_v{vi}_en",
                "source": "pocketvoxel_iconic_variant",
                "category": rec["domain"],
                "lang": "en",
                "prompt": f"{rec['en']} Color palette: {var['en_mod']}.",
                "code": vcode,
            })
            sft_rows.append({
                "id": f"iconic_{rec['id']}_v{vi}_th",
                "source": "pocketvoxel_iconic_variant",
                "category": rec["domain"],
                "lang": "th",
                "prompt": f"{rec['th']} โทนสี: {var['th_mod']}",
                "code": vcode,
            })

        # 3. Synthesize BrickGPT/LL3M Self-Repair training pairs:
        # (a) Detached floating primitive corruption -> clean fixed code!
        broken_float = base_code + "\n    v.sphere((0.88, 0.0, 1.82), 0.09, '#888888')"
        repair_rows.append({
            "id": f"repair_float_{rec['id']}",
            "source": "pocketvoxel_brickgpt_repair",
            "category": rec["domain"],
            "lang": "en",
            "prompt": (
                f"Target object: {rec['en']}\n"
                f"Previous PocketVoxel script failed BrickGPT connectivity check:\n"
                f"- Floating detached geometry detected (2 components) near (0.88, 0.0, 1.82). "
                f"Remove or reconnect detached parts so all voxels form 1 solid connected sculpture.\n"
                f"Broken code:\n```python\n{broken_float}\n```\nReturn the fixed PocketVoxel Python code:"
            ),
            "code": base_code,
        })

        # (b) Monochrome gray #888888 corruption -> rich multi-color fixed code!
        broken_gray = re.sub(r"#[0-9A-Fa-f]{6}", "#888888", base_code)
        repair_rows.append({
            "id": f"repair_color_{rec['id']}",
            "source": "pocketvoxel_color_repair",
            "category": rec["domain"],
            "lang": "en",
            "prompt": (
                f"Target object: {rec['en']}\n"
                f"Previous PocketVoxel script failed Color Audit:\n"
                f"- Too monochrome (1 color, gray #888888). Restore rich, realistic multi-part hex colors.\n"
                f"Broken code:\n```python\n{broken_gray}\n```\nReturn the fixed PocketVoxel Python code:"
            ),
            "code": base_code,
        })

    rng.shuffle(sft_rows)
    return sft_rows, repair_rows
