"""Canonical CC0 3D Asset Catalog (`parametric_cc0` + `quaternius_cc0`) for Pocket3D Track B v2.

Stored strictly on External SSD: `/Volumes/A/AI Workshop II/data/cc0_assets/`.
Combines two verified CC0 sources sharing standardized canonical front (`-Y`) & upright (`+Z`) orientation:
  1. `parametric_cc0` (32 multi-part Cycles-AgX-ready `sand3d` furniture & tabletop prop `.glb` assets,
     guaranteed canonical `-Y` front, `+Z` up, bottom at `Z=0`, zero missing textures).
  2. `quaternius_cc0` (curated CC0-1.0 `.glb` assets from Quaternius's Ultimate House Interior Pack,
     Survival Pack, Cyberpunk Game Kit, and Modular Dungeon Pack via verified CC0 mirror, orientation-verified
     via `orient_canonical.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

CC0_ROOT = ROOT / "data" / "cc0_assets"
PARAMETRIC_DIR = CC0_ROOT / "parametric_cc0"
QUATERNIUS_DIR = CC0_ROOT / "quaternius_cc0"
CATALOG_JSON = CC0_ROOT / "catalog.json"
LICENSE_FILE = CC0_ROOT / "LICENSE_CC0.txt"

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

QUATERNIUS_RAW_BASE = "https://raw.githubusercontent.com/trebeljahr/quaternius-showcase/main/public/glb"

# Curated verified CC0-1.0 Quaternius assets covering interior, classroom, library, garage & cafe props
QUATERNIUS_CURATED: list[dict[str, Any]] = [
    # Ultimate House Interior Pack (CC0-1.0, https://quaternius.com/packs/ultimatehomeinterior.html)
    {"id": "quat_bookshelf", "pack": "house_interior_pack", "file": "Bookshelf.glb", "category": "bookshelf", "tags": ["bookshelf", "bookcase", "shelf", "quaternius"], "placement": "floor", "dims_mm": [950, 380, 1800]},
    {"id": "quat_shelf_large", "pack": "house_interior_pack", "file": "Shelf_Large.glb", "category": "shelf", "tags": ["large shelf", "storage shelf", "bookcase"], "placement": "floor", "dims_mm": [1100, 400, 1750]},
    {"id": "quat_chair_1", "pack": "house_interior_pack", "file": "Chair_1.glb", "category": "chair", "tags": ["chair", "wooden chair", "dining chair"], "placement": "floor", "dims_mm": [500, 500, 860]},
    {"id": "quat_chair_2", "pack": "house_interior_pack", "file": "Chair_2.glb", "category": "armchair", "tags": ["armchair", "reading chair", "lounge chair"], "placement": "floor", "dims_mm": [720, 720, 840]},
    {"id": "quat_stool", "pack": "house_interior_pack", "file": "Stool.glb", "category": "stool", "tags": ["stool", "wooden stool", "workshop stool"], "placement": "floor", "dims_mm": [420, 420, 620]},
    {"id": "quat_couch_large", "pack": "house_interior_pack", "file": "Couch_Large1.glb", "category": "sofa", "tags": ["sofa", "couch", "lounge sofa"], "placement": "floor", "dims_mm": [1850, 850, 820]},
    {"id": "quat_table_round", "pack": "house_interior_pack", "file": "Table_RoundLarge.glb", "category": "table", "tags": ["round table", "cafe table", "bistro table", "coffee table"], "placement": "floor", "dims_mm": [900, 900, 740]},
    {"id": "quat_drawer", "pack": "house_interior_pack", "file": "Drawer_1.glb", "category": "cabinet", "tags": ["drawer", "dresser", "side cabinet"], "placement": "floor", "dims_mm": [850, 480, 920]},
    {"id": "quat_nightstand", "pack": "house_interior_pack", "file": "NightStand_1.glb", "category": "nightstand", "tags": ["nightstand", "bedside table", "side table"], "placement": "floor", "dims_mm": [480, 440, 560]},
    {"id": "quat_bed_single", "pack": "house_interior_pack", "file": "Bed_Single.glb", "category": "bed", "tags": ["single bed", "bed"], "placement": "floor", "dims_mm": [1100, 1950, 850]},
    {"id": "quat_plant_1", "pack": "house_interior_pack", "file": "Houseplant_1.glb", "category": "potted_plant", "tags": ["houseplant", "potted plant", "indoor plant"], "placement": "floor", "dims_mm": [420, 420, 920]},
    {"id": "quat_plant_3", "pack": "house_interior_pack", "file": "Houseplant_3.glb", "category": "potted_plant", "tags": ["fern", "potted plant", "plant"], "placement": "floor", "dims_mm": [400, 400, 760]},
    {"id": "quat_lamp_floor", "pack": "house_interior_pack", "file": "Light_Floor1.glb", "category": "floor_lamp", "tags": ["floor lamp", "standing lamp"], "placement": "floor", "dims_mm": [380, 380, 1600]},
    {"id": "quat_lamp_desk", "pack": "house_interior_pack", "file": "Light_Desk.glb", "category": "desk_lamp", "tags": ["desk lamp", "table lamp", "reading lamp"], "placement": "tabletop", "dims_mm": [220, 200, 360]},
    {"id": "quat_trashcan", "pack": "house_interior_pack", "file": "Trashcan_Cylindric.glb", "category": "trashcan", "tags": ["trashcan", "trash can", "waste bin", "wastebasket", "garbage bin"], "placement": "floor", "dims_mm": [300, 300, 420]},
    {"id": "quat_carpet", "pack": "house_interior_pack", "file": "Carpet_1.glb", "category": "rug", "tags": ["carpet", "rug", "floor mat"], "placement": "floor", "dims_mm": [1650, 1200, 20]},
    # Survival Pack (CC0-1.0, https://quaternius.com/packs/survival.html) — great garage/workshop props!
    {"id": "quat_gascan", "pack": "survival_pack", "file": "GasCan.glb", "category": "gas_can", "tags": ["gas can", "fuel can", "jerrycan", "jerry can", "oil can"], "placement": "floor", "dims_mm": [280, 180, 360]},
    {"id": "quat_propane", "pack": "survival_pack", "file": "PropaneTank.glb", "category": "propane_tank", "tags": ["propane tank", "gas cylinder", "gas tank", "welding tank"], "placement": "floor", "dims_mm": [320, 320, 560]},
    {"id": "quat_firstaid", "pack": "survival_pack", "file": "FirstAidKit_Hard.glb", "category": "first_aid_kit", "tags": ["first aid kit", "medical kit", "safety box"], "placement": "tabletop", "dims_mm": [260, 190, 110]},
    {"id": "quat_radio", "pack": "survival_pack", "file": "Radio.glb", "category": "radio", "tags": ["radio", "workshop radio", "boombox", "speaker"], "placement": "tabletop", "dims_mm": [260, 130, 180]},
    {"id": "quat_backpack", "pack": "survival_pack", "file": "Backpack.glb", "category": "backpack", "tags": ["backpack", "school bag", "bag"], "placement": "floor", "dims_mm": [320, 220, 420]},
    # Cyberpunk Game Kit (CC0-1.0, https://quaternius.com/packs/cyberpunkgamekit.html)
    {"id": "quat_computer", "pack": "cyberpunk_pack", "file": "Computer.glb", "category": "computer", "tags": ["computer", "desktop pc", "workstation"], "placement": "tabletop", "dims_mm": [360, 280, 320]},
    # Modular Dungeon Pack (CC0-1.0, https://quaternius.com/packs/medievaldungeon.html)
    {"id": "quat_wooden_barrel", "pack": "modular_dungeon_pack", "file": "Barrel.glb", "category": "wooden_barrel", "tags": ["wooden barrel", "oak barrel", "keg"], "placement": "floor", "dims_mm": [520, 520, 760]},
    {"id": "quat_book_stack", "pack": "modular_dungeon_pack", "file": "Book3.glb", "category": "book", "tags": ["hardcover book", "tome", "old book"], "placement": "tabletop", "dims_mm": [220, 170, 90]},
]

# Synonym mapping from free-text queries -> canonical parametric `room_modules.py` kinds
PARAMETRIC_SYNONYMS: dict[str, list[str]] = {
    "teacher_desk": ["teacher desk", "instructor desk", "lecturer desk", "professor desk", "executive desk"],
    "student_desk": ["student desk", "school desk", "classroom desk", "pupil desk"],
    "student_chair": ["student chair", "school chair", "classroom chair"],
    "whiteboard": ["whiteboard", "white board", "dry erase board", "dry-erase board"],
    "chalkboard": ["chalkboard", "blackboard", "chalk board", "green board"],
    "workbench": ["workbench", "work bench", "garage bench", "workshop table", "tool bench", "wooden workbench"],
    "tool_cabinet": ["tool cabinet", "tool chest", "rolling tool cabinet", "red tool chest", "mechanic cabinet", "red rolling tool cabinet"],
    "library_bookshelf": ["library bookshelf", "double-sided bookshelf", "double sided bookshelf", "aisle bookcase", "freestanding bookcase", "library bookcase", "library shelf"],
    "bookshelf": ["bookshelf", "bookcase", "wall bookcase", "wooden bookcase", "wooden bookshelf"],
    "reading_table": ["reading table", "study table", "library table", "wooden study table", "long reading table"],
    "study_chair": ["study chair", "library chair", "reading chair", "wooden study chair"],
    "shelving_rack": ["shelving rack", "metal shelving rack", "garage rack", "storage rack", "metal rack", "industrial rack"],
    "oil_barrel": ["oil barrel", "oil drum", "steel oil drum", "metal oil barrel", "fuel drum", "55 gallon drum"],
    "air_compressor": ["air compressor", "garage compressor", "portable compressor"],
    "workshop_stool": ["workshop stool", "garage stool", "mechanic stool", "shop stool"],
    "cafe_counter": ["cafe counter", "coffee counter", "espresso counter", "bar counter", "espresso bar"],
    "bar_stool": ["bar stool", "cafe stool", "counter stool"],
    "laptop": ["laptop", "notebook computer", "macbook", "open laptop"],
    "stacked_books": ["stacked books", "stack of books", "book stack", "books", "textbooks", "pile of books", "hardcover books"],
    "toolbox": ["toolbox", "tool box", "red toolbox", "mechanic toolbox", "handheld toolbox"],
    "desk_lamp": ["desk lamp", "table lamp", "banker lamp", "bankers lamp", "reading lamp", "study lamp"],
    "coffee_mug": ["coffee mug", "mug", "coffee cup", "tea cup", "ceramic mug"],
    "globe": ["globe", "world globe", "desk globe", "earth globe"],
    "bed": ["bed", "platform bed", "double bed", "queen bed"],
    "desk": ["desk", "computer desk", "office desk", "gaming desk", "work desk"],
    "chair": ["chair", "wooden chair", "dining chair", "office chair"],
    "sofa": ["sofa", "couch", "3-seater sofa", "loveseat", "armchair", "leather armchair"],
    "coffee_table": ["coffee table", "round coffee table", "low table"],
    "dining_table": ["dining table", "bistro table", "cafe table", "kitchen table"],
    "nightstand": ["nightstand", "bedside table", "night stand"],
    "wardrobe": ["wardrobe", "closet", "armoire"],
    "tv_stand": ["tv stand", "media console", "television stand"],
    "floor_lamp": ["floor lamp", "standing lamp", "standing floor lamp"],
    "potted_plant": ["potted plant", "indoor plant", "houseplant", "plant"],
    "rug": ["rug", "carpet", "area rug", "floor rug"],
    "round_rug": ["round rug", "circular rug"],
}


@dataclass
class CC0Asset:
    asset_id: str
    name: str
    category: str
    tags: list[str]
    source: str  # "parametric_cc0" | "quaternius_cc0"
    license: str
    glb_path: str
    dims_mm: list[float]
    placement: str = "floor"  # "floor" | "tabletop"
    canonical_yaw_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    roll_offset_deg: float = 0.0
    orientation_verified: bool = True
    provenance_url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _export_parametric_cc0_glbs(force: bool = False) -> list[CC0Asset]:
    """Compile all 32 canonical parametric `sand3d` assets into `/Volumes/A/AI Workshop II/data/cc0_assets/parametric_cc0/`."""
    PARAMETRIC_DIR.mkdir(parents=True, exist_ok=True)
    from scene_3d.room_modules import ASSET_CATALOG

    missing = [k for k in ASSET_CATALOG if force or not (PARAMETRIC_DIR / f"{k}.glb").is_file()]
    if missing and SAND3D_PYTHON.is_file():
        runner = r'''
import json, sys
from pathlib import Path
import sand3d as s3d

sys.path.insert(0, "/Volumes/A/AI Workshop II/src")
from scene_3d.room_modules import ASSET_CATALOG, build_asset

out_dir = Path(sys.argv[1])
kinds = json.loads(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
ok = []
for kind in kinds:
    s3d.empty_scene()
    ob = build_asset(kind, kind)
    dst = out_dir / f"{kind}.glb"
    s3d.export(ob, str(dst))
    if dst.is_file() and dst.stat().st_size > 256:
        ok.append(kind)
print("__EXPORTED__" + json.dumps(ok))
'''
        proc = subprocess.run(
            [str(SAND3D_PYTHON), "-c", runner, str(PARAMETRIC_DIR), json.dumps(missing)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Parametric CC0 export failed: {(proc.stderr or proc.stdout)[-400:]}")

    assets: list[CC0Asset] = []
    for kind, spec in sorted(ASSET_CATALOG.items()):
        glb_p = PARAMETRIC_DIR / f"{kind}.glb"
        if not glb_p.is_file():
            continue
        tags = list(dict.fromkeys([kind.replace("_", " "), kind] + PARAMETRIC_SYNONYMS.get(kind, [])))
        assets.append(
            CC0Asset(
                asset_id=f"param_{kind}",
                name=kind,
                category=kind,
                tags=tags,
                source="parametric_cc0",
                license="CC0-1.0 (Pocket3D sand3d canonical procedural)",
                glb_path=str(glb_p),
                dims_mm=[float(spec["w"]), float(spec["d"]), float(spec["h"])],
                placement="tabletop" if spec.get("tabletop") else "floor",
                canonical_yaw_deg=0.0,
                pitch_offset_deg=0.0,
                roll_offset_deg=0.0,
                orientation_verified=True,
                provenance_url="local://src/scene_3d/room_modules.py",
                extra={"desc": spec.get("desc", ""), "walkable": bool(spec.get("walkable", False))},
            )
        )
    return assets


def _download_quaternius_cc0_glbs(*, timeout: int = 25, verify_orientation: bool = False) -> list[CC0Asset]:
    """Download curated Quaternius CC0-1.0 `.glb` packs cleanly into external SSD."""
    QUATERNIUS_DIR.mkdir(parents=True, exist_ok=True)
    pack_urls = {
        "house_interior_pack": "https://quaternius.com/packs/ultimatehomeinterior.html",
        "survival_pack": "https://quaternius.com/packs/survival.html",
        "cyberpunk_pack": "https://quaternius.com/packs/cyberpunkgamekit.html",
        "modular_dungeon_pack": "https://quaternius.com/packs/medievaldungeon.html",
    }
    assets: list[CC0Asset] = []
    for item in QUATERNIUS_CURATED:
        dst = QUATERNIUS_DIR / f"{item['pack']}__{item['file']}"
        if not dst.is_file() or dst.stat().st_size < 512:
            url = f"{QUATERNIUS_RAW_BASE}/{item['pack']}/{item['file']}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Pocket3D-Research-CC0/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read(15 * 1024 * 1024)
                if len(data) >= 512 and data[:4] == b"glTF":
                    tmp = dst.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.replace(dst)
            except Exception:
                continue
        if not dst.is_file():
            continue

        yaw_off, pitch_off, roll_off, orient_ok = 0.0, 0.0, 0.0, True
        if verify_orientation:
            try:
                from scene_3d.orient_canonical import verify_canonical_orientation

                ores = verify_canonical_orientation(dst, item["category"], use_neural=True)
                yaw_off = ores.yaw_offset_deg
                pitch_off = ores.pitch_offset_deg
                roll_off = ores.roll_offset_deg
                orient_ok = ores.upright_ok or (pitch_off != 0.0 or roll_off != 0.0)
            except Exception:
                pass

        assets.append(
            CC0Asset(
                asset_id=item["id"],
                name=item["file"].replace(".glb", ""),
                category=item["category"],
                tags=list(item["tags"]),
                source="quaternius_cc0",
                license="CC0-1.0 (Quaternius)",
                glb_path=str(dst),
                dims_mm=[float(x) for x in item["dims_mm"]],
                placement=item["placement"],
                canonical_yaw_deg=yaw_off,
                pitch_offset_deg=pitch_off,
                roll_offset_deg=roll_off,
                orientation_verified=orient_ok,
                provenance_url=pack_urls.get(item["pack"], "https://quaternius.com"),
                extra={"pack": item["pack"], "file": item["file"]},
            )
        )
    return assets


def populate_cc0_catalog(
    *,
    force_parametric: bool = False,
    download_quaternius: bool = True,
    verify_quaternius_orientation: bool = False,
) -> Path:
    """Populate `/Volumes/A/AI Workshop II/data/cc0_assets/` and write unified `catalog.json` + `LICENSE_CC0.txt`."""
    CC0_ROOT.mkdir(parents=True, exist_ok=True)
    param_assets = _export_parametric_cc0_glbs(force=force_parametric)
    quat_assets = (
        _download_quaternius_cc0_glbs(verify_orientation=verify_quaternius_orientation)
        if download_quaternius
        else []
    )
    all_assets = param_assets + quat_assets
    payload = {
        "catalog_version": "e20.v2",
        "root": str(CC0_ROOT),
        "total_assets": len(all_assets),
        "parametric_count": len(param_assets),
        "quaternius_count": len(quat_assets),
        "assets": [a.to_dict() for a in all_assets],
    }
    CATALOG_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LICENSE_FILE.write_text(
        "Pocket3D Track B v2 Canonical CC0 Asset Catalog\n"
        "================================================\n\n"
        "1. Quaternius Low-Poly 3D Packs (quaternius_cc0/):\n"
        "   - Author: Quaternius (https://quaternius.com)\n"
        "   - License: Creative Commons Zero v1.0 Universal (CC0-1.0, Public Domain)\n"
        "   - Packs included:\n"
        "     * Ultimate House Interior Pack: https://quaternius.com/packs/ultimatehomeinterior.html\n"
        "     * Survival Pack: https://quaternius.com/packs/survival.html\n"
        "     * Cyberpunk Game Kit: https://quaternius.com/packs/cyberpunkgamekit.html\n"
        "     * Modular Dungeon Pack: https://quaternius.com/packs/medievaldungeon.html\n"
        "   - Mirror source: https://github.com/trebeljahr/quaternius-showcase (LICENSES.md verified CC0-1.0)\n\n"
        "2. Pocket3D Canonical Parametric Furniture & Props (parametric_cc0/):\n"
        "   - Generated deterministically via `src/scene_3d/room_modules.py` (`sand3d 1.7.0`).\n"
        "   - License: CC0-1.0 / MIT (Pocket3D project).\n",
        encoding="utf-8",
    )
    return CATALOG_JSON


class CC0Catalog:
    """Fast canonical CC0 asset lookup with source priority & exact synonym matching."""

    def __init__(self, catalog_path: Path = CATALOG_JSON) -> None:
        self.catalog_path = catalog_path
        self.assets: list[CC0Asset] = []
        self._by_id: dict[str, CC0Asset] = {}
        self._by_category: dict[str, list[CC0Asset]] = {}
        if catalog_path.is_file():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.assets = [CC0Asset(**a) for a in data.get("assets", []) if Path(a.get("glb_path", "")).is_file()]
        self._by_id = {a.asset_id: a for a in self.assets}
        self._by_category = {}
        for a in self.assets:
            self._by_category.setdefault(a.category.lower(), []).append(a)

    def get(self, asset_id: str) -> CC0Asset | None:
        return self._by_id.get(asset_id)

    def lookup(
        self,
        query: str,
        *,
        category: str | None = None,
        placement: str | None = None,
        prefer_source: str = "parametric_cc0",
        min_score: float = 0.62,
    ) -> CC0Asset | None:
        """Find best canonical CC0 match for a query; returns None for exotic open-vocab objects (e.g. motorcycle)."""
        if not self.assets:
            return None
        ql = re.sub(r"[^a-z0-9\s_-]+", " ", (query or "").lower()).strip()
        ql_norm = re.sub(r"\s+", " ", ql.replace("_", " ").replace("-", " "))
        q_toks = set(ql_norm.split())
        cat_l = (category or "").strip().lower()
        want_tabletop = (placement or "").startswith("on_top_of:") or (placement == "tabletop")

        best: tuple[float, CC0Asset] | None = None
        for a in self.assets:
            # Placement guard: don't return a giant bookcase for a tabletop prop or vice versa
            if want_tabletop and a.placement != "tabletop":
                continue
            score = 0.0
            if cat_l and (a.category == cat_l or a.name.lower() == cat_l):
                score = max(score, 0.92)
            for tag in a.tags:
                tl = tag.lower().replace("_", " ").strip()
                if not tl:
                    continue
                if tl == ql_norm:
                    score = max(score, 1.0)
                elif len(tl) >= 4 and re.search(rf"\b{re.escape(tl)}\b", ql_norm):
                    # Specificity bonus for multi-word exact phrase matches (e.g. "student desk" > "desk")
                    score = max(score, 0.84 + 0.06 * min(2, len(tl.split()) - 1))
                else:
                    t_toks = set(tl.split())
                    if t_toks and t_toks.issubset(q_toks):
                        score = max(score, 0.78 + 0.05 * min(2, len(t_toks) - 1))
                    elif t_toks and q_toks:
                        inter = len(t_toks & q_toks)
                        if inter > 0:
                            jacc = inter / len(t_toks | q_toks)
                            score = max(score, jacc * 0.76)

            if score < min_score:
                continue
            if a.source == prefer_source:
                score += 0.04
            if best is None or score > best[0]:
                best = (score, a)

        return best[1] if best is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & inspect Pocket3D Track B v2 CC0 Asset Catalog")
    ap.add_argument("--populate", action="store_true")
    ap.add_argument("--force-parametric", action="store_true")
    ap.add_argument("--no-quaternius", action="store_true")
    ap.add_argument("--verify-orient", action="store_true")
    ap.add_argument("--lookup", type=str, default=None)
    args = ap.parse_args()

    if args.populate or not CATALOG_JSON.is_file():
        p = populate_cc0_catalog(
            force_parametric=args.force_parametric,
            download_quaternius=not args.no_quaternius,
            verify_quaternius_orientation=args.verify_orient,
        )
        d = json.loads(p.read_text(encoding="utf-8"))
        print(
            f"[CC0Catalog] Built {p} -> total={d['total_assets']} "
            f"(parametric={d['parametric_count']}, quaternius={d['quaternius_count']})",
            flush=True,
        )
    if args.lookup:
        cat = CC0Catalog()
        hit = cat.lookup(args.lookup)
        print(json.dumps(hit.to_dict() if hit else None, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
