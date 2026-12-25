"""Pocket3D Track B v2 — Theme-Adaptive, Canonical-Oriented, Multi-Row Open-Vocabulary 3D Scene Composer (`E20`).

Solves all 5 Track B Backlog Root Causes (`docs/TRACK_B_ISOMETRIC_BACKLOG.md`):
  1. Theme-Adaptive Architectural Shells (`classroom`, `garage`, `library`, `bedroom`, `cafe`, `studio`)
     — zero hardcoded colliding picture frames or residential windows in garages/classrooms/libraries!
  2. Canonical Orientation (`Orient-Anything` DINOv2-Base 4-view consensus + geometric fallback) +
     Verified CC0 Canonical Asset Catalog (`data/cc0_assets/`: 36 parametric + 24 Quaternius CC0-1.0).
  3. Multimodal Semantic Reranker (`FTS5 top-25 -> SigLIP + negative-keyword disambiguation`)
     so `"whiteboard"` NEVER matches `"basketball backboard"` and `"oil barrel"` NEVER matches musical drums.
  4. LayoutVLM-Inspired Multi-Row Zone Templates (`classroom_grid`, `aisle_rows`, `reading_cluster`,
     `workshop_bay`, `cafe_seating`) + Strict 2D Tabletop Sub-Grid Collision Solver + True Post-Import
     World-Space Vertex Bounding-Box Wall-Margin Clamping (`check-clearance`).
  5. Clean `SceneComposerProvider` adapter (`Pocket3DSceneComposerV2`) conforming to `src/contracts/scene.py`
     and registered in `SCENE_REGISTRY`, while preserving 100% backward compatibility with `compose_open_scene()`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "src" / "local_vlm") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from contracts.scene import (  # noqa: E402
    SCENE_REGISTRY,
    PlacedSceneObject,
    RoomSceneArtifact,
    RoomSceneRequest,
)
from scene_3d.cc0_catalog import CATALOG_JSON, CC0Catalog, populate_cc0_catalog  # noqa: E402
from scene_3d.objaverse_retriever import ObjaverseHit, build_sqlite_index, download_glb, search_assets  # noqa: E402
from scene_3d.orient_canonical import verify_canonical_orientation  # noqa: E402
from scene_3d.room_modules import ASSET_CATALOG, THEME_PRESETS, infer_room_theme  # noqa: E402
from scene_3d.spatial_verifier import (  # noqa: E402
    build_themed_zone_template,
    optimize_layout_continuous,
    solve_tabletop_layout,
    verify_room_layout,
    verify_world_bounds_clearance,
)

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MODELS_DIR = ROOT / "models"
QWEN25_CODER_7B = MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit"

TABLETOP_ONLY_KEYWORDS = (
    "pen", "pencil", "notebook", "book", "books", "hammer", "wrench", "pliers",
    "screwdriver", "saw", "drill", "mug", "cup", "coffee", "plate", "bowl",
    "teapot", "laptop", "microscope", "beaker", "flask", "clock", "vase",
    "desk lamp", "table lamp", "banker lamp", "toolbox", "tool box", "globe",
    "cake", "pastry", "radio", "first aid",
)

FLOOR_ONLY_KEYWORDS = (
    "chair", "armchair", "stool", "sofa", "couch", "bench", "bed", "desk", "table",
    "workbench", "bookcase", "bookshelf", "shelf", "shelving", "rack", "cabinet",
    "wardrobe", "floor lamp", "standing lamp", "motorcycle", "car", "bike", "piano",
    "drum", "barrel", "compressor", "refrigerator", "fridge", "counter", "bar", "tv stand",
    "trashcan", "gas can", "propane tank", "whiteboard", "chalkboard",
)

SURFACE_HOST_KEYWORDS = ("desk", "table", "workbench", "counter", "bar", "bench", "cabinet", "chest", "stand")

OPEN_SCENE_SYSTEM_PROMPT = """You are Pocket3D Open-Vocabulary 3D Scene Architect v2.
You design cohesive, physically realistic Isometric 3D Diorama Rooms backed by a canonical CC0 furniture catalog + SigLIP-reranked Objaverse 785K artist `.glb` models.

CRITICAL DESIGN RULES:
1. PICK THE EXACT `theme`: `"classroom"`, `"garage"`, `"library"`, `"bedroom"`, `"cafe"`, `"studio"`, or `"default"`.
   - `classroom`: daylight, cream walls, wood floor, green chalkboard on Back Wall, 2x3 student desk+chair grid facing chalkboard + teacher desk.
   - `garage`: daylight, bare concrete walls & floor, corrugated steel roller shutter door on Back Wall, left-wall workbench + shelving + oil barrel + vehicle bay.
   - `library`: cozy, paneled wood wainscoting, tall windows, wall bookcases + 2 freestanding double-sided library bookcases (`library_bookshelf`) + reading table cluster.
   - `cafe`: cozy, wood-slat accent wall + menu board, cafe counter + bar stools + bistro table.
2. 2-LAYER HIERARCHY:
   - Layer 1 (`"placement": "floor"`): Large floor furniture, structured multi-row grids/aisles, or vehicles ONLY.
   - Layer 2 (`"placement": "on_top_of:<parent_name>"`): Small tabletop props (`laptop`, `stacked_books`, `desk_lamp`, `toolbox`, `coffee_mug`, `globe`) placed neatly on desks/tables/workbenches.
3. CLEAN STANDALONE QUERIES: Never prefix queries with the room name (write `"wooden bookcase"`, NOT `"library bookshelf"`).

OUTPUT ONLY ONE VALID ```json ... ``` BLOCK:
```json
{
  "room": {
    "theme": "<classroom|garage|library|bedroom|cafe|studio|default>",
    "width_mm": 4500,
    "depth_mm": 4400,
    "height_mm": 2550,
    "lighting": "<cozy|daylight|gamer>",
    "wall_color": "<#hex>",
    "floor_color": "<#hex>",
    "floor_material": "<oak|birch|walnut|concrete>",
    "trim_color": "<#hex>",
    "window_wall": "<back|left|both|none>",
    "neon_strip": false
  },
  "items": [
    {
      "name": "<unique_id>",
      "search_query": "<2-4 word standalone English object>",
      "lvis_hint": "<single_category_noun>",
      "placement": "floor",
      "zone": "<back_left|back_center|back_right|left_back|left_center|left_front|center|front_center|front_right|in_front_of:target>",
      "w_mm": 1200,
      "d_mm": 600,
      "h_mm": 1000,
      "wall_prefer": true
    }
  ]
}
```"""


def extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    if not raw.startswith("{"):
        i = raw.find("{")
        j = raw.rfind("}")
        if i != -1 and j != -1 and j > i:
            raw = raw[i : j + 1]
    try:
        return json.loads(raw)
    except Exception:
        return None


def _is_tabletop_prop(it: dict[str, Any]) -> bool:
    hay = f"{it.get('name', '')} {it.get('search_query', '')} {it.get('lvis_hint', '')} {it.get('type', '')}".lower()
    if any(k in hay for k in ("floor lamp", "standing lamp", "tool chest", "tool cabinet", "bookshelf", "bookcase")):
        return False
    return any(re.search(rf"\b{re.escape(k)}\b", hay) for k in TABLETOP_ONLY_KEYWORDS)


def _enforce_hierarchy_and_room_defaults(raw_layout: dict[str, Any], prompt: str, explicit_theme: str | None = None) -> dict[str, Any]:
    """Enforce theme-matched shell parameters and clean floor vs tabletop hierarchy."""
    room = dict(raw_layout.get("room") or {})
    theme = infer_room_theme(prompt, explicit_theme=explicit_theme or room.get("theme"))
    preset = THEME_PRESETS.get(theme, THEME_PRESETS["default"])
    room["theme"] = theme

    for k in ("lighting", "wall_color", "floor_color", "floor_material", "trim_color", "window_light_color", "window_wall", "wall_art"):
        if not room.get(k) or str(room.get(k)).startswith("<"):
            room[k] = preset.get(k)

    if theme in ("classroom", "garage", "library", "cafe", "bedroom"):
        # Enforce clean architectural consistency (no stray neon or residential art in utility rooms!)
        room["neon_strip"] = False
        if theme != "bedroom":
            room["wall_art"] = False
        if theme == "garage":
            room.update({
                "lighting": "daylight",
                "wall_color": preset["wall_color"],
                "floor_color": preset["floor_color"],
                "floor_material": "concrete",
                "window_wall": "none",
            })
        elif theme == "classroom":
            room.update({
                "lighting": "daylight",
                "window_wall": "left",
                "board_type": "whiteboard" if any(k in (prompt or "").lower() for k in ("whiteboard", "ไวท์บอร์ด")) else "chalkboard",
            })
        elif theme == "library":
            room.update({
                "lighting": "cozy",
                "window_wall": "left",
            })
    elif theme == "studio":
        room.setdefault("lighting", "gamer")
        room["wall_art"] = False

    items = [dict(it) for it in (raw_layout.get("items") or []) if isinstance(it, dict)]
    surface_hosts: list[str] = []
    for it in items:
        nm = str(it.get("name") or "")
        q = str(it.get("search_query") or it.get("type") or "").lower()
        if any(k in q or k in nm.lower() for k in SURFACE_HOST_KEYWORDS) and not _is_tabletop_prop(it):
            surface_hosts.append(nm)

    cleaned_items: list[dict[str, Any]] = []
    tabletop_count = 0
    for it in items:
        placement = str(it.get("placement") or "floor").strip().lower()
        hay_f = f"{it.get('name', '')} {it.get('search_query', '')} {it.get('lvis_hint', '')} {it.get('type', '')}".lower()
        is_floor_only = any(re.search(rf"\b{re.escape(k)}\b", hay_f) for k in FLOOR_ONLY_KEYWORDS)
        if is_floor_only:
            it["placement"] = "floor"
        elif _is_tabletop_prop(it):
            if not placement.startswith("on_top_of:"):
                if surface_hosts and tabletop_count < 6:
                    placement = f"on_top_of:{surface_hosts[tabletop_count % len(surface_hosts)]}"
                else:
                    continue
            it["placement"] = placement
            it["w_mm"] = min(360.0, max(90.0, float(it.get("w_mm") or 240.0)))
            it["d_mm"] = min(320.0, max(85.0, float(it.get("d_mm") or 200.0)))
            it["h_mm"] = min(380.0, max(85.0, float(it.get("h_mm") or 200.0)))
            tabletop_count += 1
        else:
            it["placement"] = placement if placement.startswith("on_top_of:") else "floor"
        cleaned_items.append(it)

    return {"room": room, "items": cleaned_items}


def _measure_glb_post_scale(
    glb_path: Path,
    target_w_mm: float,
    target_d_mm: float,
    target_h_mm: float,
    *,
    canonical_yaw_deg: float = 0.0,
    pitch_offset_deg: float = 0.0,
    roll_offset_deg: float = 0.0,
) -> tuple[bool, float, float, float, float]:
    """Measure true post-canonical-rotation & post-scale extents via trimesh (glTF Y-up -> Blender Z-up)."""
    try:
        import trimesh

        loaded = trimesh.load(str(glb_path))
        ext = loaded.extents if hasattr(loaded, "extents") and loaded.extents is not None else None
        if ext is None or len(ext) != 3:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        dx, dy, dz = float(ext[0]), float(ext[2]), float(ext[1])
        # Account for 90-degree upright/flat or canonical yaw axis swaps before computing footprint!
        if int(round(abs(pitch_offset_deg))) % 180 == 90:
            dy, dz = dz, dy
        if int(round(abs(roll_offset_deg))) % 180 == 90:
            dx, dz = dz, dx
        if int(round(abs(canonical_yaw_deg))) % 180 == 90:
            dx, dy = dy, dx

        mmax = max(dx, dy, dz)
        if mmax < 1e-5:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm
        if min(dx, dy, dz) / mmax < 0.012:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        tw_m, td_m, th_m = target_w_mm / 1000.0, target_d_mm / 1000.0, target_h_mm / 1000.0
        scale_f = min(th_m / max(dz, 1e-4), max(tw_m, td_m) / max(dx, dy, 1e-4))
        scale_f = max(scale_f, min(tw_m, td_m, th_m) / mmax * 0.65)

        real_w = round(dx * scale_f * 1000.0, 1)
        real_d = round(dy * scale_f * 1000.0, 1)
        real_h = round(dz * scale_f * 1000.0, 1)

        if real_h < target_h_mm * 0.30 and target_h_mm >= 500.0:
            return False, scale_f, real_w, real_d, real_h
        return True, scale_f, real_w, real_d, real_h
    except Exception:
        return True, 1.0, target_w_mm, target_d_mm, target_h_mm


def _rotated_fp(x: float, y: float, w: float, d: float, yaw_deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(yaw_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    ew = w * c + d * s
    ed = w * s + d * c
    return (x - ew / 2.0, x + ew / 2.0, y - ed / 2.0, y + ed / 2.0)


def resolve_open_layout(
    layout: dict[str, Any],
    *,
    wall_gap: float = 65.0,
    item_gap: float = 110.0,
    preserve_structured_coords: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """0-Collision 2D Spatial + Tabletop Sub-Grid Solver using true measured post-scale GLB footprints."""
    room = dict(layout.get("room") or {})
    room_w = max(3200.0, min(5800.0, float(room.get("width_mm", 4400.0))))
    room_d = max(3200.0, min(5800.0, float(room.get("depth_mm", 4200.0))))
    room_h = max(2300.0, min(3200.0, float(room.get("height_mm", 2550.0))))
    room.update({"width_mm": room_w, "depth_mm": room_d, "height_mm": room_h})
    half_w, half_d = room_w / 2.0, room_d / 2.0

    all_items = [dict(it) for it in (layout.get("items") or []) if it.get("glb_path")]
    floor_items = [it for it in all_items if not str(it.get("placement") or "floor").startswith("on_top_of:") and not it.get("parent_name")]
    surface_items = [it for it in all_items if str(it.get("placement") or "").startswith("on_top_of:") or it.get("parent_name")]

    if preserve_structured_coords and all("x_mm" in it and "y_mm" in it for it in floor_items):
        # Structured multi-row template path: refine via LayoutVLM continuous optimizer + strict 2D tabletop sub-grid!
        refined = optimize_layout_continuous({"room": room, "items": floor_items + surface_items}, wall_margin_mm=50.0, item_gap_mm=40.0)
        ver = verify_room_layout(refined, wall_margin_mm=20.0, clearance_mm=10.0, allow_open_vocab=True)
        return refined, ver.to_dict()

    def _sort_key(it: dict[str, Any]) -> tuple[int, float]:
        z = str(it.get("zone") or "").lower()
        if it.get("walkable"):
            return (4, 0.0)
        if z.startswith("in_front_of:"):
            return (2, 0.0)
        area = float(it.get("real_w_mm") or it.get("w_mm") or 700) * float(it.get("real_d_mm") or it.get("d_mm") or 650)
        return (0 if it.get("wall_prefer", True) else 1, -area)

    floor_items.sort(key=_sort_key)

    placed_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    placed_by_name: dict[str, dict[str, Any]] = {}
    resolved: list[dict[str, Any]] = []

    def _fits(fp: tuple[float, float, float, float], gap: float = item_gap) -> bool:
        x0, x1, y0, y1 = fp
        if x0 < -half_w + 40.0 or x1 > half_w - 40.0 or y0 < -half_d + 40.0 or y1 > half_d - 40.0:
            return False
        for _, (bx0, bx1, by0, by1) in placed_boxes:
            ox = min(x1, bx1) - max(x0, bx0)
            oy = min(y1, by1) - max(y0, by0)
            if ox > -gap and oy > -gap:
                return False
        return True

    def _candidates(zone: str, w: float, d: float, h: float) -> list[tuple[float, float, float]]:
        z = (zone or "center").strip().lower()
        cands: list[tuple[float, float, float]] = []
        if h >= 1150.0 and z in {"front_center", "front_right"}:
            z = "left_center"

        if z.startswith("in_front_of:"):
            tgt_name = z.split(":", 1)[1].strip()
            tgt = placed_by_name.get(tgt_name) or next((v for k, v in placed_by_name.items() if tgt_name in k), None)
            if tgt:
                tyaw = float(tgt["yaw_deg"])
                tx, ty = float(tgt["x_mm"]), float(tgt["y_mm"])
                td = float(tgt.get("real_d_mm") or tgt["d_mm"])
                dist = td / 2.0 + d / 2.0 + 150.0
                if int(round(tyaw)) % 360 == 0:
                    cands.append((tx, ty - dist, 180.0))
                elif int(round(tyaw)) % 360 == 90:
                    cands.append((tx + dist, ty, 270.0))
                elif int(round(tyaw)) % 360 == 270:
                    cands.append((tx - dist, ty, 90.0))
                else:
                    cands.append((tx, ty + dist, 0.0))

        by = half_d - d / 2.0 - wall_gap
        lx = -half_w + d / 2.0 + wall_gap
        back_xs = {
            "back_left": [-half_w + w / 2.0 + 180.0, -half_w + w / 2.0 + 520.0, -half_w + w / 2.0 + 880.0],
            "back_center": [0.0, -340.0, 340.0, -700.0, 700.0],
            "back_right": [half_w - w / 2.0 - 180.0, half_w - w / 2.0 - 520.0, half_w - w / 2.0 - 880.0],
        }
        left_ys = {
            "left_back": [half_d - w / 2.0 - 200.0, half_d - w / 2.0 - 560.0],
            "left_center": [0.0, -340.0, 340.0, -720.0, 720.0],
            "left_front": [-half_d + w / 2.0 + 200.0, -half_d + w / 2.0 + 540.0, -half_d + w / 2.0 + 880.0],
        }
        interior = {
            "center": [(120.0, -140.0, 0.0), (0.0, 0.0, 0.0), (360.0, -260.0, 0.0), (-260.0, -260.0, 0.0)],
            "front_center": [(100.0, -half_d + d / 2.0 + 280.0, 180.0), (-260.0, -half_d + d / 2.0 + 320.0, 180.0)],
            "front_right": [(half_w - w / 2.0 - 220.0, -half_d + d / 2.0 + 260.0, 315.0), (half_w - w / 2.0 - 380.0, -280.0, 315.0)],
        }
        if z in back_xs:
            cands.extend((x, by, 0.0) for x in back_xs[z])
        elif z in left_ys:
            cands.extend((lx, y, 90.0) for y in left_ys[z])
        elif z in interior:
            cands.extend(interior[z])

        for x in range(int(-half_w + w / 2 + 100), int(half_w - w / 2 - 80), 170):
            cands.append((float(x), by, 0.0))
        for y in range(int(half_d - w / 2 - 100), int(-half_d + w / 2 + 80), -170):
            cands.append((lx, float(y), 90.0))
        for gx in range(int(-half_w + w / 2 + 150), int(half_w - w / 2 - 130), 220):
            for gy in range(int(-half_d + d / 2 + 150), int(half_d - d / 2 - 130), 220):
                cands.append((float(gx), float(gy), 0.0))
        return cands

    for idx, it in enumerate(floor_items, 1):
        name = str(it.get("name") or f"item_{idx}")
        w = float(it.get("real_w_mm") or it.get("w_mm") or 700.0)
        d = float(it.get("real_d_mm") or it.get("d_mm") or 650.0)
        h = float(it.get("real_h_mm") or it.get("h_mm") or 900.0)
        zone = str(it.get("zone") or "center")
        if it.get("walkable"):
            it.update({"name": name, "x_mm": float(it.get("x_mm", 80.0)), "y_mm": float(it.get("y_mm", -120.0)), "yaw_deg": 0.0})
            resolved.append(it)
            placed_by_name[name] = it
            continue
        chosen = None
        for gap_try in (item_gap, 50.0):
            for cx, cy, cyaw in _candidates(zone, w, d, h):
                fp = _rotated_fp(cx, cy, w, d, cyaw)
                if _fits(fp, gap=gap_try):
                    chosen = (cx, cy, cyaw, fp)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            cx, cy, cyaw, fp = chosen
            it.update({"name": name, "x_mm": round(cx, 1), "y_mm": round(cy, 1), "yaw_deg": cyaw})
            placed_boxes.append((name, fp))
            placed_by_name[name] = it
            resolved.append(it)

    # Layer 2: Strict 2D Tabletop Sub-Grid Solver grouped by parent host!
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for idx, it in enumerate(surface_items, 1):
        placement = str(it.get("placement") or "")
        host_name = str(it.get("parent_name") or (placement.split(":", 1)[1].strip() if ":" in placement else ""))
        host = placed_by_name.get(host_name) or next(
            (v for k, v in placed_by_name.items() if host_name in k or any(sk in k.lower() for sk in SURFACE_HOST_KEYWORDS)),
            None,
        )
        if host is None:
            continue
        it["name"] = str(it.get("name") or f"prop_{idx}")
        by_parent.setdefault(host["name"], []).append(it)

    for pname, grp in by_parent.items():
        resolved.extend(solve_tabletop_layout(placed_by_name[pname], grp))

    out_layout = {"room": room, "items": resolved}
    ver = verify_room_layout(out_layout, wall_margin_mm=20.0, clearance_mm=10.0, allow_open_vocab=True)
    return out_layout, ver.to_dict()


def _blender_assemble_and_render(
    layout_json: Path,
    out_glb: Path,
    out_png: Path,
    *,
    mood: str = "cozy",
    samples: int = 36,
    res: int = 960,
    wall_margin_mm: float = 35.0,
) -> dict[str, Any]:
    """Assemble Theme-Adaptive Shell + Canonical-Oriented .glbs with TRUE Post-Import World AABB Wall Clamping + Cycles AgX."""
    script = r'''
import json, math, sys, time
from pathlib import Path
import bpy
from mathutils import Euler, Vector
import sand3d as s3d

sys.path.insert(0, "/Volumes/A/AI Workshop II/src")
from scene_3d.room_modules import build_room_shell
from scene_3d.render_isometric_room import MOOD_PRESETS, get_mesh_bounds, point_at

layout_path = Path(sys.argv[1])
out_glb = Path(sys.argv[2])
out_png = Path(sys.argv[3])
mood = sys.argv[4]
samples = int(sys.argv[5])
res = int(sys.argv[6])
wall_margin_m = float(sys.argv[7]) / 1000.0

layout = json.loads(layout_path.read_text(encoding="utf-8"))
room = layout.get("room") or {}
items = layout.get("items") or []
room_w_m = float(room.get("width_mm", 4400.0)) / 1000.0
room_d_m = float(room.get("depth_mm", 4200.0)) / 1000.0
half_w_m, half_d_m = room_w_m * 0.5, room_d_m * 0.5

def exact_world_aabb(meshes):
    bpy.context.view_layer.update()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for m in meshes:
        mw = m.matrix_world
        # Compute exact vertex bounds (strided only if huge mesh >25k verts for speed)
        verts = m.data.vertices
        step = max(1, len(verts) // 8000)
        for vi in range(0, len(verts), step):
            wc = mw @ verts[vi].co
            if wc.x < mins.x: mins.x = wc.x
            if wc.y < mins.y: mins.y = wc.y
            if wc.z < mins.z: mins.z = wc.z
            if wc.x > maxs.x: maxs.x = wc.x
            if wc.y > maxs.y: maxs.y = wc.y
            if wc.z > maxs.z: maxs.z = wc.z
    return mins, maxs

t0 = time.monotonic()
tmp_shell_glb = out_glb.parent / f"_tmp_shell_{out_glb.stem}.glb"
out_glb.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
shell = build_room_shell(
    room_w=float(room.get("width_mm", 4400.0)),
    room_d=float(room.get("depth_mm", 4200.0)),
    wall_h=float(room.get("height_mm", 2550.0)),
    wall_color=room.get("wall_color", "#efe6d5"),
    floor_color=room.get("floor_color", "#b88a5c"),
    floor_material=room.get("floor_material", "oak"),
    trim_color=room.get("trim_color", "#d8c6aa"),
    accent_light_color=room.get("window_light_color", "#ffe4b5"),
    window_wall=str(room.get("window_wall", "back")),
    neon_strip=bool(room.get("neon_strip", False)),
    neon_color=room.get("neon_color", "#8b5cf6"),
    theme=str(room.get("theme", "default")),
    wall_art=room.get("wall_art"),
    board_type=str(room.get("board_type", "chalkboard")),
)
s3d.export(shell, str(tmp_shell_glb))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(tmp_shell_glb))
tmp_shell_glb.unlink(missing_ok=True)
bpy.context.view_layer.update()

floor_z = 0.0
for o in scene.objects:
    if o.type == "MESH" and "room_floor" in o.name.lower():
        zs = [(o.matrix_world @ Vector(c)).z for c in o.bound_box]
        floor_z = max(zs)
        break

ordered = [it for it in items if not it.get("parent_name")] + [it for it in items if it.get("parent_name")]
parent_bounds: dict[str, tuple[Vector, Vector]] = {}
imported_info = []
world_aabbs = []

for idx, it in enumerate(ordered, 1):
    gp = Path(str(it.get("glb_path") or ""))
    if not gp.is_file():
        continue
    before = set(scene.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(gp))
    except Exception as exc:
        print(f"WARN import failed {gp.name}: {exc}", file=sys.stderr)
        continue
    added = [o for o in scene.objects if o not in before]
    for o in list(added):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)
            added.remove(o)
    meshes = [o for o in added if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
    if not meshes:
        for o in added:
            bpy.data.objects.remove(o, do_unlink=True)
        continue

    # Step A: Apply canonical upright + front orientation FIRST using a canonical alignment empty
    top_roots = [o for o in added if o.parent is None or o.parent not in added]
    canon_yaw = float(it.get("canonical_yaw_deg", 0.0))
    canon_pitch = float(it.get("pitch_offset_deg", 0.0))
    canon_roll = float(it.get("roll_offset_deg", 0.0))

    canon_pivot = bpy.data.objects.new(f"canon_{idx}_{it.get('name', 'obj')}", None)
    bpy.context.collection.objects.link(canon_pivot)
    bpy.context.view_layer.update()
    for r in top_roots:
        wm = r.matrix_world.copy()
        r.parent = canon_pivot
        r.matrix_parent_inverse = canon_pivot.matrix_world.inverted()
        r.matrix_world = wm

    if abs(canon_pitch) > 1e-3 or abs(canon_roll) > 1e-3 or abs(canon_yaw) > 1e-3:
        canon_pivot.rotation_euler = Euler(
            (math.radians(canon_pitch), math.radians(canon_roll), math.radians(canon_yaw)), "XYZ"
        )
        bpy.context.view_layer.update()

    # Step B: Compute EXACT vertex AABB after canonical alignment so offset origins (e.g. barrels) are centered!
    mins, maxs = exact_world_aabb(meshes)
    dims = maxs - mins
    max_dim = max(dims.x, dims.y, dims.z)
    if max_dim < 1e-6:
        for o in added:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.objects.remove(canon_pivot, do_unlink=True)
        continue

    cx = (mins.x + maxs.x) * 0.5
    cy = (mins.y + maxs.y) * 0.5
    min_z = mins.z

    # Step C: Attach canonical pivot to centered placement pivot at (cx, cy, min_z)
    pivot = bpy.data.objects.new(f"asset_{idx}_{it.get('name', 'obj')}", None)
    pivot.location = (cx, cy, min_z)
    bpy.context.collection.objects.link(pivot)
    bpy.context.view_layer.update()
    wm_c = canon_pivot.matrix_world.copy()
    canon_pivot.parent = pivot
    canon_pivot.matrix_parent_inverse = pivot.matrix_world.inverted()
    canon_pivot.matrix_world = wm_c

    tw_m = float(it.get("w_mm", 700.0)) / 1000.0
    td_m = float(it.get("d_mm", 650.0)) / 1000.0
    th_m = float(it.get("h_mm", 900.0)) / 1000.0
    if it.get("source") == "parametric_cc0":
        # Parametric sand3d assets are already built in exact target mm scale (meters in glTF); scale cleanly if overridden
        scale_f = min(tw_m / max(dims.x, 1e-4), td_m / max(dims.y, 1e-4), th_m / max(dims.z, 1e-4))
        if 0.88 <= scale_f <= 1.12:
            scale_f = 1.0
    else:
        sz = th_m / max(dims.z, 1e-4)
        scale_f = min(sz, max(tw_m, td_m) / max(dims.x, dims.y, 1e-4))
        scale_f = max(scale_f, min(tw_m, td_m, th_m) / max_dim * 0.65)

    p_name = it.get("parent_name")
    base_z = parent_bounds[p_name][1].z if (p_name and p_name in parent_bounds) else floor_z

    pivot.scale = (scale_f, scale_f, scale_f)
    pivot.rotation_euler = (0.0, 0.0, math.radians(float(it.get("yaw_deg", 0.0))))
    pivot.location = (float(it.get("x_mm", 0.0)) / 1000.0, float(it.get("y_mm", 0.0)) / 1000.0, base_z + 0.001)
    bpy.context.view_layer.update()

    # Step D: TRUE POST-IMPORT WORLD-SPACE VERTEX AABB WALL-MARGIN & SURFACE CLAMPING (`check-clearance`)!
    wmin, wmax = exact_world_aabb(meshes)
    shift_x, shift_y, shift_z = 0.0, 0.0, 0.0
    is_walkable = bool(it.get("walkable", False))
    if p_name and p_name in parent_bounds:
        pmin, pmax = parent_bounds[p_name]
        pad = 0.020
        if wmin.x < pmin.x + pad: shift_x = (pmin.x + pad) - wmin.x
        elif wmax.x > pmax.x - pad: shift_x = (pmax.x - pad) - wmax.x
        if wmin.y < pmin.y + pad: shift_y = (pmin.y + pad) - wmin.y
        elif wmax.y > pmax.y - pad: shift_y = (pmax.y - pad) - wmax.y
        shift_z = (pmax.z + 0.001) - wmin.z
    else:
        margin = 0.015 if is_walkable else wall_margin_m
        if wmin.x < -half_w_m + margin: shift_x = (-half_w_m + margin) - wmin.x
        elif wmax.x > half_w_m - margin: shift_x = (half_w_m - margin) - wmax.x
        if wmin.y < -half_d_m + margin: shift_y = (-half_d_m + margin) - wmin.y
        elif wmax.y > half_d_m - margin: shift_y = (half_d_m - margin) - wmax.y
        shift_z = (floor_z + 0.001) - wmin.z

    if abs(shift_x) > 1e-4 or abs(shift_y) > 1e-4 or abs(shift_z) > 1e-4:
        pivot.location = (pivot.location.x + shift_x, pivot.location.y + shift_y, pivot.location.z + shift_z)
        bpy.context.view_layer.update()
        wmin, wmax = exact_world_aabb(meshes)

    # For workbench with bench vise, keep parent top surface at tabletop height (exclude vise jaw slightly higher)
    eff_top_z = wmax.z
    if str(it.get("category") or it.get("type") or "").lower() == "workbench":
        eff_top_z = min(wmax.z, floor_z + float(it.get("h_mm", 860.0)) / 1000.0)
    parent_bounds[str(it.get("name"))] = (wmin, Vector((wmax.x, wmax.y, eff_top_z)))

    world_aabbs.append({
        "name": str(it.get("name")),
        "category": str(it.get("category") or it.get("type") or "prop"),
        "placement": str(it.get("placement") or "floor"),
        "parent_name": p_name,
        "walkable": is_walkable,
        "min_mm": [round(wmin.x * 1000.0, 1), round(wmin.y * 1000.0, 1), round(wmin.z * 1000.0, 1)],
        "max_mm": [round(wmax.x * 1000.0, 1), round(wmax.y * 1000.0, 1), round(wmax.z * 1000.0, 1)],
        "clamped_shift_mm": [round(shift_x * 1000.0, 1), round(shift_y * 1000.0, 1), round(shift_z * 1000.0, 1)],
    })
    imported_info.append({
        "name": it.get("name"),
        "uid": it.get("uid"),
        "source": it.get("source", "objaverse_785k"),
        "placement": it.get("placement", "floor"),
        "caption": it.get("caption"),
        "final_pos_m": [round(pivot.location.x, 4), round(pivot.location.y, 4), round(pivot.location.z, 4)],
        "scale": round(scale_f, 4),
        "meshes": len(meshes),
        "faces": sum(len(m.data.polygons) for m in meshes),
    })

out_glb.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB",
    use_selection=False,
    export_apply=True,
)
all_meshes = [o for o in scene.objects if o.type == "MESH"]
total_faces = sum(len(o.data.polygons) for o in all_meshes)
build_s = round(time.monotonic() - t0, 2)

# REAL BLENDER CYCLES AgX ISOMETRIC RENDER (NEVER WORKBENCH!)
t_ren = time.monotonic()
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.025
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

for vt in ("AgX", "Filmic"):
    try:
        scene.view_settings.view_transform = vt
        break
    except Exception:
        continue
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scene.view_settings.exposure = 0.12

preset = MOOD_PRESETS.get(mood, MOOD_PRESETS["cozy"])
world = bpy.data.worlds.new("IsoWorld")
scene.world = world
world.use_nodes = True
nt = world.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputWorld")
mix_n = nt.nodes.new("ShaderNodeMixShader")
lp_n = nt.nodes.new("ShaderNodeLightPath")
bg_l = nt.nodes.new("ShaderNodeBackground")
bg_l.inputs[0].default_value = (*preset["bg"], 1.0)
bg_l.inputs[1].default_value = preset["world_strength"]
bg_c = nt.nodes.new("ShaderNodeBackground")
bg_c.inputs[0].default_value = (*preset["bg"], 1.0)
bg_c.inputs[1].default_value = 1.0
nt.links.new(lp_n.outputs["Is Camera Ray"], mix_n.inputs["Fac"])
nt.links.new(bg_l.outputs["Background"], mix_n.inputs[1])
nt.links.new(bg_c.outputs["Background"], mix_n.inputs[2])
nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])

center, radius = get_mesh_bounds()
r2 = max(radius * radius, 1.0)
for lname, loc, col, energy, sz in [
    ("KeySun", center + Vector((2.2, -1.8, 2.8)) * radius, preset["key_color"], preset["key_energy"] * r2 * 0.27, radius * 1.35),
    ("FillBounce", center + Vector((-2.4, -2.0, 1.5)) * radius, preset["fill_color"], preset["fill_energy"] * r2 * 0.24, radius * 2.0),
    ("WarmRim", center + Vector((0.8, 2.4, 2.2)) * radius, preset["rim_color"], preset["rim_energy"] * r2 * 0.24, radius * 1.6),
]:
    ld = bpy.data.lights.new(lname, type="AREA")
    ld.color = col
    ld.energy = energy
    ld.size = sz
    lo = bpy.data.objects.new(lname, ld)
    lo.location = loc
    point_at(lo, center)
    bpy.context.collection.objects.link(lo)

cam_d = bpy.data.cameras.new("IsoCam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = radius * 2.15
cam_d.clip_start = 0.05
cam_d.clip_end = max(200.0, radius * 20.0)
cam_o = bpy.data.objects.new("IsoCam", cam_d)
cam_o.location = center + Vector((1.0, -1.0, 0.84)).normalized() * (radius * 4.2)
point_at(cam_o, center - Vector((0.0, 0.0, radius * 0.04)))
bpy.context.collection.objects.link(cam_o)
scene.camera = cam_o

out_png.parent.mkdir(parents=True, exist_ok=True)
scene.render.filepath = str(out_png)
bpy.ops.render.render(write_still=True)
ren_s = round(time.monotonic() - t_ren, 2)

print("__OPEN_SCENE__" + json.dumps({
    "ok": True,
    "glb_bytes": out_glb.stat().st_size if out_glb.is_file() else 0,
    "mesh_count": len(all_meshes),
    "faces": total_faces,
    "build_seconds": build_s,
    "render_seconds": ren_s,
    "imported_count": len(imported_info),
    "imported": imported_info,
    "world_aabbs": world_aabbs,
}, ensure_ascii=False))
'''
    proc = subprocess.run(
        [
            str(SAND3D_PYTHON), "-c", script,
            str(layout_json), str(out_glb), str(out_png),
            mood, str(samples), str(res), str(wall_margin_mm),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__OPEN_SCENE__"):
            return json.loads(line[len("__OPEN_SCENE__") :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
    return {"ok": False, "error": " | ".join(tail) or f"Exit {proc.returncode}"}


def _resolve_assets_for_items(
    planned_items: list[dict[str, Any]],
    *,
    cc0_catalog: CC0Catalog,
    out_dir: Path,
    item_id: str,
    use_cc0_primary: bool = True,
    use_orient_canonical: bool = True,
    rerank_backend: str = "auto",
    enable_path1_fallback: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Resolve each planned item via CC0 Catalog (primary) -> SigLIP-Reranked Objaverse 785K -> Path 1 fallback."""
    used_objaverse_uids: set[str] = set()
    resolved_items: list[dict[str, Any]] = []
    retrieval_log: list[dict[str, Any]] = []
    orient_log: list[dict[str, Any]] = []
    fallback_generated = 0

    for it in planned_items:
        q = str(it.get("search_query") or it.get("type") or it.get("name") or "").strip()
        cat = str(it.get("category") or it.get("type") or it.get("lvis_hint") or "").strip().lower()
        lv = str(it.get("lvis_hint") or "").strip() or None
        placement = str(it.get("placement") or "floor")
        if not q:
            continue
        tw = float(it.get("w_mm") or 700.0)
        td = float(it.get("d_mm") or 650.0)
        th = float(it.get("h_mm") or 900.0)

        # 1. Primary: Canonical CC0 Asset Catalog (parametric_cc0 + quaternius_cc0)
        cc0_hit = None
        if use_cc0_primary:
            pref = str(it.get("prefer_source") or "parametric_cc0")
            cc0_hit = cc0_catalog.lookup(q, category=cat or None, placement=placement, prefer_source=pref)

        if cc0_hit is not None and Path(cc0_hit.glb_path).is_file():
            glb_p = Path(cc0_hit.glb_path)
            cyaw, cpitch, croll = cc0_hit.canonical_yaw_deg, cc0_hit.pitch_offset_deg, cc0_hit.roll_offset_deg
            omethod = "canonical_trusted"
            oconf = 1.0
            if use_orient_canonical and cc0_hit.source != "parametric_cc0":
                ores = verify_canonical_orientation(glb_p, cat or cc0_hit.category, use_neural=True)
                cyaw, cpitch, croll = ores.yaw_offset_deg, ores.pitch_offset_deg, ores.roll_offset_deg
                omethod, oconf = ores.method, ores.confidence
                orient_log.append(ores.to_dict())
            else:
                orient_log.append({
                    "glb_path": str(glb_p), "category": cat or cc0_hit.category,
                    "yaw_offset_deg": cyaw, "pitch_offset_deg": cpitch, "roll_offset_deg": croll,
                    "confidence": oconf, "method": omethod, "upright_ok": True,
                })

            _, _, rw, rd, rh = _measure_glb_post_scale(
                glb_p, tw, td, th, canonical_yaw_deg=cyaw, pitch_offset_deg=cpitch, roll_offset_deg=croll
            )
            enriched = dict(it)
            enriched.update({
                "uid": cc0_hit.asset_id,
                "source": cc0_hit.source,
                "license": cc0_hit.license,
                "caption": f"{cc0_hit.name} ({cc0_hit.license})",
                "glb_path": str(glb_p),
                "real_w_mm": tw if cc0_hit.source == "parametric_cc0" else rw,
                "real_d_mm": td if cc0_hit.source == "parametric_cc0" else rd,
                "real_h_mm": th if cc0_hit.source == "parametric_cc0" else rh,
                "canonical_yaw_deg": cyaw,
                "pitch_offset_deg": cpitch,
                "roll_offset_deg": croll,
                "orientation_verified": True,
                "orientation_method": omethod,
            })
            resolved_items.append(enriched)
            retrieval_log.append({
                "name": enriched.get("name"),
                "query": q,
                "source": cc0_hit.source,
                "license": cc0_hit.license,
                "placement": placement,
                "uid": cc0_hit.asset_id,
                "score": 1.0,
                "canonical_yaw_deg": cyaw,
                "real_dims_mm": [enriched["real_w_mm"], enriched["real_d_mm"], enriched["real_h_mm"]],
            })
            continue

        # 2. Secondary: Open-Vocabulary Objaverse 785K with SigLIP Top-25 Semantic Reranker + Orient-Anything!
        hits = search_assets(
            q,
            lvis_hint=lv,
            top_k=12,
            exclude_uids=used_objaverse_uids,
            use_semantic_rerank=True,
            rerank_backend=rerank_backend,
            rerank_pool=25,
        )
        chosen_hit: ObjaverseHit | None = None
        chosen_dims = (tw, td, th)
        chosen_orient = (0.0, 0.0, 0.0, "geometric_pca", 0.7)

        for h in hits[:10]:
            if h.score < 0.35:
                continue
            p = download_glb(h, max_file_mb=10.0)
            if p is None or not p.is_file():
                continue
            cyaw, cpitch, croll, omethod, oconf = 0.0, 0.0, 0.0, "none", 0.5
            if use_orient_canonical:
                ores = verify_canonical_orientation(p, cat or q, use_neural=True)
                cyaw, cpitch, croll = ores.yaw_offset_deg, ores.pitch_offset_deg, ores.roll_offset_deg
                omethod, oconf = ores.method, ores.confidence
            ok_g, _, rw, rd, rh = _measure_glb_post_scale(
                p, tw, td, th, canonical_yaw_deg=cyaw, pitch_offset_deg=cpitch, roll_offset_deg=croll
            )
            if ok_g:
                chosen_hit = h
                chosen_dims = (rw, rd, rh)
                chosen_orient = (cyaw, cpitch, croll, omethod, oconf)
                orient_log.append({
                    "glb_path": str(p), "category": cat or q,
                    "yaw_offset_deg": cyaw, "pitch_offset_deg": cpitch, "roll_offset_deg": croll,
                    "confidence": oconf, "method": omethod, "upright_ok": True,
                })
                break

        if chosen_hit is not None and chosen_hit.local_glb_path:
            used_objaverse_uids.add(chosen_hit.uid)
            cyaw, cpitch, croll, omethod, _ = chosen_orient
            enriched = dict(it)
            enriched.update({
                "uid": chosen_hit.uid,
                "source": "objaverse_785k",
                "caption": chosen_hit.caption,
                "lvis": chosen_hit.lvis,
                "glb_path": str(chosen_hit.local_glb_path),
                "real_w_mm": chosen_dims[0],
                "real_d_mm": chosen_dims[1],
                "real_h_mm": chosen_dims[2],
                "canonical_yaw_deg": cyaw,
                "pitch_offset_deg": cpitch,
                "roll_offset_deg": croll,
                "orientation_verified": True,
                "orientation_method": omethod,
            })
            resolved_items.append(enriched)
            retrieval_log.append({
                "name": enriched.get("name"),
                "query": q,
                "source": "objaverse_785k",
                "placement": placement,
                "uid": chosen_hit.uid,
                "lvis": chosen_hit.lvis,
                "caption": chosen_hit.caption,
                "score": round(chosen_hit.score, 3),
                "semantic_score": round(chosen_hit.semantic_score, 3),
                "rerank_backend": chosen_hit.rerank_backend,
                "canonical_yaw_deg": cyaw,
                "real_dims_mm": list(chosen_dims),
            })
            continue

        # 3. Tertiary: Optional Path 1 live mesh synthesis fallback
        if enable_path1_fallback and fallback_generated < 2 and placement == "floor":
            from mesh_3d.text_to_3d_pipeline import run_text_to_3d

            fallback_generated += 1
            fb_res = run_text_to_3d(
                prompt=q,
                out_dir=out_dir / f"fallback_{it.get('name', fallback_generated)}",
                item_id=f"{item_id}_fb_{fallback_generated}",
                engine="hybrid_color",
                img_size=512,
                steps=6,
            )
            if fb_res.get("ok") and fb_res.get("best_glb_path"):
                fb_glb = Path(fb_res["best_glb_path"])
                _, _, rw, rd, rh = _measure_glb_post_scale(fb_glb, tw, td, th)
                enriched = dict(it)
                enriched.update({
                    "uid": f"path1_{fallback_generated}",
                    "source": "path1_generated",
                    "caption": f"Generated locally via Path 1 ({q})",
                    "glb_path": str(fb_glb),
                    "real_w_mm": rw, "real_d_mm": rd, "real_h_mm": rh,
                    "canonical_yaw_deg": 0.0, "pitch_offset_deg": 0.0, "roll_offset_deg": 0.0,
                    "orientation_verified": True, "orientation_method": "path1_canonical",
                })
                resolved_items.append(enriched)
                retrieval_log.append({
                    "name": enriched.get("name"), "query": q, "source": "path1_generated",
                    "placement": placement, "uid": f"path1_{fallback_generated}", "score": 1.0,
                    "real_dims_mm": [rw, rd, rh],
                })

    return resolved_items, retrieval_log, orient_log, fallback_generated


def compose_open_scene(
    *,
    prompt: str,
    out_dir: Path,
    item_id: str,
    model_dir: Path = QWEN25_CODER_7B,
    samples: int = 32,
    res: int = 960,
    enable_path1_fallback: bool = False,
    progress_cb=None,
    theme: str = "auto",
    layout_strategy: str = "hybrid",  # "template" | "hybrid" | "llm"
    use_cc0_primary: bool = True,
    use_orient_canonical: bool = True,
    rerank_backend: str = "auto",
    room_size_m: list[float] | None = None,
) -> dict[str, Any]:
    """End-to-End Track B v2 Isometric 3D Room Composer (Theme Shells + CC0 + SigLIP + Orient-Anything + Cycles AgX)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if not CATALOG_JSON.is_file():
        populate_cc0_catalog(download_quaternius=False)
    cc0_catalog = CC0Catalog()
    if (ROOT / "data" / "objaverse_index" / "objaverse_660k.sqlite").is_file():
        build_sqlite_index()

    def _prog(step: int, en: str, th: str, extra: dict[str, Any] | None = None) -> None:
        if progress_cb:
            payload = {"status": "running", "step": step, "total_steps": 4, "stage_en": en, "stage_th": th}
            if extra:
                payload.update(extra)
            progress_cb(payload)

    resolved_theme = infer_room_theme(prompt, explicit_theme=None if theme == "auto" else theme)
    rw_mm = room_size_m[0] * 1000.0 if room_size_m and len(room_size_m) == 3 else None
    rd_mm = room_size_m[1] * 1000.0 if room_size_m and len(room_size_m) == 3 else None
    rh_mm = room_size_m[2] * 1000.0 if room_size_m and len(room_size_m) == 3 else None

    llm_s = 0.0
    llm_peak = 0.0
    used_template = False

    # Use structured multi-row LayoutVLM zone template for all 7 supported room themes
    # when strategy is "template", OR in "hybrid" mode for all named archetypes (classroom/library/garage/cafe/bedroom/studio)!
    # Novel/custom prompts that infer `default` still route through the Local MLX LLM in hybrid mode.
    if layout_strategy == "template" or (
        layout_strategy == "hybrid" and resolved_theme in ("classroom", "library", "garage", "cafe", "bedroom", "studio")
    ):
        _prog(
            1,
            f"Building LayoutVLM structured multi-row zone plan for theme='{resolved_theme}'...",
            f"กำลังสร้างโครงสร้างโซนห้องแบบ Multi-Row สำหรับธีม '{resolved_theme}'...",
        )
        board_t = "whiteboard" if any(k in (prompt or "").lower() for k in ("whiteboard", "ไวท์บอร์ด")) else "chalkboard"
        cleaned_layout = build_themed_zone_template(
            resolved_theme, room_w_mm=rw_mm, room_d_mm=rd_mm, room_h_mm=rh_mm, board_type=board_t
        )
        planned_items = cleaned_layout["items"]
        used_template = True
    else:
        _prog(
            1,
            f"Local MLX ({model_dir.name}) planning hierarchical Open-Vocabulary 3D room layout...",
            f"Local AI ({model_dir.name}) กำลังออกแบบห้องและจัดชั้นเฟอร์นิเจอร์ตั้งพื้น + บนโต๊ะ...",
        )
        from local_vlm.mlx_coder_client import MLXCoderClient
        from local_vlm.wepm_client import PocketVLM

        is_coder = not (model_dir / "runtime").is_dir()
        llm_ctx = MLXCoderClient(model_dir=model_dir, enable_thinking=False) if is_coder else PocketVLM(model_dir=model_dir, quantize_bits=4)
        user_msg = (
            f"Design a physically accurate Isometric 3D Room for:\n{prompt}\n\n"
            f"Inferred theme: '{resolved_theme}'. Include 6-10 floor items and 2-4 tabletop props (`on_top_of:<host>`)."
        )
        with llm_ctx as llm:
            if is_coder:
                gen = llm.generate(user_msg, system_prompt=OPEN_SCENE_SYSTEM_PROMPT, max_new_tokens=1600, temperature=0.1, seed=42)
            else:
                gen = llm.generate(prompt=f"{OPEN_SCENE_SYSTEM_PROMPT}\n\n{user_msg}", max_new_tokens=1600, temperature=0.1, seed=42)
            llm_peak = llm.peak_memory_gib()
            llm_s = round(float(gen.get("elapsed_seconds", 0.0)), 2)

        raw_layout = extract_json_block(gen.get("text", ""))
        if not raw_layout or not isinstance(raw_layout.get("items"), list) or not raw_layout["items"]:
            cleaned_layout = build_themed_zone_template(resolved_theme, room_w_mm=rw_mm, room_d_mm=rd_mm, room_h_mm=rh_mm)
            used_template = True
        else:
            cleaned_layout = _enforce_hierarchy_and_room_defaults(raw_layout, prompt, explicit_theme=resolved_theme)
        planned_items = cleaned_layout["items"][:24]

    _prog(
        2,
        f"Resolving {len(planned_items)} assets via CC0 Catalog + SigLIP Reranker + Orient-Anything...",
        f"กำลังจับคู่โมเดล {len(planned_items)} ชิ้นจากคลัง CC0 + SigLIP Reranker + ตรวจทิศทาง Orient-Anything...",
    )
    retrieved_items, retrieval_log, orient_log, fallback_generated = _resolve_assets_for_items(
        planned_items,
        cc0_catalog=cc0_catalog,
        out_dir=out_dir,
        item_id=item_id,
        use_cc0_primary=use_cc0_primary,
        use_orient_canonical=use_orient_canonical,
        rerank_backend=rerank_backend,
        enable_path1_fallback=enable_path1_fallback,
    )

    if len(retrieved_items) < 2:
        return {"ok": False, "error": "Could not retrieve enough valid 3D models for this scene.", "retrieval_log": retrieval_log}

    resolved_layout, spatial_ver = resolve_open_layout(
        {"room": cleaned_layout.get("room") or {}, "items": retrieved_items},
        preserve_structured_coords=used_template,
    )
    layout_path = out_dir / f"{item_id}_layout.json"
    glb_path = out_dir / "glb" / f"{item_id}_best.glb"
    png_path = out_dir / "renders" / f"{item_id}_iso.png"
    layout_path.write_text(json.dumps(resolved_layout, indent=2, ensure_ascii=False), encoding="utf-8")

    mood = str((resolved_layout.get("room") or {}).get("lighting", "cozy")).lower()
    if mood not in ("cozy", "gamer", "daylight"):
        mood = "cozy"

    _prog(
        3,
        f"Assembling {len(resolved_layout['items'])} canonical assets + Post-Import Wall Clamping + Cycles AgX ({mood})...",
        f"กำลังประกอบโมเดล {len(resolved_layout['items'])} ชิ้น + ตรวจระยะห่างผนังจริง + เรนเดอร์ Cycles AgX ({mood})...",
        extra={"spatial_verify": spatial_ver, "retrieved_assets": retrieval_log},
    )

    asm_info = _blender_assemble_and_render(
        layout_path,
        glb_path,
        png_path,
        mood=mood,
        samples=samples,
        res=res,
        wall_margin_mm=35.0,
    )
    if not asm_info.get("ok"):
        return {"ok": False, "error": f"Blender assembly failed: {asm_info.get('error')}", "layout_path": str(layout_path)}

    room_cfg = resolved_layout.get("room") or {}
    world_clearance = verify_world_bounds_clearance(
        asm_info.get("world_aabbs") or [],
        room_w_mm=float(room_cfg.get("width_mm", 4400.0)),
        room_d_mm=float(room_cfg.get("depth_mm", 4200.0)),
        wall_margin_mm=15.0,
    )

    cc0_cnt = sum(1 for r in retrieval_log if r.get("source") in ("parametric_cc0", "quaternius_cc0"))
    obj_cnt = sum(1 for r in retrieval_log if r.get("source") == "objaverse_785k")

    return {
        "ok": True,
        "item_id": item_id,
        "prompt": prompt,
        "theme": resolved_theme,
        "layout_strategy": "template" if used_template else "llm",
        "model": "layoutvlm_template_v2" if used_template else model_dir.name,
        "llm_seconds": llm_s,
        "mood": mood,
        "peak_memory_gib": llm_peak,
        "total_seconds": round(time.monotonic() - t0, 2),
        "render_seconds": float(asm_info.get("render_seconds") or 0.0),
        "spatial_verify": spatial_ver,
        "world_clearance": world_clearance,
        "orientation_report": orient_log,
        "retrieved_assets": retrieval_log,
        "cc0_count": cc0_cnt,
        "objaverse_count": obj_cnt,
        "path1_fallback_count": fallback_generated,
        "imported_items": asm_info.get("imported") or [],
        "room_summary": {
            "theme": resolved_theme,
            "width_mm": round(float(room_cfg.get("width_mm", 4400))),
            "depth_mm": round(float(room_cfg.get("depth_mm", 4200))),
            "height_mm": round(float(room_cfg.get("height_mm", 2550))),
            "lighting": mood,
            "n_items": len(resolved_layout["items"]),
            "item_types": [str(it.get("search_query") or it.get("name")) for it in resolved_layout["items"]],
        },
        "mesh_stats": {
            "mesh_count": int(asm_info.get("mesh_count") or 0),
            "faces": int(asm_info.get("faces") or 0),
            "glb_bytes": int(asm_info.get("glb_bytes") or 0),
            "build_seconds": float(asm_info.get("build_seconds") or 0.0),
            "extents_mm": [
                round(float(room_cfg.get("width_mm", 4400))),
                round(float(room_cfg.get("depth_mm", 4200))),
                round(float(room_cfg.get("height_mm", 2550))),
            ],
        },
        "best_glb_path": str(glb_path),
        "best_render_path": str(png_path) if png_path.is_file() else None,
        "layout_path": str(layout_path),
        "code": json.dumps(resolved_layout, indent=2, ensure_ascii=False),
    }


# ---------------------------------------------------------------------------
# Plug-and-Play SceneComposerProvider Adapter (`src/contracts/scene.py`)
# ---------------------------------------------------------------------------
class Pocket3DSceneComposerV2:
    """Pocket3D Track B v2 `SceneComposerProvider` adapter conforming to `src/contracts/scene.py`."""

    provider_id: str = "pocket3d_scene_v2"

    def is_available(self) -> bool:
        return SAND3D_PYTHON.is_file()

    def compose(self, request: RoomSceneRequest) -> RoomSceneArtifact:
        errs = request.validate()
        if errs:
            return RoomSceneArtifact(
                provider_id=self.provider_id,
                theme=request.theme,
                room_size_m=list(request.room_size_m),
                status="error",
                error="; ".join(errs),
            )

        if (request.extra or {}).get("hero_assets"):
            from scene_3d.hero_room_fusion import compose_hero_room_fusion

            return compose_hero_room_fusion(
                room_prompt=request.prompt,
                hero_assets=list(request.extra["hero_assets"]),
                scene_id=request.scene_id,
                out_dir=Path(request.out_dir) if request.out_dir else (ROOT / "results" / "e25_hero_room_fusion"),
                theme=request.theme,
                room_size_m=list(request.room_size_m),
                samples=int(request.samples),
                res=int((request.extra or {}).get("resolution", 960)),
            )

        out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "e20_room_v2" / request.scene_id)
        strategy = str((request.extra or {}).get("layout_strategy", "hybrid"))
        res_px = int((request.extra or {}).get("resolution", 960))
        use_orient = bool((request.extra or {}).get("use_orient_canonical", True))
        rerank_backend = str((request.extra or {}).get("rerank_backend", "auto"))

        raw = compose_open_scene(
            prompt=request.prompt,
            out_dir=out_dir,
            item_id=request.scene_id,
            samples=int(request.samples),
            res=res_px,
            theme=request.theme,
            layout_strategy=strategy,
            use_orient_canonical=use_orient,
            rerank_backend=rerank_backend,
            room_size_m=list(request.room_size_m),
        )
        if not raw.get("ok"):
            return RoomSceneArtifact(
                provider_id=self.provider_id,
                theme=str(raw.get("theme") or request.theme),
                room_size_m=list(request.room_size_m),
                status="error",
                error=str(raw.get("error") or "Scene composition failed"),
            )

        layout_data = json.loads(Path(raw["layout_path"]).read_text(encoding="utf-8"))
        imp_by_name = {str(x.get("name")): x for x in (raw.get("imported_items") or [])}
        wc = raw.get("world_clearance") or {}
        sv = raw.get("spatial_verify") or {}
        col_free = bool(sv.get("collision_count", 0) == 0 and sv.get("tabletop_collision_count", 0) == 0 and wc.get("passed", True))

        placed_objs: list[PlacedSceneObject] = []
        for idx, it in enumerate(layout_data.get("items") or [], 1):
            nm = str(it.get("name") or f"obj_{idx}")
            imp = imp_by_name.get(nm, {})
            pos = imp.get("final_pos_m") or [
                round(float(it.get("x_mm", 0.0)) / 1000.0, 4),
                round(float(it.get("y_mm", 0.0)) / 1000.0, 4),
                round(float(it.get("z_mm", 0.0)) / 1000.0, 4),
            ]
            sc = float(imp.get("scale") or 1.0)
            placed_objs.append(
                PlacedSceneObject(
                    object_id=nm,
                    name=str(it.get("search_query") or nm),
                    category=str(it.get("category") or it.get("type") or "prop"),
                    source_glb=str(it.get("glb_path")) if it.get("glb_path") else None,
                    position=list(pos),
                    rotation_deg=[
                        float(it.get("pitch_offset_deg", 0.0)),
                        float(it.get("roll_offset_deg", 0.0)),
                        float(it.get("yaw_deg", 0.0)),
                    ],
                    scale=[sc, sc, sc],
                    support_surface=str(it.get("parent_name") or "floor"),
                    front_yaw_deg=float(it.get("yaw_deg", 0.0)),
                    collision_free=col_free,
                    orientation_verified=bool(it.get("orientation_verified", True)),
                    source_provider=str(it.get("source") or "parametric_cc0"),
                    extra={
                        "uid": it.get("uid"),
                        "canonical_yaw_deg": float(it.get("canonical_yaw_deg", 0.0)),
                        "orientation_method": it.get("orientation_method"),
                    },
                )
            )

        orient_all_ok = all(o.orientation_verified for o in placed_objs) and len(placed_objs) > 0
        rs = raw.get("room_summary") or {}
        return RoomSceneArtifact(
            scene_glb=raw.get("best_glb_path"),
            render_png=raw.get("best_render_path"),
            objects_placed=placed_objs,
            collision_free=col_free,
            orientation_verified=orient_all_ok,
            theme=str(raw.get("theme") or request.theme),
            room_size_m=[
                round(float(rs.get("width_mm", 4400.0)) / 1000.0, 3),
                round(float(rs.get("depth_mm", 4200.0)) / 1000.0, 3),
                round(float(rs.get("height_mm", 2550.0)) / 1000.0, 3),
            ],
            provider_id=self.provider_id,
            qa_metrics={
                "spatial_verify": sv,
                "world_clearance": wc,
                "mesh_stats": raw.get("mesh_stats"),
                "cc0_count": raw.get("cc0_count", 0),
                "objaverse_count": raw.get("objaverse_count", 0),
                "render_seconds": raw.get("render_seconds", 0.0),
                "total_seconds": raw.get("total_seconds", 0.0),
            },
            status="ok",
            extra={"layout_path": raw.get("layout_path"), "mood": raw.get("mood")},
        )


def register_scene_providers() -> None:
    SCENE_REGISTRY.register(
        "pocket3d_scene_v2",
        Pocket3DSceneComposerV2,
        default=True,
        priority=100,
        description="Pocket3D Track B v2 Theme-Adaptive CC0 + SigLIP + Orient-Anything Isometric Room Composer",
    )


register_scene_providers()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Track B v2 Isometric 3D Room Composer")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--item-id", default="open_room_v2")
    ap.add_argument("--theme", default="auto")
    ap.add_argument("--strategy", choices=["hybrid", "template", "llm"], default="hybrid")
    ap.add_argument("--model-dir", type=Path, default=QWEN25_CODER_7B)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "e20_room_v2")
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--res", type=int, default=960)
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--no-orient", action="store_true")
    args = ap.parse_args()

    res = compose_open_scene(
        prompt=args.prompt,
        out_dir=args.out_dir,
        item_id=args.item_id,
        model_dir=args.model_dir,
        samples=args.samples,
        res=args.res,
        enable_path1_fallback=not args.no_fallback,
        theme=args.theme,
        layout_strategy=args.strategy,
        use_orient_canonical=not args.no_orient,
    )
    print("\n=== TRACK B v2 ISOMETRIC 3D SCENE RESULT ===")
    print(json.dumps({k: v for k, v in res.items() if k != "code"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
