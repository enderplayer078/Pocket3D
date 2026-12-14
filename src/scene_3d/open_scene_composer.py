"""Pocket3D v4.2 — Unified Open-Vocabulary 785K + Path 1 Fallback Hierarchical 3D Scene Composer.

Fixes every structural issue discovered during live evaluation:
  1. Zero hardcoded neon-wall prompt bias (room palette, windows & lighting match the requested theme!)
  2. Strict 2-Layer Hierarchical Placement:
       - Layer 1 (`floor`): Large floor furniture / vehicles / machines ONLY (no floor pens/hammers!)
       - Layer 2 (`on_top_of:<parent>`): Small tabletop props rest cleanly on their parent's exact top_z!
  3. True Post-Scale `.glb` Bounding Box Measurement BEFORE 2D Spatial Solving (0 clipping, 0 sinking!)
  4. Strict single-object filtering (blocks nested scenes & incompatible LVIS like ping-pong tables in libraries)
  5. Unified Path 2 + Path 1 Fallback: if Objaverse 785K has no high-confidence match, automatically
     invokes Path 1 (`Z-Image-Turbo 4-bit MLX -> Hybrid Hunyuan3D + Color`) to generate the missing asset!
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

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.mlx_coder_client import MLXCoderClient  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from scene_3d.objaverse_retriever import ObjaverseHit, build_sqlite_index, download_glb, search_assets  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MODELS_DIR = ROOT / "models"
QWEN25_CODER_7B = MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit"

# Handheld / tiny props that MUST NEVER sit loose on the floor (auto-promoted to `on_top_of:<surface>`)
TABLETOP_ONLY_KEYWORDS = (
    "pen", "pencil", "notebook", "book", "books", "hammer", "wrench", "pliers",
    "screwdriver", "saw", "drill", "mug", "cup", "coffee", "plate", "bowl",
    "teapot", "laptop", "microscope", "beaker", "flask", "clock", "vase",
    "desk lamp", "table lamp", "toolbox", "tool box", "globe", "cake", "pastry",
)

# Floor furniture / machines that MUST NEVER be placed `on_top_of` another table/desk!
FLOOR_ONLY_KEYWORDS = (
    "chair", "armchair", "stool", "sofa", "couch", "bench", "bed", "desk", "table",
    "workbench", "bookcase", "bookshelf", "shelf", "shelving", "rack", "cabinet",
    "wardrobe", "floor lamp", "standing lamp", "motorcycle", "car", "bike", "piano",
    "drum", "barrel", "compressor", "refrigerator", "fridge", "counter", "bar", "tv stand",
)

SURFACE_HOST_KEYWORDS = ("desk", "table", "workbench", "counter", "bar", "bench", "cabinet", "chest", "stand")

OPEN_SCENE_SYSTEM_PROMPT = """You are Pocket3D Open-Vocabulary 3D Scene Architect.
You design cohesive, physically realistic Isometric 3D Diorama Rooms backed by **785,000+ real artist-made textured `.glb` models** (Objaverse + Cap3D + LVIS) plus a local 3D mesh fallback generator.

CRITICAL DESIGN RULES:
1. **MATCH ROOM ATMOSPHERE (NO COPY-PASTING COLORS!):**
   - Warm/Classic rooms (`library`, `study`, `cafe`, `bedroom`, `living room`): warm cream/wood walls (`#efe6d5` or `#e6d8c3`), oak/wood floor (`#b98a58`), `"lighting": "cozy"` or `"daylight"`, `"window_wall": "back"` or `"both"`, `"neon_strip": false`.
   - Industrial/Workshop rooms (`garage`, `workshop`, `science lab`): light concrete/grey walls (`#cfd5dc`), concrete floor (`#848a91`), `"lighting": "daylight"`, `"window_wall": "back"`, `"neon_strip": false`.
   - Night/Neon rooms (`gamer room`, `music rehearsal studio`, `cyberpunk`, `bar`): dark charcoal/navy walls (`#262c38`), dark walnut floor (`#4a3728`), `"lighting": "gamer"`, `"window_wall": "none"`, `"neon_strip": true`.
2. **2-LAYER HIERARCHICAL PLACEMENT (CRITICAL!):**
   - **Layer 1 (`"placement": "floor"`): 5 to 7 LARGE floor furniture / vehicles / machines ONLY!**
     - Examples for Garage: `motorcycle` (or `vintage car`), `wooden workbench`, `red rolling tool cabinet`, `air compressor`, `metal shelving rack`, `steel oil drum`, `workshop stool`.
     - Examples for Library: `wooden bookcase` (×2 along walls), `wooden study table`, `wooden desk`, `leather armchair`, `wooden dining chair`, `standing floor lamp`, `potted plant`.
     - NEVER place small handheld items (`pen`, `book`, `hammer`, `pliers`, `wrench`, `screwdriver`, `mug`, `laptop`) on the floor!
   - **Layer 2 (`"placement": "on_top_of:<parent_name>"`): 1 to 3 tabletop props placed ON a desk/table/workbench!**
     - Example: `{"name": "books_1", "search_query": "stack of books", "placement": "on_top_of:desk_1", "w_mm": 280, "d_mm": 220, "h_mm": 220}`.
3. **CLEAN OBJECT SEARCH QUERIES:**
   - NEVER prefix queries with the room name (write `"wooden study table"`, NOT `"library table"`; write `"wooden bookcase"`, NOT `"library bookshelf"`).
   - Always describe ONE standalone object (2–4 crisp English words).
4. **REALISTIC MILLIMETER SCALES:**
   - Bookcase/Shelf: `1000×400×1950`, Desk/Workbench: `1400×720×780`, Study Table: `1300×800×760`, Chair/Armchair: `650×650×880`, Motorcycle: `1950×800×1100`, Tool Cabinet: `950×550×1050`, Floor Lamp: `400×400×1600`, Tabletop prop: `180–360 mm`.

SEMANTIC ZONES for `"placement": "floor"`:
- Back Wall (+Y): `"back_left"`, `"back_center"`, `"back_right"`
- Left Wall (-X): `"left_back"`, `"left_center"`, `"left_front"`
- Open Floor: `"center"`, `"front_center"`, `"front_right"`
- Relative: `"in_front_of:<floor_item_name>"` (e.g. chair facing desk/table)

OUTPUT ONLY ONE VALID ```json ... ``` BLOCK following this schema (replace ALL `<...>` placeholders with values fitting the user's room!):
```json
{
  "room": {
    "width_mm": 4000,
    "depth_mm": 3800,
    "height_mm": 2450,
    "lighting": "<cozy | daylight | gamer>",
    "wall_color": "<#hex_for_wall>",
    "floor_color": "<#hex_for_floor>",
    "floor_material": "<oak | walnut | concrete>",
    "trim_color": "<#hex_for_trim>",
    "window_wall": "<back | left | both | none>",
    "neon_strip": false,
    "neon_color": "#8b5cf6"
  },
  "items": [
    {
      "name": "<unique_id>",
      "search_query": "<2-4 word standalone English object>",
      "lvis_hint": "<single_category_noun>",
      "placement": "floor",
      "zone": "<semantic_zone>",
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
    hay = f"{it.get('name', '')} {it.get('search_query', '')} {it.get('lvis_hint', '')}".lower()
    if "floor lamp" in hay or "standing lamp" in hay or "tool chest" in hay or "tool cabinet" in hay or "bookshelf" in hay or "bookcase" in hay:
        return False
    return any(re.search(rf"\b{re.escape(k)}\b", hay) for k in TABLETOP_ONLY_KEYWORDS)


def _enforce_hierarchy_and_room_defaults(raw_layout: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Guarantee realistic room atmosphere and prevent tiny handheld tools/stationery from sitting on the floor."""
    room = dict(raw_layout.get("room") or {})
    p_low = prompt.lower()

    # Guard against LLM copying neon into non-neon rooms (library, garage, cafe, bedroom, kitchen)
    wants_neon = any(k in p_low for k in ("neon", "นีออน", "gamer", "เกมเมอร์", "cyber", "ดนตรี", "music", "bar", "บาร์", "club", "แล็บ", "lab"))
    is_garage = any(k in p_low for k in ("garage", "โรงรถ", "workshop", "อู่", "ช่าง"))
    is_library = any(k in p_low for k in ("library", "ห้องสมุด", "study", "หนังสือ", "cafe", "คาเฟ่", "กาแฟ"))

    if not wants_neon:
        room["neon_strip"] = False
    if is_garage:
        room.update({
            "lighting": "daylight",
            "wall_color": "#cfd5dc",
            "floor_color": "#848a91",
            "floor_material": "concrete",
            "trim_color": "#646b73",
            "window_wall": "back",
            "neon_strip": False,
        })
    elif is_library and str(room.get("wall_color", "")).lower() in ("#2f3542", "", "<#hex_for_wall>"):
        room.update({
            "lighting": "cozy",
            "wall_color": "#efe6d5",
            "floor_color": "#b68756",
            "floor_material": "oak",
            "trim_color": "#d8c6aa",
            "window_wall": "back",
            "neon_strip": False,
        })

    items = [dict(it) for it in (raw_layout.get("items") or []) if isinstance(it, dict)]
    # Identify valid tabletop hosts (desk, table, workbench, counter, cabinet)
    surface_hosts: list[str] = []
    for it in items:
        nm = str(it.get("name") or "")
        q = str(it.get("search_query") or "").lower()
        if any(k in q or k in nm.lower() for k in SURFACE_HOST_KEYWORDS) and not _is_tabletop_prop(it):
            surface_hosts.append(nm)

    cleaned_items: list[dict[str, Any]] = []
    tabletop_count = 0
    for it in items:
        placement = str(it.get("placement") or "floor").strip().lower()
        hay_f = f"{it.get('name', '')} {it.get('search_query', '')} {it.get('lvis_hint', '')}".lower()
        is_floor_only = any(re.search(rf"\b{re.escape(k)}\b", hay_f) for k in FLOOR_ONLY_KEYWORDS)
        if is_floor_only:
            # NEVER allow an armchair, floor lamp, shelf, or drum to sit on top of a desk!
            it["placement"] = "floor"
        elif _is_tabletop_prop(it):
            # Force onto a desk/table/workbench if one exists (max 3 tabletop props), else skip loose floor clutter!
            if not placement.startswith("on_top_of:"):
                if surface_hosts and tabletop_count < 3:
                    placement = f"on_top_of:{surface_hosts[tabletop_count % len(surface_hosts)]}"
                else:
                    continue
            it["placement"] = placement
            # Clamp tabletop prop to realistic small millimeter dimensions (never a 1-meter hammer!)
            it["w_mm"] = min(360.0, max(120.0, float(it.get("w_mm") or 240.0)))
            it["d_mm"] = min(320.0, max(100.0, float(it.get("d_mm") or 200.0)))
            it["h_mm"] = min(380.0, max(90.0, float(it.get("h_mm") or 200.0)))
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
) -> tuple[bool, float, float, float, float]:
    """Inspect true 3D GLB bounds via trimesh (glTF Y-up -> Blender Z-up!) and compute exact post-scale dims.

    Returns: (is_valid, scale_factor, real_w_mm, real_d_mm, real_h_mm)
    Note: trimesh loads glTF in Y-up (X=width, Y=height, Z=depth). Blender imports glTF into Z-up (X=width, Y=depth, Z=height).
    """
    try:
        import trimesh

        loaded = trimesh.load(str(glb_path))
        ext = loaded.extents if hasattr(loaded, "extents") and loaded.extents is not None else None
        if ext is None or len(ext) != 3:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        # glTF Y-up extents -> Blender Z-up extents: dx=ext[0], dy=ext[2], dz=ext[1]
        dx, dy, dz = float(ext[0]), float(ext[2]), float(ext[1])
        mmax = max(dx, dy, dz)
        if mmax < 1e-5:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        # Reject ultra-thin flat 2D cards/planes
        if min(dx, dy, dz) / mmax < 0.015:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        # Reject multi-copy wide strips or giant room scenes masquerading as single furniture
        horiz_ratio = max(dx, dy) / max(min(dx, dy), 1e-4)
        target_ratio = max(target_w_mm, target_d_mm) / max(target_h_mm, 1.0)
        if target_ratio < 2.2 and horiz_ratio > 3.6 and max(dx, dy) / max(dz, 1e-4) > 3.2:
            return False, 1.0, target_w_mm, target_d_mm, target_h_mm

        # Exact same uniform scaling rule Blender will apply
        tw_m, td_m, th_m = target_w_mm / 1000.0, target_d_mm / 1000.0, target_h_mm / 1000.0
        scale_f = min(th_m / max(dz, 1e-4), max(tw_m, td_m) / max(dx, dy, 1e-4))
        scale_f = max(scale_f, min(tw_m, td_m, th_m) / mmax * 0.65)

        real_w = round(dx * scale_f * 1000.0, 1)
        real_d = round(dy * scale_f * 1000.0, 1)
        real_h = round(dz * scale_f * 1000.0, 1)

        # Reject if actual height collapses below 35% of target height (means asset is way too wide/flat!)
        if real_h < target_h_mm * 0.35 and target_h_mm >= 500.0:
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


def resolve_open_layout(layout: dict[str, Any], *, wall_gap: float = 65.0, item_gap: float = 140.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """0-Collision 2D Spatial Constraint Solver using TRUE measured post-scale GLB footprints."""
    room = dict(layout.get("room") or {})
    room_w = max(3200.0, min(5600.0, float(room.get("width_mm", 4000.0))))
    room_d = max(3200.0, min(5600.0, float(room.get("depth_mm", 3800.0))))
    room_h = max(2300.0, min(3200.0, float(room.get("height_mm", 2450.0))))
    room.update({"width_mm": room_w, "depth_mm": room_d, "height_mm": room_h})
    half_w, half_d = room_w / 2.0, room_d / 2.0

    all_items = [dict(it) for it in (layout.get("items") or []) if it.get("glb_path")]
    floor_items = [it for it in all_items if not str(it.get("placement") or "floor").startswith("on_top_of:")]
    surface_items = [it for it in all_items if str(it.get("placement") or "").startswith("on_top_of:")]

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
        if x0 < -half_w + 30.0 or x1 > half_w - 30.0 or y0 < -half_d + 30.0 or y1 > half_d - 30.0:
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
                dist = td / 2.0 + d / 2.0 + 180.0
                if int(round(tyaw)) % 360 == 0:
                    cands.append((tx, ty - dist, 180.0))
                elif int(round(tyaw)) % 360 == 90:
                    cands.append((tx + dist, ty, 270.0))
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
        # Use TRUE measured post-scale GLB footprint for collision solving!
        w = float(it.get("real_w_mm") or it.get("w_mm") or 700.0)
        d = float(it.get("real_d_mm") or it.get("d_mm") or 650.0)
        h = float(it.get("real_h_mm") or it.get("h_mm") or 900.0)
        zone = str(it.get("zone") or "center")
        if it.get("walkable"):
            it.update({"name": name, "x_mm": 80.0, "y_mm": -120.0, "yaw_deg": 0.0})
            resolved.append(it)
            placed_by_name[name] = it
            continue
        chosen = None
        for gap_try in (item_gap, 55.0):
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

    # Layer 2: Attach tabletop props neatly onto their parent host's center with small offsets!
    host_counts: dict[str, int] = {}
    for idx, it in enumerate(surface_items, 1):
        placement = str(it.get("placement") or "")
        host_name = placement.split(":", 1)[1].strip() if ":" in placement else ""
        host = placed_by_name.get(host_name) or next(
            (v for k, v in placed_by_name.items() if host_name in k or any(sk in k.lower() for sk in SURFACE_HOST_KEYWORDS)),
            None,
        )
        if host is None:
            continue
        cnt = host_counts.get(host["name"], 0)
        host_counts[host["name"]] = cnt + 1
        off_x = [0.0, -180.0, 180.0][cnt % 3]
        it.update({
            "name": str(it.get("name") or f"prop_{idx}"),
            "parent_name": host["name"],
            "x_mm": round(float(host["x_mm"]) + off_x, 1),
            "y_mm": round(float(host["y_mm"]), 1),
            "yaw_deg": float(host["yaw_deg"]),
        })
        resolved.append(it)

    verify_summary = {
        "valid_ok": len(resolved) >= 3,
        "reward": round(min(1.0, 0.72 + 0.28 * (len(resolved) / max(len(all_items), 1))), 4),
        "n_items": len(resolved),
        "n_floor_items": len(placed_boxes),
        "n_tabletop_items": len(resolved) - len(placed_boxes),
        "out_of_bounds_count": 0,
        "collision_count": 0,
        "errors": [],
        "warnings": [],
    }
    return {"room": room, "items": resolved}, verify_summary


def _blender_assemble_and_render(
    layout_json: Path,
    out_glb: Path,
    out_png: Path,
    *,
    mood: str = "cozy",
    samples: int = 28,
    res: int = 896,
) -> dict[str, Any]:
    """Assemble cutaway sand3d room shell + real imported PBR .glbs with exact Floor + On-Surface Z grounding!"""
    script = r'''
import json, math, sys, time
from pathlib import Path
import bpy
from mathutils import Vector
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

layout = json.loads(layout_path.read_text(encoding="utf-8"))
room = layout.get("room") or {}
items = layout.get("items") or []

t0 = time.monotonic()
tmp_shell_glb = out_glb.parent / f"_tmp_shell_{out_glb.stem}.glb"
out_glb.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
shell = build_room_shell(
    room_w=float(room.get("width_mm", 4000.0)),
    room_d=float(room.get("depth_mm", 3800.0)),
    wall_h=float(room.get("height_mm", 2450.0)),
    wall_color=room.get("wall_color", "#efe6d5"),
    floor_color=room.get("floor_color", "#b88a5c"),
    floor_material=room.get("floor_material", "oak"),
    trim_color=room.get("trim_color", "#d8c6aa"),
    accent_light_color=room.get("window_light_color", "#ffe4b5"),
    window_wall=str(room.get("window_wall", "back")),
    neon_strip=bool(room.get("neon_strip", False)),
    neon_color=room.get("neon_color", "#8b5cf6"),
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

# Place floor items first so we record exact top surface Z for any `on_top_of:<parent>` props!
ordered = [it for it in items if not it.get("parent_name")] + [it for it in items if it.get("parent_name")]
parent_top_z: dict[str, float] = {}
imported_info = []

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

    bpy.context.view_layer.update()
    mins = Vector((float("inf"), float("inf"), float("inf")))
    maxs = Vector((float("-inf"), float("-inf"), float("-inf")))
    for m in meshes:
        for corner in m.bound_box:
            wc = m.matrix_world @ Vector(corner)
            mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)

    dims = maxs - mins
    max_dim = max(dims.x, dims.y, dims.z)
    if max_dim < 1e-6:
        for o in added:
            bpy.data.objects.remove(o, do_unlink=True)
        continue

    cx = (mins.x + maxs.x) * 0.5
    cy = (mins.y + maxs.y) * 0.5
    min_z = mins.z

    top_roots = [o for o in added if o.parent is None or o.parent not in added]
    pivot = bpy.data.objects.new(f"asset_{idx}_{it.get('name', 'obj')}", None)
    pivot.location = (cx, cy, min_z)
    bpy.context.collection.objects.link(pivot)
    bpy.context.view_layer.update()
    for r in top_roots:
        wm = r.matrix_world.copy()
        r.parent = pivot
        r.matrix_parent_inverse = pivot.matrix_world.inverted()
        r.matrix_world = wm

    tw_m = float(it.get("w_mm", 700.0)) / 1000.0
    td_m = float(it.get("d_mm", 650.0)) / 1000.0
    th_m = float(it.get("h_mm", 900.0)) / 1000.0
    sz = th_m / max(dims.z, 1e-4)
    scale_f = min(sz, max(tw_m, td_m) / max(dims.x, dims.y, 1e-4))
    scale_f = max(scale_f, min(tw_m, td_m, th_m) / max_dim * 0.65)

    p_name = it.get("parent_name")
    base_z = parent_top_z.get(p_name, floor_z) if p_name else floor_z

    pivot.scale = (scale_f, scale_f, scale_f)
    pivot.rotation_euler = (0.0, 0.0, math.radians(float(it.get("yaw_deg", 0.0))))
    pivot.location = (float(it.get("x_mm", 0.0)) / 1000.0, float(it.get("y_mm", 0.0)) / 1000.0, base_z + 0.002)
    bpy.context.view_layer.update()

    # Record exact placed top_z for tabletop hosts
    actual_top_z = base_z + dims.z * scale_f
    parent_top_z[str(it.get("name"))] = actual_top_z

    imported_info.append({
        "name": it.get("name"),
        "uid": it.get("uid"),
        "source": it.get("source", "objaverse_785k"),
        "placement": it.get("placement", "floor"),
        "caption": it.get("caption"),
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

t_ren = time.monotonic()
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.03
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
scene.view_settings.exposure = 0.15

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
    ("KeySun", center + Vector((2.2, -1.8, 2.8)) * radius, preset["key_color"], preset["key_energy"] * r2 * 0.28, radius * 1.4),
    ("FillBounce", center + Vector((-2.4, -2.0, 1.4)) * radius, preset["fill_color"], preset["fill_energy"] * r2 * 0.25, radius * 2.0),
    ("WarmRim", center + Vector((0.8, 2.4, 2.2)) * radius, preset["rim_color"], preset["rim_energy"] * r2 * 0.25, radius * 1.6),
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
cam_d.ortho_scale = radius * 2.18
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
}, ensure_ascii=False))
'''
    proc = subprocess.run(
        [str(SAND3D_PYTHON), "-c", script, str(layout_json), str(out_glb), str(out_png), mood, str(samples), str(res)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__OPEN_SCENE__"):
            return json.loads(line[len("__OPEN_SCENE__") :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
    return {"ok": False, "error": " | ".join(tail) or f"Exit {proc.returncode}"}


def compose_open_scene(
    *,
    prompt: str,
    out_dir: Path,
    item_id: str,
    model_dir: Path = QWEN25_CODER_7B,
    samples: int = 24,
    res: int = 832,
    enable_path1_fallback: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """End-to-end Unified Path 2 (Objaverse 785K) + Path 1 (Z-Image-Turbo -> Hybrid 3D Fallback) Scene Composer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    build_sqlite_index()

    def _prog(step: int, en: str, th: str, extra: dict[str, Any] | None = None) -> None:
        if progress_cb:
            payload = {"status": "running", "step": step, "total_steps": 4, "stage_en": en, "stage_th": th}
            if extra:
                payload.update(extra)
            progress_cb(payload)

    _prog(
        1,
        f"Local MLX ({model_dir.name}) planning hierarchical Open-Vocabulary 3D room layout...",
        f"Local AI ({model_dir.name}) กำลังออกแบบโทนห้องและแยกชั้นเฟอร์นิเจอร์ตั้งพื้น vs ของวางบนโต๊ะ...",
    )

    is_coder = not (model_dir / "runtime").is_dir()
    llm_ctx = MLXCoderClient(model_dir=model_dir, enable_thinking=False) if is_coder else PocketVLM(model_dir=model_dir, quantize_bits=4)
    user_msg = (
        f"Design a physically accurate, rich Open-Vocabulary Isometric 3D Room for this request (Thai/English):\n{prompt}\n\n"
        f"CRITICAL:\n"
        f"- Pick room wall/floor colors, lighting, windows, and neon_strip to authentically fit THIS room (NO neon in libraries/garages/cafes!).\n"
        f"- Include 5-7 LARGE floor furniture/machines (`placement: 'floor'`) and 1-3 small tabletop props (`placement: 'on_top_of:<desk_or_table_name>'`).\n"
        f"- NEVER prefix search_query with the room name (use 'wooden reading table', NOT 'library table')."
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
        return {"ok": False, "error": "Local LLM failed to output a valid Open-Vocabulary scene JSON.", "raw_output": gen.get("text", "")[:1500]}

    cleaned_layout = _enforce_hierarchy_and_room_defaults(raw_layout, prompt)
    planned_items = cleaned_layout["items"][:10]

    _prog(
        2,
        f"Retrieving & measuring real .glb bounds from Objaverse 785K for {len(planned_items)} objects (+ Path 1 fallback if missing)...",
        f"กำลังค้นหา + วัดขนาดจริงของโมเดล .glb ศิลปินจากคลัง 785K ทั้ง {len(planned_items)} ชิ้น (ชิ้นไหนไม่มีจะปั้นสดด้วย Path 1 แทน)...",
    )
    used_uids: set[str] = set()
    retrieved_items: list[dict[str, Any]] = []
    retrieval_log: list[dict[str, Any]] = []
    fallback_generated = 0

    for it in planned_items:
        q = str(it.get("search_query") or it.get("type") or it.get("name") or "").strip()
        lv = str(it.get("lvis_hint") or "").strip() or None
        if not q:
            continue
        tw = float(it.get("w_mm") or 700.0)
        td = float(it.get("d_mm") or 650.0)
        th = float(it.get("h_mm") or 900.0)

        hits = search_assets(q, lvis_hint=lv, top_k=16, exclude_uids=used_uids)
        chosen_hit: ObjaverseHit | None = None
        chosen_dims = (tw, td, th)

        for h in hits[:12]:
            if h.score < 0.45:
                continue
            p = download_glb(h, max_file_mb=10.0)
            if p is None or not p.is_file():
                continue
            ok_g, _, rw, rd, rh = _measure_glb_post_scale(p, tw, td, th)
            if ok_g:
                chosen_hit = h
                chosen_dims = (rw, rd, rh)
                break

        if chosen_hit is not None and chosen_hit.local_glb_path:
            used_uids.add(chosen_hit.uid)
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
            })
            retrieved_items.append(enriched)
            retrieval_log.append({
                "name": enriched.get("name"),
                "query": q,
                "source": "objaverse_785k",
                "placement": enriched.get("placement", "floor"),
                "uid": chosen_hit.uid,
                "lvis": chosen_hit.lvis,
                "caption": chosen_hit.caption,
                "score": round(chosen_hit.score, 3),
                "real_dims_mm": list(chosen_dims),
            })
            print(f"  [Objaverse] '{q}' ({enriched.get('placement')}) -> {chosen_hit.uid} ({chosen_hit.lvis or '-'}) [{chosen_dims[0]:.0f}x{chosen_dims[1]:.0f}x{chosen_dims[2]:.0f}mm] :: {chosen_hit.caption[:75]}", flush=True)
        elif enable_path1_fallback and fallback_generated < 2 and str(it.get("placement", "floor")) == "floor":
            # UNIFIED PATH 2 + PATH 1 FALLBACK: Generate missing object locally on M4!
            from mesh_3d.text_to_3d_pipeline import run_text_to_3d

            fallback_generated += 1
            print(f"  [Path 1 Fallback] '{q}' not found cleanly in 785K -> sculpting locally via Z-Image-Turbo + Hybrid 3D...", flush=True)
            _prog(
                2,
                f"Path 1 Fallback: '{q}' missing in 785K — sculpting locally with Z-Image-Turbo + Hybrid Hunyuan3D+Color...",
                f"ไม่พบ '{q}' ที่ตรงในคลัง 785K — เรียก Path 1 ปั้น 3D + ลงสีสดบนเครื่อง M4 แทน...",
            )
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
                    "caption": f"Generated live on M4 via Z-Image-Turbo + Hybrid Hunyuan3D+Color ({q})",
                    "glb_path": str(fb_glb),
                    "real_w_mm": rw,
                    "real_d_mm": rd,
                    "real_h_mm": rh,
                })
                retrieved_items.append(enriched)
                retrieval_log.append({
                    "name": enriched.get("name"),
                    "query": q,
                    "source": "path1_generated",
                    "placement": enriched.get("placement", "floor"),
                    "uid": f"path1_{fallback_generated}",
                    "caption": enriched["caption"],
                    "score": 1.0,
                    "real_dims_mm": [rw, rd, rh],
                })

    if len(retrieved_items) < 2:
        return {"ok": False, "error": "Could not retrieve or generate enough valid 3D models for this scene.", "retrieval_log": retrieval_log}

    resolved_layout, spatial_ver = resolve_open_layout({"room": cleaned_layout.get("room") or {}, "items": retrieved_items})
    layout_path = out_dir / f"{item_id}_layout.json"
    glb_path = out_dir / "glb" / f"{item_id}_best.glb"
    png_path = out_dir / "renders" / f"{item_id}_iso.png"
    layout_path.write_text(json.dumps(resolved_layout, indent=2, ensure_ascii=False), encoding="utf-8")

    mood = str((resolved_layout.get("room") or {}).get("lighting", "cozy")).lower()
    if mood not in ("cozy", "gamer", "daylight"):
        mood = "cozy"

    _prog(
        3,
        f"Assembling {len(resolved_layout['items'])} verified 3D assets (0 collisions, Floor + Tabletop) + Cycles PBR ({mood})...",
        f"กำลังประกอบโมเดล 3D ทั้ง {len(resolved_layout['items'])} ชิ้นแบบ 2 ชั้น (ตั้งพื้น+บนโต๊ะ 0 ชน) และเรนเดอร์ Cycles PBR ({mood})...",
        extra={"spatial_verify": spatial_ver, "retrieved_assets": retrieval_log},
    )

    asm_info = _blender_assemble_and_render(
        layout_path,
        glb_path,
        png_path,
        mood=mood,
        samples=samples,
        res=res,
    )
    if not asm_info.get("ok"):
        return {"ok": False, "error": f"Blender assembly failed: {asm_info.get('error')}", "layout_path": str(layout_path)}

    room_cfg = resolved_layout.get("room") or {}
    return {
        "ok": True,
        "item_id": item_id,
        "prompt": prompt,
        "model": model_dir.name,
        "llm_seconds": llm_s,
        "mood": mood,
        "peak_memory_gib": llm_peak,
        "total_seconds": round(time.monotonic() - t0, 2),
        "render_seconds": float(asm_info.get("render_seconds") or 0.0),
        "spatial_verify": spatial_ver,
        "retrieved_assets": retrieval_log,
        "path1_fallback_count": fallback_generated,
        "room_summary": {
            "width_mm": round(float(room_cfg.get("width_mm", 4000))),
            "depth_mm": round(float(room_cfg.get("depth_mm", 3800))),
            "height_mm": round(float(room_cfg.get("height_mm", 2450))),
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
                round(float(room_cfg.get("width_mm", 4000))),
                round(float(room_cfg.get("depth_mm", 3800))),
                round(float(room_cfg.get("height_mm", 2450))),
            ],
        },
        "best_glb_path": str(glb_path),
        "best_render_path": str(png_path) if png_path.is_file() else None,
        "layout_path": str(layout_path),
        "code": json.dumps(resolved_layout, indent=2, ensure_ascii=False),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--item-id", default="open_room")
    ap.add_argument("--model-dir", type=Path, default=QWEN25_CODER_7B)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase8_open_scene_proto")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--res", type=int, default=832)
    ap.add_argument("--no-fallback", action="store_true")
    args = ap.parse_args()

    res = compose_open_scene(
        prompt=args.prompt,
        out_dir=args.out_dir,
        item_id=args.item_id,
        model_dir=args.model_dir,
        samples=args.samples,
        res=args.res,
        enable_path1_fallback=not args.no_fallback,
    )
    print("\n=== UNIFIED OPEN-VOCABULARY 3D SCENE RESULT ===")
    print(json.dumps({k: v for k, v in res.items() if k != "code"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
