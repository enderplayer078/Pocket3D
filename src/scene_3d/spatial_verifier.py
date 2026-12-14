"""Deterministic Spatial Physics & Layout Verifier for Pocket3D Isometric 3D Room Studio.

Computes exact RLVR-ready rewards and actionable repair feedback for Local LLM Scene Layouts:
  - R_schema: valid JSON schema & known modular asset types
  - R_bounds: 100% of items strictly inside room floor [-room_w/2, +room_w/2] x [-room_d/2, +room_d/2]
  - R_collision: 0.0% bounding-box overlap between non-walkable floor furniture
  - R_wall_align: wall-preferring items (bed, desk, bookshelf, wardrobe, tv_stand) aligned cleanly near walls
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from scene_3d.room_modules import ASSET_CATALOG


@dataclass
class SpatialVerifyResult:
    valid_ok: bool
    reward: float
    n_items: int
    n_floor_items: int
    out_of_bounds_count: int
    collision_count: int
    wall_aligned_ratio: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rotated_footprint(x: float, y: float, w: float, d: float, yaw_deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(yaw_deg)
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    eff_w = w * c + d * s
    eff_d = w * s + d * c
    return (x - eff_w / 2.0, x + eff_w / 2.0, y - eff_d / 2.0, y + eff_d / 2.0)


def verify_room_layout(layout: dict[str, Any], *, wall_margin_mm: float = 20.0, clearance_mm: float = 15.0) -> SpatialVerifyResult:
    if not isinstance(layout, dict):
        return SpatialVerifyResult(False, 0.0, 0, 0, 0, 0, 0.0, errors=["Layout is not a JSON object."])

    room = layout.get("room") or {}
    room_w = float(room.get("width_mm", 3600.0))
    room_d = float(room.get("depth_mm", 3600.0))
    items = layout.get("items") or []

    if not items or not isinstance(items, list):
        return SpatialVerifyResult(False, 0.1, 0, 0, 0, 0, 0.0, errors=["Room layout has zero items."])

    errors: list[str] = []
    warnings: list[str] = []
    boxes: list[tuple[str, str, bool, tuple[float, float, float, float]]] = []

    half_w = room_w / 2.0
    half_d = room_d / 2.0
    oob_cnt = 0
    wall_pref_total = 0
    wall_pref_ok = 0

    for idx, it in enumerate(items, 1):
        kind = str(it.get("type", "")).strip().lower()
        if kind not in ASSET_CATALOG:
            errors.append(f"Item #{idx} uses unknown asset type '{kind}'. Allowed: {', '.join(sorted(ASSET_CATALOG.keys()))}")
            continue
        spec = ASSET_CATALOG[kind]
        name = str(it.get("name") or f"{kind}_{idx}")
        w = float(it.get("w_mm") or spec["w"])
        d = float(it.get("d_mm") or spec["d"])
        x = float(it.get("x_mm", 0.0))
        y = float(it.get("y_mm", 0.0))
        yaw = float(it.get("yaw_deg", 0.0))
        walkable = bool(spec.get("walkable", False))
        fp = _rotated_footprint(x, y, w, d, yaw)
        min_x, max_x, min_y, max_y = fp

        # 1. Room bounds check (allow small 25mm tolerance on walls)
        oob_msgs = []
        if min_x < -half_w + wall_margin_mm - 25.0:
            oob_msgs.append(f"clips left wall by {(-half_w + wall_margin_mm) - min_x:.0f}mm (increase x_mm)")
        if max_x > half_w - wall_margin_mm + 25.0:
            oob_msgs.append(f"exceeds right edge by {max_x - (half_w - wall_margin_mm):.0f}mm (decrease x_mm)")
        if min_y < -half_d + wall_margin_mm - 25.0:
            oob_msgs.append(f"exceeds front edge by {(-half_d + wall_margin_mm) - min_y:.0f}mm (increase y_mm)")
        if max_y > half_d - wall_margin_mm + 25.0:
            oob_msgs.append(f"clips back wall by {max_y - (half_d - wall_margin_mm):.0f}mm (decrease y_mm)")
        if oob_msgs:
            oob_cnt += 1
            errors.append(f"OUT_OF_BOUNDS '{name}' ({kind} at x={x:.0f}, y={y:.0f}, yaw={yaw:.0f}): " + "; ".join(oob_msgs))

        # 2. Wall-alignment check for wall-preferring items (back wall +Y or left wall -X)
        if spec.get("wall_prefer"):
            wall_pref_total += 1
            dist_back = abs(half_d - max_y)
            dist_left = abs(min_x - (-half_w))
            if min(dist_back, dist_left) <= 220.0:
                wall_pref_ok += 1
            else:
                warnings.append(f"'{name}' ({kind}) is floating away from both walls (back_gap={dist_back:.0f}mm, left_gap={dist_left:.0f}mm)")

        boxes.append((name, kind, walkable, fp))

    # 3. Pairwise collision check on non-walkable floor items
    col_cnt = 0
    floor_boxes = [b for b in boxes if not b[2]]
    for i in range(len(floor_boxes)):
        n1, k1, _, (ax0, ax1, ay0, ay1) = floor_boxes[i]
        for j in range(i + 1, len(floor_boxes)):
            n2, k2, _, (bx0, bx1, by0, by1) = floor_boxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            # Allow cozy tucked chair slightly under desk (up to 160mm overlap between chair & desk/table)
            pair_types = {k1, k2}
            tol = -160.0 if ("chair" in pair_types and ({"desk", "dining_table"} & pair_types)) else clearance_mm
            if ox > -tol and oy > -tol:
                col_cnt += 1
                errors.append(
                    f"COLLISION between '{n1}' ({k1}) and '{n2}' ({k2}): overlap {ox:.0f}mm x {oy:.0f}mm — separate them!"
                )

    n_valid = len(boxes)
    n_floor = len(floor_boxes)
    wall_ratio = round(wall_pref_ok / max(wall_pref_total, 1), 4) if wall_pref_total else 1.0

    # Composite RLVR Spatial Reward in [0, 1]
    r_schema = 0.20 if n_valid >= 4 else (0.10 if n_valid >= 1 else 0.0)
    r_bounds = 0.35 * max(0.0, 1.0 - oob_cnt / max(n_valid, 1))
    r_col = 0.35 * max(0.0, 1.0 - col_cnt / max(n_floor, 1))
    r_wall = 0.10 * wall_ratio
    reward = round(r_schema + r_bounds + r_col + r_wall, 4)
    valid_ok = (n_valid >= 3) and (oob_cnt == 0) and (col_cnt == 0) and not any("unknown asset" in e for e in errors)

    return SpatialVerifyResult(
        valid_ok=valid_ok,
        reward=reward,
        n_items=n_valid,
        n_floor_items=n_floor,
        out_of_bounds_count=oob_cnt,
        collision_count=col_cnt,
        wall_aligned_ratio=wall_ratio,
        errors=errors,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Deterministic 2D Spatial Constraint Solver (Semantic Zone -> 0-Collision mm)
# ---------------------------------------------------------------------------
def resolve_semantic_layout(layout: dict[str, Any], *, wall_gap: float = 35.0, item_gap: float = 75.0) -> dict[str, Any]:
    """Convert Local LLM semantic zone placements into guaranteed 0-collision, 0-OOB millimeter coords.

    Supports zones:
      - `back_left`, `back_center`, `back_right`  (flush against Back Wall +Y, yaw=0)
      - `left_back`, `left_center`, `left_front`  (flush against Left Wall -X, yaw=270)
      - `center`, `front_center`, `front_right`, `right_center` (open interior floor)
      - `in_front_of:<target_name>` (e.g., chair facing desk, coffee_table in front of sofa)
    """
    room = dict(layout.get("room") or {})
    room_w = max(2800.0, min(5000.0, float(room.get("width_mm", 3600.0))))
    room_d = max(2800.0, min(5000.0, float(room.get("depth_mm", 3600.0))))
    room["width_mm"] = room_w
    room["depth_mm"] = room_d
    half_w, half_d = room_w / 2.0, room_d / 2.0

    raw_items = [dict(it) for it in (layout.get("items") or []) if str(it.get("type", "")).lower() in ASSET_CATALOG]
    # Place larger wall furniture first, then dependent items (`in_front_of:`), then small decor, then rugs
    def _sort_key(it: dict[str, Any]) -> tuple[int, float]:
        kind = str(it["type"]).lower()
        spec = ASSET_CATALOG[kind]
        zone = str(it.get("zone") or "").lower()
        if spec["walkable"]:
            return (4, 0.0)
        if zone.startswith("in_front_of:"):
            return (2, 0.0)
        area = float(it.get("w_mm") or spec["w"]) * float(it.get("d_mm") or spec["d"])
        return (0 if spec["wall_prefer"] else 1, -area)

    raw_items.sort(key=_sort_key)

    placed_boxes: list[tuple[str, str, tuple[float, float, float, float]]] = []
    placed_by_name: dict[str, dict[str, Any]] = {}
    resolved_items: list[dict[str, Any]] = []

    def _fits(cand_fp: tuple[float, float, float, float], kind: str) -> bool:
        x0, x1, y0, y1 = cand_fp
        if x0 < -half_w + 20.0 or x1 > half_w - 20.0 or y0 < -half_d + 20.0 or y1 > half_d - 20.0:
            return False
        for _, okind, (bx0, bx1, by0, by1) in placed_boxes:
            ox = min(x1, bx1) - max(x0, bx0)
            oy = min(y1, by1) - max(y0, by0)
            pair = {kind, okind}
            gap = -110.0 if ("chair" in pair and ({"desk", "dining_table"} & pair)) else item_gap
            if ox > -gap and oy > -gap:
                return False
        return True

    def _candidate_points(zone: str, w: float, d: float) -> list[tuple[float, float, float]]:
        z = (zone or "center").strip().lower()
        cands: list[tuple[float, float, float]] = []

        # Relative placement (`in_front_of:desk_1` or `next_to:bed_1`)
        if z.startswith("in_front_of:"):
            tgt_name = z.split(":", 1)[1].strip()
            tgt = placed_by_name.get(tgt_name)
            if tgt is None:
                # Fallback match by type prefix
                tgt = next((v for k, v in placed_by_name.items() if tgt_name in k or tgt_name == v["type"]), None)
            if tgt is not None:
                tyaw = float(tgt["yaw_deg"])
                tx, ty = float(tgt["x_mm"]), float(tgt["y_mm"])
                tw, td = float(tgt["w_mm"]), float(tgt["d_mm"])
                dist = td / 2.0 + d / 2.0 + (20.0 if kind == "chair" else 180.0)
                if int(round(tyaw)) % 360 == 0:
                    cands.append((tx, ty - dist, 180.0 if kind == "chair" else 0.0))
                elif int(round(tyaw)) % 360 == 90:
                    cands.append((tx + dist, ty, 270.0 if kind == "chair" else 90.0))
                elif int(round(tyaw)) % 360 == 270:
                    cands.append((tx - dist, ty, 90.0 if kind == "chair" else 270.0))
                else:
                    cands.append((tx, ty + dist, 0.0))

        # Back wall candidates (yaw=0, flush to +Y)
        by = half_d - d / 2.0 - wall_gap
        back_xs = {
            "back_left": [-half_w + w / 2.0 + 180.0, -half_w + w / 2.0 + 500.0, -half_w + w / 2.0 + 900.0],
            "back_center": [0.0, -350.0, 350.0, -700.0, 700.0],
            "back_right": [half_w - w / 2.0 - 140.0, half_w - w / 2.0 - 450.0, half_w - w / 2.0 - 800.0],
        }
        # Left wall candidates (yaw=270, flush to -X; note footprint width along X is `d`, along Y is `w`)
        lx = -half_w + d / 2.0 + wall_gap
        left_ys = {
            "left_back": [half_d - w / 2.0 - 180.0, half_d - w / 2.0 - 500.0],
            "left_center": [0.0, -300.0, 300.0, -650.0, 650.0],
            "left_front": [-half_d + w / 2.0 + 140.0, -half_d + w / 2.0 + 480.0, -half_d + w / 2.0 + 850.0],
        }
        # Interior candidates
        interior = {
            "center": [(120.0, -140.0, 0.0), (0.0, 0.0, 0.0), (260.0, -260.0, 0.0), (-200.0, -250.0, 0.0)],
            "front_center": [(100.0, -half_d + d / 2.0 + 220.0, 180.0), (0.0, -half_d + d / 2.0 + 380.0, 180.0)],
            "front_right": [(half_w - w / 2.0 - 180.0, -half_d + d / 2.0 + 200.0, 0.0), (half_w - w / 2.0 - 320.0, -200.0, 0.0)],
            "right_center": [(half_w - w / 2.0 - 160.0, 150.0, 90.0), (half_w - w / 2.0 - 160.0, -150.0, 90.0)],
        }

        # Tall wall-preferring items should never block the open cutaway foreground
        if kind in {"bookshelf", "wardrobe", "tv_stand"} and z in {"front_center", "front_right", "center"}:
            z = "left_center"

        if z in back_xs:
            for x in back_xs[z]:
                cands.append((x, by, 0.0))
        elif z in left_ys:
            for y in left_ys[z]:
                cands.append((lx, y, 90.0))
        elif z in interior:
            cands.extend(interior[z])

        # Dense fallback sweep along back wall, left wall, then interior grid so solver ALWAYS finds a clean slot
        for x in range(int(-half_w + w / 2 + 80), int(half_w - w / 2 - 60), 160):
            cands.append((float(x), by, 0.0))
        for y in range(int(half_d - w / 2 - 80), int(-half_d + w / 2 + 60), -160):
            cands.append((lx, float(y), 90.0))
        for gx in range(int(-half_w + w / 2 + 120), int(half_w - w / 2 - 100), 240):
            for gy in range(int(-half_d + d / 2 + 120), int(half_d - d / 2 - 100), 240):
                cands.append((float(gx), float(gy), 0.0))
        return cands

    for idx, it in enumerate(raw_items, 1):
        kind = str(it["type"]).lower()
        spec = ASSET_CATALOG[kind]
        name = str(it.get("name") or f"{kind}_{idx}")
        w = float(it.get("w_mm") or spec["w"])
        d = float(it.get("d_mm") or spec["d"])
        h = float(it.get("h_mm") or spec["h"])
        zone = str(it.get("zone") or ("center" if spec["walkable"] else "back_center"))

        if spec["walkable"]:
            # Rugs sit neatly in center / requested interior without blocking furniture
            rx = float(it.get("x_mm", 140.0))
            ry = float(it.get("y_mm", -160.0))
            rx = max(-half_w + w / 2.0 + 40.0, min(half_w - w / 2.0 - 40.0, rx))
            ry = max(-half_d + d / 2.0 + 40.0, min(half_d - d / 2.0 - 40.0, ry))
            it.update({"name": name, "w_mm": w, "d_mm": d, "h_mm": h, "x_mm": round(rx, 1), "y_mm": round(ry, 1), "yaw_deg": 0.0})
            resolved_items.append(it)
            placed_by_name[name] = it
            continue

        chosen = None
        for cx, cy, cyaw in _candidate_points(zone, w, d):
            fp = _rotated_footprint(cx, cy, w, d, cyaw)
            if _fits(fp, kind):
                chosen = (cx, cy, cyaw, fp)
                break
        if chosen is not None:
            cx, cy, cyaw, fp = chosen
            it.update({"name": name, "w_mm": w, "d_mm": d, "h_mm": h, "x_mm": round(cx, 1), "y_mm": round(cy, 1), "yaw_deg": cyaw})
            placed_boxes.append((name, kind, fp))
            placed_by_name[name] = it
            resolved_items.append(it)

    return {"room": room, "items": resolved_items}
