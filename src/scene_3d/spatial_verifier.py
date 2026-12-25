"""LayoutVLM-Inspired Multi-Row Zone Solver, 2D Tabletop Sub-Grid Solver & Spatial Physics Verifier.

Fixes Root Cause #4 from `docs/TRACK_B_ISOMETRIC_BACKLOG.md`:
  1. Structured Multi-Row Zone Templates (`classroom_grid` 2x3 student desk+chair rows facing
     chalkboard, `aisle_rows` freestanding double-sided library bookcases + `reading_cluster`,
     `workshop_bay` garage workbench + pegboard + clear roller shutter vehicle bay, `cafe_seating`,
     `bedroom_suite`, `creative_studio`).
  2. Strict 2D Tabletop Sub-Grid Collision Solver (`solve_tabletop_layout`) operating in the host's
     rotated local `(u, v)` coordinate frame: guarantees 0 overlap between laptops/books/lamps/toolboxes
     and 0 overhang beyond table edges, with flat horizontal orientation enforcement.
  3. LayoutVLM-Inspired Pure-NumPy Continuous Spatial Refinement (`optimize_layout_continuous`):
     projects rotated 2D AABBs away from wall-margin violations and pairwise overlaps without CUDA ops.
  4. Unified Floor + Tabletop + Wall-Margin Verification (`verify_room_layout`, `verify_world_bounds_clearance`)
     inspired by `hd2d-world-builder` `check-clearance` — 100% backward compatible with existing callers.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from scene_3d.room_modules import ASSET_CATALOG, THEME_PRESETS, infer_room_theme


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
    n_tabletop_items: int = 0
    tabletop_collision_count: int = 0
    tabletop_overhang_count: int = 0
    min_wall_margin_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rotated_footprint(x: float, y: float, w: float, d: float, yaw_deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(yaw_deg)
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    eff_w = w * c + d * s
    eff_d = w * s + d * c
    return (x - eff_w / 2.0, x + eff_w / 2.0, y - eff_d / 2.0, y + eff_d / 2.0)


def _local_to_world_2d(host_x: float, host_y: float, host_yaw_deg: float, u: float, v: float) -> tuple[float, float]:
    rad = math.radians(host_yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    wx = host_x + u * c - v * s
    wy = host_y + u * s + v * c
    return wx, wy


def _world_to_local_2d(host_x: float, host_y: float, host_yaw_deg: float, wx: float, wy: float) -> tuple[float, float]:
    dx, dy = wx - host_x, wy - host_y
    rad = math.radians(-host_yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return dx * c - dy * s, dx * s + dy * c


def _is_chair_table_pair(k1: str, k2: str) -> bool:
    chairs = {"chair", "student_chair", "study_chair", "workshop_stool", "bar_stool", "stool", "armchair"}
    tables = {"desk", "teacher_desk", "student_desk", "dining_table", "reading_table", "workbench", "cafe_counter", "table"}
    return (k1 in chairs and k2 in tables) or (k2 in chairs and k1 in tables)


def _item_dims(it: dict[str, Any]) -> tuple[float, float, float]:
    kind = str(it.get("type") or it.get("category") or "").strip().lower()
    spec = ASSET_CATALOG.get(kind, {})
    w = float(it.get("real_w_mm") or it.get("w_mm") or spec.get("w") or 600.0)
    d = float(it.get("real_d_mm") or it.get("d_mm") or spec.get("d") or 500.0)
    h = float(it.get("real_h_mm") or it.get("h_mm") or spec.get("h") or 750.0)
    return w, d, h


def _is_tabletop_item(it: dict[str, Any]) -> bool:
    pl = str(it.get("placement") or "").strip().lower()
    if pl.startswith("on_top_of:") or it.get("parent_name"):
        return True
    kind = str(it.get("type") or it.get("category") or "").strip().lower()
    return bool(ASSET_CATALOG.get(kind, {}).get("tabletop", False))


# ---------------------------------------------------------------------------
# Strict 2D Tabletop Sub-Grid Collision Solver (Local Host Frame)
# ---------------------------------------------------------------------------
def solve_tabletop_layout(
    host_item: dict[str, Any],
    props: list[dict[str, Any]],
    *,
    edge_margin_mm: float = 42.0,
    prop_gap_mm: float = 45.0,
) -> list[dict[str, Any]]:
    """Place tabletop props onto `host_item`'s surface on a guaranteed 0-overlap, 0-overhang 2D sub-grid.

    Operates in the host's local `(u, v)` frame (`u` along host width `W`, `v` along host depth `D`,
    front at `-v`), then transforms cleanly into room world `(x_mm, y_mm)` using `host_item['yaw_deg']`.
    """
    if not props:
        return []

    hw, hd, _ = _item_dims(host_item)
    hx = float(host_item.get("x_mm", 0.0))
    hy = float(host_item.get("y_mm", 0.0))
    hyaw = float(host_item.get("yaw_deg", 0.0))
    host_name = str(host_item.get("name") or "host")

    # Reserve vise corner on workbench (front-left local corner u < -hw*0.24, v < -hd*0.22)
    host_kind = str(host_item.get("type") or host_item.get("category") or "").lower()
    reserved_local: list[tuple[float, float, float, float]] = []
    if host_kind == "workbench":
        reserved_local.append((-hw / 2.0, -hw * 0.20, -hd / 2.0, -hd * 0.14))

    usable_w = max(120.0, hw - 2.0 * edge_margin_mm)
    usable_d = max(100.0, hd - 2.0 * edge_margin_mm)
    u_min_lim, u_max_lim = -usable_w / 2.0, usable_w / 2.0
    v_min_lim, v_max_lim = -usable_d / 2.0, usable_d / 2.0

    # Place largest tabletop items first (laptop, toolbox, stacked_books, desk_lamp, globe, mug)
    ordered = sorted(
        [dict(p) for p in props],
        key=lambda p: -(_item_dims(p)[0] * _item_dims(p)[1]),
    )

    placed_local: list[tuple[float, float, float, float]] = list(reserved_local)
    solved: list[dict[str, Any]] = []

    def _fits_local(u: float, v: float, pw: float, pd: float, gap: float) -> bool:
        a0, a1 = u - pw / 2.0, u + pw / 2.0
        b0, b1 = v - pd / 2.0, v + pd / 2.0
        if a0 < u_min_lim - 1e-3 or a1 > u_max_lim + 1e-3 or b0 < v_min_lim - 1e-3 or b1 > v_max_lim + 1e-3:
            return False
        for x0, x1, y0, y1 in placed_local:
            ox = min(a1, x1) - max(a0, x0)
            oy = min(b1, y1) - max(b0, y0)
            if ox > -gap and oy > -gap:
                return False
        return True

    # Preferred aesthetic anchor slots in normalized (u_frac, v_frac) coordinates
    def _preferred_anchors(p: dict[str, Any]) -> list[tuple[float, float]]:
        kind = str(p.get("type") or p.get("category") or p.get("name") or "").lower()
        if "local_u_mm" in p and "local_v_mm" in p:
            return [(float(p["local_u_mm"]), float(p["local_v_mm"]))]
        anchors_norm: list[tuple[float, float]] = []
        if "lamp" in kind:
            anchors_norm = [(0.0, 0.22), (-0.30, 0.22), (0.30, 0.22)]
        elif "laptop" in kind:
            anchors_norm = [(0.16, -0.05), (0.0, -0.04), (-0.18, -0.05)]
        elif "book" in kind:
            anchors_norm = [(-0.28, 0.04), (0.28, 0.06), (-0.22, -0.10)]
        elif "toolbox" in kind:
            anchors_norm = [(0.24, 0.05), (0.05, 0.05), (0.28, -0.04)]
        elif "globe" in kind:
            anchors_norm = [(0.34, 0.16), (-0.34, 0.16)]
        elif "mug" in kind or "cup" in kind:
            anchors_norm = [(0.32, -0.18), (-0.32, -0.18), (0.0, -0.22)]
        else:
            anchors_norm = [(0.0, 0.0), (-0.25, 0.0), (0.25, 0.0)]
        return [(uf * usable_w, vf * usable_d) for uf, vf in anchors_norm]

    for p in ordered:
        pw, pd, ph = _item_dims(p)
        # Clamp oversized prop gracefully to fit inside host table if needed
        max_pw = max(90.0, usable_w * 0.48)
        max_pd = max(90.0, usable_d * 0.72)
        if pw > max_pw or pd > max_pd:
            sc = min(max_pw / max(pw, 1.0), max_pd / max(pd, 1.0))
            pw, pd, ph = round(pw * sc, 1), round(pd * sc, 1), round(ph * sc, 1)
            p["w_mm"], p["d_mm"], p["h_mm"] = pw, pd, ph
            p["real_w_mm"], p["real_d_mm"], p["real_h_mm"] = pw, pd, ph

        cands: list[tuple[float, float]] = _preferred_anchors(p)
        # Dense 2D sub-grid sweep (step 35mm) across usable tabletop surface
        step = 35.0
        nu = max(1, int((usable_w - pw) // step) + 1)
        nv = max(1, int((usable_d - pd) // step) + 1)
        for iu in range(nu):
            u = u_min_lim + pw / 2.0 + (iu * (usable_w - pw) / max(nu - 1, 1) if nu > 1 else (usable_w - pw) / 2.0)
            for iv in range(nv):
                v = v_min_lim + pd / 2.0 + (iv * (usable_d - pd) / max(nv - 1, 1) if nv > 1 else (usable_d - pd) / 2.0)
                cands.append((u, v))

        chosen: tuple[float, float] | None = None
        for gap_try in (prop_gap_mm, 20.0, 5.0):
            for u, v in cands:
                if _fits_local(u, v, pw, pd, gap=gap_try):
                    chosen = (u, v)
                    break
            if chosen is not None:
                break

        if chosen is None:
            continue

        u, v = chosen
        placed_local.append((u - pw / 2.0, u + pw / 2.0, v - pd / 2.0, v + pd / 2.0))
        wx, wy = _local_to_world_2d(hx, hy, hyaw, u, v)
        rel_yaw = float(p.get("local_yaw_deg", 0.0))
        p.update({
            "parent_name": host_name,
            "placement": f"on_top_of:{host_name}",
            "local_u_mm": round(u, 1),
            "local_v_mm": round(v, 1),
            "x_mm": round(wx, 1),
            "y_mm": round(wy, 1),
            "yaw_deg": float((hyaw + rel_yaw) % 360.0),
        })
        solved.append(p)

    return solved


# ---------------------------------------------------------------------------
# LayoutVLM-Inspired Pure-NumPy Continuous Spatial Refinement
# ---------------------------------------------------------------------------
def optimize_layout_continuous(
    layout: dict[str, Any],
    *,
    wall_margin_mm: float = 45.0,
    item_gap_mm: float = 55.0,
    steps: int = 35,
) -> dict[str, Any]:
    """Projected relaxation solver (LayoutVLM-inspired, pure Python/CPU) resolving minor overlaps & wall clips."""
    room = dict(layout.get("room") or {})
    room_w = float(room.get("width_mm", 4200.0))
    room_d = float(room.get("depth_mm", 4000.0))
    half_w, half_d = room_w / 2.0, room_d / 2.0

    items = [dict(it) for it in (layout.get("items") or [])]
    floor_idx = [
        i for i, it in enumerate(items)
        if not _is_tabletop_item(it)
        and not bool(it.get("walkable") or ASSET_CATALOG.get(str(it.get("type", "")).lower(), {}).get("walkable", False))
    ]

    for _ in range(steps):
        moved = False
        # 1. Clamp every floor item strictly inside wall_margin_mm
        for i in floor_idx:
            it = items[i]
            w, d, _ = _item_dims(it)
            x, y, yaw = float(it.get("x_mm", 0.0)), float(it.get("y_mm", 0.0)), float(it.get("yaw_deg", 0.0))
            x0, x1, y0, y1 = _rotated_footprint(x, y, w, d, yaw)
            ew, ed = x1 - x0, y1 - y0
            nx = max(-half_w + wall_margin_mm + ew / 2.0, min(half_w - wall_margin_mm - ew / 2.0, x))
            ny = max(-half_d + wall_margin_mm + ed / 2.0, min(half_d - wall_margin_mm - ed / 2.0, y))
            if abs(nx - x) > 0.5 or abs(ny - y) > 0.5:
                it["x_mm"], it["y_mm"] = round(nx, 1), round(ny, 1)
                moved = True

        # 2. Pairwise minimum-translation separation for non-tucked colliding floor items
        for a_pos in range(len(floor_idx)):
            ia = floor_idx[a_pos]
            ita = items[ia]
            wa, da, _ = _item_dims(ita)
            xa, ya, yawa = float(ita.get("x_mm", 0.0)), float(ita.get("y_mm", 0.0)), float(ita.get("yaw_deg", 0.0))
            ax0, ax1, ay0, ay1 = _rotated_footprint(xa, ya, wa, da, yawa)
            ka = str(ita.get("type") or ita.get("category") or "").lower()

            for b_pos in range(a_pos + 1, len(floor_idx)):
                ib = floor_idx[b_pos]
                itb = items[ib]
                wb, db, _ = _item_dims(itb)
                xb, yb, yawb = float(itb.get("x_mm", 0.0)), float(itb.get("y_mm", 0.0)), float(itb.get("yaw_deg", 0.0))
                bx0, bx1, by0, by1 = _rotated_footprint(xb, yb, wb, db, yawb)
                kb = str(itb.get("type") or itb.get("category") or "").lower()

                tol = -150.0 if _is_chair_table_pair(ka, kb) else item_gap_mm
                ox = min(ax1, bx1) - max(ax0, bx0) + tol
                oy = min(ay1, by1) - max(ay0, by0) + tol
                if ox > 0.0 and oy > 0.0:
                    # Push apart along minimum penetration axis
                    if ox <= oy:
                        sign = 1.0 if xb >= xa else -1.0
                        shift = (ox * 0.52)
                        ita["x_mm"] = round(xa - sign * shift, 1)
                        itb["x_mm"] = round(xb + sign * shift, 1)
                    else:
                        sign = 1.0 if yb >= ya else -1.0
                        shift = (oy * 0.52)
                        ita["y_mm"] = round(ya - sign * shift, 1)
                        itb["y_mm"] = round(yb + sign * shift, 1)
                    moved = True
        if not moved:
            break

    # Re-sync tabletop props cleanly onto any shifted parent host via 2D Tabletop Sub-Grid Solver
    by_name = {str(it.get("name")): it for it in items if not _is_tabletop_item(it)}
    tabletop_groups: dict[str, list[dict[str, Any]]] = {}
    floor_out = [it for it in items if not _is_tabletop_item(it)]
    for it in items:
        if _is_tabletop_item(it):
            pname = str(it.get("parent_name") or "")
            if not pname and str(it.get("placement", "")).startswith("on_top_of:"):
                pname = str(it["placement"]).split(":", 1)[1].strip()
            if pname in by_name:
                tabletop_groups.setdefault(pname, []).append(it)

    solved_props: list[dict[str, Any]] = []
    for pname, group in tabletop_groups.items():
        solved_props.extend(solve_tabletop_layout(by_name[pname], group))

    return {"room": room, "items": floor_out + solved_props}


# ---------------------------------------------------------------------------
# Unified Floor + Tabletop + Wall-Margin Spatial Verifier
# ---------------------------------------------------------------------------
def verify_room_layout(
    layout: dict[str, Any],
    *,
    wall_margin_mm: float = 20.0,
    clearance_mm: float = 15.0,
    allow_open_vocab: bool = False,
) -> SpatialVerifyResult:
    """Verify floor bounds, wall margins, floor collisions, AND tabletop sub-grid collisions/overhangs."""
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
    hosts_by_name: dict[str, dict[str, Any]] = {}
    tabletop_items: list[dict[str, Any]] = []

    half_w = room_w / 2.0
    half_d = room_d / 2.0
    oob_cnt = 0
    wall_pref_total = 0
    wall_pref_ok = 0
    min_wall_margin = float("inf")

    for idx, it in enumerate(items, 1):
        kind = str(it.get("type") or it.get("category") or "").strip().lower()
        has_glb = bool(it.get("glb_path"))
        if kind not in ASSET_CATALOG and not (allow_open_vocab or has_glb):
            errors.append(
                f"Item #{idx} uses unknown asset type '{kind}'. Allowed: {', '.join(sorted(ASSET_CATALOG.keys()))}"
            )
            continue

        spec = ASSET_CATALOG.get(kind, {})
        name = str(it.get("name") or f"{kind or 'obj'}_{idx}")
        if _is_tabletop_item(it):
            tabletop_items.append(it)
            continue

        w, d, _ = _item_dims(it)
        x = float(it.get("x_mm", 0.0))
        y = float(it.get("y_mm", 0.0))
        yaw = float(it.get("yaw_deg", 0.0))
        walkable = bool(it.get("walkable") or spec.get("walkable", False))
        fp = _rotated_footprint(x, y, w, d, yaw)
        min_x, max_x, min_y, max_y = fp

        # Exact signed margin to all 4 room boundaries
        m_left = min_x - (-half_w)
        m_right = half_w - max_x
        m_front = min_y - (-half_d)
        m_back = half_d - max_y
        item_min_margin = min(m_left, m_right, m_front, m_back)
        if not walkable:
            min_wall_margin = min(min_wall_margin, item_min_margin)

        oob_msgs = []
        if min_x < -half_w + wall_margin_mm - 20.0:
            oob_msgs.append(f"clips left wall by {(-half_w + wall_margin_mm) - min_x:.0f}mm")
        if max_x > half_w - wall_margin_mm + 20.0:
            oob_msgs.append(f"exceeds right edge by {max_x - (half_w - wall_margin_mm):.0f}mm")
        if min_y < -half_d + wall_margin_mm - 20.0:
            oob_msgs.append(f"exceeds front edge by {(-half_d + wall_margin_mm) - min_y:.0f}mm")
        if max_y > half_d - wall_margin_mm + 20.0:
            oob_msgs.append(f"clips back wall by {max_y - (half_d - wall_margin_mm):.0f}mm")
        if oob_msgs:
            oob_cnt += 1
            errors.append(f"OUT_OF_BOUNDS '{name}' ({kind} at x={x:.0f}, y={y:.0f}, yaw={yaw:.0f}): " + "; ".join(oob_msgs))

        wall_pref = it.get("wall_prefer") if "wall_prefer" in it else spec.get("wall_prefer", False)
        if wall_pref and not walkable:
            wall_pref_total += 1
            if min(abs(m_back), abs(m_left)) <= 260.0:
                wall_pref_ok += 1
            else:
                warnings.append(f"'{name}' ({kind}) is away from both walls (back_gap={m_back:.0f}mm, left_gap={m_left:.0f}mm)")

        boxes.append((name, kind, walkable, fp))
        hosts_by_name[name] = it

    # Floor pairwise collision check
    col_cnt = 0
    floor_boxes = [b for b in boxes if not b[2]]
    for i in range(len(floor_boxes)):
        n1, k1, _, (ax0, ax1, ay0, ay1) = floor_boxes[i]
        for j in range(i + 1, len(floor_boxes)):
            n2, k2, _, (bx0, bx1, by0, by1) = floor_boxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            tol = -165.0 if _is_chair_table_pair(k1, k2) else clearance_mm
            if ox > -tol and oy > -tol:
                col_cnt += 1
                errors.append(f"COLLISION between '{n1}' ({k1}) and '{n2}' ({k2}): overlap {ox:.0f}mm x {oy:.0f}mm")

    # Tabletop 2D sub-grid collision & overhang check
    tt_col = 0
    tt_over = 0
    by_parent: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {}
    for p in tabletop_items:
        pname = str(p.get("parent_name") or "")
        if not pname and str(p.get("placement", "")).startswith("on_top_of:"):
            pname = str(p["placement"]).split(":", 1)[1].strip()
        host = hosts_by_name.get(pname)
        if host is None:
            warnings.append(f"Tabletop prop '{p.get('name')}' references missing host '{pname}'")
            continue
        hw, hd, _ = _item_dims(host)
        hx, hy, hyaw = float(host.get("x_mm", 0.0)), float(host.get("y_mm", 0.0)), float(host.get("yaw_deg", 0.0))
        pw, pd, _ = _item_dims(p)
        px, py = float(p.get("x_mm", hx)), float(p.get("y_mm", hy))
        u, v = _world_to_local_2d(hx, hy, hyaw, px, py)
        rel_yaw = float(p.get("yaw_deg", hyaw)) - hyaw
        lfp = _rotated_footprint(u, v, pw, pd, rel_yaw)
        if lfp[0] < -hw / 2.0 - 10.0 or lfp[1] > hw / 2.0 + 10.0 or lfp[2] < -hd / 2.0 - 10.0 or lfp[3] > hd / 2.0 + 10.0:
            tt_over += 1
            errors.append(f"TABLETOP_OVERHANG '{p.get('name')}' extends past host '{pname}' surface")
        by_parent.setdefault(pname, []).append((str(p.get("name")), lfp))

    for pname, group in by_parent.items():
        for i in range(len(group)):
            n1, (ax0, ax1, ay0, ay1) = group[i]
            for j in range(i + 1, len(group)):
                n2, (bx0, bx1, by0, by1) = group[j]
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > 2.0 and oy > 2.0:
                    tt_col += 1
                    errors.append(f"TABLETOP_COLLISION on '{pname}' between '{n1}' and '{n2}': {ox:.0f}mm x {oy:.0f}mm")

    n_valid = len(boxes) + len(tabletop_items)
    n_floor = len(floor_boxes)
    wall_ratio = round(wall_pref_ok / max(wall_pref_total, 1), 4) if wall_pref_total else 1.0
    if min_wall_margin == float("inf"):
        min_wall_margin = 0.0

    r_schema = 0.20 if n_valid >= 4 else (0.10 if n_valid >= 1 else 0.0)
    r_bounds = 0.30 * max(0.0, 1.0 - (oob_cnt + tt_over) / max(n_valid, 1))
    r_col = 0.40 * max(0.0, 1.0 - (col_cnt + tt_col) / max(n_floor + len(tabletop_items), 1))
    r_wall = 0.10 * wall_ratio
    reward = round(r_schema + r_bounds + r_col + r_wall, 4)
    valid_ok = (
        (n_valid >= 3)
        and (oob_cnt == 0)
        and (col_cnt == 0)
        and (tt_col == 0)
        and (tt_over == 0)
        and not any("unknown asset" in e for e in errors)
    )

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
        n_tabletop_items=len(tabletop_items),
        tabletop_collision_count=tt_col,
        tabletop_overhang_count=tt_over,
        min_wall_margin_mm=round(min_wall_margin, 1),
    )


def verify_world_bounds_clearance(
    placed_world_aabbs: list[dict[str, Any]],
    *,
    room_w_mm: float,
    room_d_mm: float,
    wall_margin_mm: float = 15.0,
) -> dict[str, Any]:
    """Post-import world-space clearance audit (inspired by `hd2d-world-builder` `check-clearance`).

    Each entry in `placed_world_aabbs` holds:
      `{name, category, placement, parent_name, walkable, min_mm:[x,y,z], max_mm:[x,y,z]}`
    """
    half_w, half_d = room_w_mm / 2.0, room_d_mm / 2.0
    wall_violations: list[str] = []
    floor_collisions: list[str] = []
    tabletop_collisions: list[str] = []
    min_margin = float("inf")

    floor_aabbs = [
        a for a in placed_world_aabbs
        if not a.get("parent_name") and not a.get("walkable")
    ]
    for a in floor_aabbs:
        mn, mx = a["min_mm"], a["max_mm"]
        m_left = mn[0] - (-half_w)
        m_right = half_w - mx[0]
        m_front = mn[1] - (-half_d)
        m_back = half_d - mx[1]
        mm = min(m_left, m_right, m_front, m_back)
        min_margin = min(min_margin, mm)
        if mm < wall_margin_mm - 5.0:
            wall_violations.append(f"{a['name']} wall_margin={mm:.1f}mm < {wall_margin_mm:.1f}mm")

    for i in range(len(floor_aabbs)):
        a = floor_aabbs[i]
        for j in range(i + 1, len(floor_aabbs)):
            b = floor_aabbs[j]
            ox = min(a["max_mm"][0], b["max_mm"][0]) - max(a["min_mm"][0], b["min_mm"][0])
            oy = min(a["max_mm"][1], b["max_mm"][1]) - max(a["min_mm"][1], b["min_mm"][1])
            oz = min(a["max_mm"][2], b["max_mm"][2]) - max(a["min_mm"][2], b["min_mm"][2])
            if _is_chair_table_pair(str(a.get("category", "")), str(b.get("category", ""))):
                continue
            if ox > 8.0 and oy > 8.0 and oz > 8.0:
                floor_collisions.append(f"{a['name']} <-> {b['name']} ({ox:.0f}x{oy:.0f}x{oz:.0f}mm)")

    by_parent: dict[str, list[dict[str, Any]]] = {}
    for a in placed_world_aabbs:
        if a.get("parent_name"):
            by_parent.setdefault(str(a["parent_name"]), []).append(a)
    for pname, grp in by_parent.items():
        for i in range(len(grp)):
            a = grp[i]
            for j in range(i + 1, len(grp)):
                b = grp[j]
                ox = min(a["max_mm"][0], b["max_mm"][0]) - max(a["min_mm"][0], b["min_mm"][0])
                oy = min(a["max_mm"][1], b["max_mm"][1]) - max(a["min_mm"][1], b["min_mm"][1])
                if ox > 5.0 and oy > 5.0:
                    tabletop_collisions.append(f"{pname}: {a['name']} <-> {b['name']} ({ox:.0f}x{oy:.0f}mm)")

    return {
        "passed": not wall_violations and not floor_collisions and not tabletop_collisions,
        "min_wall_margin_mm": round(0.0 if min_margin == float("inf") else min_margin, 1),
        "wall_violations": wall_violations,
        "floor_collisions": floor_collisions,
        "tabletop_collisions": tabletop_collisions,
    }


# ---------------------------------------------------------------------------
# LayoutVLM-Inspired Multi-Row Zone Templates (Classroom / Library / Garage / Cafe / Bedroom / Studio)
# ---------------------------------------------------------------------------
def build_themed_zone_template(
    theme: str,
    *,
    room_w_mm: float | None = None,
    room_d_mm: float | None = None,
    room_h_mm: float | None = None,
    board_type: str = "chalkboard",
) -> dict[str, Any]:
    """Generate a cohesive multi-row LayoutVLM zone plan with guaranteed canonical orientations & aisles."""
    th = infer_room_theme(theme, explicit_theme=theme)
    preset = dict(THEME_PRESETS.get(th, THEME_PRESETS["default"]))

    if th == "classroom":
        W = float(room_w_mm or 4500.0)
        D = float(room_d_mm or 4400.0)
        H = float(room_h_mm or 2550.0)
        room = {
            "width_mm": W, "depth_mm": D, "height_mm": H, "theme": "classroom",
            "board_type": board_type, **preset,
        }
        # Zone 1: Teacher platform area (facing students, yaw=0) + back-left bookcase + corner plant
        items: list[dict[str, Any]] = [
            {"name": "bookshelf_back_l", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookshelf", "placement": "floor", "zone": "back_left", "x_mm": -W / 2.0 + 540.0, "y_mm": D / 2.0 - 230.0, "yaw_deg": 0.0, "w_mm": 900, "d_mm": 340, "h_mm": 1720, "wall_prefer": True},
            {"name": "potted_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "back_right", "x_mm": W / 2.0 - 340.0, "y_mm": D / 2.0 - 340.0, "yaw_deg": 0.0, "w_mm": 380, "d_mm": 380, "h_mm": 900, "wall_prefer": False},
            {"name": "trashcan_1", "type": "trashcan", "category": "trashcan", "search_query": "trashcan", "placement": "floor", "zone": "back_right", "x_mm": W / 2.0 - 320.0, "y_mm": D / 2.0 - 820.0, "yaw_deg": 0.0, "w_mm": 300, "d_mm": 300, "h_mm": 420, "wall_prefer": False, "prefer_source": "quaternius_cc0"},
            {"name": "teacher_desk_1", "type": "teacher_desk", "category": "teacher_desk", "search_query": "teacher desk", "placement": "floor", "zone": "teacher_zone", "x_mm": 640.0, "y_mm": D / 2.0 - 940.0, "yaw_deg": 0.0, "w_mm": 1360, "d_mm": 680, "h_mm": 760, "wall_prefer": False},
            {"name": "teacher_chair_1", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "teacher_zone", "x_mm": 640.0, "y_mm": D / 2.0 - 440.0, "yaw_deg": 0.0, "w_mm": 480, "d_mm": 480, "h_mm": 840, "wall_prefer": False},
        ]
        # Zone 2: Structured 2x3 `classroom_grid` — EVERY student desk & chair faces +Y (yaw=180 deg) toward chalkboard!
        cols = [-1220.0, 0.0, 1220.0]
        rows_y = [140.0, -1160.0]
        idx = 1
        for ry in rows_y:
            for cx in cols:
                d_name = f"student_desk_{idx}"
                c_name = f"student_chair_{idx}"
                items.append({
                    "name": d_name, "type": "student_desk", "category": "student_desk",
                    "search_query": "student desk", "placement": "floor", "zone": "classroom_grid",
                    "x_mm": cx, "y_mm": ry, "yaw_deg": 180.0, "w_mm": 680, "d_mm": 500, "h_mm": 730, "wall_prefer": False,
                })
                items.append({
                    "name": c_name, "type": "student_chair", "category": "student_chair",
                    "search_query": "student chair", "placement": "floor", "zone": "classroom_grid",
                    "x_mm": cx, "y_mm": ry - 355.0, "yaw_deg": 180.0, "w_mm": 430, "d_mm": 440, "h_mm": 780, "wall_prefer": False,
                })
                idx += 1
        # Zone 3: Tabletop props placed via strict 2D Tabletop Sub-Grid Solver!
        tabletop_raw = [
            {"name": "teacher_laptop", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:teacher_desk_1", "parent_name": "teacher_desk_1", "w_mm": 340, "d_mm": 240, "h_mm": 215, "local_yaw_deg": 180.0},
            {"name": "teacher_books", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:teacher_desk_1", "parent_name": "teacher_desk_1", "w_mm": 250, "d_mm": 185, "h_mm": 115},
            {"name": "teacher_globe", "type": "globe", "category": "globe", "search_query": "globe", "placement": "on_top_of:teacher_desk_1", "parent_name": "teacher_desk_1", "w_mm": 200, "d_mm": 200, "h_mm": 290},
            {"name": "student_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:student_desk_1", "parent_name": "student_desk_1", "w_mm": 220, "d_mm": 165, "h_mm": 95},
            {"name": "student_laptop_2", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:student_desk_2", "parent_name": "student_desk_2", "w_mm": 300, "d_mm": 215, "h_mm": 195, "local_yaw_deg": 180.0},
            {"name": "student_books_5", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:student_desk_5", "parent_name": "student_desk_5", "w_mm": 220, "d_mm": 165, "h_mm": 95},
        ]
        by_n = {it["name"]: it for it in items}
        for pname in dict.fromkeys(p["parent_name"] for p in tabletop_raw):
            grp = [p for p in tabletop_raw if p["parent_name"] == pname]
            items.extend(solve_tabletop_layout(by_n[pname], grp))
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)

    if th == "library":
        W = float(room_w_mm or 4600.0)
        D = float(room_d_mm or 4400.0)
        H = float(room_h_mm or 2550.0)
        room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "library", **preset}
        items = [
            # Back wall classic tall oak bookcases (3 rhythmic bays, zero wall art collision!)
            {"name": "wall_bookcase_1", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookcase", "placement": "floor", "zone": "back_left", "x_mm": -1420.0, "y_mm": D / 2.0 - 230.0, "yaw_deg": 0.0, "w_mm": 1020, "d_mm": 350, "h_mm": 1820, "wall_prefer": True},
            {"name": "wall_bookcase_2", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookcase", "placement": "floor", "zone": "back_center", "x_mm": -60.0, "y_mm": D / 2.0 - 230.0, "yaw_deg": 0.0, "w_mm": 1020, "d_mm": 350, "h_mm": 1820, "wall_prefer": True},
            {"name": "wall_bookcase_3", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookcase", "placement": "floor", "zone": "back_right", "x_mm": 1300.0, "y_mm": D / 2.0 - 230.0, "yaw_deg": 0.0, "w_mm": 1020, "d_mm": 350, "h_mm": 1820, "wall_prefer": True},
            # Structured `aisle_rows`: 2 freestanding double-sided oak library bookcases with 840mm walkable aisle!
            {"name": "aisle_bookcase_1", "type": "library_bookshelf", "category": "library_bookshelf", "search_query": "double-sided library bookshelf", "placement": "floor", "zone": "aisle_rows", "x_mm": -1150.0, "y_mm": 540.0, "yaw_deg": 0.0, "w_mm": 1240, "d_mm": 460, "h_mm": 1480, "wall_prefer": False},
            {"name": "aisle_bookcase_2", "type": "library_bookshelf", "category": "library_bookshelf", "search_query": "double-sided library bookshelf", "placement": "floor", "zone": "aisle_rows", "x_mm": -1150.0, "y_mm": -760.0, "yaw_deg": 0.0, "w_mm": 1240, "d_mm": 460, "h_mm": 1480, "wall_prefer": False},
            # Cozy reading rug & `reading_cluster` (right-front sunlit bay)
            {"name": "reading_rug", "type": "rug", "category": "rug", "search_query": "rug", "placement": "floor", "zone": "reading_cluster", "x_mm": 900.0, "y_mm": -460.0, "yaw_deg": 0.0, "w_mm": 2320, "d_mm": 2050, "h_mm": 14, "walkable": True, "wall_prefer": False, "color": "#c9b08e", "accent_color": "#7b4b31"},
            {"name": "reading_table_1", "type": "reading_table", "category": "reading_table", "search_query": "reading table", "placement": "floor", "zone": "reading_cluster", "x_mm": 900.0, "y_mm": -460.0, "yaw_deg": 0.0, "w_mm": 1560, "d_mm": 840, "h_mm": 750, "wall_prefer": False},
            # 4 study chairs neatly tucked facing reading_table_1 on BOTH opposing sides!
            {"name": "study_chair_1", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "reading_cluster", "x_mm": 500.0, "y_mm": 115.0, "yaw_deg": 0.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
            {"name": "study_chair_2", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "reading_cluster", "x_mm": 1300.0, "y_mm": 115.0, "yaw_deg": 0.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
            {"name": "study_chair_3", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "reading_cluster", "x_mm": 500.0, "y_mm": -1035.0, "yaw_deg": 180.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
            {"name": "study_chair_4", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "reading_cluster", "x_mm": 1300.0, "y_mm": -1035.0, "yaw_deg": 180.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
            # Reading corner accents (standing floor lamp + potted plant)
            {"name": "floor_lamp_1", "type": "floor_lamp", "category": "floor_lamp", "search_query": "floor lamp", "placement": "floor", "zone": "reading_cluster", "x_mm": 1900.0, "y_mm": 1180.0, "yaw_deg": 0.0, "w_mm": 360, "d_mm": 360, "h_mm": 1620, "wall_prefer": False},
            {"name": "potted_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "left_front", "x_mm": -1860.0, "y_mm": -1720.0, "yaw_deg": 0.0, "w_mm": 400, "d_mm": 400, "h_mm": 940, "wall_prefer": False},
        ]
        # Tabletop props on reading_table_1 solved via strict 2D Sub-Grid Solver
        tt = solve_tabletop_layout(
            next(it for it in items if it["name"] == "reading_table_1"),
            [
                {"name": "banker_lamp_1", "type": "desk_lamp", "category": "desk_lamp", "search_query": "banker lamp", "placement": "on_top_of:reading_table_1", "parent_name": "reading_table_1", "w_mm": 220, "d_mm": 200, "h_mm": 370},
                {"name": "library_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:reading_table_1", "parent_name": "reading_table_1", "w_mm": 250, "d_mm": 185, "h_mm": 115},
                {"name": "library_laptop_1", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:reading_table_1", "parent_name": "reading_table_1", "w_mm": 340, "d_mm": 240, "h_mm": 215},
                {"name": "library_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:reading_table_1", "parent_name": "reading_table_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
                {"name": "library_globe_1", "type": "globe", "category": "globe", "search_query": "globe", "placement": "on_top_of:reading_table_1", "parent_name": "reading_table_1", "w_mm": 200, "d_mm": 200, "h_mm": 290},
            ],
        )
        items.extend(tt)
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)

    if th == "garage":
        W = float(room_w_mm or 4600.0)
        D = float(room_d_mm or 4400.0)
        H = float(room_h_mm or 2550.0)
        room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "garage", **preset}
        items = [
            # Left Wall Work Zone (yaw=90 -> backs onto Left Wall -X, fronts face +X cleanly under pegboard!)
            {"name": "workbench_1", "type": "workbench", "category": "workbench", "search_query": "wooden workbench", "placement": "floor", "zone": "workshop_bay", "x_mm": -W / 2.0 + 420.0, "y_mm": 440.0, "yaw_deg": 90.0, "w_mm": 1480, "d_mm": 680, "h_mm": 860, "wall_prefer": True},
            {"name": "workshop_stool_1", "type": "workshop_stool", "category": "workshop_stool", "search_query": "workshop stool", "placement": "floor", "zone": "workshop_bay", "x_mm": -W / 2.0 + 1060.0, "y_mm": 440.0, "yaw_deg": 270.0, "w_mm": 400, "d_mm": 400, "h_mm": 650, "wall_prefer": False},
            {"name": "shelving_rack_1", "type": "shelving_rack", "category": "shelving_rack", "search_query": "metal shelving rack", "placement": "floor", "zone": "workshop_bay", "x_mm": -W / 2.0 + 290.0, "y_mm": -1180.0, "yaw_deg": 90.0, "w_mm": 1080, "d_mm": 420, "h_mm": 1680, "wall_prefer": True},
            # Back-left wall (strictly clear of Back Wall roller shutter door on X in [-130..+1970]!)
            {"name": "oil_barrel_1", "type": "oil_barrel", "category": "oil_barrel", "search_query": "metal oil barrel", "placement": "floor", "zone": "workshop_bay", "x_mm": -W / 2.0 + 440.0, "y_mm": D / 2.0 - 440.0, "yaw_deg": 0.0, "w_mm": 560, "d_mm": 560, "h_mm": 880, "wall_prefer": False},
            {"name": "tool_cabinet_1", "type": "tool_cabinet", "category": "tool_cabinet", "search_query": "red rolling tool cabinet", "placement": "floor", "zone": "workshop_bay", "x_mm": -900.0, "y_mm": D / 2.0 - 330.0, "yaw_deg": 0.0, "w_mm": 880, "d_mm": 500, "h_mm": 980, "wall_prefer": True},
            # Right Vehicle Bay (inside yellow floor lines, clear roller shutter bay behind!) + Equipment
            {"name": "motorcycle_1", "type": "motorcycle", "category": "motorcycle", "search_query": "green cruiser motorcycle", "lvis_hint": "motorcycle", "placement": "floor", "zone": "vehicle_bay", "x_mm": 980.0, "y_mm": 440.0, "yaw_deg": 12.0, "w_mm": 1950, "d_mm": 780, "h_mm": 1120, "wall_prefer": False},
            {"name": "air_compressor_1", "type": "air_compressor", "category": "air_compressor", "search_query": "air compressor", "placement": "floor", "zone": "workshop_bay", "x_mm": 1280.0, "y_mm": -1440.0, "yaw_deg": 0.0, "w_mm": 720, "d_mm": 400, "h_mm": 650, "wall_prefer": False},
            {"name": "gas_can_1", "type": "gas_can", "category": "gas_can", "search_query": "gas can", "placement": "floor", "zone": "workshop_bay", "x_mm": -1180.0, "y_mm": -1520.0, "yaw_deg": 20.0, "w_mm": 280, "d_mm": 180, "h_mm": 360, "wall_prefer": False, "prefer_source": "quaternius_cc0"},
            {"name": "propane_tank_1", "type": "propane_tank", "category": "propane_tank", "search_query": "propane tank", "placement": "floor", "zone": "workshop_bay", "x_mm": -1180.0, "y_mm": -1020.0, "yaw_deg": 0.0, "w_mm": 320, "d_mm": 320, "h_mm": 560, "wall_prefer": False, "prefer_source": "quaternius_cc0"},
        ]
        # Tabletop props on workbench_1 solved via strict 2D Sub-Grid Solver (cleanly avoids cast-iron vise!)
        tt = solve_tabletop_layout(
            next(it for it in items if it["name"] == "workbench_1"),
            [
                {"name": "toolbox_1", "type": "toolbox", "category": "toolbox", "search_query": "red toolbox", "placement": "on_top_of:workbench_1", "parent_name": "workbench_1", "w_mm": 420, "d_mm": 210, "h_mm": 225},
                {"name": "workshop_radio_1", "type": "radio", "category": "radio", "search_query": "radio", "placement": "on_top_of:workbench_1", "parent_name": "workbench_1", "w_mm": 300, "d_mm": 150, "h_mm": 210, "prefer_source": "quaternius_cc0"},
                {"name": "garage_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:workbench_1", "parent_name": "workbench_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
            ],
        )
        items.extend(tt)
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=60.0, item_gap_mm=55.0)

    if th == "cafe":
        W = float(room_w_mm or 4400.0)
        D = float(room_d_mm or 4200.0)
        H = float(room_h_mm or 2500.0)
        room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "cafe", **preset}
        items = [
            # Espresso bar counter under menu chalkboard (Back Wall right) + 3 bar stools facing counter
            {"name": "cafe_counter_1", "type": "cafe_counter", "category": "cafe_counter", "search_query": "cafe counter", "placement": "floor", "zone": "back_right", "x_mm": 820.0, "y_mm": D / 2.0 - 440.0, "yaw_deg": 0.0, "w_mm": 1720, "d_mm": 680, "h_mm": 1020, "wall_prefer": True},
            {"name": "bar_stool_1", "type": "bar_stool", "category": "bar_stool", "search_query": "bar stool", "placement": "floor", "zone": "cafe_seating", "x_mm": 320.0, "y_mm": D / 2.0 - 1080.0, "yaw_deg": 180.0, "w_mm": 390, "d_mm": 390, "h_mm": 740, "wall_prefer": False},
            {"name": "bar_stool_2", "type": "bar_stool", "category": "bar_stool", "search_query": "bar stool", "placement": "floor", "zone": "cafe_seating", "x_mm": 820.0, "y_mm": D / 2.0 - 1080.0, "yaw_deg": 180.0, "w_mm": 390, "d_mm": 390, "h_mm": 740, "wall_prefer": False},
            {"name": "bar_stool_3", "type": "bar_stool", "category": "bar_stool", "search_query": "bar stool", "placement": "floor", "zone": "cafe_seating", "x_mm": 1320.0, "y_mm": D / 2.0 - 1080.0, "yaw_deg": 180.0, "w_mm": 390, "d_mm": 390, "h_mm": 740, "wall_prefer": False},
            # Cozy window lounge sofa & pastry bookshelf on Back-Left
            {"name": "cafe_bookshelf_1", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookshelf", "placement": "floor", "zone": "back_left", "x_mm": -1440.0, "y_mm": D / 2.0 - 250.0, "yaw_deg": 0.0, "w_mm": 920, "d_mm": 340, "h_mm": 1680, "wall_prefer": True},
            {"name": "potted_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "back_center", "x_mm": -580.0, "y_mm": D / 2.0 - 320.0, "yaw_deg": 0.0, "w_mm": 400, "d_mm": 400, "h_mm": 960, "wall_prefer": False},
            # Two bistro cafe tables (left window bay + right foreground bay)
            {"name": "cafe_rug_1", "type": "round_rug", "category": "round_rug", "search_query": "round rug", "placement": "floor", "zone": "cafe_seating", "x_mm": -960.0, "y_mm": -520.0, "yaw_deg": 0.0, "w_mm": 1600, "d_mm": 1600, "h_mm": 14, "walkable": True, "wall_prefer": False, "color": "#d6bfa0"},
            {"name": "bistro_table_1", "type": "dining_table", "category": "dining_table", "search_query": "wooden dining table", "placement": "floor", "zone": "cafe_seating", "x_mm": -960.0, "y_mm": -520.0, "yaw_deg": 0.0, "w_mm": 960, "d_mm": 720, "h_mm": 740, "wall_prefer": False},
            {"name": "cafe_chair_1", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "cafe_seating", "x_mm": -960.0, "y_mm": 90.0, "yaw_deg": 0.0, "w_mm": 480, "d_mm": 480, "h_mm": 840, "wall_prefer": False},
            {"name": "cafe_chair_2", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "cafe_seating", "x_mm": -960.0, "y_mm": -1130.0, "yaw_deg": 180.0, "w_mm": 480, "d_mm": 480, "h_mm": 840, "wall_prefer": False},
            {"name": "bistro_table_2", "type": "coffee_table", "category": "coffee_table", "search_query": "round coffee table", "placement": "floor", "zone": "cafe_seating", "x_mm": 920.0, "y_mm": -980.0, "yaw_deg": 0.0, "w_mm": 780, "d_mm": 780, "h_mm": 720, "wall_prefer": False},
            {"name": "cafe_chair_3", "type": "chair", "category": "chair", "search_query": "wooden chair", "placement": "floor", "zone": "cafe_seating", "x_mm": 320.0, "y_mm": -980.0, "yaw_deg": 90.0, "w_mm": 480, "d_mm": 480, "h_mm": 840, "wall_prefer": False},
            {"name": "cafe_chair_4", "type": "chair", "category": "chair", "search_query": "wooden chair", "placement": "floor", "zone": "cafe_seating", "x_mm": 1520.0, "y_mm": -980.0, "yaw_deg": 270.0, "w_mm": 480, "d_mm": 480, "h_mm": 840, "wall_prefer": False},
            {"name": "floor_lamp_1", "type": "floor_lamp", "category": "floor_lamp", "search_query": "floor lamp", "placement": "floor", "zone": "left_front", "x_mm": -1860.0, "y_mm": -1660.0, "yaw_deg": 0.0, "w_mm": 360, "d_mm": 360, "h_mm": 1600, "wall_prefer": False},
        ]
        tt1 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "bistro_table_1"),
            [
                {"name": "cafe_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:bistro_table_1", "parent_name": "bistro_table_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
                {"name": "cafe_laptop_1", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:bistro_table_1", "parent_name": "bistro_table_1", "w_mm": 320, "d_mm": 225, "h_mm": 205},
                {"name": "cafe_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:bistro_table_1", "parent_name": "bistro_table_1", "w_mm": 230, "d_mm": 170, "h_mm": 105},
            ],
        )
        tt2 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "bistro_table_2"),
            [
                {"name": "cafe_mug_2", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:bistro_table_2", "parent_name": "bistro_table_2", "w_mm": 105, "d_mm": 88, "h_mm": 102},
                {"name": "cafe_mug_3", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:bistro_table_2", "parent_name": "bistro_table_2", "w_mm": 105, "d_mm": 88, "h_mm": 102},
            ],
        )
        items.extend(tt1 + tt2)
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)

    if th == "studio":
        # Creative / Gamer / Home-Office Studio: dual-station acoustic desk + lounge sofa + media console!
        W = float(room_w_mm or 4400.0)
        D = float(room_d_mm or 4200.0)
        H = float(room_h_mm or 2500.0)
        room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "studio", **preset}
        items = [
            # Primary Creator Workstation along Back Wall (+Y) + Secondary Side Desk along Left Wall (-X)
            {"name": "studio_desk_1", "type": "desk", "category": "desk", "search_query": "computer desk", "placement": "floor", "zone": "back_center", "x_mm": 160.0, "y_mm": D / 2.0 - 410.0, "yaw_deg": 0.0, "w_mm": 1420, "d_mm": 680, "h_mm": 1150, "wall_prefer": True},
            {"name": "studio_chair_1", "type": "chair", "category": "chair", "search_query": "office chair", "placement": "floor", "zone": "in_front_of:studio_desk_1", "x_mm": 160.0, "y_mm": D / 2.0 - 1040.0, "yaw_deg": 180.0, "w_mm": 480, "d_mm": 480, "h_mm": 860, "wall_prefer": False},
            {"name": "studio_bookshelf_1", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookshelf", "placement": "floor", "zone": "back_right", "x_mm": 1540.0, "y_mm": D / 2.0 - 240.0, "yaw_deg": 0.0, "w_mm": 920, "d_mm": 340, "h_mm": 1760, "wall_prefer": True},
            {"name": "studio_side_desk_1", "type": "teacher_desk", "category": "teacher_desk", "search_query": "teacher desk", "placement": "floor", "zone": "left_back", "x_mm": -W / 2.0 + 420.0, "y_mm": 840.0, "yaw_deg": 90.0, "w_mm": 1320, "d_mm": 660, "h_mm": 760, "wall_prefer": True},
            {"name": "studio_stool_1", "type": "workshop_stool", "category": "workshop_stool", "search_query": "workshop stool", "placement": "floor", "zone": "in_front_of:studio_side_desk_1", "x_mm": -W / 2.0 + 1060.0, "y_mm": 840.0, "yaw_deg": 270.0, "w_mm": 400, "d_mm": 400, "h_mm": 650, "wall_prefer": False},
            # Lounge & Review Zone (Left-Front sofa + rug + coffee table + floor lamp)
            {"name": "studio_rug_1", "type": "rug", "category": "rug", "search_query": "rug", "placement": "floor", "zone": "center", "x_mm": -240.0, "y_mm": -1080.0, "yaw_deg": 0.0, "w_mm": 2100, "d_mm": 1500, "h_mm": 14, "walkable": True, "wall_prefer": False, "color": "#434c5e", "accent_color": "#2e3440"},
            {"name": "studio_sofa_1", "type": "sofa", "category": "sofa", "search_query": "3-seater sofa", "placement": "floor", "zone": "left_front", "x_mm": -W / 2.0 + 490.0, "y_mm": -1040.0, "yaw_deg": 90.0, "w_mm": 1700, "d_mm": 800, "h_mm": 800, "wall_prefer": True},
            {"name": "studio_table_1", "type": "coffee_table", "category": "coffee_table", "search_query": "round coffee table", "placement": "floor", "zone": "center", "x_mm": -460.0, "y_mm": -1040.0, "yaw_deg": 0.0, "w_mm": 760, "d_mm": 760, "h_mm": 420, "wall_prefer": False},
            {"name": "studio_tv_1", "type": "tv_stand", "category": "tv_stand", "search_query": "tv stand", "placement": "floor", "zone": "front_right", "x_mm": 1240.0, "y_mm": -1040.0, "yaw_deg": 270.0, "w_mm": 1380, "d_mm": 420, "h_mm": 1080, "wall_prefer": False},
            {"name": "studio_lamp_1", "type": "floor_lamp", "category": "floor_lamp", "search_query": "floor lamp", "placement": "floor", "zone": "back_left", "x_mm": -1180.0, "y_mm": D / 2.0 - 280.0, "yaw_deg": 0.0, "w_mm": 360, "d_mm": 360, "h_mm": 1600, "wall_prefer": False},
            {"name": "studio_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "right_center", "x_mm": 1820.0, "y_mm": 520.0, "yaw_deg": 0.0, "w_mm": 380, "d_mm": 380, "h_mm": 900, "wall_prefer": False},
        ]
        tt1 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "studio_side_desk_1"),
            [
                {"name": "studio_laptop_1", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:studio_side_desk_1", "parent_name": "studio_side_desk_1", "w_mm": 340, "d_mm": 240, "h_mm": 215},
                {"name": "studio_lamp_desk_1", "type": "desk_lamp", "category": "desk_lamp", "search_query": "desk lamp", "placement": "on_top_of:studio_side_desk_1", "parent_name": "studio_side_desk_1", "w_mm": 220, "d_mm": 200, "h_mm": 370},
                {"name": "studio_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:studio_side_desk_1", "parent_name": "studio_side_desk_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
            ],
        )
        tt2 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "studio_table_1"),
            [
                {"name": "studio_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:studio_table_1", "parent_name": "studio_table_1", "w_mm": 240, "d_mm": 180, "h_mm": 110},
            ],
        )
        items.extend(tt1 + tt2)
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)

    if th == "bedroom":
        # Cozy Bedroom Suite: platform bed + bedside nightstand + wardrobe + study desk + rug + tabletop props!
        W = float(room_w_mm or 4400.0)
        D = float(room_d_mm or 4200.0)
        H = float(room_h_mm or 2500.0)
        room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "bedroom", **preset}
        items = [
            {"name": "bed_1", "type": "bed", "category": "bed", "search_query": "bed", "placement": "floor", "zone": "back_left", "x_mm": -1080.0, "y_mm": D / 2.0 - 1045.0, "yaw_deg": 0.0, "w_mm": 1500, "d_mm": 1950, "h_mm": 920, "wall_prefer": True},
            {"name": "nightstand_1", "type": "nightstand", "category": "nightstand", "search_query": "nightstand", "placement": "floor", "zone": "back_center", "x_mm": -20.0, "y_mm": D / 2.0 - 280.0, "yaw_deg": 0.0, "w_mm": 460, "d_mm": 420, "h_mm": 740, "wall_prefer": True},
            {"name": "desk_1", "type": "teacher_desk", "category": "teacher_desk", "search_query": "teacher desk", "placement": "floor", "zone": "back_right", "x_mm": 1220.0, "y_mm": D / 2.0 - 420.0, "yaw_deg": 0.0, "w_mm": 1360, "d_mm": 680, "h_mm": 760, "wall_prefer": True},
            {"name": "chair_1", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "in_front_of:desk_1", "x_mm": 1220.0, "y_mm": D / 2.0 - 1020.0, "yaw_deg": 180.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
            {"name": "wardrobe_1", "type": "wardrobe", "category": "wardrobe", "search_query": "wardrobe", "placement": "floor", "zone": "left_front", "x_mm": -W / 2.0 + 340.0, "y_mm": -1140.0, "yaw_deg": 90.0, "w_mm": 960, "d_mm": 540, "h_mm": 1820, "wall_prefer": True},
            {"name": "bookshelf_1", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookshelf", "placement": "floor", "zone": "left_center", "x_mm": -W / 2.0 + 240.0, "y_mm": -100.0, "yaw_deg": 90.0, "w_mm": 840, "d_mm": 340, "h_mm": 1580, "wall_prefer": True},
            {"name": "rug_1", "type": "rug", "category": "rug", "search_query": "rug", "placement": "floor", "zone": "center", "x_mm": 120.0, "y_mm": -960.0, "yaw_deg": 0.0, "w_mm": 1950, "d_mm": 1350, "h_mm": 16, "walkable": True, "wall_prefer": False, "color": "#e3d3bc", "accent_color": "#a88760"},
            {"name": "coffee_table_1", "type": "coffee_table", "category": "coffee_table", "search_query": "round coffee table", "placement": "floor", "zone": "center", "x_mm": 160.0, "y_mm": -960.0, "yaw_deg": 0.0, "w_mm": 740, "d_mm": 740, "h_mm": 420, "wall_prefer": False},
            {"name": "floor_lamp_1", "type": "floor_lamp", "category": "floor_lamp", "search_query": "floor lamp", "placement": "floor", "zone": "front_right", "x_mm": 1760.0, "y_mm": -1460.0, "yaw_deg": 0.0, "w_mm": 360, "d_mm": 360, "h_mm": 1580, "wall_prefer": False},
            {"name": "potted_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "right_center", "x_mm": 1760.0, "y_mm": -380.0, "yaw_deg": 0.0, "w_mm": 380, "d_mm": 380, "h_mm": 880, "wall_prefer": False},
        ]
        tt1 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "desk_1"),
            [
                {"name": "bedroom_laptop_1", "type": "laptop", "category": "laptop", "search_query": "laptop", "placement": "on_top_of:desk_1", "parent_name": "desk_1", "w_mm": 340, "d_mm": 240, "h_mm": 215},
                {"name": "bedroom_lamp_1", "type": "desk_lamp", "category": "desk_lamp", "search_query": "desk lamp", "placement": "on_top_of:desk_1", "parent_name": "desk_1", "w_mm": 220, "d_mm": 200, "h_mm": 370},
                {"name": "bedroom_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:desk_1", "parent_name": "desk_1", "w_mm": 240, "d_mm": 180, "h_mm": 110},
            ],
        )
        tt2 = solve_tabletop_layout(
            next(it for it in items if it["name"] == "coffee_table_1"),
            [
                {"name": "bedroom_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:coffee_table_1", "parent_name": "coffee_table_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
            ],
        )
        items.extend(tt1 + tt2)
        return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)

    # Default Cozy Living Room template
    W = float(room_w_mm or 4200.0)
    D = float(room_d_mm or 4000.0)
    H = float(room_h_mm or 2450.0)
    room = {"width_mm": W, "depth_mm": D, "height_mm": H, "theme": "default", **preset}
    items = [
        {"name": "sofa_1", "type": "sofa", "category": "sofa", "search_query": "3-seater sofa", "placement": "floor", "zone": "back_left", "x_mm": -880.0, "y_mm": D / 2.0 - 480.0, "yaw_deg": 0.0, "w_mm": 1750, "d_mm": 820, "h_mm": 800, "wall_prefer": True},
        {"name": "bookshelf_1", "type": "bookshelf", "category": "bookshelf", "search_query": "wooden bookshelf", "placement": "floor", "zone": "back_right", "x_mm": 1340.0, "y_mm": D / 2.0 - 240.0, "yaw_deg": 0.0, "w_mm": 920, "d_mm": 340, "h_mm": 1760, "wall_prefer": True},
        {"name": "tv_stand_1", "type": "tv_stand", "category": "tv_stand", "search_query": "tv stand", "placement": "floor", "zone": "left_front", "x_mm": -W / 2.0 + 290.0, "y_mm": -960.0, "yaw_deg": 90.0, "w_mm": 1400, "d_mm": 420, "h_mm": 1080, "wall_prefer": True},
        {"name": "rug_1", "type": "rug", "category": "rug", "search_query": "rug", "placement": "floor", "zone": "center", "x_mm": 180.0, "y_mm": -360.0, "yaw_deg": 0.0, "w_mm": 1950, "d_mm": 1450, "h_mm": 16, "walkable": True, "wall_prefer": False},
        {"name": "coffee_table_1", "type": "coffee_table", "category": "coffee_table", "search_query": "round coffee table", "placement": "floor", "zone": "center", "x_mm": 180.0, "y_mm": -360.0, "yaw_deg": 0.0, "w_mm": 780, "d_mm": 780, "h_mm": 420, "wall_prefer": False},
        {"name": "chair_1", "type": "study_chair", "category": "study_chair", "search_query": "study chair", "placement": "floor", "zone": "right_center", "x_mm": 1240.0, "y_mm": -360.0, "yaw_deg": 270.0, "w_mm": 490, "d_mm": 500, "h_mm": 840, "wall_prefer": False},
        {"name": "floor_lamp_1", "type": "floor_lamp", "category": "floor_lamp", "search_query": "floor lamp", "placement": "floor", "zone": "front_right", "x_mm": 1680.0, "y_mm": -1440.0, "yaw_deg": 0.0, "w_mm": 360, "d_mm": 360, "h_mm": 1580, "wall_prefer": False},
        {"name": "potted_plant_1", "type": "potted_plant", "category": "potted_plant", "search_query": "potted plant", "placement": "floor", "zone": "left_center", "x_mm": -1720.0, "y_mm": 480.0, "yaw_deg": 0.0, "w_mm": 380, "d_mm": 380, "h_mm": 880, "wall_prefer": False},
    ]
    tt = solve_tabletop_layout(
        next(it for it in items if it["name"] == "coffee_table_1"),
        [
            {"name": "living_books_1", "type": "stacked_books", "category": "stacked_books", "search_query": "stacked books", "placement": "on_top_of:coffee_table_1", "parent_name": "coffee_table_1", "w_mm": 240, "d_mm": 180, "h_mm": 110},
            {"name": "living_mug_1", "type": "coffee_mug", "category": "coffee_mug", "search_query": "coffee mug", "placement": "on_top_of:coffee_table_1", "parent_name": "coffee_table_1", "w_mm": 105, "d_mm": 88, "h_mm": 102},
        ],
    )
    items.extend(tt)
    return optimize_layout_continuous({"room": room, "items": items}, wall_margin_mm=55.0, item_gap_mm=45.0)


# ---------------------------------------------------------------------------
# Deterministic 2D Spatial Constraint Solver (Semantic Zone -> 0-Collision mm, 100% Backward Compatible)
# ---------------------------------------------------------------------------
def resolve_semantic_layout(layout: dict[str, Any], *, wall_gap: float = 45.0, item_gap: float = 75.0) -> dict[str, Any]:
    """Convert Local LLM semantic zone placements (including tabletop props) into guaranteed 0-collision mm coords."""
    room = dict(layout.get("room") or {})
    room_w = max(2800.0, min(5600.0, float(room.get("width_mm", 3600.0))))
    room_d = max(2800.0, min(5600.0, float(room.get("depth_mm", 3600.0))))
    room["width_mm"] = room_w
    room["depth_mm"] = room_d
    half_w, half_d = room_w / 2.0, room_d / 2.0

    raw_items = [dict(it) for it in (layout.get("items") or []) if str(it.get("type", "")).lower() in ASSET_CATALOG]
    floor_raw = [it for it in raw_items if not _is_tabletop_item(it)]
    tabletop_raw = [it for it in raw_items if _is_tabletop_item(it)]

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

    floor_raw.sort(key=_sort_key)

    placed_boxes: list[tuple[str, str, tuple[float, float, float, float]]] = []
    placed_by_name: dict[str, dict[str, Any]] = {}
    resolved_items: list[dict[str, Any]] = []

    def _fits(cand_fp: tuple[float, float, float, float], kind: str) -> bool:
        x0, x1, y0, y1 = cand_fp
        if x0 < -half_w + 25.0 or x1 > half_w - 25.0 or y0 < -half_d + 25.0 or y1 > half_d - 25.0:
            return False
        for _, okind, (bx0, bx1, by0, by1) in placed_boxes:
            ox = min(x1, bx1) - max(x0, bx0)
            oy = min(y1, by1) - max(y0, by0)
            gap = -110.0 if _is_chair_table_pair(kind, okind) else item_gap
            if ox > -gap and oy > -gap:
                return False
        return True

    def _candidate_points(zone: str, kind: str, w: float, d: float) -> list[tuple[float, float, float]]:
        z = (zone or "center").strip().lower()
        cands: list[tuple[float, float, float]] = []

        if z.startswith("in_front_of:"):
            tgt_name = z.split(":", 1)[1].strip()
            tgt = placed_by_name.get(tgt_name) or next(
                (v for k, v in placed_by_name.items() if tgt_name in k or tgt_name == v["type"]), None
            )
            if tgt is not None:
                tyaw = float(tgt["yaw_deg"])
                tx, ty = float(tgt["x_mm"]), float(tgt["y_mm"])
                td = float(tgt["d_mm"])
                is_seat = kind in {"chair", "student_chair", "study_chair", "workshop_stool", "bar_stool"}
                dist = td / 2.0 + d / 2.0 + (20.0 if is_seat else 180.0)
                if int(round(tyaw)) % 360 == 0:
                    cands.append((tx, ty - dist, 180.0 if is_seat else 0.0))
                elif int(round(tyaw)) % 360 == 90:
                    cands.append((tx + dist, ty, 270.0 if is_seat else 90.0))
                elif int(round(tyaw)) % 360 == 270:
                    cands.append((tx - dist, ty, 90.0 if is_seat else 270.0))
                else:
                    cands.append((tx, ty + dist, 0.0))

        by = half_d - d / 2.0 - wall_gap
        lx = -half_w + d / 2.0 + wall_gap
        back_xs = {
            "back_left": [-half_w + w / 2.0 + 180.0, -half_w + w / 2.0 + 500.0, -half_w + w / 2.0 + 900.0],
            "back_center": [0.0, -350.0, 350.0, -700.0, 700.0],
            "back_right": [half_w - w / 2.0 - 140.0, half_w - w / 2.0 - 450.0, half_w - w / 2.0 - 800.0],
        }
        left_ys = {
            "left_back": [half_d - w / 2.0 - 180.0, half_d - w / 2.0 - 500.0],
            "left_center": [0.0, -300.0, 300.0, -650.0, 650.0],
            "left_front": [-half_d + w / 2.0 + 140.0, -half_d + w / 2.0 + 480.0, -half_d + w / 2.0 + 850.0],
        }
        interior = {
            "center": [(120.0, -140.0, 0.0), (0.0, 0.0, 0.0), (260.0, -260.0, 0.0), (-200.0, -250.0, 0.0)],
            "front_center": [(100.0, -half_d + d / 2.0 + 220.0, 180.0), (0.0, -half_d + d / 2.0 + 380.0, 180.0)],
            "front_right": [(half_w - w / 2.0 - 180.0, -half_d + d / 2.0 + 200.0, 0.0), (half_w - w / 2.0 - 320.0, -200.0, 0.0)],
            "right_center": [(half_w - w / 2.0 - 160.0, 150.0, 270.0), (half_w - w / 2.0 - 160.0, -150.0, 270.0)],
        }

        if kind in {"bookshelf", "wardrobe", "tv_stand", "shelving_rack"} and z in {"front_center", "front_right", "center"}:
            z = "left_center"

        if z in back_xs:
            for x in back_xs[z]:
                cands.append((x, by, 0.0))
        elif z in left_ys:
            for y in left_ys[z]:
                cands.append((lx, y, 90.0))
        elif z in interior:
            cands.extend(interior[z])

        for x in range(int(-half_w + w / 2 + 80), int(half_w - w / 2 - 60), 160):
            cands.append((float(x), by, 0.0))
        for y in range(int(half_d - w / 2 - 80), int(-half_d + w / 2 + 60), -160):
            cands.append((lx, float(y), 90.0))
        for gx in range(int(-half_w + w / 2 + 120), int(half_w - w / 2 - 100), 240):
            for gy in range(int(-half_d + d / 2 + 120), int(half_d - d / 2 - 100), 240):
                cands.append((float(gx), float(gy), 0.0))
        return cands

    for idx, it in enumerate(floor_raw, 1):
        kind = str(it["type"]).lower()
        spec = ASSET_CATALOG[kind]
        name = str(it.get("name") or f"{kind}_{idx}")
        w = float(it.get("w_mm") or spec["w"])
        d = float(it.get("d_mm") or spec["d"])
        h = float(it.get("h_mm") or spec["h"])
        zone = str(it.get("zone") or ("center" if spec["walkable"] else "back_center"))

        if spec["walkable"]:
            rx = max(-half_w + w / 2.0 + 40.0, min(half_w - w / 2.0 - 40.0, float(it.get("x_mm", 140.0))))
            ry = max(-half_d + d / 2.0 + 40.0, min(half_d - d / 2.0 - 40.0, float(it.get("y_mm", -160.0))))
            it.update({"name": name, "w_mm": w, "d_mm": d, "h_mm": h, "x_mm": round(rx, 1), "y_mm": round(ry, 1), "yaw_deg": 0.0})
            resolved_items.append(it)
            placed_by_name[name] = it
            continue

        chosen = None
        for cx, cy, cyaw in _candidate_points(zone, kind, w, d):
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

    # Resolve tabletop props cleanly onto surface hosts via 2D Tabletop Sub-Grid Solver
    by_parent: dict[str, list[dict[str, Any]]] = {}
    surface_hosts = [
        v for v in placed_by_name.values()
        if ASSET_CATALOG.get(str(v.get("type", "")).lower(), {}).get("surface_h")
    ]
    for idx, p in enumerate(tabletop_raw, 1):
        pl = str(p.get("placement") or "")
        pname = str(p.get("parent_name") or (pl.split(":", 1)[1].strip() if ":" in pl else ""))
        host = placed_by_name.get(pname) or (surface_hosts[idx % len(surface_hosts)] if surface_hosts else None)
        if host is None:
            continue
        p["name"] = str(p.get("name") or f"{p['type']}_{idx}")
        by_parent.setdefault(host["name"], []).append(p)

    for pname, grp in by_parent.items():
        host = placed_by_name[pname]
        surf_z = float(ASSET_CATALOG.get(str(host["type"]).lower(), {}).get("surface_h") or host["h_mm"])
        for sp in solve_tabletop_layout(host, grp):
            sp["z_mm"] = surf_z
            resolved_items.append(sp)

    return {"room": room, "items": resolved_items}
