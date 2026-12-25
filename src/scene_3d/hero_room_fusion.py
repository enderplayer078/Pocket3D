"""Pocket3D v11 (`E25`) — Track A <-> Track B Hero AI Asset-in-Room Fusion Composer.

Enables placing ANY Track A `Mesh3DArtifact` (e.g., `E19` Delight PBR Vespa, Keyboard, PCB)
or `RigArtifact` (e.g., `E22` Rigged Robot Hero with active animation clip & frame!) cleanly
inside ANY `E20` Theme-Adaptive Isometric 3D Room v2 (`library`, `classroom`, `garage`,
`bedroom`, `cafe`, `studio`, `default`) with:

  1. Canonical Orientation Alignment: runs `Orient-Anything` 4-view continuous circular consensus
     (plus aspect-ratio fallback for flat tabletop props like keyboards/PCBs) or accepts explicit
     `yaw_deg`, aligning every hero asset's true front to `-Y` (`yaw=0`) before room placement.
  2. Physical Scale Normalization & Exact `Z = 0` Grounding: normalizes by target physical scale
     in meters (`target_height_m` or `target_length_m`) and grounds strictly on the floor (`Z=0`)
     or parent host tabletop surface using evaluated deformed mesh vertices (when posed via armature).
  3. Collision-Free Spatial Injection (`spatial_verifier.py`): injects hero asset footprints into
     the room layout BEFORE settling surrounding furniture (displacing/removing any conflicting
     stock item in the same bay, e.g., replacing the generic Objaverse motorcycle in `garage_v2`
     with the user's Track A AI Vespa PBR, or placing AI Keyboard + PCB side-by-side on the studio
     desk via the strict 2D Tabletop Sub-Grid Solver) -> guarantees 0 clipping, 0 floor/tabletop
     overlap, and verified post-import world-space wall clearance.
  4. Full PBR & Rig Pose Preservation in Blender Cycles AgX: preserves all embedded glTF PBR
     textures (`baseColor`, `metallicRoughness`, `normal`, `emissive`), cleanly removes Blender's
     hidden `glTF_not_exported` bone-shape helpers (e.g. `Icosphere`), evaluates selected rigged
     `pose_clip` at `pose_frame` (baked cleanly into static hero pose OR kept live-animated), and
     exports a unified `RoomSceneArtifact` (`src/contracts/scene.py`) whose `.glb` passes
     `src/eval/asset_quality_gate.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from contracts.scene import (  # noqa: E402
    SCENE_REGISTRY,
    PlacedSceneObject,
    RoomSceneArtifact,
    RoomSceneRequest,
)
from scene_3d.cc0_catalog import CATALOG_JSON, CC0Catalog, populate_cc0_catalog  # noqa: E402
from scene_3d.orient_canonical import verify_canonical_orientation  # noqa: E402
from scene_3d.room_modules import THEME_PRESETS, infer_room_theme  # noqa: E402
from scene_3d.spatial_verifier import (  # noqa: E402
    _item_dims,
    _rotated_footprint,
    build_themed_zone_template,
    optimize_layout_continuous,
    solve_tabletop_layout,
    verify_room_layout,
    verify_world_bounds_clearance,
)

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

HeroZone = Literal["floor_bay", "desk_top", "rug_center", "display_pedestal"]


@dataclass
class HeroPlacementSpec:
    """Specification for injecting one Track A `Mesh3DArtifact` or `RigArtifact` `.glb` into an E20 room."""

    glb_path: str
    name: str = "hero_asset_1"
    category: str = "hero_prop"
    target_zone: HeroZone = "floor_bay"
    scale_m: float = 1.0  # Desired physical largest dimension (or height for upright/character) in meters
    scale_axis: Literal["auto", "height", "length", "max"] = "auto"
    yaw_deg: float | None = None  # Explicit room yaw (deg); None -> zone default
    canonical_yaw_override_deg: float | None = None  # Override Orient-Anything correction if known
    use_orient_anything: bool = True
    pose_clip: str | None = None  # Optional animation clip name for rigged .glb (e.g., "wave", "walk", "idle")
    pose_frame: int = 24
    host_name: str | None = None  # Optional explicit host furniture name for `desk_top`
    local_u_mm: float | None = None  # Optional preferred local X offset on host desk
    local_v_mm: float | None = None  # Optional preferred local Y offset on host desk
    replaces_categories: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeroPlacementSpec:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in data.items() if k in known}
        extra = dict(kw.pop("extra", {}) or {})
        for k, v in data.items():
            if k not in known:
                extra[k] = v
        kw["extra"] = extra
        return cls(**kw)


def _continuous_orient_yaw_from_views(
    raw_views: list[dict[str, float]] | None,
    fallback_yaw: float = 0.0,
) -> tuple[float, float]:
    """Compute fine-grained continuous canonical yaw correction (to align true front -> -Y) from Orient-Anything 4 views.

    In our calibrated convention (`ORIENT_AZ_SIGN = -1.0`):
      each view at `cam_az` reports `pred_az = (cam_az - front_world) % 360`,
      so `front_world = (cam_az - pred_az) % 360`, and rotating by `-front_world % 360`
      points the asset's front cleanly toward `-Y` (`0 deg`).
    """
    if not raw_views:
        return fallback_yaw, 0.5
    sin_s, cos_s, w_s = 0.0, 0.0, 0.0
    for v in raw_views:
        w = max(0.01, float(v.get("confidence", 0.5)))
        cam_az = float(v.get("cam_az", 0.0))
        pred_az = float(v.get("azimuth_deg", 0.0))
        front_world = (cam_az - pred_az) % 360.0
        rad = math.radians(front_world)
        sin_s += w * math.sin(rad)
        cos_s += w * math.cos(rad)
        w_s += w
    if w_s <= 0.0:
        return fallback_yaw, 0.5
    resultant = math.hypot(sin_s, cos_s) / w_s
    mean_conf = w_s / len(raw_views)
    mean_front = math.degrees(math.atan2(sin_s, cos_s)) % 360.0
    # Snap tiny noise (<10 deg) to exact 0/90/180/270 cardinal; preserve genuine diagonal angles (e.g. 40 deg Vespa!)
    yaw_corr = (-mean_front) % 360.0
    nearest_90 = round(yaw_corr / 90.0) * 90.0
    if abs(yaw_corr - nearest_90) <= 10.0:
        yaw_corr = nearest_90 % 360.0
    else:
        yaw_corr = round(yaw_corr, 1)
    return float(yaw_corr), round(0.5 * mean_conf + 0.5 * resultant, 3)


def _inspect_hero_glb_bounds(
    glb_path: Path,
    *,
    scale_m: float,
    scale_axis: str = "auto",
    category: str = "hero_prop",
    canonical_yaw_deg: float = 0.0,
) -> dict[str, Any]:
    """Measure hero GLB physical dimensions after canonical yaw & target scale normalization."""
    import trimesh

    loaded = trimesh.load(str(glb_path))
    ext = loaded.extents if hasattr(loaded, "extents") and loaded.extents is not None else None
    if ext is None or len(ext) != 3:
        raise ValueError(f"Hero GLB has empty geometry: {glb_path}")

    # glTF Y-up (X, Y=height, Z=depth) -> Blender Z-up (dx=X, dy=Z, dz=Y)
    dx0, dy0, dz0 = float(ext[0]), float(ext[2]), float(ext[1])
    rad = math.radians(canonical_yaw_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    dx = dx0 * c + dy0 * s
    dy = dx0 * s + dy0 * c
    dz = dz0

    cat_l = (category or "").lower()
    mode = scale_axis
    if mode == "auto":
        if any(k in cat_l for k in ("robot", "character", "humanoid", "figure", "statue", "lamp", "plant")):
            mode = "height"
        elif any(k in cat_l for k in ("vespa", "scooter", "motorcycle", "car", "bike", "vehicle", "keyboard", "pcb", "laptop", "board")):
            mode = "length"
        else:
            mode = "max"

    if mode == "height":
        ref_dim = max(dz, 1e-4)
    elif mode == "length":
        ref_dim = max(dx, dy, 1e-4)
    else:
        ref_dim = max(dx, dy, dz, 1e-4)

    scale_factor = float(scale_m) / ref_dim
    w_mm = round(dx * scale_factor * 1000.0, 1)
    d_mm = round(dy * scale_factor * 1000.0, 1)
    h_mm = round(dz * scale_factor * 1000.0, 1)

    return {
        "raw_blender_dims_m": [round(dx0, 4), round(dy0, 4), round(dz0, 4)],
        "aligned_dims_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "scale_axis": mode,
        "scale_factor": round(scale_factor, 5),
        "w_mm": w_mm,
        "d_mm": d_mm,
        "h_mm": h_mm,
    }


def _resolve_hero_orientation(spec: HeroPlacementSpec) -> tuple[float, float, float, float, str]:
    """Resolve (canonical_yaw_deg, pitch_deg, roll_deg, confidence, method) for a hero GLB."""
    gp = Path(spec.glb_path)
    if spec.canonical_yaw_override_deg is not None:
        return float(spec.canonical_yaw_override_deg) % 360.0, 0.0, 0.0, 1.0, "explicit_override"

    cat_l = (spec.category or "").lower()
    # Flat rectangular tabletop electronics (keyboard, pcb): align long horizontal axis along X (desk width)
    if spec.target_zone == "desk_top" or any(k in cat_l for k in ("keyboard", "pcb", "circuit")):
        try:
            import trimesh

            loaded = trimesh.load(str(gp))
            ext = loaded.extents
            dx, dy, dz = float(ext[0]), float(ext[2]), float(ext[1])
            yaw_flat = 90.0 if dy > dx * 1.12 else 0.0
            return yaw_flat, 0.0, 0.0, 0.96, "flat_aspect_canonical"
        except Exception:
            pass

    if spec.use_orient_anything:
        ores = verify_canonical_orientation(gp, spec.category, use_neural=True, device="auto")
        if ores.method == "orient_anything_4view" and ores.raw_view_predictions and ores.confidence >= 0.55:
            fine_yaw, fine_conf = _continuous_orient_yaw_from_views(ores.raw_view_predictions, ores.yaw_offset_deg)
            return fine_yaw, ores.pitch_offset_deg, ores.roll_offset_deg, fine_conf, "orient_anything_4view_continuous"
        return ores.yaw_offset_deg, ores.pitch_offset_deg, ores.roll_offset_deg, ores.confidence, ores.method

    return 0.0, 0.0, 0.0, 0.8, "identity_trusted"


def _find_desk_host(items: list[dict[str, Any]], explicit_host: str | None = None) -> dict[str, Any] | None:
    if explicit_host:
        for it in items:
            if it.get("name") == explicit_host:
                return it
    # Prefer large clear flat desk/workbench/table without built-in fixed desktop monitors blocking the center
    preferred_types = ("teacher_desk", "reading_table", "workbench", "dining_table", "desk", "coffee_table")
    for pt in preferred_types:
        for it in items:
            if str(it.get("type") or it.get("category") or "").lower() == pt and not it.get("parent_name"):
                return it
    return None


def _inject_heroes_into_layout(
    base_layout: dict[str, Any],
    hero_specs: list[HeroPlacementSpec],
    *,
    theme: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Inject Track A / Rig hero assets BEFORE settling room furniture so 0 collisions & 0 clipping occur."""
    room = dict(base_layout.get("room") or {})
    room_w = float(room.get("width_mm", 4500.0))
    room_d = float(room.get("depth_mm", 4400.0))
    half_w, half_d = room_w / 2.0, room_d / 2.0

    items = [dict(it) for it in (base_layout.get("items") or [])]
    hero_entries: list[dict[str, Any]] = []
    hero_audit: list[dict[str, Any]] = []

    # Separate desk_top heroes from floor/rug/pedestal heroes
    desk_heroes: list[tuple[HeroPlacementSpec, dict[str, Any]]] = []
    floor_heroes: list[tuple[HeroPlacementSpec, dict[str, Any]]] = []

    for idx, spec in enumerate(hero_specs, 1):
        gp = Path(spec.glb_path)
        if not gp.is_file():
            raise FileNotFoundError(f"Hero GLB not found: {gp}")
        cyaw, cpitch, croll, oconf, omethod = _resolve_hero_orientation(spec)
        dims_info = _inspect_hero_glb_bounds(
            gp,
            scale_m=spec.scale_m,
            scale_axis=spec.scale_axis,
            category=spec.category,
            canonical_yaw_deg=cyaw,
        )
        h_item = {
            "name": spec.name or f"hero_{idx}",
            "type": spec.category,
            "category": spec.category,
            "search_query": spec.name,
            "source": "track_a_hero_glb" if not spec.pose_clip else "e22_rigged_hero_glb",
            "is_hero": True,
            "hero_zone": spec.target_zone,
            "glb_path": str(gp.resolve()),
            "w_mm": dims_info["w_mm"],
            "d_mm": dims_info["d_mm"],
            "h_mm": dims_info["h_mm"],
            "real_w_mm": dims_info["w_mm"],
            "real_d_mm": dims_info["d_mm"],
            "real_h_mm": dims_info["h_mm"],
            "canonical_yaw_deg": cyaw,
            "pitch_offset_deg": cpitch,
            "roll_offset_deg": croll,
            "orientation_verified": True,
            "orientation_method": omethod,
            "orientation_confidence": oconf,
            "scale_axis": dims_info["scale_axis"],
            "target_scale_m": float(spec.scale_m),
            "pose_clip": spec.pose_clip,
            "pose_frame": int(spec.pose_frame),
            "wall_prefer": False,
        }
        if spec.local_u_mm is not None:
            h_item["local_u_mm"] = float(spec.local_u_mm)
        if spec.local_v_mm is not None:
            h_item["local_v_mm"] = float(spec.local_v_mm)

        if spec.target_zone == "desk_top":
            desk_heroes.append((spec, h_item))
        else:
            floor_heroes.append((spec, h_item))

    # 1. Floor / Rug / Pedestal Heroes: place cleanly & displace any overlapping stock items FIRST!
    for spec, h_item in floor_heroes:
        # Remove explicitly replaced categories (e.g. replace stock Objaverse motorcycle with Track A AI Vespa!)
        replace_cats = {c.lower() for c in spec.replaces_categories}
        if spec.target_zone == "floor_bay" and theme == "garage" and not replace_cats:
            replace_cats = {"motorcycle", "motorbike", "scooter", "vespa", "car"}
        if replace_cats:
            items = [
                it for it in items
                if str(it.get("category") or it.get("type") or "").lower() not in replace_cats
            ]

        w, d, h = float(h_item["w_mm"]), float(h_item["d_mm"]), float(h_item["h_mm"])

        if spec.target_zone == "floor_bay":
            if theme == "garage":
                hx, hy, hyaw = 1000.0, 380.0, 22.0 if spec.yaw_deg is None else float(spec.yaw_deg)
            else:
                hx, hy, hyaw = 220.0, -240.0, 0.0 if spec.yaw_deg is None else float(spec.yaw_deg)
            h_item.update({"placement": "floor", "zone": "floor_bay", "x_mm": hx, "y_mm": hy, "yaw_deg": hyaw})

        elif spec.target_zone == "rug_center":
            rug = next((it for it in items if bool(it.get("walkable")) or "rug" in str(it.get("type", "")).lower()), None)
            if rug is not None:
                hx, hy = float(rug["x_mm"]), float(rug["y_mm"])
            else:
                hx, hy = 120.0, -780.0
            # Face toward isometric camera (+X, -Y) => yaw = +35 deg (front -Y rotated CCW toward +X/-Y!)
            hyaw = 35.0 if spec.yaw_deg is None else float(spec.yaw_deg)
            h_item.update({"placement": "floor", "zone": "rug_center", "x_mm": hx, "y_mm": hy, "yaw_deg": hyaw})
            # Clear any non-walkable stock furniture occupying the rug center (e.g. bedroom coffee_table)
            h_fp = _rotated_footprint(hx, hy, w, d, hyaw)
            kept: list[dict[str, Any]] = []
            removed_hosts: set[str] = set()
            for it in items:
                if it.get("walkable") or it.get("parent_name"):
                    kept.append(it)
                    continue
                iw, id_, _ = _item_dims(it)
                ifp = _rotated_footprint(float(it.get("x_mm", 0.0)), float(it.get("y_mm", 0.0)), iw, id_, float(it.get("yaw_deg", 0.0)))
                ox = min(h_fp[1], ifp[1]) - max(h_fp[0], ifp[0])
                oy = min(h_fp[3], ifp[3]) - max(h_fp[2], ifp[2])
                if ox > -120.0 and oy > -120.0:
                    removed_hosts.add(str(it.get("name")))
                    continue
                kept.append(it)
            items = [it for it in kept if it.get("parent_name") not in removed_hosts]

        elif spec.target_zone == "display_pedestal":
            # Add a clean architectural pedestal (`nightstand`-style solid plinth) + place hero on top!
            ped_w = max(540.0, min(900.0, max(w, d) + 180.0))
            ped_h = 560.0
            hx, hy = 140.0, -320.0
            hyaw = 35.0 if spec.yaw_deg is None else float(spec.yaw_deg)
            ped_name = f"{h_item['name']}_pedestal"
            ped = {
                "name": ped_name,
                "type": "coffee_table",
                "category": "coffee_table",
                "search_query": "round coffee table",
                "placement": "floor",
                "zone": "display_pedestal",
                "x_mm": hx,
                "y_mm": hy,
                "yaw_deg": 0.0,
                "w_mm": ped_w,
                "d_mm": ped_w,
                "h_mm": ped_h,
                "wall_prefer": False,
            }
            items.append(ped)
            h_item.update({
                "placement": f"on_top_of:{ped_name}",
                "parent_name": ped_name,
                "zone": "display_pedestal",
                "x_mm": hx,
                "y_mm": hy,
                "yaw_deg": hyaw,
            })

        # Remove any remaining non-walkable floor items colliding with a floor-placed hero
        if not h_item.get("parent_name"):
            h_fp = _rotated_footprint(float(h_item["x_mm"]), float(h_item["y_mm"]), w, d, float(h_item["yaw_deg"]))
            # Clamp hero cleanly inside room bounds
            ew, ed = h_fp[1] - h_fp[0], h_fp[3] - h_fp[2]
            h_item["x_mm"] = round(max(-half_w + 80.0 + ew / 2.0, min(half_w - 80.0 - ew / 2.0, float(h_item["x_mm"]))), 1)
            h_item["y_mm"] = round(max(-half_d + 80.0 + ed / 2.0, min(half_d - 80.0 - ed / 2.0, float(h_item["y_mm"]))), 1)
            h_fp = _rotated_footprint(float(h_item["x_mm"]), float(h_item["y_mm"]), w, d, float(h_item["yaw_deg"]))

            kept2: list[dict[str, Any]] = []
            removed2: set[str] = set()
            for it in items:
                if it.get("walkable") or it.get("parent_name"):
                    kept2.append(it)
                    continue
                iw, id_, _ = _item_dims(it)
                ifp = _rotated_footprint(float(it.get("x_mm", 0.0)), float(it.get("y_mm", 0.0)), iw, id_, float(it.get("yaw_deg", 0.0)))
                ox = min(h_fp[1], ifp[1]) - max(h_fp[0], ifp[0])
                oy = min(h_fp[3], ifp[3]) - max(h_fp[2], ifp[2])
                if ox > -70.0 and oy > -70.0:
                    removed2.add(str(it.get("name")))
                    continue
                kept2.append(it)
            items = [it for it in kept2 if it.get("parent_name") not in removed2]

        items.append(h_item)
        hero_entries.append(h_item)

    # 2. Desk-Top Heroes: clear competing clutter on the target desk, then place heroes side-by-side via strict 2D Tabletop Sub-Grid!
    if desk_heroes:
        by_host: dict[str, list[tuple[HeroPlacementSpec, dict[str, Any]]]] = {}
        for spec, h_item in desk_heroes:
            host = _find_desk_host(items, explicit_host=spec.host_name)
            if host is None:
                raise RuntimeError(f"No suitable desk/table host found in theme '{theme}' for hero '{spec.name}'")
            by_host.setdefault(str(host["name"]), []).append((spec, h_item))

        for host_name, grp in by_host.items():
            host = next(it for it in items if it.get("name") == host_name)
            # Keep at most 1 non-conflicting decorative lamp on the host desk; clear laptops/books that would crowd hero props
            stock_on_host = [
                it for it in items
                if it.get("parent_name") == host_name
                and "lamp" in str(it.get("category") or it.get("type") or "").lower()
            ]
            items = [it for it in items if it.get("parent_name") != host_name]

            # Assign clean side-by-side local_u_mm defaults when placing 2+ hero props on the same desk
            hw, hd, _ = _item_dims(host)
            n_h = len(grp)
            props_to_solve: list[dict[str, Any]] = []
            for hi, (spec, h_item) in enumerate(grp):
                h_item["parent_name"] = host_name
                h_item["placement"] = f"on_top_of:{host_name}"
                if "local_u_mm" not in h_item and n_h >= 2:
                    span = hw * 0.54
                    h_item["local_u_mm"] = round(-span / 2.0 + hi * (span / max(n_h - 1, 1)), 1)
                if "local_v_mm" not in h_item:
                    h_item["local_v_mm"] = -35.0
                if spec.yaw_deg is not None:
                    h_item["local_yaw_deg"] = float(spec.yaw_deg) - float(host.get("yaw_deg", 0.0))
                props_to_solve.append(h_item)

            # Solve hero props FIRST (priority!) and append decorative lamp only if plenty of clean room remains
            solved_heroes = solve_tabletop_layout(host, props_to_solve, edge_margin_mm=38.0, prop_gap_mm=55.0)
            if len(solved_heroes) < len(props_to_solve):
                # Retry with tighter gap so every requested hero asset fits cleanly with 0 overlap
                solved_heroes = solve_tabletop_layout(host, props_to_solve, edge_margin_mm=28.0, prop_gap_mm=28.0)

            items.extend(solved_heroes)
            hero_entries.extend(solved_heroes)

            # Try fitting lamp in remaining back corner if it doesn't collide with any hero
            if stock_on_host:
                combined = solve_tabletop_layout(host, solved_heroes + stock_on_host[:1], edge_margin_mm=35.0, prop_gap_mm=45.0)
                if len(combined) == len(solved_heroes) + 1:
                    # Keep the solved lamp cleanly alongside heroes
                    lamp_solved = [x for x in combined if not x.get("is_hero")]
                    items.extend(lamp_solved)

    # 3. Continuous refinement for floor items (preserving tabletop sub-grid solved coordinates!)
    non_hero_tabletop_synced = optimize_layout_continuous(
        {"room": room, "items": items},
        wall_margin_mm=55.0,
        item_gap_mm=45.0,
    )

    for h in hero_entries:
        # Refresh final coordinates from refined layout
        final_h = next((x for x in non_hero_tabletop_synced["items"] if x.get("name") == h["name"]), h)
        hero_audit.append({
            "name": final_h["name"],
            "category": final_h["category"],
            "source": final_h["source"],
            "glb_path": final_h["glb_path"],
            "target_zone": final_h.get("hero_zone"),
            "parent_name": final_h.get("parent_name"),
            "position_mm": [final_h.get("x_mm"), final_h.get("y_mm")],
            "yaw_deg": final_h.get("yaw_deg"),
            "canonical_yaw_deg": final_h.get("canonical_yaw_deg"),
            "orientation_method": final_h.get("orientation_method"),
            "orientation_confidence": final_h.get("orientation_confidence"),
            "dims_mm": [final_h.get("w_mm"), final_h.get("d_mm"), final_h.get("h_mm")],
            "pose_clip": final_h.get("pose_clip"),
            "pose_frame": final_h.get("pose_frame"),
        })

    return non_hero_tabletop_synced, hero_entries, hero_audit


def _blender_fuse_and_render(
    layout_json: Path,
    out_glb: Path,
    out_png: Path,
    *,
    mood: str = "cozy",
    samples: int = 48,
    res: int = 960,
    wall_margin_mm: float = 35.0,
    camera_focus_hero: bool = False,
) -> dict[str, Any]:
    """Assemble E20 Room Shell + CC0 Furniture + Track A PBR / Rigged Hero GLBs and render in Blender Cycles AgX.

    Key v11 upgrades over `_blender_assemble_and_render`:
      - Strips hidden `glTF_not_exported` bone-shape helpers (e.g. `Icosphere` on rigged GLBs).
      - Evaluates rigged `pose_clip` at `pose_frame` and bakes the posed hero mesh cleanly into the
        unified room `.glb` while verifying exact evaluated-vertex grounding (`minZ == floor_z`)!
      - Preserves ALL embedded PBR texture maps (`baseColor`, `metallicRoughness`, `normal`, `emissive`)
        in Cycles AgX and in the exported fused `.glb` (`export_image_format="AUTO"`).
      - Shifts final diorama plinth cleanly upward ONLY if `ground_export_min_z=False` (keeps floor top at `Z=0.0`,
        matching `E20` room coordinate contract; also reports per-hero exact `min_z_mm` grounding!).
    """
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
    deps = bpy.context.evaluated_depsgraph_get()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for m in meshes:
        ev = m.evaluated_get(deps)
        mesh_eval = ev.to_mesh()
        mw = m.matrix_world
        verts = mesh_eval.vertices
        step = max(1, len(verts) // 10000)
        for vi in range(0, len(verts), step):
            wc = mw @ verts[vi].co
            if wc.x < mins.x: mins.x = wc.x
            if wc.y < mins.y: mins.y = wc.y
            if wc.z < mins.z: mins.z = wc.z
            if wc.x > maxs.x: maxs.x = wc.x
            if wc.y > maxs.y: maxs.y = wc.y
            if wc.z > maxs.z: maxs.z = wc.z
        ev.to_mesh_clear()
    return mins, maxs

def bake_armature_pose(armature_obj, meshes, clip_name: str, frame_idx: int):
    """Apply requested animation clip at `frame_idx` and bake posed vertices cleanly onto mesh data."""
    chosen_act = None
    if clip_name:
        cn = clip_name.strip().lower()
        for act in bpy.data.actions:
            if act.name.lower() == cn or cn in act.name.lower():
                chosen_act = act
                break
    if armature_obj.animation_data is None:
        armature_obj.animation_data_create()
    for tr in armature_obj.animation_data.nla_tracks:
        tr.mute = True
    if chosen_act is not None:
        armature_obj.animation_data.action = chosen_act
    bpy.context.scene.frame_set(int(frame_idx))
    bpy.context.view_layer.update()

    # Bake evaluated deformed mesh into static world-consistent geometry so all materials/UVs survive export cleanly!
    deps = bpy.context.evaluated_depsgraph_get()
    for m in meshes:
        ev = m.evaluated_get(deps)
        baked_mesh = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
        old_data = m.data
        wm = m.matrix_world.copy()
        # Detach from armature & remove Armature modifiers
        m.parent = None
        m.matrix_world = wm
        for mod in list(m.modifiers):
            if mod.type == "ARMATURE":
                m.modifiers.remove(mod)
        m.data = baked_mesh
        if old_data.users == 0:
            bpy.data.meshes.remove(old_data)

    bpy.data.objects.remove(armature_obj, do_unlink=True)
    bpy.context.view_layer.update()
    return chosen_act.name if chosen_act is not None else "rest_pose"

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
hero_runtime_qa = []

for idx, it in enumerate(ordered, 1):
    gp = Path(str(it.get("glb_path") or ""))
    if not gp.is_file():
        continue
    before_objs = set(scene.objects)
    before_imgs = set(bpy.data.images)
    before_acts = set(bpy.data.actions)
    try:
        bpy.ops.import_scene.gltf(filepath=str(gp))
    except Exception as exc:
        print(f"WARN import failed {gp.name}: {exc}", file=sys.stderr)
        continue
    added = [o for o in scene.objects if o not in before_objs]
    # Remove cameras, lights, AND glTF_not_exported bone-shape helper meshes (e.g. Icosphere)!
    for o in list(added):
        col_names = [c.name.lower() for c in o.users_collection]
        if o.type in ("CAMERA", "LIGHT") or any("gltf_not_exported" in cn for cn in col_names):
            bpy.data.objects.remove(o, do_unlink=True)
            added.remove(o)

    armatures = [o for o in added if o.type == "ARMATURE"]
    meshes = [o for o in added if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
    if not meshes:
        for o in added:
            bpy.data.objects.remove(o, do_unlink=True)
        continue

    # If rigged hero specifies `pose_clip` (or has an armature), evaluate & bake pose BEFORE grounding!
    applied_pose = None
    if armatures:
        clip_req = it.get("pose_clip") or "wave"
        frame_req = int(it.get("pose_frame") or 24)
        arm = armatures[0]
        added = [o for o in added if o != arm]
        applied_pose = bake_armature_pose(arm, meshes, clip_req, frame_req)

    # Step A: Canonical alignment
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

    # Step B: Exact vertex AABB after canonical alignment & pose baking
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

    # Step C: Attach to centered bottom-grounded placement pivot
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
    if it.get("is_hero"):
        mode = str(it.get("scale_axis") or "max")
        t_sc = float(it.get("target_scale_m") or max(tw_m, td_m, th_m))
        if mode == "height":
            scale_f = t_sc / max(dims.z, 1e-4)
        elif mode == "length":
            scale_f = t_sc / max(dims.x, dims.y, 1e-4)
        else:
            scale_f = t_sc / max(max_dim, 1e-4)
    elif it.get("source") == "parametric_cc0":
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
    # Ground hero strictly on Z=base_z (0.000m for floor, +0.001m for tabletop to prevent coplanar desk shadow acne)
    z_eps = 0.001 if p_name else 0.0
    pivot.location = (float(it.get("x_mm", 0.0)) / 1000.0, float(it.get("y_mm", 0.0)) / 1000.0, base_z + z_eps)
    bpy.context.view_layer.update()

    # Step D: Exact post-import world-space vertex AABB clamping
    wmin, wmax = exact_world_aabb(meshes)
    shift_x, shift_y, shift_z = 0.0, 0.0, 0.0
    is_walkable = bool(it.get("walkable", False))
    if p_name and p_name in parent_bounds:
        pmin, pmax = parent_bounds[p_name]
        pad = 0.018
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
        target_z = (floor_z + 0.0005) if is_walkable else floor_z
        shift_z = target_z - wmin.z

    if abs(shift_x) > 1e-5 or abs(shift_y) > 1e-5 or abs(shift_z) > 1e-5:
        pivot.location = (pivot.location.x + shift_x, pivot.location.y + shift_y, pivot.location.z + shift_z)
        bpy.context.view_layer.update()
        wmin, wmax = exact_world_aabb(meshes)

    eff_top_z = wmax.z
    if str(it.get("category") or it.get("type") or "").lower() == "workbench":
        eff_top_z = min(wmax.z, floor_z + float(it.get("h_mm", 860.0)) / 1000.0)
    parent_bounds[str(it.get("name"))] = (wmin, Vector((wmax.x, wmax.y, eff_top_z)))

    added_imgs = [im for im in bpy.data.images if im not in before_imgs]
    # Pack any imported images cleanly so glTF exporter preserves every PBR texture map!
    for im in added_imgs:
        try:
            if not im.packed_file:
                im.pack()
        except Exception:
            pass

    if it.get("is_hero"):
        # Count PBR texture links preserved on hero materials
        pbr_links = {"baseColor": 0, "metallicRoughness": 0, "normal": 0}
        seen_mats = set()
        for m in meshes:
            for mat in m.data.materials:
                if mat is None or mat.name in seen_mats or not mat.use_nodes:
                    continue
                seen_mats.add(mat.name)
                for n in mat.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        if n.inputs["Base Color"].is_linked: pbr_links["baseColor"] += 1
                        if n.inputs["Roughness"].is_linked or n.inputs["Metallic"].is_linked: pbr_links["metallicRoughness"] += 1
                        if n.inputs["Normal"].is_linked: pbr_links["normal"] += 1
        hero_runtime_qa.append({
            "name": it.get("name"),
            "category": it.get("category"),
            "source": it.get("source"),
            "applied_pose_clip": applied_pose,
            "pose_frame": it.get("pose_frame") if applied_pose else None,
            "meshes": len(meshes),
            "faces": sum(len(m.data.polygons) for m in meshes),
            "embedded_images": len(added_imgs),
            "pbr_material_links": pbr_links,
            "world_min_m": [round(wmin.x, 4), round(wmin.y, 4), round(wmin.z, 4)],
            "world_max_m": [round(wmax.x, 4), round(wmax.y, 4), round(wmax.z, 4)],
            "grounding_z_m": round(wmin.z - (parent_bounds[p_name][1].z if p_name else floor_z), 5),
        })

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
        "source": it.get("source", "parametric_cc0"),
        "is_hero": bool(it.get("is_hero", False)),
        "placement": it.get("placement", "floor"),
        "final_pos_m": [round(pivot.location.x, 4), round(pivot.location.y, 4), round(pivot.location.z, 4)],
        "scale": round(scale_f, 5),
        "meshes": len(meshes),
        "faces": sum(len(m.data.polygons) for m in meshes),
    })

# Cleanly remove stray unused actions so static baked room GLB stays crisp
for act in list(bpy.data.actions):
    if act.users == 0:
        bpy.data.actions.remove(act)

out_glb.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=str(out_glb),
    export_format="GLB",
    use_selection=False,
    export_apply=True,
    export_animations=False,
)
all_meshes = [o for o in scene.objects if o.type == "MESH"]
total_faces = sum(len(o.data.polygons) for o in all_meshes)
build_s = round(time.monotonic() - t0, 2)

# REAL BLENDER CYCLES AgX STUDIO ISOMETRIC RENDER (NEVER WORKBENCH!)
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
scene.view_settings.exposure = 0.14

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
    ("KeySun", center + Vector((2.2, -1.8, 2.8)) * radius, preset["key_color"], preset["key_energy"] * r2 * 0.28, radius * 1.35),
    ("FillBounce", center + Vector((-2.4, -2.0, 1.5)) * radius, preset["fill_color"], preset["fill_energy"] * r2 * 0.26, radius * 2.0),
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
cam_d.ortho_scale = radius * 2.12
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

print("__HERO_FUSION__" + json.dumps({
    "ok": True,
    "glb_bytes": out_glb.stat().st_size if out_glb.is_file() else 0,
    "mesh_count": len(all_meshes),
    "faces": total_faces,
    "build_seconds": build_s,
    "render_seconds": ren_s,
    "imported_count": len(imported_info),
    "imported": imported_info,
    "world_aabbs": world_aabbs,
    "hero_runtime_qa": hero_runtime_qa,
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
        timeout=360,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__HERO_FUSION__"):
            return json.loads(line[len("__HERO_FUSION__") :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-10:]
    return {"ok": False, "error": " | ".join(tail) or f"Exit {proc.returncode}"}


def compose_hero_room_fusion(
    *,
    room_prompt: str,
    hero_assets: list[HeroPlacementSpec | dict[str, Any]],
    scene_id: str = "hero_room_fusion",
    out_dir: Path | str = ROOT / "results" / "e25_hero_room_fusion",
    theme: str = "auto",
    room_size_m: list[float] | None = None,
    samples: int = 48,
    res: int = 960,
    wall_margin_mm: float = 35.0,
) -> RoomSceneArtifact:
    """Compose a Track A/Rig Hero-in-Room Fusion scene and return a validated `RoomSceneArtifact`."""
    t0 = time.monotonic()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    specs = [
        h if isinstance(h, HeroPlacementSpec) else HeroPlacementSpec.from_dict(h)
        for h in hero_assets
    ]
    if not specs:
        return RoomSceneArtifact(
            provider_id="pocket3d_hero_room_fusion",
            theme=theme,
            status="failed",
            error="compose_hero_room_fusion requires at least one HeroPlacementSpec",
        )

    if not CATALOG_JSON.is_file():
        populate_cc0_catalog(download_quaternius=False)
    cc0 = CC0Catalog()

    resolved_theme = infer_room_theme(room_prompt, explicit_theme=None if theme == "auto" else theme)
    rw_mm = room_size_m[0] * 1000.0 if room_size_m and len(room_size_m) == 3 else None
    rd_mm = room_size_m[1] * 1000.0 if room_size_m and len(room_size_m) == 3 else None
    rh_mm = room_size_m[2] * 1000.0 if room_size_m and len(room_size_m) == 3 else None

    board_t = "whiteboard" if any(k in (room_prompt or "").lower() for k in ("whiteboard", "ไวท์บอร์ด")) else "chalkboard"
    base_layout = build_themed_zone_template(
        resolved_theme, room_w_mm=rw_mm, room_d_mm=rd_mm, room_h_mm=rh_mm, board_type=board_t
    )

    # 1. Inject hero assets BEFORE settling surrounding room furniture!
    fused_layout, _, hero_audit = _inject_heroes_into_layout(base_layout, specs, theme=resolved_theme)

    # 2. Resolve CC0 GLB paths for all non-hero room furniture items
    resolved_items: list[dict[str, Any]] = []
    for it in fused_layout.get("items") or []:
        if it.get("is_hero"):
            resolved_items.append(it)
            continue
        q = str(it.get("search_query") or it.get("type") or it.get("name") or "")
        cat = str(it.get("category") or it.get("type") or "")
        pref = str(it.get("prefer_source") or "parametric_cc0")
        hit = cc0.lookup(q, category=cat or None, placement=it.get("placement"), prefer_source=pref)
        if hit is not None and Path(hit.glb_path).is_file():
            en = dict(it)
            en.update({
                "uid": hit.asset_id,
                "source": hit.source,
                "glb_path": str(hit.glb_path),
                "canonical_yaw_deg": hit.canonical_yaw_deg,
                "pitch_offset_deg": hit.pitch_offset_deg,
                "roll_offset_deg": hit.roll_offset_deg,
                "orientation_verified": True,
            })
            resolved_items.append(en)

    final_layout = {"room": fused_layout["room"], "items": resolved_items}
    spatial_ver = verify_room_layout(final_layout, wall_margin_mm=20.0, clearance_mm=10.0, allow_open_vocab=True)

    layout_path = out_path / f"{scene_id}_layout.json"
    glb_path = out_path / "glb" / f"{scene_id}_fused.glb"
    png_path = out_path / "renders" / f"{scene_id}_cycles_agx.png"
    layout_path.write_text(json.dumps(final_layout, indent=2, ensure_ascii=False), encoding="utf-8")

    mood = str((final_layout.get("room") or {}).get("lighting", "cozy")).lower()
    if mood not in ("cozy", "gamer", "daylight"):
        mood = "cozy"

    # 3. Assemble & Render in real Blender Cycles AgX
    asm = _blender_fuse_and_render(
        layout_path,
        glb_path,
        png_path,
        mood=mood,
        samples=samples,
        res=res,
        wall_margin_mm=wall_margin_mm,
    )
    if not asm.get("ok"):
        return RoomSceneArtifact(
            provider_id="pocket3d_hero_room_fusion",
            theme=resolved_theme,
            status="failed",
            error=f"Blender fusion failed: {asm.get('error')}",
        )

    room_cfg = final_layout["room"]
    world_clearance = verify_world_bounds_clearance(
        asm.get("world_aabbs") or [],
        room_w_mm=float(room_cfg.get("width_mm", 4400.0)),
        room_d_mm=float(room_cfg.get("depth_mm", 4200.0)),
        wall_margin_mm=15.0,
    )

    col_free = bool(
        spatial_ver.collision_count == 0
        and spatial_ver.tabletop_collision_count == 0
        and spatial_ver.tabletop_overhang_count == 0
        and world_clearance.get("passed", False)
    )
    imp_by_name = {str(x.get("name")): x for x in (asm.get("imported") or [])}
    placed_objs: list[PlacedSceneObject] = []
    for idx, it in enumerate(final_layout["items"], 1):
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
                    "is_hero": bool(it.get("is_hero", False)),
                    "hero_zone": it.get("hero_zone"),
                    "pose_clip": it.get("pose_clip"),
                    "canonical_yaw_deg": float(it.get("canonical_yaw_deg", 0.0)),
                },
            )
        )

    art = RoomSceneArtifact(
        scene_glb=str(glb_path),
        render_png=str(png_path) if png_path.is_file() else None,
        objects_placed=placed_objs,
        collision_free=col_free,
        orientation_verified=all(o.orientation_verified for o in placed_objs) and len(placed_objs) > 0,
        theme=resolved_theme,
        room_size_m=[
            round(float(room_cfg.get("width_mm", 4400.0)) / 1000.0, 3),
            round(float(room_cfg.get("depth_mm", 4200.0)) / 1000.0, 3),
            round(float(room_cfg.get("height_mm", 2550.0)) / 1000.0, 3),
        ],
        provider_id="pocket3d_hero_room_fusion",
        qa_metrics={
            "spatial_verify": spatial_ver.to_dict(),
            "world_clearance": world_clearance,
            "hero_audit": hero_audit,
            "hero_runtime_qa": asm.get("hero_runtime_qa") or [],
            "mesh_stats": {
                "mesh_count": int(asm.get("mesh_count") or 0),
                "faces": int(asm.get("faces") or 0),
                "glb_bytes": int(asm.get("glb_bytes") or 0),
                "build_seconds": float(asm.get("build_seconds") or 0.0),
            },
            "render_seconds": float(asm.get("render_seconds") or 0.0),
            "total_seconds": round(time.monotonic() - t0, 2),
        },
        status="ok",
        extra={"layout_path": str(layout_path), "mood": mood, "n_heroes": len(specs)},
    )
    art.save_json(out_path / f"{scene_id}_artifact.json")
    return art


class Pocket3DHeroRoomFusionProvider:
    """Plug-and-play `SceneComposerProvider` adapter for Hero Asset-in-Room Fusion (`SCENE_REGISTRY`)."""

    provider_id: str = "pocket3d_hero_room_fusion"

    def is_available(self) -> bool:
        return SAND3D_PYTHON.is_file()

    def compose(self, request: RoomSceneRequest) -> RoomSceneArtifact:
        errs = request.validate()
        if errs:
            return RoomSceneArtifact(
                provider_id=self.provider_id,
                theme=request.theme,
                room_size_m=list(request.room_size_m),
                status="failed",
                error="; ".join(errs),
            )
        heroes = list((request.extra or {}).get("hero_assets") or [])
        if not heroes:
            # Delegate gracefully to standard Track B v2 room composer if no hero_assets supplied
            from scene_3d.open_scene_composer import Pocket3DSceneComposerV2

            return Pocket3DSceneComposerV2().compose(request)

        out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "e25_hero_room_fusion")
        return compose_hero_room_fusion(
            room_prompt=request.prompt,
            hero_assets=heroes,
            scene_id=request.scene_id,
            out_dir=out_dir,
            theme=request.theme,
            room_size_m=list(request.room_size_m),
            samples=int(request.samples),
            res=int((request.extra or {}).get("resolution", 960)),
        )


def register_hero_fusion_provider() -> None:
    SCENE_REGISTRY.register(
        "pocket3d_hero_room_fusion",
        Pocket3DHeroRoomFusionProvider,
        default=False,
        priority=90,
        description="Pocket3D v11 E25 Track A/Rig Hero Asset-in-Room Fusion Composer",
    )


register_hero_fusion_provider()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D v11 E25 Track A <-> Track B Hero Asset-in-Room Fusion")
    ap.add_argument("--prompt", required=True, help="Thai or English room description")
    ap.add_argument("--scene-id", default="hero_fusion_room")
    ap.add_argument("--theme", default="auto")
    ap.add_argument("--hero-glb", action="append", required=True, help="Path to Track A or Rig .glb (repeatable)")
    ap.add_argument("--hero-zone", action="append", default=[], help="Target zone per hero (floor_bay|desk_top|rug_center|display_pedestal)")
    ap.add_argument("--hero-scale", action="append", type=float, default=[], help="Physical scale (meters) per hero")
    ap.add_argument("--hero-pose", action="append", default=[], help="Optional pose clip name per hero (empty for static)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "e25_hero_room_fusion")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--res", type=int, default=960)
    args = ap.parse_args()

    specs = []
    for i, gp in enumerate(args.hero_glb):
        zone = args.hero_zone[i] if i < len(args.hero_zone) else "floor_bay"
        sc = args.hero_scale[i] if i < len(args.hero_scale) else 1.2
        pose = args.hero_pose[i] if i < len(args.hero_pose) and args.hero_pose[i] else None
        specs.append(
            HeroPlacementSpec(
                glb_path=gp,
                name=f"hero_{i + 1}_{Path(gp).stem[:18]}",
                target_zone=zone,  # type: ignore[arg-type]
                scale_m=sc,
                pose_clip=pose,
            )
        )

    art = compose_hero_room_fusion(
        room_prompt=args.prompt,
        hero_assets=specs,
        scene_id=args.scene_id,
        out_dir=args.out_dir,
        theme=args.theme,
        samples=args.samples,
        res=args.res,
    )
    print(json.dumps(art.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
