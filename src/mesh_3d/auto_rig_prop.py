"""Pocket3D v10 (E22) — SAM 2.1 Multi-Mesh -> Zero-CUDA Articulated Prop Auto-Rigger.

Takes ANY Multi-Mesh PBR `.glb` (from Pocket3D E12/E16/E17 or external CAD/glTF packs)
and automatically constructs a hierarchical `root` + per-part `Armature` at exact
computed geometric contact pivots/axes (revolute wheel/hinge axes, prismatic telescoping
shaft, or steering pivot), binds vertices with clean rigid bone weights (`1.0` per part =
zero tearing), bakes multi-clip animations (`idle`, `articulate_demo`), and exports
animated `.glb`, `.fbx`, and `rig_manifest.json`.

Implements ``RigAnimProvider`` from ``src/contracts/rigging.py`` and registers
``"local_prop_articulator"`` into ``RIG_REGISTRY``.

Cross-venv safe:
  - Runs natively in-process inside ``.venvs/sand3d-bpy/bin/python`` (Blender 5.2+ ``bpy``).
  - When imported from another venv (e.g. ``.venvs/mesh3d``), transparently dispatches
    execution to ``.venvs/sand3d-bpy/bin/python`` via subprocess and returns a validated
    ``RigArtifact``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure `src/` is importable whether invoked as `python src/mesh_3d/auto_rig_prop.py` or module
_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parents[1]
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from contracts.rigging import (  # noqa: E402
    RIG_REGISTRY,
    RigAnimationClip,
    RigArtifact,
    RigJoint,
    RigRequest,
)

DEFAULT_BPY_PYTHON = _REPO_ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"


def _resolve_bpy_python() -> Path | None:
    env_p = os.environ.get("POCKET3D_BPY_PYTHON")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    if DEFAULT_BPY_PYTHON.is_file():
        return DEFAULT_BPY_PYTHON
    return None


def _has_bpy_in_process() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pure-Python glTF 2.0 binary (.glb) Rig & Animation QA Inspector (0 heavy deps)
# ---------------------------------------------------------------------------
def inspect_glb_rig_qa(glb_path: str | Path) -> dict[str, Any]:
    """Parse glTF 2.0 JSON chunk directly from a `.glb` to verify real skins & animations."""
    p = Path(glb_path)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    data = p.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return {"ok": False, "error": "Invalid glTF binary header"}
    _version, _length = struct.unpack("<II", data[4:12])
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    if chunk_type != 0x4E4F534A:  # 'JSON'
        return {"ok": False, "error": "First glTF chunk is not JSON"}
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))

    skins = gltf.get("skins", [])
    anims = gltf.get("animations", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    joint_indices = sorted({int(j) for s in skins for j in s.get("joints", [])})
    joint_names = [nodes[i].get("name", f"joint_{i}") for i in joint_indices if 0 <= i < len(nodes)]
    anim_names = [a.get("name", f"anim_{idx}") for idx, a in enumerate(anims)]
    total_channels = sum(len(a.get("channels", [])) for a in anims)

    # Check if primitives have JOINTS_0 & WEIGHTS_0 attributes
    skinned_primitives = 0
    total_primitives = 0
    for m in meshes:
        for prim in m.get("primitives", []):
            total_primitives += 1
            attrs = prim.get("attributes", {})
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                skinned_primitives += 1

    return {
        "ok": True,
        "glb_bytes": len(data),
        "has_skins": len(skins) > 0,
        "skin_count": len(skins),
        "joint_count": len(joint_indices),
        "joint_names": joint_names,
        "has_animations": len(anims) > 0,
        "animation_count": len(anims),
        "animation_names": anim_names,
        "animation_channels": total_channels,
        "mesh_count": len(meshes),
        "node_count": len(nodes),
        "skinned_primitives": skinned_primitives,
        "total_primitives": total_primitives,
    }


# ---------------------------------------------------------------------------
# Blender bpy implementation (loaded lazily when running inside sand3d-bpy)
# ---------------------------------------------------------------------------
def _blender_build_prop_rig(
    in_glb: Path,
    out_dir: Path,
    *,
    item_id: str = "prop",
    archetype: str = "auto",
    animations: list[str] | None = None,
    export_fbx: bool = True,
    fps: float = 30.0,
) -> dict[str, Any]:
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Euler, Matrix, Quaternion, Vector

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    req_clips = [c.strip().lower() for c in (animations or ["articulate_demo", "idle"]) if c.strip()]
    if not req_clips:
        req_clips = ["articulate_demo", "idle"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))

    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    raw_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not raw_meshes:
        raise RuntimeError(f"No mesh objects found in {in_glb}")

    # Apply transforms & clear parent empties so every mesh is in clean world Z-up coordinates
    bpy.ops.object.select_all(action="DESELECT")
    for o in raw_meshes:
        mat = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mat
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    for o in raw_meshes:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Measure full bounds and ground strictly on Z = 0.0 (centered XY around 0)
    all_v = np.vstack([np.array([v.co[:] for v in m.data.vertices], dtype=np.float64) for m in raw_meshes])
    min_xyz = all_v.min(axis=0)
    max_xyz = all_v.max(axis=0)
    shift = Vector((0.5 * (min_xyz[0] + max_xyz[0]), 0.5 * (min_xyz[1] + max_xyz[1]), min_xyz[2]))
    for m in raw_meshes:
        for v in m.data.vertices:
            v.co -= shift
        m.data.update()

    all_v -= np.array([shift.x, shift.y, shift.z])
    min_xyz = all_v.min(axis=0)
    max_xyz = all_v.max(axis=0)
    ext = max_xyz - min_xyz
    height = float(max(ext[2], 1e-4))
    mesh_names_low = " ".join(m.name.lower() for m in raw_meshes)
    stem_low = (item_id + " " + in_glb.stem).lower()

    # Detect kinematic archetype
    detected_arch = archetype.lower().strip()
    if detected_arch == "auto":
        if "canopy" in mesh_names_low or "umbrella" in stem_low:
            detected_arch = "umbrella"
        elif any(k in stem_low for k in ("vespa", "scooter", "tuktuk", "bike", "motorcycle", "car")):
            detected_arch = "vehicle"
        elif any(k in stem_low for k in ("box", "chest", "trunk", "crate", "case")):
            detected_arch = "hinged_box"
        elif "keycap" in mesh_names_low or "keyboard" in stem_low:
            detected_arch = "keyboard"
        else:
            detected_arch = "generic_multipart"

    # Helper: join all meshes preserving materials & UVs, tagging each polygon with its source part name
    def _join_with_part_map(meshes: list[Any]) -> tuple[Any, list[str], dict[int, str]]:
        # Record polygon-to-original-mesh mapping via a custom face int layer before join
        part_names = [m.name for m in meshes]
        for idx, m in enumerate(meshes):
            bm = bmesh.new()
            bm.from_mesh(m.data)
            lay = bm.faces.layers.int.get("p3d_part_id") or bm.faces.layers.int.new("p3d_part_id")
            for f in bm.faces:
                f[lay] = idx
            bm.to_mesh(m.data)
            bm.free()

        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        joined.name = f"Pocket3D_{item_id}_Mesh"

        bm = bmesh.new()
        bm.from_mesh(joined.data)
        lay = bm.faces.layers.int.get("p3d_part_id")
        poly_part: dict[int, str] = {}
        for i, f in enumerate(bm.faces):
            pid = f[lay] if lay is not None else 0
            poly_part[i] = part_names[pid] if 0 <= pid < len(part_names) else part_names[0]
        bm.free()
        return joined, part_names, poly_part

    def _xy_pca(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = pts[:, :2].mean(axis=0)
        cov = np.cov((pts[:, :2] - c).T)
        vals, vecs = np.linalg.eigh(cov)
        u = vecs[:, int(np.argmax(vals))]
        u = u / max(float(np.linalg.norm(u)), 1e-8)
        v = np.array([-u[1], u[0]], dtype=np.float64)
        return c, u, v

    def _assign_rigid_groups_from_poly_labels(mesh_obj: Any, poly_bone: list[str], bone_names: list[str]) -> dict[str, Any]:
        """Split shared boundary vertices if needed so EVERY part vertex has strictly 1.0 rigid weight."""
        # First, cleanly separate vertices shared across different bone labels via bmesh edge split
        bm = bmesh.new()
        bm.from_mesh(mesh_obj.data)
        bm.faces.ensure_lookup_table()
        lay = bm.faces.layers.int.get("p3d_bone_id") or bm.faces.layers.int.new("p3d_bone_id")
        b2i = {b: i for i, b in enumerate(bone_names)}
        for i, f in enumerate(bm.faces):
            f[lay] = b2i.get(poly_bone[i], 0)
        seam_edges = [
            e
            for e in bm.edges
            if len(e.link_faces) >= 2 and len({f[lay] for f in e.link_faces}) > 1
        ]
        if seam_edges:
            bmesh.ops.split_edges(bm, edges=seam_edges)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        vert_bone_idx = [-1] * len(bm.verts)
        for f in bm.faces:
            bid = f[lay]
            for v in f.verts:
                vert_bone_idx[v.index] = bid
        bm.to_mesh(mesh_obj.data)
        bm.free()
        mesh_obj.data.update()

        mesh_obj.vertex_groups.clear()
        vgs = {b: mesh_obj.vertex_groups.new(name=b) for b in bone_names}
        counts = {b: 0 for b in bone_names}
        for vi, bid in enumerate(vert_bone_idx):
            bname = bone_names[bid] if 0 <= bid < len(bone_names) else bone_names[0]
            vgs[bname].add([vi], 1.0, "REPLACE")
            counts[bname] += 1
        return {"vertex_counts_per_bone": counts, "split_seam_edges": len(seam_edges)}

    # -----------------------------------------------------------------------
    # Build bones, rigid vertex assignments, and clip keyframe functions per archetype
    # -----------------------------------------------------------------------
    bone_defs: list[dict[str, Any]] = []  # [{name, parent, head, tail, joint_type, axis}]
    anim_specs: dict[str, Any] = {}  # custom animation parameters per archetype

    if detected_arch == "umbrella":
        joined_obj, part_names, poly_part = _join_with_part_map(raw_meshes)
        # Group sub-meshes into handle, shaft, canopy by name/height
        by_role: dict[str, list[str]] = {"handle": [], "shaft": [], "canopy": []}
        part_z_center: dict[str, float] = {}
        part_pts: dict[str, np.ndarray] = {}
        V_j = np.array([v.co[:] for v in joined_obj.data.vertices], dtype=np.float64)
        for p_name in part_names:
            idxs = list({vi for pi, p in enumerate(joined_obj.data.polygons) if poly_part[pi] == p_name for vi in p.vertices})
            pts = V_j[idxs] if idxs else V_j
            part_pts[p_name] = pts
            part_z_center[p_name] = float(pts[:, 2].mean())
            low = p_name.lower()
            if "handle" in low:
                by_role["handle"].append(p_name)
            elif "shaft" in low:
                by_role["shaft"].append(p_name)
            elif "canopy" in low:
                by_role["canopy"].append(p_name)

        # Fallback by vertical Z order if names were generic
        unassigned = [p for p in part_names if not any(p in lst for lst in by_role.values())]
        for p in sorted(unassigned, key=lambda n: part_z_center[n]):
            if not by_role["handle"]:
                by_role["handle"].append(p)
            elif not by_role["shaft"]:
                by_role["shaft"].append(p)
            else:
                by_role["canopy"].append(p)

        def _role_pts(role: str) -> np.ndarray:
            lst = [part_pts[p] for p in by_role[role] if p in part_pts]
            return np.vstack(lst) if lst else V_j

        h_pts, s_pts, c_pts = _role_pts("handle"), _role_pts("shaft"), _role_pts("canopy")
        axis_x = float(s_pts[:, 0].mean())
        axis_y = float(s_pts[:, 1].mean())
        z_handle_top = float(0.5 * (h_pts[:, 2].max() + s_pts[:, 2].min()))
        z_shaft_top = float(0.5 * (s_pts[:, 2].max() + c_pts[:, 2].min()))
        z_canopy_top = float(c_pts[:, 2].max())

        bone_defs = [
            {"name": "root", "parent": None, "head": [axis_x, axis_y, 0.0], "tail": [axis_x, axis_y, max(0.02, z_handle_top * 0.45)], "joint_type": "fixed", "axis": [0, 0, 1]},
            {"name": "handle", "parent": "root", "head": [axis_x, axis_y, 0.0], "tail": [axis_x, axis_y, z_handle_top], "joint_type": "revolute", "axis": [0, 0, 1]},
            {"name": "shaft", "parent": "handle", "head": [axis_x, axis_y, z_handle_top], "tail": [axis_x, axis_y, z_shaft_top], "joint_type": "prismatic", "axis": [0, 0, 1]},
            {"name": "canopy", "parent": "shaft", "head": [axis_x, axis_y, z_shaft_top], "tail": [axis_x, axis_y, z_canopy_top], "joint_type": "revolute", "axis": [0, 0, 1]},
        ]
        part_to_bone = {}
        for role in ("handle", "shaft", "canopy"):
            for pn in by_role[role]:
                part_to_bone[pn] = role
        poly_bone = [part_to_bone.get(poly_part[i], "canopy") for i in range(len(joined_obj.data.polygons))]
        skin_stats = _assign_rigid_groups_from_poly_labels(joined_obj, poly_bone, [b["name"] for b in bone_defs])
        anim_specs = {"mode": "umbrella", "height": height, "shaft_travel": round(min(0.035, height * 0.11), 4)}

    elif detected_arch == "vehicle":
        joined_obj, part_names, poly_part = _join_with_part_map(raw_meshes)
        V_j = np.array([v.co[:] for v in joined_obj.data.vertices], dtype=np.float64)
        c_xy, u_axis, v_axis = _xy_pca(V_j)

        # Orient +u toward higher front handlebar (top 15% of vertices)
        top_pts = V_j[V_j[:, 2] > min_xyz[2] + 0.80 * height]
        if len(top_pts) > 0 and float(((top_pts[:, :2] - c_xy) @ u_axis).mean()) < 0.0:
            u_axis = -u_axis
            v_axis = -v_axis

        u_all = (V_j[:, :2] - c_xy) @ u_axis
        v_all = (V_j[:, :2] - c_xy) @ v_axis
        z_all = V_j[:, 2]

        # Locate front & rear ground-contact tires strictly near Z=0 (avoids floorboard contamination!)
        ground_mask = z_all < 0.045 * height
        front_g = u_all[ground_mask & (u_all > 0.03 * (u_all.max() - u_all.min()))]
        rear_g = u_all[ground_mask & (u_all < -0.03 * (u_all.max() - u_all.min()))]
        u_front_seed = float(np.median(front_g)) if len(front_g) > 10 else float(u_all.max() * 0.70)
        u_rear_seed = float(np.median(rear_g)) if len(rear_g) > 10 else float(u_all.min() * 0.70)

        # Estimate exact wheel centers, radii, own wheel planes, and 360-deg angular completeness
        lower_mask = np.zeros(len(V_j), dtype=bool)
        for pi, p in enumerate(joined_obj.data.polygons):
            nm = poly_part[pi].lower()
            if "black" in nm or "lower" in nm or "wheel" in nm or "tire" in nm:
                for vi in p.vertices:
                    lower_mask[vi] = True

        u_span = float(u_all.max() - u_all.min())

        def _wheel_geom(u_seed: float, is_front: bool) -> dict[str, Any]:
            # Restrict strictly to the wheel's own longitudinal half and wheel-arch height
            side_cond = (u_all > 0.18 * u_span) if is_front else (u_all < -0.18 * u_span)
            m = lower_mask & side_cond & (np.abs(u_all - u_seed) < 0.22 * u_span) & (z_all < 0.37 * height)
            if m.sum() < 20:
                m = side_cond & (np.abs(u_all - u_seed) < 0.20 * u_span) & (z_all < 0.34 * height)
            uc = float(0.5 * (np.percentile(u_all[m], 2) + np.percentile(u_all[m], 98)))
            vc = float(np.median(v_all[m]))
            r_u = float(0.5 * (np.percentile(u_all[m], 98) - np.percentile(u_all[m], 2)))
            r_z = float(0.5 * np.percentile(z_all[m], 98))
            # True wheel radius comes from fore-to-aft chord (top may be occluded by fender/cowling!)
            r = max(0.02, min(r_u, height * 0.20))
            zc = max(r_z, r * 0.94)
            # Fit wheel's own XY longitudinal axis (handles slightly steered front wheel cleanly!)
            wxy = V_j[m][:, :2] - V_j[m][:, :2].mean(axis=0)
            wv, wvec = np.linalg.eigh(np.cov(wxy.T))
            w_long = wvec[:, int(np.argmax(wv))]
            if float(w_long @ u_axis) < 0.0:
                w_long = -w_long
            w_axle = np.array([-w_long[1], w_long[0]], dtype=np.float64)
            # Measure 360-deg angular completeness of tire ring around (uc, zc)
            d_ring = np.hypot(u_all[m] - uc, z_all[m] - zc)
            ring = (d_ring > 0.50 * r) & (d_ring < 1.18 * r)
            if ring.sum() > 20:
                ang = np.degrees(np.arctan2(z_all[m][ring] - zc, u_all[m][ring] - uc))
                bins, _ = np.histogram(ang, bins=12, range=(-180.0, 180.0))
                cov_pct = float(100.0 * (bins > 10).mean())
            else:
                cov_pct = 100.0
            return {
                "uc": uc,
                "vc": vc,
                "zc": zc,
                "r": r,
                "r_z": r_z,
                "w_long": w_long,
                "w_axle": w_axle,
                "angular_coverage_pct": round(cov_pct, 1),
                "full_360": cov_pct >= 95.0,
            }

        wf = _wheel_geom(u_front_seed, True)
        wr = _wheel_geom(u_rear_seed, False)
        uf, vf, zf, rf = wf["uc"], wf["vc"], wf["zc"], wf["r"]
        ur, vr, zr, rr = wr["uc"], wr["vc"], wr["zc"], wr["r"]

        # Steering neck cut height (narrow handlebar/headlight stem in front upper region)
        front_upper_mask = u_all > 0.02 * u_span
        z_steer_cut = 0.79 * height
        u_steer_pts = u_all[front_upper_mask & (z_all > z_steer_cut)]
        v_steer_pts = v_all[front_upper_mask & (z_all > z_steer_cut)]
        u_steer = float(np.median(u_steer_pts)) if len(u_steer_pts) > 5 else float(uf * 0.60)
        v_steer = float(np.median(v_steer_pts)) if len(v_steer_pts) > 5 else 0.0

        def _uvz_to_xyz(u_val: float, v_val: float, z_val: float) -> list[float]:
            xy = c_xy + u_val * u_axis + v_val * v_axis
            return [round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(z_val), 5)]

        # Wheel bones align strictly along each wheel's OWN transverse axle `w_axle`!
        axle_len = max(0.04, height * 0.16)
        fw_c_xy = c_xy + uf * u_axis + vf * v_axis
        fw_head = [round(float(fw_c_xy[0] - 0.5 * axle_len * wf["w_axle"][0]), 5), round(float(fw_c_xy[1] - 0.5 * axle_len * wf["w_axle"][1]), 5), round(float(zf), 5)]
        fw_tail = [round(float(fw_c_xy[0] + 0.5 * axle_len * wf["w_axle"][0]), 5), round(float(fw_c_xy[1] + 0.5 * axle_len * wf["w_axle"][1]), 5), round(float(zf), 5)]
        rw_c_xy = c_xy + ur * u_axis + vr * v_axis
        rw_head = [round(float(rw_c_xy[0] - 0.5 * axle_len * wr["w_axle"][0]), 5), round(float(rw_c_xy[1] - 0.5 * axle_len * wr["w_axle"][1]), 5), round(float(zr), 5)]
        rw_tail = [round(float(rw_c_xy[0] + 0.5 * axle_len * wr["w_axle"][0]), 5), round(float(rw_c_xy[1] + 0.5 * axle_len * wr["w_axle"][1]), 5), round(float(zr), 5)]
        steer_head = _uvz_to_xyz(u_steer, v_steer, z_steer_cut)
        steer_tail = _uvz_to_xyz(u_steer - 0.015 * height, v_steer, min(height, z_steer_cut + 0.18 * height))
        chassis_head = _uvz_to_xyz(0.0, 0.0, max(rf, rr))
        chassis_tail = _uvz_to_xyz(0.0, 0.0, 0.65 * height)

        bone_defs = [
            {"name": "root", "parent": None, "head": _uvz_to_xyz(0.0, 0.0, 0.0), "tail": _uvz_to_xyz(0.0, 0.0, 0.06 * height), "joint_type": "fixed", "axis": [0, 0, 1]},
            {"name": "chassis", "parent": "root", "head": chassis_head, "tail": chassis_tail, "joint_type": "prismatic", "axis": [0, 0, 1]},
            {"name": "wheel_front", "parent": "chassis", "head": fw_head, "tail": fw_tail, "joint_type": "revolute", "axis": [round(float(wf["w_axle"][0]), 4), round(float(wf["w_axle"][1]), 4), 0.0]},
            {"name": "wheel_rear", "parent": "chassis", "head": rw_head, "tail": rw_tail, "joint_type": "revolute", "axis": [round(float(wr["w_axle"][0]), 4), round(float(wr["w_axle"][1]), 4), 0.0]},
            {"name": "steering_handlebar", "parent": "chassis", "head": steer_head, "tail": steer_tail, "joint_type": "revolute", "axis": [0, 0, 1]},
        ]

        # Clean polygon-level partition into wheels, steering_handlebar, and chassis (preserves 100% PBR/UV!)
        poly_bone = []
        for pi, p in enumerate(joined_obj.data.polygons):
            nm = poly_part[pi].lower()
            cen = p.center
            pc_xy = np.array([cen.x, cen.y], dtype=np.float64) - c_xy
            pu = float(pc_xy @ u_axis)
            pv = float(pc_xy @ v_axis)
            pz = float(cen.z)
            is_tire_mat = any(k in nm for k in ("black", "lower", "wheel", "tire"))

            # Measure radial distance in each wheel's OWN plane!
            df_l = float((np.array([cen.x, cen.y]) - fw_c_xy) @ wf["w_long"])
            df_t = float((np.array([cen.x, cen.y]) - fw_c_xy) @ wf["w_axle"])
            df = math.hypot(df_l, pz - zf)
            dr_l = float((np.array([cen.x, cen.y]) - rw_c_xy) @ wr["w_long"])
            dr_t = float((np.array([cen.x, cen.y]) - rw_c_xy) @ wr["w_axle"])
            dr = math.hypot(dr_l, pz - zr)

            # Front wheel: full circular tire + inner painted rim (excludes outer mint fender & side fork!)
            if (is_tire_mat and df <= rf * 1.10 and abs(df_t) <= 0.032 and pz <= zf + rf * 1.02) or (
                df <= rf * 0.68 and abs(df_t) <= 0.022 and pz <= zf + rf * 0.72
            ):
                poly_bone.append("wheel_front")
            elif (is_tire_mat and dr <= rr * 1.10 and abs(dr_t) <= 0.034 and pz <= zr + rr * 0.85) or (
                dr <= rr * 0.64 and abs(dr_t) <= 0.024 and pz <= zr + rr * 0.65
            ):
                poly_bone.append("wheel_rear")
            elif pz >= z_steer_cut and pu >= 0.01:
                poly_bone.append("steering_handlebar")
            else:
                poly_bone.append("chassis")

        skin_stats = _assign_rigid_groups_from_poly_labels(joined_obj, poly_bone, [b["name"] for b in bone_defs])
        # Detect fused single-shell wheels (e.g. single-view Hunyuan3D meshes where tire is fused to fork/cowling):
        # slicing a fused shell creates hundreds of open seam edges; spinning it 180 deg exposes hollow interior cuts!
        fused_wheel_shell = skin_stats.get("split_seam_edges", 0) > 120
        anim_specs = {
            "mode": "vehicle",
            "height": height,
            "u_axis": u_axis.tolist(),
            "v_axis": v_axis.tolist(),
            "wheel_front_radius": round(rf, 4),
            "wheel_rear_radius": round(rr, 4),
            "wheel_front_full_360": wf["full_360"] and not fused_wheel_shell,
            "wheel_rear_full_360": wr["full_360"] and not fused_wheel_shell,
            "fused_wheel_shell": fused_wheel_shell,
            "wheel_front_coverage_pct": wf["angular_coverage_pct"],
            "wheel_rear_coverage_pct": wr["angular_coverage_pct"],
        }

    elif detected_arch == "hinged_box":
        joined_obj, part_names, poly_part = _join_with_part_map(raw_meshes)
        V_j = np.array([v.co[:] for v in joined_obj.data.vertices], dtype=np.float64)
        c_xy, u_axis, v_axis = _xy_pca(V_j)

        # Find front clasp sub-mesh (smaller secondary part) to identify exact FRONT vs REAR HINGE edge!
        clasp_pts = None
        for p_name in part_names:
            if "front" in p_name.lower() or "brown" in p_name.lower() or "latch" in p_name.lower() or "clasp" in p_name.lower():
                idxs = list({vi for pi, p in enumerate(joined_obj.data.polygons) if poly_part[pi] == p_name for vi in p.vertices})
                if idxs and len(idxs) < len(V_j) * 0.25:
                    clasp_pts = V_j[idxs]
                    break
        if clasp_pts is not None and len(clasp_pts) > 3:
            clasp_v = float(((clasp_pts[:, :2] - c_xy) @ v_axis).mean())
            if clasp_v < 0.0:
                v_axis = -v_axis
                u_axis = -u_axis
            z_seam = float(np.clip(np.percentile(clasp_pts[:, 2], 70), 0.72 * height, 0.88 * height))
        else:
            z_seam = 0.80 * height

        u_all = (V_j[:, :2] - c_xy) @ u_axis
        v_all = (V_j[:, :2] - c_xy) @ v_axis
        v_rear = float(np.percentile(v_all, 2))
        u_min_b = float(np.percentile(u_all, 15))
        u_max_b = float(np.percentile(u_all, 85))

        # Clean horizontal plane bisection at z = z_seam so the lid opens with a razor-straight edge!
        bm = bmesh.new()
        bm.from_mesh(joined_obj.data)
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=Vector((0.0, 0.0, z_seam)),
            plane_no=Vector((0.0, 0.0, 1.0)),
            clear_inner=False,
            clear_outer=False,
        )
        bm.to_mesh(joined_obj.data)
        bm.free()
        joined_obj.data.update()

        def _uvz_to_xyz(u_val: float, v_val: float, z_val: float) -> list[float]:
            xy = c_xy + u_val * u_axis + v_val * v_axis
            return [round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(z_val), 5)]

        # Lid bone lies strictly along the REAR HINGE LINE (u_axis) so local Y rotation opens the lid cleanly!
        hinge_head = _uvz_to_xyz(u_min_b, v_rear, z_seam)
        hinge_tail = _uvz_to_xyz(u_max_b, v_rear, z_seam)
        bone_defs = [
            {"name": "root", "parent": None, "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, 0.25 * height], "joint_type": "fixed", "axis": [0, 0, 1]},
            {"name": "base", "parent": "root", "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, z_seam], "joint_type": "fixed", "axis": [0, 0, 1]},
            {"name": "lid", "parent": "base", "head": hinge_head, "tail": hinge_tail, "joint_type": "revolute", "axis": [float(u_axis[0]), float(u_axis[1]), 0.0]},
        ]
        poly_bone = ["lid" if p.center.z >= z_seam - 1e-5 else "base" for p in joined_obj.data.polygons]
        skin_stats = _assign_rigid_groups_from_poly_labels(joined_obj, poly_bone, [b["name"] for b in bone_defs])
        anim_specs = {"mode": "hinged_box", "height": height, "z_seam": round(z_seam, 4), "hinge_axis": [float(u_axis[0]), float(u_axis[1]), 0.0]}

    else:
        # Generic SAM 2.1 Multi-Mesh MST Contact-Pivot Auto-Rigger (also handles keyboard cleanly!)
        joined_obj, part_names, poly_part = _join_with_part_map(raw_meshes)
        V_j = np.array([v.co[:] for v in joined_obj.data.vertices], dtype=np.float64)
        part_pts: dict[str, np.ndarray] = {}
        for pn in part_names:
            idxs = list({vi for pi, p in enumerate(joined_obj.data.polygons) if poly_part[pi] == pn for vi in p.vertices})
            part_pts[pn] = V_j[idxs] if idxs else V_j[:1]

        # Base part: lowest-and-largest sub-mesh
        base_part = max(part_names, key=lambda n: len(part_pts[n]) / max(0.05, float(part_pts[n][:, 2].mean()) + 0.1))
        base_c = part_pts[base_part].mean(axis=0)
        bone_defs = [
            {"name": "root", "parent": None, "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, max(0.02, 0.25 * height)], "joint_type": "fixed", "axis": [0, 0, 1]},
            {"name": "base", "parent": "root", "head": [float(base_c[0]), float(base_c[1]), float(part_pts[base_part][:, 2].min())], "tail": [float(base_c[0]), float(base_c[1]), max(float(part_pts[base_part][:, 2].max()), float(part_pts[base_part][:, 2].min()) + 0.02)], "joint_type": "fixed", "axis": [0, 0, 1]},
        ]
        part_to_bone = {base_part: "base"}
        attached = [base_part]
        remaining = [p for p in part_names if p != base_part]

        def _nearest_contact(pts_a: np.ndarray, pts_b: np.ndarray) -> tuple[float, np.ndarray]:
            # Subsample to <= 300 pts for O(ms) exact nearest-surface contact pivot
            sa = pts_a[np.linspace(0, len(pts_a) - 1, min(300, len(pts_a))).astype(int)]
            sb = pts_b[np.linspace(0, len(pts_b) - 1, min(300, len(pts_b))).astype(int)]
            d2 = ((sa[:, None, :] - sb[None, :, :]) ** 2).sum(axis=2)
            flat = int(np.argmin(d2))
            ia, ib = divmod(flat, len(sb))
            return math.sqrt(float(d2[ia, ib])), 0.5 * (sa[ia] + sb[ib])

        while remaining:
            best_pair = None
            best_dist = float("inf")
            best_pt = np.zeros(3)
            for cand in remaining:
                for par in attached:
                    d, pt = _nearest_contact(part_pts[cand], part_pts[par])
                    if d < best_dist:
                        best_dist = d
                        best_pair = (cand, par)
                        best_pt = pt
            cand, par = best_pair
            bname = f"part_{len(bone_defs) - 1}_{cand[:18]}".replace(" ", "_")
            cen = part_pts[cand].mean(axis=0)
            tail = cen if float(np.linalg.norm(cen - best_pt)) > 0.01 else best_pt + np.array([0.0, 0.0, max(0.02, 0.2 * height)])
            is_keycap = "keycap" in cand.lower()
            bone_defs.append(
                {
                    "name": bname,
                    "parent": part_to_bone[par],
                    "head": [round(float(x), 5) for x in best_pt],
                    "tail": [round(float(x), 5) for x in tail],
                    "joint_type": "prismatic" if is_keycap else "revolute",
                    "axis": [0, 0, 1],
                }
            )
            part_to_bone[cand] = bname
            attached.append(cand)
            remaining.remove(cand)

        poly_bone = [part_to_bone.get(poly_part[i], "base") for i in range(len(joined_obj.data.polygons))]
        skin_stats = _assign_rigid_groups_from_poly_labels(joined_obj, poly_bone, [b["name"] for b in bone_defs])
        anim_specs = {"mode": detected_arch, "height": height}

    # -----------------------------------------------------------------------
    # Create Blender Armature + Parent with Armature Modifier (preserve clean rigid weights!)
    # -----------------------------------------------------------------------
    arm_data = bpy.data.armatures.new(f"{item_id}_Armature")
    arm_obj = bpy.data.objects.new(f"{item_id}_Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    ebones: dict[str, Any] = {}
    for bd in bone_defs:
        eb = arm_data.edit_bones.new(bd["name"])
        h = Vector(bd["head"])
        t = Vector(bd["tail"])
        if (t - h).length < 1e-4:
            t = h + Vector((0.0, 0.0, 0.02))
        eb.head = h
        eb.tail = t
        if bd["parent"] and bd["parent"] in ebones:
            eb.parent = ebones[bd["parent"]]
            eb.use_connect = False
        ebones[bd["name"]] = eb
    bpy.ops.object.mode_set(mode="OBJECT")

    joined_obj.parent = arm_obj
    mod = joined_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True

    # Verify skinning weights: 0 NaN, 0 unweighted, sum == 1.0
    nan_weights = 0
    unweighted = 0
    max_sum_err = 0.0
    for v in joined_obj.data.vertices:
        wsum = 0.0
        for g in v.groups:
            if not math.isfinite(g.weight):
                nan_weights += 1
            else:
                wsum += g.weight
        if wsum < 1e-5:
            unweighted += 1
        max_sum_err = max(max_sum_err, abs(wsum - 1.0))

    # -----------------------------------------------------------------------
    # Bake Multi-Clip Animations into Actions & NLA Tracks (so glTF exports ALL clips!)
    # -----------------------------------------------------------------------
    arm_obj.animation_data_create()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    def _reset_pose() -> None:
        for pb in arm_obj.pose.bones:
            pb.location = Vector((0.0, 0.0, 0.0))
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.scale = Vector((1.0, 1.0, 1.0))

    def _set_world_delta_rot(pb_name: str, world_rot_mat: Matrix) -> None:
        """Apply a world-space delta rotation around the bone's head cleanly regardless of roll."""
        pb = arm_obj.pose.bones[pb_name]
        # Rest bone orientation in armature space (3x3)
        R_rest = pb.bone.matrix_local.to_3x3()
        R_local = R_rest.inverted() @ world_rot_mat.to_3x3() @ R_rest
        pb.rotation_quaternion = R_local.to_quaternion()

    def _set_world_delta_loc(pb_name: str, world_delta: Vector) -> None:
        pb = arm_obj.pose.bones[pb_name]
        R_rest = pb.bone.matrix_local.to_3x3()
        pb.location = R_rest.inverted() @ world_delta

    def _keyframe_all(frame: int) -> None:
        for pb in arm_obj.pose.bones:
            pb.keyframe_insert(data_path="location", frame=frame)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            pb.keyframe_insert(data_path="scale", frame=frame)

    clips_meta: list[dict[str, Any]] = []
    for clip_name in req_clips:
        action = bpy.data.actions.new(name=clip_name)
        arm_obj.animation_data.action = action
        n_frames = 36 if clip_name != "idle" else 32

        for fi in range(n_frames + 1):
            p = fi / float(n_frames)
            a = p * math.tau
            _reset_pose()

            if anim_specs["mode"] == "umbrella":
                if clip_name == "idle":
                    sway = math.radians(6.5) * math.sin(a)
                    _set_world_delta_rot("handle", Matrix.Rotation(sway, 3, "X"))
                    _set_world_delta_rot("canopy", Matrix.Rotation(a, 3, "Z"))
                else:
                    # Zero-gap telescoping shaft: shaft stays seated at handle contact & extends axially!
                    open_env = 0.5 - 0.5 * math.cos(a)  # 0 -> 1 -> 0
                    shaft_pb = arm_obj.pose.bones["shaft"]
                    shaft_len = max(1e-4, (shaft_pb.bone.tail_local - shaft_pb.bone.head_local).length)
                    ext_ratio = 0.22 * open_env
                    shaft_pb.scale = Vector((1.0, 1.0 + ext_ratio, 1.0))
                    # Tilt handle slightly like a user twirling an umbrella
                    tilt = math.radians(10.0) * math.sin(a)
                    _set_world_delta_rot("handle", Matrix.Rotation(tilt, 3, "Y"))
                    # Canopy rides atop the extended shaft tip (cancels shaft scale so canopy opens cleanly!)
                    _set_world_delta_loc("canopy", Vector((0.0, 0.0, shaft_len * ext_ratio)))
                    _set_world_delta_rot("canopy", Matrix.Rotation(a, 3, "Z"))
                    sc_xy = 0.86 + 0.16 * open_env
                    sc_z = (1.08 - 0.08 * open_env) / (1.0 + ext_ratio)
                    arm_obj.pose.bones["canopy"].scale = Vector((sc_xy, sc_z, sc_xy))

            elif anim_specs["mode"] == "vehicle":
                if clip_name == "idle":
                    bob = 0.004 * height * math.sin(2.0 * a)
                    _set_world_delta_loc("chassis", Vector((0.0, 0.0, bob)))
                    steer = math.radians(12.0) * math.sin(a)
                    _set_world_delta_rot("steering_handlebar", Matrix.Rotation(steer, 3, "Z"))
                else:
                    # Driving showcase:
                    # - Separated multi-part wheels (`fused_wheel_shell=False`): full 360-deg spin
                    # - Fused single-shell scooter fenders (`fused_wheel_shell=True`): tear-free handlebar
                    #   steering (±28 deg) + synchronized cornering bank/lean (±7 deg around longitudinal axis)
                    #   + suspension bob so ZERO hollow cut seams tear open!
                    bob = 0.005 * height * (0.5 - 0.5 * math.cos(2.0 * a))
                    _set_world_delta_loc("chassis", Vector((0.0, 0.0, bob)))
                    steer = math.radians(28.0) * math.sin(a)
                    _set_world_delta_rot("steering_handlebar", Matrix.Rotation(steer, 3, "Z"))
                    if anim_specs.get("fused_wheel_shell", False):
                        u_vec = Vector((anim_specs["u_axis"][0], anim_specs["u_axis"][1], 0.0)).normalized()
                        lean_ang = math.radians(7.0) * math.sin(a)
                        _set_world_delta_rot("chassis", Matrix.Rotation(lean_ang, 3, u_vec))
                    else:
                        f_ang = -a if anim_specs.get("wheel_front_full_360", True) else math.radians(22.0) * math.sin(a)
                        r_ang = -a if anim_specs.get("wheel_rear_full_360", False) else math.radians(22.0) * math.sin(a)
                        arm_obj.pose.bones["wheel_front"].rotation_quaternion = Quaternion((0.0, 1.0, 0.0), f_ang)
                        arm_obj.pose.bones["wheel_rear"].rotation_quaternion = Quaternion((0.0, 1.0, 0.0), r_ang)

            elif anim_specs["mode"] == "hinged_box":
                if clip_name == "idle":
                    open_ang = math.radians(16.0) * (0.5 - 0.5 * math.cos(a))
                else:
                    # Smooth 0 -> 62 deg -> 0 lid opening strictly UPWARD around the rear hinge edge!
                    open_ang = math.radians(62.0) * (0.5 - 0.5 * math.cos(a))
                pb_lid = arm_obj.pose.bones["lid"]
                hinge_head_v = pb_lid.bone.head_local
                hinge_dir = (pb_lid.bone.tail_local - hinge_head_v).normalized()
                # Vector from rear hinge toward box front-top center (0, 0, z_seam)
                to_front = Vector((0.0, 0.0, anim_specs["z_seam"])) - hinge_head_v
                # Test +1 rad rotation around hinge_dir: cross(hinge_dir, to_front).z > 0 means +angle lifts lid UP (+Z)
                lift_sign = 1.0 if hinge_dir.cross(to_front).z > 0.0 else -1.0
                # Blender bone local +Y axis is aligned along hinge_dir (head -> tail)
                pb_lid.rotation_quaternion = Quaternion((0.0, 1.0, 0.0), lift_sign * open_ang)

            else:
                # Generic / keyboard multi-part animation
                env = 0.5 - 0.5 * math.cos(a)
                for idx, bd in enumerate(bone_defs):
                    if bd["name"] in ("root", "base"):
                        continue
                    if bd["joint_type"] == "prismatic":
                        dz = (0.005 if clip_name == "idle" else 0.012) * height * math.sin(a + idx)
                        _set_world_delta_loc(bd["name"], Vector((0.0, 0.0, dz)))
                    else:
                        ang = math.radians(12.0 if clip_name == "idle" else 28.0) * env * (1 if idx % 2 == 0 else -1)
                        _set_world_delta_rot(bd["name"], Matrix.Rotation(ang, 3, "Z"))

            _keyframe_all(fi)

        # Push action onto NLA track so glTF exporter writes ALL clips cleanly
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = clip_name
        strip = track.strips.new(clip_name, 0, action)
        strip.name = clip_name
        clips_meta.append(
            {
                "name": clip_name,
                "duration_sec": round(n_frames / fps, 4),
                "fps": fps,
                "frame_count": n_frames,
                "loop": True,
                "source": f"auto_rig_prop:{detected_arch}",
            }
        )

    # Set active action to first clip and reset scene range
    arm_obj.animation_data.action = bpy.data.actions[req_clips[0]]
    scene.frame_start = 0
    scene.frame_end = clips_meta[0]["frame_count"]
    scene.frame_set(0)

    # Pack images so GLB & FBX embed all PBR textures cleanly
    for img in bpy.data.images:
        if img.size[0] > 0 and img.size[1] > 0 and not img.packed_file:
            try:
                img.pack()
            except Exception:
                pass

    out_glb = out_dir / f"{item_id}_rigged.glb"
    out_fbx = out_dir / f"{item_id}_rigged.fbx"
    out_manifest = out_dir / f"{item_id}_rig_manifest.json"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    joined_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_bake_animation=True,
        export_frame_step=1,
        export_optimize_animation_size=False,
    )

    fbx_ok = False
    if export_fbx:
        try:
            bpy.ops.export_scene.fbx(
                filepath=str(out_fbx),
                use_selection=True,
                object_types={"ARMATURE", "MESH"},
                bake_anim=True,
                bake_anim_use_all_actions=True,
                bake_anim_use_nla_strips=True,
                add_leaf_bones=False,
                path_mode="COPY",
                embed_textures=True,
                mesh_smooth_type="FACE",
            )
            fbx_ok = out_fbx.is_file() and out_fbx.stat().st_size > 1024
        except Exception:
            fbx_ok = False

    glb_qa = inspect_glb_rig_qa(out_glb)
    qa_metrics = {
        "archetype": detected_arch,
        "mesh_vertices": len(joined_obj.data.vertices),
        "mesh_faces": len(joined_obj.data.polygons),
        "bone_count": len(bone_defs),
        "rigid_binding": True,
        "nan_weights": nan_weights,
        "unweighted_vertices": unweighted,
        "max_weight_sum_err": round(max_sum_err, 6),
        "skin_stats": skin_stats,
        "glb_qa": glb_qa,
        "fbx_exported": fbx_ok,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    joints_out = [
        {
            "name": b["name"],
            "parent": b["parent"],
            "head": [round(float(x), 5) for x in b["head"]],
            "tail": [round(float(x), 5) for x in b["tail"]],
            "roll": 0.0,
            "extra": {"joint_type": b["joint_type"], "axis": b["axis"]},
        }
        for b in bone_defs
    ]

    artifact_dict = {
        "input_glb": str(in_glb),
        "rigged_glb": str(out_glb) if out_glb.is_file() else None,
        "rigged_fbx": str(out_fbx) if fbx_ok else None,
        "skeleton_type": "prop",
        "joints": joints_out,
        "animations": clips_meta,
        "provider_id": "local_prop_articulator",
        "qa_metrics": qa_metrics,
        "preview_render_path": None,
        "status": "ok" if (out_glb.is_file() and glb_qa.get("has_skins") and glb_qa.get("has_animations")) else "failed",
        "error": None if (glb_qa.get("has_skins") and glb_qa.get("has_animations")) else "Exported GLB missing skins or animations",
        "extra": {"manifest_path": str(out_manifest), "archetype": detected_arch},
    }
    out_manifest.write_text(json.dumps(artifact_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact_dict


# ---------------------------------------------------------------------------
# Reusable Blender Cycles AgX Multi-Frame Motion Strip + Bone Overlay Renderer
# ---------------------------------------------------------------------------
def render_motion_strip_cycles(
    rigged_glb: Path | str,
    out_strip_png: Path | str,
    *,
    clip_name: str | None = None,
    out_bones_png: Path | str | None = None,
    frame_fractions: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    samples: int = 16,
    tile_res: int = 384,
    camera_dir: tuple[float, float, float] = (0.68, -0.78, 0.36),
    title_prefix: str = "",
) -> dict[str, Any]:
    """Re-import an EXPORTED rigged `.glb` and render real Blender Cycles AgX multi-frame strips!

    Also optionally renders a 3D Bone-Overlay strip (translucent mesh + glowing bone sticks/joints
    evaluated at each pose frame in Cycles) to visually verify zero detachment or explosion.
    """
    import bpy
    from mathutils import Vector
    from PIL import Image, ImageDraw

    glb_p = Path(rigged_glb)
    out_p = Path(out_strip_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(8, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.render.resolution_x = tile_res
    scene.render.resolution_y = tile_res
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
    scene.view_settings.exposure = -0.35

    # Studio world
    world = bpy.data.worlds.new("RigStudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    mix_n = nt.nodes.new("ShaderNodeMixShader")
    lp_n = nt.nodes.new("ShaderNodeLightPath")
    bg_l = nt.nodes.new("ShaderNodeBackground")
    bg_l.inputs[0].default_value = (0.86, 0.89, 0.94, 1.0)
    bg_l.inputs[1].default_value = 0.30
    bg_c = nt.nodes.new("ShaderNodeBackground")
    bg_c.inputs[0].default_value = (0.91, 0.92, 0.95, 1.0)
    bg_c.inputs[1].default_value = 1.0
    nt.links.new(lp_n.outputs["Is Camera Ray"], mix_n.inputs["Fac"])
    nt.links.new(bg_l.outputs["Background"], mix_n.inputs[1])
    nt.links.new(bg_c.outputs["Background"], mix_n.inputs[2])
    nt.links.new(mix_n.outputs["Shader"], out_n.inputs["Surface"])

    # Import the EXPORTED rigged GLB directly (honest end-to-end verification!)
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    armatures = [o for o in scene.objects if o.type == "ARMATURE" and o.visible_get()]
    # Exclude Blender glTF importer's hidden custom-bone-shape `Icosphere` in `glTF_not_exported`!
    meshes = [
        o
        for o in scene.objects
        if o.type == "MESH"
        and o.visible_get()
        and not o.hide_render
        and not any("gltf_not_exported" in c.name.lower() for c in o.users_collection)
    ]
    if not meshes:
        raise RuntimeError(f"No visible meshes imported from {glb_p}")

    # Activate requested animation clip cleanly (compatible with Blender 5.2 Slotted Actions & NLA!)
    active_action = None
    f_start, f_end = 0, 30
    if armatures:
        arm = armatures[0]
        if arm.animation_data:
            if clip_name:
                for act in bpy.data.actions:
                    if act.name == clip_name or act.name.startswith(clip_name):
                        active_action = act
                        break
            if active_action is None and bpy.data.actions:
                active_action = bpy.data.actions[0]
            if active_action is not None:
                # Prefer NLA soloing if matching NLA track exists, else bind action + Blender 5.2 slot
                matched_track = None
                for tr in arm.animation_data.nla_tracks:
                    if any(s.action == active_action for s in tr.strips) or tr.name == active_action.name:
                        matched_track = tr
                if matched_track is not None:
                    arm.animation_data.action = None
                    for tr in arm.animation_data.nla_tracks:
                        tr.mute = (tr != matched_track)
                else:
                    for tr in arm.animation_data.nla_tracks:
                        tr.mute = True
                    arm.animation_data.action = active_action
                    if hasattr(active_action, "slots") and len(active_action.slots) > 0:
                        try:
                            arm.animation_data.action_slot = active_action.slots[0]
                        except Exception:
                            pass
                if hasattr(active_action, "frame_range"):
                    f_start = int(round(active_action.frame_range[0]))
                    f_end = max(f_start + 1, int(round(active_action.frame_range[1])))

    # Compute rest-pose bounds across frame_start
    scene.frame_set(f_start)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in meshes:
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        for v in me.vertices:
            wc = eo.matrix_world @ v.co
            mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)
        eo.to_mesh_clear()

    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 1e-3)

    # Shadow-catcher floor right at Z = mins.z
    bpy.ops.mesh.primitive_plane_add(size=radius * 12.0, location=(center.x, center.y, mins.z - radius * 0.003))
    floor_obj = bpy.context.active_object
    floor_obj.name = "_RigStudioFloor"
    floor_obj.is_shadow_catcher = True

    def _point_at(obj, target: Vector) -> None:
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()

    # 3-Point Softbox Lights
    r2 = max(radius * radius, 0.002)
    for lname, offset, col, energy, sz in [
        ("KeySoftbox", Vector((2.2, -2.0, 2.4)), (1.0, 0.98, 0.95), 540.0 * r2, radius * 1.4),
        ("FillSoftbox", Vector((-2.5, -1.6, 1.4)), (0.86, 0.92, 1.0), 210.0 * r2, radius * 2.0),
        ("RimBacklight", Vector((0.3, 2.6, 2.0)), (1.0, 0.96, 0.90), 380.0 * r2, radius * 1.3),
    ]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.color = col
        ld.energy = energy
        ld.size = sz
        lo = bpy.data.objects.new(lname, ld)
        lo.location = center + offset * radius
        _point_at(lo, center)
        bpy.context.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("RigCam")
    cam_d.lens = 55.0
    cam_d.clip_start = max(1e-4, radius * 0.01)
    cam_d.clip_end = max(50.0, radius * 40.0)
    cam_o = bpy.data.objects.new("RigCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_dir_v = Vector(camera_dir).normalized()
    cam_o.location = center + cam_dir_v * (radius * 3.45)
    _point_at(cam_o, center)

    frames = [int(round(f_start + frac * (f_end - f_start))) for frac in frame_fractions]

    def _annotate_tile(im: Image.Image, text: str) -> Image.Image:
        out = im.copy()
        draw = ImageDraw.Draw(out)
        w, h = out.size
        draw.rectangle([0, h - 26, w, h], fill=(18, 22, 30))
        draw.text((10, h - 20), text, fill=(240, 244, 250))
        return out

    def _stitch_horizontal(tiles: list[Image.Image], header: str) -> Image.Image:
        w, h = tiles[0].size
        pad = 6
        hdr_h = 30 if header else 0
        canvas = Image.new("RGB", (w * len(tiles) + pad * (len(tiles) + 1), h + hdr_h + pad * 2), (24, 28, 36))
        if header:
            d = ImageDraw.Draw(canvas)
            d.text((12, 8), header, fill=(235, 240, 248))
        for idx, tile in enumerate(tiles):
            canvas.paste(tile, (pad + idx * (w + pad), hdr_h + pad))
        return canvas

    def _measure_eval_min_z() -> float:
        dg = bpy.context.evaluated_depsgraph_get()
        mz = 1e9
        for o in meshes:
            eo = o.evaluated_get(dg)
            me = eo.to_mesh()
            for v in me.vertices:
                wc = eo.matrix_world @ v.co
                if wc.z < mz:
                    mz = wc.z
            eo.to_mesh_clear()
        return round(float(mz), 5)

    beauty_tiles: list[Image.Image] = []
    frame_min_zs: dict[int, float] = {}
    with tempfile.TemporaryDirectory() as td:
        for frac, fr in zip(frame_fractions, frames):
            scene.frame_set(fr)
            frame_min_zs[fr] = _measure_eval_min_z()
            tp = Path(td) / f"f_{fr}.png"
            scene.render.filepath = str(tp)
            bpy.ops.render.render(write_still=True)
            im = Image.open(tp).convert("RGB")
            lbl = f"t={int(round(frac * 100))}%  (frame {fr})  minZ={frame_min_zs[fr]:+.3f}m"
            beauty_tiles.append(_annotate_tile(im, lbl))

    clip_label = active_action.name if active_action else (clip_name or "rest")
    hdr = f"{title_prefix} | Clip: {clip_label} | Cycles AgX ({samples} spp)".strip(" |")
    _stitch_horizontal(beauty_tiles, hdr).save(out_p)

    # Optional 3D Bone-Overlay X-Ray Diagnostic Strip (semi-transparent mesh + vivid bone geometry in Cycles!)
    bones_out_str = None
    if out_bones_png and armatures:
        arm = armatures[0]
        # Replace mesh materials with translucent x-ray clay so internal bones shine clearly
        xray_mat = bpy.data.materials.new("XRayMeshMat")
        xray_mat.use_nodes = True
        xnt = xray_mat.node_tree
        xnt.nodes.clear()
        x_out = xnt.nodes.new("ShaderNodeOutputMaterial")
        x_mix = xnt.nodes.new("ShaderNodeMixShader")
        x_tr = xnt.nodes.new("ShaderNodeBsdfTransparent")
        x_df = xnt.nodes.new("ShaderNodeBsdfPrincipled")
        x_df.inputs["Base Color"].default_value = (0.35, 0.55, 0.78, 1.0)
        x_df.inputs["Roughness"].default_value = 0.65
        x_mix.inputs["Fac"].default_value = 0.42
        xnt.links.new(x_tr.outputs["BSDF"], x_mix.inputs[1])
        xnt.links.new(x_df.outputs["BSDF"], x_mix.inputs[2])
        xnt.links.new(x_mix.outputs["Shader"], x_out.inputs["Surface"])
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(xray_mat)

        bone_mat = bpy.data.materials.new("BoneGlowMat")
        bone_mat.use_nodes = True
        bnt = bone_mat.node_tree
        bnt.nodes.clear()
        b_out = bnt.nodes.new("ShaderNodeOutputMaterial")
        b_em = bnt.nodes.new("ShaderNodeEmission")
        b_em.inputs["Color"].default_value = (1.0, 0.42, 0.06, 1.0)
        b_em.inputs["Strength"].default_value = 2.6
        bnt.links.new(b_em.outputs["Emission"], b_out.inputs["Surface"])

        joint_mat = bpy.data.materials.new("JointGlowMat")
        joint_mat.use_nodes = True
        jnt = joint_mat.node_tree
        jnt.nodes.clear()
        j_out = jnt.nodes.new("ShaderNodeOutputMaterial")
        j_em = jnt.nodes.new("ShaderNodeEmission")
        j_em.inputs["Color"].default_value = (0.08, 0.92, 0.48, 1.0)
        j_em.inputs["Strength"].default_value = 3.2
        jnt.links.new(j_em.outputs["Emission"], j_out.inputs["Surface"])

        bone_tiles: list[Image.Image] = []
        stick_r = max(0.004, radius * 0.018)
        joint_r = stick_r * 1.65
        with tempfile.TemporaryDirectory() as td:
            for frac, fr in zip(frame_fractions, frames):
                scene.frame_set(fr)
                dg = bpy.context.evaluated_depsgraph_get()
                arm_ev = arm.evaluated_get(dg)
                temp_objs = []
                for pb in arm_ev.pose.bones:
                    p0 = arm_ev.matrix_world @ pb.head
                    p1 = arm_ev.matrix_world @ pb.tail
                    vec = p1 - p0
                    blen = vec.length
                    if blen < 1e-4:
                        continue
                    # Joint sphere at head
                    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=joint_r, location=p0)
                    js = bpy.context.active_object
                    js.data.materials.append(joint_mat)
                    temp_objs.append(js)
                    # Bone stick cylinder from p0 to p1
                    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=stick_r, depth=blen, location=(p0 + p1) * 0.5)
                    cyl = bpy.context.active_object
                    cyl.rotation_mode = "QUATERNION"
                    cyl.rotation_quaternion = vec.to_track_quat("Z", "Y")
                    cyl.data.materials.append(bone_mat)
                    temp_objs.append(cyl)

                tp = Path(td) / f"bones_{fr}.png"
                scene.render.filepath = str(tp)
                bpy.ops.render.render(write_still=True)
                im = Image.open(tp).convert("RGB")
                bone_tiles.append(_annotate_tile(im, f"BONES t={int(round(frac * 100))}% (f={fr})"))

                for to in temp_objs:
                    bpy.data.objects.remove(to, do_unlink=True)

        out_bp = Path(out_bones_png)
        out_bp.parent.mkdir(parents=True, exist_ok=True)
        _stitch_horizontal(bone_tiles, f"{title_prefix} | 3D Bone Overlay ({len(arm.pose.bones)} bones) | {clip_label}").save(out_bp)
        bones_out_str = str(out_bp)

    return {
        "ok": True,
        "strip_png": str(out_p),
        "bones_png": bones_out_str,
        "clip_name": clip_label,
        "frames": frames,
        "eval_min_z_by_frame": frame_min_zs,
    }


# ---------------------------------------------------------------------------
# Plug-and-Play Contract Provider (RigAnimProvider)
# ---------------------------------------------------------------------------
class LocalPropArticulatorProvider:
    """Zero-CUDA Blender `bpy` multi-mesh articulated prop auto-rigger (`RigAnimProvider`)."""

    provider_id: str = "local_prop_articulator"
    supported_skeletons: tuple[str, ...] = ("prop", "rigid", "auto")

    def is_available(self) -> bool:
        return _has_bpy_in_process() or (_resolve_bpy_python() is not None)

    def rig_and_animate(self, request: RigRequest) -> RigArtifact:
        errs = request.validate()
        if errs:
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="prop",
                provider_id=self.provider_id,
                status="failed",
                error="; ".join(errs),
            )
        in_glb = Path(request.input_glb)
        if not in_glb.is_file():
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="prop",
                provider_id=self.provider_id,
                status="failed",
                error=f"Input GLB does not exist: {in_glb}",
            )
        out_dir = Path(request.out_dir) if request.out_dir else in_glb.parent / f"{request.item_id}_rigged"
        archetype = str(request.extra.get("archetype", "auto"))
        fps = float(request.extra.get("fps", 30.0))

        if _has_bpy_in_process():
            data = _blender_build_prop_rig(
                in_glb,
                out_dir,
                item_id=request.item_id,
                archetype=archetype,
                animations=list(request.animations),
                export_fbx=request.export_fbx,
                fps=fps,
            )
            return RigArtifact.from_dict(data)

        bpy_py = _resolve_bpy_python()
        if bpy_py is None:
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="prop",
                provider_id=self.provider_id,
                status="failed",
                error="Blender bpy venv not found (set POCKET3D_BPY_PYTHON)",
            )

        cmd = [
            str(bpy_py),
            str(_THIS_FILE),
            "--in-glb",
            str(in_glb),
            "--out-dir",
            str(out_dir),
            "--item-id",
            request.item_id,
            "--archetype",
            archetype,
            "--clips",
            ",".join(request.animations),
            "--fps",
            str(fps),
        ]
        if not request.export_fbx:
            cmd.append("--no-fbx")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(_SRC_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__RIG_ARTIFACT__"):
                payload = json.loads(line[len("__RIG_ARTIFACT__") :])
                return RigArtifact.from_dict(payload)
        return RigArtifact(
            input_glb=request.input_glb,
            skeleton_type="prop",
            provider_id=self.provider_id,
            status="failed",
            error=f"Blender prop rigger failed (rc={proc.returncode}): {proc.stderr[-400:]}",
        )


RIG_REGISTRY.register(
    "local_prop_articulator",
    LocalPropArticulatorProvider,
    priority=20,
    description="Zero-CUDA Blender bpy SAM2 Multi-Mesh articulated prop rigger (rigid 1.0 weights, exact pivots)",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D E22 Zero-CUDA Articulated Prop Auto-Rigger (Blender bpy)")
    ap.add_argument("--in-glb", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--item-id", type=str, default="prop")
    ap.add_argument("--archetype", type=str, default="auto", choices=["auto", "umbrella", "vehicle", "hinged_box", "keyboard", "generic_multipart"])
    ap.add_argument("--clips", type=str, default="articulate_demo,idle")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-fbx", action="store_true")
    ap.add_argument("--render-strip", type=Path, default=None, help="Optional Cycles AgX 4-frame motion strip output PNG")
    ap.add_argument("--render-bones", type=Path, default=None, help="Optional Cycles 3D bone-overlay strip output PNG")
    ap.add_argument("--render-clip", type=str, default=None)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--camera-dir", type=str, default="0.68,-0.78,0.36")
    args = ap.parse_args()

    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    artifact_dict = _blender_build_prop_rig(
        args.in_glb,
        args.out_dir,
        item_id=args.item_id,
        archetype=args.archetype,
        animations=clips,
        export_fbx=not args.no_fbx,
        fps=args.fps,
    )

    if args.render_strip and artifact_dict.get("rigged_glb"):
        cdir = tuple(float(x) for x in args.camera_dir.split(","))
        rinfo = render_motion_strip_cycles(
            artifact_dict["rigged_glb"],
            args.render_strip,
            clip_name=args.render_clip or clips[0],
            out_bones_png=args.render_bones,
            samples=args.samples,
            camera_dir=cdir,
            title_prefix=f"E22 Prop ({args.item_id})",
        )
        artifact_dict["preview_render_path"] = rinfo["strip_png"]
        artifact_dict["qa_metrics"]["render_strip"] = rinfo
        # Update manifest with preview render path
        mp = artifact_dict.get("extra", {}).get("manifest_path")
        if mp:
            Path(mp).write_text(json.dumps(artifact_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    # Validate via RigArtifact contract before emitting
    art = RigArtifact.from_dict(artifact_dict)
    v_errs = art.validate()
    if v_errs:
        raise RuntimeError(f"Contract validation failed: {v_errs}")

    print("__RIG_ARTIFACT__" + json.dumps(art.to_dict(), ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
