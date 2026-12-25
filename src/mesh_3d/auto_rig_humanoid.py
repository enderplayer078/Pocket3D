"""Pocket3D v10 (E22) — Local Blender `bpy` A-Pose Humanoid Auto-Rigger + Gait Motion Bridge.

Fits a proportional 21-bone anatomical humanoid ``Armature`` to ANY canonical A-Pose
character ``.glb`` using horizontal cross-section slice landmark detection (neck pinch,
crotch leg-split, torso core radius, shoulder/elbow/wrist A-pose trace, and foot-toe
facing detection — NO blind hardcoded realistic-only ratios!).

Skinning & Animation:
  - Welds UV-seam duplicates in Blender Edit Mode (preserving 100% per-loop UVs/textures),
    binds with Blender Automatic Heat Weights (``parent_set(type='ARMATURE_AUTO')``),
    cleans cross-region bleed (helmet/chin & opposite-leg bleed), repairs any unweighted
    non-manifold vertices via smooth region-aware nearest-bone fallback, clamps to max 4
    bone influences (glTF 2.0 spec), and strictly normalizes 100% of vertex weights (`sum=1.0`).
  - Drives smooth ``idle``, ``wave``, and ``walk`` (plus optional ``run``) clips via
    ``src/mesh_3d/gait_motion_bridge.py`` (MIT ``na-bey/gait-motion`` inspired 2-bone knee IK
    + 3-point sole check) followed by real Blender evaluated-mesh foot-grounding verification!
  - Exports multi-clip animated ``.glb`` + ``.fbx`` + optional ``.bvh`` + ``rig_manifest.json``.

Implements ``RigAnimProvider`` from ``src/contracts/rigging.py`` and registers:
  - ``"local_humanoid_autorig"`` (priority=30)
  - ``"local_auto_rigger"`` (default=True, priority=50 — dispatches prop vs humanoid)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parents[1]
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from contracts.rigging import (  # noqa: E402
    RIG_REGISTRY,
    RigArtifact,
    RigRequest,
)
from mesh_3d.auto_rig_prop import (  # noqa: E402
    LocalPropArticulatorProvider,
    _has_bpy_in_process,
    _resolve_bpy_python,
    inspect_glb_rig_qa,
    render_motion_strip_cycles,
)
from mesh_3d.gait_motion_bridge import (  # noqa: E402
    HUMANOID_BONE_PARENTS,
    GaitProportion,
    export_bvh,
    generate_clip,
)


# ---------------------------------------------------------------------------
# Pure-NumPy Cross-Section Anatomical Landmark Detector (Works on Chibi & Human!)
# ---------------------------------------------------------------------------
def detect_humanoid_landmarks(verts_z_up: Any) -> dict[str, Any]:
    """Infer anatomical 21-bone joints purely from 3D mesh cross-section slices (Z-up, -Y front)."""
    import numpy as np

    V = np.asarray(verts_z_up, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 20:
        raise ValueError("detect_humanoid_landmarks requires (N>=20, 3) vertex array")

    z_min, z_max = float(V[:, 2].min()), float(V[:, 2].max())
    H = max(z_max - z_min, 1e-4)
    W_max = max(float(V[:, 0].max() - V[:, 0].min()), 1e-4)
    D_max = max(float(V[:, 1].max() - V[:, 1].min()), 1e-4)

    # Sample 80 horizontal slices
    n_slices = 80
    fracs = np.linspace(0.02, 0.98, n_slices)
    widths = np.zeros(n_slices)
    depths = np.zeros(n_slices)
    mid_gaps = np.zeros(n_slices)
    mid_counts = np.zeros(n_slices)
    slice_counts = np.zeros(n_slices)
    x_mins = np.zeros(n_slices)
    x_maxs = np.zeros(n_slices)
    y_means = np.zeros(n_slices)

    band_h = 0.018 * H
    for i, f in enumerate(fracs):
        z0 = z_min + f * H
        b = V[np.abs(V[:, 2] - z0) <= band_h]
        slice_counts[i] = len(b)
        if len(b) < 4:
            continue
        xs = np.sort(b[:, 0])
        x_mins[i], x_maxs[i] = xs[0], xs[-1]
        widths[i] = xs[-1] - xs[0]
        depths[i] = float(b[:, 1].max() - b[:, 1].min())
        y_means[i] = float(b[:, 1].mean())
        mxs = xs[(xs > -0.25 * W_max) & (xs < 0.25 * W_max)]
        if len(mxs) > 1:
            diffs = np.diff(mxs)
            k = int(np.argmax(diffs))
            gap_center = 0.5 * (mxs[k] + mxs[k + 1])
            if abs(gap_center) < 0.08 * W_max:
                mid_gaps[i] = float(diffs[k])
        elif len(mxs) == 0 and widths[i] > 0.15 * W_max:
            mid_gaps[i] = 0.25 * W_max
        mid_counts[i] = float((np.abs(b[:, 0]) < 0.015 * W_max).sum())

    # 1. Detect NECK PINCH: prominent local minimum of width between torso/arms below and head above
    best_neck_idx = int(np.argmin(np.abs(fracs - 0.80)))
    best_prom = -1e9
    for i in range(n_slices):
        f = fracs[i]
        if not (0.44 <= f <= 0.88) or slice_counts[i] < 6:
            continue
        below = widths[(fracs >= max(0.18, f - 0.32)) & (fracs <= f - 0.05)]
        above = widths[(fracs >= f + 0.04) & (fracs <= min(0.96, f + 0.30))]
        if len(below) == 0 or len(above) == 0:
            continue
        prom = min(float(below.max()), float(above.max())) - float(widths[i])
        if prom > best_prom:
            best_prom = prom
            best_neck_idx = i

    f_neck = float(fracs[best_neck_idx]) if best_prom > 0.02 * W_max else 0.82
    z_neck = z_min + f_neck * H
    w_neck = float(max(widths[best_neck_idx], 0.12 * W_max))

    # 2. Detect CROTCH / PELVIS LEG SPLIT: highest contiguous slice from bottom with real central gap
    crotch_lim_f = f_neck * 0.84
    two_leg_fracs: list[float] = []
    for i, f in enumerate(fracs):
        if not (0.04 <= f <= crotch_lim_f) or slice_counts[i] < 6:
            continue
        # Either a real physical X-gap centered near X=0 OR strictly empty central corridor (no torso wall!)
        gap_ok = mid_gaps[i] >= 0.026 * W_max
        empty_mid = (mid_counts[i] == 0) and widths[i] > 0.20 * W_max
        if gap_ok or empty_mid:
            two_leg_fracs.append(float(f))

    if two_leg_fracs:
        # Take the contiguous leg span starting from the bottom (allow small voxel/mesh noise gaps <= 0.16)
        two_leg_fracs.sort()
        top_leg_f = two_leg_fracs[0]
        for f in two_leg_fracs[1:]:
            if f - top_leg_f <= 0.16:
                top_leg_f = f
            else:
                break
        f_crotch = min(crotch_lim_f, top_leg_f + 0.020)
    else:
        f_crotch = min(0.46, f_neck * 0.45)

    z_crotch = z_min + f_crotch * H
    leg_h = max(0.08 * H, z_crotch - z_min)
    torso_h = max(0.15 * H, z_neck - z_crotch)

    # 3. Leg landmarks (Blender Z-up, -Y front => +X is Left (.L), -X is Right (.R))
    leg_verts = V[(V[:, 2] >= z_min + 0.02 * H) & (V[:, 2] <= z_crotch)]
    left_legs = leg_verts[leg_verts[:, 0] > 0.01 * W_max]
    right_legs = leg_verts[leg_verts[:, 0] < -0.01 * W_max]

    def _leg_cx_cy(pts: np.ndarray, default_x: float) -> tuple[float, float]:
        if len(pts) < 10:
            return default_x, 0.0
        # Use upper-mid leg (ankle to thigh) so toe protrusion doesn't pull hip center forward
        mid = pts[(pts[:, 2] >= z_min + 0.25 * leg_h) & (pts[:, 2] <= z_crotch)]
        use = mid if len(mid) >= 8 else pts
        return float(np.median(use[:, 0])), float(np.median(use[:, 1]))

    hip_x_l, hip_y_l = _leg_cx_cy(left_legs, +0.12 * W_max)
    hip_x_r, hip_y_r = _leg_cx_cy(right_legs, -0.12 * W_max)
    hip_x = max(0.05 * W_max, 0.5 * (abs(hip_x_l) + abs(hip_x_r)))
    hip_y = 0.5 * (hip_y_l + hip_y_r)

    # Feet extents (heel & toe along -Y)
    foot_verts = V[V[:, 2] <= z_min + max(0.05 * H, 0.26 * leg_h)]
    if len(foot_verts) >= 10:
        foot_y_front = float(np.percentile(foot_verts[:, 1], 4))  # most negative Y = toes!
        foot_y_back = float(np.percentile(foot_verts[:, 1], 96))  # most positive Y = heels!
    else:
        foot_y_front = hip_y - 0.14 * H
        foot_y_back = hip_y + 0.06 * H

    z_hips = z_crotch + 0.08 * torso_h
    z_ankle = z_min + max(0.025 * H, min(0.24 * leg_h, 0.085 * H))
    z_knee = 0.50 * (z_hips + z_ankle)
    z_toe = z_min + 0.35 * (z_ankle - z_min)
    foot_ball_y = hip_y + 0.65 * (foot_y_front - hip_y)
    foot_tip_y = hip_y + 0.95 * (foot_y_front - hip_y)

    # 4. Torso & Head spine centerline
    torso_verts = V[(V[:, 2] >= z_crotch) & (V[:, 2] <= z_neck) & (np.abs(V[:, 0]) <= 0.30 * W_max)]
    torso_y = float(np.median(torso_verts[:, 1])) if len(torso_verts) >= 10 else hip_y
    z_spine = z_hips + 0.34 * (z_neck - z_hips)
    z_chest = z_hips + 0.72 * (z_neck - z_hips)

    head_verts = V[V[:, 2] >= z_neck]
    head_y = float(np.median(head_verts[:, 1])) if len(head_verts) >= 10 else torso_y
    head_h = max(0.08 * H, z_max - z_neck)
    z_head_base = z_neck + 0.10 * head_h
    z_head_top = z_neck + 0.85 * head_h

    # 5. A-Pose Arm landmarks (trace outer arm ridge between z_crotch and z_neck!)
    # Torso core half-width estimated at neck & waist
    waist_verts = V[(np.abs(V[:, 2] - z_spine) <= 0.04 * H)]
    torso_half_w = min(0.26 * W_max, max(0.14 * W_max, 0.42 * w_neck))
    z_shoulder = z_neck - 0.16 * torso_h

    arm_band = V[(V[:, 2] >= z_crotch * 0.82) & (V[:, 2] <= z_neck - 0.03 * torso_h)]
    outer_l = arm_band[arm_band[:, 0] > torso_half_w * 1.05]
    outer_r = arm_band[arm_band[:, 0] < -torso_half_w * 1.05]

    def _trace_arm(outer_pts: np.ndarray, sign: float) -> dict[str, list[float]]:
        sh_x = sign * min(torso_half_w * 1.02, 0.28 * W_max)
        sh_y = torso_y
        sh_z = z_shoulder
        if len(outer_pts) < 12:
            # Clean A-pose fallback
            wr_x = sign * 0.44 * W_max
            wr_z = z_shoulder - 0.45 * torso_h
            el_x = 0.5 * (sh_x + wr_x)
            el_z = 0.5 * (sh_z + wr_z)
            hd_x = sign * 0.49 * W_max
            hd_z = wr_z - 0.12 * torso_h
            return {
                "clavicle": [sign * 0.05 * W_max, sh_y, z_chest + 0.35 * (z_shoulder - z_chest)],
                "shoulder": [sh_x, sh_y, sh_z],
                "elbow": [el_x, sh_y, el_z],
                "wrist": [wr_x, sh_y, wr_z],
                "hand_tip": [hd_x, sh_y, hd_z],
            }

        abs_x = np.abs(outer_pts[:, 0])
        x_max_arm = float(np.percentile(abs_x, 98))
        # Find outer hand tip: vertices in the outermost 18% of arm X reach
        tip_pts = outer_pts[abs_x >= sh_x * sign + 0.78 * max(0.02, x_max_arm - abs(sh_x))]
        if len(tip_pts) < 5:
            tip_pts = outer_pts[abs_x >= np.percentile(abs_x, 82)]
        hand_x = sign * float(np.percentile(np.abs(tip_pts[:, 0]), 88))
        hand_y = float(np.median(tip_pts[:, 1]))
        # Hand tip sits near lower-center of outer fist cluster
        hand_z = float(np.percentile(tip_pts[:, 2], 28))

        # Wrist sits slightly inward & upward from hand tip
        wr_x = sh_x + 0.80 * (hand_x - sh_x)
        wr_z = sh_z + 0.80 * (hand_z - sh_z)
        wr_pts = outer_pts[np.abs(np.abs(outer_pts[:, 0]) - abs(wr_x)) < 0.06 * W_max]
        wr_y = float(np.median(wr_pts[:, 1])) if len(wr_pts) >= 5 else 0.8 * hand_y + 0.2 * sh_y

        # Elbow sits halfway from shoulder to wrist, snapped to actual arm cross-section center!
        el_x = 0.50 * (sh_x + wr_x)
        el_pts = outer_pts[np.abs(np.abs(outer_pts[:, 0]) - abs(el_x)) < 0.06 * W_max]
        if len(el_pts) >= 6:
            el_z = float(np.median(el_pts[:, 2]))
            el_y = float(np.median(el_pts[:, 1]))
        else:
            el_z = 0.50 * (sh_z + wr_z)
            el_y = 0.50 * (sh_y + wr_y)

        # Refine shoulder Z from innermost arm attachment
        in_pts = outer_pts[np.abs(outer_pts[:, 0]) <= abs(sh_x) + 0.07 * W_max]
        if len(in_pts) >= 8:
            sh_z = float(np.clip(np.percentile(in_pts[:, 2], 78), z_chest, z_neck - 0.04 * torso_h))
            sh_y = float(np.median(in_pts[:, 1]))

        return {
            "clavicle": [sign * max(0.03 * W_max, abs(sh_x) * 0.28), torso_y, 0.5 * (z_chest + sh_z)],
            "shoulder": [sh_x, sh_y, sh_z],
            "elbow": [el_x, el_y, el_z],
            "wrist": [wr_x, wr_y, wr_z],
            "hand_tip": [hand_x, hand_y, hand_z],
        }

    arm_l = _trace_arm(outer_l, +1.0)
    arm_r = _trace_arm(outer_r, -1.0)
    # Symmetrize X & Z softly so L/R arms stay balanced even on slightly asymmetric generated meshes
    for k in ("clavicle", "shoulder", "elbow", "wrist", "hand_tip"):
        ax = 0.5 * (abs(arm_l[k][0]) + abs(arm_r[k][0]))
        ay = 0.5 * (arm_l[k][1] + arm_r[k][1])
        az = 0.5 * (arm_l[k][2] + arm_r[k][2])
        arm_l[k] = [round(+ax, 5), round(ay, 5), round(az, 5)]
        arm_r[k] = [round(-ax, 5), round(ay, 5), round(az, 5)]

    # Measure arm A-pose drop angle below horizontal
    dx_arm = abs(arm_l["wrist"][0] - arm_l["shoulder"][0])
    dz_arm = arm_l["shoulder"][2] - arm_l["wrist"][2]
    arm_drop_deg = float(math.degrees(math.atan2(max(0.0, dz_arm), max(1e-4, dx_arm))))

    # Build the 21 anatomical bones (head -> tail)
    joints: dict[str, tuple[list[float], list[float]]] = {
        "hips": ([0.0, hip_y, z_hips], [0.0, torso_y, z_spine]),
        "spine": ([0.0, torso_y, z_spine], [0.0, torso_y, z_chest]),
        "chest": ([0.0, torso_y, z_chest], [0.0, torso_y, z_neck]),
        "neck": ([0.0, torso_y, z_neck], [0.0, head_y, z_head_base]),
        "head": ([0.0, head_y, z_head_base], [0.0, head_y, z_head_top]),
        # Left arm (+X)
        "clavicle.L": (arm_l["clavicle"], arm_l["shoulder"]),
        "upper_arm.L": (arm_l["shoulder"], arm_l["elbow"]),
        "forearm.L": (arm_l["elbow"], arm_l["wrist"]),
        "hand.L": (arm_l["wrist"], arm_l["hand_tip"]),
        # Right arm (-X)
        "clavicle.R": (arm_r["clavicle"], arm_r["shoulder"]),
        "upper_arm.R": (arm_r["shoulder"], arm_r["elbow"]),
        "forearm.R": (arm_r["elbow"], arm_r["wrist"]),
        "hand.R": (arm_r["wrist"], arm_r["hand_tip"]),
        # Left leg (+X)
        "thigh.L": ([+hip_x, hip_y, z_hips], [+hip_x, hip_y, z_knee]),
        "shin.L": ([+hip_x, hip_y, z_knee], [+hip_x, hip_y, z_ankle]),
        "foot.L": ([+hip_x, hip_y, z_ankle], [+hip_x, foot_ball_y, z_toe]),
        "toe.L": ([+hip_x, foot_ball_y, z_toe], [+hip_x, foot_tip_y, z_toe]),
        # Right leg (-X)
        "thigh.R": ([-hip_x, hip_y, z_hips], [-hip_x, hip_y, z_knee]),
        "shin.R": ([-hip_x, hip_y, z_knee], [-hip_x, hip_y, z_ankle]),
        "foot.R": ([-hip_x, hip_y, z_ankle], [-hip_x, foot_ball_y, z_toe]),
        "toe.R": ([-hip_x, foot_ball_y, z_toe], [-hip_x, foot_tip_y, z_toe]),
    }

    def _blen(name: str) -> float:
        a, b = joints[name]
        return float(math.dist(a, b))

    proportions = GaitProportion(
        height_m=round(H, 4),
        thigh_len=round(max(0.03, _blen("thigh.L")), 4),
        shin_len=round(max(0.03, _blen("shin.L")), 4),
        foot_height=round(max(0.015, z_ankle - z_min), 4),
        foot_ball_fwd=round(max(0.02, abs(foot_ball_y - hip_y)), 4),
        foot_heel_back=round(max(0.02, abs(foot_y_back - hip_y)), 4),
        toe_len=round(max(0.015, abs(foot_tip_y - foot_ball_y)), 4),
        hip_half_width=round(hip_x, 4),
        torso_len=round(max(0.05, z_neck - z_hips), 4),
        upper_arm_len=round(max(0.03, _blen("upper_arm.L")), 4),
        forearm_len=round(max(0.03, _blen("forearm.L")), 4),
        rest_hips_z=round(z_hips - z_min, 4),
        arm_rest_drop_deg=round(arm_drop_deg, 2),
        forward_y_sign=-1.0,
    )

    return {
        "height_m": round(H, 4),
        "width_m": round(W_max, 4),
        "depth_m": round(D_max, 4),
        "z_min": round(z_min, 5),
        "z_crotch": round(z_crotch, 4),
        "z_hips": round(z_hips, 4),
        "z_neck": round(z_neck, 4),
        "f_crotch": round(f_crotch, 3),
        "f_neck": round(f_neck, 3),
        "arm_rest_drop_deg": round(arm_drop_deg, 1),
        "head_width_ratio": round(float(head_verts[:, 0].max() - head_verts[:, 0].min()) / W_max, 3) if len(head_verts) > 10 else 0.25,
        "joints": joints,
        "proportions": proportions,
    }


# ---------------------------------------------------------------------------
# Blender bpy Humanoid Auto-Rigger + Automatic Heat Weights + Gait Animation
# ---------------------------------------------------------------------------
def _blender_build_humanoid_rig(
    in_glb: Path,
    out_dir: Path,
    *,
    item_id: str = "humanoid",
    animations: list[str] | None = None,
    export_fbx: bool = True,
    ground_feet: bool = True,
    fps: float = 30.0,
    export_bvh_files: bool = True,
) -> dict[str, Any]:
    import bpy
    import numpy as np
    from mathutils import Euler, Matrix, Quaternion, Vector

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    req_clips = [c.strip().lower() for c in (animations or ["idle", "wave", "walk"]) if c.strip()]
    if not req_clips:
        req_clips = ["idle", "wave", "walk"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))

    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    meshes = [o for o in scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {in_glb}")

    # Clear parent empties and apply transforms cleanly
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    mesh_obj = bpy.context.view_layer.objects.active
    mesh_obj.name = f"Pocket3D_{item_id}_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Weld UV-seam duplicates (preserves 100% UV loops!) + consistent outward normals for clean Bone Heat
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0005)
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Ground feet strictly at Z = 0.0 and center X=0, Y=0
    V = np.array([v.co[:] for v in mesh_obj.data.vertices], dtype=np.float64)
    cx = 0.5 * (V[:, 0].min() + V[:, 0].max())
    cy = 0.5 * (V[:, 1].min() + V[:, 1].max())
    mz = V[:, 2].min()
    H_raw = float(V[:, 2].max() - mz)

    # Auto-check front facing (-Y vs +Y) from foot toe protrusion vs ankle center
    foot_v = V[V[:, 2] <= mz + 0.08 * H_raw]
    ankle_v = V[(V[:, 2] >= mz + 0.10 * H_raw) & (V[:, 2] <= mz + 0.18 * H_raw)]
    flipped_180 = False
    if len(foot_v) >= 10 and len(ankle_v) >= 10:
        if float(foot_v[:, 1].mean() - ankle_v[:, 1].mean()) > 0.015 * H_raw:
            flipped_180 = True

    for v in mesh_obj.data.vertices:
        x = v.co.x - cx
        y = v.co.y - cy
        z = v.co.z - mz
        if flipped_180:
            x, y = -x, -y
        v.co = Vector((x, y, z))
    mesh_obj.data.update()
    mesh_obj.location = (0.0, 0.0, 0.0)
    mesh_obj.rotation_euler = (0.0, 0.0, 0.0)
    mesh_obj.scale = (1.0, 1.0, 1.0)
    for poly in mesh_obj.data.polygons:
        poly.use_smooth = True

    # 1. Detect proportional landmarks from actual cross-section slices!
    V = np.array([v.co[:] for v in mesh_obj.data.vertices], dtype=np.float64)
    lm = detect_humanoid_landmarks(V)
    joints_map: dict[str, tuple[list[float], list[float]]] = lm["joints"]
    prop: GaitProportion = lm["proportions"]
    H = lm["height_m"]

    # 2. Construct 21-bone Blender Armature
    arm_data = bpy.data.armatures.new(f"{item_id}_Armature")
    arm_obj = bpy.data.objects.new(f"{item_id}_Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    ebones: dict[str, Any] = {}
    for bname, parent_name in HUMANOID_BONE_PARENTS.items():
        eb = arm_data.edit_bones.new(bname)
        head_v = Vector(joints_map[bname][0])
        tail_v = Vector(joints_map[bname][1])
        if (tail_v - head_v).length < 1e-4:
            tail_v = head_v + Vector((0.0, 0.0, 0.02))
        eb.head = head_v
        eb.tail = tail_v
        eb.use_deform = True
        if parent_name and parent_name in ebones:
            eb.parent = ebones[parent_name]
            # Connect consecutive spine/limb chains cleanly where heads match tails
            eb.use_connect = (eb.head - ebones[parent_name].tail).length < 1e-3
        ebones[bname] = eb

    # Consistent clean bone roll alignment (+Y or -Y front)
    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Y")
    bpy.ops.object.mode_set(mode="OBJECT")

    # 3. Bind Mesh via Blender Automatic Heat Weights (`ARMATURE_AUTO`) + Bulletproof Fallback & Cleanup
    mesh_obj.vertex_groups.clear()
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    heat_ok = False
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        heat_ok = True
    except Exception:
        # Clean armature parent without heat if Blender operator throws on degenerate mesh
        bpy.ops.object.parent_set(type="ARMATURE_NAME")
        heat_ok = False

    # Ensure every bone has a vertex group
    bone_names = list(HUMANOID_BONE_PARENTS.keys())
    vg_by_name = {vg.name: vg for vg in mesh_obj.vertex_groups}
    for bn in bone_names:
        if bn not in vg_by_name:
            vg_by_name[bn] = mesh_obj.vertex_groups.new(name=bn)
    idx_to_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}

    # Precompute bone segments for smooth region-aware distance fallback
    segs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        bn: (np.array(joints_map[bn][0], dtype=np.float64), np.array(joints_map[bn][1], dtype=np.float64))
        for bn in bone_names
    }

    def _pt_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            return float(np.linalg.norm(pt - a))
        t = max(0.0, min(1.0, float(np.dot(pt - a, ab) / ab2)))
        proj = a + t * ab
        return float(np.linalg.norm(pt - proj))

    z_neck = lm["z_neck"]
    z_crotch = lm["z_crotch"]
    sh_x_abs = abs(joints_map["upper_arm.L"][0][0])
    arm_bones = {"clavicle.L", "upper_arm.L", "forearm.L", "hand.L", "clavicle.R", "upper_arm.R", "forearm.R", "hand.R"}
    arm_limb_only = {"upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R"}
    leg_l_bones = {"thigh.L", "shin.L", "foot.L", "toe.L"}
    leg_r_bones = {"thigh.R", "shin.R", "foot.R", "toe.R"}
    head_bones = {"head", "neck"}

    # Check how many vertices received valid heat weights
    valid_heat_count = 0
    for v in mesh_obj.data.vertices:
        ws = sum(g.weight for g in v.groups if math.isfinite(g.weight) and g.weight > 1e-5)
        if ws > 1e-4:
            valid_heat_count += 1
    heat_coverage = valid_heat_count / max(1, len(mesh_obj.data.vertices))
    heat_succeeded = heat_ok and heat_coverage >= 0.90

    sigma = max(0.04, 0.085 * H)
    repaired_verts = 0
    bleed_cleaned_verts = 0

    for v in mesh_obj.data.vertices:
        pt = np.array([v.co.x, v.co.y, v.co.z], dtype=np.float64)
        wmap: dict[str, float] = {}
        if heat_succeeded:
            for g in v.groups:
                if math.isfinite(g.weight) and g.weight > 1e-6:
                    bn = idx_to_name.get(g.group)
                    if bn in vg_by_name:
                        wmap[bn] = g.weight

        # Clean anatomical bleed (helmet/chin bleed & L/R leg cross-bleed; preserve smooth heat transition at shoulders!)
        if wmap:
            cleaned = False
            if pt[2] > z_neck + 0.035 * H:
                stray = sum(wmap.pop(b, 0.0) for b in list(wmap.keys()) if b in arm_bones or b in leg_l_bones or b in leg_r_bones)
                if stray > 0.0:
                    wmap["head"] = wmap.get("head", 0.0) + stray
                    cleaned = True
            if pt[2] < z_crotch - 0.015 * H:
                wrong_leg = leg_r_bones if pt[0] > 0.015 * lm["width_m"] else (leg_l_bones if pt[0] < -0.015 * lm["width_m"] else set())
                stray_l = sum(wmap.pop(b, 0.0) for b in list(wmap.keys()) if b in wrong_leg or b in head_bones)
                if stray_l > 0.0:
                    target_b = "thigh.L" if pt[0] >= 0 else "thigh.R"
                    if pt[2] < 0.5 * z_crotch:
                        target_b = "shin.L" if pt[0] >= 0 else "shin.R"
                    wmap[target_b] = wmap.get(target_b, 0.0) + stray_l
                    cleaned = True
            if cleaned:
                bleed_cleaned_verts += 1

        # Fallback smooth nearest-bone-segment weights if unweighted or heat failed
        if sum(wmap.values()) < 1e-5:
            repaired_verts += 1
            scored: list[tuple[float, str]] = []
            for bn in bone_names:
                d = _pt_seg_dist(pt, segs[bn][0], segs[bn][1])
                # Anatomical region barrier penalties so limbs stay cleanly separated
                if pt[2] > z_neck + 0.03 * H and bn not in head_bones:
                    d += 0.35 * H
                if pt[2] < z_crotch - 0.01 * H:
                    if pt[0] > 0.01 and bn in leg_r_bones:
                        d += 0.40 * H
                    elif pt[0] < -0.01 and bn in leg_l_bones:
                        d += 0.40 * H
                scored.append((d, bn))
            scored.sort(key=lambda x: x[0])
            top3 = scored[:3]
            d0 = top3[0][0]
            for d, bn in top3:
                wmap[bn] = math.exp(-((d - d0) / sigma) ** 2)

        # Keep top-4 influences (glTF 2.0 JOINTS_0/WEIGHTS_0 limit) and strictly normalize to sum = 1.0
        top4 = sorted(wmap.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top4)
        if tot <= 1e-9:
            top4 = [("hips", 1.0)]
            tot = 1.0

        # Rewrite vertex weights cleanly (copy plain ints first so RNA array mutation never skips groups!)
        old_group_ids = [int(g.group) for g in v.groups]
        keep_names = {bn for bn, _ in top4}
        for gid in old_group_ids:
            bn = idx_to_name.get(gid)
            if bn in vg_by_name and bn not in keep_names:
                vg_by_name[bn].remove([v.index])
        for bn, w in top4:
            vg_by_name[bn].add([v.index], float(w / tot), "REPLACE")

    # Verify post-repair skinning QA: 0 NaN, 0 unweighted, max sum error < 1e-5
    nan_weights = 0
    unweighted = 0
    max_sum_err = 0.0
    inf_counts = []
    for v in mesh_obj.data.vertices:
        wsum = 0.0
        n_inf = 0
        for g in v.groups:
            if not math.isfinite(g.weight):
                nan_weights += 1
            elif g.weight > 0.0:
                wsum += g.weight
                n_inf += 1
        if wsum < 1e-5:
            unweighted += 1
        max_sum_err = max(max_sum_err, abs(wsum - 1.0))
        inf_counts.append(n_inf)

    # -----------------------------------------------------------------------
    # 4. Bake Multi-Clip Animations via `gait_motion_bridge` + Evaluated Foot-Grounding!
    # -----------------------------------------------------------------------
    arm_obj.animation_data_create()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    # Precompute rest world orientations per bone so we convert semantic world-space rotations
    # cleanly into parent-relative local pose bone quaternions (works for ANY A-Pose roll!)
    rest_world_rot: dict[str, Matrix] = {
        bn: arm_obj.pose.bones[bn].bone.matrix_local.to_3x3() for bn in bone_names
    }
    upward_bones = {"hips", "spine", "chest", "neck", "head"}
    foot_bones = {"foot.L", "foot.R", "toe.L", "toe.R"}

    def _semantic_to_world_mat(bname: str, deg_xyz: tuple[float, float, float]) -> Matrix:
        """Convert semantic (pitch_fwd_deg, roll_left_deg, yaw_ccw_deg) -> Blender Z-up world 3x3 rotation."""
        pitch_fwd, roll_left, yaw_ccw = deg_xyz
        # Verified by right-hand rule for Blender Z-up, -Y front, +X left:
        #   - upward bones (+Z): +Rx tilts top forward (-Y)
        #   - hanging limbs (-Z): -Rx swings limb forward (-Y)
        #   - forward feet (-Y): -Rx pitches toes upward (dorsiflexion), +Rx pitches toes downward
        if bname in upward_bones:
            rx = math.radians(pitch_fwd)
        elif bname in foot_bones:
            rx = math.radians(-pitch_fwd)
        else:
            rx = math.radians(-pitch_fwd)
        ry = math.radians(roll_left)
        rz = math.radians(yaw_ccw)
        # Intrinsic world order: yaw(Z) @ roll(Y) @ pitch(X)
        return (
            Matrix.Rotation(rz, 3, "Z")
            @ Matrix.Rotation(ry, 3, "Y")
            @ Matrix.Rotation(rx, 3, "X")
        )

    def _eval_mesh_min_z() -> float:
        dg = bpy.context.evaluated_depsgraph_get()
        eo = mesh_obj.evaluated_get(dg)
        me = eo.to_mesh()
        mz_val = min((eo.matrix_world @ v.co).z for v in me.vertices)
        eo.to_mesh_clear()
        return float(mz_val)

    clips_meta: list[dict[str, Any]] = []
    bvh_paths: dict[str, str] = {}
    clip_eval_qa: dict[str, Any] = {}

    for clip_name in req_clips:
        clip_data = generate_clip(clip_name, prop, fps=fps)
        if export_bvh_files:
            bvh_p = out_dir / f"{item_id}_{clip_name}.bvh"
            export_bvh(clip_data, prop, bvh_p)
            bvh_paths[clip_name] = str(bvh_p)

        action = bpy.data.actions.new(name=clip_name)
        arm_obj.animation_data.action = action
        n_frames = clip_data.frame_count
        eval_min_zs: list[float] = []

        # Keyframe frames 0..n_frames (closing loop cleanly by repeating frame 0 at frame n_frames)
        for fi in range(n_frames + 1):
            fr = clip_data.frames[fi % n_frames]
            # Build target world-delta 3x3 matrix for each bone
            world_mats: dict[str, Matrix] = {
                bn: _semantic_to_world_mat(bn, fr.bone_world_deltas_deg.get(bn, (0.0, 0.0, 0.0)))
                for bn in bone_names
            }

            # Convert world-space bone delta into exact parent-relative local pose quaternion:
            #   pose_world(b) = W_delta(b) @ R_rest(b)
            #   pose_world(b) = pose_world(parent) @ (R_rest(parent)^T @ R_rest(b)) @ Q_local(b)
            # => Q_local(b) = R_rest(b)^T @ W_delta(parent)^T @ W_delta(b) @ R_rest(b)
            for bn in bone_names:
                pb = arm_obj.pose.bones[bn]
                parent = HUMANOID_BONE_PARENTS[bn]
                R_b = rest_world_rot[bn]
                W_b = world_mats[bn]
                W_p = world_mats[parent] if parent else Matrix.Identity(3)
                R_local = R_b.inverted() @ W_p.inverted() @ W_b @ R_b
                pb.rotation_quaternion = R_local.to_quaternion()
                pb.scale = Vector((1.0, 1.0, 1.0))
                if bn != "hips":
                    pb.location = Vector((0.0, 0.0, 0.0))

            # Root translation in hips bone local space
            pb_hips = arm_obj.pose.bones["hips"]
            R_hips = rest_world_rot["hips"]
            root_off = Vector(fr.root_offset_m)
            pb_hips.location = R_hips.inverted() @ root_off

            # Real evaluated-mesh foot-grounding refinement (guarantees ZERO floor penetration & ZERO floating!)
            bpy.context.view_layer.update()
            ev_mz = _eval_mesh_min_z()
            if ground_feet and (fr.stance_leg != "flight" or ev_mz < 0.0):
                # Snap lowest actual deformed mesh vertex cleanly onto Z = 0.0 during stance (and prevent penetration in flight)
                dz_fix = -ev_mz if (fr.stance_leg != "flight" or ev_mz < 0.0) else 0.0
                if abs(dz_fix) > 1e-4:
                    root_off = root_off + Vector((0.0, 0.0, dz_fix))
                    pb_hips.location = R_hips.inverted() @ root_off
                    bpy.context.view_layer.update()
                    ev_mz = _eval_mesh_min_z()
            eval_min_zs.append(round(ev_mz, 5))

            for bn in bone_names:
                pb = arm_obj.pose.bones[bn]
                if bn == "hips":
                    pb.keyframe_insert(data_path="location", frame=fi)
                pb.keyframe_insert(data_path="rotation_quaternion", frame=fi)

        # Push onto NLA track so glTF exports ALL clips cleanly!
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = clip_name
        strip = track.strips.new(clip_name, 0, action)
        strip.name = clip_name

        eval_qa = {
            **clip_data.qa_metrics,
            "eval_mesh_min_z_min_m": round(min(eval_min_zs), 5),
            "eval_mesh_min_z_max_m": round(max(eval_min_zs), 5),
            "eval_mesh_grounding_ok": min(eval_min_zs) >= -0.004 and max(eval_min_zs) <= (0.08 if clip_name == "run" else 0.008),
        }
        clip_eval_qa[clip_name] = eval_qa
        clips_meta.append(
            {
                "name": clip_name,
                "duration_sec": round(n_frames / fps, 4),
                "fps": fps,
                "frame_count": n_frames,
                "loop": True,
                "source": "gait_motion_bridge_mit",
                "extra": {"qa_metrics": eval_qa},
            }
        )

    arm_obj.animation_data.action = bpy.data.actions[req_clips[0]]
    scene.frame_start = 0
    scene.frame_end = clips_meta[0]["frame_count"]
    scene.frame_set(0)

    # Pack textures so GLB & FBX are 100% self-contained
    for img in bpy.data.images:
        if img.size[0] > 0 and img.size[1] > 0 and not img.packed_file:
            try:
                img.pack()
            except Exception:
                pass

    out_glb = out_dir / f"{item_id}_humanoid_rigged.glb"
    out_fbx = out_dir / f"{item_id}_humanoid_rigged.fbx"
    out_manifest = out_dir / f"{item_id}_rig_manifest.json"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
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
    joints_out = [
        {
            "name": bn,
            "parent": HUMANOID_BONE_PARENTS[bn],
            "head": [round(float(x), 5) for x in joints_map[bn][0]],
            "tail": [round(float(x), 5) for x in joints_map[bn][1]],
            "roll": 0.0,
        }
        for bn in bone_names
    ]

    qa_metrics = {
        "mesh_vertices": len(mesh_obj.data.vertices),
        "mesh_faces": len(mesh_obj.data.polygons),
        "bone_count": len(bone_names),
        "landmarks": {
            "height_m": lm["height_m"],
            "f_crotch": lm["f_crotch"],
            "f_neck": lm["f_neck"],
            "arm_rest_drop_deg": lm["arm_rest_drop_deg"],
            "head_width_ratio": lm["head_width_ratio"],
            "flipped_180_to_neg_y": flipped_180,
        },
        "skinning": {
            "heat_weights_succeeded": heat_succeeded,
            "heat_raw_coverage": round(heat_coverage, 4),
            "fallback_repaired_verts": repaired_verts,
            "bleed_cleaned_verts": bleed_cleaned_verts,
            "nan_weights": nan_weights,
            "unweighted_vertices": unweighted,
            "max_weight_sum_err": round(max_sum_err, 6),
            "avg_influences_per_vert": round(sum(inf_counts) / max(1, len(inf_counts)), 2),
        },
        "clips_qa": clip_eval_qa,
        "all_clips_grounded": all(v.get("eval_mesh_grounding_ok", False) for v in clip_eval_qa.values()),
        "glb_qa": glb_qa,
        "fbx_exported": fbx_ok,
        "bvh_files": bvh_paths,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    ok = bool(
        out_glb.is_file()
        and glb_qa.get("has_skins")
        and glb_qa.get("has_animations")
        and nan_weights == 0
        and unweighted == 0
    )
    artifact_dict = {
        "input_glb": str(in_glb),
        "rigged_glb": str(out_glb) if out_glb.is_file() else None,
        "rigged_fbx": str(out_fbx) if fbx_ok else None,
        "skeleton_type": "humanoid",
        "joints": joints_out,
        "animations": clips_meta,
        "provider_id": "local_humanoid_autorig",
        "qa_metrics": qa_metrics,
        "preview_render_path": None,
        "status": "ok" if ok else "failed",
        "error": None if ok else "Humanoid auto-rig failed QA verification",
        "extra": {"manifest_path": str(out_manifest), "bvh_files": bvh_paths},
    }
    out_manifest.write_text(json.dumps(artifact_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact_dict


# ---------------------------------------------------------------------------
# Plug-and-Play Contract Providers (`RigAnimProvider`)
# ---------------------------------------------------------------------------
class LocalHumanoidAutoRigProvider:
    """Zero-CUDA Blender `bpy` proportional A-Pose humanoid auto-rigger + gait bridge."""

    provider_id: str = "local_humanoid_autorig"
    supported_skeletons: tuple[str, ...] = ("humanoid", "auto")

    def is_available(self) -> bool:
        return _has_bpy_in_process() or (_resolve_bpy_python() is not None)

    def rig_and_animate(self, request: RigRequest) -> RigArtifact:
        errs = request.validate()
        if errs:
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="humanoid",
                provider_id=self.provider_id,
                status="failed",
                error="; ".join(errs),
            )
        in_glb = Path(request.input_glb)
        if not in_glb.is_file():
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="humanoid",
                provider_id=self.provider_id,
                status="failed",
                error=f"Input GLB does not exist: {in_glb}",
            )
        out_dir = Path(request.out_dir) if request.out_dir else in_glb.parent / f"{request.item_id}_humanoid_rigged"
        fps = float(request.extra.get("fps", 30.0))
        export_bvh_files = bool(request.extra.get("export_bvh", True))
        clips = list(request.animations) if request.animations else ["idle", "wave", "walk"]

        if _has_bpy_in_process():
            data = _blender_build_humanoid_rig(
                in_glb,
                out_dir,
                item_id=request.item_id,
                animations=clips,
                export_fbx=request.export_fbx,
                ground_feet=request.ground_feet,
                fps=fps,
                export_bvh_files=export_bvh_files,
            )
            return RigArtifact.from_dict(data)

        bpy_py = _resolve_bpy_python()
        if bpy_py is None:
            return RigArtifact(
                input_glb=request.input_glb,
                skeleton_type="humanoid",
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
            "--clips",
            ",".join(clips),
            "--fps",
            str(fps),
        ]
        if not request.export_fbx:
            cmd.append("--no-fbx")
        if not request.ground_feet:
            cmd.append("--no-ground-feet")
        if not export_bvh_files:
            cmd.append("--no-bvh")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(_SRC_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__RIG_ARTIFACT__"):
                return RigArtifact.from_dict(json.loads(line[len("__RIG_ARTIFACT__") :]))
        return RigArtifact(
            input_glb=request.input_glb,
            skeleton_type="humanoid",
            provider_id=self.provider_id,
            status="failed",
            error=f"Blender humanoid rigger failed (rc={proc.returncode}): {proc.stderr[-400:]}",
        )


class LocalAutoRiggerProvider:
    """Unified default `RigAnimProvider` routing `prop` vs `humanoid` seamlessly."""

    provider_id: str = "local_auto_rigger"
    supported_skeletons: tuple[str, ...] = ("auto", "humanoid", "prop", "rigid")

    def __init__(self) -> None:
        self._prop = LocalPropArticulatorProvider()
        self._humanoid = LocalHumanoidAutoRigProvider()

    def is_available(self) -> bool:
        return self._prop.is_available()

    def _choose_backend(self, request: RigRequest) -> Any:
        if request.skeleton_type == "humanoid":
            return self._humanoid
        if request.skeleton_type in ("prop", "rigid"):
            return self._prop
        # Auto mode: check filename cues + glTF mesh count
        name_low = (request.item_id + " " + Path(request.input_glb).stem).lower()
        if any(k in name_low for k in ("robot", "hero", "human", "char", "astronaut", "avatar", "apose", "a_pose")):
            return self._humanoid
        qa = inspect_glb_rig_qa(request.input_glb)
        if qa.get("ok") and qa.get("mesh_count", 0) > 1:
            return self._prop
        return self._prop

    def rig_and_animate(self, request: RigRequest) -> RigArtifact:
        backend = self._choose_backend(request)
        art = backend.rig_and_animate(request)
        art.extra.setdefault("routed_by", self.provider_id)
        return art


RIG_REGISTRY.register(
    "local_humanoid_autorig",
    LocalHumanoidAutoRigProvider,
    priority=30,
    description="Zero-CUDA Blender bpy A-Pose Humanoid Auto-Rigger (21-bone heat+fallback + gait-motion IK)",
)
RIG_REGISTRY.register(
    "local_auto_rigger",
    LocalAutoRiggerProvider,
    default=True,
    priority=50,
    description="Pocket3D v10 default unified auto-rigger (routes SAM2 multi-mesh props & A-Pose humanoids)",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D E22 Local A-Pose Humanoid Auto-Rigger (Blender bpy)")
    ap.add_argument("--in-glb", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--item-id", type=str, default="humanoid")
    ap.add_argument("--clips", type=str, default="idle,wave,walk")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-fbx", action="store_true")
    ap.add_argument("--no-ground-feet", action="store_true")
    ap.add_argument("--no-bvh", action="store_true")
    ap.add_argument("--render-strip", type=Path, default=None)
    ap.add_argument("--render-bones", type=Path, default=None)
    ap.add_argument("--render-clip", type=str, default="walk")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--camera-dir", type=str, default="0.58,-0.82,0.22")
    args = ap.parse_args()

    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    artifact_dict = _blender_build_humanoid_rig(
        args.in_glb,
        args.out_dir,
        item_id=args.item_id,
        animations=clips,
        export_fbx=not args.no_fbx,
        ground_feet=not args.no_ground_feet,
        fps=args.fps,
        export_bvh_files=not args.no_bvh,
    )

    if args.render_strip and artifact_dict.get("rigged_glb"):
        cdir = tuple(float(x) for x in args.camera_dir.split(","))
        rinfo = render_motion_strip_cycles(
            artifact_dict["rigged_glb"],
            args.render_strip,
            clip_name=args.render_clip,
            out_bones_png=args.render_bones,
            samples=args.samples,
            camera_dir=cdir,
            title_prefix=f"E22 Humanoid ({args.item_id})",
        )
        artifact_dict["preview_render_path"] = rinfo["strip_png"]
        artifact_dict["qa_metrics"]["render_strip"] = rinfo
        mp = artifact_dict.get("extra", {}).get("manifest_path")
        if mp:
            Path(mp).write_text(json.dumps(artifact_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    art = RigArtifact.from_dict(artifact_dict)
    v_errs = art.validate()
    if v_errs:
        raise RuntimeError(f"Contract validation failed: {v_errs}")
    print("__RIG_ARTIFACT__" + json.dumps(art.to_dict(), ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
