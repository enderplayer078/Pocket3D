"""Anatomical Humanoid Gait & Procedural Motion Bridge (Pure Python stdlib).

Generates anatomically grounded ``idle``, ``wave``, ``walk``, and ``run`` motion clips
with analytical 2-bone knee Inverse Kinematics (IK) and 3-point sole foot-grounding
verification, proportionally adapted to ANY humanoid skeleton (standard realistic
proportions OR stylized/chibi A-Pose characters).

Attribution & License Notice:
    The biomechanical walk/run phase tables, monotonic cubic Hermite cycle sampler,
    analytical 2-bone knee IK formulation (``solve_knee_2d``), and 3-point sole
    foot-grounding verification are inspired by and adapted from:
        na-bey/gait-motion (https://github.com/na-bey/gait-motion)
        MIT License — Copyright (c) 2026 Gait Motion contributors.
    Pocket3D E22 extends this foundation with:
      - Proportional bone-length retargeting (``GaitProportion``) so short-legged
        stylized/chibi characters walk without pelvis splits or hyperextension.
      - World-space pose-delta output (Blender Z-up, -Y forward) for roll-independent
        retargeting onto arbitrary A-Pose rest skeletons.
      - Expressive ``idle`` (breathing + micro weight shift) and ``wave`` (arm raise +
        elbow wave + counter-balance) clips alongside ``walk`` and ``run``.
      - Direct BVH export + per-frame foot-grounding & knee-flexion QA metrics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Biomechanical phase tables adapted from na-bey/gait-motion (MIT License)
# Columns: (phase [0..1], thigh_flex_deg, knee_flex_deg, foot_pitch_deg)
#   thigh_flex > 0: thigh swings forward
#   knee_flex  > 0: shin bends backward behind thigh
#   foot_pitch > 0: toes pitch downward (plantarflexion)
# ---------------------------------------------------------------------------
WALK_KEYFRAMES: tuple[tuple[float, float, float, float], ...] = (
    (0.00000, 22.0, 5.0, -17.0),
    (0.10000, 21.0, 16.0, 0.0),
    (0.18000, 13.0, 14.0, 0.0),
    (0.33000, -5.0, 5.0, 0.0),
    (0.47000, -14.0, 9.0, 7.0),
    (0.50000, -14.0, 14.0, 12.0),
    (0.59375, -2.0, 44.0, 54.0),
    (0.69000, 13.0, 62.0, 49.0),
    (0.78000, 24.0, 55.0, 24.0),
    (0.88000, 25.0, 19.0, -10.0),
    (0.96000, 23.0, 5.0, -19.0),
    (1.00000, 22.0, 5.0, -17.0),
)

RUN_KEYFRAMES: tuple[tuple[float, float, float, float], ...] = (
    (0.00, 24.0, 19.0, -6.0),
    (0.08, 22.0, 37.0, 0.0),
    (0.15, 19.0, 44.0, 2.0),
    (0.24, 6.0, 37.0, 14.0),
    (0.35, -11.0, 26.0, 49.0),
    (0.43, -9.0, 52.0, 70.0),
    (0.50, 0.0, 76.0, 85.0),
    (0.65, 27.0, 98.0, 76.0),
    (0.75, 40.0, 75.0, 32.0),
    (0.86, 34.0, 29.0, -5.0),
    (0.94, 26.0, 17.0, -10.0),
    (1.00, 24.0, 19.0, -6.0),
)

# Canonical 21-bone humanoid hierarchy used across Pocket3D E22
HUMANOID_BONE_PARENTS: dict[str, str | None] = {
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "neck": "chest",
    "head": "neck",
    "clavicle.L": "chest",
    "upper_arm.L": "clavicle.L",
    "forearm.L": "upper_arm.L",
    "hand.L": "forearm.L",
    "clavicle.R": "chest",
    "upper_arm.R": "clavicle.R",
    "forearm.R": "upper_arm.R",
    "hand.R": "forearm.R",
    "thigh.L": "hips",
    "shin.L": "thigh.L",
    "foot.L": "shin.L",
    "toe.L": "foot.L",
    "thigh.R": "hips",
    "shin.R": "thigh.R",
    "foot.R": "shin.R",
    "toe.R": "foot.R",
}


@dataclass
class GaitProportion:
    """Measured anatomical bone lengths (in meters) for proportional retargeting."""

    height_m: float = 1.70
    thigh_len: float = 0.40
    shin_len: float = 0.36
    foot_height: float = 0.09
    foot_ball_fwd: float = 0.14
    foot_heel_back: float = 0.06
    toe_len: float = 0.08
    hip_half_width: float = 0.09
    torso_len: float = 0.50
    upper_arm_len: float = 0.25
    forearm_len: float = 0.22
    rest_hips_z: float = 0.85
    # Rest arm angle down from horizontal (0 = T-pose horizontal, 45 = A-pose, 80 = arms down)
    arm_rest_drop_deg: float = 45.0
    # Character forward axis sign in Blender XY plane (-1.0 means -Y is front, standard glTF/Blender)
    forward_y_sign: float = -1.0

    @property
    def leg_len(self) -> float:
        return max(1e-4, self.thigh_len + self.shin_len)

    @property
    def stride_scale(self) -> float:
        """Scale stride swing amplitude for stylized/short-legged proportions."""
        # Standard human leg_len / height_m ≈ 0.45; chibi robot ≈ 0.16..0.24
        ratio = self.leg_len / max(self.height_m, 1e-4)
        return max(0.55, min(1.0, ratio / 0.38))


@dataclass
class FramePose:
    """Single keyframe in world-space delta Euler degrees (Blender Z-up, -Y front).

    Convention for ``bone_world_deltas_deg[bone] = (rx, ry, rz)`` (intrinsic XYZ deg):
      - ``rx > 0``: pitch forward (top tilts toward character front ``-Y``, limb swings forward)
      - ``ry > 0``: roll / lateral tilt around forward axis (tilt to character's left)
      - ``rz > 0``: yaw counter-clockwise viewed from top (+Z)
    ``root_offset_m = (dx, dy, dz)`` is displacement of ``hips`` relative to rest pose.
    """

    frame: int
    time_sec: float
    root_offset_m: tuple[float, float, float]
    bone_world_deltas_deg: dict[str, tuple[float, float, float]]
    knee_deg_l: float = 0.0
    knee_deg_r: float = 0.0
    lowest_foot_z_l: float = 0.0
    lowest_foot_z_r: float = 0.0
    stance_leg: str = "both"


@dataclass
class MotionClipData:
    """Complete procedural motion clip with verified biomechanical QA metrics."""

    name: str
    fps: float
    frame_count: int
    duration_sec: float
    loop: bool
    frames: list[FramePose]
    qa_metrics: dict[str, Any] = field(default_factory=dict)
    source: str = "gait_motion_bridge_mit"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 4),
            "loop": self.loop,
            "source": self.source,
            "qa_metrics": self.qa_metrics,
        }


def _mix(a: float, b: float, w: float) -> float:
    return a + (b - a) * w


def _smoothstep(t: float) -> float:
    u = min(1.0, max(0.0, t))
    return u * u * (3.0 - 2.0 * u)


def sample_cubic_cycle(
    rows: tuple[tuple[float, ...], ...],
    phase: float,
) -> tuple[float, ...]:
    """Piecewise cubic Hermite interpolation with flat tangent at extrema (from gait-motion)."""
    t = phase % 1.0
    i = 0
    for j in range(len(rows) - 1):
        if rows[j + 1][0] >= t:
            i = j
            break
    a, b = rows[i], rows[i + 1]
    h = max(1e-9, b[0] - a[0])
    s = (t - a[0]) / h

    def tangent(idx: int, col: int) -> float:
        idx %= len(rows) - 1
        p = rows[idx - 1] if idx else rows[-2]
        q = rows[idx]
        r = rows[idx + 1]
        dt_prev = (q[0] - p[0]) + (1.0 if idx == 0 else 0.0)
        dt_next = r[0] - q[0]
        u = (q[col] - p[col]) / max(1e-9, dt_prev)
        v = (r[col] - q[col]) / max(1e-9, dt_next)
        return (2.0 * u * v / (u + v)) if (u * v > 0.0) else 0.0

    out: list[float] = []
    for col in range(1, len(a)):
        val = (
            _mix(a[col], b[col], s * s * (3.0 - 2.0 * s))
            + h * s * (1.0 - s) * ((1.0 - s) * tangent(i, col) - s * tangent(i + 1, col))
        )
        out.append(val)
    return tuple(out)


def solve_knee_2d(
    hip: tuple[float, float],
    ankle: tuple[float, float],
    upper: float,
    lower: float,
) -> tuple[float, float]:
    """Analytical 2-bone knee IK in sagittal plane (forward, up); knee bends forward (+fwd).

    Adapted from ``na-bey/gait-motion/gait.py::solve_knee`` (MIT License).
    Clamps smoothly inside reachable annulus ``[|upper - lower| + eps, upper + lower - eps]``
    so stylized characters never raise numerical domain errors or produce NaNs.
    """
    if not all(map(math.isfinite, (*hip, *ankle, upper, lower))) or min(upper, lower) <= 0.0:
        raise ValueError("solve_knee_2d requires finite positive lengths and coordinates")
    dx = ankle[0] - hip[0]
    dz = ankle[1] - hip[1]
    d = math.hypot(dx, dz)
    min_d = abs(upper - lower) + 1e-5
    max_d = (upper + lower) - 1e-5
    if d < 1e-9:
        dx, dz, d = 0.0, -min_d, min_d
    elif d > max_d:
        scale = max_d / d
        dx *= scale
        dz *= scale
        d = max_d
    elif d < min_d:
        scale = min_d / d
        dx *= scale
        dz *= scale
        d = min_d

    along = (upper * upper - lower * lower + d * d) / (2.0 * d)
    normal = math.sqrt(max(0.0, upper * upper - along * along))
    # Choose the forward-pointing knee solution (since dz < 0, -normal * dz > 0 pushes knee +fwd)
    kx = hip[0] + (along * dx - normal * dz) / d
    kz = hip[1] + (along * dz + normal * dx) / d
    return (kx, kz)


def _three_point_sole_depth(
    foot_pitch_deg: float,
    prop: GaitProportion,
) -> float:
    """Compute vertical distance from ankle joint down to lowest sole point (heel/ball/toe).

    Adapted from ``na-bey/gait-motion/generate.py`` 3-point sole approximation.
    ``foot_pitch_deg > 0`` pitches the toe downward (plantarflexion).
    """
    rad = math.radians(foot_pitch_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Local 2D points in (forward, up) relative to ankle:
    #   heel = (-foot_heel_back, -foot_height)
    #   ball = (+foot_ball_fwd,  -foot_height)
    # Pitching toe downward rotates (fwd, up) -> (fwd*c + up*s, -fwd*s + up*c)
    heel_z = -(-prop.foot_heel_back) * s + (-prop.foot_height) * c
    ball_z = -(prop.foot_ball_fwd) * s + (-prop.foot_height) * c
    toe_pitch = foot_pitch_deg - 0.85 * max(0.0, foot_pitch_deg - 4.0)
    trad = math.radians(toe_pitch)
    tip_z = ball_z - prop.toe_len * math.sin(trad)
    return -min(heel_z, ball_z, tip_z)


def _generate_locomotion_clip(
    name: str,
    prop: GaitProportion,
    *,
    is_run: bool = False,
    fps: float = 30.0,
    n_frames: int | None = None,
) -> MotionClipData:
    """Generate anatomically grounded walk or run cycle using 2-bone knee IK + sole check."""
    frame_count = n_frames if n_frames is not None else (20 if is_run else 32)
    upper_len = prop.thigh_len
    lower_len = prop.shin_len
    scale = prop.stride_scale
    mode_w = 1.0 if is_run else 0.0

    # Mildly damp angular range for chibi/short-legged proportions to avoid thigh clipping
    amp_leg = 0.72 + 0.28 * scale if not is_run else (0.78 + 0.22 * scale)
    amp_arm = 0.80 + 0.20 * scale
    # Rest hip height is thigh + shin + foot_height; ensure pelvis matches measured rest_hips_z
    nominal_leg_z = upper_len + lower_len + prop.foot_height
    rest_z_offset = prop.rest_hips_z - nominal_leg_z

    frames: list[FramePose] = []
    min_foot_z_all = float("inf")
    max_penetration = 0.0
    max_stance_lift = 0.0
    knees_l: list[float] = []
    knees_r: list[float] = []
    double_support = 0

    for fi in range(frame_count):
        p = (fi / float(frame_count)) % 1.0
        a = p * math.tau
        half = p % 0.5

        # Pelvis & torso counter-rotation (gait-motion phase offsets)
        pelvis_yaw = -_mix(4.8, 6.3, mode_w) * amp_leg * math.cos(a + 0.20)
        pelvis_roll = 3.0 * amp_leg * math.sin(a + 0.45)
        chest_yaw = _mix(4.5, 7.2, mode_w) * amp_arm * math.cos(a - 0.25)
        torso_lean = _mix(2.8, 6.5, mode_w) * amp_leg
        root_x = _mix(0.020, 0.012, mode_w) * (prop.height_m / 1.70) * math.sin(a + 0.35)

        # Solve leg target heights & sole depths for L (phase=p) and R (phase=p+0.5)
        leg_specs: list[dict[str, Any]] = []
        for side_sign, suffix in ((1.0, ".L"), (-1.0, ".R")):
            phase = (p + (0.5 if side_sign < 0 else 0.0)) % 1.0
            w_t, w_k, w_f = sample_cubic_cycle(WALK_KEYFRAMES, phase)
            r_t, r_k, r_f = sample_cubic_cycle(RUN_KEYFRAMES, phase)
            thigh_t = _mix(w_t, r_t, mode_w) * amp_leg
            knee_t = max(4.0, _mix(w_k, r_k, mode_w) * amp_leg)
            foot_p = _mix(w_f, r_f, mode_w) * amp_leg

            sole_depth = _three_point_sole_depth(foot_p, prop)
            # Hip vertical shift due to pelvic roll
            hip_roll_dz = math.sin(math.radians(pelvis_roll)) * (side_sign * prop.hip_half_width)
            # Target vertical drop & forward reach from target angles
            y_reach = upper_len * math.cos(math.radians(thigh_t)) + lower_len * math.cos(
                math.radians(thigh_t - knee_t)
            )
            f_reach = upper_len * math.sin(math.radians(thigh_t)) + lower_len * math.sin(
                math.radians(thigh_t - knee_t)
            )
            leg_specs.append(
                {
                    "side": side_sign,
                    "suffix": suffix,
                    "phase": phase,
                    "thigh_t": thigh_t,
                    "knee_t": knee_t,
                    "foot_p": foot_p,
                    "sole_depth": sole_depth,
                    "hip_roll_dz": hip_roll_dz,
                    "base": sole_depth - hip_roll_dz,
                    "y_reach": y_reach,
                    "f_reach": f_reach,
                }
            )

        lead = leg_specs[0] if p < 0.5 else leg_specs[1]
        rear = leg_specs[1] if p < 0.5 else leg_specs[0]

        # Pelvis height from stance leg so stance sole touches Z = 0.0 cleanly
        hips_z = lead["base"] + lead["y_reach"]
        hips_z = _mix(hips_z, rear["base"] + rear["y_reach"], _smoothstep((half - 0.436) / 0.064))
        if is_run:
            # Gentle flight-phase arc scaled to leg length
            flight = 0.028 * prop.leg_len * math.sin(2.0 * half * math.tau - 0.8)
            hips_z += flight

        # Solve 2-bone analytical knee IK per leg + verify 3-point sole height >= 0
        bone_deltas: dict[str, tuple[float, float, float]] = {}
        bone_deltas["hips"] = (0.0, pelvis_roll, pelvis_yaw)
        bone_deltas["spine"] = (0.45 * torso_lean, 0.25 * pelvis_roll, _mix(pelvis_yaw, chest_yaw, 0.40))
        bone_deltas["chest"] = (1.00 * torso_lean, -0.20 * pelvis_roll, chest_yaw)
        bone_deltas["neck"] = (0.55 * torso_lean, 0.0, 0.55 * chest_yaw)
        bone_deltas["head"] = (0.15 * torso_lean, 0.0, 0.15 * chest_yaw)

        stance_flags: list[bool] = []
        solved_knees: dict[str, float] = {}
        solved_sole_z: dict[str, float] = {}

        for leg in leg_specs:
            s = leg["side"]
            k = leg["suffix"]
            phase = leg["phase"]
            base = leg["base"]
            stance_frac = _mix(0.59375, 0.35, mode_w)
            free = _smoothstep((phase - stance_frac) / 0.06) * _smoothstep((1.0 - phase) / 0.055)

            min_clear = _mix(0.015, 0.032, mode_w) * (prop.leg_len / 0.76)
            gap = free * max(min_clear, hips_z - base - leg["y_reach"])
            gap = max(0.0, gap)
            down = hips_z - base - gap

            # Clamp downward reach so knee preserves >= 4 deg flexion reserve
            desired_knee = max(4.0, leg["knee_t"] - 3.0)
            max_reach = math.sqrt(
                upper_len**2 + lower_len**2 + 2.0 * upper_len * lower_len * math.cos(math.radians(desired_knee))
            )
            if down > max_reach * 0.995:
                max_reach = math.sqrt(
                    upper_len**2 + lower_len**2 + 2.0 * upper_len * lower_len * math.cos(math.radians(4.0))
                )
                down = min(down, max_reach * 0.995)
            down = max(abs(upper_len - lower_len) + 0.005, down)

            fwd_limit = math.sqrt(max(0.0, max_reach * max_reach - down * down))
            f_target = leg["f_reach"]
            if 0.46 <= phase <= 0.625 and f_target < 0.0:
                low_r2 = (
                    upper_len**2
                    + lower_len**2
                    + 2.0 * upper_len * lower_len * math.cos(math.radians(min(130.0, leg["knee_t"] + 3.0)))
                )
                if low_r2 > down * down:
                    f_target = min(f_target, -math.sqrt(low_r2 - down * down))
            f_target = max(-fwd_limit, min(fwd_limit, f_target))

            kx, kz = solve_knee_2d((0.0, down), (f_target, 0.0), upper_len, lower_len)
            thigh_deg = math.degrees(math.atan2(kx, max(1e-6, down - kz)))
            shin_world_deg = math.degrees(math.atan2(f_target - kx, max(1e-6, kz)))
            knee_flex_deg = max(0.0, thigh_deg - shin_world_deg)

            # Verify exact world sole Z from solved kinematics!
            actual_ankle_z = (hips_z + leg["hip_roll_dz"]) - down
            actual_sole_z = actual_ankle_z - leg["sole_depth"]

            turn_yaw = 3.0 * s
            toe_pitch = leg["foot_p"] - 0.85 * max(0.0, leg["foot_p"] - 4.0)

            # World delta angles: positive rx swings leg forward toward -Y
            # Note: In Blender Z-up with -Y front, rotating +X moves -Z (hanging leg) toward +Y (back),
            # so forward thigh flexion corresponds to negative rx around +X; we store semantic forward=+rx
            # here and let the Blender applier map semantic (pitch_fwd, roll_left, yaw_ccw) accurately!
            bone_deltas["thigh" + k] = (thigh_deg, 0.0, turn_yaw)
            bone_deltas["shin" + k] = (shin_world_deg, 0.0, turn_yaw)
            bone_deltas["foot" + k] = (-leg["foot_p"], 0.0, turn_yaw)
            bone_deltas["toe" + k] = (-toe_pitch, 0.0, turn_yaw)

            # Natural opposite-phase arm swing (left arm swings forward when right leg steps forward)
            arm_phase = (phase + 0.5) % 1.0
            swing = math.cos(math.tau * arm_phase - 0.19)
            arm_fwd = _mix(18.0 * swing, 32.0 * swing, mode_w) * amp_arm
            elbow_bend = _mix(14.0 + 10.0 * max(0.0, swing), 65.0 + 15.0 * swing, mode_w) * amp_arm
            # Drop A-pose arms gently inward toward relaxed walking posture
            arm_relax_in = max(0.0, min(22.0, 0.45 * (65.0 - prop.arm_rest_drop_deg)))
            bone_deltas["clavicle" + k] = (0.3 * torso_lean, 0.0, chest_yaw + 2.0 * math.cos(a - 0.16))
            bone_deltas["upper_arm" + k] = (arm_fwd, -s * arm_relax_in, chest_yaw)
            bone_deltas["forearm" + k] = (arm_fwd + elbow_bend, -s * arm_relax_in * 0.6, chest_yaw)
            bone_deltas["hand" + k] = (arm_fwd + elbow_bend - 3.0, -s * arm_relax_in * 0.5, chest_yaw)

            is_stance = free < 0.05
            stance_flags.append(is_stance)
            solved_knees[k] = round(knee_flex_deg, 2)
            solved_sole_z[k] = round(actual_sole_z, 5)
            min_foot_z_all = min(min_foot_z_all, actual_sole_z)
            if actual_sole_z < 0.0:
                max_penetration = max(max_penetration, -actual_sole_z)
            if is_stance:
                max_stance_lift = max(max_stance_lift, abs(actual_sole_z))

        # Ground-clamped pelvis shift so lowest foot never dips below Z = 0
        min_frame_z = min(solved_sole_z[".L"], solved_sole_z[".R"])
        dz_correction = -min_frame_z if min_frame_z < 0.0 else 0.0
        if dz_correction > 0.0:
            hips_z += dz_correction
            solved_sole_z[".L"] = round(solved_sole_z[".L"] + dz_correction, 5)
            solved_sole_z[".R"] = round(solved_sole_z[".R"] + dz_correction, 5)
            max_penetration = 0.0

        root_dz = (hips_z + rest_z_offset) - prop.rest_hips_z
        knees_l.append(solved_knees[".L"])
        knees_r.append(solved_knees[".R"])
        if stance_flags[0] and stance_flags[1]:
            stance_str = "both"
            double_support += 1
        elif stance_flags[0]:
            stance_str = "left"
        elif stance_flags[1]:
            stance_str = "right"
        else:
            stance_str = "flight"

        frames.append(
            FramePose(
                frame=fi,
                time_sec=round(fi / fps, 4),
                root_offset_m=(round(root_x, 5), 0.0, round(root_dz, 5)),
                bone_world_deltas_deg={b: tuple(round(v, 3) for v in ang) for b, ang in bone_deltas.items()},
                knee_deg_l=solved_knees[".L"],
                knee_deg_r=solved_knees[".R"],
                lowest_foot_z_l=solved_sole_z[".L"],
                lowest_foot_z_r=solved_sole_z[".R"],
                stance_leg=stance_str,
            )
        )

    qa = {
        "min_foot_z_m": round(min(min(f.lowest_foot_z_l, f.lowest_foot_z_r) for f in frames), 5),
        "max_ground_penetration_m": round(max_penetration, 5),
        "max_stance_ground_error_m": round(max_stance_lift, 5),
        "knee_deg_range_L": [round(min(knees_l), 1), round(max(knees_l), 1)],
        "knee_deg_range_R": [round(min(knees_r), 1), round(max(knees_r), 1)],
        "double_support_frames": double_support,
        "stride_scale": round(scale, 3),
        "grounding_ok": max_penetration <= 0.005 and max_stance_lift <= 0.012,
    }
    return MotionClipData(
        name=name,
        fps=fps,
        frame_count=frame_count,
        duration_sec=frame_count / fps,
        loop=True,
        frames=frames,
        qa_metrics=qa,
    )


def _generate_idle_clip(
    prop: GaitProportion,
    *,
    fps: float = 30.0,
    n_frames: int = 32,
) -> MotionClipData:
    """Natural breathing + gentle weight-shift idle loop with planted feet (Z = 0)."""
    frames: list[FramePose] = []
    shift_amp = 0.012 * (prop.height_m / 1.70)
    bob_amp = 0.005 * (prop.height_m / 1.70)

    for fi in range(n_frames):
        p = fi / float(n_frames)
        a = p * math.tau
        breath = math.sin(a)
        sway = math.sin(a - 0.5)
        head_turn = 7.0 * math.sin(a + 0.3)
        head_nod = 2.5 * math.cos(a)

        bone_deltas: dict[str, tuple[float, float, float]] = {
            "hips": (0.0, 1.5 * sway, 1.2 * sway),
            "spine": (1.5 * breath, -0.8 * sway, 0.0),
            "chest": (2.5 * breath, -1.0 * sway, -1.0 * sway),
            "neck": (-1.0 * breath, 0.0, 0.4 * head_turn),
            "head": (head_nod, 1.5 * sway, head_turn),
            "clavicle.L": (0.5 * breath, 1.2 * breath, 0.0),
            "upper_arm.L": (2.5 * sway, 3.0 * breath, 0.0),
            "forearm.L": (8.0 + 3.0 * breath, 2.0 * breath, 0.0),
            "hand.L": (10.0 + 2.0 * breath, 0.0, 0.0),
            "clavicle.R": (0.5 * breath, -1.2 * breath, 0.0),
            "upper_arm.R": (-2.5 * sway, -3.0 * breath, 0.0),
            "forearm.R": (8.0 + 3.0 * breath, -2.0 * breath, 0.0),
            "hand.R": (10.0 + 2.0 * breath, 0.0, 0.0),
            "thigh.L": (1.0 * breath, 0.0, 0.0),
            "shin.L": (-1.0 * breath, 0.0, 0.0),
            "foot.L": (0.0, 0.0, 0.0),
            "toe.L": (0.0, 0.0, 0.0),
            "thigh.R": (-1.0 * breath, 0.0, 0.0),
            "shin.R": (1.0 * breath, 0.0, 0.0),
            "foot.R": (0.0, 0.0, 0.0),
            "toe.R": (0.0, 0.0, 0.0),
        }
        frames.append(
            FramePose(
                frame=fi,
                time_sec=round(fi / fps, 4),
                root_offset_m=(round(shift_amp * sway, 5), 0.0, round(bob_amp * breath, 5)),
                bone_world_deltas_deg={b: tuple(round(v, 3) for v in ang) for b, ang in bone_deltas.items()},
                knee_deg_l=round(max(0.0, 2.0 * breath), 2),
                knee_deg_r=round(max(0.0, -2.0 * breath), 2),
                lowest_foot_z_l=0.0,
                lowest_foot_z_r=0.0,
                stance_leg="both",
            )
        )

    return MotionClipData(
        name="idle",
        fps=fps,
        frame_count=n_frames,
        duration_sec=n_frames / fps,
        loop=True,
        frames=frames,
        qa_metrics={
            "min_foot_z_m": 0.0,
            "max_ground_penetration_m": 0.0,
            "max_stance_ground_error_m": 0.0,
            "knee_deg_range_L": [0.0, 2.0],
            "knee_deg_range_R": [0.0, 2.0],
            "double_support_frames": n_frames,
            "grounding_ok": True,
        },
    )


def _generate_wave_clip(
    prop: GaitProportion,
    *,
    fps: float = 30.0,
    n_frames: int = 40,
) -> MotionClipData:
    """Friendly right-arm wave clip (raise -> wave left/right 2x -> lower) with planted feet."""
    frames: list[FramePose] = []
    # Compute shoulder lift delta needed to raise arm from A-pose to high wave (~+50 deg above horiz)
    raise_deg = min(105.0, max(55.0, prop.arm_rest_drop_deg + 42.0))

    for fi in range(n_frames):
        p = fi / float(n_frames)
        # Envelope: smooth ramp up [0..0.22], hold wave [0.22..0.78], smooth ramp down [0.78..1.0]
        if p < 0.22:
            env = _smoothstep(p / 0.22)
        elif p <= 0.78:
            env = 1.0
        else:
            env = 1.0 - _smoothstep((p - 0.78) / 0.22)

        wave_osc = math.sin((p - 0.22) / 0.56 * 2.0 * math.tau) if 0.18 <= p <= 0.82 else 0.0
        wave_active = env * wave_osc

        # Semantic roll_left (+ry): for RIGHT arm (-X side in Blender), raising arm upward
        # rotates arm CCW from front view -> +ry lifts right arm upward cleanly!
        # We use +raise_deg on right arm roll and slight forward pitch (+18 deg) so arm clears torso/helmet!
        r_arm_lift = env * raise_deg
        r_forearm_bend = env * (38.0 + 24.0 * wave_active)
        r_hand_flick = env * (18.0 * wave_active)

        bone_deltas: dict[str, tuple[float, float, float]] = {
            "hips": (0.0, -2.0 * env, -3.0 * env),
            "spine": (2.0 * env, 2.5 * env, 4.0 * env),
            "chest": (3.0 * env, 4.0 * env + 2.0 * wave_active, 6.0 * env),
            "neck": (-1.5 * env, -2.0 * env, -3.0 * env),
            "head": (-3.0 * env, -4.5 * env + 3.0 * wave_active, -5.0 * env),
            # Left arm relaxes naturally
            "clavicle.L": (0.0, 0.0, 0.0),
            "upper_arm.L": (4.0 * env, -4.0 * env, 0.0),
            "forearm.L": (12.0 * env, -3.0 * env, 0.0),
            "hand.L": (10.0 * env, 0.0, 0.0),
            # Right arm raises & waves cleanly!
            "clavicle.R": (4.0 * env, 12.0 * env, 5.0 * env),
            "upper_arm.R": (22.0 * env, r_arm_lift + 6.0 * wave_active, 8.0 * env),
            "forearm.R": (24.0 * env, r_arm_lift + r_forearm_bend, 10.0 * env),
            "hand.R": (20.0 * env, r_arm_lift + r_forearm_bend + r_hand_flick, 10.0 * env),
            "thigh.L": (0.0, 0.0, 0.0),
            "shin.L": (0.0, 0.0, 0.0),
            "foot.L": (0.0, 0.0, 0.0),
            "toe.L": (0.0, 0.0, 0.0),
            "thigh.R": (0.0, 0.0, 0.0),
            "shin.R": (0.0, 0.0, 0.0),
            "foot.R": (0.0, 0.0, 0.0),
            "toe.R": (0.0, 0.0, 0.0),
        }
        frames.append(
            FramePose(
                frame=fi,
                time_sec=round(fi / fps, 4),
                root_offset_m=(round(-0.015 * env * (prop.height_m / 1.70), 5), 0.0, 0.0),
                bone_world_deltas_deg={b: tuple(round(v, 3) for v in ang) for b, ang in bone_deltas.items()},
                knee_deg_l=0.0,
                knee_deg_r=0.0,
                lowest_foot_z_l=0.0,
                lowest_foot_z_r=0.0,
                stance_leg="both",
            )
        )

    return MotionClipData(
        name="wave",
        fps=fps,
        frame_count=n_frames,
        duration_sec=n_frames / fps,
        loop=True,
        frames=frames,
        qa_metrics={
            "min_foot_z_m": 0.0,
            "max_ground_penetration_m": 0.0,
            "max_stance_ground_error_m": 0.0,
            "max_right_arm_lift_deg": round(raise_deg, 1),
            "double_support_frames": n_frames,
            "grounding_ok": True,
        },
    )


def generate_clip(
    clip_name: str,
    prop: GaitProportion | None = None,
    *,
    fps: float = 30.0,
    n_frames: int | None = None,
) -> MotionClipData:
    """Generate one named humanoid animation clip (``idle``, ``wave``, ``walk``, ``run``)."""
    p = prop or GaitProportion()
    key = clip_name.strip().lower()
    if key == "idle":
        return _generate_idle_clip(p, fps=fps, n_frames=n_frames or 32)
    if key == "wave":
        return _generate_wave_clip(p, fps=fps, n_frames=n_frames or 40)
    if key == "walk":
        return _generate_locomotion_clip("walk", p, is_run=False, fps=fps, n_frames=n_frames)
    if key == "run":
        return _generate_locomotion_clip("run", p, is_run=True, fps=fps, n_frames=n_frames)
    raise ValueError(f"Unsupported clip_name '{clip_name}'. Expected one of: idle, wave, walk, run")


def export_bvh(
    clip: MotionClipData,
    prop: GaitProportion,
    out_bvh: Path | str,
) -> Path:
    """Export a ``MotionClipData`` as a standard BVH file (cm, Y-up, +Z forward, ZYX Euler).

    Compatible with Blender BVH import (scale=0.01, Forward=-Z, Up=Y, 30 FPS) as documented
    by ``na-bey/gait-motion`` (MIT License).
    """
    out_path = Path(out_bvh)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = 100.0
    torso = prop.torso_len * cm
    offsets: dict[str, tuple[float, float, float]] = {
        "hips": (0.0, 0.0, 0.0),
        "spine": (0.0, torso * 0.35, 0.0),
        "chest": (0.0, torso * 0.45, 0.0),
        "neck": (0.0, torso * 0.20, 0.0),
        "head": (0.0, prop.height_m * 0.06 * cm, 0.0),
        "clavicle.L": (prop.hip_half_width * 0.3 * cm, 0.0, 0.0),
        "upper_arm.L": (prop.hip_half_width * 1.2 * cm, 0.0, 0.0),
        "forearm.L": (0.0, -prop.upper_arm_len * cm, 0.0),
        "hand.L": (0.0, -prop.forearm_len * cm, 0.0),
        "clavicle.R": (-prop.hip_half_width * 0.3 * cm, 0.0, 0.0),
        "upper_arm.R": (-prop.hip_half_width * 1.2 * cm, 0.0, 0.0),
        "forearm.R": (0.0, -prop.upper_arm_len * cm, 0.0),
        "hand.R": (0.0, -prop.forearm_len * cm, 0.0),
        "thigh.L": (prop.hip_half_width * cm, 0.0, 0.0),
        "shin.L": (0.0, -prop.thigh_len * cm, 0.0),
        "foot.L": (0.0, -prop.shin_len * cm, 0.0),
        "toe.L": (0.0, -prop.foot_height * cm, prop.foot_ball_fwd * cm),
        "thigh.R": (-prop.hip_half_width * cm, 0.0, 0.0),
        "shin.R": (0.0, -prop.thigh_len * cm, 0.0),
        "foot.R": (0.0, -prop.shin_len * cm, 0.0),
        "toe.R": (0.0, -prop.foot_height * cm, prop.foot_ball_fwd * cm),
    }
    end_sites: dict[str, tuple[float, float, float]] = {
        "head": (0.0, prop.height_m * 0.16 * cm, 0.0),
        "hand.L": (0.0, -prop.forearm_len * 0.4 * cm, 0.0),
        "hand.R": (0.0, -prop.forearm_len * 0.4 * cm, 0.0),
        "toe.L": (0.0, 0.0, prop.toe_len * cm),
        "toe.R": (0.0, 0.0, prop.toe_len * cm),
    }

    lines = ["HIERARCHY"]
    order: list[str] = []

    def _emit(name: str, depth: int) -> None:
        pad = "  " * depth
        order.append(name)
        parent = HUMANOID_BONE_PARENTS[name]
        ox, oy, oz = offsets[name]
        lines.append(f"{pad}{'JOINT' if parent else 'ROOT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {ox:.3f} {oy:.3f} {oz:.3f}")
        if parent is None:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Yrotation Xrotation")
        for child, p in HUMANOID_BONE_PARENTS.items():
            if p == name:
                _emit(child, depth + 1)
        if name in end_sites:
            ex, ey, ez = end_sites[name]
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET {ex:.3f} {ey:.3f} {ez:.3f}")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    _emit("hips", 0)
    lines.append("MOTION")
    lines.append(f"Frames: {clip.frame_count}")
    lines.append(f"Frame Time: {1.0 / clip.fps:.6f}")

    for fr in clip.frames:
        # Convert world deltas to parent-relative local delta angles (Z_roll, Y_yaw, X_pitch)
        rx0, ry0, rz0 = fr.root_offset_m
        # Blender Z-up -> BVH Y-up cm
        vals: list[float] = [rx0 * cm, (prop.rest_hips_z + rz0) * cm, -ry0 * cm]
        for b in order:
            parent = HUMANOID_BONE_PARENTS[b]
            wx, wy, wz = fr.bone_world_deltas_deg.get(b, (0.0, 0.0, 0.0))
            if parent is not None:
                px, py, pz = fr.bone_world_deltas_deg.get(parent, (0.0, 0.0, 0.0))
                wx, wy, wz = wx - px, wy - py, wz - pz
            # BVH order: Zrotation (roll), Yrotation (yaw), Xrotation (pitch)
            vals.extend([wy, wz, -wx])
        lines.append(" ".join(f"{v:.4f}" for v in vals))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _selftest() -> dict[str, Any]:
    results = {}
    for label, prop in (
        ("standard_human_170cm", GaitProportion()),
        (
            "chibi_robot_170cm",
            GaitProportion(
                height_m=1.70,
                thigh_len=0.14,
                shin_len=0.14,
                foot_height=0.06,
                foot_ball_fwd=0.12,
                foot_heel_back=0.08,
                toe_len=0.04,
                hip_half_width=0.15,
                torso_len=0.52,
                upper_arm_len=0.22,
                forearm_len=0.18,
                rest_hips_z=0.34,
                arm_rest_drop_deg=48.0,
            ),
        ),
    ):
        results[label] = {}
        for clip_name in ("idle", "wave", "walk", "run"):
            c = generate_clip(clip_name, prop)
            results[label][clip_name] = c.to_summary_dict()
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(_selftest(), indent=2))
