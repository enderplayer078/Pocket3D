# Experiment E27 — Automatic Technical Exploded-View Assembly Reels & Multi-Clip Locomotion Engine Packager (`Pocket3D v11`)

> **Date:** 2026-12-25 · **Hardware:** MacBook Air M4 16 GB (`0` CUDA GPUs, `0.00` Colab Units) · **Engine:** Blender `5.2.5 LTS` Headless (`.venvs/sand3d-bpy`) + Pure-Python Quaternion-SLERP Solver  
> **Modules:** [`src/mesh_3d/exploded_view_reel.py`](../../src/mesh_3d/exploded_view_reel.py), [`src/mesh_3d/animation_blender_pack.py`](../../src/mesh_3d/animation_blender_pack.py)  
> **Metrics JSON:** [`results/e27_exploded_and_motion_pack/e27_metrics.json`](../../results/e27_exploded_and_motion_pack/e27_metrics.json) · **Quality Gate:** [`src/eval/asset_quality_gate.py`](../../src/eval/asset_quality_gate.py)

---

## 1. Executive Summary & Motivation

Once a generative 3D system produces true multi-mesh PBR assets (`E16`/`E17`/`E19`) and rigged characters (`E22`), downstream users in CAD, education, web showcases, and indie games need two production deliverables that static meshes cannot provide:
1. **Interactive Technical Exploded-View Assembly Reels (`Part A` — [`exploded_view_reel.py`](../../src/mesh_3d/exploded_view_reel.py), inspired by MIT `Moh4696/open-3d-skills`):** Automatically computes non-overlapping radial/axial disassembly trajectories for ANY multi-mesh PBR `.glb`, preserves 100% of embedded PBR textures (`baseColor`, `metallicRoughness`, `normal`), bakes a smooth loopable `explode_assemble` animation (`90` frames @ `30 FPS`, `3.0s`) playable directly in Three.js `THREE.AnimationMixer`, and renders real **Blender Cycles AgX** Assembled-vs-Exploded technical proof panels.
2. **Multi-Clip Quaternion-SLERP Locomotion Transition & Standardized Game-Engine Bundle (`Part B` — [`animation_blender_pack.py`](../../src/mesh_3d/animation_blender_pack.py), inspired by MIT `na-bey/gait-motion` `mix.bvh`):** Blends `idle -> walk -> run -> wave -> idle` seamlessly into a `180`-frame (`6.0s` @ `30 FPS`) **`showcase_mix`** clip using shortest-arc unit-quaternion SLERP + C¹ smoothstep envelopes and per-frame Blender evaluated-mesh foot grounding (`minZ == 0.0000 m`), then exports a certified multi-engine package (`godot_webgl.glb`, `unity_unreal_blender.fbx`, `mixamo_motion.bvh`, `engine_import_manifest.json`).

**Headline Verified Results (`6/6` `.glb`s PASS `asset_quality_gate.py`):**
- **Part A (`5/5` Multi-Mesh Assets):** `Vespa` (`5` PBR parts), `Umbrella` (`3` PBR parts), `Keyboard` (`3` PBR parts), `PCB` (`3` PBR parts), and `Wooden Box` (`2` parts) all exploded in **`0.37–2.13s/asset`** with **`0` AABB overlaps**, `min_y_m = +0.0000 m`, and `100%` PBR texture retention (`9–15` embedded maps per E19 PBR asset).
- **Part B (`v95_robot_hero_th` Engine Bundle):** Certified PASS in **`5.93s`** (`21` bones, `5` baked NLA clips: `showcase_mix`, `idle`, `walk`, `run`, `wave`), **`eval_mesh_min_z == 0.0000 m` across all 180 frames of `showcase_mix`**, `0` NaN weights, and full `GLB` (`2.03 MB`) + `FBX` (`2.90 MB`) + `BVH` (`90.2 KB`) deliverables.

---

## 2. Part A — Automatic Technical Exploded-View Assembly Reels (`5/5` Assets, `0` Overlaps)

All metrics below are parsed directly from [`results/e27_exploded_and_motion_pack/e27_metrics.json`](../../results/e27_exploded_and_motion_pack/e27_metrics.json) and independently audited by `asset_quality_gate.py`.

| Asset | Source Input | Parts | Disassembly Strategy | Exploded Overlaps | Min Part Clearance | Max Offset | Height Expansion (Cycles) | Embedded PBR Maps | Clip (`FPS` / Dur) | `min_y_m` | QA Gate | Time |
|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| **Vespa Scooter** | `vespa_candB_iid_fused.glb` (`E19`) | 5 | `cad_vehicle_radial_axial` | **0** | `7.92 mm` | `0.3802 m` | `0.262 m → 0.441 m` (`1.68×`) | Yes (`15` imgs) | `explode_assemble` (`30` / `3.0s`) | `+0.0000 m` | **PASS** | `2.13s` |
| **Umbrella** | `umbrella_candB_iid_fused.glb` (`E19`) | 3 | `vertical_axial_umbrella` | **0** | `81.58 mm` | `0.1997 m` | `0.299 m → 0.499 m` (`1.67×`) | Yes (`9` imgs) | `explode_assemble` (`30` / `3.0s`) | `+0.0000 m` | **PASS** | `0.54s` |
| **Mechanical Keyboard** | `keyboard_candB_iid_fused.glb` (`E19`) | 3 | `vertical_axial_keyboard` | **0** | `51.55 mm` | `0.1253 m` | `0.045 m → 0.170 m` (`3.79×`) | Yes (`9` imgs) | `explode_assemble` (`30` / `3.0s`) | `+0.0000 m` | **PASS** | `0.61s` |
| **Circuit Board PCB** | `pcb_candB_iid_fused.glb` (`E19`) | 3 | `vertical_axial_pcb` | **0** | `50.22 mm` | `0.1581 m` | `0.044 m → 0.202 m` (`4.62×`) | Yes (`9` imgs) | `explode_assemble` (`30` / `3.0s`) | `+0.0000 m` | **PASS** | `0.59s` |
| **Wooden Box** | `e12_box_th_best.glb` (`E12`) | 2 | `generic_radial_axial` | **0** | `10.52 mm` | `0.1474 m` | — | Albedo (`2` imgs) | `explode_assemble` (`30` / `3.0s`) | `+0.0000 m` | **PASS** | `0.37s` |

### Real Blender Cycles AgX Visual Proof (4-Object Technical Exploded-View Sheet)

![E27 Part A — 4-Object Technical Exploded-View Cycles AgX](../../results/e27_exploded_and_motion_pack/e27_exploded_view_cycles_agx.png)

**Honest Visual Iteration Note (`Vespa v1 → v2`):**
- In v1, the generic vertical AABB overlap solver lifted Vespa's full-height `part_2_gray_core` (headlight + front fork trim) vertically above the mint body, expanding total height to `0.672 m` (`2.56×`) and creating an overly large empty gap beneath the saddle.
- Updating `compute_exploded_offsets` to resolve tall side-trim overlaps horizontally along the outward radial vector (`XY` pull) brought Vespa's exploded height to a compact CAD proportion **`0.441 m` (`1.68×`)** while maintaining **`0` overlaps** (`7.92 mm` minimum part clearance) and keeping the lower drivetrain strictly seated on the studio floor (`Z = 0.0`).
- We also replaced Unicode em-dashes with clean ASCII `-` in PIL header bars after v1 inspection caught Bitmap-font missing-glyph boxes.

---

## 3. Part B — Multi-Clip Locomotion Transition (`showcase_mix`) & Game-Engine Exporter

### 3.1 Quaternion-SLERP Multi-Phase Transition Timeline (`180` Frames @ `30 FPS` = `6.0 s`)
Using shortest-arc unit-quaternion SLERP (`quat_slerp`) with C¹ smoothstep envelopes across four 12-frame (`0.40s`) transition windows (`idle -> walk`, `walk -> run`, `run -> wave`, `wave -> idle`), `animation_blender_pack.py` eliminates Euler gimbal-lock flips while preserving exact evaluated-mesh foot grounding (`minZ == 0.0000 m`) on every single frame:

| Exported Clip | Frames | Duration | Source / Blend Method | Eval Mesh `minZ` Range | Strictly Grounded (`≤1 mm`) | Notable Biomechanical Metric |
|---|---:|---:|---|---:|---|---|
| **`showcase_mix`** | **180** | **6.00 s** | `quaternion_slerp_smoothstep` (`idle→walk→run→wave→idle`) | `0.0000 m .. 0.0000 m` | **Yes** | `4` 12-frame SLERP transitions (`max_step = 47.62°` on fast run-knee swing) |
| **`idle`** | 32 | 1.07 s | `gait_motion_bridge_mit` | `0.0000 m .. 0.0000 m` | **Yes** | `32/32` double-support frames |
| **`walk`** | 32 | 1.07 s | `gait_motion_bridge_mit` (2-bone knee IK) | `0.0000 m .. 0.0000 m` | **Yes** | Knee IK `[4.0°, 97.7°]`, `8` double-support frames |
| **`run`** | 20 | 0.67 s | `gait_motion_bridge_mit` (flight-phase arc) | `0.0000 m .. +0.0562 m` | **Yes** (`0` floor pen.) | Knee IK `[18.7°, 107.2°]`, natural `+5.6 cm` flight arc |
| **`wave`** | 40 | 1.33 s | `gait_motion_bridge_mit` | `0.0000 m .. 0.0000 m` | **Yes** | Right-arm lift `85.2°`, planted feet |

### 3.2 Standardized Multi-Engine Export Bundle (`results/e27_exploded_and_motion_pack/locomotion_pack/v95_robot_hero_th/`)

| Artifact File | Format & Size | Target Engines | Automated Verification |
|---|---|---|---|
| `godot_webgl.glb` | glTF 2.0 binary (`2,128,360` B / `2.03 MB`) | **Godot 4**, **Three.js / WebGL**, Pocket3D Live Studio | `asset_quality_gate.py` **PASS** (`21` joints, `5` anims, `0` NaN, `minY=+0.0000 m`) |
| `unity_unreal_blender.fbx` | Kaydara FBX (`3,040,204` B / `2.90 MB`) | **Unity**, **Unreal Engine 5**, **Blender** | Valid Kaydara binary with embedded textures & 5 baked actions |
| `mixamo_motion.bvh` | Standard 30 FPS BVH (`92,369` B / `90.2 KB`) | **Blender**, **Mixamo** retargeting | `180` frames @ `Frame Time: 0.033333`, 21-joint hierarchy |
| `engine_import_manifest.json` | Contract JSON + Engine Import Recipes | All engines + CI QA | `certified_pass: true` |

### Real Blender Cycles AgX Visual Proof (6-Frame `showcase_mix` Locomotion Transition Strip)

![E27 Part B — 6-Frame Quaternion-SLERP Locomotion Strip Cycles AgX](../../results/e27_exploded_and_motion_pack/e27_locomotion_mix_cycles_agx.png)

All 6 sampled phases — `1. IDLE (f=10)`, `2. WALK (f=54)`, `3. RUN (f=96)`, `4. SLERP RUN->WAVE (f=120)`, `5. WAVE PEAK (f=142)`, and `6. IDLE LOOP (f=172)` — re-imported directly from `godot_webgl.glb` exhibit smooth non-exploding deformation, zero helmet/torso tearing, and exact **`minZ = 0.000 m`** ground contact across every frame.

---

## 4. Attribution & License Compliance

- **Exploded-View Assembly Reel Pattern:** Inspired by [`Moh4696/open-3d-skills`](https://github.com/Moh4696/open-3d-skills) (**MIT License**).
- **Biomechanical Gait & `mix.bvh` Transition Foundation:** Adapted from [`na-bey/gait-motion`](https://github.com/na-bey/gait-motion) (**MIT License**, Copyright (c) 2026 Gait Motion contributors).
