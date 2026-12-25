# Experiment E22 — Zero-CUDA Auto-Rigging, Multi-Mesh Prop Articulation & Anatomical Humanoid Motion (`Pocket3D v10`, Track 3)

> **Date:** 2026-12-25 · **Hardware:** MacBook Air M4 16 GB (`0` CUDA GPUs, `0.00` Colab Units) · **Engine:** Blender `5.2.5 LTS` Headless (`.venvs/sand3d-bpy`) + Pure-Python `gait_motion_bridge.py`  
> **Contract:** [`src/contracts/rigging.py`](../../src/contracts/rigging.py) (`RigAnimProvider`, `RIG_REGISTRY`) · **Metrics JSON:** [`results/e22_rigging/e22_metrics.json`](../../results/e22_rigging/e22_metrics.json)  
> **Starter Kit v3:** [`Team_Starter_Kit/Update2/`](../../Team_Starter_Kit/Update2/README.md)

---

## 1. Executive Summary & Scientific Motivation

State-of-the-art 2025 neural auto-riggers (**UniRig** SIGGRAPH'25 [MIT], **MagicArticulate** CVPR'25 [Apache-2.0], **Puppeteer** NeurIPS'25 [Apache-2.0], **Make-It-Animatable** CVPR'25 [MIT/Apache-2.0], **RigAnything** SIGGRAPH TOG'25 [Adobe Research Non-Commercial]) all depend on CUDA-only operators (`spconv`, `torch_scatter`, `torch_cluster`, `flash-attn`, `pytorch3d`) and therefore cannot run natively on Apple Silicon M4 without a CUDA GPU.

**E22 solves this cleanly via a Plug-and-Play Dual Strategy:**
1. **Zero-CUDA Local Auto-Rigging Baseline on M4 (100% Local, `1–5s/asset`):**
   - **Innovation #1 — SAM 2.1 Multi-Mesh → Articulated Prop Auto-Rigger ([`src/mesh_3d/auto_rig_prop.py`](../../src/mesh_3d/auto_rig_prop.py)):** Converts `E12`/`E16`/`E17` Multi-Mesh PBR `.glb` assets (`Umbrella`, `Wooden Box`, `Vespa`, `Keyboard`) into hierarchical `root` + per-part armatures with exact computed geometric pivots/hinges/axes, rigid `1.0` per-part weights (`0` NaN, `0` unweighted, `0.0` weight sum error), and multi-clip animations (`articulate_demo`, `idle`).
   - **Innovation #2 — Proportional A-Pose Humanoid Auto-Rigger + `gait-motion` Bridge ([`src/mesh_3d/auto_rig_humanoid.py`](../../src/mesh_3d/auto_rig_humanoid.py) + [`src/mesh_3d/gait_motion_bridge.py`](../../src/mesh_3d/gait_motion_bridge.py)):** Infers 21 anatomical bone joints from horizontal cross-section slices (working automatically on both stylized/chibi characters like `v95_robot_hero_th` and realistic 1.70m humans), binds via UV-preserving Blender Automatic Heat Weights (`100%` raw coverage + region-aware bleed cleanup + nearest-bone fallback + max-4 glTF influence normalization), drives biomechanically grounded `idle`, `wave`, and `walk` clips using analytical 2-bone knee IK and 3-point sole grounding adapted from **`na-bey/gait-motion` (MIT License)**, and enforces real evaluated-mesh foot grounding (`eval_mesh_min_z == 0.0000 m`).
2. **Seamless Teammate Plug-and-Play Handoff ([`Team_Starter_Kit/Update2/`](../../Team_Starter_Kit/Update2/README.md)):**
   - Every local rigger implements `RigAnimProvider` and registers in `RIG_REGISTRY` (`local_auto_rigger` [default], `local_humanoid_autorig`, `local_prop_articulator`) with transparent cross-venv dispatch from `.venvs/mesh3d` (Python 3.11) → `.venvs/sand3d-bpy` (Python 3.13).
   - Packages `v9.8/v10` Multi-Mesh PBR `.glb`/`.fbx` samples, [`TEAM_IO_CONTRACT_V3.md`](../../Team_Starter_Kit/Update2/TEAM_IO_CONTRACT_V3.md), a ready-to-run Colab Free T4 notebook ([`03_Colab_Free_T4_UniRig_MagicArticulate_Template.ipynb`](../../Team_Starter_Kit/Update2/01_colab_free_t4/03_Colab_Free_T4_UniRig_MagicArticulate_Template.ipynb)), and [`unirig_external_provider.py`](../../Team_Starter_Kit/Update2/03_track3_plug_and_play_rigging/unirig_external_provider.py) so Teammate Track 3 can hot-swap `UniRig` / `MagicArticulate` / `Mixamo` via `POCKET3D_RIG_PROVIDER=unirig_external` with zero edits to Core 3D or Studio UI.

---

## 2. Quantitative Results (`6/6` Assets Rigged, `100%` glTF Skins + Animations + FBX)

All numbers below are programmatically extracted from verified glTF 2.0 binary chunks and Blender depsgraph evaluations in [`results/e22_rigging/e22_metrics.json`](../../results/e22_rigging/e22_metrics.json).

### Table 1 — Innovation #1: Zero-CUDA Multi-Mesh Prop Auto-Rigging (`local_prop_articulator`)

| Asset | Archetype | Bones | Mesh Verts / Faces | Rigid `1.0` Weights | NaN / Unweighted | Max Weight Err | Split Seam Edges | glTF Skins / Joints / Skinned Prims | Exported Clips | FBX | Time |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|---:|
| **Umbrella** (`umbrella_e17v3_pbr`) | `umbrella` | 4 | 37,772 / 54,998 | Yes | 0 / 0 | `0.0` | 0 | `1` / `4` / `3/3` | `articulate_demo`, `idle` | Yes | `2.95s` |
| **Wooden Box** (`e12_box_th_best`) | `hinged_box` | 3 | 42,972 / 55,775 | Yes | 0 / 0 | `0.0` | 770 | `1` / `3` / `2/2` | `articulate_demo`, `idle` | Yes | `4.84s` |
| **Vespa** (`vespa_e17v3_pbr`) | `vehicle` | 5 | 40,491 / 54,998 | Yes | 0 / 0 | `0.0` | 414 | `1` / `5` / `5/5` | `articulate_demo`, `idle` | Yes | `2.11s` |
| **Keyboard** (`keyboard_e17v3_pbr`) | `keyboard` | 4 | 43,804 / 54,995 | Yes | 0 / 0 | `0.0` | 0 | `1` / `4` / `3/3` | `articulate_demo`, `idle` | Yes | `1.07s` |

### Table 2 — Innovation #2: Proportional A-Pose Humanoid Auto-Rigging (`local_humanoid_autorig`)

| Character | Height / Crotch / Neck | Arm Drop | Bones | Heat Coverage | Bleed Cleaned | NaN / Unweighted / Err | Avg Inf/Vert | Clips + BVH | Walk Knee IK Range (L/R) | Eval Mesh `minZ` (Walk) | FBX | Time |
|---|---|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| **`v95_robot_hero_th`** (A-Pose) | `1.70m` / `0.198` / `0.530` | `43.2°` | 21 | `100.0%` | 1,058 | `0` / `0` / `0.0` | `2.56` | `idle`, `wave`, `walk` (3 BVH) | `[4.0°, 97.7°]` | `0.0000 m .. 0.0000 m` | Yes | `2.76s` |
| **`cute_robot_128`** (PocketVoxel v7) | `0.3309m` / `0.527` / `0.628` | `28.1°` | 21 | `100.0%` | 971 | `0` / `0` / `0.0` | `2.63` | `idle`, `wave`, `walk` (3 BVH) | `[5.0°, 62.0°]` | `-0.00009 m .. 0.0000 m` | Yes | `1.46s` |

> **Generalization Check (Realistic 1.70m Humanoid):** Running `detect_humanoid_landmarks(...)` on a synthetic 1.70m realistic A-Pose human point cloud (ground truth crotch `~0.47`, neck `~0.83`) detects `f_crotch = 0.465`, `f_neck = 0.834`, `arm_rest_drop_deg = 43.9°`, with `gait_motion_bridge` walk `max_stance_ground_error_m = 0.00162 m` and knee flexion `[5.0°, 62.0°]` (`grounding_ok = True`), proving zero hardcoding to chibi proportions.

---

## 3. Real Blender Cycles AgX Multi-Frame Visual Verification & Honest Iteration Log

Every rigged `.glb` was **re-imported from disk** into a fresh Blender `5.2.5 LTS` Cycles AgX studio scene (`16 spp`, OpenImageDenoise, shadow-catcher plinth, 3-point softbox lighting) and evaluated across 4 animation phases (`t = 0%, 25%, 50%, 75%`), plus 3D X-Ray bone-overlay renders (`bones_strip_cycles.png`).

![E22 Master Cycles AgX Multi-Frame Proof](../../results/e22_rigging/e22_rigging_master_cycles_agx.png)

Individual high-resolution strips & 3D bone overlays:
- Umbrella: [Beauty Strip](../../results/e22_rigging/props/umbrella/umbrella_motion_strip_cycles.png) · [3D Bone Overlay](../../results/e22_rigging/props/umbrella/umbrella_bones_strip_cycles.png)
- Wooden Box: [Beauty Strip](../../results/e22_rigging/props/box/box_motion_strip_cycles.png) · [3D Bone Overlay](../../results/e22_rigging/props/box/box_bones_strip_cycles.png)
- Vespa: [Beauty Strip](../../results/e22_rigging/props/vespa/vespa_motion_strip_cycles.png) · [3D Bone Overlay](../../results/e22_rigging/props/vespa/vespa_bones_strip_cycles.png)
- Robot Hero (`v95_robot_hero_th`): [Wave Strip](../../results/e22_rigging/humanoid/v95_robot_hero_th/v95_robot_wave_strip_cycles.png) · [Walk Strip](../../results/e22_rigging/humanoid/v95_robot_hero_th/v95_robot_walk_strip_cycles.png) · [Walk 3D Bone Overlay](../../results/e22_rigging/humanoid/v95_robot_hero_th/v95_robot_walk_bones_cycles.png)

### Honest Visual Findings & Iterative Engineering Fixes

1. **Blender 5.2 glTF Importer `Icosphere` & Slotted-Action Gotchas (Caught in v1):**
   - Blender's glTF importer inserts a hidden radius-`1.0m` custom bone-shape `Icosphere` inside collection `glTF_not_exported`, which initially distorted camera framing and reported `minZ = -1.0m`. Filtering `o.visible_get()` and excluding `glTF_not_exported` plus selecting clips via NLA track soloing / Blender 5.2 `action_slot` fixed framing and animation playback cleanly.
2. **Umbrella Shaft Gap (`v1 → v2`, Resolved):**
   - In v1, translating `shaft` vertically by `+3.2 cm` exceeded the `7 mm` overlap between `part_1_black_handle` and `part_2_black_shaft`, causing a visible gap at `t = 50%`.
   - Switching to zero-translation axial shaft elongation (`scale_y = 1.0 + 0.22 * open_env`) with matched canopy translation eliminated the gap completely (`0.0 mm` separation across all frames).
3. **Vespa Fused Single-Shell Wheel Tearing (`v1/v2 → v3`, Honest Finding & Principled Fix):**
   - Single-view Hunyuan3D shells (`vespa_e17v3_pbr.glb`) fuse front tires to the fork strut and hide the top of the rear wheel inside the solid rear cowling (our 360° angular completeness check measured `100.0%` front vs `83.3%` rear, and slicing wheels produced `414` split seam edges). Spinning cut-open fused wheel caps `90°–270°` exposed hollow shell cuts and dipped `minZ` to `-0.009 m`.
   - In v3, `auto_rig_prop.py` automatically checks `fused_wheel_shell = (split_seam_edges > 120)`: separated multi-part wheels retain full `360°` axle spin, while fused single-shell vehicles automatically switch to tear-free **Handlebar Steering (`±28°`) + Synchronized Cornering Bank/Lean (`±7°`) + Suspension Bounce** (`minZ = 0.000..+0.002 m`, zero tearing).
4. **Humanoid Landmark Crotch & RNA Vertex-Group Normalization (`v1 → v2`, Resolved):**
   - Hollow surface meshes have low vertex density in the central torso strip, which initially pushed `f_crotch` up to `0.446` on `v95_robot_hero_th`, and mutating `v.groups` while iterating RNA proxies left `max_weight_sum_err = 0.625`. Fixing central-gap detection and caching plain group IDs before removal achieved exact `f_crotch = 0.198`, `f_neck = 0.530`, `100%` heat coverage, `0.000000` weight sum error, and `0.0000 m` evaluated foot grounding across `idle`, `wave`, and `walk`.
5. **Honest Limitation on Non-A-Pose Voxel Meshes (`cute_robot_128`):**
   - While `cute_robot_128` passes all numerical skinning/grounding/glTF QA gates (`21` bones, `0` NaN, `minZ ≈ 0`), its greedy-meshed PocketVoxel v7 geometry welds rectangular arms directly flush against flat chest quads (non-A-pose), causing visible boxy shoulder creasing during a `90°` wave. This empirically confirms why `rig_ready_prep.py` canonical A-Pose generation (`v95_robot_hero_th`) is essential for artifact-free character deformation.

---

## 4. Wave 3 Upgrades — `E23 PartCrafter → E22 Rig` Bridge Proof & Unified `asset_quality_gate.py`

### 4.1 Zero-Code Bridge Proof (`PartCrafter` Native Multi-Part `.glb` → `RIG_REGISTRY`)
To verify Pocket3D's plug-and-play forward compatibility when Core 3D upgrades from v10 (`Hunyuan3D-2mini + SAM 2.1`) to v11 native part-level generators (`wgsxm/PartCrafter`, MIT), we fed `@track-a-3d`'s completed native 4-part `PartCrafter` Vespa (`results/e23_nextgen_3d/vespa/vespa_partcrafter_4p.glb`, `207,422` faces, `4` native sub-meshes) straight into `RIG_REGISTRY.get("local_prop_articulator")` with **zero code changes** to `auto_rig_prop.py` (outputs saved to `results/e22_rigging/partcrafter_bridge/`):

| Bridge Mode | Bones / Joint Names | Faces | Split Seam Edges | NaN / Unweighted / Err | glTF Skins / Joints / Skinned Prims | Clips | FBX | `min_y_m` | Time |
|---|---|---:|---:|---|---:|---|---|---:|---:|
| **Native Multi-Part MST (`generic_multipart`)** | `5` (`root`, `base`, `part_1_native_part_03`, `part_2_native_part_02`, `part_3_native_part_00`) | 207,422 | **`0`** | `0` / `0` / `0.0` | `1` / `5` / `4/4` | `articulate_demo`, `idle` | Yes | `+0.0000 m` | `4.81s` |
| **Auto Vehicle Mode (`auto → vehicle`)** | `5` (`root`, `chassis`, `wheel_front`, `wheel_rear`, `steering_handlebar`) | 207,422 | `984` | `0` / `0` / `0.0` | `1` / `5` / `4/4` | `articulate_demo`, `idle` | Yes | `+0.0000 m` | `8.72s` |

- **Honest Observation:** Native `PartCrafter` produced `4` clean watertight sub-meshes with **`0` split seam edges** under MST articulation (`base`: `102,323` verts, `native_part_03`: `774`, `native_part_02`: `578`, `native_part_00`: `6` — highly imbalanced part allocation from single-view 4-part inference), while `auto → vehicle` mode cleanly segmented front/rear wheels (`4,713` / `3,604` verts) and steering handlebar (`731` verts) and automatically triggered our fused-shell protection (`split_seam_edges = 984 > 120`) with `0` NaN weights and `validate() == []`.

### 4.2 Zero-CUDA 3D Asset Quality Gate CLI ([`src/eval/asset_quality_gate.py`](../../src/eval/asset_quality_gate.py))
Inspired by Tech Radar `hd2d-world-builder` (`audit-art` / `check-clearance`) and `AnyMachine` CI QA, we built a pure-Python stdlib binary glTF 2.0 quality gate CLI (0 Blender/PyTorch/NumPy deps, clean under `/tmp python -I` on Python 3.11 & 3.13) auditing mesh/face counts, full node-hierarchy world bounding boxes & `min_y_m` grounding, embedded PBR maps (`baseColor`, `metallicRoughness`, `normal`), glTF `skins`, finite `inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0` NaN/normalization checks, and positive-duration `animations`, exiting `0` (PASS) or `1` (FAIL) with a JSON receipt.

Running `asset_quality_gate.py` across all **13 v10 showcase & E22/bridge `.glb`s** ([`results/e22_rigging/asset_quality_gate_v10_report.json`](../../results/e22_rigging/asset_quality_gate_v10_report.json)):
- **Result:** **`13/13 PASSED`** (`10` rigged, `10` animated, `4` multi-map PBR textured, `0` NaN weights, `0` unweighted vertices).
- **Strict Gates Verified:**
  - `--require-rig --require-animation --grounding-tol 0.01` across all `8/8` E22 + `PartCrafter` bridge `.glb`s → **`8/8 PASSED` (`EXIT=0`)**, every standalone rigged asset strictly grounded at `min_y_m = +0.0000 m`.
  - `--require-pbr --grounding-tol 0.01` on `web/assets/v10_public/e19_umbrella_candB.glb` → **`1/1 PASSED` (`EXIT=0`)**.
  - Negative gate check (`--require-rig` on unrigged `e19_umbrella_candB.glb`) → cleanly rejected with **`EXIT=1`**.
  - Room dioramas (`e20_classroom_v2.glb`, `e20_library_v2.glb`) accurately report `min_y_m = -0.2212 m` matching their intentional architectural plinth depth below floor `Y = 0`.

---

## 5. Plug-and-Play Integration & Attribution

- **Contract Verification:** `local_auto_rigger`, `local_humanoid_autorig`, `local_prop_articulator`, and `unirig_external` all implement `contracts.rigging.RigAnimProvider`, validate cleanly (`artifact.validate() == []`), and hot-swap cleanly via `RIG_REGISTRY` / `POCKET3D_RIG_PROVIDER`.
- **Attribution & License Compliance:**
  - `src/mesh_3d/gait_motion_bridge.py` adapts the biomechanical phase tables, monotonic cubic Hermite cycle sampler, analytical 2-bone knee IK (`solve_knee`), and 3-point sole grounding formulation from **`na-bey/gait-motion`** (<https://github.com/na-bey/gait-motion>), **MIT License**, Copyright (c) 2026 Gait Motion contributors.
  - External neural auto-rigger templates in `Team_Starter_Kit/Update2/` reference **`VAST-AI-Research/UniRig`** (SIGGRAPH 2025, MIT License) and **`Seed3D/MagicArticulate`** (CVPR 2025, Apache-2.0).
