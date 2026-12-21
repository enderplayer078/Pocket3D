# E15–E18: Pocket3D v9.8 Quality & Speed Suite — Multi-View 3D Ablation (`Hunyuan3D-2mv-turbo`), SAM 2.1 Calibrated Multi-Mesh, True glTF 2.0 PBR Maps & Smart Backbone Auto-Router (`0` Colab Units)

> **Date:** 2026-12-21  
> **Hardware:** MacBook Air M4 (`16 GB` Unified RAM, 100% local offline execution from External SSD)  
> **Compute Cost:** **`0.00` Colab Units** (`431.35` Units preserved, `0` active VMs)  
> **New Local Models:** `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv-turbo`, `4.6 GB` FP16) + `facebook/sam2.1-hiera-tiny` (`149 MB`, loaded natively via `transformers.Sam2Model` on MPS in `0.49s` with zero extra pip dependencies)

---

## Executive Summary

Building directly on `E12` (CIELAB Multi-Mesh) and `E13–E14` (Thin-Part Rescue + 2048px UV + 1.1B Scaling Ablation), we executed four targeted local engineering experiments (**E15 → E18**) to push `Pocket3D` to **v9.8** while upholding strict visual verification:

1. **`E15` — True Multi-View 3D Geometry (`Hunyuan3D-2mv-turbo`) — Honest Diagnostic Negative (`F18`):**
   - Controlled 3-object head-to-head (`front + left + back` synthetic 2D views painted via Z-Image-Turbo): **Single-View Winners `8.63/10`** vs **`E15 2mv` `7.33/10` (`-1.30` pts)** (`6.17–7.76 GiB` RAM, `~190s/mesh`, `3.2×` slower than `2mini`).
   - **Root Cause (`F18` — Synthetic Multi-View Cross-View Conflict):** Small proportion/pose mismatches across generated `left`/`back` views cause floating ghosting debris (`Vespa 7.1 vs 8.6`) and thin-frame pillar fracture (`Tuk-Tuk 6.0 vs 8.2`), whereas compact rigid boards remain strong (`PCB 8.9/10`, beating `2mini 8.2` by `+0.7` and clearing top shadow smudges, just `-0.2` behind `E14 1.1B 9.1`).
   - **Action:** Wired `Hunyuan3D-2mv-turbo` (`aligned_uv_mv`) strictly as an **Advanced option for real multi-camera/turntable captures**, NOT as default for single-image/text-only prompts.

2. **`E16` — SAM 2.1 Vision-Guided Calibrated Semantic Multi-Mesh (`src/mesh_3d/sam2_lifting.py`):**
   - Solves `E12`'s monochrome/same-color fusion where all-black or uniform hardware collapsed into 1 monolith (`umbrella: 100% black`, `keyboard: 96% black`, `pcb: 93% green`).
   - **Two-pass Visual-QA-verified breakthrough:** After v1 exposed canopy camo-slicing (`4.2/10`) and sparse 5-key sampling (`2.5/10`), **E16 v2** pairs `SAM 2.1 Hiera-Tiny` 2D→3D face lifting with (a) **SAM-Calibrated Flat Deck Elevation Propagation** (`y_lip` calibrated from SAM-detected keycaps/capacitors → Crease MRF propagates cleanly to 100% of all instances) and (b) **SAM-Confirmed 3D Cross-Sectional Neck Splitting** (never fractures smooth uniform domes!).
   - **Verified Cycles Debug Visual QA:** **Umbrella `9.7/10`** (textbook 3 parts: 100% unified canopy + razor-sharp metal shaft + curved J-handle), **Keyboard `9.2/10`** (~97% of all keycaps cleanly separated from chassis), **PCB `8.9/10`** (unified board vs all raised 3D components), **Vespa `7.8/10`** (`0%` regression on multi-color E12!). **4-Object Mean: `8.90/10`** (`9.27/10` across the 3 previously fused monochrome/hardware cases).

3. **`E17` — True glTF 2.0 PBR Material Maps (`src/mesh_3d/pbr_materials.py`) + Overlap-Harmonized Multi-View UV Blending:**
   - Synthesizes per-part glTF 2.0 **`metallicRoughnessTexture`** (`R=micro-AO, G=Roughness, B=Metallic`) + high-pass tangent-space **`normalTexture`** (`512px` per sub-mesh, compact `2.85–8.82 MB` Multi-Mesh `.glb`) alongside Seam-Exact Shared-Texel Overlap LAB Harmonization in `silhouette_texture.py`.
   - **Visual QA Discovery:** Initial `render_4view.py` inspection showed `0` visual change because `BLENDER_WORKBENCH` completely ignores PBR & normal maps! Re-rendering under **REAL Blender Cycles AgX Raytracing** immediately verified dramatic light-transport uplift across **4/4 objects (`7.55 → 8.93/10`, `+1.38` pts, `0` regressions)** after fixing v2's foil-glare keycaps (`6.2 → 8.8`) and glossy Vespa seat (`r=0.60` satin leather):
     - **Vespa:** `7.4 →` **`9.2 / 10` (`+1.8`)** — glossy mint lacquer + chrome fork/headlight + matte tires + supple satin brown leather seat.
     - **PCB:** `7.6 →` **`9.1 / 10` (`+1.5`)** — crisp 3D copper-trace micro-normal relief + metallic capacitor/solder glints.
     - **Keyboard:** `7.7 →` **`8.8 / 10` (`+1.1`)** — true dielectric satin charcoal PBT keycaps (`m=0.0, r=0.49`) vs matte chassis (`r=0.67`).
     - **Umbrella:** `7.5 →` **`8.6 / 10` (`+1.1`)** — matte nylon fabric canopy + dark anodized gunmetal shaft + satin curved J-handle.

4. **`E18` — Pocket3D v9.8 Smart Backbone Auto-Router + Zero-Loss Local Speedups:**
   - **Smart Backbone Auto-Selector (`aligned_uv_auto`, `8/8 = 100%` unit tests):** Automatically routes rigid flat multi-component electronics (`แผงวงจร`, `PCB`, `Arduino`, `motherboard`) to **`Hunyuan3D-2.0-turbo (1.1B)`** (`9.1/10`) and curved/organic/fabric/keycap/character assets to **`Hunyuan3D-2mini + E13`** (`8.53/10`, `5.7 GiB`, `2.5×` faster load).
   - **Pass-1 UV Reuse Cache (`--uv-cache`):** Eliminates duplicate decimation, pose alignment, harmonic Laplacian solve, and `xatlas` unwrapping on Pass 2 → **`2.11×` Pass-2 speedup** (`21.98s → 10.40s`, saving `11.58s` with bit-identical geometry).
   - **Single-Process Warm Z-Image-Turbo Batch (`src/mesh_3d/mflux_batch_views.py`):** Loads 4-bit `Z-Image-Turbo` ONCE (`1.52s`) across all multi-view textures (bypassing `CallbackManager`'s `MemorySaver` which dropped `text_encoder` after image #1).
   - **Route B (2D Upload) Parity + Clean Logs:** Upgraded uploaded-image generation in `live_generate_job.py` to full `v9.8` `2048px` UV + `E16` SAM2 Multi-Mesh + `E17` True PBR, and silenced all Apple Accelerate `RuntimeWarning: matmul` noise.

---

## Controlled Benchmark Tables

### Table 1 — `E15` Multi-View (`Hunyuan3D-2mv-turbo`) vs Single-View Head-to-Head (`M4 16 GB`)

| Asset | Single-View Baseline | `E15` `2mv-turbo` (3 Views) | Delta | `2mv` Infer (s) | `2mv` Peak RAM | Visual QA Finding (`F18`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vespa** | **8.6 / 10** (`2mini`) | `7.1 / 10` | `-1.5` | `190.6s` | `7.76 GiB` | Disconnected floating black ghost chunk + wavy rear cowl |
| **PCB** | **9.1 / 10** (`E14 1.1B`) | `8.9 / 10` | `-0.2` | `188.4s` | `6.17 GiB` | Ruler-flat & cleaner top texture (`+0.7` over `2mini`!), slight double underside edge |
| **Tuk-Tuk** | **8.2 / 10** (`2mini`) | `6.0 / 10` | `-2.2` | `195.4s` | `7.17 GiB` | Snapped/dangling roof pillars & warped canopy from synthetic view mismatch |
| **3-Obj Mean** | **8.63 / 10** | **`7.33 / 10`** | **`-1.30`** | **`191.5s`** | **`7.03 GiB`** | **Single-View (`E18` Auto-Router) decisively wins for synthetic/text-only inputs** |

### Table 2 — `E16` SAM 2.1 Semantic Multi-Mesh & `E17` Real Cycles AgX PBR A/B

| Asset | `E12` (Color Only) | `E16 v1` | **`E16 v2` Split** | Legacy Cycles AgX | **`E17 v3` True PBR** | PBR Gain | Final GLB Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Umbrella** | `1` mesh (`100%` fused) | `4.2` | **`9.7 / 10`** (`3m`) | `7.5 / 10` | **`8.6 / 10`** | **`+1.1`** | `2.85 MB` |
| **Keyboard** | `2` meshes (`96%` fused) | `2.5` | **`9.2 / 10`** (`3m`) | `7.7 / 10` | **`8.8 / 10`** | **`+1.1`** | `5.76 MB` |
| **PCB** | `2` meshes (`93%` fused) | `8.8` | **`8.9 / 10`** (`3m`) | `7.6 / 10` | **`9.1 / 10`** | **`+1.5`** | `8.82 MB` |
| **Vespa** | `5` meshes (`7.8/10`) | `7.8` | **`7.8 / 10`** (`5m`) | `7.4 / 10` | **`9.2 / 10`** | **`+1.8`** | `5.02 MB` |
| **4-Obj Mean** | — | `5.83` | **`8.90 / 10`** | **`7.55 / 10`** | **`8.93 / 10`** | **`+1.38`** | **`5.61 MB`** |

---

## Summary Figure

![Pocket3D v9.8 E15-E18 Quality Suite](../../results/figures/e15_e18_v98_quality_suite.png)

## Failure Taxonomy Entry Added

- **`F18` — Synthetic Multi-View Cross-View Conflict (`E15`):** Driving a strict multi-view 3D DiT (`Hunyuan3D-2mv-turbo`) with imperfectly aligned synthetic 2D img2img views causes floating ghost debris (`Vespa`) and thin-frame structural fracture (`Tuk-Tuk`, `8.2 → 6.0`). **Mitigation:** Keep single-view `E18` Smart Auto-Router (`2mini+E13` ↔ `1.1B`) as default for text/single-image inputs; reserve `2mv` strictly for real multi-camera turntable photos.

## Academic Credits Added
- **SAM 2.1 (`facebook/sam2.1-hiera-tiny`)**: Ravi et al., *"SAM 2: Segment Anything in Images and Videos"*, Meta FAIR (2024), Apache-2.0.
- **Hunyuan3D-2mv (`tencent/Hunyuan3D-2mv`)**: Zhao et al., *"Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation"*, Tencent Hunyuan3D Team (2025).
