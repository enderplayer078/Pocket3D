# Experiments E13 & E14 — Thin-Structure Rescue (`F17`), Hi-Res 2048px UV & `Hunyuan3D-2mini (0.6B)` vs `2.0-turbo (1.1B)` Scaling Ablation on MacBook Air M4

- **Date:** 2026-12-20
- **Hardware:** 100% Local Apple MacBook Air M4 (16 GB Unified RAM, External SSD `/Volumes/A`) · **`0.00` Colab Compute Units** (`431.35` Units remaining · `0` active VMs)
- **Implementation:**
  - `src/mesh_3d/run_mesh_engine.py` — Shadow-Proof Thin-Structure Rescue (`u2net ∪ dark/chromatic studio foreground`), Safe Auto Flat-Base Ground-Leveling (`4°–52°`), Octree `320`, and offline `Hunyuan3D-2.0-turbo (1.1B)` (`--engine hunyuan3d_v2`)
  - `src/mesh_3d/silhouette_texture.py` — Micro-Dust-Only Component Filter (`>= 0.4%` structural parts preserved), Shadow-Proof Thin-Part Mask, `2048px` UV Atlas baking (`1.4–2.0s`)
  - `src/mesh_3d/text_to_3d_pipeline.py` — Calibrated SigLIP Margin Pre-3D Gate, `640px` Z-Image reference, `2048px` Multi-View UV, and dual engine support (`aligned_uv` default + `aligned_uv_v2` flagship option)
  - `src/studio/live_backend.py` & `live_generate_job.py` — Pocket3D v9.7 Live Studio wiring
- **Figure:** `results/figures/e13_e14_quality_benchmark.png`

---

## 1. Forensic Discovery of `F17` (Thin-Structure Amputation & Shadow-Slab Trap)

Live M4 user testing of `Pocket3D v9.6` on two unseen open-vocabulary objects (`"umbrella"` and `"keyboard"`, zero reference image) exposed **three concrete engineering bottlenecks** — proving that the underlying 2D/3D foundation was strong (`WePM-4B-v9-WiSE25` routed 100% accurately; `Z-Image-Turbo` generated crisp 9.5/10 references), while pipeline post-processing silently sabotaged geometry:

1. **Double Thin-Structure Killer (`F17` — Umbrella Shaft/Handle Amputation):**
   - On pure-white studio backdrops, `rembg (u2net)` erased **`55%–83%` of the thin black umbrella shaft & J-handle** (`2,054 → 925` px at `α > 15`; `2,054 → 352` px at `α > 170`).
   - Even when `Hunyuan3D-2mini` still reconstructed the full umbrella (`312 mm` tall, `3` components), `silhouette_texture.py`'s legacy noise filter (`if largest >= 70% faces: mesh = largest`) **amputated the entire lower shaft & handle**, shrinking height `312 mm → 128.7 mm` (`4.5/10`).
2. **Naive White-Key Cast-Shadow Regression (Caught by Real Visual QA!):**
   - Our first E13 prototype unioned `u2net` with naive `dist_to_white > 22`, which immediately restored the umbrella (`4.5 → 8.9/10`), **but pulled the keyboard's soft light-gray studio floor shadow into the foreground mask**, causing Hunyuan3D to sculpt a physical gray floor sheet under the keyboard (`5.8/10`) and fooling ground-leveling (`0.19°`).
   - **Shadow-Proof Fix:** Union `u2net` **strictly** with solid dark (`gray < 145`) OR clearly chromatic (`chroma > 20 & dist_bg > 30`) studio foreground — rescuing `1,764` umbrella handle pixels while rejecting 100% of neutral-gray studio cast shadows (`gray ~180–242, chroma < 12`).
3. **False-Reject Pre-3D SigLIP Gate & Tilted Flat-Bottomed Objects:**
   - Rigid `pos_cos >= 0.115` falsely rejected 9.5/10 detailed renders (`umbrella` `0.078 vs -0.004`, `keyboard` `0.095 vs -0.025`, `pcb` `0.078 vs 0.009` — massive `+0.07..+0.12` margins!), wasting ~150s per run regenerating images twice and triggering false `warn_ref_mismatch (C=0.55)` caps. Switching to a **Margin-Calibrated Gate** (`pos >= 0.065 & pos - neg >= 0.035`) fixes both latency and false warnings.
   - Safe **Auto Flat-Base Ground-Leveling** detects dominant downward underside planes (`>= 14%` surface area, tilted `4°–52°`) and aligns them flush to `Y=0` (snapping `keyboard` `38.28° → 0°` flat without ever tipping umbrellas or upright characters).

---

## 2. Controlled Head-to-Head Results (`E13` Pipeline vs `E14` Backbone Scaling on M4 16 GB)

All runs below used the **exact same 2D reference images** on MacBook Air M4 16 GB (`0` Colab Units) and were audited via real Blender Cycles 4-view renders:

| Object | Baseline `v9.6` (`2mini 0.6B`, old mask / Oct256 / UV1024) | **E13 Pipeline** (`2mini 0.6B` + Shadow-Proof + Leveling + Oct320 + UV2048) | **E14 Flagship** (`Hunyuan3D-2.0-turbo 1.1B` + E13 stack) | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Umbrella** (`ร่ม`) | `4.5 / 10` *(handle deleted)* | **`8.9 / 10`** (`+4.4`, `299mm`, `5.70 GiB`) | `8.3 / 10` *(lumpy canopy + shaft nub, `318mm`, `6.76 GiB`)* | **`2mini + E13`** |
| **Keyboard** (`คีย์บอร์ด`) | `6.4 / 10` *(38° tilt, soft keys)* | **`8.5 / 10`** (`+2.1`, auto-leveled `38.3°`, `44.8mm`, `5.69 GiB`) | `7.4 / 10` *(flat `42.8mm`, melted/fused inner keys, `6.17 GiB`)* | **`2mini + E13`** |
| **PCB** (`แผงวงจร`) | `8.2 / 10` *(wavy board, fused rear caps)* | `8.2 / 10` *(2mini baseline)* | **`9.1 / 10`** (`+0.9`, ruler-flat FR-4 + air-gapped caps, `6.17 GiB`) | **`2.0-turbo (1.1B)`** |
| **3-Object Mean** | **`6.37 / 10`** | **`8.53 / 10` (`+2.16`!)** | **`8.27 / 10`** | **`2mini + E13` (Default)** |

### Hardware Footprint Comparison on MacBook Air M4 16 GB (Apple Silicon MPS FP16)

| Backbone | Disk Size (`/Volumes/A`) | Cold Load | 5-Step Octree-320 Infer | UV 2048px Bake | Peak Unified RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Hunyuan3D-2mini-turbo` (`0.6B`) | `~2.1 GB` | **`45.3s`** | **`57.8s`** | `1.4–2.0s` (`11–20s` total UV) | **`5.69–5.70 GiB`** |
| `Hunyuan3D-2.0-turbo` (`1.1B`) | `5.34 GB` | `112.7s` | `59.7–83.5s` | `1.5–2.2s` (`15–22s` total UV) | **`6.17–6.76 GiB`** |

---

## 3. Core Scientific Conclusion (Why We Do Not Blindly Scale Parameters)

1. **Data-Centric Pipeline Fixes (`E13`, `+2.16` pts) Outperformed 1.8× Parameter Scaling (`E14`):** Fixing foreground mask amputation (`F17`), micro-dust filtering, underside ground-leveling, and upgrading to Octree `320` + `2048px` UV drove massive leaps (`Umbrella 4.5 → 8.9`, `Keyboard 6.4 → 8.5`) at **zero extra model weight and `5.7 GiB` RAM**.
2. **Newer Compact Distillation (`2mini`, March 2025) Beats Older Larger Turbo (`2.0-turbo`) on Smooth & Repetitive Geometry:** `2mini` delivered cleaner umbrella fabric and sharper separated keycap rows while loading `2.5×` faster.
3. **Selective Dual-Backbone Deployment (`Pocket3D v9.7`):** `Hunyuan3D-2.0-turbo (1.1B)` demonstrated clear superiority on rigid flat multi-component electronics (**`PCB 8.2 → 9.1/10`** — ruler-flat FR-4 planarity and individually separated electrolytic capacitors) at only `6.17 GiB` RAM. Therefore, `Pocket3D v9.7` ships **`Hunyuan3D-2mini + E13` as the fast default (`aligned_uv`)** and exposes **`Hunyuan3D-2.0-turbo (1.1B)` (`aligned_uv_v2`)** in Live Studio's engine selector for rigid electronics / precision props.
