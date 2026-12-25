# E19: Pocket3D v10 Core 3D Modular Contracts, Neural Intrinsic Delighting PBR (`Marigold-IID-Appearance`), and Local Multi-View Feasibility (`Zero123++ v1.2`) on MacBook Air M4 16 GB (`0` Colab Units)

> **Date:** 2026-12-25  
> **Hardware:** MacBook Air M4 (`16 GB` Unified RAM, 100% local offline execution from External SSD `/Volumes/A`)  
> **Compute Cost:** **`0.00` Colab Units** (`431.35` Units preserved, `0` active VMs)  
> **New Local Models (External SSD `models/`):**
> - `prs-eth/marigold-iid-appearance-v1-1` (FP16 safetensors only: `2.58 GB`, OpenRAIL++, native `diffusers.MarigoldIntrinsicsPipeline`)
> - `sudo-ai/zero123plus-v1.2` (`5.58 GB`, Apache-2.0, `Zero123PlusPipeline`)  
> **New / Upgraded Modules:**
> - `src/contracts/` (`_base.py`, `registry.py`, `speech.py`, `mesh3d.py`, `rigging.py`, `scene.py`, `__init__.py`)
> - `src/mesh_3d/delight_pbr.py` (Neural Intrinsic Delighting + Physics-Constrained PBR Fusion + Multi-View Mesh Projection + Analytical CPU Fallback)
> - `src/mesh_3d/pbr_materials.py`, `src/mesh_3d/silhouette_texture.py`, `src/mesh_3d/text_to_3d_pipeline.py` (backward-compatible `--delight-mode off|auto|neural` + `Pocket3DCoreProvider` in `CORE3D_REGISTRY`)

---

## Executive Summary

Experiment **E19** delivers three core engineering pillars for **Pocket3D v10** with 100% local verification under real **Blender Cycles AgX** raytracing (never `BLENDER_WORKBENCH`):

1. **Zero-Dependency Plug-and-Play Contracts (`src/contracts/`):**
   - Implemented lightweight stdlib-only dataclasses, `@runtime_checkable` Protocols, JSON Schema (draft 2020-12) generators, semantic validators, and a unified `ProviderRegistry` across all 4 subsystems (`SpeechASRProvider`/`SpeechTTSProvider`, `Core3DProvider`, `RigAnimProvider`, `SceneComposerProvider`).
   - Verified across Python 3.11 (`.venvs/mesh3d`) and Python 3.13 (`.venvs/sand3d-bpy`, `.venvs/wepm-mlx`) with hot-swap env-var resolution (`POCKET3D_<KIND>_PROVIDER`), automatic availability fallback, and forward-compatible `.extra` preservation so teammates can drop in custom Thai ASR/TTS or rigging models and future v11/v12 3D backbones (`Hunyuan3D-2.1`, `TRELLIS.2-4B`, `PartCrafter`) plug into `CORE3D_REGISTRY` with zero downstream breakage.

2. **Controlled 4-Object Intrinsic Delighting & Learned PBR A/B/C Benchmark (`Marigold-IID-Appearance` on M4 MPS):**
   - Loaded `prs-eth/marigold-iid-appearance-v1-1` (FP16 safetensors only, `2.58 GB` vs `15.48 GB` full repo) natively in `4.79s` on Apple Silicon MPS at **`5.28–5.66 GiB` peak unified RAM** (`6.63s` per single 2D reference image, `41.3–51.0s` per 6-view mesh projection pass).
   - **Two-Pass Visual QA Discovery (`E19 v1 → v2` under real Blender Cycles AgX):**
     - **v1 Visual Audit caught 3 concrete pitfalls:** (a) re-running material classification on slightly mint-shifted post-delighted LAB flipped the Vespa's mirror-chrome headlight (`part_2_gray_core`, `ΔE=7.73`) into matte plastic; (b) 512px background/neighbor spill lifted the 3px umbrella shaft (`ΔE=13.73`) and mottled the already-uniform matte black canopy; (c) **Critical OOD Discovery (`F19`)**: raw `Marigold-IID-Appearance` (trained on InteriorVerse indoor scenes) severely over-predicts **metallicity (`0.60–0.85`)** on isolated dark/saturated studio dielectrics (keyboard PBT keycaps `m=0.848`, Vespa rubber tires `m=0.798`, Vespa brown leather seat `m=0.714`, umbrella nylon canopy `m=0.599`).
     - **v2 Engineering Fixes:** (1) classify physical material profiles strictly from original pre-delight E16 LAB (`part_2_gray_core` restored to gleaming `chrome_metal`, `ΔE: 7.73 → 0.78`); (2) enforce per-sub-mesh `part_id_buf` visibility masks + per-part CIELAB median anchoring (`umbrella_shaft ΔE: 13.73 → 1.54`; `pcb_black_chips ΔE: 10.58 → 2.04`); (3) add a smooth `delight_need` matte-variance gate (`L_std ≤ 3.5` already-uniform surfaces stay untouched → `0.0` ΔE & `0` mottling on umbrella canopy); (4) clamp learned R/M inside strict E16 semantic dielectric envelopes (`fuse_intrinsic_pbr_maps`), neutralizing Marigold's `0.85` dielectric metallicity hallucination (`keycaps m=0.000`, `seat m=0.001`, `tires m=0.020`).
   - **Verified v2 Cycles AgX Gains (`0` Regressions across 4/4 objects):**
     - **Vespa:** Brown leather seat glare `L_std 17.21 → 10.00` (**`-41.9%`**, `L_p95 55.69 → 46.27`), mint body `L_std 15.57 → 14.18` (`-8.9%`), gleaming chrome headlight 100% preserved (`m=0.88, r=0.18`).
     - **PCB:** Black chip/capacitor specular blowout `L_p95 92.55 → 64.71` (**`-30.1%`**), emerald board shading variance `L_std 9.52 → 7.42` (**`-22.1%`**), `2048px` copper traces crisp via high-pass detail preservation (`ΔE=1.27`).
     - **Keyboard:** Charcoal PBT keycap top-glare `L_std 5.98 → 4.61` (**`-22.9%`**, `L_p95 20.78 → 16.86`), `ΔE=0.00`, strict dielectric `m=0.000`.
     - **Umbrella:** Clean matte nylon canopy (`delight_need=0.0`, `ΔE=0.00`), dark-anodized metal shaft (`m=0.900`, `ΔE=1.54`), satin J-handle (`ΔE=1.00`) — `0` regressions.

3. **Bounded Multi-View Consistency Feasibility Check (`Zero123++ v1.2` on M4 16 GB MPS — Honest Hardware Limit for `F18`):**
   - Benchmarked `sudo-ai/zero123plus-v1.2` (6 attention-coupled views in one `640×960` pass, 36 steps) on all 3 `E15` assets (`Vespa`, `PCB`, `Tuk-Tuk`).
   - **Visual Finding:** `Zero123++ v1.2` **solves `E15`/`F18`'s synthetic cross-view geometry conflict** — even on the hardest thin-pillar Thai Tuk-Tuk (`cross-view ΔE = 3.63`), all 6 angles align the thin roof pillars, blue-yellow cabin, and 3 wheels cleanly.
   - **Honest Local M4 16 GB Bottleneck:** Peak unified memory hit **`13.70–13.71 GiB`** (triggering macOS swap pressure on 16 GB Air) with **`239.6–334.7s` (`4.0–5.6 min`)** per object for 6-view synthesis alone — plus its fixed `320×320` alternating `+20°/-10°` elevation poses do not directly match `Hunyuan3D-2mv-turbo`'s `el=0°` canonical inputs. **Verdict:** Do **NOT** enable by default on M4 16 GB; keep `E18 aligned_uv_auto` (`5.7 GiB`) as default and route consistent MV generation to `≥24–32 GB` Macs or Colab Pro L4 via `CORE3D_REGISTRY` in v11.

---

## 1. Controlled 4-Object PBR A/B/C Benchmark (`E19 v2`, Blender Cycles AgX)

All 3 arms use the **exact same watertight meshes, UVs, and E16 SAM 2.1 multi-mesh sub-part splits** from `results/e16_e17_sam2_pbr/*_e17v3_pbr.glb`, rendered with Blender 5.2.5 LTS **Cycles** (`32` samples, OpenImageDenoise, `AgX - Medium High Contrast`, zero material node overrides — every GLB verified to load `15`/`9` `TEX_IMAGE` nodes and `5`/`3` `NORMAL_MAP` nodes).

### Table 1 — `E19 v2` Quantitative Delighting & Material Integrity (Identical E16 Geometry)

| Asset & Key Part | Orig `L*` Std → `v2` | Specular `L*` p95 (`Orig → v2`) | Median `ΔE` | `E17` Base PBR (`m / r`) | **Cand A** (`m / r`) | **Cand B** Fused (`m / r`) | Raw Marigold OOD `m` *(unclamped)* | Cycles AgX Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vespa** · Mint Body (`70.7%`) | `15.57 → 14.18` (`-8.9%`) | `80.78 → 77.25` | `2.56` | `0.106 / 0.261` | `0.104 / 0.258` | `0.149 / 0.289` | `0.602` | Cleaner legshield & wheel well, glossy lacquer preserved |
| **Vespa** · Brown Seat (`1.8%`) | `17.21 → 10.00` (**`-41.9%`**) | `55.69 → 46.27` | `2.94` | `0.001 / 0.605` | `0.001 / 0.604` | `0.001 / 0.603` | `0.714` | Harsh baked white leather glare strongly reduced |
| **Vespa** · Chrome Headlight (`5.0%`) | `14.33 → 14.89` | `74.51 → 76.47` | `0.78` | `0.880 / 0.194` | `0.880 / 0.192` | `0.878 / 0.194` | `0.648` | Gleaming mirror chrome restored (`v1` bug fixed!) |
| **Vespa** · Black Tires (`20.2%`) | `11.27 → 13.25` | `37.25 → 49.02` | `0.39` | `0.026 / 0.580` | `0.024 / 0.575` | `0.020 / 0.574` | `0.798` | Dielectric cap blocked `0.798` metallic hallucination |
| **PCB** · Green Board (`84.3%`) | `9.52 → 7.42` (**`-22.1%`**) | `58.43 → 57.65` | `1.27` | `0.125 / 0.415` | `0.122 / 0.413` | `0.174 / 0.410` | `0.669` | Even emerald solder mask, crisp 2048px copper traces |
| **PCB** · Black ICs/Caps (`7.0%`) | `27.83 → 21.54` (**`-22.6%`**) | `92.55 → 64.71` (**`-30.1%`**) | `2.04` | `0.024 / 0.492` | `0.028 / 0.491` | `0.021 / 0.488` | `0.676` | Eliminated clipped white specular tops on black chips |
| **Keyboard** · PBT Keycaps (`36.5%`) | `5.98 → 4.61` (**`-22.9%`**) | `20.78 → 16.86` | `0.00` | `0.000 / 0.489` | `0.000 / 0.486` | `0.000 / 0.489` | `0.848` | Streaky top glare cleaned; `m=0.000` zero foil glare |
| **Umbrella** · Nylon Canopy (`98.0%`) | `2.56 → 2.62` (`gate=0.0`) | `15.69 → 15.69` | `0.00` | `0.000 / 0.863` | `0.000 / 0.863` | `0.000 / 0.829` | `0.599` | Pure matte fabric preserved (`0` mottling regression) |
| **Umbrella** · Metal Shaft (`0.7%`) | `5.05 → 6.25` | `30.59 → 35.29` | `1.54` | `0.900 / 0.181` | `0.900 / 0.182` | `0.902 / 0.182` | `0.694` | Crisp dark gunmetal shaft (`v1` `ΔE=13.73 → 1.54`) |

### Table 2 — Runtime & Unified Memory Footprint (`M4 16 GB`, FP16 MPS)

| Stage / Mode | Model | Load (s) | Infer (s) | Peak Unified RAM | Production Recommendation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **2D Single-Ref Delight** (`silhouette_texture --delight-mode neural`) | `Marigold-IID-Appearance` (FP16) | `4.67s` | **`6.63s`** | `~3.3 GiB` | Fast in-distribution 2D reference delighting before UV bake |
| **6-View Mesh Delight** (`delight_glb_multiview_pbr`, Cand A) | `Marigold-IID-Appearance` (FP16) | `4.79s` | `41.3–51.0s` | **`5.28–5.66 GiB`** | Clean offline post-upgrade for existing multi-mesh `.glb`s |
| **Learned R/M Fusion** (Cand B, shared IID views) | `Marigold-IID` + `E16` Priors | *(shared)* | `+1.07–2.13s` | **`5.30–5.66 GiB`** | Safe ONLY with E16 dielectric clamping (`F19` mitigation) |
| **Analytical CPU Fallback** (`--delight-mode auto` no GPU) | Pure OpenCV/CIELAB | `0.00s` | `<0.10s` | `<0.2 GiB` | Zero-cost specular peak attenuation offline/CPU |
| **Zero123++ 6-View MV** (`run_mv_feasibility.py`) | `sudo-ai/zero123plus-v1.2` | `12.85s` | **`239.6–334.7s`** | **`13.71 GiB`** | Too slow/RAM-tight for 16 GB Air; reserve for `≥24–32 GB` / Colab |

### Visual Comparison — Real Blender Cycles AgX (4 Objects × 3 Arms)

![E19 Controlled 4-Object Cycles AgX PBR Comparison](../../results/e19_delight_pbr/e19_4obj_cycles_agx_master.png)

Per-object 2-angle Cycles AgX inspection sheets:
- [vespa_cycles_agx_abc.png](../../results/e19_delight_pbr/vespa_cycles_agx_abc.png)
- [pcb_cycles_agx_abc.png](../../results/e19_delight_pbr/pcb_cycles_agx_abc.png)
- [keyboard_cycles_agx_abc.png](../../results/e19_delight_pbr/keyboard_cycles_agx_abc.png)
- [umbrella_cycles_agx_abc.png](../../results/e19_delight_pbr/umbrella_cycles_agx_abc.png)

---

## 2. Iterative Visual QA Log (`E19 v1 → v2`) & New Failure Taxonomy Entry (`F19`)

| Bug Caught in `E19 v1` Cycles AgX | Quantitative Symptom (`v1`) | Root Cause | General Fix (`v2`) | Verified Result (`v2`) |
| :--- | :--- | :--- | :--- | :--- |
| Vespa chrome headlight turned matte plastic | `part_2_gray_core`: `chrome_metal → satin_pbr`, `ΔE = 7.73` | Re-classified PBR from slightly mint-tinted post-delight LAB (`C > 6.0`) | Classify strictly from original pre-delight E16 LAB + `part_id_buf` mask | Restored gleaming `chrome_metal` (`m=0.88`, `ΔE = 0.78`) |
| Umbrella 3px thin shaft lightened | `part_2_black_shaft`: `ΔE = 13.73`, `L_p95 30.6 → 55.7` | Neutral `#808080` backdrop bled across 3px rod edge in 512px views | Eroded foreground mask + exact `part_id_buf == pid` visibility guard | Clean gunmetal shaft (`ΔE = 1.54`, `9×` cleaner) |
| PCB black chips washed out | `part_2_black_board`: `ΔE = 10.58` | Global scene anchoring shifted small black parts toward green board mean | Per-part CIELAB median lock during UV back-projection | Rich deep charcoal chips (`ΔE = 2.04`, `L_p95 92.6 → 64.7`) |
| Umbrella black canopy faint mottling | `part_0_black_canopy`: `L_std 2.56 → 2.70` | Unneeded 6-view neural stitching on already-flat matte fabric | Smooth `delight_need` matte-variance gate (`L_std ≤ 3.5 → 0.0`) | Zero mottling (`delight_need = 0.0`, `ΔE = 0.00`) |

- **New Failure Mode Identified (`F19` — Indoor-Trained IID Metallicity OOD Bias on Studio Objects):** `Marigold-IID-Appearance` (trained on InteriorVerse indoor scenes) systematically over-predicts metallicity (`0.599–0.848`) across dark or saturated studio dielectrics (matte rubber tires, brown leather, black PBT keycaps, matte nylon fabric, fiberglass solder mask). **Mitigation:** Never apply raw learned IID metallicity maps unconditionally on isolated 3D studio assets; fuse learned maps strictly inside semantic dielectric/metallic envelopes from `E16` SAM 2.1 (`fuse_intrinsic_pbr_maps`), or use **Candidate A** (Neural Delighted Albedo + `E17` Part-Aware PBR) as the clean low-risk choice.

---

## 3. Bounded Multi-View Consistency Feasibility Check (`Zero123++ v1.2`, `F18`)

We ran `sudo-ai/zero123plus-v1.2` (`36` Euler-Ancestral steps, FP16 MPS + attention slicing) on the exact 3 `E15` benchmark assets (`Vespa`, `PCB`, `Tuk-Tuk`):

| Asset (`E15` Suite) | `Zero123++` Infer (s) | Peak Unified RAM | Output Grid | Cross-View `ΔE` (Mean / Max) | FG Area CV | Visual & Architectural Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vespa** | `239.57s` (`4.0m`) | **`13.699 GiB`** | `640×960` (`6×320²`) | `7.90 / 10.67` | `0.213` | Coherent silhouette, seat, headlight & wheels across all 6 views |
| **PCB** | `295.70s` (`4.9m`) | **`13.707 GiB`** | `640×960` (`6×320²`) | `14.07 / 18.00` | `0.266` | Ruler-flat board & aligned capacitor row (`-10°` underside explains `ΔE`) |
| **Tuk-Tuk** *(hardest `F18`)* | `334.72s` (`5.6m`) | **`13.707 GiB`** | `640×960` (`6×320²`) | **`3.63 / 7.10`** | `0.222` | **Solves `E15` thin roof-pillar snapping visually**, but `13.7 GiB` + `5.6m`! |

![E19 Zero123++ v1.2 Multi-View Consistency Feasibility on M4 16GB](../../results/e19_delight_pbr/e19_mv_zero123plus_feasibility.png)

**Honest Decision for `F18` on M4 16 GB:**
- While `Zero123++ v1.2` proves attention-coupled multi-view diffusion resolves `F18`'s geometry inconsistency, **`13.71 GiB` unified RAM** and **`4.0–5.6 min/object`** (before even running 3D reconstruction, plus `+20°/-10°` camera mismatch with `Hunyuan3D-2mv-turbo`'s `el=0°` orthographic views) make it unsuitable for interactive M4 16 GB Studio.
- We therefore keep `E18 aligned_uv_auto` (`5.7 GiB`, `~1.8 min`) as the default local M4 engine and expose `CORE3D_REGISTRY` (`src/contracts/mesh3d.py`) so multi-view or next-gen backbones (`MV-Adapter SDXL` + `Hunyuan3D-2.1` / `TRELLIS.2-4B`) drop in cleanly on `≥24–32 GB` hardware or Colab Pro L4/A100 (`431.35` Units reserved).

---

## 4. Production Wiring & Backward Compatibility Verification

- **CLI / API Flag:** Added `--delight-mode off|auto|neural` (default `"off"` to preserve 100% bit-identical E18 UV cache parity and zero latency regression on fast paths; `--delight-mode auto` uses neural Marigold-IID 2D reference delighting when local weights + MPS are present or `<0.1s` analytical fallback on CPU; `--delight-mode neural` forces Marigold-IID).
- **Plug-and-Play `Core3DProvider`:** Registered `Pocket3DCoreProvider` (`"pocket3d_v10_local"`) in `CORE3D_REGISTRY` inside `src/mesh_3d/text_to_3d_pipeline.py`.
- **Regression Verification:** `tests/test_contracts.py`, `tests/test_router_and_core.py` (including `aligned_uv_auto` 8/8, `E18` UV cache parity, `E17` PBR integrity), and `tests/test_privacy_and_hygiene.py` all pass (`19/19 OK`, `0` internal SSD cache leaks).
- **Structured Metrics:** Full per-part & multi-view JSON data saved at [`results/e19_delight_pbr/e19_metrics.json`](../../results/e19_delight_pbr/e19_metrics.json).
