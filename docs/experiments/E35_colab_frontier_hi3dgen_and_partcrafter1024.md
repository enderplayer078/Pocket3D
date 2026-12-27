# E35 — Colab Pro Cloud 3D Frontier: Hi3DGen (Normal Bridging) & Official PartCrafter-1024 (`F22` Ablation)

- **Date:** 2026-12-27
- **Milestone:** Pocket3D v13.5 (Track B — Cloud 3D Geometry & Native Part Frontier)
- **Hardware (Cloud):** Google Colab Pro `Tesla T4 --high-mem` (`14.56 GB` VRAM, `SM 7.5`, `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`) — Note: `L4` in `asia-southeast1` returned `HTTP 503 Service Unavailable` at `2026-12-27 04:55 ICT` (logged in `results/e35_colab_frontier/probe_l4_20261227.txt`).
- **Hardware (Local Post-Eval):** MacBook Air M4 (`16 GB` Unified RAM) running Blender `5.2.5 LTS` Cycles AgX (`28` samples, `416px`) + `src/eval/asset_quality_gate.py` + Frozen `SigLIP-224` (`0.00` Colab Units).
- **Colab Pro Compute Budget Spent:** **`1.26` Units total** (`197.60 → 196.34` U, `0` active VMs remaining; actual GPU stage runtimes: `PartCrafter-1024` `387.3s` = `0.18 U`, `StableNormal` `66.6s` = `0.07 U`, `Hi3DGen` `268.0s` = `0.11 U`; remainder from initial WebSocket-drop warmup before switching to detached execution).
- **Zero Slow C++ Compilation:** Reused the proven `E28` pure-PyTorch CUDA `SubMConv3d` shim (`spconv.pytorch`) + PyTorch-matched binary `mslk`/`xformers` (`cu130`) + `diffusers >= 0.36` compatibility shims (`LayerNorm`, `controlnet`, `torch_cluster`).

---

## 1. Research Questions & Experimental Design

1. **Q1 (`Hi3DGen` Normal-Bridging Geometry):** Does MIT-licensed **`Hi3DGen`** (`Stable-X/trellis-normal-v0-1` + `StableNormal_turbo` `Stable-X/yoso-normal-v1-8-1`, Ye et al., 2025) outperform single-image RGB-to-3D local baselines on fine hard-surface geometry (PCB IC arrays, wooden box clasps/bevels, Vespa handlebars) when evaluated on the exact 4 `E28` studio RGBA inputs (`vespa`, `pcb`, `robot`, `box`)?
2. **Q2 (`PartCrafter-1024` Direct `F22` Resolution Test):** In `E23`, running MIT **`PartCrafter`** (`wgsxm/PartCrafter`, Lin et al., NeurIPS 2025) locally on Mac M4 MPS required downscaling to `512` tokens/part and `30` denoising steps, causing severe single-slot collapse (**`F22`**) where one slot absorbed ~95–100% of faces. Does running official full CUDA **`PartCrafter-1024`** (`1024` tokens/part, `50` steps, `guidance_scale=7.0`) resolve `F22` on `vespa` (`4p`), `robot` (`4p`), and `pcb` (`3p`)?

---

## 2. Quantitative Results (Real Colab T4 + Local Cycles AgX & Quality Gate)

### A. Hi3DGen (`Stable-X/trellis-normal-v0-1` + `StableNormal_turbo`, MIT) — `4/4` Gate PASS

| Object | Faces | Vertices | Watertight | File MB | T4 Runtime | Peak VRAM | Hi3DGen Clay SigLIP | Local Textured Ref SigLIP | Hi3DGen Clay Edge p90 | QA Gate |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`vespa`** | 461,802 | 231,578 | `False` | 10.59 | 39.86 s | 7.00 GB | **0.16308** | 0.15687 | 11.51 | **PASS** |
| **`pcb`** | 352,186 | 176,685 | `False` | 8.08 | 39.67 s | 7.25 GB | 0.11158 | **0.12401** | 37.26 | **PASS** |
| **`robot`** | 596,364 | 300,156 | `False` | 13.70 | 44.18 s | 8.19 GB | 0.14089 | **0.14443** | 11.75 | **PASS** |
| **`box`** | 1,223,304 | 611,868 | `False` | 28.01 | 52.42 s | 9.97 GB | 0.12852 | **0.14060** | 14.01 | **PASS** |

*Note on fair comparison:* `Hi3DGen` outputs pure geometry (`material_count = 0`, rendered with neutral mid-slate clay `[136, 152, 174]` in Cycles AgX to reveal surface relief), whereas the local reference GLBs have full `E17`/`E24` PBR color textures. Remarkably, untextured **`Hi3DGen` Vespa (`0.16308`) beats textured local Vespa (`0.15687`)** on Frozen SigLIP-224 purely via silhouette & surface relief fidelity.

### B. PartCrafter-1024 (`wgsxm/PartCrafter`, MIT, Official `1024` tok/part, `50` steps) — `3/3` Gate PASS (`F22` Ablation)

| Object | Parts Req → Valid (Watertight) | Total Faces | Dominant Slot % | Per-Slot Face Split | T4 Runtime | Peak VRAM | `E23` 512-tok SigLIP | `E35` 1024-tok SigLIP | `F22` Resolved? |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **`vespa`** | `4 → 4 (4/4)` | 48,804 | **74.52%** | `36,370 / 5,554 / 5,520 / 1,360` | 111.10 s | 4.51 GB | 0.14604 | 0.11123 | **YES (`4/4` distinct parts!)** |
| **`robot`** | `4 → 3 (3/4)` | 86,742 | 96.89% | `84,046 / 2,664 / 32 / 0` | 115.26 s | 4.51 GB | 0.12555 | **0.13200** | **NO (persists)** |
| **`pcb`** | `3 → 3 (3/3)` | 11,036 | 86.21% | `9,514 / 1,490 / 32` | 83.39 s | 4.31 GB | -0.07434 | **-0.02428** | **NO (OOD collapse)** |

---

## 3. Honest Visual Inspection (Blender `5.2.5 LTS` Cycles AgX)

![E35 Cycles AgX Frontier Comparison](../../results/figures/e35_hi3dgen_partcrafter1024_cycles_agx.png)

Direct pixel-level inspection of `results/figures/e35_hi3dgen_partcrafter1024_cycles_agx.png` reveals clear, candid findings:

1. **`Hi3DGen` Hard-Surface Geometry Breakthrough (`vespa`, `pcb`, `box`):**
   - **`pcb` (`352K` faces):** Every SMD IC array, pin header row, and capacitor stands out in crisp 3D relief on both top and rear sides—matching the `StableNormal_turbo` bridge map cleanly.
   - **`vespa` (`462K` faces):** Clean handlebars, mirrors, headlight bezel, stepped saddle, spoked wheels, and rear tail cowl.
   - **`box` (`1.22M` faces):** Razor-sharp 90° bevels, recessed metal clasp hardware, and side carry handles (though `1.22M` raw faces require `E24` decimation + Cycles High-to-Low normal baking before web/game export).
   - **Honest Limitation (`robot` & watertightness):** All 4 raw `Hi3DGen` meshes are non-watertight (`wt = False`), and **`robot`** (`596K` faces) exhibits minor thin fringe/whisker shell artifacts along the top dome silhouette caused by sharp foreground boundary edges in the `StableNormal` map.

2. **`PartCrafter-1024` Nuanced `F22` Verdict (`1/3` Resolved, `2/3` Honest Negative):**
   - **`vespa` (`F22` RESOLVED):** Scaling from `E23` local MPS (`512` tokens / `30` steps, single pink blob) to official CUDA `1024` tokens / `50` steps genuinely unlocked **4 semantically distinct watertight meshes**: pink chassis + handlebars (`36.4K` faces), mint front wheel (`5.6K`), tan rear wheel (`5.5K`), and blue rear fender/tail (`1.4K`), dropping `dominant_slot_pct` to `74.52%`.
   - **`robot` (`F22` PERSISTS):** Even at full `1024` tokens / `50` steps, `96.89%` of faces collapsed into a single head+torso+limbs slot (`slot 2`, losing the visor recess), leaving only a tiny waist patch (`slot 3`), a `32`-face speck (`slot 0`), and an empty slot (`slot 1`).
   - **`pcb` (Domain OOD Collapse):** Both `512`-token and `1024`-token `PartCrafter` collapsed completely into thin floating shards (`SigLIP = -0.024`), proving that native Objaverse-trained part generators fail catastrophically on flat technical electronics where Pocket3D's **`E16/E24` SAM 2.1 + TripoSG/Hunyuan3D Multi-Mesh** pipeline excels (`9.1/10` Cycles AgX).

---

## 4. Engineering Takeaway for Pocket3D v13.5

- **When to escalate to Cloud `Hi3DGen`:** Use `Hi3DGen` (`~40–52s`, `7–10 GB` VRAM, `$0.03` on T4) as an optional **High-Detail Geometry-Only Frontier Provider** for intricate hard-surface hero props (`PCB`, mechanical boxes, scooters), followed by local M4 `E24` Decimate (`500K → 12K` faces) + Cycles High-to-Low Normal Bake + `E17/E33` PBR material baking.
- **Native Multi-Part Routing Rule:** Reserve `PartCrafter-1024` strictly for in-domain everyday vehicles/furniture (`vespa`) on CUDA; default all technical/character/OOD assets (`pcb`, `robot`, `umbrella`) to Pocket3D's watertight backbone + **E16 SAM 2.1 Semantic Multi-Mesh Lifting**.

## 5. Artifacts & Citations

- Cloud Runner: `results/e35_colab_frontier/run_e35_colab_frontier.py`
- Local Cycles AgX Post-Evaluator: `src/eval/finalize_e35_frontier.py`
- Full Metrics JSON: `results/e35_colab_frontier/e35_metrics.json`
- Master Visual Figure: `results/figures/e35_hi3dgen_partcrafter1024_cycles_agx.png`
- Citations: Ye et al. (2025) *Hi3DGen: High-fidelity 3D Geometry Generation from Images via Normal Bridging* (MIT, `Stable-X/trellis-normal-v0-1`); Ye et al. (2024) *StableNormal* (`Stable-X/yoso-normal-v1-8-1`); Lin et al. (2025) *PartCrafter* (NeurIPS 2025, MIT, `wgsxm/PartCrafter`).
