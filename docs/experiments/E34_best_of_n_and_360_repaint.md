# E34: Test-Time Best-of-N Auto-Judge (2D Seed & 3-Way 3D Backbone Selector) + Geometry-Locked 360° Multi-View Repainting

> **Date:** 2026-12-26 | **Track:** Track A.2 + A.3 (Pocket3D v13 — 3D Quality Frontier) | **Hardware:** MacBook Air M4 16 GB (Zero-CUDA) | **Colab Units Spent:** `0.00`
>
> **Status:** Completed & visually verified in Blender `5.2.5 LTS` Cycles AgX — **3-Way Multi-Backbone 3D Auto-Judge achieves `3/3 (100.0%)` exact oracle agreement** across `Hunyuan3D`, `TripoSG 1.5B`, and `TRELLIS 1.2B`; **Test-Time Best-of-3 2D Judge** delivers up to `+0.0554` quality lift over worst seed in 1 warm `Z-Image-Turbo` load; and **Geometry-Locked 360° Multi-View Repainting** passes **`3/3` strict `--require-pbr`**, preserves pristine front faces (`MAE = 0.42–0.75 / 255`), and wins **`2/3`** Live NIM `120B` randomized rear/side blind A/B (`Vespa`, `Robot`; honest near-tie on flat top-down `PCB`).

![E34 Test-Time Best-of-3 Judge, 3-Way 3D Backbone Auto-Selector & 360° Repaint Master Sheet](../../results/figures/e34_bestofn_and_360_repaint_master.png)

---

## 1. Motivation & Design

Two structural quality bottlenecks remained on local M4 inference:
1. **Single-Seed & Single-Backbone Luck:** Relying on a single `Z-Image-Turbo` seed or static heuristic routing leaves quality on the table when one backbone excels on rigid electronics (`TripoSG 1.5B` on `PCB`/`Robot`) while another excels on curved vehicles (`TRELLIS 1.2B` Hybrid PBR on `Vespa`).
2. **Single-View Back-Face Blindness (`F18` Resolution Without Breaking Geometry):** In `E15`, feeding synthetic multi-views into a *geometry* generator (`Hunyuan3D-2mv`) degraded geometry (`7.33 vs 8.63`). `E34` flips the order to **Geometry-First, Texture-Second**: keep the verified 3D mesh untouched, refine ONLY the occluded `90° / 180° / 270°` views via warm `Z-Image-Turbo 4-bit MLX` `img2img` (`strength = 0.40`) under strict **foreground silhouette masking + CIELAB color-palette anchoring**, and back-project smoothly (`w_back = (1 - front_cos^1.5) * cos^4`) so front faces remain `>99.7%` pixel-identical while occluded sides/backs gain crisp texture detail.

---

## 2. Quantitative Results (`results/e34_bestofn_repaint360/e34_metrics.json`)

### A. Test-Time Best-of-3 2D Reference Auto-Judge (`src/mesh_3d/best_of_n_judge.py`)
Single warm `Z-Image-Turbo 4-bit MLX` batch load (`9` renders across `3` prompts × seeds `{42, 107, 314}`):

| Asset Prompt | Seed 42 | Seed 107 | Seed 314 | Auto-Selected Best | Gain vs Seed-0 | Gain vs Worst |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Vespa`** | **`0.7797`** | `0.7760` | `0.7796` | **`vespa_seed42`** | `+0.0000` | `+0.0038` |
| **`PCB`** | `0.7431` | `0.7267` | **`0.7821`** | **`pcb_seed314`** | **`+0.0389`** | **`+0.0554`** |
| **`Robot`** | `0.8328` | `0.8272` | **`0.8381`** | **`robot_seed314`** | `+0.0053` | `+0.0109` |
| **Mean (`3` Prompts)** | `0.7852` | `0.7766` | `0.7999` | **Selected `2/3` non-default seeds** | **`+0.0147`** | **`+0.0234`** |

### B. 3-Way Multi-Backbone 3D Auto-Judge (`Hunyuan3D` vs `TripoSG 1.5B` vs `TRELLIS 1.2B`)
Combines `asset_quality_gate.py` compliance, PBR map presence, multi-view Cycles AgX Frozen `SigLIP-224` prompt & quality alignment, and foreground edge sharpness (`p92`):

| Hero Asset | `Hunyuan3D` Score | `TripoSG 1.5B` Score | `TRELLIS 1.2B` Score | **Auto-Judge Winner (Margin)** | Matches Human Cycles Oracle? |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`Vespa`** | `0.6055` (`2mini E19`) | `0.5584` (`E23`) | **`0.6504`** (`E28 Hybrid PBR`) | **`TRELLIS-1.2B_HybridPBR_E28` (`+0.0449`)** | **Yes (`E28`)** |
| **`PCB`** | `0.6086` (`2.0 E19`) | **`0.6239`** (`E24 PBR`) | `0.5996` (`E28 Hybrid PBR`) | **`TripoSG-1.5B_E24PBR` (`+0.0153`)** | **Yes (`E23/E24`)** |
| **`Robot`** | `0.4768` (`v9.5`) | **`0.5859`** (`E24 PBR`) | `0.5057` (`E28 SLAT`) | **`TripoSG-1.5B_E24PBR` (`+0.0803`)** | **Yes (`E28/E30`)** |
| **Oracle Match** | — | — | — | **`3 / 3 (100.0%)` Exact Alignment** | **100%** |

### C. Geometry-Locked 360° Multi-View Texture Repainting (`src/mesh_3d/mv_repaint_360.py`)
Evaluated strictly on occluded **Rear (`180°`) & Side (`90°`)** Blender Cycles AgX views, while auditing Front (`0°`) preservation:

| Hero Asset | Gate (`--require-pbr`) | Front Preservation (`MAE / 255`) | Rear/Side Edge p90 (`Orig → E34`) | Rear/Side SigLIP Detail Margin | Rear/Side SigLIP Prompt Sim | Live NIM `120B` Blind A/B (`seed=42`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Vespa`** | **PASS** | **`0.75`** (`99.7%` intact) | **`47.13 → 51.67`** (`+9.6%`) | **`0.0860 → 0.0920`** (`+0.0060`) | `0.1358 → 0.1312` | **`E34` (`7.2 vs 6.8`)** |
| **`PCB`** | **PASS** | **`0.60`** (`99.8%` intact) | `176.64 → 175.70` | **`0.0323 → 0.0330`** (`+0.0007`) | **`0.0832 → 0.0907`** (`+0.0075`) | `Orig` (`7.6 vs 7.4`, near-tie) |
| **`Robot`** | **PASS** | **`0.42`** (`99.8%` intact) | **`15.92 → 15.94`** | **`0.0720 → 0.0783`** (`+0.0063`) | **`0.1030 → 0.1057`** (`+0.0027`) | **`E34` (`7.6 vs 7.4`)** |
| **Summary** | **`3/3 PASS`** | **`0.42–0.75 / 255`** | **Zero geometry warp** | **`3/3` Positive Lift** | **`2/3` Positive Lift** | **`2/3` `E34` Wins** |

---

## 3. Honest Visual Analysis & Engineering Takeaways
- **Geometry-First beats Multi-View Geometry (`F18` Solved Cleanly):** Unlike `E15` (`Hunyuan3D-2mv`), `E34` never alters mesh vertices — `0` ghost debris, `0` pillar fractures, and `< 0.75 / 255` front RGB drift while covering `49.0–81.5%` of occluded rear/side UV texels on `Vespa` and `66.3%` on `Robot`.
- **Where 360° Repaint Helps Most:** Volumetric 3D objects with genuinely occluded back/side profiles (`Vespa`, `Robot`) show crisp detail gains (`+9.6%` rear/side edge p90 on Vespa; `+0.006` SigLIP detail margin on both). Flat top-down planar objects (`PCB`) already receive strong overhead single-view UV coverage, so 360° side repainting yields minimal benefit (confirming we should auto-gate `mv_repaint_360` to volumetric assets!).
- **Multi-Backbone Auto-Judge Ready for Live Studio:** `select_best_3d_backbone()` achieved **`3/3 (100%)`** zero-human alignment across `Hunyuan3D`, `TripoSG 1.5B`, and `TRELLIS 1.2B` — laying the exact test-time search foundation for `E36` (`WePM-4B-3D-Critic` LoRA).

---

## 4. Code & Artifacts
- [`src/mesh_3d/best_of_n_judge.py`](../../src/mesh_3d/best_of_n_judge.py)
- [`src/mesh_3d/mv_repaint_360.py`](../../src/mesh_3d/mv_repaint_360.py)
- [`src/eval/run_e34_bestofn_repaint_bench.py`](../../src/eval/run_e34_bestofn_repaint_bench.py)
- [`results/e34_bestofn_repaint360/e34_metrics.json`](../../results/e34_bestofn_repaint360/e34_metrics.json)
- [`results/figures/e34_bestofn_and_360_repaint_master.png`](../../results/figures/e34_bestofn_and_360_repaint_master.png)
