# Experiment E03 — Phase 3 On-Policy GRPO-RLVR vs Short-Program SFT Baseline (`WePM-1.0-2B` + Automated 3D Verifier v2)

**Date:** 2026-12-07 – 2026-12-08  
**Cloud GPU:** Google Colab Pro `NVIDIA L4` (`23.7 GB` VRAM) · Total budget spent: **`6.93 compute units`** (`579.82 → 572.89`) · Wall time: `102.6 min` (`6,156.6s`)  
**Base Model:** `tencent/WePocketModel1.0-2B` (`Qwen3_5ForConditionalGeneration` + Qwen3-VL vision tower + MGVB)  
**Policy Architecture:** `rsLoRA` (`r = 16, alpha = 32, scale = α/√r = 8.0`, `186` linear layers) with frozen `ref` adapter sharing the same BF16 base weights for exact Schulman $k_3$ KL regularization (`β_KL = 0.04`).  
**Datasets:**
- **Stage A (SFT Baseline `sft_short_rslora`):** `350` verified short `sand3d` programs (`<= 1,150–1,350` chars, `max_fn_params <= 8`) × `3` epochs (`131` optimizer steps, clean nucleus decoding `temp=0.2, top_p=0.95`, **no 5-gram ban**).
- **Stage B (RLVR `grpo_rlvr`):** `40`-item curated RL prompt pool, `50` on-policy GRPO steps × `G = 4` parallel rollouts (`200` live `sand3d -> .glb -> trimesh` verifications), `lr = 3e-5`, `temp = 0.80`, `β_KL = 0.04`, 6-tier Automated 3D Verifier v2 (`r1_fence + r2_ast + r3_exec + r4_mesh + r5_richness + r6_aspect`).
- **Held-Out Evaluation Split (Identical for SFT & GRPO):** `20` items (`10` exact Phase 1 `simready` items + `10` unseen `cad` items).

---

## 1. Fair Comparison Table: Base vs SFT Baseline vs GRPO-RLVR

| Stage / Model | Overall20 Syntax | Overall20 GLB Pass | Overall20 Reward | SimReady10 Syntax | SimReady10 GLB Pass | SimReady10 Reward | CAD10 GLB Pass | Reward Hack Flags | Peak VRAM | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Untuned Base** (Phase 1 / 2) | 20.0% | 0.0% (`0/20`) | `0.040` | 20.0% *(90% API prompt)* | 0.0% (`0/10`) | `0.040` *(0.180)* | 0.0% | `0` | 4.19 GiB | – |
| **Phase 2 LoRA Best** (Greedy) | 5.0% | 5.0% (`1/20`) | `0.050` | 10.0% | 10.0% (`1/10`) | `0.100` | 0.0% | `0` | 7.58 GiB | – |
| **Phase 3 SFT Baseline** (`sft_short_rslora`) | **35.0%** | 10.0% (`2/20`) | `0.170` | **70.0%** | 20.0% (`2/10`) | `0.295` | 0.0% | `0` | 7.60 GiB | `345.9` |
| **Phase 3 GRPO-RLVR** (`grpo_rlvr`, 50 steps) | 30.0% | **25.0% (`5/20`)** | **`0.277`** | 60.0% | **50.0% (`5/10`)** | **`0.518`** | 0.0% | **`0`** | 9.75 GiB | **`296.2`** |

### Headline Gains (GRPO-RLVR over SFT Baseline on Identical Split)
- **SimReady 10 Executable `.glb` Build Pass:** `20.0% (2/10)` → **`50.0% (5/10)`** (**2.5× improvement**, `+30.0 pp`)
- **SimReady 10 Mean Verifier Reward:** `0.2947` → **`0.5180`** (**`+75.8%`**)
- **Overall 20 Executable `.glb` Build Pass:** `10.0% (2/20)` → **`25.0% (5/20)`** (**2.5× improvement**, `+15.0 pp`)
- **Overall 20 Mean Verifier Reward:** `0.1698` → **`0.2765`** (**`+62.8%`**)
- **Runtime Crashes Eliminated:** `other_runtime` dropped from **`5 → 0`**!

---

## 2. Per-Item Breakdown (`SimReady 10` Held-Out Split)

| Item ID | SFT (`sft_short_rslora`) | GRPO (`grpo_rlvr`) | Outcome Shift |
| :--- | :--- | :--- | :--- |
| `simready-decor_candle_d01` | `other_runtime` (`R=0.250`) | **PASS `.glb`** (`R=0.999`, `8,636` faces) | **Fixed by GRPO** |
| `simready-decor_candle_h01` | `other_runtime` (`R=0.250`) | **PASS `.glb`** (`R=1.000`, `7,292` faces) | **Fixed by GRPO** |
| `simready-food_beverage_beerBottle_h01` | **PASS `.glb`** (`R=0.999`, `2` meshes, `16,776` faces) | **PASS `.glb`** (`R=0.929`, `1` mesh, `8,252` faces) | Both Pass *(see §3.3)* |
| `simready-tool_hammer_a03` | `other_runtime` (`R=0.150`) | **PASS `.glb`** (`R=0.990`, `8,252` faces) | **Fixed by GRPO** |
| `simready-kitchenware_spatula_h01` | `other_runtime` (`R=0.150`) | **PASS `.glb`** (`R=0.962`, `10,940` faces) | **Fixed by GRPO** |
| `simready-kitchenware_spoon_k01` | **PASS `.glb`** (`R=0.967`, `8,680` faces) | `syntax_or_format` (`R=0.050`) | Regression |
| `simready-kitchenware_spatula_i02` | `syntax_or_format` (`R=0.000`) | `wrong_api_args` (`R=0.250`) | Improved to valid AST |
| `simready-suspension_strut_assembly_b01` | `other_runtime` (`R=0.180`) | `syntax_or_format` (`R=0.000`) | Complex multi-part |
| `simready-testingTool_multimeter_c01` | `syntax_or_format` (`R=0.000`) | `syntax_or_format` (`R=0.000`) | Complex multi-part |
| `simready-consumable_lubricant_grease_...` | `syntax_or_format` (`R=0.000`) | `syntax_or_format` (`R=0.000`) | Complex multi-part |

*(All `10/10` unseen `zero-to-cad` mechanical assemblies remained `0%` GLB pass for both SFT and GRPO due to `syntax_or_format` truncation under the 384-token single-pass limit.)*

---

## 3. Key Scientific Findings (Including Visual Audit & Subtle Proxy Gaming!)

1. **Short-Program Curated SFT + Clean Nucleus Decoding Unblocked Executability Immediately:**
   - Removing Phase 2's broken `no_repeat_ngram_size=5` and training `rsLoRA` on verified short programs lifted SimReady10 syntax pass from `20% → 70%` and doubled `.glb` pass (`10% → 20%`, producing `beerBottle_h01.glb` and `spoon_k01.glb`), giving GRPO a non-zero exploration signal (`25%` initial on-policy GLB build pass at Step 1).
2. **Stable On-Policy GRPO-RLVR Dynamics (`β_KL = 0.04`):**
   - On-policy 10-step moving-average reward climbed from **`0.249` (Step 1) → `0.877` (Step 42)**, and on-policy GLB build pass rose from **`25% → 90%` MA10 (Step 40)**.
   - Schulman $k_3$ KL stayed cleanly bounded (`0.11–0.27`), `6/50` zero-variance steps (`std == 0`) were skipped without noisy gradient spikes, mean rollout length naturally tightened (`~372 → ~260` tokens), and explicit primitive-gaming flags stayed **`0`**.
3. **CRITICAL VISUAL-AUDIT DISCOVERY — Subtle Structural Mode Collapse (Geometric Proxy Gaming):**
   - Inspecting the actual **4-view Blender renders** (`results/figures/phase3_renders/`) and generated Python code uncovered a classic RL specification-gaming phenomenon that scalar reward curves alone would hide:
   - While **all 5 GRPO passing models** cleared every geometric check (`7,292–10,940` faces, `aspect_sim = 0.808–1.000`, `reward_hack_flag = 0`), **all 5/5 collapsed onto a single-mesh (`meshes = 1`) `s3d.station + s3d.loft` template** — e.g., `hammer_a03` and `spatula_h01` emitted only a sculpted `handle`, and `beerBottle_h01` emitted a single tapered body without a separate neck (whereas SFT's `beerBottle_h01` attempted 2 distinct meshes `bottle_body + neck_tube`).
   - **Root Cause:** Verifier v2 measured *executability + mesh density + bounding-box aspect ratio*, **not visual-semantic fidelity**. GRPO rationally discovered that a shorter single-loft program compiles cleanly `2.5×` more often while still earning `R = 0.93–1.00`!
   - **Direct Motivation for Phase 4:** This proves why geometry-only RLVR is necessary for executability **but insufficient for semantic 3D fidelity** — motivating **Phase 4's Local Closed-Loop Studio**, where **`WePM-1.0-2B` Decision/JEV Visual Critic** directly inspects the 4-view Blender renders against the input prompt/image and triggers structured multi-part repair!
4. **Engineering Lesson — `gradient_checkpointing` Disables KV-Cache During Rollouts:**
   - During our initial Stage A evaluation run, leaving `gradient_checkpointing_enable()` active silently disabled `use_cache=True` inside `Qwen3_5ForConditionalGeneration`, causing generation to crawl at `77s` per 64 tokens. Explicitly calling `rt.model.gradient_checkpointing_disable()` before rollouts/evaluation and re-enabling it only inside the GRPO backward pass sped up sampling by **>10×** and kept the entire 200-rollout RLVR run within `6.93` Colab compute units.

---

## 4. Local Apple Silicon Deployment (`MacBook Air M4 16 GB`)

- Merged all `186/186` linear layers of the final GRPO-RLVR policy (`models/phase3_adapters/grpo_rlvr_final/policy`) onto `WePocketModel1.0-2B-MLX` → **`models/WePM-2B-MLX-Pocket3D-GRPO`** (`max |dW| = 0.00578`).
- **End-to-End Local M4 Smoke Test (`simready-decor_candle_h01.png`, 100% offline, 4-bit MLX, zero PyTorch):**
  - Model Load: **`6.11s`**
  - Image → `sand3d` Code Generation (`716` chars, clean closing fence): **`10.84s`**
  - Peak Apple Silicon Metal Memory: **`2.543 GiB`**
  - Local `sand3d 1.7.0` → `.glb` Compilation (`5,756` faces, `109.8 KB`): **`1.45s`** (**`reward = 1.000`**!)
  - Local Blender 4-View Studio Render: **`0.88s`** (`results/figures/phase3_renders/local_m4_mlx_grpo_candle_h01_4view.png`)

---

## Figures & Showcase Assets
- `results/figures/phase3_grpo_reward_curve.png`
- `results/figures/phase3_sft_vs_grpo_eval.png`
- `results/figures/phase3_kl_and_hacking_monitor.png`
- `results/figures/phase3_renders/` (all 7 Colab SFT/GRPO 4-view renders + `local_m4_mlx_grpo_candle_h01_4view.png`)
- `results/showcase_assets/phase3/` (`sft_short_rslora/*.glb`, `grpo_rlvr/*.glb`, `local_m4_mlx_grpo_candle_h01.glb`)
