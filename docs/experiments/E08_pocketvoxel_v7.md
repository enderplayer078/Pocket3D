# Experiment E08: PocketVoxel v7 — Multi-Paper Open-Vocabulary Code-to-Voxel (SFT + Pure-NumPy 8ms GRPO-RLVR)

- **Course / Project:** `CP412704 — Artificial Intelligence Workshop II` (KKU, 2026s2) · Pocket3D / PocketVoxel v7
- **Date:** 2026-12-12
- **Local Deployment Hardware:** MacBook Air M4 (16 GB Unified RAM, External SSD `/Volumes/A/AI Workshop II/`, `~/.cache/huggingface = 36 KB`)
- **Cloud Training Hardware:** Google Colab Pro `NVIDIA L4` (22.03 GiB VRAM, `~8.5 hrs`, `~22.5` Compute Units total; `454.88` remaining, `0` active VMs)
- **Full Academic Attribution & BibTeX:** [`docs/REFERENCES_AND_CREDITS.md`](../REFERENCES_AND_CREDITS.md)

---

## 1. Research Motivation & Architecture

Prior phases (`E01–E07`) showed that **multi-part procedural CAD (`sand3d` / `p3d_kit`)** achieves exact parametric precision (`C=1.000`) on engineered hard-surface objects, while **single-view neural mesh generators (`TripoSR`, `Hunyuan3D-2mini`)** suffer from 2D back-view hallucination and non-editable geometry on 16 GB laptops.

**PocketVoxel v7** pivots to a unified, resolution-independent **Code-to-Voxel** representation (`src/voxel_3d/pocket_voxel.py`) that synthesizes 10–35 line Python scripts (`PARAMS = {...}; def build(v, P):`) compiling instantaneously to **`32³` (15.6 ms), `64³` (27.6 ms), `128³` Hero (119.6 ms), or `256³` Fine (796 ms)** via CPU Sparse Exposed-Face Culling + 2D Greedy Quad Meshing (`sparse-cubes` / `TRELLIS.2` boundary motivation).

### Adopted Top-Conference Literature (2024–2026)
| Research Source | Venue | License | Direct Integration in PocketVoxel v7 |
| :--- | :--- | :--- | :--- |
| **BrickGPT (LegoGPT)** *(Pun et al., CMU)* | ICCV 2025 Best Paper | MIT | Pure-NumPy **8.1 ms** 6-connected component + CoM ground-support verifier (`verifier.py`), rollback repair loop, & `650` merged `StableText2Brick` structures. |
| **SuperDec** *(Fedele et al., ETH/Stanford)* | ICCV 2025 Oral | MIT | Ported pretrained `normalized` Superquadric transformer to native Apple Silicon MPS (`superdec_mps.py`, `0.06–0.27s/mesh`), distilling `58` colored Objaverse+Cap3D meshes via `assign_matrix`. |
| **SuperFit** *(Ganeshan et al., Brown/Adobe)* | CVPR 2026 Oral | Dataset CC BY-NC 4.0 | Clean-room `v.superfrustum()` primitive + zero-dependency AST parser (`superfit_parser.py`) over `1,720` `Toys4K` (105 realistic palettes) + `89` full-color `PartObjaverse-Textured` + Cap3D captions. |
| **PrimitiveAnything** *(Ye et al.)* | SIGGRAPH 2025 | GPL-3.0 | Ambiguity-free canonical coordinate frame (`X,Y ∈ [-1,1]`, `Z ∈ [0,2]`, `-Y = front`). |
| **ShapeLLM-Omni** *(Ye et al.)* | NeurIPS 2025 Spotlight | Apache-2.0 | Confirms `64³` 3D-LLM sweet spot; our Code-to-Voxel runs in **`5.20–5.34 GiB`** (vs `~24 GB` uncolored VQ-VAE) with live color sliders up to `256³`. |
| **LL3M & VoxelCodeBench** | arXiv 2025–2026 | MIT / Academic | Iterative code synthesis + `WePM-4B` visual blueprint/critic + executable voxel code evaluation. |

---

## 2. Dataset (`PocketVoxel-5K`) & Stage 2 Training Dynamics

All `3,069` examples in `/Volumes/A/AI Workshop II/data/pocketvoxel_v7/` passed strict automated `64³` BrickGPT compilation, connectivity, and color verification, and **100%** were standardized to top-level `PARAMS = {...}` + `def build(v, P):` for live interactive color pickers:

- `superfit_toys4k` (105 realistic palettes, CC BY-NC 4.0): **`1,720`**
- `brickgpt_stabletext2brick` (MIT): **`650`**
- `pocketvoxel_iconic_craft` + `variants` + `repair` (bilingual EN/TH, MIT): **`552`** (`160` base + `352` variants + `20` connectivity repair + `20` color repair)
- `superfit_partobjaverse_textured` + Cap3D (CC BY-NC 4.0): **`89`**
- `superdec_objaverse_cap3d` (M4 MPS, MIT): **`58`**
- **Splits:** `2,916 train` / `153 val` / `600 GRPO prompts` (`126` unique categories; `2,433 EN / 636 TH`).

### Stage 2A SFT (QLoRA 4-bit NF4 + BF16 `rsLoRA r=32, α=64`, `max_len=3200`)
- **Critical Pre-Training Catch:** Initial `max_len=1600` dropped `1,995 / 2,916` examples (`68%`, including `100%` of BrickGPT & Repair splits!). Raising to `--max-len 3200` with `QLoRA-NF4 + PagedAdamW8bit + BF16 autocast` on `NVIDIA L4` (`19.7 / 22.5 GiB` VRAM) retained **`2,883 / 2,916` (`98.9%`)** with zero OOM.
- **Loss Trajectory (assistant-only masked loss, 2 epochs = 362 steps):**
  - `step 25`: `0.6596` → `step 50`: `0.5853` → `step 100`: `0.5162` → `step 150`: `0.4877`
  - **Epoch 1 DONE (`10,418s`):** `train_loss = 0.4786`, **`val_loss = 0.4106`**
  - **Epoch 2 DONE (`10,415s`):** `train_loss = 0.4100`, **`val_loss = 0.3999`** (zero overfitting!)

### Stage 2B On-Policy Pure-NumPy 8ms GRPO-RLVR (`80 steps × G=4 = 320 rollouts`)
- Evaluated **320 on-policy rollouts live in pure NumPy (`8.1 ms/rollout`) — zero Blender installed on Colab!**
- Batched `G=4` generation with exact EOS truncation + weight-space L2 KL anchor (`kl_beta=0.04`) toward the SFT LoRA (`mean_sft_norm = 2.0766`, controlled `mean_grpo_delta = 0.01939`).
- **Reward Progression:** Early steps (`1–4`) averaged `R_mean = 0.67–0.73` (`comps = [1, 2, -1, 1]`), climbing to `0.91–0.97` (`comps = [1, 1, 1, 1]`, `R_max = 0.992–0.997`) across `plate`, `bread`, `hamburger`, `candy`, `coin`, `bottle`, `glass`, and `partobjaverse`.
- **Lossless M4 Deployment (`convert_v7_to_mlx.py`):** Native `mlx.core.load` BF16 conversion (`392` tensors, `effective_scale = 11.313708 = 64/√32`, `err/ΔW = 0.000%`), loading in **`4.89s`** at **`5.20–5.34 GiB` peak unified RAM**.

---

## 3. Stage 4 Quantitative & Visual Benchmark Results (`E08`, 100% Local M4 `128³`)

### A. Full 20-Object Open-Vocabulary Benchmark (`PocketVoxel-Coder-7B-v7-GRPO-MLX`, EN)
Evaluated across 5 domains with transparent split labeling (`12 zero_shot_unseen_class` never in training + `8 novel_instance_seen_class`):

| Split | N | Compile Rate | Live `PARAMS` | Pass@1 | Single-Comp (`c=1`) | Mean Colors | Mean BrickGPT `R` | Ruthless Visual QA (1–10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_shot_unseen_class`** | 12 | **100.0%** (`12/12`) | **100.0%** (`12/12`) | **75.0%** (`9/12`) | **66.7%** (`8/12`) | **5.33** | **0.9229** | **3.54 / 10** |
| **`novel_instance_seen_class`** | 8 | 62.5% (`5/8`) | 62.5% (`5/8`) | 37.5% (`3/8`) | 50.0% (`4/8`) | 2.62 | 0.5784 | 2.90 / 10 *(5 compiled)* |
| **Overall 20 Objects** | **20** | **85.0%** (`17/20`) | **85.0%** (`17/17` ok) | **60.0%** (`12/20`) | **60.0%** (`12/20`) | **4.25** | **0.7851** | **3.35 / 10** *(17 compiled)* |

- **Top Visual Standouts (128³ Cycles AgX):** `great_ball` (**`7.0/10`**, and **`8.5/10`** in earlier clean 0-shot probe!), `snowman` (**`5.5/10`**), `ramen_bowl` (**`5.5/10`**), `king_slime` (`4.0`), `turtle` (`4.0`), `owl` (`4.0`).
- **Peak Unified RAM:** **`5.336 GiB`** on MacBook Air M4 16 GB (100% offline).

### B. Matched 5-Domain Head-to-Head Ablation: Untuned 7B vs `v7-GRPO` (EN & Pure Thai)
Evaluated on 1 representative object from each of the 5 domains (`eval_01_fox`, `eval_07_king_slime`, `eval_09_biplane`, `eval_13_great_ball`, `eval_20_cactus_pot`):

| Model & Prompt Language | Compile | Pass@1 | Single-Comp (`c=1`) | Mean Colors | Mean BrickGPT `R` | Ruthless Visual QA (1–10) | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Untuned `Qwen2.5-Coder-7B` (EN)** | 100% (`5/5`) | 40% (`2/5`) | 40% (`2/5`) | 2.80 | 0.7627 | **1.50 / 10** *(floating boxes)* | 4.66 GiB |
| **`PocketVoxel-Coder-7B-v7-GRPO` (Pure Thai)** | **100%** (`5/5`) | **60%** (`3/5`) | **60%** (`3/5`) | 4.40 | **0.9451** | **3.20 / 10** (`2.13×`, Thai `fox = 5.0`!) | 5.20 GiB |
| **`PocketVoxel-Coder-7B-v7-GRPO` (EN)** | **100%** (`5/5`) | **80%** (`4/5`) | **80%** (`4/5`) | **5.00** | **0.9212** | **3.90 / 10** (`2.60×`, `great_ball = 7.0`!) | 5.34 GiB |

### C. Prompting & Policy Ablations (`ab_probe_grid.png` & `craft_cue_grid.png`)
1. **1-Shot Template Cloning Trap:** Injecting a Penguin 1-shot example caused both `SFT` and `GRPO` to copy Penguin coordinates verbatim onto `owl` (`3.5/10` brown penguin) and degraded `great_ball` (`8.5 → 4.5–7.0`). Dropping 1-shot for **Zero-Shot Semantic-Craft Conditioning** completely eliminated template cloning and cylinder-totems.
2. **SFT vs GRPO Visual Parity:** On clean `0-shot Great Ball`, both `SFT` and `GRPO` hit **`8.5/10`**; on Semantic-Craft `owl / snowman / cactus`, `GRPO` narrowly edged `SFT` (`5.0` vs `4.5`), while geometry-only GRPO without Semantic-Craft fell into vertical `superfrustum` stacking (`1.0/10` owl at `R=0.98`).

---

## 4. Honest Scientific Failure Analysis (Key Findings for Workshop Defense)

1. **`F11` — Geometry-Only Reward-Vision Misalignment (Classic RLVR Discovery):**
   - `biplane (1.0/10)`, `elephant (1.5/10)`, `vespa (1.5/10)`, `trumpet (1.5/10)`, and Thai `great_ball (3.5/10)` ALL earned **`R = 0.84–1.00`** from our deterministic 8ms BrickGPT verifier!
   - **Takeaway:** Pure geometric/color rewards reliably teach watertight multi-part superquadric syntax (`1.50 → 3.90/10` visual jump over untuned 7B), **but cannot enforce semantic recognizability alone.** Next-generation v8 RLVR must pair the 8ms geometric gate with a fast rendered multi-view **SigLIP / WePM-4B semantic alignment reward** (e.g., `R_total = 0.5 R_geom + 0.5 R_vlm_clip`).
2. **`F12` — Unlabeled `SuperFit` Primitives & `Iconic-20` Prior Bleed:**
   - `56%` of `PocketVoxel-5K` (`Toys4K`) consisted of unlabeled `v.superfrustum` coordinates without `# part` semantic annotations, whereas `17%` (`Iconic-20`, oversampled `4×`) had commented anatomical structure. Consequently, the 7B model memorized the 20 iconic archetypes and bled them onto unseen prompts (e.g., `cactus_pot` grew a `green_dinosaur` snout + blue eyes; `duck_toy` borrowed `penguin` posture).
   - **Next-Step Fix:** Auto-annotate `SuperFit`/`SuperDec` part roles using a VLM before SFT and expand commented craft archetypes from `20 → 100+` without heavy `4×` oversampling.

---

## 5. Artifacts & Visual Audit Contact Sheets
- **20-Object `v7-GRPO EN` Cycles Grid:** [`results/e08_open_vocab_v7_grpo_7b_en/e08_v7_grpo_7b_en_grid.png`](../../results/e08_open_vocab_v7_grpo_7b_en/e08_v7_grpo_7b_en_grid.png)
- **Untuned 7B Baseline 5-Object Grid:** [`results/e08_untuned_7b_5obj_en/e08_untuned_7b_5obj_en_grid.png`](../../results/e08_untuned_7b_5obj_en/e08_untuned_7b_5obj_en_grid.png)
- **Pure Thai `v7-GRPO` 5-Object Grid:** [`results/e08_v7_grpo_7b_5obj_th/e08_v7_grpo_7b_5obj_th_grid.png`](../../results/e08_v7_grpo_7b_5obj_th/e08_v7_grpo_7b_5obj_th_grid.png)
- **SFT vs GRPO × 0-shot vs 1-shot Probe Grid:** [`results/v7_ab_probe/ab_probe_grid.png`](../../results/v7_ab_probe/ab_probe_grid.png)
- **Iconic 16 Craft Showcase Grid (128³ Cycles AgX):** [`results/pocketvoxel_v7_pilot/iconic_16_grid.png`](../../results/pocketvoxel_v7_pilot/iconic_16_grid.png)
- **Live Studio v7 Interactive UI (`32³ / 64³ / 128³ / 256³` + `#references`):** `http://127.0.0.1:8765/`
