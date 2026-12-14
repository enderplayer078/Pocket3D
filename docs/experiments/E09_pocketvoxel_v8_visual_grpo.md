# Experiment E09: PocketVoxel v8 — Multi-View SigLIP Visual-GRPO & Part-Annotated Dataset (`F11` + `F12` Resolution)

- **Course / Project:** `CP412704 — Artificial Intelligence Workshop II` (KKU, 2026s2) · Pocket3D / PocketVoxel v8
- **Date:** 2026-12-12
- **Local Deployment Hardware:** MacBook Air M4 (16 GB Unified RAM, External SSD `/Volumes/A/AI Workshop II/`, `~/.cache/huggingface = 36 KB`)
- **Cloud Training Hardware:** Google Colab Pro `NVIDIA L4` (22.0 GB VRAM, `~6.5 hrs` total: `3.0h` SFT + `3.4h` Visual-GRPO, **`17.95` Compute Units total**; `436.93` remaining, `0` active VMs)
- **Full Academic Attribution & BibTeX:** [`docs/REFERENCES_AND_CREDITS.md`](../REFERENCES_AND_CREDITS.md) *(includes SigLIP ICCV 2023)*

---

## 1. Motivation: Solving E08 Failures `F11` & `F12`

Experiment `E08` proved PocketVoxel v7 beat untuned 7B by `2.60×` visually (`1.50 → 3.90/10`), but exposed two deep root causes:
1. **`F11` (Geometry-Only Reward-Vision Misalignment):** Our 8ms BrickGPT geometry verifier had **zero correlation** with human visual quality on real E08 outputs (**Spearman $\rho = -0.009$, $p = 0.978$**), awarding `R = 0.85–0.99` to unrecognizable blobs (`biplane 1.0/10`, `vespa 1.5/10`, `trumpet 1.5/10`).
2. **`F12` (Unfiltered/Unlabeled SuperFit 56% + Iconic-20 4× Prior Bleed + Inference Style-Cliff):**
   - A batched SigLIP visual audit across all `2,517` non-iconic v7 assemblies revealed **`39.5%` of Toys4K (`679/1,720`)** and **`46.5%` of SuperDec (`27/58`)** were visually unrecognizable lumps (`R_vis < 0.25` / `margin <= 0`).
   - Only `17%` of v7 training data (20 iconic shapes oversampled `4×`) had `# anatomical` comments, while inference forced commented craft style — trapping the model in Iconic-20 prior bleed (`cactus_pot` grew a dinosaur snout).

---

## 2. PocketVoxel v8 Architecture & Pre-Training Verification

### A. Zero-Blender Multi-View SigLIP Visual Reward (`F11` Fix)
- **Pure-NumPy 4-View Studio Renderer (`src/voxel_3d/fast_render.py`):** Renders `Front-3/4, Front, Side, Back-3/4` directly from `64³` `VoxelCanvas` with 3×3×3 smooth occupancy-gradient normals, 26-neighbor AO, three-point lighting, and exact per-pixel Z-buffering in **`24.9 ms/object`** on CPU (visually verified on [`results/v8_fast_render_audit/fast_render_v8_audit_zbuf.png`](../../results/v8_fast_render_audit/fast_render_v8_audit_zbuf.png)).
- **Discriminative Multi-View SigLIP Judge (`src/voxel_3d/visual_reward.py`):** Frozen `google/siglip-base-patch16-224` (`0.42 GB` BF16 VRAM on CUDA, Apache-2.0) computing absolute alignment, **hard-negative margin** (against abstract lumps + anti-prior-bleed distractors `dinosaur`/`penguin`/`pokeball`), and worst-view 360° consistency:
  $$R_{\text{v8}} = R_{\text{gate}} \cdot \bigl(0.35\,R_{\text{geom}} + 0.65\,R_{\text{vis}}\bigr)$$
- **Empirical Correlation Proof on Real E08 Outputs (`results/v8_fast_render_audit/siglip_reward_validation.json`):**
  - `v7 R_geom` vs Human QA: **$\rho = -0.009$** ($p = 0.9781$)
  - `v8 R_vis` vs Human QA: **$\rho = +0.800$** ($p = 0.0031$)
  - **`v8 R_v8` vs Human QA: $\rho = +0.852$ ($p = 0.0009$)** — crushed `biplane/vespa/trumpet → R_vis = 0.000`, caught `dino-cactus` (`margin = -0.001` beaten by `"green cartoon dinosaur"`), and separated E08 (`0.157`) from Iconic-20 (`0.678`) by **`4.3×`**.

### B. Visually-Filtered, Part-Annotated & Balanced `PocketVoxel-v8` Dataset (`F12` Fix)
Built cleanly in `/Volumes/A/AI Workshop II/data/pocketvoxel_v8/` (`0` Colab Units):
- **SigLIP Filtering:** Removed **`1,230`** visually broken/unrecognizable assemblies (`822` Toys4K, `350` BrickGPT, `31` SuperDec, `27` PartObjaverse).
- **Local `WePM-4B` VLM Visual Captioning (`src/voxel_3d/caption_v8_wepm.py`):** Captioned **`105`** top-ranked 4-view renders covering all `99` Toys4K categories at `3.84 GiB` RAM.
- **AST Part Annotation (`src/voxel_3d/part_annotator.py`):** Annotated **`99.67%`** of all `1,517` scripts with domain-aware `# anatomical section` comments + semantic `PARAMS` keys (`100.0% PARAMS`) and actual script color names — eliminating the v7 train/inference style-cliff.
- **Balanced `Iconic-50` Catalog (`src/voxel_3d/iconic_catalog_v8.py`):** Expanded from `20 → 50` diverse archetypes (`30` brand-new archetypes across creatures, headgear, helicopters/bicycles/sailboats/saxophones, arcade/teapot/food/architecture; **`50/50` BrickGPT `comp=1`**, **`0` overlap with `eval_20`**, visually audited in [`iconic_v8_extra30_grid.png`](../../results/v8_fast_render_audit/iconic_v8_extra30_grid.png)) at **`1×` balanced sampling** (removed `4×` oversampling).
- **Final Splits (`dataset_manifest.json`):** `1,517` verified scripts (`1,417 train / 100 val`, `159` unique categories, `1,255 EN / 262 TH`) + `600` Visual-GRPO prompts (100% paired with `en_eval_prompt`, including `89` Pure Thai + `60` open-vocab creative prompts).

---

## 3. Colab Pro L4 Training Dynamics (`17.95 Units` Total, `0` Active VMs)

### Stage 2A — SFT (`PocketVoxel-Coder-7B-v8-SFT`, QLoRA-NF4 + BF16 `rsLoRA r=32, α=64`, `max_len=3200`)
- Kept `1,394/1,417` train (`98.4%`) and `98/100` val (`98.0%`).
- **Epoch 1 (`5,443.8s`):** `train_loss = 0.5728`, `val_loss = 0.4691`
- **Epoch 2 (`5,437.3s`):** `train_loss = 0.4511`, **`val_loss = 0.4506`** (`8.39 Units`, zero overfitting!)

### Stage 2B — On-Policy Multi-View SigLIP Visual-GRPO (`100 steps × G=4 = 400 rollouts`, `9.56 Units`)
- **96/100 active policy updates**, controlled KL anchor (`mean_sft_rms = 0.005220`, `mean_grpo_delta_rms = 0.000064`), zero reward hacking or mode collapse!
- **Monotonic On-Policy Learning Curve (`grpo_v8_history.json`):**
  | Training Phase | Active Steps | Mean / Max `R_v8` | Mean / Max `R_vis` (4-View SigLIP) | Rollout Compile % | Rollout `c=1` % |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **Steps 1–25** | 22 | `0.289 / 0.478` | `0.185 / 0.394` | `76.1%` | `27.3%` |
  | **Steps 26–50** | 24 | `0.339 / 0.556` | `0.285 / 0.550` | `81.2%` | `32.3%` |
  | **Steps 51–75** | 25 | `0.384 / 0.529` | `0.263 / 0.415` | **`96.0%`** | **`44.0%`** |
  | **Steps 76–100** | 25 | **`0.386 / 0.537`** (`+33.6%`) | **`0.275 / 0.405`** (`+48.6%`) | `91.0%` | `41.0%` |
- **Lossless M4 Deployment:** Both `PocketVoxel-Coder-7B-v8-SFT-MLX` and `PocketVoxel-Coder-7B-v8-GRPO-MLX` converted natively (`392` BF16 tensors, `0.000%` error, `4.85s` load, `3.99–5.34 GiB` peak unified RAM).

---

## 4. Formal E09 Benchmark Results (Exact Same Held-Out `eval_20_open_vocab.json`, `128³` Cycles)

### A. 3-Way Full 20-Object Ablation (Lab Rule #1: `v7-GRPO` vs `v8-SFT` vs `v8-Visual-GRPO`)
> [!WARNING]
> **Blind-Label Visual QA Correction (2026-12-13):** Initial self-scoring (`4.72/10`) suffered from **label bias** (projecting the prompt label onto ambiguous shapes). Re-auditing all 3 grids **blind (hiding prompt titles)** reveals the true human-eye quality: **17 of 20 objects in `v8-GRPO` are unrecognizable or severely distorted (`~1.0–3.0/10`)**, with ONLY `great_ball` (near 3 Pokéball training templates) clearly recognizable. Note also that `iconic_16` / `iconic_v8_extra30` showcase grids are **hand-authored ground-truth presets**, NOT zero-shot 7B outputs.

| Model (`128³` Local M4, EN) | Overall Compile | Overall Pass@1 | Zero-Shot 12 Compile | Zero-Shot 12 Pass@1 | Mean Colors | Mean BrickGPT `R` | All-20 SigLIP `R_vis` | All-20 `R_v8` | **Blind-Label Visual QA (Compiled / All-20)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7-GRPO` (Geometry-Only)** | 85.0% (`17/20`) | 60.0% (`12/20`) | 100.0% (`12/12`) | 75.0% (`9/12`) | 4.25 | 0.7851 | 0.134 | 0.361 | `~2.0 / 10` *(earlier 3.35 had label bias)* |
| **`v8-SFT` (Clean + Part-Labeled + Iconic-50)** | 55.0% (`11/20`) | 40.0% (`8/20`) | 58.3% (`7/12`) | 50.0% (`6/12`) | 1.95 | 0.4980 | 0.131 *(0.239 ok)* | 0.251 | **`2.27 / 10`** (`11`) / `1.25` *(only `great_ball 7.5` recognizable)* |
| **`v8-Visual-GRPO` (SFT + 100-Step SigLIP GRPO)** | **90.0%** (`18/20`) | **70.0%** (`14/20`) | **100.0%** (`12/12`) | **91.7%** (`11/12`) | **4.60** | **0.8055** | **0.177** (`+32.1%`) | **0.377** | **`2.22 / 10`** (`18`) / `2.00` *(FAIL for human usability!)* |

- **Brutally Honest Per-Object Blind-Label Audit (`v8-GRPO EN`):** Only `great_ball` (`5.5/10`) is recognizable; `owl` (`3.5`, vague bird ovoid) and `lighthouse` (`3.0`, red/white crayon) are barely suggestive; all remaining 15 compiled shapes (`fox 2.5`, `turtle 2.0`, `wizard_hat 2.5`, `knight_helmet 2.0`, `king_slime 2.5`, `snowman 2.5`, `biplane 1.0`, `vespa 1.5`, `grand_piano 1.5`, `trumpet 1.5`, `rubiks_cube 2.0`, `duck_toy 1.5`, `ramen_bowl 2.5`, `coffee_mug 2.0`, `cactus_pot 1.5`) look like unrecognizable blobs or distorted geometric stacks to a human viewer!
- **Key Lesson:** Even though `v8-Visual-GRPO` legitimately improved compile rate (`55% → 90%`), Pass@1 (`40% → 70%`), and SigLIP proxy score (`0.131 → 0.177`), **none of those proxy gains translated into human-acceptable 3D visual fidelity on unseen open-vocab classes!**

### B. Matched 5-Domain Pure Thai Ablation (`eval_01_fox, eval_07_king_slime, eval_09_biplane, eval_13_great_ball, eval_20_cactus_pot`)
| Model (Pure Thai Prompt, `128³`) | Compile | Pass@1 | Single-Comp (`c=1`) | Mean Colors | Mean BrickGPT `R` | Mean SigLIP `R_vis` | Mean `R_v8` | **Blind-Label Visual QA** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7-GRPO` (Pure Thai)** | 100% (`5/5`) | 60% (`3/5`) | 60% (`3/5`) | 4.40 | 0.945 | 0.090 | 0.396 | `~2.0 / 10` |
| **`v8-Visual-GRPO` (Pure Thai)** | **100%** (`5/5`) | **80%** (`4/5`) | **80%** (`4/5`) | **4.60** | 0.940 | **0.179** (`+98.9%`) | **0.446** | **`2.60 / 10`** *(still fails human usability!)* |

- Pure Thai honest audit: `king_slime TH` (`3.5`, cute blue blob, no crown), `fox TH` (`3.0`, orange blob, not clearly fox), `cactus_pot TH` (`3.0`, looks like bonsai tree), `great_ball TH` (`2.5`, sphere trapped between two black walls), `biplane TH` (`1.0`, red/white cylinder).

---

## 5. Honest Scientific Discovery (`F13` — Fundamental Spatial Hallucination Ceiling of Blind 7B Text → 3D Code)

**Unvarnished Verdict (Lab Rule #2 — "A failed run is still a result. Show it."):**
1. **Why Blind 7B Text → 3D Code Failed Despite `v8` Fixes:** Switching from smooth CAD (`sand3d`) to Voxel Code (`PocketVoxel`) solved *compilation reliability* (`90%` compile), NOT *3D spatial imagination*. A 7B text LLM trained on `~1.5K–3K` scripts cannot hallucinate 20–35 exact `(x, y, z, size, rot)` tuples from scratch for unseen open-vocabulary objects — producing **`~2.0–2.6/10` blind-label visual quality** even after SigLIP filtering, part commenting, and 100-step Multi-View SigLIP GRPO.
2. **Proxy-vs-Human Gap (`F13b`):** Even `SigLIP-base-224` (`0.13 → 0.18`) and BrickGPT `R` (`0.81`) are satisfied by rough color blobs that still look awful to human eyes.
3. **Architectural Pivot:** Stop burning Colab units forcing a 7B text LLM to guess raw 3D coordinates blind. Instead, separate **3D Shape Synthesis** (using 2D/3D Native Diffusion: `Z-Image-Turbo 4-bit` → `Hunyuan3D-2mini-turbo` + `UV v6.4` + Direct Mesh-to-Voxel / `SuperDec`) from **Local LLM/VLM Strengths** (`WePM-4B` Vision Blueprint/Critic/Router + `7B` Retrieve-then-Edit & Programmatic Code Editing).

---

## 6. Visual Audit Contact Sheets & Artifacts
- **`v8-Visual-GRPO` 20-Object EN Cycles Grid:** [`results/e08_open_vocab_v8_grpo_7b_en/e08_v8_grpo_7b_en_grid.png`](../../results/e08_open_vocab_v8_grpo_7b_en/e08_v8_grpo_7b_en_grid.png)
- **`v8-SFT` Baseline 20-Object EN Cycles Grid:** [`results/e08_open_vocab_v8_sft_7b_en/e08_v8_sft_7b_en_grid.png`](../../results/e08_open_vocab_v8_sft_7b_en/e08_v8_sft_7b_en_grid.png)
- **`v8-Visual-GRPO` Pure Thai 5-Object Cycles Grid:** [`results/e09_v8_grpo_7b_5obj_th/e09_v8_grpo_7b_5obj_th_grid.png`](../../results/e09_v8_grpo_7b_5obj_th/e09_v8_grpo_7b_5obj_th_grid.png)
- **3-Way SigLIP Comparison JSON:** [`results/e08_open_vocab_v8_grpo_7b_en/e09_3way_siglip_comparison.json`](../../results/e08_open_vocab_v8_grpo_7b_en/e09_3way_siglip_comparison.json)
- **Fast Renderer Audit & Iconic-50 Extra-30 Contact Sheets:** [`results/v8_fast_render_audit/`](../../results/v8_fast_render_audit/)
