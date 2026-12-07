# Experiment E02 — Phase 2 Fair 4-Way LoRA Family Ablation (`WePM-1.0-2B` + `sand3d 1.7.0`)

**Date:** 2026-12-07  
**Cloud GPU:** Google Colab Pro `NVIDIA L4` (`23.7 GB` VRAM) · Total budget spent: **`11.58 compute units`** (`591.40 → 579.82`)  
**Base Model:** `tencent/WePocketModel1.0-2B` (`Qwen3_5ForConditionalGeneration` hybrid linear-attention + Qwen3-VL vision tower + MGVB)  
**Training Budget (Identical Across All 4 Variants):** `600` curated examples (`300` `Sandflow/sand3d-simready` + `300` `Sandflow/sand3d-cad`, `f_score >= 0.80–0.85`, `<= 2200` chars), `r = 16`, `alpha = 32`, `186` linear target layers (`model.language_model.layers.*`), `epochs = 2`, `grad_accum = 8` (`150` optimizer steps), `lr = 1.5e-4`, cosine schedule, `seed = 42`.  
**Held-Out Validation Set:** `20` items (`10` exact Phase 1 `simready` items + `10` unseen `cad` items).

---

## 1. Fair Comparison Table (Same Budget, Same Seed, Same Held-Out Split)

| Variant | Precision | Trainable Params | Peak VRAM | Train Time | Final Loss (`step 150`) | Overall20 Syntax | SimReady10 Syntax | GLB Build Pass | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Untuned Base** | BF16 | `0` (`0%`) | 4.19 GiB | 0.0m | – | 20.0% | 20.0% | 0.0% | `16` syntax/format, `4` hallucinated API |
| **LoRA (Greedy)** | BF16 | `16.82M` (`0.754%`) | 7.58 GiB | 13.0m | `0.5214` | 5.0% | 10.0% | **5.0% (10% Sim10)** | **First compiled `.glb`** (`spatula_h01`, **`R=0.995`**), `19/20` hit kwarg loop |
| **LoRA (5-gram guard)** | BF16 | `16.82M` (`0.754%`) | 7.58 GiB | 13.0m | `0.5214` | 10.0% | 20.0% | 0.0% | 5-gram ban broke `s3d.poly([...])` brackets |
| **QLoRA (4-bit NF4)** | NF4+BF16 | `16.82M` (`1.219%`) | **5.26 GiB** | 14.3m | `0.5279` | **30.0%** | **60.0%** | 0.0% | **`-30.6%` VRAM**, highest syntax pass |
| **DoRA (`use_dora`)** | BF16 | `17.39M` (`0.780%`) | 7.12 GiB | 13.2m | **NaN (`0/150` steps)** | 0.0% | 0.0% | 0.0% | **Failed Run:** all 1,200 micro-batches non-finite + `173s`/sample unmerged eval |
| **rsLoRA (`α/√r`)** | BF16 | `16.82M` (`0.754%`) | 7.59 GiB | **11.3m** | **`0.4485`** | 10.0% | 20.0% | 0.0% | **Lowest loss (`-62.9%`) & fastest**, learned idiomatic `s3d.transform`/`mirror` |

---

## 2. Key Scientific Findings (What Worked & What Failed — Honestly!)

1. **`rsLoRA` (`α / √r` scaling = `8.0` vs standard `α / r = 2.0`) Won Optimization Handily:**
   - Dominated both `LoRA` and `QLoRA` at **every single optimizer step** (`step 10 → 150`), reaching **`final_loss = 0.4485`** vs `0.5214` (`LoRA`) and `0.5279` (`QLoRA`) — and trained **12.4% faster** (`11.3 min`).
   - Learned genuine idiomatic `sand3d` verbs (`s3d.transform(..., mirror="x")`, `s3d.copy(...)`, `s3d.assembly(...)`).
2. **`QLoRA` (4-bit NF4) Delivered `-30.6%` VRAM Savings With Virtually Zero Loss Penalty:**
   - Peak VRAM dropped from `7.58 GiB → 5.26 GiB` while tracking BF16 `LoRA`'s loss curve almost identically (`0.5279` vs `0.5214`) and achieving the **highest SimReady10 Syntax Pass (`60.0%` vs `20.0%` Base)**.
   - Required a 2-line dtype fix in `WePocketModel/inference/runtime.py` (`features.to(embeddings.dtype)`) because `prepare_model_for_kbit_training` upcasts `embed_tokens` to FP32.
3. **First Fine-Tuned VLM → Real Compiled `.glb` 3D Model:**
   - `LoRA` generated valid `sand3d` code for `simready-kitchenware_spatula_h01` that compiled into a 2-mesh `.glb` (`blade` + `handle`, **`reward = 0.995 / 1.000`**). Rendered 4-view studio contact sheet: `results/showcase_assets/phase2/lora_spatula_h01_4view.png`.
4. **Two High-Signal Failure Analyses ("A failed run is still a result"):**
   - **Failure A — `DoRA` Divergence & Unmerged Latency on Hybrid `Qwen3.5`:** All `1,200/1,200` micro-batches returned non-finite (`NaN`/`inf`) loss in BF16 (`opt_steps = 0`), AND unmerged `DoRA` decoding took **`172.98s`/sample** (~5× slower than LoRA's `34.86s`) because row-wise weight normalization recomputes per token. *Lesson: Always run DoRA magnitude norms in FP32 and call `merge_and_unload()` before autoregressive evaluation.*
   - **Failure B — Decoding Trade-off (Pure Greedy vs `no_repeat_ngram_size=5`):** Pure greedy decoding looped inside long `def ...(a=1, b=2, ...)` default kwarg lists (`SyntaxError: '(' was never closed`), whereas adding `no_repeat_ngram_size=5` accidentally banned valid repeated `), (` tuple separators inside `s3d.poly([(x1, y1), (x2, y2), ...])` (`SyntaxError: ')' does not match '['`)!
5. **Why Token-Level SFT Alone Is Not Enough → Direct Motivation for Phase 3 (`GRPO-RLVR`):**
   - Token-level cross-entropy loss dropped cleanly (`1.21 → 0.45`), yet a single mismatched bracket or undefined helper variable destroys the entire 3D build (`reward = 0.0`).
   - **Phase 3 (`GRPO` with our Automated 3D Verifier)** directly optimizes **end-to-end executable `.glb` build success** on top of our winning **`rsLoRA` SFT Baseline** (obeying P'Kao's Lab Rule: *"Every RL result is compared against an SFT baseline"*!).

---

## 3. Local Apple Silicon Deployment
- Merged all `186` linear layers of our winning `rsLoRA` adapter directly onto `WePocketModel1.0-2B-MLX` (`models/WePM-2B-MLX-Pocket3D-rsLoRA`) via `src/local_vlm/merge_lora_to_mlx.py` with **zero PyTorch needed on Mac**, ready for 4-bit MLX inference on MacBook Air M4 16 GB!

## Figures & Showcase Assets
- `results/figures/phase2_loss_curves.png`
- `results/figures/phase2_ablation_comparison.png`
- `results/figures/phase2_vram_speed_tradeoff.png`
- `results/showcase_assets/phase2/lora_spatula_h01_4view.png`
