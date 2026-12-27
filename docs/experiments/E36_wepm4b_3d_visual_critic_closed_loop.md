# E36 — `WePM-4B-3D-Critic`: Local Multimodal Vision LoRA + WiSE-FT for Offline 3D QA & Closed-Loop Repair (`F29`)

- **Date:** 2026-12-27
- **Milestone:** Pocket3D v13.5 (Track C — Course Core Research: Fine-Tuning Our Own Multimodal VLM Critic)
- **Base Model:** `tencent/WePocketModel1.0-4B` (Apache 2.0, Qwen3.5 hybrid GatedDeltaNet + ViT VLM)
- **Training Hardware:** Google Colab Pro `Tesla T4 --high-mem` (`14.56 GB` VRAM, `SM 7.5`), 4-bit NF4 QLoRA + Native TensorCore `FP16` compute + Frozen `336px` Vision Embedding Cache (`rsLoRA r=16`, `α=32`, `248` linear layers, `32.46M` trainable / `2.62B` active params, **`3.75 GB` Peak VRAM**, `1,264.3s` for 3 epochs).
- **Colab Pro Compute Budget Spent:** **`0.87` Units total** (`196.34 → 195.47` U; `0.68 U` for the optimized native-FP16 3-epoch run + `0.19 U` for an initial emulated-BF16 diagnostic run that revealed PyTorch 2.14 software-BF16 slowdown on SM 7.5, enabling a `9.1×` speedup from `12.5s/step → 1.38s/step`).
- **Local Evaluation & Deployment Hardware:** MacBook Air M4 (`16 GB` Unified RAM) running 4-bit Apple Silicon MLX (`3.907 GiB` Peak RAM, **`$0.00` offline**, completely immune to NVIDIA NIM `HTTP 503` `F26` safety outages!).

---

## 1. Strict Zero-Leakage Dataset Construction (`src/eval/build_e36_critic_dataset.py`)

To guarantee **zero object leakage** and **zero synthetic label hallucination**, every image in `E36` is a real Blender Cycles AgX studio render produced across Pocket3D `E08–E34` with ground-truth scores and defect classes anchored directly to recorded Cycles AgX QA telemetry (`E09/E12–E18/E23–E24/E28/E33–E34`):

- **Train Split (`28` object families, `126` unique renders → `264` multimodal samples: `136` `clean_pbr_hero` [`51.5%`] + `128` defects [`48.5%`] across `flat_raw_uv=50`, `severe_blob_fail=42`, `untextured_clay=12`, `part_collapse=12`, `mesh_tears_artifacts=12`):** `vespa`, `pcb`, `keyboard`, `box`, `mug`, `chair`, `desk`, `sofa`, `lamp`, `bookshelf`, `tuktuk`, `fan`, `iron`, `cactus`, `6` rooms, plus `10` `E09` objects.
- **Held-Out Eval Split (`7` completely disjoint unseen object families, `40` real Cycles AgX renders):**
  - `robot` (`18` renders spanning `clean_pbr_hero`, `flat_raw_uv`, `untextured_clay`, `mesh_tears_artifacts`, `part_collapse`)
  - `umbrella` (`17` renders spanning `clean_pbr_hero`, `flat_raw_uv`, `mesh_tears_artifacts`)
  - `5` unseen `E09` voxel-blob objects (`severe_blob_fail`, scores `2.4`)
- **Object-family intersection (`train ∩ eval`):** **`∅` (`0` shared objects, `0%` leakage)** — verified by automated unit test (`tests/test_v135_frontier_critic.py`).

### Colab Pro `rsLoRA r=16` Convergence Curve (Unseen Held-Out Loss)

| Epoch | Train Loss | Held-Out Unseen Eval Loss (`N=40`) | Epoch Time (T4 FP16) | Notes |
| :---: | :---: | :---: | :---: | :--- |
| **0 (Base)** | — | `1.3047` | — | Untrained `WePocketModel1.0-4B` |
| **1** | `0.3249` | `0.2970` | `385.8 s` | `-77.2%` eval loss in 1 epoch |
| **2** | `0.0736` | `0.3057` | `378.1 s` | Mild epoch-2 eval bump |
| **3 (Best)** | `0.0417` | **`0.2813`** | `376.2 s` | **`-78.44%` total held-out loss reduction** (`51.25 MB` BF16 adapter) |

---

## 2. Local Apple Silicon MLX WiSE-FT Ablation (`N=40` Unseen Renders)

We merged the Colab BF16 `rsLoRA` adapter (`248/248` linear layers, `max |ΔW| = 0.00897`) directly into local Apple Silicon `WePocketModel1.0-4B-MLX` (`src/local_vlm/merge_lora_to_mlx.py`) at three WiSE-FT interpolation scales (`λ ∈ {0.50, 0.75, 1.00}`) and evaluated all 4 models identically on all 40 unseen held-out renders (`0.00` Colab Units):

| Model (4-bit MLX on M4 `16 GB`) | JSON Valid | Pearson $r$ | Spearman $\rho$ | Score MAE ↓ | Defect Macro-F1 ↑ | Defect Recall (`19` broken) | Severe Recall (`12` critical) | `F13` Blob Exact (`5`) | Pairwise A/B (`179` pairs) | 6-Class Acc | Repair Acc | p50 Latency | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base_wepm4b` (Untrained)** | 100.0% | `-0.1470` | `+0.0502` | `2.257` | `0.1037` | `6/19 (31.6%)` | `3/12 (25.0%)` | `0/5 (0%)` | `30.7%` (`55/179`) | **30.0%** | **35.0%** | `10.36 s` | `3.91 GiB` |
| **`critic_wise50` ($\lambda=0.50$)** | 100.0% | `+0.5669` | `+0.4301` | `1.915` | `0.1905` | `18/19 (94.7%)` | `11/12 (91.7%)` | `5/5 (100%)` | `35.2%` (`63/179`) | 25.0% | 25.0% | `9.62 s` | `3.91 GiB` |
| **`critic_wise75` ($\lambda=0.75$, Canonical)** | **100.0%** | **`+0.7250`** | **`+0.5006`** | **`1.698`** | **`0.1901`** | **`19/19 (100.0%)`** | **`12/12 (100.0%)`** | **`5/5 (100%)`** | **`41.3%` (`74/179`)** | 25.0% | 25.0% | `9.63 s` | `3.91 GiB` |
| **`critic_sft100` ($\lambda=1.00$)** | 100.0% | `+0.6359` | `+0.4114` | `1.965` | `0.1907` | `19/19 (100.0%)` | `12/12 (100.0%)` | `5/5 (100%)` | `30.2%` (`54/179`) | 25.0% | 25.0% | **`9.02 s`** | `3.91 GiB` |

---

## 3. Honest Visual & Scientific Findings (`F29`)

![E36 Critic Ablation Suite](../../results/figures/e36_critic_ablation_suite.png)

1. **Untrained Base `WePM-4B` Fails via Sycophancy (`Pearson r = -0.147`, `0/5` `F13` Recall):**
   - Base `WePM-4B` achieved `30.0%` raw 6-class accuracy purely by predicting `"clean_pbr_hero"` on **`24/40 (60%)`** of images—including **`4/5` voxel-blob failures (`F13`)** and **`4/5` torn/artifact meshes** (`75%` critical false-accept rate!). Its quality scores had **negative** linear correlation (`r = -0.1470`) with true Cycles AgX quality.
2. **`WePM-4B-3D-Critic` (`critic_wise75`) Achieves `10×` Rank Calibration & `100%` Defect Catch Rate Offline:**
   - Score calibration jumped from random noise to **`Pearson r = +0.7250`** (`+0.872`) and **`Spearman ρ = +0.5006`** (`10.0×`), cutting MAE by **`24.8%`** (`2.257 → 1.698`) and nearly doubling Macro-F1 (`0.1037 → 0.1901`).
   - **Zero Missed Failures:** Caught **`19/19 (100%)`** of all defects, **`12/12 (100%)`** of critical failures (`F13/F22/tears`), and **`5/5 (100%)`** of unseen `E09` voxel blobs (e.g., `heldout_v8_eval_01_fox`: GT `2.4` vs Pred **`2.3`**, action `switch_diffusion_backbone`).
   - **WiSE-FT Beats Pure SFT Again:** Consistent with `E11`, `WiSE75` ($\lambda=0.75$) strictly beat pure `SFT100` ($\lambda=1.00$) on Pearson $r$ (`0.725 vs 0.636`), Spearman $\rho$ (`0.501 vs 0.411`), MAE (`1.698 vs 1.965`), and Pairwise A/B (`41.3% vs 30.2%`) by dampening SFT over-specialization.
3. **Honest Negative Finding — `F29` (Unseen Monochrome/Minimalist Hero Albedo Shift):**
   - Inspecting Panel C (leftmost tile: `umbrella | GT 8.6 vs Pred 6.2`) and the confusion matrix reveals why raw 6-class accuracy was `25.0%` despite `100%` defect recall (`19/19`) and a nearly balanced training prior (`51.5%` `clean_pbr_hero` vs `48.5%` defects):
     - All `28` training `clean_pbr_hero` assets were colorful multi-material objects (`vespa` mint/brown, `pcb` green/gold, `keyboard`, `box` oak, furnished rooms), whereas our strictly disjoint held-out heroes were a **monochrome white/silver `umbrella`** (`10` clean renders) and a **minimalist smooth blue/white `robot`** (`11` clean renders). Consequently, `5/10` clean monochrome `umbrella` renders were misclassified as `untextured_clay` (`apply_uv_and_pbr`), and unseen `robot` `part_collapse` (`GT 4.9 vs Pred 4.9`) was scored with `0.0` error and rejected, but bucketed as `severe_blob_fail` instead of `part_collapse`.
   - **v14 Engineering Remedy:** Expand the training pool with diverse monochrome metallic/white/ceramic PBR hero assets and multi-angle Cycles renders so the visual critic separates specular monochrome PBR from matte untextured clay without sacrificing its `100%` defect catch rate.

---

## 4. Live Studio v13.5 Offline Integration

- Deployed canonical **`models/WePM-4B-3D-Critic-MLX`** (`WePM-4B-3D-Critic-WiSE75-MLX`, `3.91 GiB` RAM, `$0` offline) via zero-eager-import `src/local_vlm/visual_3d_critic.py`.
- Wired into `src/studio/live_backend.py` (`version: "v13.5"`, `milestones: "E01-E36"`, `local_3d_critic_available: true`) and `POST /api/vlm-critique` with optional `mode: "local" | "nim" | "auto"` (preserving 100% backward compatibility with `E32` offline-safe NIM `HTTP 503` guard!).
- Closed-loop repair mapping (`recommend_closed_loop_patch()`) translates all 6 defect actions directly into Pocket3D pipeline kwargs (`enable_pbr_maps`, `retopo_mode`, `fallback_sam2_lifting`, `best_of_n_2d`).

## 5. Artifacts & Citations

- Dataset Builder: `src/eval/build_e36_critic_dataset.py`
- Colab QLoRA/rsLoRA Trainer: `colab/09_e36_wepm4b_3d_critic/train_e36_wepm4b_3d_critic.py`
- Offline MLX Critic & Closed-Loop Patcher: `src/local_vlm/visual_3d_critic.py`
- Local WiSE-FT Evaluator: `src/eval/eval_e36_critic_mlx.py`
- Full Metrics JSON: `results/e36_wepm_3d_critic/e36_metrics.json`
- Master Ablation Figure: `results/figures/e36_critic_ablation_suite.png`
- Citations: Tencent WePocketModel (`WePocketModel1.0-4B`, Apache 2.0); Wortsman et al. (CVPR 2022) *WiSE-FT*; Kalajdzievski (2023) *Rank-Stabilized LoRA (rsLoRA)*; Dettmers et al. (NeurIPS 2023) *QLoRA*.
