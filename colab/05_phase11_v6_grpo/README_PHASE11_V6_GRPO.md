# Pocket3D Phase 11 (v6) — Clean Dataset + On-Policy Multi-Part GRPO (Ready for Colab Pro)

> **Status:** Prepared locally (`0` Colab Units spent). Ready to launch on Colab Pro **A100 (40 GB)** once Phase 1 M4 upgrades are tested and approved by the user.

## What Phase 2 Fixes (Grounded in Master Ball & Violin Forensics)

1. **Zero `#888888` Blueprint Poisoning (`build_v6_clean_dataset.py`):**
   - Root cause in v5: `build_track_a_v5_dataset.py:443` defaulted Pillar 2 `rag_rich` parts to `"color_hex": "#888888"` when scripts used RGB float tuples instead of `pk.pbr(..., color="#...")`.
   - Fix: Scrubs gray-poisoned Pillar 2 rows and extracts true hex + RGB-tuple palettes cleanly.
2. **Color-Diversity & Multi-Part RLVR Reward (`train_phase11_v6_grpo.py`):**
   - Initializes directly from **`Pocket3D-Coder-7B-v5`** BF16 LoRA (`err/delta = 0.000%`).
   - Runs **On-Policy GRPO (`G=4`)** across 31 parametric archetypes + 10 hard OOD multi-part prompts (`Master Ball`, `Great Ball`, `Espresso Machine`, `Vintage Radio`, `Drone`, etc.) using live headless Blender (`bpy` + `sand3d` + `p3d_kit`) verification:
     $$R_{\text{v6}} = 0.20\,R_{\text{compile}} + 0.30\,R_{\text{connected}(0\text{mm})} + 0.20\,R_{\text{color\_diversity}} + 0.20\,R_{\text{parts}} + 0.10\,R_{\text{param}}$$
   - Hard-zeros `R_color_diversity = 0.0` whenever a multi-color target collapses to 1 single hex color!
3. **Zero-Waste Colab Pro Discipline:**
   - Estimated budget: **~10–14 Compute Units** (~45–60 min on A100 40 GB).
   - Auto-syncs `pocket3d_coder_7b_v6_grpo_adapter.zip` to Google Drive every 20 GRPO steps.
   - Deployed on MacBook Air M4 via our proven **Lossless Runtime BF16 MLX LoRA** loader (`err/delta = 0.000%` — never re-quantize merged 4-bit weights!).

## Quick Run Steps (When User Approves Phase 2)

1. Locally on M4 (`0` Colab Units):
   ```bash
   "/Volumes/A/AI Workshop II/.venvs/sand3d-bpy/bin/python" \
     "/Volumes/A/AI Workshop II/colab/05_phase11_v6_grpo/build_v6_clean_dataset.py"
   ```
2. Upload `data/phase11_v6_dataset/grpo_v6_prompts.jsonl`, `pocket3d_coder_7b_v5_adapter.zip`, and `train_phase11_v6_grpo.py` to Google Drive `/MyDrive/Pocket3D_Phase11_v6_GRPO/`.
3. Launch on Colab Pro A100:
   ```bash
   python -u /content/drive/MyDrive/Pocket3D_Phase11_v6_GRPO/train_phase11_v6_grpo.py \
     --init-v5-adapter /content/v5_adapter \
     --prompts-jsonl /content/drive/MyDrive/Pocket3D_Phase11_v6_GRPO/grpo_v6_prompts.jsonl \
     --p3d-src-dir /content/pocket3d_src \
     --steps 120 --group-size 4 --lr 6e-6
   ```
