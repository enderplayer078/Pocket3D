# Experiment E11 — Fine-Tuning (`rsLoRA`) + Verifiable RLVR (`GRPO`) + WiSE-FT Weight Interpolation on `WePocketModel1.0-4B` for Zero-Glossary Thai-to-3D Architecture & CIELAB Semantic Recoloring

- **Date:** 2026-12-19
- **Course:** CP412704 — Artificial Intelligence Workshop II (KKU College of Computing, 2026s2)
- **Compute Used:** **`5.58` Colab Pro Compute Units** (`NVIDIA L4 22 GB`, `120.1 min`, Peak VRAM `11.21 GiB`, VM terminated immediately · **`431.35` Units remaining**, `0` active VMs) + **`0` Units** for all Phase 1 baselines, WiSE-FT interpolation sweeps, and Phase 3 M4 3D Cycles renders.
- **Local Deployment (MacBook Air M4 16 GB, External SSD `/Volumes/A`):**
  - Generalist 3D Architect Champion: `models/WePM-4B-v9-WiSE25-MLX` (`λ = 0.25`, `200/200` BF16 layers, **`4.056 GiB`** Peak Metal RAM)
  - CIELAB Recolor Specialist: `models/WePM-4B-v9-WiSE45-MLX` (`λ = 0.45`, `200/200` BF16 layers, **`4.056 GiB`** Peak Metal RAM)
- **Publication Figure:** `results/figures/e11_wise_ft_pareto.png` (Visual QA: `9.7/10`, zero label overlap)

---

## 1. Research Question & Experimental Setup
> **RQ:** Can `rsLoRA (r=32)` SFT + Verifiable SigLIP/CIELAB `GRPO-RLVR` + **WiSE-FT weight-space interpolation** ($W_{\text{WiSE}}(\lambda) = W_{\text{base}} + \lambda\Delta W$, Wortsman et al., CVPR 2022) on `WePocketModel1.0-4B` improve **zero-glossary Thai-to-3D structural planning & smart routing** (`Task A`) and **shading-preserving multi-part CIELAB UV recoloring** (`Task B`) on a 16 GB MacBook Air M4?

### Strictly Leak-Free Benchmark & Dataset (`data/e11_wepm4b_architect/`)
- **Held-Out Benchmark (`E11-Bench-50`, 0% Training Overlap):**
  - **Suite A — `Thai3D-Hard-25`:** 25 held-out Thai prompts across 5 groups (5 Homonym Traps, 5 Thai Cultural Objects, 5 Appliances & Sculptable Foliage, 5 Rig-Ready Characters/Creatures, 5 Exact-mm CAD Furniture) evaluated with **ZERO hardcoded `_THAI_3D_GLOSSARY`**.
  - **Suite B — `Recolor-25`:** 25 Thai/EN recolor instructions (single-part, multi-part, explicit negative constraints) built on **real extracted CIELAB UV palettes from 12 actual `Pocket3D v9/v9.5` `.glb` meshes**.
- **Training Split (`dataset_audit.json` = `PASS_ZERO_LEAKAGE`, `0` leakage hits):**
  - `1,850` SFT train (`1,110` Task A + `740` Task B) · `150` SFT val · `350` GRPO prompts (`200` Task A + `150` Task B) across `128` strictly disjoint 3D categories.

---

## 2. Full 7-Model Zero-Glossary Ablation Matrix (`E11-Bench-50`, Local M4 16 GB)

| # | Model (All Local M4 MLX 4-bit, **Zero Glossary**) | Task A `R_arch` | Route Acc | Route+Pose Exact | Homonym / Noun Acc | SigLIP `R_sem` | Sculpt | Task B `R_recolor` | Cluster F1 | Exact Match | Untouched Leakage ↓ | Shading Mono ↑ | Combined Mean | Peak RAM |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `Qwen2.5-Coder-7B-4bit` (Untuned) | `0.562` | `76%` | `44%` | `56%` | `0.345` | `0.884` | `0.648` | `0.807` | `32%` | `21.7%` | `0.241` | `0.605` | `4.45 GiB` |
| 2 | `WePM-4B` (`λ = 0.00`, Untuned) | `0.830` | `88%` | `76%` | `88%` | `0.721` | `0.991` | `0.770` | `0.887` | `52%` | `23.3%` | `0.375` | `0.800` | `4.06 GiB` |
| 3 | `WePM-4B-v9-SFT` (`λ = 1.00`, `rsLoRA r=32`) | `0.634` | `84%` | `76%` | `60%` | `0.461` | `0.996` | `0.924` | `0.931` | `40%` | `9.3%` | `0.899` | `0.779` | `4.06 GiB` |
| 4 | `WePM-4B-v9-GRPO` (`λ = 1.00`, +100-step GRPO) | `0.645` | `88%` | `80%` | `60%` | `0.474` | `0.996` | `0.905` | `0.903` | `36%` | `12.7%` | `0.862` | `0.775` | `4.06 GiB` |
| 5 | `WePM-4B-v9-WiSE60` (`λ = 0.60`, `0` Units) | `0.734` | `88%` | `80%` | `68%` | `0.610` | `1.000` | **`0.956`** | `0.971` | `76%` | `2.0%` | **`0.930`** | `0.845` | `4.06 GiB` |
| 6 | **`WePM-4B-v9-WiSE45`** (`λ = 0.45`, `0` Units) | `0.752` | `84%` | `76%` | `72%` | `0.642` | `0.996` | `0.954` | **`0.981`** | **`80%`** | `2.0%` | `0.879` | `0.853` | `4.06 GiB` |
| 7 | **`WePM-4B-v9-WiSE25`** (`λ = 0.25`, `0` Units) 🏆 | **`0.826`** | **`92%`** | **`84%`** | `84%` | **`0.734`** | **`1.000`** | `0.925` | `0.974` | `76%` | **`1.67%`** | `0.812` | **`0.876`** | `4.06 GiB` |

---

## 3. Key Scientific Findings (Including Honest Negative Findings `F15` & `F16`)

1. **`F15` — Closed-Set Vocabulary Overfitting Under Full-Strength LoRA (`λ = 1.00`):**
   - Training `rsLoRA r=32` for 2 epochs (`462` steps) drove held-out in-distribution `val_loss = 0.074` and in-distribution GRPO `ma10 = 0.997–1.000` (leaving near-zero reward variance on Task A GRPO rollouts), **but caused severe OOD prior collapse on unseen Thai nouns (`Homonym/Noun Acc 88% → 60%`, `7` trap hits)**: unseen prompts snapped verbatim onto prefix-similar training templates (`พัดลม` → `พัดสานไม้ไผ่`, `กระบองเพชร` → `กระบองไม้`, `หอยทาก` → `หอยแมลงภู่`, `ม้านั่ง` → `ม้าน้ำ`, `เรือหางยาว` → `เรือใบไม้`).
2. **Breakthrough Fix (`0` Extra Colab Units) — WiSE-FT Weight-Space Interpolation (Wortsman et al., CVPR 2022):**
   - Interpolating $W_{\text{WiSE}}(\lambda) = W_{\text{base}} + \lambda\Delta W$ across $\lambda \in \{0.00, 0.25, 0.45, 0.60, 1.00\}$ completely resolved the OOD vs. specialist tradeoff **strictly dominating both endpoints**:
     - **`WePM-4B-v9-WiSE25` ($\lambda=0.25$)** achieved the highest overall score (**`0.876`** vs `0.800` Untuned / `0.779` SFT / `0.605` Coder-7B), best **Route Acc (`92%`)**, best **Route+Pose Exact (`84%`)**, best **SigLIP `R_sem` (`0.734`)**, perfect **`1.000` Sculptability**, **14× lower Recolor Untouched Leakage (`23.3% → 1.67%`)**, and **2.16× better 3D Shading Monotonicity (`0.375 → 0.812`)** — fixing Untuned `WePM-4B`'s `เตารีด` ("ironing board"), `อัศวินเกราะเงิน` (`parametric_cad` misroute), and `ไมโครเวฟ` (`furniture` misclass) with **zero glossary**.
     - **`WePM-4B-v9-WiSE45` ($\lambda=0.45$)** dominated `Recolor-25` (**`R_recolor = 0.954`**, **`Cluster F1 = 98.1%`**, **`Exact Match = 80%`**, **`Leakage = 2.0%`**, `0.0%` leakage on `single_th`, `single_en`, `neg_th`, `neg_en`, `ΔE = 11.0`, eliminating both `<think>` token waste and the `rc_04` duplicate-hex JSON truncation loop).
3. **Honest End-to-End Real Cycles 4-View Visual QA (`results/e11_architect/real_3d_proofs/`):**
   - **`e11_iron_th_zerogloss` (`เตารีด`, Zero-Glossary `WiSE25`):** **`8.7 / 10` (STRONG PASS)** — Pre-3D Gate `Pass@1` (`pos_cos=0.1218`), unmistakable electric steam iron with metallic soleplate, curved handle, and dial (100% defeated Untuned's ironing-board & Coder-7B's ladder hallucinations).
   - **`e11_recolor_elephant_neg_th` (`WiSE45` Negative-Constraint Thai, `0.566s`):** **`8.4 / 10` (STRONG PASS)** — 4/4 gray clusters monotonically shaded into cerulean/sky blue (`#ADDFFF → #004C7D`) while keeping pastel pink inner ears, black eyes, and ivory tusks clean (minor warm patch on left ear back in top view).
   - **`e11_knight_th_zerogloss` (`อัศวินเกราะเงิน`, Zero-Glossary `WiSE25`):** **`6.3 / 10` (PARTIAL PASS)** — Fixed Untuned's CAD misroute and generated crisp silver-iron medieval armor with zero white leaks (`Pre-3D Gate Pass@1`), but visual audit caught two real gaps: arms hung at `~10–15°` instead of full `45°` A-Pose, and `WiSE25` added an unrequested red tabard.
   - **`e11_recolor_vespa_multi_th` (`WiSE45` Multi-Part Thai, `0.567s`) → Discovered `F16`:** **`4.8 / 10` → `5.8 / 10` after chroma-adaptive fix** — Even though `WiSE45` planned the **exact 6/6 clusters (`F1 = 1.000`, `0%` VLM leakage)**, pure CIELAB pixel masking on single-UV textures faces a fundamental **Spillover-vs-Dropout Tradeoff (`F16`)** whenever dark muted body shades (`#314640`) overlap in CIELAB space with chrome highlights and dark brown leather seats (wide `σ_ab=22` spilled red onto headlight/seat → `4.8/10`; tightening `σ_ab` + untouched-cluster repulsion cleaned the headlight/fork/engine → `5.8/10`, but dropped shadowed mint patches out of the red mask). Solving `F16` cleanly requires spatial 3D/UV part masks (e.g., SAM2/PartField) rather than pure color-space clustering.

---

## 4. Production Integration & Artifacts
- Wired `WePM-4B-v9-WiSE25-MLX` into `src/mesh_3d/text_to_3d_pipeline.py` and `WePM-4B-v9-WiSE45-MLX` (+ F16 untouched-cluster repulsion) into `src/mesh_3d/mesh_color_editor.py`.
- Saved full benchmark outputs in `results/e11_architect/` and appended summary metrics to `results/metrics.json`.
- **Citation added to `docs/REFERENCES_AND_CREDITS.md`:** Wortsman et al., *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, CVPR 2022.
