# Experiment E01 — Phase 1 Local Baseline (`WePM-1.0-2B` MLX 4-bit + `sand3d 1.7.0`)

**Date:** 2026-12-07  
**Hardware:** MacBook Air M4 (16 GB Unified RAM) · Storage on External SSD `/Volumes/A/AI Workshop II`  
**Model:** `tencent/WePocketModel1.0-2B-MLX` (4-bit quantization at load time, group size 64)  
**Dataset:** `Sandflow/sand3d-simready` (CC BY 4.0 · 200 train / 140 val downloaded locally)

---

## 1. Local 3-Mode Verification (Apple Silicon MLX 4-bit)
- **Model Load Time:** `5.37s` (`2.22 GiB` initial RAM)
- **Peak Metal RAM (all 3 modes active):** **`2.552 GiB`** (fits comfortably on 16 GB laptop!)
- **Generation (`5.42s`):** Accurately described a 3D multimeter render's geometric parts (`rectangular body, central circular button, small square screen`).
- **Multimodal Embedding (`1.08s/image`, 256-d MRL):** Strong cross-modal separation (`sim(imgA, txtA)=0.8297` vs `0.5552`; `sim(imgB, txtB)=0.8564` vs `0.6464`).
- **Structured Decision / JEV (`1.12s`):** Image-conditioned 3D QA critic returned calibrated probabilities (`pass_clean: 78.2%`, `minor_flaw: 19.4%`, `broken: 2.4%`).

## 2. Local Multimodal 3D Asset RAG Benchmark (`120` indexed assets · `22` families · `34` in-vocab val queries)
| Query Modality | Embedding Dim | Family Recall@1 | Family Recall@5 | Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| **Image → 3D** | 256-d MRL | **50.0%** | **67.7%** | 2.55 GiB |
| **Image → 3D** | 2048-d Full | **50.0%** | **67.7%** | 2.55 GiB |
| **Text → 3D** | 256-d MRL | **52.9%** | **85.3%** | 2.55 GiB |

- **Key Insight:** MRL `256-d` achieved **identical** retrieval recall to full `2048-d` vectors at **8× smaller storage**!

## 3. Automated 3D Verifier v1 Validation
- **AST Safety Gate:** Blocks banned imports (`os`, `subprocess`, etc.) and calls (`eval`, `exec`, `open`) before execution (`reward = 0.00`).
- **Ground-Truth Validation (`sand3d-simready`):** `4/5` initial probes compiled cleanly to `.glb` (`2.5s–10.8s`, `7,522–30,718` faces, `reward = 1.000`); `1/5` (`screen_hospital_b09`) cleanly hit the `25s` timeout guard.

## 4. Untuned Base Code-to-3D Evaluation (`10` verified diverse validation items)
| Run ID | Method | Syntax Pass | GLB Build Pass | Mean Reward | Avg Gen Time | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `phase1_v2_wepm2b_zero_shot` | Zero-Shot (Exact API Prompt) | **90.0%** | **0.0%** | **0.180** | 30.3s | 2.73 GiB |
| `phase1_v2_wepm2b_rag_1shot` | 1-Shot 3D RAG (Exact API Prompt) | **70.0%** | **0.0%** | **0.140** | 33.4s | 2.92 GiB |

### Root-Cause Failure Analysis
- **Dominant Failure Mode (`wrong_api_args`: 8/10 Zero-Shot, 7/10 RAG):** The untuned 2B VLM understands the 3D object visually and writes valid Python (`90%` syntax pass), but reverts to OpenSCAD/CadQuery priors despite exact `sand3d 1.7.0` docs in the prompt — e.g., `s3d.box(60, 20, 10)` (omitting mandatory `name` string) or `s3d.box(width=100, depth=20, height=10)` (inventing `width/depth/height` kwargs instead of `w, d, h`).
- **Secondary Failure Mode (`syntax_or_format`: 3/10 in 1-Shot RAG):** Retrieving complex multi-part `sand3d` examples caused the 2B model to emit longer scripts that truncated at `max_new_tokens=384`.

### Failed Run Log ("A failed run is still a result")
- **Phase 1 v1 (archived in `results/metrics.json → failed_runs`):** Our initial prompt cheat sheet mistakenly wrote `s3d.cyl`/`s3d.rot` instead of `sand3d 1.7.0`'s real `s3d.cylinder`/`s3d.at(..., rx, ry, rz)`. Auditing the traceback caught this immediately; we logged v1 honestly and re-ran v2 with verified `inspect.signature` docs.

## 5. Conclusion & Next Step (Phase 2)
Prompting & 1-shot RAG alone leave `WePM-1.0-2B` at **`0.0%` GLB Build Pass** on the unseen `sand3d` DSL, while its vision, embedding (`85.3%` Text→3D R@5), and decision heads already perform strongly in `< 3 GiB` RAM. This cleanly motivates **Phase 2 (SFT LoRA vs QLoRA vs DoRA on Colab Pro `L4`/`A100`)** to internalize exact `sand3d` syntax and geometry priors!

## Figures
- `results/figures/phase1_rag_retrieval.png`
- `results/figures/phase1_baseline_eval.png`
