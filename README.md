# Pocket3D — Local Multimodal VLM + Verifiable Code-to-3D (`sand3d`)

**CP412704 — Artificial Intelligence Workshop II**  
College of Computing, Khon Kaen University · Semester 2, 2026  
Instructor: Dr. Teerapong Panboonyuen (P'Kao)

> **Goal:** Build a Local-First Multimodal 3D Studio powered by a lightweight VLM (`WePocketModel / WePM 1.0`, MLX 4-bit on Apple Silicon M4 16 GB) that generates, verifies, and critiques deterministic 3D models (`sand3d` + Headless Blender), improved systematically via **SFT LoRA/QLoRA/DoRA ablations** and **RLVR (`GRPO`)** on Colab Pro GPUs.

---

## Project Architecture
See [ARCHITECTURE.md](ARCHITECTURE.md) for full technical design, Automated 3D Verifier reward spec, and guardrails.

```
Text / 2D Image → 3D Asset RAG (WePM Embedding) → VLM Code-to-3D (SFT / GRPO) → sand3d + Blender (.glb) → Automated 3D Verifier & Local Visual Critic (WePM JEV)
```

## Roadmap & Progress

| Phase | Weeks | Milestone | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | W2 | Workspace setup (`/Volumes/A`), Colab Pro CLI (`591.4` units, `T4` verified), Course Kickoff | ✅ Done |
| **Phase 1** | W2–3 | Local `WePM 1.0-2B` (MLX 4-bit) + `sand3d 1.7.0` + 3D Asset RAG + Automated Verifier + Baseline Eval | ✅ Done |
| **Phase 2** | W4–7 | SFT Fine-tuning & LoRA Family Ablations (`LoRA` vs `QLoRA` vs `DoRA`) on Colab Pro `L4`/`A100` | ⬜ Next |
| **Phase 3** | W8–12 | Automated 3D Verifier + `GRPO` (RLVR) vs SFT Baseline on Colab Pro `A100` | ⬜ Planned |
| **Phase 4** | W13–14 | End-to-End Local Closed-Loop Prototype on MacBook Air M4 | ⬜ Planned |
| **Phase 5** | W15–16 | Interactive Explainer Showcase Web (Statechart + Three.js `.glb` Compare) + Report + Demo | ⬜ Planned |

---

## Experiment Results Summary
*(Single source of truth: [results/metrics.json](results/metrics.json) · Detailed log: [docs/experiments/E01_phase1_local_baseline.md](docs/experiments/E01_phase1_local_baseline.md))*

### Local Multimodal 3D Asset RAG (`WePM-1.0-2B` MLX 4-bit · `2.55 GiB` Peak RAM · 120 assets / 22 families)
| Modality | Dim | Recall@1 | Recall@5 | Note |
| :--- | :---: | :---: | :---: | :--- |
| Image → 3D | 256-d MRL | **50.0%** | **67.7%** | Identical to 2048-d at 8× smaller storage |
| Image → 3D | 2048-d Full | **50.0%** | **67.7%** | Full dimension baseline |
| Text → 3D | 256-d MRL | **52.9%** | **85.3%** | Strong zero-shot semantic 3D lookup |

### Code-to-3D Evaluation (`10` Verified `sand3d-simready` Validation Samples)
| Run ID | Stage | Model | Method | Syntax Pass | GLB Build Pass | Mean Reward | Peak RAM |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `phase1_v2_wepm2b_zero_shot` | Phase 1 Baseline | `WePM-1.0-2B` (4-bit MLX) | Zero-Shot (Exact API) | **90.0%** | **0.0%** | **0.180** | 2.73 GiB |
| `phase1_v2_wepm2b_rag_1shot` | Phase 1 Baseline | `WePM-1.0-2B` (4-bit MLX) | 1-Shot 3D RAG | **70.0%** | **0.0%** | **0.140** | 2.92 GiB |

![Local 3D Asset RAG](results/figures/phase1_rag_retrieval.png)
![Phase 1 Baseline Eval](results/figures/phase1_baseline_eval.png)

---

## Weekly Lab Log
- **Week 02 (2026-12-07):** Completed Week 02 Attention Lab, linked Colab Pro CLI (`591.40` units), and completed **Phase 1 Local Baseline**: verified `WePM-1.0-2B` MLX 4-bit across all 3 modes (`2.55 GiB` RAM), built Local 3D Asset RAG (`85.3%` Text→3D R@5), built Automated 3D Verifier v1, and established the untuned `0.0%` GLB Build Pass baseline (`wrong_api_args` bottleneck). See [docs/weekly/W02_kickoff.md](docs/weekly/W02_kickoff.md) and [E01_phase1_local_baseline.md](docs/experiments/E01_phase1_local_baseline.md).
