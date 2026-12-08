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
| **Phase 2** | W4–7 | SFT Fine-tuning & LoRA Family Ablations (`LoRA` vs `QLoRA` vs `DoRA` vs `rsLoRA`) on Colab Pro `L4` (`11.58` units) + Merge `rsLoRA → MLX` | ✅ Done |
| **Phase 3** | W8–12 | Automated 3D Verifier v2 + On-Policy `GRPO` (RLVR) vs Short `rsLoRA` SFT Baseline on Colab Pro `L4` (`6.93` units) + Merge `GRPO → MLX` | ✅ Done |
| **Phase 4** | W13–14 | End-to-End Local Closed-Loop Studio on MacBook Air M4 (`WePM` E+J Visual Critic + RAG Repair, **`80%` GLB Pass** in `2.80 GiB` RAM) | ✅ Done |
| **Phase 5** | W15–16 | Interactive Explainer Showcase Web (`web/`, offline Three.js PBR + FSM Statechart + EN/TH) + [Final Report](docs/FINAL_REPORT.md) | ✅ Done (v1) |
| **Phase 6 (v2)** | Season 2 | `WePM-4B` Multi-Domain SFT (`3,613`) + Visual-GRPO v2 (`480` CYCLES rollouts on A100) + `RAG-3613` + **`100%` (`10/10`) Local M4 Closed-Loop** → [E05](docs/experiments/E05_phase6_pocket3d_v2_4b.md) | ✅ Done (v2!) |
| **Phase 8 (v2)** | Season 2 | Live Local Parametric 3D Studio (`~0.1s` Warm Blender) + `RAG-3613` Remix + `4B-SFT`/`4B-GRPO` Generator + Persistent History Gallery + 4-Step Guide | ✅ Live |
| **Phase 7, 9, 10** | Season 2 | Cross-Model/Cross-Paradigm Benchmarks (`Qwen2.5-VL-7B`, `TripoSR/TRELLIS`) · Offline Thai Voice-to-3D (`Whisper LoRA`) · Full Showcase v2 → [ROADMAP_V2_EVOLUTION.md](docs/ROADMAP_V2_EVOLUTION.md) | 🧭 Next |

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

### Phase 2: Fair 4-Way LoRA Family Ablation (`WePM-1.0-2B` · Colab Pro `L4` · `600` train / `20` held-out val · `r=16, 2 epochs`)
*(Detailed report: [docs/experiments/E02_phase2_lora_ablations.md](docs/experiments/E02_phase2_lora_ablations.md))*

| Variant | Peak VRAM | Train Time | Final Loss | Overall20 Syntax | SimReady10 Syntax | GLB Build Pass | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Untuned Base | 4.19 GiB | – | – | 20.0% | 20.0% | 0.0% | Hallucinates `sand3d` API |
| **LoRA (BF16)** | 7.58 GiB | 13.0m | `0.5214` | 10.0% *(5% greedy)* | 20.0% *(10% greedy)* | **5.0% (10% Sim10)** | First compiled `.glb` (`spatula_h01`, **`R=0.995`**) |
| **QLoRA (4-bit)** | **5.26 GiB** | 14.3m | `0.5279` | **30.0%** | **60.0%** | 0.0% | **`-30.6%` VRAM**, highest syntax pass |
| **DoRA (BF16)** | 7.12 GiB | 13.2m | NaN (`0` steps) | 0.0% | 0.0% | 0.0% | Diverged in BF16 on Qwen3.5 + `173s`/sample unmerged |
| **rsLoRA (`α/√r`)** | 7.59 GiB | **11.3m** | **`0.4485`** | 10.0% | 20.0% | 0.0% | **Lowest loss (`-62.9%`) & fastest**, merged to Mac MLX |

![Phase 2 Loss Curves](results/figures/phase2_loss_curves.png)
![Phase 2 Ablation Comparison](results/figures/phase2_ablation_comparison.png)
![Phase 2 VRAM vs Loss Trade-off](results/figures/phase2_vram_speed_tradeoff.png)

### Phase 3: On-Policy GRPO-RLVR vs Short-Program SFT Baseline (`WePM-1.0-2B` · Colab Pro `L4` · `6.93` units · `50` steps × `G=4` rollouts)
*(Detailed report: [docs/experiments/E03_phase3_grpo_rlvr.md](docs/experiments/E03_phase3_grpo_rlvr.md))*

| Stage / Model | Overall20 Syntax | Overall20 GLB Pass | Overall20 Reward | SimReady10 GLB Pass | SimReady10 Reward | Reward Hack Flags | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Untuned Base | 20.0% | 0.0% (`0/20`) | `0.040` | 0.0% (`0/10`) | `0.040` | `0` | Hallucinates `sand3d` API |
| **SFT Baseline** (`sft_short_rslora`) | **35.0%** | 10.0% (`2/20`) | `0.170` | 20.0% (`2/10`) | `0.295` | `0` | Clean short-code SFT + nucleus decoding (`2` `.glb` built) |
| **GRPO-RLVR** (`grpo_rlvr`, `β_KL=0.04`) | 30.0% | **25.0% (`5/20`)** | **`0.277`** | **50.0% (`5/10`)** | **`0.518`** | **`0`** | **2.5× GLB Pass (`+75.8%` Sim10 reward)**; visual audit revealed single-loft proxy gaming → motivates Phase 4 Visual Critic! |

- **Local MacBook Air M4 MLX 4-bit Deployment (`models/WePM-2B-MLX-Pocket3D-GRPO`):** Merged `186/186` layers (`max |dW|=0.00578`), verified 100% offline Image→`sand3d`→`.glb` in **`10.84s` gen + `1.45s` compile (`reward=1.000`, `5,756` faces)** at **`2.543 GiB` Peak Metal RAM**.

![Phase 3 GRPO Reward Curve](results/figures/phase3_grpo_reward_curve.png)
![Phase 3 SFT vs GRPO Eval](results/figures/phase3_sft_vs_grpo_eval.png)
![Phase 3 KL and Hacking Monitor](results/figures/phase3_kl_and_hacking_monitor.png)

### Phase 4: Local Closed-Loop Studio (`MacBook Air M4` · 100% Offline MLX 4-bit · `2.80 GiB` Peak RAM)
*(Detailed report: [docs/experiments/E04_phase4_closed_loop_studio.md](docs/experiments/E04_phase4_closed_loop_studio.md) · CLI: `src/studio/pocket3d_studio.py`)*

| Stage / System | Runtime | SimReady10 Syntax | SimReady10 GLB Pass | Mean Geom Reward | Composite Visual Score | Peak Memory |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 1 Untuned Base | Local M4 | 90.0% | 0.0% (`0/10`) | `0.180` | – | 2.73 GiB |
| Phase 3 SFT Baseline (`sft_short_rslora`) | Colab L4 | 70.0% | 20.0% (`2/10`) | `0.295` | – | 7.60 GiB |
| Phase 3 GRPO-RLVR (Single-Pass) | Colab L4 | 60.0% | 50.0% (`5/10`) | `0.518` | – | 9.75 GiB |
| **Phase 4 Local MLX GRPO (Pass 1, `k=1`)** | **Local M4** | 30.0% | 30.0% (`3/10`) | `0.300` | `0.257` | 2.54 GiB |
| **Phase 4 Local Closed-Loop (`k ≤ 3`)** | **Local M4** | **90.0%** | **80.0% (`8/10`)** | **`0.820`** | **`0.661`** | **2.80 GiB** |

![Phase 4 Progression Across Phases](results/figures/phase4_progression_across_phases.png)
![Phase 4 Visual Critic and Loop](results/figures/phase4_visual_critic_and_loop.png)

### Phase 6: Pocket3D v2 (`WePM-4B` Multi-Domain SFT + Visual-GRPO v2 + `RAG-3613` + Local M4 `100%` Closed-Loop)
*(Detailed report: [docs/experiments/E05_phase6_pocket3d_v2_4b.md](docs/experiments/E05_phase6_pocket3d_v2_4b.md) · Colab Pro `A100-80GB` `212.7m` + 100% Local M4 MLX 4-bit `< 4.21 GiB`)*

| Model / System | Runtime | Pass@1 `.glb` | Closed-Loop `.glb` (`k≤3`) | Mean Reward | Composite Visual (`C`) | Visual Sim (`Mode E`) | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WePM-4B-Base` (Untuned) | Local M4 | 0.0% (`0/10`) | 20.0% (`2/10`) | `0.356` | `0.219` | `0.722` | 4.39 GiB |
| `WePM-4B-SFT` (`rsLoRA r=32`, `3,613` multi-domain) | Colab A100 | 60.0% (`6/10`) | 60.0% (`6/10`) | `0.578` | – | **`0.847`** | 11.12 GiB |
| `WePM-4B-GRPO-v2` (`480` live `CYCLES` rollouts) | Colab A100 | **90.0%** (`9/10`) | **90.0%** (`9/10`) | `0.791` | – | `0.764` | 11.41 GiB |
| **`WePM-4B-GRPO-v2` Local Closed-Loop** | **Local M4** | **90.0%** (`9/10`) | **100.0%** (`10/10`) | **`1.000`** | `0.840` | `0.745` | **4.19 GiB** |
| **`WePM-4B-SFT` Local Closed-Loop** 🏆 | **Local M4** | 70.0% (`7/10`) | **100.0%** (`10/10`) | **`1.000`** | **`0.926`** | **`0.857`** | **4.21 GiB** |

- **Multi-Domain `26`-Asset Cloud Eval:** `CAD-10` jumped `0% → 90%` (`9/10`), `MultiPart-OOD-6` hit `83.3%` (`5/6`), `Overall-26` hit **`88.5%` (`23/26`)** with **`100%` syntax pass**.
- **Best-Paper Scientific Discovery:** Honest visual inspection exposed **2nd-Order "2-Primitive Conservative Collapse"** starting at GRPO Step 80 (`vis 0.847 → 0.764`, `-28%` token length); pairing Stage A **`WePM-4B-SFT`** with **Local M4 Verifier-Guided Closed-Loop Repair** achieved **`100%` (`10/10`)** pass, **`C=0.926`**, **`vis=0.857`**, `0` proxy flags, `10/10` early exits, and faster latency (`91.7s` vs `107.4s`), plus a 4-mesh glossy red sphere OOD Pokéball (`C=0.848`)!

![Phase 6 Scaling and Visual Audit](results/figures/phase6_scaling_2b_vs_4b.png)
![Phase 6 GRPO v2 Dynamics](results/figures/phase6_grpo_v2_dynamics.png)
![Phase 6 Multi-Domain and Local M4](results/figures/phase6_domain_breakdown_26.png)

---

## Weekly Lab Log
- **Season 2 / Phase 6 & 8 (2026-12-09):** Completed **Phase 6 (`Pocket3D v2: WePM-4B`)** end-to-end on Colab Pro `A100-80GB` (`212.7m`, `0` active sessions, `499.74` units left) + 100% offline Apple Silicon M4 deployment (`3.95–4.21 GiB` Peak Metal RAM): harvested `3,613` multi-domain A+ recipes + built **`RAG-3613`**, merged BOTH `WePM-4B-MLX-Pocket3D-SFT` and `WePM-4B-MLX-Pocket3D-v2` with verified 3-Mode (`G/E/J`) retention, hit **`90%` Cloud Pass@1** (`CAD-10 90%`, `Overall-26 88.5%`), proved **`100%` (`10/10`) Local M4 Closed-Loop Pass** (`4B-SFT` Pareto-dominating `4B-GRPO-v2` at `C=0.926`, `vis=0.857`, `0` proxy flags, `91.7s` + 4-mesh OOD Pokéball `C=0.848`), and upgraded **Phase 8 Live Parametric 3D Studio** (`http://127.0.0.1:8765/`) to **`3,613` RAG-Remix + 4B-SFT/4B-GRPO + Persistent History Gallery**. See [E05_phase6_pocket3d_v2_4b.md](docs/experiments/E05_phase6_pocket3d_v2_4b.md).
- **Week 02 / Phase 5 (2026-12-08):** Completed **Interactive Explainer Showcase Website (`web/`)** & **[Final Technical Report](docs/FINAL_REPORT.md)** — 100% offline-ready (`python3 web/serve.py --port 8765`), featuring an executable hand-inked architectural Statechart driven by real Phase 4 traces, dual synchronized Three.js PBR `.glb` Comparator (`10` assets / `28` variants including Ground Truth, LoRA, SFT, GRPO, and Closed-Loop), interactive data-driven SVG charts (`metrics.json`), `EN / ไทย` instant toggle, Honest Failure Log, and verified live browser QA across `1440px` desktop & `390px` mobile (`0` console errors, `0` horizontal overflow).
- **Week 02 / Phase 4 (2026-12-08):** Built and benchmarked **End-to-End Local Closed-Loop Pocket3D Studio** (`src/studio/pocket3d_studio.py` + `visual_critic.py` + `rag_3d/retriever.py`) running **100% offline on MacBook Air M4** in a single `2.795 GiB` 4-bit MLX model (`WePM-2B-MLX-Pocket3D-GRPO`, verified 3-mode retention across G/E/J). On matched `SimReady 10`, Closed-Loop (`k ≤ 3`) boosted executable `.glb` build pass from **`30% → 80%` (`8/10`)** (surpassing Cloud L4 BF16 GRPO's `50%` single-pass!), mean reward **`0.300 → 0.820`**, composite visual-semantic score **`0.257 → 0.661`**, improved `7/10` items, and caught + refined single-loft proxy gaming on `spatula_h01` (`proxy: 1 → 0`, `1 → 2` meshes). See [E04_phase4_closed_loop_studio.md](docs/experiments/E04_phase4_closed_loop_studio.md).
- **Week 02 / Phase 3 (2026-12-08):** Completed **On-Policy GRPO-RLVR vs Short-Program `rsLoRA` SFT Baseline** on Colab Pro `NVIDIA L4` (`6.93` compute units spent, `572.89` remaining): `GRPO-RLVR` (`50` steps × `G=4` parallel live `sand3d->GLB` rollouts, `β_KL=0.04`) boosted held-out `SimReady10` `.glb` build pass **2.5× (`20% → 50%`)** and mean reward **`+75.8%` (`0.295 → 0.518`)** with `0` explicit reward-hack flags and `0` runtime crashes. Visual audit of 4-view Blender renders uncovered subtle single-loft structural mode collapse (geometry-only proxy gaming) — directly motivating Phase 4's Local Visual Critic (`WePM` JEV). Merged `GRPO` (`186` layers) to `WePM-2B-MLX-Pocket3D-GRPO` and verified 100% local M4 MLX 4-bit `.glb` generation (`2.543 GiB` Peak Metal RAM, `R=1.000`). See [E03_phase3_grpo_rlvr.md](docs/experiments/E03_phase3_grpo_rlvr.md).
- **Week 02 / Phase 2 (2026-12-07):** Ran fair 4-way LoRA ablation (`LoRA`, `QLoRA`, `DoRA`, `rsLoRA`) on Colab Pro `NVIDIA L4` (`11.58` compute units spent, `579.82` remaining): `rsLoRA` achieved lowest loss (`1.21 → 0.4485`, fastest `11.3m`), `QLoRA` saved `30.6%` VRAM (`5.26 GiB`) and hit `60%` SimReady10 syntax pass, `LoRA` built our first verified `.glb` (`spatula_h01`, `R=0.995`), and `DoRA` diverged in BF16 (`opt_steps=0` + 5× slower unmerged eval). Merged winning `rsLoRA` (`186` layers) back into local Apple Silicon MLX (`WePM-2B-MLX-Pocket3D-rsLoRA`). See [E02_phase2_lora_ablations.md](docs/experiments/E02_phase2_lora_ablations.md).
- **Week 02 (2026-12-07):** Completed Week 02 Attention Lab, linked Colab Pro CLI (`591.40` units), and completed **Phase 1 Local Baseline**: verified `WePM-1.0-2B` MLX 4-bit across all 3 modes (`2.55 GiB` RAM), built Local 3D Asset RAG (`85.3%` Text→3D R@5), built Automated 3D Verifier v1, and established the untuned `0.0%` GLB Build Pass baseline (`wrong_api_args` bottleneck). See [docs/weekly/W02_kickoff.md](docs/weekly/W02_kickoff.md) and [E01_phase1_local_baseline.md](docs/experiments/E01_phase1_local_baseline.md).
