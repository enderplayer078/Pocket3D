# Pocket3D — End-to-End Local Multimodal AI Studio: Bilingual Speech (TH/EN) → Text/Image → Code & Hybrid 3D Models → Rig-Ready & Animation

**CP412704 — Artificial Intelligence Workshop II**  
College of Computing, Khon Kaen University · Semester 2, 2026  
Instructor: Dr. Teerapong Panboonyuen (P'Kao)

[![Live Showcase](https://img.shields.io/badge/Live_3D_Showcase-GitHub_Pages_(v9.8)-0f766e?style=flat-square)](https://enderplayer078.github.io/Pocket3D/) [![Milestones](https://img.shields.io/badge/Experiments-E01%E2%80%93E18_Verified-0369a1?style=flat-square)](results/metrics.json) [![Local AI](https://img.shields.io/badge/Runtime-100%25_Local_Apple_Silicon_M4-111827?style=flat-square)](#live-studio-quickstart-http1270018765)

> **Live Interactive 3D Showcase & Research Ledger:** https://enderplayer078.github.io/Pocket3D/  
> **Vision:** A 100% Local-First Multimodal AI Creation Pipeline running on consumer hardware (MacBook Air M4 16 GB + Colab Pro fine-tuning) covering the complete creative workflow:  
> **Bilingual Thai/English Speech → Text (`Whisper + LoRA`) → Multimodal VLM Planning & Smart Routing (`WePM-4B WiSE-FT`) → Hybrid 3D Generation (`Multi-Mesh Parametric CAD` + `Smart 0.6B↔1.1B Auto-Router` + `Shadow-Proof Thin-Part Rescue & 2048px Multi-View UV` + `SAM 2.1 Semantic Multi-Mesh` + `True glTF 2.0 PBR` + `0.27s Direct Voxel` + `Live CIELAB Recolor`) → Universal Rig-Ready Export (`.fbx / .glb / .obj`) → Local Auto-Rigging & Animation.**

---

## System Architecture (`Pocket3D v9.8` Smart Auto Mode)

```text
[Stage 1 · Speech]   Thai / English Voice ──► Local ASR (Whisper + LoRA) ──► Clean Prompt Text
                                                                                   │
[Stage 2 · Brain]    Text / 2D Image ──► WePM-4B-v9 WiSE-FT (E11 · Zero Glossary · 92% Route · 1.67% Leak)
                                              │                                    │
                     ┌────────────────────────┴──────────────────────┐             │
                     ▼ (Furniture / Exact-mm CAD)                    ▼ (Open-Vocab / Characters / Props / Electronics)
[Stage 3 · 3D Gen]   RAG-3877 + Qwen2.5-Coder-7B / Track A v5        Z-Image-Turbo 4-bit (Warm Batch + SigLIP Gate)
                     (Multi-Mesh 4–15 parts + Live mm Sliders)       ──► E18 Smart Backbone Auto-Router (8/8):
                                                                         • General / Thin / Curved → Hunyuan3D-2mini (0.6B) + E13 Rescue
                                                                         • Rigid Electronics / PCB → Hunyuan3D-2.0-turbo (1.1B · 6.17 GiB)
                                                                         • Real Turntable Captures → Hunyuan3D-2mv-turbo (Advanced)
                                                                     ──► 2048px Leak-Proof Multi-View UV (+ 2.11× Pass-2 UV Cache & LAB Seam)
                                                                     ──► E16 SAM 2.1 + 3D Geometry Semantic Multi-Mesh (9.7/9.2/8.9)
                                                                     ──► E17 True glTF 2.0 PBR Maps (MetallicRoughness + Normal · 8.93/10)
                                                                     ├──► 0.27s Torch-Free Direct Voxel (64³–128³)
                                                                     └──► <0.57s Live Thai/EN Part-Exact CIELAB 3D Recolor
                                                                                   │
[Stage 4 · Rigging]  Blender 5.3 bpy Auto-Prep (0.36s, 16K Manifold, Z=0 Grounded) ──► .fbx / .glb / .obj
                     ──► Local Auto-Rigging & Animation (UniRig / Rigify / Mixamo Compatible)
```

- **Full Academic Citations & Open-Source Licenses (20 Components):** [docs/REFERENCES_AND_CREDITS.md](docs/REFERENCES_AND_CREDITS.md)
- **Single Source of Truth Metrics (`E01–E18`):** [results/metrics.json](results/metrics.json)
- **Architecture & Guardrails:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Full Experiment Progression (`E01 → E18`)

> **Scientific Honesty Principle:** *"A failed run is still a result. Show it."* Every experiment below includes real Blender Cycles renders and honest failure forensics (`F01–F18`), including our negative results in `E09` (`F13` blind 7B spatial ceiling), `E11` (`F15` LoRA overfitting, solved via WiSE-FT), and `E15` (`F18` synthetic multi-view conflict on `2mv-turbo`).

| Exp | Milestone | Key Models / Method | Verified Result (Real Visual QA) | Report |
| :--- | :--- | :--- | :--- | :--- |
| **E01** | Phase 1 Local Baseline | `WePM-1.0-2B` (4-bit MLX) + 3D RAG | Text→3D RAG Recall@5 `85.3%`; Zero-shot `.glb` pass `0%` (`2.73 GiB`) | [E01](docs/experiments/E01_phase1_local_baseline.md) |
| **E02** | Phase 2 LoRA Family Ablations | `LoRA` vs `QLoRA` vs `DoRA` vs `rsLoRA` (`L4`) | `rsLoRA` lowest loss (`0.4485`, `-62.9%`); `QLoRA` `-30.6%` VRAM; `DoRA` BF16 NaN | [E02](docs/experiments/E02_phase2_lora_ablations.md) |
| **E03** | Phase 3 On-Policy GRPO-RLVR | `WePM-2B` `50×G=4` GRPO vs SFT (`L4`) | SimReady-10 `.glb` pass **`20% → 50%`** (`2.5×`), caught single-loft proxy gaming | [E03](docs/experiments/E03_phase3_grpo_rlvr.md) |
| **E04** | Phase 4 Local Closed-Loop Studio | `WePM-2B` E+J Visual Critic + RAG Repair (M4) | Local M4 `.glb` pass **`30% → 80%` (`8/10`)** in `2.80 GiB` RAM | [E04](docs/experiments/E04_phase4_closed_loop_studio.md) |
| **E05** | Phase 6 Scaling to `WePM-4B` v2 | `3,613` SFT + `480` Cycles Visual-GRPO (`A100`) | **`100%` (`10/10`)** Local M4 Closed-Loop (`C=0.926`, `vis=0.857`, `4.21 GiB`) | [E05](docs/experiments/E05_phase6_pocket3d_v2_4b.md) |
| **E06** | Phase 7 Hybrid Studio Shootout | `RAG-3877` + `Coder-7B` vs `Qwen3-8B` vs `WePM-4B` + `TripoSR`/`Hunyuan3D` | `Coder-7B` Ret-Edit **`100%` Pass@1** (`0.9973`); `WePM-4B` Mode J Router `14/14` (`100%`) | [E06](docs/experiments/E06_phase7_hybrid_studio_benchmark.md) |
| **E07** | Track A v5 Multi-Part CAD | Dual Fine-Tune (`Architect-4B` + `Coder-7B`) + **Lossless BF16 MLX LoRA** | Fixed `125%` 4-bit re-quant erasure (`0.0%` loss); Matched-5 `C: 0.611 → 0.820` (`4/5` at `1.000`) | [E07](docs/experiments/E07_phase10_track_a_v5_multipart.md) |
| **E08** | PocketVoxel v7 Stylized 3D | Multi-Paper `3,069` Dataset + 8ms BrickGPT GRPO (`L4`) | Zero-Shot 12 Compile `100%`; `2.6×` over Untuned 7B (`1.50 → 3.90/10`); uncovered `F11`/`F12` | [E08](docs/experiments/E08_pocketvoxel_v7.md) |
| **E09** | PocketVoxel v8 Visual-GRPO *(Negative)* | `24.9ms` 4-View Renderer + SigLIP Reward (`ρ: -0.009 → +0.852`) | Proxy jumped (`Compile 90%`, `ZS Pass@1 91.7%`), **but Blind-Label QA = `2.22/10`** → proved `F13` spatial ceiling | [E09](docs/experiments/E09_pocketvoxel_v8_visual_grpo.md) |
| **E10** | **Pocket3D v9 / v9.5 Hybrid Studio** | `WePM-4B` Thai Architect (`93.3%`) + `Z-Image` + `Hunyuan3D` + Multi-View UV + `0.27s` Voxel + **Rig-Ready `.fbx`** | **Leaped `1.4 → 8.94/10` Smooth 3D & `8.66/10` Voxel (`0` Colab Units!)**; Bookshelf `3.5→9.0`, Apple Back `4.5→9.2`, Pure Thai `Tuk-Tuk 9.0` | [E10](docs/experiments/E10_pocket3d_v9_hybrid_studio.md) |
| **E11** | **`WePM-4B` Zero-Glossary WiSE-FT** | `rsLoRA SFT + GRPO` (`5.58 U` on `L4`) + **WiSE-FT (`λ=0.25/0.45`)** on `E11-Bench-50` | Solved `F15` LoRA overfitting: **`0.876` Mean** (`92%` Route, **`98.1%` Recolor F1**, **`1.67%` Leak — `14×` lower!**); Pure Thai Steam Iron **`8.7/10`** | [E11](docs/experiments/E11_wepm4b_thai3d_rlvr.md) |
| **E12** | **Auto Multi-Mesh 3D Part Split** | Pure-NumPy Shadow-Invariant CIELAB + Crease-Aware 3D Potts MRF (`0.48s` M4 CPU · `0 U`) | Solved `F16` single-UV overlap: **5-Mesh Red Vespa `4.8 → 5.8 → 8.4/10`**; Zero-Img Pure Thai Wooden Box **`9.0/10`** & Green PCB **`8.2/10`** | [E12](docs/experiments/E12_multimesh_part_segmentation.md) |
| **E13** | **Thin-Part Rescue + 2048px UV** | Shadow-Proof Rescue Mask + Micro-Dust Filter + Auto Ground-Leveling + Octree `320` (`0 U`) | Solved `F17`: **Umbrella `4.5 → 8.9/10` (`+4.4`, full `299mm` shaft + J-handle)**, **Keyboard `6.4 → 8.5/10` (`0°` dead-flat)** | [E13–E14](docs/experiments/E13_E14_thin_part_rescue_and_backbone_scaling.md) |
| **E14** | **0.6B vs 1.1B Backbone Scaling** | Head-to-head `Hunyuan3D-2mini (0.6B)` vs `Hunyuan3D-2.0-turbo (1.1B · 6.17 GiB)` on M4 (`0 U`) | Complementary strengths discovered: **`1.1B` wins rigid PCB (`8.2 → 9.1/10`)**, **`0.6B+E13` wins thin/keycap shapes** (`8.9` vs `8.3`, `8.5` vs `7.4`) | [E13–E14](docs/experiments/E13_E14_thin_part_rescue_and_backbone_scaling.md) |
| **E15** | **True Multi-View `2mv` Ablation** *(Negative)* | `Hunyuan3D-2mv-turbo` (`4.6 GB`, 4-view DiT on M4 MPS, `188–195s` · `0 U`) | **Honest `F18` finding:** Synthetic img2img views lost to Single-View (**`7.33` vs `8.63/10`, `-1.30`**; Vespa `7.1`, Tuk-Tuk `6.0`, PCB `8.9`) → kept as Advanced option for real turntable captures | [E15–E18](docs/experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E16** | **SAM 2.1 Calibrated Multi-Mesh** 🏆 | `sam2.1-hiera-tiny` (`149 MB`, `0.49s` MPS) + 3D Neck / Elevation-Lip MRF (`0 U`) | Solved monochrome part fusion (**`9.27/10`** monochrome mean / **`8.90/10`** overall): **Umbrella 3-Mesh `9.7/10`**, **Keyboard ~97% Keycaps `9.2/10`**, **PCB `8.9/10`**, **Vespa `7.8/10`** | [E15–E18](docs/experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E17** | **True glTF 2.0 PBR + Seam LAB** 🏆 | Per-part `metallicRoughnessTexture` + tangent-space `normalTexture` (`~0.3s` CPU · `0 U`) | **4/4 wins under real Blender Cycles AgX (`7.55 → 8.93/10`, `+1.38`)**: **Vespa `9.2/10` (`+1.8`)**, **PCB `9.1/10` (`+1.5`)**, **Keyboard PBT `8.8/10` (`+1.1`)**, **Umbrella `8.6/10` (`+1.1`)** | [E15–E18](docs/experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E18** | **Pocket3D v9.8 Smart Auto-Router & Speed** 🏆 | `select_optimal_mesh_backbone` + Warm `mflux` Batch + Pass-1 UV Cache (`0 U`) | **`8/8` Router unit pass** (`1.1B` rigid PCB ↔ `2mini+E13` general), **`2.11×` Pass-2 UV Cache speedup** (`21.98s → 10.40s`, bit-identical), full Text & 2D-Upload parity | [E15–E18](docs/experiments/E15_E18_multiview_sam2_pbr_v98.md) |

---

## Visual Proof Highlights (`100%` Local MacBook Air M4 16 GB · `0` Hand-Coded Geometry)

### 1. Pocket3D v9.8 Suite (`E15–E18`): Honest `2mv` Ablation (`F18`), SAM 2.1 Monochrome Split (`9.7 / 9.2 / 8.9`) & True glTF 2.0 PBR under Cycles AgX (`7.55 → 8.93/10`)
![E15-E18 Pocket3D v9.8 Quality Suite](results/figures/e15_e18_v98_quality_suite.png)

### 2. Thin-Part Rescue & 0.6B vs 1.1B Scaling (`E13–E14`): Umbrella (`4.5 → 8.9`), Auto-Leveled Keyboard (`6.4 → 8.5`) & Flagship 1.1B PCB (`8.2 → 9.1`)
![E13-E14 Quality Benchmark](results/figures/e13_e14_quality_benchmark.png)

### 3. Auto Multi-Mesh Part Segmentation (`E12` Solves `F16`: `4.8 → 8.4/10`) & Zero-Glossary WiSE-FT Pareto (`E11` Solves `F15`: `0.876 Mean`)
![E12 Multi-Mesh F16 Fix](results/figures/e12_multimesh_f16_fix.png)
![E11 WiSE-FT Pareto](results/figures/e11_wise_ft_pareto.png)

### 4. Breakthrough Foundation (`E10`): Blind 7B Code (`1.4/10`) vs Pocket3D Smooth UV (`8.94/10`) & `0.27s` Voxel (`8.66/10`), Pure Thai Tuk-Tuk (`9.0/10`) & Rig-Ready A-Pose (`0.0%` Non-Manifold)
![E10 Hybrid vs Blind 7B](results/figures/e10_hybrid_vs_blind7b.png)
![E10 Pure Thai Cactus and Tuk-Tuk](results/figures/e10_v9_thai_cactus_tuktuk.png)
![E10 v9.5 Robot A-Pose Rig-Ready](results/figures/e10_v95_robot_apose_rig_ready.png)

---

## Live Studio Quickstart (`http://127.0.0.1:8765/`)

```bash
export HF_HOME="/path/to/external_ssd/cache/hf"
export HF_HUB_OFFLINE=1
python web/serve.py --host 127.0.0.1 --port 8765
```

Features included in **Live Studio `v9.8`**:
- **Smart Auto Mode (`aligned_uv_auto` · 1-Click):** `WePM-4B WiSE-FT` routes furniture / exact-mm prompts to **Multi-Mesh Parametric CAD + Live Sliders** (`RAG-3877 + Qwen2.5-Coder-7B`), and routes open-vocabulary prompts & 2D uploads to **Pocket3D `v9.8` (`Smart 2mini↔1.1B Auto-Router` + `E13 Thin-Part Rescue & 2048px UV` + `E16 SAM 2.1 Multi-Mesh` + `E17 True glTF 2.0 PBR` + `2.11× UV Cache` + `Voxel` + `Rig-Ready .fbx`)**.
- **Interactive 18-Model Verified Gallery & 40-Model Side-by-Side 3D Comparator:** Orbit True glTF 2.0 PBR vs Flat UV models directly in Three.js, toggle `Smooth 3D | Voxel 64³ | Voxel 96³ | Voxel 128³` in `~0.27s`, or inspect `Clay / Wireframe`.
- **Live Part-Exact 3D Recolor (`< 0.57s`):** Edit via Thai/English natural language (`WePM-4B WiSE-FT`) or CIELAB palette pickers with real-time Smooth + Voxel sync.
- **Universal Rig-Ready Export (`0.36s` Blender `bpy`):** 1-click **`Rig-Ready .fbx`** (plus `.glb` & `.obj`) with embedded UV, `16K` clean manifold topology, grounded `Z=0`, ready for **UniRig, MagicArticulate, RigNet, Mixamo, AccuRig, Blender Rigify, Unity & Unreal**.

---

## Repository Structure
- `src/mesh_3d/` — `text_to_3d_pipeline.py` (`v9.8` Smart Auto-Router), `run_mesh_engine.py` (`2mini`/`1.1B`/`2mv` + `E13` Rescue), `mflux_batch_views.py` (warm batch views), `silhouette_texture.py` (2048px Multi-View UV + LAB Seam Harmonization + `2.11×` UV Cache), `sam2_lifting.py` (`E16` SAM 2.1 Multi-Mesh), `part_segmenter.py` (`E12`+`E16`), `pbr_materials.py` (`E17` True glTF 2.0 PBR), `mesh_color_editor.py` (CIELAB + WePM-4B), `rig_ready_prep.py` (Blender `bpy` Rig-Ready `.fbx/.glb/.obj`)
- `src/studio/` — `live_backend.py`, `live_generate_job.py`, `hybrid_router.py`, `multipart_architect.py`, `retrieve_edit.py`, `color_audit.py`
- `src/voxel_3d/` — `mesh_to_voxel.py` (Torch-Free `0.27s`), `pocket_voxel.py`, `fast_render.py` (`24.9ms`), `visual_reward.py` (SigLIP), `verifier.py` (`8.1ms` BrickGPT), `render_studio.py` (Cycles AgX)
- `src/local_vlm/`, `src/cad_3d/`, `src/rag_3d/`, `src/verifier/`, `src/eval/` — WePM MLX client, Lossless Runtime BF16 LoRA loader, 3D RAG retriever, `sand3d` verifier & `pre_publish_audit.py` privacy/sync gate
- `colab/` — Reproducible Colab Pro training scripts & notebooks (`E02–E11`)
- `web/` — Zero-framework Live Parametric & Hybrid 3D Studio (`serve.py`, `index.html`, `js/live_studio.js`, `js/viewer3d.js`, `data/showcase_data.json`)
- `docs/` — Full experiment reports (`E01–E18`), `REFERENCES_AND_CREDITS.md` (20 components + BibTeX), `FINAL_REPORT.md`
