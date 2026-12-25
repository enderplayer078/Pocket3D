# Pocket3D — End-to-End Local Multimodal AI Studio: Bilingual Speech (TH/EN) → Text/Image → Code & Hybrid 3D Models → Rig-Ready & Animation

**CP412704 — Artificial Intelligence Workshop II**  
College of Computing, Khon Kaen University · Semester 2, 2026  
Instructor: Dr. Teerapong Panboonyuen (P'Kao)

[![Live Showcase](https://img.shields.io/badge/Live_3D_Showcase-GitHub_Pages_(v10.0)-0f766e?style=flat-square)](https://enderplayer078.github.io/Pocket3D/) [![Milestones](https://img.shields.io/badge/Experiments-E01%E2%80%93E23_Verified-0369a1?style=flat-square)](results/metrics.json) [![Local AI](https://img.shields.io/badge/Runtime-100%25_Local_Apple_Silicon_M4-111827?style=flat-square)](#live-studio-quickstart-http1270018765)

> **Live Interactive 3D Showcase & Research Ledger:** https://enderplayer078.github.io/Pocket3D/  
> **Vision (`Pocket3D v10`):** A 100% Local-First Modular 4-Track Multimodal AI Creation Pipeline running on consumer hardware (MacBook Air M4 16 GB · `0.00` Colab Units across `E12–E23`) behind zero-dependency plug-and-play `src/contracts/` registries:  
> **Track 1 Bilingual Speech (`E21+E21b`: `OpenThai2.1-MLX` `4.17%` CER / `100%` Asset-Type & `PoopeyASR` `45.8 ms` CPU + Offline TTS + `F21` HITL) → Multimodal VLM Planning (`WePM-4B WiSE-FT`) → Track A Core 3D (`Multi-Mesh CAD` + `Smart 0.6B↔1.1B` + `SAM 2.1` + `E17/E19 Marigold-IID Delight PBR` + `E23` `TripoSG 1.5B` / `PartCrafter` Plug-in Pilot) OR Track B 7-Theme Room v2 (`E20`: `60` CC0 + `Orient-Anything` + `SigLIP`, `18/18` TH/EN, `0` Collisions) → Track 3 Zero-CUDA Auto-Rigging & Asset Quality Gate (`E22`: `6/6` Rigged + `13/13` QA Gate + Zero-Code `PartCrafter→Rig` Bridge).**

---

## System Architecture (`Pocket3D v10` Modular 4-Track Studio)

```text
[Track 1 · Speech]   Thai / EN / Isan Voice ──► ASR_REGISTRY (OpenThai2.1 MLX 9.91% CER / PoopeyASR 45.8 ms / teammate_plugin)
     (E21)           ──► F21 Human-in-the-Loop Transcript Confirm + Intent Classifier (20/20) ──► TTS_REGISTRY (macos_say / mms_tts_tha)
                                                                                   │
[Brain · Router]     Text / 2D Image ──► WePM-4B-v9 WiSE-FT (E11 · Zero Glossary · 92% Route · 1.67% Leak)
                                              │                                    │
         ┌────────────────────────────────────┼────────────────────────────────────┐
         ▼ (Exact-mm CAD)                     ▼ (Track A · CORE3D_REGISTRY)        ▼ (Track B · SCENE_REGISTRY · E20)
   RAG-3877 + Coder-7B / v5          Z-Image-Turbo + Smart 0.6B↔1.1B (8/8)    Theme-Adaptive Room v2 (60 CC0 + Objaverse)
   (Multi-Mesh + Live Sliders)       ──► 2048px Multi-View UV (2.11× Cache)   ──► Orient-Anything 4-View (4/4 Exact Yaw)
                                     ──► E16 SAM 2.1 Semantic Multi-Mesh      ──► SigLIP + Negative Reranker (15/15, 5/5 Adv)
                                     ──► E17/E19 Marigold-IID Delight PBR     ──► LayoutVLM Multi-Row + World AABB Clamping
                                         (−41.9% Glare · F19 Clamped · 0 Reg)     (Library 9.1 · Classroom 9.0 · Garage 9.2)
                                     ├──► 0.27s Direct Voxel & <0.57s Recolor
                                                                                   │
[Track 3 · Rigging]  RIG_REGISTRY (E22 · Zero-CUDA Blender 5.2.5 bpy · 6/6 Assets · 0 NaN · eval minZ=0.0000m)
     (E22)           ├──► local_prop_articulator (SAM2 Multi-Mesh Exact Pivots/Hinges/Steer · .glb + .fbx)
                     ├──► local_humanoid_autorig (21-Bone Heat+Fallback + na-bey/gait-motion IK · .glb + .fbx + .bvh)
                     └──► unirig_external (1-Env-Var Teammate Hot-Swap · Team_Starter_Kit/Update2/)
```

- **Plug-and-Play Contract Registries (`POCKET3D_{ASR,TTS,MESH3D,RIG,SCENE}_PROVIDER`):** [src/contracts/](src/contracts/)
- **Full Academic Citations & Open-Source Licenses:** [docs/REFERENCES_AND_CREDITS.md](docs/REFERENCES_AND_CREDITS.md)
- **Single Source of Truth Metrics (`E01–E23`):** [results/metrics.json](results/metrics.json)
- **Architecture & Guardrails:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Full Experiment Progression (`E01 → E23`)

> **Scientific Honesty Principle:** *"A failed run is still a result. Show it."* Every experiment below includes real Blender Cycles renders and honest failure forensics (`F01–F22`), including negative results and real catches in `E09` (`F13`), `E11` (`F15`), `E15` (`F18`), `E19` (`F19` raw IID metallic bias + `Zero123++` `13.71 GiB` limit), `E20` (`F20` Cycles AgX catches), `E21` (`F21` minimal pairs, fixed in `E21b`), and `E23` (`F22` `PartCrafter` `512`-tok dominant-slot collapse).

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
| **E19** | **Modular Contracts + Marigold-IID Delight PBR** 🏆 | Zero-dep `src/contracts/` + `marigold-iid-appearance-v1-1` (`2.58 GB`, `5.66 GiB` RAM) + `Zero123++` check (`0 U`) | **0/4 Regressions under Cycles AgX**: Vespa seat **`-41.9%`** glare, PCB ICs **`-30.1%`**, Keycaps **`-22.9%`**; clamped **`F19`** metallic OOD bias (`0.60–0.85 → 0.00–0.02`); logged `Zero123++` `13.71 GiB` limit | [E19](docs/experiments/E19_v10_delight_pbr_and_mv.md) |
| **E20** | **Track B 7-Theme Isometric Room v2** 🏆 | 7 Theme Shells (`18/18` TH/EN) + `60` CC0 + `Orient-Anything` (`4/4`) + `SigLIP` (`15/15`, `5/5` Adv) (`0 U`) | Solved `F08`/`F20` across **all `7/7` themes (`R=1.000`, `0` col.)**: **Library `9.1`**, **Classroom `9.0`**, **Garage `9.2`**, **Bedroom `9.1`**, **Cafe `9.2`**, **Studio `9.1`** | [E20](docs/experiments/E20_track_b_isometric_room_v2.md) |
| **E21 / E21b** | **Bilingual Speech-to-3D + Post-Correction** 🏆 | `OpenThai2.1-MLX` + `PoopeyASR` (`45.8 ms` CPU) + `thai_3d_postprocessor.py` (`<0.04 ms`) (`0 U`) | `OpenThai2.1` CER **`9.91% → 4.17%`** (KW **`95.5%`**), `PoopeyASR` **`17.66% → 7.04%`**, live WePM-4B Asset-Type **`90% → 100%` (`10/10`)** (`12/12` plant guard PASS) | [E21](docs/experiments/E21_thai_en_speech_to_3d.md) |
| **E22** | **Zero-CUDA Auto-Rig & QA Gate** 🏆 | Blender `5.2.5 bpy` Prop/Humanoid + `gait-motion` IK + `asset_quality_gate.py` + `Update2` Kit (`0 U`) | **`6/6` Rigged** (`0` NaN, `eval minZ=0.0000m`) + pure-stdlib QA Gate **`13/13` PASS** + zero-code **`PartCrafter→Rig` bridge** (`5` bones, `0` NaN) | [E22](docs/experiments/E22_auto_rig_articulation.md) |
| **E23** | **Next-Gen 3D Backbone Plug-in Pilot** 🏆 | `TripoSG 1.5B` (MIT) + `PartCrafter` (MIT) + gated `Hi3DGen` on `CORE3D_REGISTRY` (`0 U`) | **`TripoSG 1.5B` + 2048px UV**: standout **PCB `0.931` IoU** & Robot `0.889` IoU (`7.84–7.95 GiB`); honest **`F22`** negative on `512`-tok `PartCrafter` (`98.0–98.7%` slot collapse) | [E23](docs/experiments/E23_nextgen_3d_backbone_pilot.md) |

---

## Visual Proof Highlights (`100%` Local MacBook Air M4 16 GB · `0` Hand-Coded Geometry)

### 0. Pocket3D v10 Modular 4-Track Suite (`E19–E23`): Delight PBR, 7-Theme Room v2 (`9.0–9.2/10`), Bilingual ASR (`4.17%` CER), Auto-Rig (`6/6`) & Next-Gen 3D Pilot (`TripoSG` vs `PartCrafter`)
![E19-E22 Pocket3D v10 Multimodal Suite](results/figures/e19_e22_v10_multimodal_suite.png)
![E23 Next-Gen 3D Backbone Pilot Cycles AgX](results/figures/e23_nextgen_3d_cycles_agx_master.png)
![E20 Extended 3-Theme Thai-Prompt Cycles AgX](results/figures/e20_extended_3themes_cycles_agx.png)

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

Features included in **Live Studio `v10.0`**:
- **Modular Provider Registry API (`GET /api/providers`, `GET /api/speech/providers`, `GET /api/rig/providers`):** Lists all registered `ASR`, `TTS`, `CORE3D`, `RIG`, and `SCENE` providers plus 1-env-var teammate hot-swap keys (`POCKET3D_{ASR,TTS,MESH3D,RIG,SCENE}_PROVIDER`).
- **Offline Bilingual Voice-to-3D & TTS (`POST /api/voice-to-3d`, `POST /api/tts-reply` · `E21`):** Browser mic recorder (`MediaRecorder`) transcribes offline via `openthaiv21_mlx` (`9.91%` CER) or `poopey_asr` (`45.8 ms` CPU) into an **editable Human-in-the-Loop transcript box (`F21`)** before routing to CAD, Core 3D, Room v2, or Recolor, with optional Thai/EN spoken TTS confirmation.
- **Smart Auto Mode + Optional `E19` Neural Delight PBR (`POST /api/generate`):** Toggle `delight_mode: off | auto | neural` (`Marigold-IID FP16` + `E16` `F19` dielectric clamping) alongside `v9.8` Smart `2mini↔1.1B` Auto-Router, `SAM 2.1` Multi-Mesh, `True glTF 2.0 PBR`, `0.27s` Direct Voxel, and `<0.57s` CIELAB Recolor.
- **Track B Isometric Room v2 (`POST /api/generate-room` · `E20`):** Theme selector (`Library`, `Classroom`, `Garage`, `Bedroom`, `Cafe`, `Studio`) backed by `60` CC0 assets, `Orient-Anything` 4-view canonical yaw, `SigLIP` semantic reranker, and 0-collision world-AABB clamping.
- **1-Click Zero-CUDA Auto-Rig & Animate (`POST /api/auto-rig` · `E22`):** Rig multi-mesh props (`local_prop_articulator`) or A-Pose humanoids (`local_humanoid_autorig`, 21 bones + `gait-motion` IK) directly into animated `.glb` + `.fbx` and preview clips live in Three.js!

---

## Repository Structure
- `src/contracts/` — Zero-dependency dataclasses, JSON Schemas & `ProviderRegistry` (`speech.py`, `mesh3d.py`, `rigging.py`, `scene.py`, `registry.py`)
- `src/speech/` — `E21/E21b` Offline Bilingual ASR, TTS & Thai 3D Post-Correction (`asr_providers.py`, `tts_engine.py`, `thai_3d_postprocessor.py`, `voice_to_3d_bridge.py`, `audio_utils.py`, `benchmark_e21.py`)
- `src/mesh_3d/` — `text_to_3d_pipeline.py` (`Pocket3DCoreProvider`), `nextgen_backbones.py` (`E23` `TripoSG` / `PartCrafter` / `Hi3DGen`), `delight_pbr.py` (`E19` Marigold-IID + `F19` clamp), `auto_rig_prop.py` & `auto_rig_humanoid.py` & `gait_motion_bridge.py` (`E22` Zero-CUDA Auto-Rig), `run_mesh_engine.py`, `silhouette_texture.py`, `sam2_lifting.py`, `part_segmenter.py`, `pbr_materials.py`, `mesh_color_editor.py`, `rig_ready_prep.py`
- `src/scene_3d/` — `E20` 7-Theme Room v2 (`open_scene_composer.py`, `room_modules.py`, `cc0_catalog.py`, `orient_canonical.py`, `semantic_reranker.py`, `spatial_verifier.py`, `objaverse_retriever.py`)
- `src/studio/` — `live_backend.py`, `live_generate_job.py`, `multimodal_e2e_cli.py` (4-track unified E2E CLI), `hybrid_router.py`, `multipart_architect.py`, `retrieve_edit.py`, `color_audit.py`
- `src/eval/` — `pre_publish_audit.py` (6-surface privacy/sync gate) & `asset_quality_gate.py` (zero-CUDA binary glTF 2.0 QA CLI)
- `src/voxel_3d/`, `src/local_vlm/`, `src/cad_3d/`, `src/rag_3d/`, `src/verifier/` — Torch-free Voxel, WePM MLX client, Lossless BF16 LoRA, 3D RAG & `sand3d` verifier
- `web/` — Zero-framework Live Multimodal 3D Studio (`serve.py`, `index.html`, `js/live_studio.js`, `js/viewer3d.js`, `js/i18n.js`, `js/app.js`, `data/showcase_data.json`)
- `docs/` — Full experiment reports (`E01–E23`), `REFERENCES_AND_CREDITS.md`, `FINAL_REPORT.md`
