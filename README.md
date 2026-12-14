# Pocket3D — End-to-End Local Multimodal AI Studio: Bilingual Speech (TH/EN) → Text/Image → Code & Hybrid 3D Models → Rig-Ready & Animation

**CP412704 — Artificial Intelligence Workshop II**  
College of Computing, Khon Kaen University · Semester 2, 2026  
Instructor: Dr. Teerapong Panboonyuen (P'Kao)

> **Vision:** A 100% Local-First Multimodal AI Creation Pipeline running on consumer hardware (MacBook Air M4 16 GB + Colab Pro fine-tuning) covering the complete creative workflow:  
> **Bilingual Thai/English Speech → Text (`Whisper + LoRA`) → Multimodal VLM Planning & Smart Routing (`WePocketModel / WePM-4B`) → Hybrid 3D Generation (`Multi-Mesh Parametric CAD` + `360° Multi-View UV 3D Mesh` + `0.27s Direct Voxel` + `Live CIELAB Recolor`) → Universal Rig-Ready Export (`.fbx / .glb / .obj`) → Local Auto-Rigging & Animation.**

---

## System Architecture (v9.5 Smart Auto Mode)

```text
[Stage 1 · Speech]   Thai / English Voice ──► Local ASR (Whisper + LoRA) ──► Clean Prompt Text
                                                                                   │
[Stage 2 · Brain]    Text / 2D Image ──► WePM-4B Multimodal Director & Smart Auto Router
                                              │                                    │
                     ┌────────────────────────┴──────────────────────┐             │
                     ▼ (Furniture / Exact-mm CAD)                    ▼ (Open-Vocab / Characters / Props)
[Stage 3 · 3D Gen]   RAG-3877 + Qwen2.5-Coder-7B / Track A v5        WePM-4B Concrete 3D Architect + Auto A-Pose
                     (Multi-Mesh 4–15 parts + Live mm Sliders)       ──► Z-Image-Turbo 4-bit (+ Pre-3D SigLIP Gate)
                                                                     ──► Hunyuan3D-2mini + Multi-View Leak-Proof 1024px UV
                                                                     ├──► 0.27s Torch-Free Direct Voxel (64³–128³)
                                                                     └──► <0.57s Live Thai/EN CIELAB 3D Recolor
                                                                                   │
[Stage 4 · Rigging]  Blender 5.3 bpy Auto-Prep (0.36s, 16K Manifold, Z=0 Grounded) ──► .fbx / .glb / .obj
                     ──► Local Auto-Rigging & Animation (UniRig / Rigify / Mixamo Compatible)
```

- **Full Academic Citations & Open-Source Licenses:** [docs/REFERENCES_AND_CREDITS.md](docs/REFERENCES_AND_CREDITS.md)
- **Single Source of Truth Metrics:** [results/metrics.json](results/metrics.json)
- **Architecture & Guardrails:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Full Experiment Progression (`E01 → E11`)

> **Scientific Honesty Principle:** *"A failed run is still a result. Show it."* Every experiment below includes real Blender Cycles renders and honest failure forensics (`F01–F14`), including our decisive negative result in `E09` (`F13`) that motivated the breakthrough `Pocket3D v9.5` architecture in `E10`.

| Exp | Milestone | Key Models / Method | Verified Result | Report |
| :--- | :--- | :--- | :--- | :--- |
| **E01** | Phase 1 Local Baseline | `WePM-1.0-2B` (4-bit MLX) + 3D RAG | Text→3D RAG Recall@5 `85.3%`; Zero-shot `.glb` pass `0%` (`2.73 GiB`) | [E01](docs/experiments/E01_phase1_local_baseline.md) |
| **E02** | Phase 2 LoRA Family Ablations | `LoRA` vs `QLoRA` vs `DoRA` vs `rsLoRA` (`L4`) | `rsLoRA` lowest loss (`0.4485`, `-62.9%`); `QLoRA` `-30.6%` VRAM; `DoRA` BF16 NaN | [E02](docs/experiments/E02_phase2_lora_ablations.md) |
| **E03** | Phase 3 On-Policy GRPO-RLVR | `WePM-2B` `50×G=4` GRPO vs SFT (`L4`) | SimReady-10 `.glb` pass **`20% → 50%`** (`2.5×`), caught single-loft proxy gaming | [E03](docs/experiments/E03_phase3_grpo_rlvr.md) |
| **E04** | Phase 4 Local Closed-Loop Studio | `WePM-2B` E+J Visual Critic + RAG Repair (M4) | Local M4 `.glb` pass **`30% → 80%` (`8/10`)** in `2.80 GiB` RAM | [E04](docs/experiments/E04_phase4_closed_loop_studio.md) |
| **E05** | Phase 6 Scaling to `WePM-4B` v2 | `3,613` SFT + `480` Cycles Visual-GRPO (`A100`) | **`100%` (`10/10`)** Local M4 Closed-Loop (`C=0.926`, `vis=0.857`, `4.21 GiB`) | [E05](docs/experiments/E05_phase6_pocket3d_v2_4b.md) |
| **E06** | Phase 7 Hybrid Studio Shootout | `RAG-3877` + `Coder-7B` vs `Qwen3-8B` vs `WePM-4B` + `TripoSR`/`Hunyuan3D` | `Coder-7B` Ret-Edit **`100%` Pass@1** (`0.9973`); `WePM-4B` Mode J Router `14/14` (`100%`) | [E06](docs/experiments/E06_phase7_hybrid_studio_benchmark.md) |
| **E07** | Track A v5 Multi-Part CAD | Dual Fine-Tune (`Architect-4B` + `Coder-7B`) + **Lossless BF16 MLX LoRA** | Fixed `125%` 4-bit re-quant erasure (`0.0%` loss); Matched-5 `C: 0.611 → 0.820` (`4/5` at `1.000`) | [E07](docs/experiments/E07_phase10_track_a_v5_multipart.md) |
| **E08** | PocketVoxel v7 Stylized 3D | Multi-Paper `3,069` Dataset + 8ms BrickGPT GRPO (`L4`) | Zero-Shot 12 Compile `100%`; `2.6×` over Untuned 7B (`1.50 → 3.90/10`); uncovered `F11`/`F12` | [E08](docs/experiments/E08_pocketvoxel_v7.md) |
| **E09** | PocketVoxel v8 Visual-GRPO *(Negative Result)* | `24.9ms` 4-View Renderer + SigLIP Reward (`ρ: -0.009 → +0.852`) | Proxy jumped (`Compile 90%`, `ZS Pass@1 91.7%`), **but Blind-Label QA = `2.22/10`** → proved `F13` spatial ceiling of blind 7B Text→3D Code | [E09](docs/experiments/E09_pocketvoxel_v8_visual_grpo.md) |
| **E10** | **Pocket3D v9 / v9.5 Hybrid Studio** 🏆 | `WePM-4B` Thai Architect (`93.3%`) + `Z-Image` + `Hunyuan3D` + **Multi-View Leak-Proof UV** + `0.27s` Voxel + Live Recolor + **Rig-Ready `.fbx/.glb/.obj`** | **Leaped `1.4/10 → 8.94/10` Smooth 3D (`8.5–9.5`) & `8.66/10` Voxel (`0` Colab Units!)**; Bookshelf `3.5→9.0`, Apple Back `4.5→9.2`, Pure Thai `Tuk-Tuk 9.0` & `Robot A-Pose` `0.0%` non-manifold | [E10](docs/experiments/E10_pocket3d_v9_hybrid_studio.md) |
| **E11** | *(Planned)* `WePM-4B` Zero-Glossary Thai3D RLVR | Joint `rsLoRA SFT + GRPO` for Thai 3D Architect + CIELAB Recolor Planner | Planned `~8.2 Units` on `L4` (`E11-Bench-50`) | [Plan E11](docs/plans/E11_wepm4b_thai3d_architect_rlvr_plan.md) |

---

## Visual Proof Highlights (`E10` · 100% Local MacBook Air M4 16 GB, `0` Hand-Coded Geometry)

### 1. Blind 7B Code (`1.4/10`) vs Pocket3D v9 Smooth 3D Mesh (`8.94/10`) & `0.27s` Direct Voxel (`8.66/10`)
![E10 Hybrid vs Blind 7B](results/figures/e10_hybrid_vs_blind7b.png)

### 2. Pure Thai End-to-End (`WePM-4B 93.3%` vs `Coder-7B 33.3%`): Cactus (`8.5/10`) & Thai Tuk-Tuk (`9.0/10`)
![E10 Pure Thai Cactus and Tuk-Tuk](results/figures/e10_v9_thai_cactus_tuktuk.png)

### 3. v9.5 Leak-Proof Multi-View (`Front + Back + Top`) UV Upgrade: Bookshelf (`3.5 → 9.0`) & Apple (`4.5 → 9.2`)
![E10 v9.5 Multi-View Bookshelf and Apple](results/figures/e10_v95_multiview_bookshelf_apple.png)

### 4. Instant Natural-Language & Swatch 3D Recolor (`< 0.57s` Smooth + Voxel Sync)
![E10 Live Recolor Before After](results/figures/e10_live_recolor_before_after.png)

### 5. Zero-Click Auto A-Pose Character (`0.0%` Non-Manifold, `16K` Faces, `Z=0`, `.fbx/.glb/.obj`) & Concrete Thai Expansion (`"พัดลม"` Fix)
![E10 v9.5 Robot A-Pose Rig-Ready](results/figures/e10_v95_robot_apose_rig_ready.png)
![E10 v9.5 Fan Before After](results/figures/e10_v95_fan_before_after.png)

---

## Live Studio Quickstart (`http://127.0.0.1:8765/`)

```bash
export HF_HOME="/path/to/external_ssd/cache/hf"
python web/serve.py --host 127.0.0.1 --port 8765
```

Features included in **Live Studio v9.5**:
- **Smart Auto Mode (1-Click):** Automatically routes furniture / exact-mm prompts to **Multi-Mesh Parametric CAD + Live Sliders** (`RAG-3877 + Qwen2.5-Coder-7B`), and routes characters, creatures, vehicles, appliances & general props to **Pocket3D v9.5 (`360° Multi-View UV + Voxel + Recolor + Auto A-Pose Rig-Ready`)**.
- **Instant Style Switcher (`~258ms`):** Toggle `Smooth 3D | Voxel 64³ | Voxel 96³ | Voxel 128³` live on any model.
- **Live 3D Recolor (`< 0.57s`):** Edit via Thai/English natural language (`WePM-4B`) or CIELAB palette pickers with real-time Smooth + Voxel sync.
- **Universal Rig-Ready Export (`0.36s` Blender `bpy`):** 1-click **`Rig-Ready .fbx`** (plus `.glb` & `.obj`) with embedded 1024px UV, `16K` clean manifold topology, grounded `Z=0`, ready for **UniRig, MagicArticulate, RigNet, Mixamo, AccuRig, Blender Rigify, Unity & Unreal**.

---

## Repository Structure
- `src/mesh_3d/` — `text_to_3d_pipeline.py` (v9.5), `silhouette_texture.py` (Multi-View Leak-Proof UV), `mesh_color_editor.py` (Pure-NumPy CIELAB + WePM-4B), `rig_ready_prep.py` (Blender `bpy` Rig-Ready exporter), `run_mesh_engine.py`
- `src/studio/` — `live_backend.py`, `live_generate_job.py`, `hybrid_router.py` (Smart Auto Router v9.5), `multipart_architect.py`, `retrieve_edit.py`, `color_audit.py`
- `src/voxel_3d/` — `mesh_to_voxel.py` (Torch-Free `0.27s`), `pocket_voxel.py`, `fast_render.py` (`24.9ms`), `visual_reward.py` (SigLIP), `verifier.py` (`8.1ms` BrickGPT), `render_studio.py` (Cycles AgX)
- `src/local_vlm/`, `src/cad_3d/`, `src/rag_3d/`, `src/verifier/`, `src/eval/` — WePM MLX client, Lossless Runtime BF16 LoRA loader, 3D RAG retriever, `sand3d` verifier & benchmark scripts
- `colab/` — Reproducible Colab Pro training scripts & notebooks (`E02–E09`)
- `web/` — Zero-framework Live Parametric & Hybrid 3D Studio (`serve.py`, `index.html`, `js/live_studio.js`, `js/viewer3d.js`)
- `docs/` — Full experiment reports (`E01–E10`), `E11` plan, `REFERENCES_AND_CREDITS.md`, `FINAL_REPORT.md`
