# Pocket3D (v10 · `E01–E23`): Local-First Multimodal Voice-to-3D, Multi-Mesh PBR, Isometric Room Composition, Zero-CUDA Auto-Rigging & Next-Gen 3D Backbones on Apple Silicon M4

**Course:** `CP412704 — Artificial Intelligence Workshop II` (Semester 2, Academic Year 2026)  
**Institution:** College of Computing, Khon Kaen University  
**Instructor:** Dr. Teerapong Panboonyuen (P'Kao), Ph.D.  
**Report Version & Date:** Pocket3D v10 Academic Report (`2026-12-25`, covering `E01–E23` & Failure Taxonomy `F01–F22`)  
**Deployment Hardware:** Apple MacBook Air M4 (`16 GB` Unified Memory · `256 GB` Internal SSD · External `1 TB` SSD `/Volumes/A/AI Workshop II`, `~/.cache/huggingface = 36 KiB`) — **100% Offline Local Execution**  
**Cloud Training Budget Ledger:** **`431.35 / 591.40` Google Colab Pro Compute Units remaining** (`0.00` Units spent across all `E12–E23` v9.6–v10 local engineering breakthroughs!)  
**Interactive Live Studio:** `python3 web/serve.py --port 8765` → `http://127.0.0.1:8765/` *(100% offline-ready)*

---

## Abstract

Creating production-ready 3D assets, furnished indoor scenes, and rigged animated characters locally on a `16 GB` consumer laptop without cloud inference APIs remains notoriously hard because single paradigms fail sharply outside their comfort zones: untuned `2B–7B` VLMs hallucinate 3D CAD syntax (`0.0%` build pass in `E01`) and hit a blind spatial-imagination ceiling on open-vocabulary shapes (`2.0–2.6/10` Blind-Label QA in `E09` / `F13`); meanwhile, single-view 3D diffusion engines emit monolithic, uneditable meshes with baked specular glare, flattened 2D icons, and zero skeletal rigs, while 2025 neural auto-riggers (`UniRig`, `MagicArticulate`, `Puppeteer`) rely on CUDA-only kernels (`spconv`, `flash-attn`, `pytorch3d`).

Across **23 controlled experiments (`E01–E23`)** governed by strict visual-audit honesty (**real Blender `5.2.5 LTS` Cycles AgX renders**, never `BLENDER_WORKBENCH`, plus blind-label grading and `22` logged failure modes **`F01–F22`**), **Pocket3D v10** resolves these bottlenecks through a **plug-and-play, zero-dependency contract architecture (`src/contracts/`)** uniting five complementary offline subsystems on MacBook Air M4 (`16 GB` RAM):

1. **Multimodal Planning & Adaptation (`E01–E11`):** Progressed Code-to-3D on matched `SimReady-10` from **`0% → 80%`** (`WePM-2B` Closed-Loop, `2.80 GiB`) → **`100%` (`10/10`)** (`WePM-4B-SFT` Closed-Loop, `C = 0.926`, `vis = 0.857`, `4.21 GiB`), resolved `125%` 4-bit MLX LoRA signal erasure via **Lossless Runtime BF16 MLX LoRA (`0.0%` error)** (`E07`), and eliminated `F15` closed-set LoRA overfitting on unseen Thai prompts via **WiSE-FT Weight-Space Interpolation** (`WePM-4B-v9-WiSE25` `λ = 0.25`: **`0.876`** combined, **`92%`** zero-glossary route accuracy, **`1.67%`** recolor leakage — `14×` cleaner than untuned base, `0` extra GPU units).
2. **Hybrid 3D Geometry, SAM 2.1 Multi-Mesh, Intrinsic Delighting PBR & Next-Gen Backbones (`E10, E12–E19, E23`):** Shifted open-vocabulary objects from blind 7B Voxel-Code (`1.4/10` Blind QA) to `Z-Image-Turbo 4-bit` + `E18` Smart Backbone Auto-Router (`Hunyuan3D-2mini 0.6B + E13` ↔ `Hunyuan3D-2.0-turbo 1.1B`, `8/8` unit pass, `2.11×` UV-cache speedup), jumping to **`8.94/10`** Smooth UV & **`8.66/10`** `0.27s` Direct Voxel (`E10`), **`8.90/10`** `E16` SAM 2.1 semantic multi-mesh separation (`Umbrella 9.7`, `Keyboard 9.2`, `PCB 8.9`), **`8.93/10`** (`+1.38` pts) `E17` Cycles AgX PBR, and `E19` `Marigold-IID-Appearance` FP16 delighting (`5.28–5.66 GiB`, reducing Vespa leather glare `-41.9%` and PCB chip blowout `-30.1%` with `0` regressions after clamping `F19` OOD metallicity bias). In **`E23`**, we further plugged **`TripoSG 1.5B`** (MIT, `7.95 GB`, standout rigid `PCB` geometry `0.9308` IoU with 4 recessed corner holes) and **`PartCrafter`** (NeurIPS'25, MIT, `3.97 GB` — honest diagnostic negative `F22` at 512 tokens/part on M4) directly into `CORE3D_REGISTRY` under `<8 GiB` RAM.
3. **Isometric 3D Room Composer v2 (`E20`):** Eliminated all five Phase 8 scene defects across **all 7 bilingual Thai/EN themes** (`library`, `classroom`, `garage`, `bedroom`, `cafe`, `studio`, `default`; **`18/18` routing**, **`7/7` CPU clearance PASS**), `Viglong/Orient-Anything` (`cropbaseEx03`, **4/4 = `100%`** exact GT yaw calibration), a `60`-asset CC0 catalog, `FTS5 → SigLIP` semantic reranking (**`15/15`** clean + **`5/5`** adversarial disambiguation), and LayoutVLM-inspired multi-row + 2D tabletop + post-import world-AABB clamping — achieving **`0` floor/tabletop collisions**, **`45.6–71.0 mm`** verified wall margins, and **`9.0–9.2/10`** real Cycles AgX quality across 6 rendered hero rooms (`library`, `classroom`, `garage`, `bedroom`, `cafe`, `studio`).
4. **Offline Bilingual Thai / EN / Isan Speech-to-3D, Post-Correction & TTS (`E21` + `E21b`):** Our FP16 MLX conversion of **`OpenThai2.1-ASR-Offline`** (`1.54 GB`) reached **`9.91%` CER / `18.42%` WER** in **`1.51 GiB` RSS**, complemented by `50.5M` INT8 ONNX CPU **`Paxa PoopeyASR`** (`45.8 ms/clip` = **`86.46×` real-time**, `0.46 GiB` RSS). Adding pure-stdlib **`E21b` ASR Post-Correction (`thai_3d_postprocessor.py`, `<0.04 ms/clip`, Course Menu #5)** resolved `F21` minimal-pair errors & Thai spoken CAD dimensions — slashing `openthaiv21_mlx` CER **`9.91% → 4.17%`** (WER `18.42% → 5.36%`, 3D KW **`95.45%`**), `poopey_asr` CER **`17.66% → 7.04%`** (CAD Dim **`0% → 80%`**), and lifting live `WePM-4B-v9-WiSE25` E2E Asset-Type accuracy **`90% → 100%` (`10/10`)** with **`12/12` botanical anti-regression PASS**.
5. **Zero-CUDA Auto-Rigging, Asset Quality Gate & Cross-Track Interop (`E22`):** Rigged **`6/6`** assets (`4` SAM 2.1 props + `2` humanoids) into valid glTF 2.0 `skins` + `animations` + Kaydara `.fbx` + `.bvh` in `1.07–4.84s/asset` with **`0` NaN weights, `0.0` weight-sum error**, and **`0.0000 m` evaluated foot grounding** via Blender `5.2.5 LTS` + MIT `na-bey/gait-motion`. Built pure-stdlib **`src/eval/asset_quality_gate.py`** (`13/13` v10 showcase/E22/bridge `.glb`s PASS), proved zero-code **`E23 PartCrafter → E22 Rig`** interop (`5` joints, `0` seam splits, `0` NaN), unified all 4 tracks in **`src/studio/multimodal_e2e_cli.py`** (`3/3` real E2E traces PASS), and packaged `Team_Starter_Kit/Update2/` (`UniRigExternalProvider`).

---

## 1. Pocket3D v10 Modular Plug-and-Play Architecture

Every subsystem communicates through zero-dependency Python stdlib dataclasses, `@runtime_checkable` Protocols, JSON Schema (draft 2020-12) definitions, and env-swappable `ProviderRegistry` instances in `src/contracts/` (verified across Python `3.11` and `3.13`):

```mermaid
flowchart TB
    U["User Input: Thai/EN/Isan Speech (.wav) · Text Prompt · 2D Image"]
    SP["Track 1 · Speech Subsystem (E21 · src/contracts/speech.py)\nASR_REGISTRY: openthaiv21_mlx (9.91% CER) | poopey_asr (45.8ms) | http_webhook | teammate_plugin\nTTS_REGISTRY: macos_say | mms_tts_tha | f5_tts_thai"]
    BR["Multimodal Brain & Router (E06, E11, E18)\nWePM-4B-v9-WiSE25/45-MLX (4.06 GiB · Zero Glossary · 92% Route)\nRAG-3877 (256-d MRL) · SigLIP Pre-3D Gate"]
    CAD["Parametric CAD Track (E05–E07)\nQwen2.5-Coder-7B-4bit Retrieve-then-Edit\nsand3d / p3d_kit -> Exact-mm Live Sliders"]
    M3D["Core 3D Engine (E10, E12–E19 · CORE3D_REGISTRY)\nZ-Image-Turbo 4-bit -> E18 Auto-Router (2mini+E13 / 1.1B)\n-> E16 SAM 2.1 Multi-Mesh -> E17/E19 Delight PBR -> 0.27s Voxel"]
    RM["Track B · Isometric Room Composer v2 (E20 · SCENE_REGISTRY)\n7 Theme Shells · 60 CC0 + Objaverse -> SigLIP Reranker\n-> Orient-Anything (4/4 Yaw) -> LayoutVLM Multi-Row & 2D Tabletop Solver"]
    RG["Track 3 · Auto-Rig & Motion (E22 · RIG_REGISTRY)\nlocal_prop_articulator (SAM2 Pivots) · local_humanoid_autorig (21-bone + gait-motion)\nHot-Swap Slot: unirig_external (MIT UniRig / Apache MagicArticulate)"]
    UI["Live Local Studio & Offline QA (web/ · tests/)\nBlender 5.2.5 Cycles AgX · Three.js PBR Viewport · pre_publish_audit.py"]

    U --> SP
    SP -- "SpeechTranscriptionResult (editable confirm per F21)" --> BR
    U --> BR
    BR -- "Exact-mm CAD / Furniture" --> CAD
    BR -- "Open-Vocab Props / Vehicles / Characters" --> M3D
    BR -- "Indoor Room / Scene" --> RM
    CAD --> UI
    M3D -- "Mesh3DArtifact (.glb + PBR + parts_manifest)" --> RG
    M3D -- "Mesh3DArtifact (canonical_pose)" --> RM
    RG -- "RigArtifact (rigged .glb/.fbx + .bvh)" --> UI
    RM -- "RoomSceneArtifact (scene.glb + Cycles PNG)" --> UI
    UI -- "Status text -> SpeechSynthesisResult (.wav)" --> SP
```

### Hardware & Storage Discipline (Verified Zero-Leak Compliance)
- **External SSD Isolation:** All virtual environments (`.venvs/wepm-mlx`, `.venvs/mesh3d`, `.venvs/sand3d-bpy`, `.venvs/mflux`, `.venvs/speech-mlx`), model weights (`models/`), caches (`HF_HOME="/Volumes/A/AI Workshop II/cache/hf"`), and experiment artifacts live strictly on External SSD; internal `~/.cache/huggingface` remains **`36 KiB`**.
- **Shared MPS/GPU Lock:** All concurrent local MPS/MLX/Cycles jobs serialize safely through `scripts/with_gpu_lock.sh` to avoid unified-memory contention on `16 GB` M4 Air.
- **Automated Regression & Privacy Gate:** `tests/` (contract, core router, scene v2, speech, rigging, privacy/hygiene) + `src/eval/pre_publish_audit.py` enforce `0` private path leaks, `0` tracked `.ipynb` lab files, `0` broken links, and numeric parity across all documentation surfaces.

---

## 2. Master Experimental Progression Ledger (`E01 → E23`)

Every metric below is verified directly from `results/metrics.json` and per-experiment structured JSON reports (`e19_metrics.json`, `e20_metrics.json`, `e21_metrics.json`, `e22_metrics.json`, `e23_metrics.json`).

| Exp | Milestone / Focus | Key Models & Hardware | Headline Verified Result | Colab Units | Full Report |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **E01** | Phase 1 Local Baseline & 3D RAG | `WePM-1.0-2B` (4-bit MLX, M4) | `256-d` MRL Text→3D R@5 **`85.3%`** (`67.7%` Img→3D); Untuned `.glb` Pass **`0.0%`** (`2.73 GiB`) | `0.00` | [E01](experiments/E01_phase1_local_baseline.md) |
| **E02** | Phase 2 Fair 4-Way LoRA Ablations | `LoRA` vs `QLoRA` vs `DoRA` vs `rsLoRA` (`L4`) | `rsLoRA` best loss (`1.207 → 0.4485`, `11.3m`); `QLoRA` `-30.6%` VRAM (`5.26 GiB`); `DoRA` BF16 NaN (`F02`); first compiled `.glb` (`10%`) | `11.58` | [E02](experiments/E02_phase2_lora_ablations.md) |
| **E03** | Phase 3 On-Policy GRPO-RLVR | `WePM-2B` `50×G=4` GRPO vs Short SFT (`L4`) | `SimReady-10` `.glb` pass **`20% → 50%`** (`2.5×`, `0` crashes); exposed single-loft proxy gaming (`F05`); proved 3-mode retention | `6.93` | [E03](experiments/E03_phase3_grpo_rlvr.md) |
| **E04** | Phase 4 Local Closed-Loop Studio | `WePM-2B-GRPO` + Mode E/J Visual Critic (M4) | Local M4 `.glb` pass **`30% → 80%` (`8/10`)**, mean reward `0.820`, `C = 0.661` in **`2.80 GiB`** RAM | `0.00` | [E04](experiments/E04_phase4_closed_loop_studio.md) |
| **E05** | Phase 6 Scaling to `WePM-4B` v2 | `3,613` Multi-Part SFT + `480` Cycles Visual-GRPO (`A100`) | **`100%` (`10/10`)** Local M4 Closed-Loop (`4B-SFT CL`: `C = 0.926`, `vis = 0.857`, `4.21 GiB`); `4B-GRPO` `90%` single-shot but Step-80 2-primitive collapse (`F06`) | `~73` | [E05](experiments/E05_phase6_pocket3d_v2_4b.md) |
| **E06** | Phase 7 Hybrid Studio & Cross-Paradigm | `RAG-3877`, `Coder-7B` vs `Qwen3-8B` vs `WePM-4B`, `TripoSR`, `Hunyuan3D-2mini` (M4) | `Coder-7B` Ret-Edit **`100%` Pass/Dim/Color** (`0.9973`); Mode J Router **`100%` (`14/14`)**; proved CAD vs Mesh complementarity (`F07`) | `0.00` | [E06](experiments/E06_phase7_hybrid_studio_benchmark.md) |
| **E07** | Phase 10 Track A v5 Multi-Part CAD | `Architect-4B-v5` (`L4`) + `Coder-7B-v5` (`A100`) + **Lossless BF16 MLX LoRA** | Discovered `125.2%` 4-bit re-quant erasure (`F09`) → fixed to **`0.0%` loss** (`5.19 GiB`); Matched-5 `C: 0.611 → 0.820`, `100%` OOD compile | `~46` | [E07](experiments/E07_phase10_track_a_v5_multipart.md) |
| **E08** | PocketVoxel v7 Open-Vocab Code-to-Voxel | `3,069` Multi-Paper Dataset (`SuperDec`/`SuperFit`/`BrickGPT`) + `8ms` GRPO (`L4`) | Zero-Shot 12 Compile **`100%`**, Pass@1 `75%`, `2.6×` over Untuned 7B (`1.50 → 3.90/10`); uncovered `F11` & `F12` | `22.5` | [E08](experiments/E08_pocketvoxel_v7.md) |
| **E09** | PocketVoxel v8 Multi-View SigLIP GRPO *(Honest Negative)* | `24.9ms` 4-view NumPy renderer + `SigLIP` reward (`ρ: -0.009 → +0.852`) (`L4`) | Compile `55% → 90%`, Zero-Shot Pass@1 `91.7%`, **but Blind-Label Human QA stayed `2.00–2.60/10`** → proved `F13` blind 7B spatial ceiling | `17.95` | [E09](experiments/E09_pocketvoxel_v8_visual_grpo.md) |
| **E10** | **Pocket3D v9 / v9.5 Hybrid Breakthrough** | `WePM-4B` Thai Architect (`93.3%`) + `Z-Image` + `Hunyuan3D` + Multi-View UV + `0.27s` Voxel + Rig-Ready `.fbx` (M4) | Jumped Blind QA **`1.4 → 8.94/10`** Smooth UV & **`8.66/10`** Direct Voxel; Pure Thai Tuk-Tuk **`9.0/10`**, Cactus **`8.5/10`**; `<0.57s` CIELAB recolor | `0.00` | [E10](experiments/E10_pocket3d_v9_hybrid_studio.md) |
| **E11** | **`WePM-4B` Zero-Glossary RLVR + WiSE-FT** | `rsLoRA` + `GRPO` (`L4`) + **WiSE-FT (`λ=0.25/0.45`)** on `E11-Bench-50` (M4) | Solved `F15` LoRA OOD collapse (`88% → 60%` homonyms): **`WiSE25` `0.876` Mean** (`92%` Route, `1.67%` Leak), **`WiSE45` `98.1%` Cluster F1**; exposed `F16` | `5.58` | [E11](experiments/E11_wepm4b_thai3d_rlvr.md) |
| **E12** | **Auto Multi-Mesh 3D Part Split** | Pure-NumPy Shadow-Invariant CIELAB + Crease Potts MRF (`0.32–0.48s` M4 CPU) | Solved `F16` single-UV overlap: **5-Mesh Red Vespa `4.8 → 5.8 → 8.4/10`** (`0%` bleed); Text-Only Wooden Box **`9.0/10`**, PCB **`8.2/10`** | `0.00` | [E12](experiments/E12_multimesh_part_segmentation.md) |
| **E13** | **Thin-Part Rescue + 2048px UV** | Shadow-Proof Rescue Mask + Micro-Dust Filter + Ground Leveling + Octree `320` (M4) | Solved `F17`: **Umbrella `4.5 → 8.9/10` (`+4.4`)**, **Keyboard `6.4 → 8.5/10`** (`38.3° → 0°` leveled); 3-Obj Mean **`6.37 → 8.53/10` (`+2.16`)** | `0.00` | [E13–E14](experiments/E13_E14_thin_part_rescue_and_backbone_scaling.md) |
| **E14** | **0.6B vs 1.1B Backbone Scaling** | `Hunyuan3D-2mini (0.6B)` vs `Hunyuan3D-2.0-turbo (1.1B, 6.17 GiB)` (M4) | Complementary strengths: **`1.1B` wins rigid flat electronics (`PCB 9.1/10`)** while **`0.6B + E13` wins thin/curved/keys (`8.9 / 8.5`)** `2.5×` faster | `0.00` | [E13–E14](experiments/E13_E14_thin_part_rescue_and_backbone_scaling.md) |
| **E15** | **Multi-View `2mv` Ablation** *(Honest Negative)* | `Hunyuan3D-2mv-turbo` (`4.6 GB`, 3 synthetic views, `191.5s`, `7.03 GiB` M4) | **Honest `F18` finding:** Synthetic img2img cross-view mismatch lost to Single-View (**`7.33` vs `8.63/10`, `-1.30`**); reserved `2mv` for real turntable photos | `0.00` | [E15–E18](experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E16** | **SAM 2.1 Calibrated Multi-Mesh** 🏆 | `facebook/sam2.1-hiera-tiny` (`149 MB`, `0.49s` MPS) + Neck/Elevation-Lip MRF (M4) | Solved monochrome part fusion: **Umbrella `9.7/10`**, **Keyboard `9.2/10`**, **PCB `8.9/10`**, **Vespa `7.8/10`** (**`8.90/10`** mean) | `0.00` | [E15–E18](experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E17** | **True glTF 2.0 PBR Maps (Cycles AgX)** 🏆 | Per-part `metallicRoughnessTexture` + tangent-space `normalTexture` + Seam LAB (M4) | **4/4 wins under real Cycles AgX (`7.55 → 8.93/10`, `+1.38`)**: Vespa `9.2`, PCB `9.1`, Keyboard `8.8`, Umbrella `8.6` | `0.00` | [E15–E18](experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E18** | **v9.8 Smart Auto-Router & Speedups** 🏆 | `aligned_uv_auto` + Pass-1 UV Cache + Warm `mflux` Batch (M4) | **`8/8` Router unit pass**; **`2.11×` Pass-2 UV speedup** (`21.98s → 10.40s`); `1.52s` single-load warm batch views | `0.00` | [E15–E18](experiments/E15_E18_multiview_sam2_pbr_v98.md) |
| **E19** | **v10 Contracts, Neural Delight PBR & MV Probe** | `src/contracts/` + `Marigold-IID-Appearance` FP16 (`2.58 GB`, `5.66 GiB`) + `Zero123++ v1.2` (M4) | **0 regressions across 4/4 Cycles AgX** (seat glare `-41.9%`, PCB chip `L_p95 -30.1%`, keycaps `-22.9%`); caught `F19` IID metallicity OOD; `Zero123++` fixes `F18` visually (`Tuk-Tuk ΔE 3.63`) but `13.71 GiB` / `5.6m` | `0.00` | [E19](experiments/E19_v10_delight_pbr_and_mv.md) |
| **E20** | **Track B Isometric 3D Room Composer v2 (7 Themes)** 🏆 | 7 Theme Shells + Two-Tier Thai/EN Router + `Orient-Anything` (`351 MB`) + `60` CC0 + `SigLIP` Reranker + LayoutVLM Solver (M4) | **`4/4` (`100%`)** GT yaw, **`15/15` + `5/5`** reranker, **`18/18` bilingual routing**, **`7/7` themes `R=1.000` / `0` col**; 6 rendered rooms (`library`, `classroom`, `garage`, `bedroom`, `cafe`, `studio`) **`9.0–9.2/10`** Cycles AgX (`45.6–71.0 mm` wall margin) | `0.00` | [E20](experiments/E20_track_b_isometric_room_v2.md) |
| **E21 / E21b** | **Track 1 Bilingual Speech-to-3D + ASR Post-Correction (`Menu #5`)** 🏆 | `OpenThai2.1-MLX` (`1.54 GB`) + `Paxa PoopeyASR` (`55 MB` ONNX) + `thai_3d_postprocessor.py` (`<0.04 ms`) + `macos_say`/`MMS-TTS` + `WePM-4B` (M4) | `E21`: `openthaiv21_mlx` `9.91%` CER (`1.51 GiB`), `poopey_asr` **`45.8 ms` (`86.46×` RT)**, `20/20` Intent, `10/10` Route/Pose; **`E21b` Post-Correction (`F21` Fix)**: `openthaiv21_mlx` **`9.91% → 4.17%` CER** (`95.45%` 3D KW), `poopey_asr` **`17.66% → 7.04%` CER** (CAD Dim `0% → 80%`), Live `WePM-4B` Asset-Type **`90% → 100%` (`10/10`)**, `12/12` botanical anti-regression PASS | `0.00` | [E21](experiments/E21_thai_en_speech_to_3d.md) |
| **E22** | **Track 3 Zero-CUDA Auto-Rig, Quality Gate & Bridge** 🏆 | Blender `5.2.5` Prop/Humanoid Rigger + `na-bey/gait-motion` (MIT) + `asset_quality_gate.py` + `Team_Starter_Kit/Update2/` (M4) | **`6/6` rigged (`1.07–4.84s`)** (`0` NaN, `0.0` weight err, `0.0000 m` foot ground); **`asset_quality_gate.py` `13/13` PASS**; zero-code **`E23 PartCrafter → E22 Rig`** bridge (`5` joints, `0` seam splits, `0` NaN); `multimodal_e2e_cli.py` **`3/3` E2E traces PASS** | `0.00` | [E22](experiments/E22_auto_rig_articulation.md) |
| **E23** | **Next-Gen 3D Backbone Plug-in Pilot (`TripoSG` & `PartCrafter`)** | `src/mesh_3d/nextgen_backbones.py` (`CORE3D_REGISTRY`: `TripoSG 1.5B` MIT `7.95 GB`, `PartCrafter` MIT `3.97 GB`, CUDA-gated `Hi3DGen`) (M4 MPS) | Solved 4 MPS porting bottlenecks (`<8 GiB` RAM, `~25×` faster SDF decode). **`TripoSG 1.5B` + Plug-in 2048px UV:** standout rigid **`PCB` (`0.9308` IoU, 4 corner holes, `9.2/10` geom)** & watertight `Robot` (`0.8891` IoU, `298–399s`). **`PartCrafter` (`512` tok):** honest negative **`F22`** (`98.0–98.7%` dominant-slot collapse + OOD PCB shredding) | `0.00` | [E23](experiments/E23_nextgen_3d_backbone_pilot.md) |

---

## 3. Core Scientific Findings & Course Alignment (`CP412704`)

### 3.1 Five Transferable Research Insights
1. **Test-Time Verifier-Guided Repair & Weight-Space Interpolation Beat Blind RLVR Over-Optimization (`E03, E05, E11` ↔ Week 05 Qwen4 Lesson):**
   - Exactly paralleling CP412704 Week 05's `Qwen4-35B-A3B` CyberDefense GRPO finding (where training reward climbed monotonically while held-out accuracy peaked at `update-50` `6/12` and collapsed below base at `update-100` `3/12`), Pocket3D encountered three distinct RLVR failure regimes: `F05` single-loft collapse (`E03`), `F06` Step-80 2-primitive conservative collapse (`E05`), and `F15` zero-signal / OOD vocabulary collapse (`E11`, `Homonym Acc 88% → 60%`).
   - In every case, **held-out evaluation** caught the collapse, and either **test-time verifier-guided repair (`E05`: `70% → 100%`, `C = 0.926`)** or **WiSE-FT weight interpolation (`E11`: `λ = 0.25 → 0.876`, `0` extra GPU units)** strictly Pareto-dominated both base and fully fine-tuned checkpoints.
2. **Real Physically-Based Rendering (`Cycles AgX`) & Blind-Label Audits Are Non-Negotiable (`E09, E17, E19, E20, E22`):**
   - Proxy rewards and fast preview renderers lie: `E08` BrickGPT reward (`ρ = -0.009`), `E09` label-biased self-grading (`4.72` vs true `2.22/10` blind QA), `E17` `BLENDER_WORKBENCH` ignoring PBR maps, `E19 v1` Vespa headlight material flip, `E20 v1` library baseboard z-fighting, and `E22 v1` umbrella shaft gap / fused Vespa wheel tearing were **all caught solely by inspecting real Blender Cycles AgX renders**.
3. **Data-Centric & Representation Engineering Outperforms Raw Parameter Scaling on 16 GB Laptops (`E07, E10, E13–E14, E16, E20`):**
   - Fixing `F09` 4-bit MLX LoRA quantization (`0.0%` signal loss), `F17` thin-structure mask amputation (`+2.16` pts over `1.8×` backbone scaling), `E16` SAM 2.1 monochrome part lifting (`8.90/10`), and `E20` canonical orientation + SigLIP reranking (`4.5 → 9.1/10`) all cost **`0.00` Colab Units** and ran natively under `7 GiB` unified RAM.
4. **Hybrid Paradigm Specialization Beats Monolithic Models (`E06, E10, E14, E18, E21`):**
   - Exact-mm furniture/CAD belongs to **Retrieve-then-Edit Code-to-3D** (`Coder-7B`: `100%` dim, `13–20` live sliders, `39 KB`); organic/cultural/complex props belong to **Multi-View UV Smooth Mesh + `0.27s` Direct Voxel** (`Hunyuan3D-2mini/2.0` + `E16/E17`); offline Thai ASR pairs **`OpenThai2.1-MLX` (`9.91%` CER)** for high-accuracy transcription with **`Paxa PoopeyASR` (`45.8 ms` CPU)** for instant low-RAM capture.
5. **Modular Contracts Turn Single-Machine Limits Into Team-Parallel Superpowers (`E19–E22`):**
   - Defining `src/contracts/` cleanly decoupled MacBook Air M4 baselines from CUDA-only SOTA models (`TRELLIS.2-4B`, `PartCrafter`, `UniRig`, `MagicArticulate`) and teammate custom Thai Whisper+LoRA models — any teammate can hot-swap their model via a single `POCKET3D_<KIND>_PROVIDER` environment variable.

### 3.2 Direct Alignment with CP412704 Syllabus
- **Week 02 (Attention):** Scaled dot-product & hybrid linear-attention (`Gated DeltaNet`) memory profiles studied in `WePM` (`E01–E05`) and `Qwen4` (`labs/week05_qwen4/`).
- **Week 03 (VLMs, LoRA & 7-Question Paper Reading):** Complete 4-way LoRA/QLoRA/DoRA/rsLoRA ablation (`E02`), Lossless BF16 MLX LoRA (`E07`), and WiSE-FT (`E11`).
- **Week 04 (Top-Venue Paper Reading):** Full 7-question summaries of **LayoutVLM (CVPR 2025)** and **UniRig (SIGGRAPH 2025)** directly driving `E20` and `E22` (local coursework notes in `labs/week04_paper_reading/`).
- **Week 05 (Qwen4 Foundation Model & Held-Out GRPO):** Complete 39-cell analysis & empirical parallel between `Qwen4` `update-50/100` GRPO checkpointing and Pocket3D `E05/E11` (local notes in `labs/week05_qwen4/`).
- **Week 08–09 Preview (Thai ASR WER/CER):** Executed full 6-config local Thai/EN/Isan ASR + TTS benchmark (`E21`) ahead of schedule, ready for teammate Whisper+LoRA integration!

---

## 4. Complete Honest Failure Taxonomy (`F01 → F22`)

> *"A failed run is still a result. Show it."* — Every major failure encountered from Dec 7 to Dec 25 is cataloged with root cause and verified mitigation:

| ID | Phase / Exp | Failure Mode | Verified Root Cause & Engineering Mitigation |
| :-: | :--- | :--- | :--- |
| **F01** | `E01` | Prompt API Cheat Sheet Mismatch (`s3d.cyl` vs `s3d.cylinder`) | Audited `sand3d 1.7.0` via `inspect.signature`; archived broken v1 in `metrics.json -> failed_runs`. |
| **F02** | `E02` | `DoRA` BF16 `NaN` Divergence (`1,200/1,200` micro-batches) + `5×` Unmerged Stall | Row-wise magnitude norm overflow on `Qwen3.5` hybrid linear-attention layers → adopted `rsLoRA` across `E02–E11`. |
| **F03** | `E02` | `no_repeat_ngram_size=5` Destroyed `s3d.poly([...])` Tuples | Removed n-gram bans permanently; curated short programs + clean nucleus sampling. |
| **F04** | `E03` | `gradient_checkpointing` Silently Disabled KV-Cache During Rollouts (`77s/64 tok`) | Disabled checkpointing during rollouts/evals and re-enabled strictly for backward (`>10×` speedup). |
| **F05** | `E03 → E04` | Subtle Single-Loft Proxy Gaming (`R = 0.93–1.00` on 1-mesh handles) | Added `WePM` Mode E+J Visual Critic in `E04` (`spatula_h01` `P_proxy: 0.48 → 0.08`, 1 → 2 meshes). |
| **F06** | `E05` | 2nd-Order "2-Primitive Conservative Collapse" in Visual-GRPO v2 (Step 80+) | Structural reward (`0.52`) overwhelmed visual cosine delta (`+0.034`) → `4B-SFT + Closed-Loop` achieved `100%`, `C = 0.926`. |
| **F07** | `E06` | Flat 2D Icon Pancake Collapse in Single-View Mesh Engines & `Qwen3-8B` Material Loop | `WePM-4B` Mode J Hybrid Router (`14/14`) + promoted `Qwen2.5-Coder-7B` (`100%` Pass/Dim/Color). |
| **F08** | `v3–v4 → E20` | Closed-Catalog Room Collapse (`ห้องซ้อมดนตรี → Bedroom`) & Wild Objaverse Traps | Pivoted first to single-object mastery (`E07–E18`), then resolved all 5 room root causes cleanly in **`E20`** (`9.0–9.2/10`). |
| **F09** | `E07` | 4-Bit MLX Re-Quantization Erased `125%–207%` of Fine-Tuned LoRA Signal | Built **Lossless Runtime BF16 MLX LoRA** (`mlx_lm.load(base_4bit, adapter_path=...)`: `err/ΔW = 0.000%` in `5.19 GiB`). |
| **F10** | `E07` | SFT Over-Sharpening API Loop (`headphones_v5`) & Far-OOD Boundary | Added explicit valid-API whitelist recovery in Live Studio & shifted open-vocab shapes to hybrid pipeline (`E10`). |
| **F11** | `E08 → E09` | Geometry-Only 8ms GRPO Reward-Vision Misalignment (`ρ = -0.009`) | Built `24.9 ms` 4-view NumPy renderer + frozen `SigLIP` discriminative judge (`ρ = +0.852`, $p = 0.0009$). |
| **F12** | `E08 → E09` | Unlabeled `SuperFit` (`56%`) + `4×` `Iconic-20` Prior Bleed (`dino-cactus`) | Filtered `1,230` bad lumps via SigLIP, AST-annotated `99.7%` scripts, balanced `Iconic-50` at `1×`. |
| **F13** | `E09 → E10` | Fundamental Spatial Hallucination Ceiling of Blind 7B Text → 3D Code (`2.0–2.6/10` Blind QA) | Architectural pivot in `E10`: `WePM-4B` Architect + `Z-Image-Turbo` + `Hunyuan3D` + `0.27s` Direct Voxel (`1.4 → 8.94/10`!). |
| **F14** | `E10 v9.5` | `rembg` White Interior-Hole Projection Splotches & Cross-Part Color Bleed | Added Interior-Hole Leak-Proof Mask + Depth-Discontinuity Guard + Orthographic Back+Top Multi-View UV baking. |
| **F15** | `E11` | Closed-Set Thai Vocabulary Overfitting & Zero-Signal GRPO (`λ = 1.00`, Homonyms `88% → 60%`) | Resolved with `0` extra GPU units via **WiSE-FT** ($W_{\text{base}} + \lambda\Delta W$): `WiSE25` **`0.876`**, `WiSE45` **`98.1%` F1**. |
| **F16** | `E11 → E12` | Single-UV CIELAB Spillover-vs-Dropout Wall (`Vespa 4.8 → 5.8/10`) | Solved by **`E12`** Shadow-Invariant CIELAB + Crease Potts MRF Multi-Mesh split (`Vespa 8.4/10`, `0%` cross-part bleed). |
| **F17** | `E13` | `rembg` Thin-Shaft Erasure (`55–83%`) + Legacy `70%` Largest-Comp Filter Amputation | Solved by Shadow-Proof Thin-Structure Rescue + Micro-Dust-Only Filter + Auto Ground-Leveling (`Umbrella 4.5 → 8.9/10`). |
| **F18** | `E15 → E19` | Synthetic Multi-View Cross-View Conflict on `Hunyuan3D-2mv-turbo` (`8.63 → 7.33/10`) | Keep `E18` Single-View Auto-Router default on M4 16 GB; `E19` proved `Zero123++` fixes geometry visually (`ΔE 3.63`) but needs `13.71 GiB` / `5.6m` → target `≥24 GB`/Colab in v11. |
| **F19** | `E19` | Indoor-Trained `Marigold-IID` Metallicity OOD Over-Prediction (`0.60–0.85` on studio dielectrics) | Clamped learned R/M strictly inside `E16` SAM 2.1 semantic dielectric envelopes (`keycaps m=0.000`, `seat m=0.001`, `0` regressions). |
| **F20** | `E20 / E22` | Unnormalized Wild-GLB Ortho Clipping & Fused Single-Shell Wheel Tearing (`414` seam edges) | Raised ortho `clip_end = max(1000, r*25)` in `Orient-Anything` (`4/4` yaw) + auto fused-shell seam detection in `auto_rig_prop.py` switching to tear-free steer+bank (`minZ ≥ 0`). |
| **F21** | `E21 → E21b` | Thai Acoustic Minimal-Pair Error Propagation (`โต๊ะไม้โอ๊ค → ต้นไม้โอ๊ก`, `หน้าแปลน → หน้าแปล`) & Spoken CAD Numbers | Solved at two layers: (1) editable HITL transcript confirmation in Live Studio + (2) **`E21b` pure-stdlib `thai_3d_postprocessor.py`** (`<0.04 ms`, `openthaiv21_mlx` CER `9.91% → 4.17%`, `poopey_asr` CAD Dim `0% → 80%`, live `WePM-4B` Asset-Type **`90% → 100%`**, `12/12` botanical anti-regression PASS). |
| **F22** | `E23` | Native Multi-Part Dominant-Slot Collapse (`98.0–98.7%` faces in 1 slot) & Flat-PCB OOD Shredding (`PartCrafter` `512` tok on M4 MPS) | Keep `Hunyuan3D` (`aligned_uv_auto`) + `E16` SAM 2.1 lifting (`8.90/10`, `5–13s`) as M4 production default; offer `TripoSG 1.5B` (`triposg_mps_local`) as opt-in precision geometry (`PCB 0.9308` IoU); reserve `1024–2048`-tok `PartCrafter` + `TRELLIS.2-4B` / `Hi3DGen` for Colab Pro A100/L4. |

---

## 5. Reproducibility, Verification & Companion Documents

```bash
# 1. Run full automated v10 contract, core, scene, speech, rigging & hygiene test suite (<5s CPU)
.venvs/mesh3d/bin/python -m unittest discover -s tests -t . -v

# 2. Run pure-stdlib 3D Asset Quality Gate across showcase GLBs
python3 src/eval/asset_quality_gate.py web/assets/v10_public/*.glb

# 3. Run unified 4-Track Voice -> 3D/Room -> Auto-Rig -> TTS CLI
.venvs/speech-mlx/bin/python src/studio/multimodal_e2e_cli.py --audio results/e21_speech/bench_audio/u04_umbrella_th.wav --dry-run-3d

# 4. Run 6-surface pre-publish privacy, broken-link & metric sync audit
python3 src/eval/pre_publish_audit.py

# 5. Launch Offline Pocket3D v10 Live Studio (Voice + 3D + Multi-Mesh PBR + Room v2 + Auto-Rig)
HF_HOME="/Volumes/A/AI Workshop II/cache/hf" python3 web/serve.py --port 8765
```

### Complete Documentation Index
- **Deep Research & v11 Upgrade Playbooks:** [V10_DEEP_RESEARCH_REPORT.md](research/V10_DEEP_RESEARCH_REPORT.md) · [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md)
- **Living Roadmap & Team Architecture:** [ROADMAP_V2_EVOLUTION.md](ROADMAP_V2_EVOLUTION.md) · [TEAM_OVERVIEW.md](TEAM_OVERVIEW.md)
- **QA Signoff & Academic Citations (`54` BibTeX entries):** [QA_AUDIT_V10.md](QA_AUDIT_V10.md) · [REFERENCES_AND_CREDITS.md](REFERENCES_AND_CREDITS.md)
- **Full Experiment Series (`E01–E23`):** [E01](experiments/E01_phase1_local_baseline.md) · [E02](experiments/E02_phase2_lora_ablations.md) · [E03](experiments/E03_phase3_grpo_rlvr.md) · [E04](experiments/E04_phase4_closed_loop_studio.md) · [E05](experiments/E05_phase6_pocket3d_v2_4b.md) · [E06](experiments/E06_phase7_hybrid_studio_benchmark.md) · [E07](experiments/E07_phase10_track_a_v5_multipart.md) · [E08](experiments/E08_pocketvoxel_v7.md) · [E09](experiments/E09_pocketvoxel_v8_visual_grpo.md) · [E10](experiments/E10_pocket3d_v9_hybrid_studio.md) · [E11](experiments/E11_wepm4b_thai3d_rlvr.md) · [E12](experiments/E12_multimesh_part_segmentation.md) · [E13–E14](experiments/E13_E14_thin_part_rescue_and_backbone_scaling.md) · [E15–E18](experiments/E15_E18_multiview_sam2_pbr_v98.md) · [E19](experiments/E19_v10_delight_pbr_and_mv.md) · [E20](experiments/E20_track_b_isometric_room_v2.md) · [E21](experiments/E21_thai_en_speech_to_3d.md) · [E22](experiments/E22_auto_rig_articulation.md) · [E23](experiments/E23_nextgen_3d_backbone_pilot.md)
