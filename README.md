# Pocket3D — End-to-End Local Multimodal AI Studio: Bilingual Speech (TH/EN) → Text/Image → Code & Hybrid 3D Models → Rig-Ready & Animation

**CP412704 — Artificial Intelligence Workshop II**  
College of Computing, Khon Kaen University · Semester 2, 2026  
Instructor: Dr. Teerapong Panboonyuen (P'Kao)

[![Live Showcase](https://img.shields.io/badge/Live_3D_Showcase-GitHub_Pages_(v13.5)-0f766e?style=flat-square)](https://enderplayer078.github.io/Pocket3D/) [![Milestones](https://img.shields.io/badge/Experiments-E01%E2%80%93E36_Verified-0369a1?style=flat-square)](results/metrics.json) [![Local AI](https://img.shields.io/badge/Runtime-Local_M4_%2B_Colab_Frontier_%2B_Offline_Critic-111827?style=flat-square)](#live-studio-quickstart-http1270018765) [![Slides](https://img.shields.io/badge/Interactive_Deck-EN%2FTH_19_Slides-4338ca?style=flat-square)](docs/presentation/POCKET3D_V11_DECK.html)

> **Live Interactive 3D Showcase & Research Ledger:** https://enderplayer078.github.io/Pocket3D/  
> **Interactive Bilingual Presentation Deck (19 Slides, Zero-CDN, EN/TH):** [docs/presentation/POCKET3D_V11_DECK.html](docs/presentation/POCKET3D_V11_DECK.html)  
> **Vision (`Pocket3D v12`):** A 100% Offline-Safe Local-First, Cloud-Extensible Modular 4-Track Multimodal AI 3D Creation Studio on Apple Silicon (MacBook Air M4 16 GB · `0.00` Colab Units across `E12–E27` & `E30–E32`) + Colab Pro Cloud Frontier extensions (`E28–E29` · `2.40` total Units, `197.60` preserved, `0` active VMs) + **Zero-Unit NVIDIA Build NIM Frontier Validation & Opt-In Hybrid Critique (`E30–E32`):**  
> **Track 1 Bilingual Speech (`E21/E21b/E26/E31`: `OpenThai2.1-MLX + E21b` `4.17%` CER at `0.037 ms` — `25,600×` faster & `2.2×` cleaner than Cloud `Nemotron-30B` `9.29%` + `F25` Omni-30B Thai fail) → Multimodal VLM Planning (`WePM-4B WiSE-FT` `0.8757` beats `7.5×` Cloud `30B` `0.8364`; `WiSE45` `0.9542` beats `30×` Cloud `120B` `0.9299` on Recolor) → Track A Core 3D (`Smart 0.6B↔1.1B` + `SAM 2.1` + `E17/E19` Delight PBR + `E24` 6K Retopo `-89.1%` + `E28` `TRELLIS 1.2B` Hybrid PBR + `E29` `BPT 8K`) ↔ Track B 7-Theme Room v2 & Hero Fusion (`E20/E25`: `9.2–9.3/10`, `0` col.) → Track 3 Zero-CUDA Auto-Rig, Exploded/SLERP Pack & `E29` `UniRig` Hot-Swap (`E22/E27/E29`) → Independent Blind Evaluation & Opt-In Hybrid Critique (`E30` `8/8` = `100%` Blind A/B, `SigLIP ρ=0.7724`, `F26`; `E32` `POST /api/vlm-critique` + Secret Gate).**

---

## System Architecture (`Pocket3D v11` Modular 4-Track Frontier Studio)

```text
[Track 1 · Speech]   Thai / EN / Isan Voice ──► ASR_REGISTRY (OpenThai2.1 MLX 4.17% / PoopeyASR ~30 ms) + E21b Post-Correction
    (E21/E26)        ──► E26 5-Condition Noise Robustness (200 Runs) & Stateful 3-Turn Voice-Edit Dialogue (Create→Recolor→Rig)
                                                                                   │
[Brain · Router]     Text / 2D Image ──► WePM-4B-v9 WiSE-FT (E11 · Zero Glossary · 92% Route · 1.67% Leak)
                                              │                                    │
         ┌────────────────────────────────────┼────────────────────────────────────┐
         ▼ (Exact-mm CAD)                     ▼ (Track A · CORE3D_REGISTRY)        ▼ (Track B · SCENE_REGISTRY · E20/E25)
   RAG-3877 + Coder-7B / v5          Smart 0.6B↔1.1B (8/8) / TripoSG 1.5B (E23/E24)   7-Theme Room v2 (60 CC0 + Orient-Anything)
   (Multi-Mesh + Live Sliders)       ──► E16 SAM 2.1 + E17/E19 Marigold Delight PBR   ──► E25 Hero Asset-in-Room Fusion Composer
                                     ──► E24 High→Low 6K Cycles Normal/ORM Retopo         (Garage+Vespa 9.3 · Studio+KB/PCB 9.2
                                         (−89.1% faces · 0 defects · 0.015–0.072% RMS)     Bedroom+Rig Robot 9.2 · 0 Collisions)
                                     ├──► 0.27s Direct Voxel & <0.57s Recolor
                                                                                   │
[Track 3 · Motion]   RIG_REGISTRY + E27 Engine Suite (Zero-CUDA Blender 5.2.5 bpy · 0 NaN · eval minZ=0.0000m)
    (E22/E27)        ├──► E22 Auto-Rigging (Prop Articulation + 21-Bone Humanoid gait-motion IK · 6/6)
                     ├──► E27 Part A: Exploded-View PBR Assembly Reels (5/5 interactive 90f .glbs · 0 overlaps)
                     └──► E27 Part B: Quaternion-SLERP showcase_mix (180f · 5 clips) → Certified .glb / .fbx / .bvh Bundle
```

- **Interactive Bilingual Slide Deck (`EN/TH`, 19 Slides):** [docs/presentation/POCKET3D_V11_DECK.html](docs/presentation/POCKET3D_V11_DECK.html)
- **Plug-and-Play Contract Registries (`POCKET3D_{ASR,TTS,MESH3D,RIG,SCENE}_PROVIDER`):** [src/contracts/](src/contracts/)
- **Opt-In Cloud Provider Adapter (`NVIDIA_API_KEY` via `.env`, 100% Offline-Safe):** [src/providers/nvidia_nim.py](src/providers/nvidia_nim.py)
- **Full Academic Citations & Open-Source Licenses:** [docs/REFERENCES_AND_CREDITS.md](docs/REFERENCES_AND_CREDITS.md)
- **Single Source of Truth Metrics (`E01–E36`):** [results/metrics.json](results/metrics.json)
- **Architecture & Guardrails:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Full Experiment Progression (`E01 → E36`)

> **Scientific Honesty Principle:** *"A failed run is still a result. Show it."* Every experiment below includes real Blender Cycles renders and honest failure forensics (`F01–F29`), including negative results and real catches in `E09` (`F13`), `E11` (`F15`), `E15` (`F18`), `E19` (`F19`), `E20` (`F20`), `E21` (`F21`), `E23` (`F22` `PartCrafter`), `E24` (`F23` `TreeMeshGPT`), `E28–E29` (`F24` Colab capacity & Py3.13 shims), `E31` (`F25` `Omni-30B` Thai fail), `E30` (`F26` NIM `image_url` HTTP 503), `E33` (`F27` `QuadriFlow` vs Voxel/Decimate & `F28` smooth-shell AO micro-speckles), and `E36` (`F29` unseen monochrome-hero albedo shift on `WePM-4B-3D-Critic`).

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
| **E24** | **Game-Ready 6K Retopo & `TripoSG` v11 PBR** 🏆 | `TreeMeshGPT` MPS Probe (`F23`) + Blender `5.2.5` High→Low `2048px` Normal/ORM Baker + `TripoSG` SAM2+E19 (`0 U`) | **3/3 `-89.1%` faces (`55K→6K`)**, **`0` defects** (vs `1,149–1,934` naive wires), `0.015–0.072%` RMS, `12–37s`; `TripoSG` PCB+Robot PBR **`6/6` QA Gate PASS** | [E24](docs/experiments/E24_retopology_and_triposg_pbr.md) |
| **E25** | **Track A ↔ Track B Hero Room Fusion** 🏆 | `hero_room_fusion.py` (`pocket3d_hero_room_fusion`) + `Orient-Anything` (`+40.7°`) + Pre-Solve Spatial Injection (`0 U`) | **3/3 Cycles AgX (`48` spp) PASS (`0` col., `45.6–63.0 mm` wall):** Garage+Vespa **`9.3`**, Studio+KB/PCB **`9.2`**, Bedroom+Rig Robot **`9.2`** (`3/3` Gate, `2/2` Strict PBR) | [E25](docs/experiments/E25_hero_asset_room_fusion.md) |
| **E26** | **Noise ASR (`E21c`) & 3-Turn Voice-Edit** 🏆 | `robustness_bench.py` (`200` runs × 5 acoustic conditions) + `VoiceDialogueSession` (`Create→Recolor→Rig`) (`0 U`) | `OpenThai2.1+E21b`: `4.17%→6.94%` (15 dB) `→9.71%` (8 dB) `→15.34%` (Reverb); `Poopey+E21b` holds `4/5` CAD all 5; **3-Turn Thai Vespa `3/3` PASS (`0%` spillover)** | [E26](docs/experiments/E26_speech_noise_robustness_and_voice_dialogue.md) |
| **E27** | **Exploded-View Reels & SLERP Engine Pack** 🏆 | `exploded_view_reel.py` (MIT `open-3d-skills`) + `animation_blender_pack.py` (MIT `gait-motion`) (`0 U`) | **`5/5` Exploded PBR GLBs (`0` overlaps, `0.37–2.13s`)** + `180`-frame **`showcase_mix`** (`minZ=0.0000m`) certified `.glb` (`2.03 MB` · 5 clips) / `.fbx` / `.bvh` (**`6/6` Gate PASS**) | [E27](docs/experiments/E27_exploded_view_and_motion_suite.md) |
| **E28** | **Colab Pro `TRELLIS 1.2B` vs Local M4 + Hybrid PBR** 🏆 | `microsoft/TRELLIS-image-large` (MIT, `0.97 U` on T4 High-RAM · `F24` pivot + Py3.13 `SubMConv3d` shim) + Local `E16/E19` PBR | **`8/8` QA Gate PASS** (`minY=0.0m`, `6/8` Cloud wins, `1` mixed, `1` Local win) + **`3/3` Cloud-Geom+Local-PBR Hybrids PASS `--require-pbr`** (`trellis2_4b_external`) | [E28](docs/experiments/E28_colab_trellis2_ovoxel_pbr.md) |
| **E29** | **Colab Pro `BPT 8K` + `UniRig` Hot-Swap Proof** 🏆 | MIT `BPT 8K` + SIGGRAPH'25 MIT `UniRig` (`1.43 U` on T4 High-RAM) + Local Hybrid Skin + `multimodal_e2e_cli` swap | **`BPT 8K` `3/4` (`-84.9%` to `-98.8%`**, Robot `2,422f`, Box `708f`, Umbrella `656f`); **`UniRig` `4/4` skel + `4/4` `--require-rig` PASS** (Quadruped Elephant `28j`) + **Zero-Code `unirig_external` E2E swap (`0.14s`)** | [E29](docs/experiments/E29_colab_bpt_and_unirig.md) |
| **E30** | **Strict-Blind 3-Tier VLM Judge (`120B` + `SigLIP`)** 🏆 | `Nemotron-3.5-VL-120B` + Frozen Base `WePM-4B` (`3.78 GiB`) + Frozen `SigLIP-224` (`0.00 U`) | **`8/8 (100%)` randomized blind A/B alignment** (`seed=42`, `19S+8AB`), Frozen `SigLIP-224` **`ρ = 0.7724`** (`n=14`), honest **`F26`** NIM `image_url` `HTTP 503` audit & `-0.914` pt stricter single-frame bias (`9` critiques) | [E30](docs/experiments/E30_120b_vlm_blind_judge.md) |
| **E31** | **Local M4 vs NVIDIA NIM Cloud Frontier Pareto** 🏆 | `E11-Bench-50` + Thai/EN Speech (`156` NIM calls: `120B` / `30B` / `Omni-30B` · `0.00 U`) | Local **`WePM-4B-WiSE25` (`0.8757`) beats `7.5×` Cloud `30B` (`0.8364`)**; **`WiSE45` (`0.9542`) beats `30×` Cloud `120B` (`0.9299`) on Recolor**; Local **`E21b` (`4.17%` CER @ `0.037 ms`) beats Cloud `30B` (`9.29%` @ `948 ms`, `25,600×` faster)**; honest **`F25`** Omni-30B Thai fail | [E31](docs/experiments/E31_local_vs_cloud_frontier_pareto.md) |
| **E32** | **Opt-In NIM Hybrid Studio & Security Gate** 🏆 | `src/providers/nvidia_nim.py` + `GET /api/providers` + `POST /api/vlm-critique` + `pre_publish_audit.py` (`0.00 U`) | **`100%` offline core** (`197.60 U` preserved) + opt-in `120B AI Critique (NIM)` with `F26` fallback, path-traversal `400` guard, static-host safety & automated NVIDIA API key blocker | [E32](docs/experiments/E32_optin_nvidia_nim_studio.md) |
| **E33** | **True 3D PBR v2 (`occlusionTexture` + Marigold-Normals RNM + QuadriFlow)** 🏆 | Full-Scene Winding-Invariant 3D AO + 3D Dihedral Curvature + `marigold-normals-v1-1` MPS + Inner-Cap + `QuadriFlow` (`0.00 U`) | **glTF `occlusionTexture` `0/4 → 4/4` (`14/14` parts)**, **`4/4` PBR Gate PASS**, **`-46.4%`** open boundaries sealed (`99.2K→53.2K`), **`4/4` NIM 120B Blind A/B wins**, honest **`F27`** (`QuadriFlow` vs `100%` Voxel Quads / `E24`) & **`F28`** (smooth-shell UV micro-speckles) | [E33](docs/experiments/E33_pbr_v2_ao_curvature_quad.md) |
| **E34** | **Best-of-3 Judge, 3-Way Backbone Auto-Selector & 360° Repaint** 🏆 | `best_of_n_judge.py` (`Z-Image` N=3 + `Hunyuan3D`/`TripoSG`/`TRELLIS`) + `mv_repaint_360.py` CIELAB-Anchored (`0.00 U`) | **3-Way Backbone Judge `3/3 (100%)` Oracle Match** (`Vespa→TRELLIS`, `PCB/Robot→TripoSG`), Best-of-3 2D up to **`+0.0554`** lift, **360° Repaint `3/3` Gate PASS**, Front preserved (`MAE 0.42–0.75/255`), **`2/3` NIM 120B Rear/Side wins** | [E34](docs/experiments/E34_best_of_n_and_360_repaint.md) |
| **E35** | **Colab Pro `Hi3DGen` & Official `PartCrafter-1024` (`F22` Ablation)** 🏆 | MIT `Stable-X/trellis-normal-v0-1` + `StableNormal_turbo` + MIT `wgsxm/PartCrafter` `1024`-tok/`50`-step (`1.26 U` on T4) | **`Hi3DGen` `4/4` Gate PASS** (`352K–1.22M` faces, untextured clay `Vespa 0.1631` beats textured local `0.1569`, razor-sharp PCB/Box relief); **`PartCrafter-1024` `3/3` Gate PASS** — **resolved `F22` on `Vespa`** (`4/4` watertight parts, `dom_slot=74.52%`) while candidly logging `F22` persistence on `Robot` (`96.89%`) & OOD `PCB` | [E35](docs/experiments/E35_colab_frontier_hi3dgen_and_partcrafter1024.md) |
| **E36** | **`WePM-4B-3D-Critic` Multimodal Vision LoRA + WiSE-FT (`F29`)** 🏆 | `tencent/WePocketModel1.0-4B` `rsLoRA r=16` 4-bit NF4 QLoRA + Frozen `336px` Vision Cache (`0.87 U` T4) → Local M4 MLX (`3.91 GiB`, `$0` Offline) | Zero-leakage eval (`40` renders / `7` unseen objects): **Eval Loss `-78.44%` (`1.3047→0.2813`)**, **`WiSE75` Pearson `r: -0.147→+0.725`**, **Spearman `ρ: 0.050→0.501` (`10×`)**, **MAE `2.257→1.698` (`-24.8%`)**, **`19/19 (100%)` defect recall** (`F13` `0/5→5/5`), beats pure `SFT100`, wired into `/api/vlm-critique` (`mode=local`); honest **`F29`** monochrome-hero shift | [E36](docs/experiments/E36_wepm4b_3d_visual_critic_closed_loop.md) |

---

## Visual Proof Highlights (`Local M4 16 GB` + `4.53`-Unit Colab Frontier + `0.00`-Unit NVIDIA NIM)

### 000. Pocket3D v13.5 3D Quality Frontier & Offline Visual Critic (`E33–E36`): True 3D PBR v2 (`occlusionTexture 4/4`), 3-Way Backbone Judge (`3/3`), `Hi3DGen` / `PartCrafter-1024` & `WePM-4B-3D-Critic` (`WiSE75`, `r=0.725`, `100%` Defect Recall)
![E36 WePM-4B-3D-Critic Multimodal Vision LoRA + WiSE-FT Suite](results/figures/e36_critic_ablation_suite.png)
![E35 Colab Pro Hi3DGen Normal Bridging and PartCrafter-1024 F22 Ablation](results/figures/e35_hi3dgen_partcrafter1024_cycles_agx.png)
![E33 True 3D PBR v2 Cycles AgX Master Sheet](results/figures/e33_pbr_v2_cycles_agx_master.png)
![E34 Best-of-3 Judge, 3-Way Backbone Auto-Selector and 360 Repaint](results/figures/e34_bestofn_and_360_repaint_master.png)

### 00a. Pocket3D v12 NVIDIA NIM Frontier Suite (`E30–E32`, `0.00` Colab Units): `8/8` Blind A/B Judge, Local 4B vs 30B/120B Pareto (`25,600×` Faster Thai ASR) & Opt-In Hybrid Gate
![E30-E32 Pocket3D v12 NVIDIA NIM Frontier Suite](results/figures/e30_e32_v12_nvidia_nim_suite.png)

### 00. Pocket3D v11.5 Cloud Frontier (`E28–E29`, `2.40` Units): `TRELLIS 1.2B` Hybrid PBR (`8/8` PASS), `BPT 8K` Artist Retopo (`−85%` to `−99%`) & `UniRig` Neural Skeletons (`4/4`)
![E28-E29 Pocket3D v11.5 Cloud Frontier Suite](results/figures/e28_e29_v115_cloud_frontier_suite.png)

### 0a. Pocket3D v11 Frontier Suite (`E24–E27`): 6K Baked Retopo (`−89.1%`), Hero Room Fusion (`9.2–9.3/10`), 200-Run Noise ASR + 3-Turn Voice & Exploded/SLERP Pack
![E24-E27 Pocket3D v11 Frontier Suite](results/figures/e24_e27_v11_frontier_suite.png)

### 0b. Pocket3D v10 Modular 4-Track Suite (`E19–E23`): Delight PBR, 7-Theme Room v2 (`9.0–9.2/10`), Bilingual ASR (`4.17%` CER), Auto-Rig (`6/6`) & Next-Gen 3D Pilot (`TripoSG` vs `PartCrafter`)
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

Features included in **Live Studio `v12.0`**:
- **Opt-In NVIDIA NIM 120B Render Critique (`POST /api/vlm-critique` · `E32`):** Runs 100% offline-safe by default (HTTP `503` `{offline_safe: true}` if no `NVIDIA_API_KEY` is configured; zero console errors on GitHub Pages). When `.env` provides a key, unlocks 1-click **120B AI Critique (NIM)** in Live Studio with strict `results/`/`web/assets/` path-traversal protection and automatic `F26` local-telemetry + `Nemotron-3.5-120B` rubric fallback!
- **Modular Provider Registry API (`GET /api/providers`, `GET /api/speech/providers`, `GET /api/rig/providers`):** Lists all registered `ASR` (incl. opt-in `nvidia_omni_30b`), `TTS`, `CORE3D` (incl. `trellis2_4b_external`, `bpt_8k_external`, `triposg_mps_local`, `partcrafter_mps_local`), `RIG` (incl. `unirig_external`), and `SCENE` (incl. `pocket3d_hero_room_fusion`) providers plus `nvidia_nim` capability status (never returning any key characters) and 1-env-var teammate hot-swap keys (`POCKET3D_{ASR,TTS,MESH3D,RIG,SCENE}_PROVIDER`).
- **v11 Frontier Asset & Scene APIs (`POST /api/retopologize`, `/api/explode-view`, `/api/hero-room-fusion`, `/api/voice-dialogue` · `E24–E27`):** 1-click **6K Game-Ready Cycles Normal-Baked Retopology (`-89.1%`, 0 defects)**, **Interactive Exploded-View PBR Assembly GLB (`explode_assemble`)**, **Track A → Track B Hero Asset-in-Room Fusion (`floor_bay`/`desk_top`/`rug_center`)**, and **Stateful Multi-Turn Voice-Edit Dialogue (`Create→Recolor→Rig`)** directly from the studio!
- **Offline Bilingual Voice-to-3D & TTS (`POST /api/voice-to-3d`, `POST /api/tts-reply` · `E21/E21b`):** Browser mic recorder (`MediaRecorder`) transcribes offline via `openthaiv21_mlx` (`4.17%` CER w/ `E21b`) or `poopey_asr` (`~30–46 ms` CPU) into an **editable Human-in-the-Loop transcript box (`F21`)** before routing to CAD, Core 3D, Room v2, or Recolor, with optional Thai/EN spoken TTS confirmation.
- **Smart Auto Mode + Optional `E19` Neural Delight PBR (`POST /api/generate`):** Toggle `delight_mode: off | auto | neural` (`Marigold-IID FP16` + `E16` `F19` dielectric clamping) alongside `v9.8` Smart `2mini↔1.1B` Auto-Router, `SAM 2.1` Multi-Mesh, `True glTF 2.0 PBR`, `0.27s` Direct Voxel, and `<0.57s` CIELAB Recolor.
- **Track B Isometric Room v2 (`POST /api/generate-room` · `E20`):** Theme selector (`Library`, `Classroom`, `Garage`, `Bedroom`, `Cafe`, `Studio`) backed by `60` CC0 assets, `Orient-Anything` 4-view canonical yaw, `SigLIP` semantic reranker, and 0-collision world-AABB clamping.
- **1-Click Zero-CUDA Auto-Rig & Animate (`POST /api/auto-rig` · `E22`):** Rig multi-mesh props (`local_prop_articulator`) or A-Pose humanoids (`local_humanoid_autorig`, 21 bones + `gait-motion` IK) directly into animated `.glb` + `.fbx` and preview clips live in Three.js!

---

## Repository Structure
- `src/contracts/` — Zero-dependency dataclasses, JSON Schemas & `ProviderRegistry` (`speech.py`, `mesh3d.py`, `rigging.py`, `scene.py`, `registry.py`)
- `src/providers/` — `E30–E32` Opt-In NVIDIA Build NIM Client, 120B VL Judge, 30B Architect & `nvidia_omni_30b` ASR Adapter (`nvidia_nim.py` · pure stdlib, 100% offline-safe)
- `src/speech/` — `E21/E21b/E26/E21d` Offline Bilingual ASR, TTS, Thai 3D Post-Correction, 5-Condition Noise Bench, Live-Mic Field Bench CLI & Stateful Voice-Edit Dialogue (`asr_providers.py`, `tts_engine.py`, `thai_3d_postprocessor.py`, `robustness_bench.py`, `field_mic_bench.py`, `voice_dialogue_session.py`, `voice_to_3d_bridge.py`, `audio_utils.py`)
- `src/mesh_3d/` — `text_to_3d_pipeline.py` (`Pocket3DCoreProvider`), `cloud_trellis2_provider.py` (`E28` `trellis2_4b_external`), `cloud_rig_retopo_providers.py` (`E29` `bpt_8k_external` + `unirig_external`), `nextgen_backbones.py` (`E23/E24` `TripoSG` v11 PBR / `PartCrafter` / `Hi3DGen`), `retopology_engine.py` (`E24`), `exploded_view_reel.py` & `animation_blender_pack.py` (`E27`), `delight_pbr.py` (`E19`), `auto_rig_prop.py` & `auto_rig_humanoid.py` & `gait_motion_bridge.py` (`E22`), `run_mesh_engine.py`, `silhouette_texture.py`, `sam2_lifting.py`, `part_segmenter.py`, `pbr_materials.py`, `mesh_color_editor.py`, `rig_ready_prep.py`
- `src/scene_3d/` — `E20/E25` 7-Theme Room v2, Hero Asset-in-Room Fusion & Godot 4/Blender Project Exporter (`hero_room_fusion.py`, `engine_project_exporter.py`, `open_scene_composer.py`, `room_modules.py`, `cc0_catalog.py`, `orient_canonical.py`, `semantic_reranker.py`, `spatial_verifier.py`, `objaverse_retriever.py`)
- `src/studio/` — `live_backend.py`, `live_generate_job.py`, `multimodal_e2e_cli.py`, `hybrid_router.py`, `multipart_architect.py`, `retrieve_edit.py`, `color_audit.py`
- `src/eval/` — `pre_publish_audit.py` (6-surface privacy/secret/sync gate), `vlm_blind_judge.py` (`E30`), `benchmark_e31_pareto.py` (`E31`), `asset_quality_gate.py` (zero-CUDA binary glTF 2.0 QA CLI) & `render_demo_reel.py` (18s Cycles AgX 4-chapter demo reel)
- `src/voxel_3d/`, `src/local_vlm/`, `src/cad_3d/`, `src/rag_3d/`, `src/verifier/` — Torch-free Voxel, WePM MLX client, Lossless BF16 LoRA, 3D RAG & `sand3d` verifier
- `web/` — Zero-framework Live Multimodal 3D Studio (`serve.py`, `index.html`, `js/live_studio.js`, `js/viewer3d.js`, `js/i18n.js`, `js/app.js`, `data/showcase_data.json`)
- `docs/` — Interactive Bilingual Deck (`docs/presentation/POCKET3D_V11_DECK.html`), Full Experiment Reports (`E01–E32`), `REFERENCES_AND_CREDITS.md`, `FINAL_REPORT.md`
