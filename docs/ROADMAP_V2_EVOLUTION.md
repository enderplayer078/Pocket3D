# Pocket3D — Living Evolution Roadmap & Research Decision Journal (`v1 → v10 Complete → v11/v12 Horizon`)

**Course:** `CP412704 — Artificial Intelligence Workshop II` (College of Computing, Khon Kaen University, Academic Year 2026s2)  
**Journal Started:** `2026-12-08` (Week 02) · **Last Updated:** `2026-12-25` (**Pocket3D v10 `E01–E23` Complete!**)  
**Colab Pro Compute Ledger:** **`431.35 / 591.40` Units remaining (`72.9%` preserved · `0.00` Units spent on `E12–E23`!)**  
**Cross-References:** [FINAL_REPORT.md](./FINAL_REPORT.md) · [TEAM_OVERVIEW.md](./TEAM_OVERVIEW.md) · [V10_DEEP_RESEARCH_REPORT.md](./research/V10_DEEP_RESEARCH_REPORT.md) · [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md) · [REFERENCES_AND_CREDITS.md](./REFERENCES_AND_CREDITS.md)

---

## 1. Completed Milestone Journal (`v1 → v10`, `2026-12-07` to `2026-12-25`)

Every single Season 2 roadmap goal drafted on Dec 8 (`Phase 6 → Phase 10`) was not only completed, audited honestly with real Blender Cycles AgX renders, and documented — it evolved into a full **4-subsystem plug-and-play platform (`Pocket3D v10`)**:

| Era / Version | Original Roadmap Goal (Dec 8) | What Actually Happened (Honest Decisions & Verified Proof) | Status |
| :--- | :--- | :--- | :---: |
| **v1 (`E01–E04`)** | Proof-of-Concept Local Code-to-3D (`WePM-2B`) | Progressed `0% → 80%` on `SimReady-10` (`2.80 GiB` M4); discovered `DoRA` NaN (`F02`) & single-loft proxy gaming (`F05`); OOD Pokéball exposed `2B` single-dome ceiling. | ✅ Done |
| **v2 (`E05`, Phase 6)** | Scale to `WePM-4B` + Multi-Part SFT + Visual-GRPO v2 | Hit **`100%` (`10/10`)** Local M4 Closed-Loop (`C = 0.926`, `vis = 0.857`, `4.21 GiB`); discovered Step-80 2-primitive collapse (`F06`), proving Closed-Loop SFT beats offline GRPO. | ✅ Done |
| **v2.5 (`E06`, Phase 7)** | Cross-Model & Cross-Paradigm Studio (`Code` vs `Mesh`) | Built `RAG-3877`, selected `Qwen2.5-Coder-7B` (`100%` Pass/Dim/Color), installed local `TripoSR` + `Hunyuan3D-2mini`, verified `WePM-4B` Mode J Router (`14/14`). | ✅ Done |
| **v5–v8 (`E07–E09`)** | Multi-Part CAD (`Track A v5`) + Stylized Code-to-Voxel (`PocketVoxel v7/v8`) | **Major Discoveries:** Fixed `125%` 4-bit MLX LoRA erasure (`F09` → `0.0%` loss); built `24.9 ms` SigLIP reward (`ρ: -0.009 → +0.852`); **honest blind-label audit proved `F13`** (`2.0–2.6/10` spatial ceiling for blind 7B Text → 3D Code). | ✅ Done *(Honest Pivot)* |
| **v9 / v9.5 (`E10–E11`)** | Hybrid Local 3D Studio + Zero-Glossary Thai Planning | **Breakthrough Pivot:** `WePM-4B-v9-WiSE25/45` (`E11` WiSE-FT fixed `F15` LoRA collapse → `0.876` Mean, `92%` Route, `98.1%` Recolor F1) + `Z-Image-Turbo` + `Hunyuan3D` + Multi-View UV + `0.27s` Direct Voxel + Rig-Ready `.fbx` jumped Blind QA **`1.4 → 8.94/10`**! | ✅ Done |
| **v9.6–v9.8 (`E12–E18`)** | Production 3D Polish (`0.00` Colab Units!) | Solved `F16` via `E12` Multi-Mesh (`Vespa 4.8 → 8.4/10`), solved `F17` via `E13` Thin-Part Rescue (`Umbrella 4.5 → 8.9/10`), logged honest `F18` on `2mv` (`E15`), solved monochrome fusion via **`E16` SAM 2.1 (`8.90/10`)**, added **`E17` Cycles AgX PBR (`8.93/10`, `+1.38`)**, and **`E18` Smart Auto-Router (`8/8`, `2.11×` UV cache)**. | ✅ Done |
| **v10 (`E19–E23`)** | **Full 4-Subsystem Plug-and-Play Studio + Next-Gen Backbone Pilot (`0.00` Colab Units!)** | Landed zero-dep **`src/contracts/`**, **`E19`** `Marigold-IID` delighting (`-41.9%` seat glare, `0` regressions, `F19` clamped) + `Zero123++` feasibility, **`E20`** Track B Room v2 (**7 bilingual Thai/EN themes** `18/18` routing, `Orient-Anything 4/4`, `SigLIP 15/15+5/5`, `0` col, 6 rendered rooms **`9.0–9.2/10`**), **`E21`/`E21b`** Speech + Post-Correction (`OpenThai2.1-MLX` `9.91% → 4.17%` CER, `PoopeyASR` `45.8 ms` `17.66% → 7.04%` CER, live `WePM-4B` **`90% → 100%`** Asset-Type), **`E22`** Zero-CUDA Auto-Rig (`6/6` `.glb`/`.fbx`/`.bvh`, `0.0000 m` foot ground, `asset_quality_gate.py` `13/13` PASS, `PartCrafter → Rig` zero-code bridge, `multimodal_e2e_cli.py` `3/3` traces, `Team_Starter_Kit/Update2/`), and **`E23`** `TripoSG 1.5B` (`PCB 0.9308` IoU) + `PartCrafter` (honest negative `F22` at 512 tok on M4). | ✅ Done |

---

## 2. Strategic Decision Log (`2026-12-08 → 2026-12-25`)

1. **Decision #1 (`2026-12-13`, `E09 → E10`):** Never chase proxy metrics when blind human vision says fail — pivoted from blind 7B Text → Voxel Code (`2.2/10`) to **Hybrid Neural-Symbolic (`WePM-4B` Architect + `Z-Image-Turbo` + `Hunyuan3D` + `0.27s` Voxel)**, achieving `+7.5` points visual uplift immediately.
2. **Decision #2 (`2026-12-19`, `E11`):** Adopt **WiSE-FT weight-space interpolation (`λ = 0.25 / 0.45`)** and strict held-out checkpoint selection (matching CP412704 Week 05's Qwen4 GRPO lesson) whenever SFT/GRPO risks crushing OOD Thai priors.
3. **Decision #3 (`2026-12-21`, `E15–E18`):** Refuse to deploy slower/worse multi-view `Hunyuan3D-2mv-turbo` (`7.33 vs 8.63/10`, `F18`) on synthetic views; invest instead in data-centric SAM 2.1 multi-mesh (`E16`) + Cycles-verified PBR (`E17`) + `aligned_uv_auto` (`E18`).
4. **Decision #4 (`2026-12-25`, `E19–E22`):** Keep Pocket3D **100% zero-dependency plug-and-play** via `src/contracts/` (`CORE3D_REGISTRY`, `SCENE_REGISTRY`, `ASR_REGISTRY`, `TTS_REGISTRY`, `RIG_REGISTRY`) so teammates can hot-swap custom CP412704 models via 1 env var and future v11/v12 3D backbones drop straight in without breaking Live Studio or QA tests.

---

## 3. Forward Roadmap: Pocket3D v11 → v12 Horizon (`Jan–Mar 2027` · `431.35` Colab Units Ready)

Full model specs, license red-lines, and `CORE3D_REGISTRY` drop-in recipes live in [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md).

### Phase v11.0 — Local M4 Follow-Up Pilots (`E24–E25`, `0.00` Colab Units — **`E23` Complete!**)
- ✅ **`E23` Completed (`2026-12-25`, `0` Units):** Plugged `TripoSG 1.5B` (MIT, `7.95 GB`, standout rigid `PCB` `0.9308` IoU + watertight `Robot` `0.8891` IoU) and `PartCrafter` (MIT, `3.97 GB` — honest diagnostic negative `F22` at 512 tok/part on M4 MPS, yet plugged zero-change into `E22` `local_prop_articulator`!) directly into `CORE3D_REGISTRY` under `<8 GiB` RAM ([E23](experiments/E23_nextgen_3d_backbone_pilot.md)).
- **`E24–E25` (`TreeMeshGPT` MIT, `<2 GB`):** Probe pure-PyTorch `≥2.5` autoregressive artist retopology (`≤5.5K` clean faces) on M4 CPU/MPS to reduce dense marching-cubes meshes into clean game-ready wireframe topology.
- **Human-Mic Thai Speech Eval (`E21c`):** Collect real Khon Kaen / Thai / mixed-EN microphone recordings (including room reverb & native Isan speakers) to validate `E21b` `thai_3d_postprocessor.py` out-of-domain alongside **PoopeyASR Word Boost** and Track 1 teammate Whisper+LoRA fine-tuning.

### Phase v11.5 — Surgical Colab Pro Frontier Benchmark (`E26–E28`, Budget Cap: `~11–16` of `431.35` Units)
- **`E26` — `TRELLIS.2-4B` (MIT, O-Voxel Native PBR) on A100 (`~4–6` Units):** Benchmark `512³`/`1024³` native open-surface + PBR (Base Color, Roughness, Metallic, Opacity) generation on our 8-asset suite against Pocket3D v10 (`E19`) under identical M4 Cycles AgX lighting.
- **`E27` — `Hunyuan3D 2.1` + `Hi3DGen` (`2.65 GB` MIT) + `Direct3D-S2` (`1024³` MIT) Bake-Off (`~6–8` Units):** Quantify geometry crispness vs VRAM vs license freedom (`TRELLIS.2` MIT vs `Hunyuan3D 2.1` EU/UK/KR Community License).
- **`E28` — `BPT` (`8K` Artist Retopo, MIT) + `UniRig` (SIGGRAPH'25 MIT) Cloud Plugin (`~1–2` Units):** Validate end-to-end `UniRigExternalProvider` hot-swap in `RIG_REGISTRY` on arbitrary creatures/props alongside our local M4 `E22` baseline.

### Phase v12.0 — Unified Long-Context Foundation Model & Demo Day Packaging
- **`Qwen4-35B-A3B` (Apache-2.0, 1M Native Context, `3.8B` Active MoE + `oMLX` PLE Offload):** Evaluate unifying `WePM-4B` Architect + `Qwen2.5-Coder-7B` + multi-room scene reasoning under a single 1M-context multimodal foundation model (on `48–64 GB` Apple Silicon or Colab A100, using held-out GRPO checkpointing per Week 05).
- **Presentation & Native App Packaging:** Use **`Moh4696/open-3d-skills`** (`render-reel` / `exploded-view` / `frame-capture`, MIT) and **`petergpt/cpp-3d-styles`** (MIT) for 60 fps CP412704 Final Demo showcase reels, and evaluate **`meshy-dev/ThreeRT`** (`--renderer webgpu`, `9.9 MB` native macOS app) as a lightweight native wrapper for Pocket3D Live Studio.

---

## 4. Ongoing Engineering Discipline
- Every new experiment (`E23+`) MUST log structured JSON metrics, render real **Blender Cycles AgX** comparisons, update `docs/REFERENCES_AND_CREDITS.md` with primary-source licenses & BibTeX, pass `tests/` + `src/eval/pre_publish_audit.py` (`0` leaks, `0` broken links, `0` drift), and keep internal `~/.cache/huggingface` near-zero.
