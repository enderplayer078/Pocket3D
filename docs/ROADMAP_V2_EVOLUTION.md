# Pocket3D — Living Evolution Roadmap & Research Decision Journal (`v1 → v11.5 Cloud Frontier Complete → v12 Horizon`)

**Course:** `CP412704 — Artificial Intelligence Workshop II` (College of Computing, Khon Kaen University, Academic Year 2026s2)  
**Journal Started:** `2026-12-08` (Week 02) · **Last Updated:** `2026-12-26` (**Pocket3D v11.5 `E01–E29` & `F01–F24` Complete!**)  
**Colab Pro Compute Ledger:** **`197.60 / 200.00` current balance remaining (`Active assignments: 0` · `0.00` Units on `E12–E27` · only `2.40` Units spent on `E28–E29`!)**  
**Cross-References:** [FINAL_REPORT.md](./FINAL_REPORT.md) · [POCKET3D_V11_DECK.html](./presentation/POCKET3D_V11_DECK.html) · [TEAM_OVERVIEW.md](./TEAM_OVERVIEW.md) · [V10_DEEP_RESEARCH_REPORT.md](./research/V10_DEEP_RESEARCH_REPORT.md) · [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md) · [REFERENCES_AND_CREDITS.md](./REFERENCES_AND_CREDITS.md)

---

## 1. Completed Milestone Journal (`v1 → v11.5`, `2026-12-07` to `2026-12-26`)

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
| **v11 (`E24–E27` + v11.1)** | **Pocket3D v11 Frontier Upgrade + v11.1 Local Polish (`0.00` Colab Units!)** | **`E24–E27`:** `6K` High→Low Cycles Retopo (`-89.09%`, `0` defects, `F23` `TreeMeshGPT`), `TripoSG` v11 PBR, `E25` Hero-in-Room Cycles AgX Fusion (`9.2–9.3/10`), `E26` `200`-run Acoustic Robustness + 3-Turn Thai Vespa Dialogue, `E27` `5/5` Exploded PBR Reels + `180`-frame SLERP Locomotion Pack. **v11.1 Polish:** `18.0s` Cycles AgX Demo Reel MP4 (`Kanya` Thai narration), Godot 4 `.tscn` + packed `.blend` Exporter (`2/2`), `E21d` Live-Mic Field-Bench CLI, & Zero-404 Live Browser QA + Responsive Deck (`52/52` tests PASS). | ✅ Done |
| **v11.5 (`E28–E29`)** | **Colab Pro Cloud Frontier Batch (`TRELLIS`, `BPT 8K`, `UniRig`) + Zero-Code Hot-Swap (`2.40` Units total!)** | **`E28` (`0.97` U):** Logged honest `F24` (regional A100/L4/G4 HTTP 503 + `TRELLIS.2-4B` VRAM/SM80/gated DINOv3) → pivoted cleanly to MIT **`microsoft/TRELLIS-image-large` (`1.2B`)** on `T4 High-RAM` via pure-PyTorch `SubMConv3d` shim: **`8/8` PASS** (`6/8` Cloud wins, `1` mixed, `1` Local M4 win on Robot) + **`3/3` Cloud-Geom + Local-M4 PBR hybrids PASS** `--require-pbr`. **`E29` (`1.43` U):** MIT **`BPT 8K`** (`3/4` PASS: Robot `2,422f`, Box `708f` watertight, Umbrella `656f`; honest T4 timeout on hollow Vespa) + MIT **`UniRig`** (`4/4` neural skeletons + `4/4` hybrid `--require-rig` PASS, unlocking quadruped Elephant `28j` & radial Umbrella `51j`) + **live `POCKET3D_RIG_PROVIDER=unirig_external` hot-swap PASS (`0.142s`)**! **`197.60` Units left, `0` active VMs.** | ✅ Done |

---

## 2. Strategic Decision Log (`2026-12-08 → 2026-12-25`)

1. **Decision #1 (`2026-12-13`, `E09 → E10`):** Never chase proxy metrics when blind human vision says fail — pivoted from blind 7B Text → Voxel Code (`2.2/10`) to **Hybrid Neural-Symbolic (`WePM-4B` Architect + `Z-Image-Turbo` + `Hunyuan3D` + `0.27s` Voxel)**, achieving `+7.5` points visual uplift immediately.
2. **Decision #2 (`2026-12-19`, `E11`):** Adopt **WiSE-FT weight-space interpolation (`λ = 0.25 / 0.45`)** and strict held-out checkpoint selection (matching CP412704 Week 05's Qwen4 GRPO lesson) whenever SFT/GRPO risks crushing OOD Thai priors.
3. **Decision #3 (`2026-12-21`, `E15–E18`):** Refuse to deploy slower/worse multi-view `Hunyuan3D-2mv-turbo` (`7.33 vs 8.63/10`, `F18`) on synthetic views; invest instead in data-centric SAM 2.1 multi-mesh (`E16`) + Cycles-verified PBR (`E17`) + `aligned_uv_auto` (`E18`).
4. **Decision #4 (`2026-12-25`, `E19–E22`):** Keep Pocket3D **100% zero-dependency plug-and-play** via `src/contracts/` (`CORE3D_REGISTRY`, `SCENE_REGISTRY`, `ASR_REGISTRY`, `TTS_REGISTRY`, `RIG_REGISTRY`) so teammates can hot-swap custom CP412704 models via 1 env var and future v11/v12 3D backbones drop straight in without breaking Live Studio or QA tests.
5. **Decision #5 (`2026-12-25`, `E24–E27`):** Reject untextured autoregressive retopology (`TreeMeshGPT` `F23`) on M4 in favor of **MikkTSpace High→Low Cycles `2048px` Normal/ORM Baking** (`-89.09%` faces, `0` defects, `100%` PBR preservation), and unify all 4 tracks through `hero_room_fusion.py`, `voice_dialogue_session.py`, `exploded_view_reel.py`, and `animation_blender_pack.py`.
6. **Decision #6 (`2026-12-26`, `E28–E29`):** When Colab Pro `asia-southeast1` returned HTTP 503 for A100/L4/G4 (`F24`), pivot cleanly with zero wasted Units to `T4 High-RAM` + pure-PyTorch CUDA shims (`SubMConv3d`, `torch_scatter`, `torch_cluster.fps`, `flash_attn` SDPA), proving **Cloud-Geometry (`TRELLIS` `1.2B`) + Local-M4 Multi-Mesh PBR (`E16/E19`)** and **Cloud-Skeleton (`UniRig`) + Local-M4 Skinning/PBR (`E22`)** deliver frontier quality for just **`2.40` Colab Units total**!

---

## 3. Forward Roadmap: Pocket3D v12 Horizon (`Jan–Mar 2027` · `197.60` Colab Units Remaining)

Full model specs, license red-lines, and `CORE3D_REGISTRY` drop-in recipes live in [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md).

### Completed Phase v11.0–v11.5 (`E23–E29`, Only `2.40` Colab Units Total!)
- ✅ **`E23`–`E27` + v11.1 (`0.00` Units):** Local M4 next-gen pilot (`TripoSG`/`PartCrafter`), `6K` High→Low Cycles Retopo (`F23`), Hero-in-Room Cycles AgX Fusion, `200`-run Acoustic Robustness + 3-Turn Voice Dialogue, Exploded-View PBR Reels + SLERP Locomotion Pack, `18.0s` Demo Reel MP4, Godot 4 `.tscn`/`.blend` Exporter, `E21d` Live-Mic Field-Bench CLI, & Zero-404 Live Browser QA.
- ✅ **`E28`–`E29` (`2.40` Units total: `E28 0.97 + E29 1.43`, `197.60` left, `0` active VMs):** MIT `TRELLIS-image-large` (`8/8` + `3/3` Hybrid PBR, `F24`), MIT `BPT 8K` (`3/4` artist retopo), and MIT `UniRig` (`4/4` neural skeletons + `4/4` hybrid skinned + live `POCKET3D_RIG_PROVIDER=unirig_external` hot-swap proof).

### Optional Future Cloud Sweep (`E30`, Only When A100 Capacity Returns in `asia-southeast1`, Est. `~5–8` of `197.60` Units)
- **`E30` — Native A100 `TRELLIS.2-4B` (O-Voxel Opacity PBR) + `Hunyuan3D 2.1` / `Hi3DGen`:** Run pre-wired `results/e28_colab_trellis2/run_e28_colab_a100.py` (using verified ungated `camenduru/dinov3-vitl16-pretrain-lvd1689m` + `ZhengPeng7/BiRefNet`) plus `Vespa` BPT 8K when regional A100/L4 capacity clears.
- **Live Human-Mic Classroom Field Test (`E21d` Live):** Run `src/speech/field_mic_bench.py` with live Khon Kaen student voices alongside Track 1 teammate Whisper+LoRA adapters.

### Phase v12.0 — Unified Long-Context Foundation Model & Demo Day Packaging
- **`Qwen4-35B-A3B` (Apache-2.0, 1M Native Context, `3.8B` Active MoE + `oMLX` PLE Offload):** Evaluate unifying `WePM-4B` Architect + `Qwen2.5-Coder-7B` + multi-room scene reasoning under a single 1M-context multimodal foundation model (on `48–64 GB` Apple Silicon or Colab A100, using held-out GRPO checkpointing per Week 05).
- **Presentation & Native App Packaging:** Present directly from our offline bilingual slide deck ([POCKET3D_V11_DECK.html](./presentation/POCKET3D_V11_DECK.html)) + `18.0s` `pocket3d_v11_demo_reel.mp4`, and evaluate **`meshy-dev/ThreeRT`** (`--renderer webgpu`, `9.9 MB` native macOS app) as a lightweight native wrapper for Pocket3D Live Studio.

---

## 4. Ongoing Engineering Discipline
- Every new experiment (`E30+`) MUST log structured JSON metrics, render real **Blender Cycles AgX** comparisons, update `docs/REFERENCES_AND_CREDITS.md` with primary-source licenses & BibTeX, pass `tests/` + `src/eval/pre_publish_audit.py` (`0` leaks, `0` broken links, `0` drift), and keep internal `~/.cache/huggingface` near-zero.
