# Pocket3D v10 — Independent QA & Dual-QC Signoff Log

**Owner:** `@verifier` (Independent Verifier, Automated QA & Dual-QC Lead)  
**Hardware:** MacBook Air M4 16 GB (100% Local, External SSD `/Volumes/A/AI Workshop II/`, `0` Colab Units)  
**Automated Test Suite:** `tests/` (`unittest` / `pytest`-compatible, M4 CPU-only, `< 30s`)

```bash
HF_HOME="/Volumes/A/AI Workshop II/cache/hf" \
  "/Volumes/A/AI Workshop II/.venvs/mesh3d/bin/python" -m unittest discover -s tests -t . -v
```

---

## Release Gate Matrix (v10 + Wave 2)

| Workstream | Owner | Scope | Code / Unit QA | Artifact / Binary QA | Visual Cycles AgX / Metric QA | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (v9.8)** | `@verifier` | Pre-publish audit, `aligned_uv_auto` 8/8, `hybrid_router`, E18 UV cache, E17 PBR GLBs | PASS | PASS | Baseline verified (`E18`) | **PASS** |
| **Privacy & Storage Hygiene** | `@verifier` | `pre_publish_audit.py`, internal SSD `~/.cache/huggingface` `< 50 MiB`, 0 tracked `.ipynb`, 0 leaks | PASS | PASS (`36 KiB` HF cache) | N/A | **PASS** |
| **Modular Contracts (`src/contracts/`)** | `@track-a-3d` | `speech`, `mesh3d`, `rigging`, `scene` schemas + `ProviderRegistry` hot-swap | **PASS** (py3.11 + py3.13) | PASS (5/5 tests) | N/A | **PASS** |
| **`E19` Core 3D Engine (Delight PBR & MV)** | `@track-a-3d` | `delight_pbr.py`, `E17` 4-object A/B Cycles AgX, MV feasibility, `--delight-mode` | **PASS** (23/23 tests, imports fixed) | PASS (8/8 GLBs PBR valid) | PASS (Cycles AgX + honest MV negative) | **PASS** |
| **`E20` Track B Isometric Room v2** | `@track-b-room` | Theme shells, `orient_canonical`, `cc0_catalog`, `semantic_reranker`, tabletop solver, Cycles AgX | **PASS** (py3.11+3.13, `SCENE_REGISTRY` OK) | PASS (3/3 GLBs + Artifacts + 60 CC0 + 15/15 rerank) | PASS (Cycles AgX Before/After, `0` col, `51–63mm` wall) | **PASS** |
| **`E21` Bilingual Speech-to-3D & TTS** | `@speech-track` | `src/speech/`, `SpeechASRProvider`/`SpeechTTSProvider`, 20-utt bench, Voice->Router bridge | **PASS** (5/5 tests, py3.11+3.13) | PASS (20 WAV + 7 TTS WAV + JSON) | PASS (honest `F21` & Thonburian negative) | **PASS** |
| **`E22` Auto-Rigging & Articulation** | `@rig-track` | `auto_rig_prop.py`, `auto_rig_humanoid.py`, `gait_motion_bridge.py`, glTF `skins`/`animations`, `Team_Starter_Kit/Update2` | **PASS** (py3.11+3.13, `RIG_REGISTRY` OK) | PASS (6/6 GLBs + 6/6 FBXs + 6/6 BVHs, 0 NaN) | PASS (Cycles AgX strips + 3D bones + `0.000m` ground) | **PASS** |
| **Research & Course Alignment** | `@research` | `V10_DEEP_RESEARCH_REPORT.md`, `V11_3D_QUALITY_UPGRADE_PLAYBOOK.md`, `TEAM_OVERVIEW.md`, `REFERENCES_AND_CREDITS.md` (52 BibTeX), `labs/week04` & `labs/week05` | **PASS** (0 broken links, API verified) | PASS (52/52 BibTeX, 39 cells) | N/A | **PASS** |
| **`E23` Next-Gen 3D Backbone Pilot** *(Wave 2/3)* | `@track-a-3d` | `nextgen_backbones.py` (`PartCrafter`/`TripoSG`/`Hi3DGen`), `CORE3D_REGISTRY`, Cycles AgX comparison | **PASS** (py3.11+3.13, `CORE3D_REGISTRY` + CUDA gate) | PASS (6/6 GLBs gate + 6/6 `Mesh3DArtifact` valid) | PASS (Cycles AgX + honest `F22` negative + PCB `0.9308` IoU) | **PASS** |
| **Live Studio, Web & 6-Surface Sync** *(Wave 2/Closure)* | `@studio-web` | `live_backend.py`, `live_generate_job.py`, `web/`, `results/metrics.json`, 4-panel + E20/E23 figures, `pre_publish_audit.py` (`E23`) | **PASS** (JS/PY + live HTTP port 8768 `0` tracebacks) | PASS (6-surface `E23` sync + `5/5` web GLBs + `43/43` tests) | PASS (4-panel figure `9.5/10` + E20/E23 Cycles AgX) | **PASS** |
| **Final Report & Living Roadmap** *(Wave 2/Closure)* | `@research` | `docs/FINAL_REPORT.md`, `docs/ROADMAP_V2_EVOLUTION.md`, `docs/REFERENCES_AND_CREDITS.md` (54 BibTeX), Surfaces 1 & 2 (`HANDOVER_GUIDE`, `GEMINI`, Obsidian) | **PASS** (0 broken/file links, 54/54 BibTeX) | PASS (all `E01–E23` + `E21b` + `F01–F22` verified) | N/A | **PASS** |
| **4-Track Multimodal E2E CLI** *(Wave 2)* | `@speech-track` | `src/studio/multimodal_e2e_cli.py`, `results/v10_multimodal_e2e/` (3 E2E traces + hot-swap) | **PASS** (3 venvs `python -I` OK) | PASS (3/3 receipts + GLBs + FBXs + WAVs) | PASS (pure env hot-swap verified) | **PASS** |
| **`E21b` Thai 3D ASR Post-Correction** *(Wave 3)* | `@speech-track` | `thai_3d_postprocessor.py`, `F21` minimal-pair & Thai number ablation + anti-regression | **PASS** (pure stdlib, 3 venvs, 0 false rewrites) | PASS (`e21b_postcorrection_ablation` JSON parity) | PASS (live WePM-4B Asset-Type `90%->100%`, honest in-domain note) | **PASS** |
| **Asset Quality Gate + `PartCrafter->Rig` Bridge** *(Wave 3)* | `@rig-track` | `src/eval/asset_quality_gate.py`, `results/e22_rigging/partcrafter_bridge/` | **PASS** (pure stdlib CLI, `EXIT=0/1` gates) | PASS (13/13 gate report + 2 bridge GLBs/FBXs, 0 NaN) | PASS (0 split seams on MST bridge) | **PASS** |
| **`E20` 7-Theme Bilingual Room v2 Expansion** *(Wave 3)* | `@track-b-room` | All 7 themes Thai/EN routing + clearance + `bedroom`/`cafe`/`studio` Cycles AgX | **PASS** (18/18 Thai+EN routing, 7/7 CPU clearance) | PASS (3 new GLBs + `RoomSceneArtifact` valid, 0 col) | PASS (`bedroom`/`cafe`/`studio` Cycles AgX `9.1–9.2/10`) | **PASS** |

---

## Audit Log

### 2026-12-25 — Baseline Audit (v9.8 Pre-v10)
- **`src/eval/pre_publish_audit.py`**: **PASS** (`0.20s`, `1,327` git candidates scanned, `242` `web/` assets verified, `0` privacy leaks, `0` forbidden files, `0` oversized files, `0` web 404s, latest milestone `E18` synced across all 6 public surfaces).
- **Internal SSD Storage Hygiene**: `~/.cache/huggingface` = `36 KiB` (strictly `< 50 MiB` ceiling). `scripts/with_gpu_lock.sh` present and executable.
- **E18 UV Cache Parity**: Independently hashed `results/e18_speed_and_router/p2_cached.glb` and `p2_uncached.glb` — SHA-1/SHA-256 bit-identical (`2.11x` Pass-2 speedup confirmed in `e18_speed_benchmark.json`).
- **E17 True glTF 2.0 PBR Binary Audit**: Independently parsed `keyboard_e17v3_pbr.glb`, `pcb_e17v3_pbr.glb`, `umbrella_e17v3_pbr.glb`, and `vespa_e17v3_pbr.glb` — all 4 contain multi-mesh parts (`3`–`5` meshes) with real `baseColorTexture`, `metallicRoughnessTexture`, and `normalTexture` bindings on 100% of materials.
- **Baseline Automated Suite**: Created `tests/` (`_common.py`, `test_router_and_core.py`, `test_privacy_and_hygiene.py`, `test_contracts.py`, `test_scene_v2.py`, `test_speech_contract.py`, `test_rigging_contract.py`).

### 2026-12-25 — `src/contracts/` Independent Review (`@track-a-3d`, #8)
- **Files Reviewed**: `src/contracts/{__init__.py,_base.py,registry.py,speech.py,mesh3d.py,rigging.py,scene.py}`.
- **Findings**: Zero bugs / zero heavy dependencies. Clean `ContractBase` JSON roundtrip, unknown-key forward-compatibility into `.extra`, `strict=True` rejection, JSON Schema 2020-12 generation, semantic validation guards (parent-joint integrity, positive animation duration, `collision_free` consistency, `status=failed` error requirement), and `ProviderRegistry` resolution (`arg -> POCKET3D_<KIND>_PROVIDER -> default -> priority`, graceful unavailable fallback & protocol enforcement).
- **Cross-Venv Verification**: `.venvs/mesh3d` (py3.11), `.venvs/sand3d-bpy` (py3.13), `.venvs/wepm-mlx` (py3.13) all 100% PASS.
- **Contracts Verdict**: **PASS**.

### 2026-12-25 — Research & Course Alignment Stage 1–3 Audit (`@research`, #11/#12/#15/#16)
- **Files Audited**:
  - `docs/research/V10_DEEP_RESEARCH_REPORT.md` (`134` lines; line 134 fixed from `file:///` to relative `../REFERENCES_AND_CREDITS.md` per #14)
  - `docs/research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md` (`162` lines, `21 KB`)
  - `docs/TEAM_OVERVIEW.md` (`130` lines, `12 KB`, upgraded from Phase 7 to v9.8→v10 modular contracts)
  - `docs/REFERENCES_AND_CREDITS.md` (`52/52` unique brace-balanced BibTeX entries)
  - `labs/week04_paper_reading/WEEK04_PAPER_SUMMARY_LAYOUTVLM_AND_UNIRIG.md` & `labs/week05_qwen4/WEEK05_QWEN4_NOTES.md` (local-only coursework; verified against all `39` cells of `CP412704_Week04_Qwen4_Lab_STUDENT.ipynb`).
- **Automated Checks**: `pre_publish_audit.py` PASS (`0` leaks), `0` `file:///` or broken relative links across all 4 public docs, code snippets match exact `src/contracts/` API & env vars.
- **Git Hygiene Note for Final Commit**: `.gitignore` currently ignores `labs/**/*.ipynb` only, so local coursework `.md` files under `labs/week04_paper_reading/` and `labs/week05_qwen4/` should remain unstaged (or be added to `.gitignore`) before any public commit.
- **Research Stage 1–3 Verdict**: **PASS**.

### 2026-12-25 — `E19` Core 3D Engine Independent Dual-QC Review (`@track-a-3d`, #22 → #24)
- **Visual & Binary Verification**: Inspected real **Blender Cycles AgX** contact sheet (`results/e19_delight_pbr/e19_4obj_cycles_agx_master.png`) and `Zero123++ v1.2` sheet (`e19_mv_zero123plus_feasibility.png`). Parsed all `8/8` exported `.glb` binaries and decoded embedded `metallicRoughnessTexture` PNG channels (`keycaps m=0.000`, `canopy m=0.000`, `chrome/shaft m=0.878–0.902`). Honest negative verdict on `Zero123++` (`13.71 GiB` RAM, `240–335s/obj`) matches `mv_feasibility.json`.
- **Issues Caught & Fixed (`#23 -> #24`)**:
  1. `[BLOCKING -> FIXED]` Replaced `from src.mesh_3d...` imports in `silhouette_texture.py:293`, `pbr_materials.py:225,242`, and `delight_pbr.py:46` with sibling/package imports; verified `cd /tmp && python -I` in both `PYTHONPATH=src` and direct-script modes.
  2. `[MINOR -> FIXED]` Synced Umbrella Table 1 digits (`0.599`, `0.694`, `0.182`) with `e19_metrics.json`.
- **E19 Verdict**: **PASS**.

### 2026-12-25 — `E21` Bilingual Speech-to-3D & TTS Independent Audit (`@speech-track`, #29 → #31)
- **Code & Cross-Venv Verification**: Verified `src/speech/` imports cleanly via `/tmp python -I` across `mesh3d` (py3.11), `sand3d-bpy` (py3.13), and `speech-mlx` (py3.11), registering 7 ASR + 5 TTS providers lazily behind `contracts.speech`. Expanded `tests/test_speech_contract.py` (5 tests covering env-var hot-swap, `VoiceTo3DBridge`, Wave 2 FastAPI helpers, offline error handling).
- **Audio & Metric Integrity**: Independently verified `20/20` `bench_audio/*.wav` and `7/7` `tts_samples/*.wav` non-silent PCM WAVs (`bad=[]`), exact parity between `e21_metrics.json` and `E21_thai_en_speech_to_3d.md` (`openthaiv21_mlx` `CER 9.91%`, `poopey_asr` `45.8 ms / 86.46x RT`, `20/20` Intent, `10/10` Route/Pose/JSON, `9/10` Asset-Type with honest `F21` & Thonburian `272.58%` EN negative).
- **Hardening Applied (`#30 -> #31`)**: `@speech-track` applied our fail-fast audio decode ordering in `asr_providers.py` (`35.15 ms` corrupt-audio rejection without loading Whisper).
- **E21 Verdict**: **PASS**.

### 2026-12-25 — `E22` Auto-Rigging & Articulation Independent Dual-QC Audit (`@rig-track`, #32)
- **Independent Binary glTF 2.0 / FBX / BVH Audit**: Parsed all `6/6` rigged `.glb`s in `results/e22_rigging/` and `4/4` rigged `.glb`s in `Team_Starter_Kit/Update2/` via zero-dep `audit_rigged_glb`: 100% real `skins`, valid joints, finite `inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0` with `0` NaN & normalized sums (`max_err=0.0`), finite positive-duration `animations`, grounded `min_y_m == 0.0`. Verified `6/6` Kaydara `.fbx` binaries, `6/6` `.bvh` files, `11`-cell Colab T4 notebook, `RIG_REGISTRY` + `UniRigExternalProvider` conformance, and MIT attribution to `na-bey/gait-motion`.
- **Visual Blender Cycles AgX Inspection**: Verified `results/e22_rigging/e22_rigging_master_cycles_agx.png` (Umbrella v2 zero-gap shaft, Wooden Box `0°->62°` hinge, Vespa v3 tear-free `±28°` steer + `±7°` bank, `v95_robot_hero_th` Wave & Walk + 21-bone 3D overlay grounded at `minZ=+0.000m`, honest `cute_robot_128` voxel limitation).
- **E22 Verdict**: **PASS**.

### 2026-12-25 — `E20` Track B Isometric Room v2 Independent Dual-QC Audit (`@track-b-room`, #37)
- **Visual Blender Cycles AgX Inspection**: Verified `results/e20_room_v2/e20_before_vs_after_contact_sheet.png` (`library_v2` `9.1/10`, `classroom_v2` `9.0/10`, `garage_v2` `9.2/10`) — bespoke theme shells, zero colliding art, forward-facing 2×3 classroom desks, flat tabletop props, Orient-Anything-aligned Objaverse motorcycle, and all 5 v1→v2 visual catches honestly documented.
- **Artifact, Contract & Metric Integrity**: Parsed `3/3` scene `.glb` binaries (`503`/`285`/`153` meshes), validated `3/3` `RoomSceneArtifact` manifests (`validate() == []`, `floor_collisions=0`, `tabletop_collisions=0`, `tabletop_overhang_count=0`, `min_wall_margin_mm=51.0–63.0 mm`, `world_clearance.passed=True`), verified `60/60` CC0 assets + `LICENSE_CC0.txt`, `4/4` Orient-Anything GT yaw calibration, `15/15` + `5/5` adversarial SigLIP reranker, `pocket3d_scene_v2` in `SCENE_REGISTRY`, clean `/tmp python -I` imports across all 3 venvs, `0` broken links or privacy leaks.
- **E20 Verdict**: **PASS**.

### 2026-12-25 — Wave 2 Final Report & Living Roadmap Audit (`@research`, #41/#42)
- **Files Audited**: `docs/FINAL_REPORT.md` (`165` lines, `27.5 KB`) and `docs/ROADMAP_V2_EVOLUTION.md` (`56` lines, `8.3 KB`).
- **Automated Checks**: `pre_publish_audit.py` EXIT=0 (`0` leaks), `0` `file:///` links, `0` broken relative links across both docs, complete `E01–E22` master progression table + `F01–F21` honest failure taxonomy verified against `results/metrics.json` and `e19`–`e22_metrics.json`.
- **Final Report & Roadmap Verdict**: **PASS**.

### 2026-12-25 — Wave 2 Unified 4-Track Multimodal E2E CLI Audit (`@speech-track`, #46)
- **Files & Artifacts Audited**: `src/studio/multimodal_e2e_cli.py` + `results/v10_multimodal_e2e/` (`v10_e2e_summary.json` + 3 `e2e_receipt.json` traces).
- **Independent Binary & Contract Checks (PASS)**:
  - Verified every contract stage across all 3 traces (`asr`, `mesh3d`, `rig`, `scene`, `tts`) passes `is_valid() == True` and `missing_files() == []`.
  - Binary glTF 2.0 audit (`audit_rigged_glb`) on Trace 1 (`umbrella_rigged.glb`: `1` skin, `4` joints, `2` anims, `0` NaN, `min_y_m=0.0` + valid Kaydara `.fbx`) and Trace 3 (`vespa_rigged.glb`: `1` skin, `5` joints, `2` anims, `0` NaN, `min_y_m=0.0` + valid `.fbx`); Trace 2 (`classroom` GLB `284` meshes + `726 KB` Cycles PNG); all 3 TTS WAVs verified non-silent PCM (`22050 Hz`, `7.49–8.04s`, RMS `4690–4745`).
  - Verified `/tmp python -I` imports across `mesh3d`, `speech-mlx`, and `wepm-mlx`; `0` private/file leaks; `~/.cache/huggingface` = `36 KiB`.
  - Bonus cross-swarm catch (#44/#45): chaining across venvs caught & fixed multi-line `to_json(indent=2)` subprocess parsing in `auto_rig_prop.py` & `auto_rig_humanoid.py`.
- **Multimodal E2E CLI Verdict**: **PASS**.

### 2026-12-25 — Wave 2 Live Studio, Web Showcase & 6-Surface Sync Audit (`@studio-web`, #49)
- **Live HTTP Server & Code Checks (PASS)**:
  - `node --check` passed on every `web/js/*.js`; `py_compile` passed on `live_backend.py`, `live_generate_job.py`, `web/serve.py`, `pre_publish_audit.py`.
  - Independently booted `web/serve.py --port 8767` (cleanly terminated): HTTP `200` on `/`, `/api/status`, `/api/providers`, `/api/speech/providers`, `/api/rig/providers`, `/api/presets`, `e19_e22_v10_multimodal_suite.png`, `e22_robot_hero_rigged.glb`, `e20_library_v2.glb`; `POST /api/tts-reply` returned `87,368`-char base64 WAV; empty `POST /api/voice-to-3d` returned clean HTTP `400`; `0` Python tracebacks.
- **6-Surface Sync, Assets & Publication Figure (PASS)**:
  - `pre_publish_audit.py` EXIT=0 (`1,439` candidates, `252` web assets, latest milestone `E22` synced across `README.md`, `web/index.html`, `web/js/i18n.js`, `web/js/live_studio.js`, `web/data/showcase_data.json`, `src/studio/live_backend.py` + v10 API route integrity check; `0` leaks, `0` 404s).
  - Binary glTF audit passed on all `5/5` `web/assets/v10_public/*.glb` (incl. `e22_robot_hero_rigged.glb` & `e22_cute_robot_rigged.glb`: `21` joints, `3` anims, `0` NaN, `min_y_m=0.0`); total added web assets `~14.6 MB` (`< 15 MB` budget).
  - Visually inspected `results/figures/e19_e22_v10_multimodal_suite.png` (`9.5/10` — publication-grade 4-panel Cycles AgX + F19 + E21 Pareto + E22 motion/bone figure).
  - Full automated suite: **`38/38` PASS** (`0` skipped), `~/.cache/huggingface` = `36 KiB`.
- **Live Studio & Web Sync Verdict**: **PASS**.

### 2026-12-25 — Wave 3 `asset_quality_gate.py` & `PartCrafter -> Rig` Bridge Audit (`@rig-track`, #61)
- **Zero-CUDA Quality Gate CLI (`src/eval/asset_quality_gate.py`, PASS)**:
  - Verified pure-stdlib `python3 -I` execution: `EXIT=0` on `e22_robot_hero_rigged.glb --require-rig --require-animation --grounding-tol 0.01`, `EXIT=0` on `e19_umbrella_candB.glb --require-pbr --grounding-tol 0.01`, and strict negative rejection `EXIT=1` on `e19_umbrella_candB.glb --require-rig`.
  - Verified `results/e22_rigging/asset_quality_gate_v10_report.json` (`13/13 PASSED`, `10` rigged, `10` animated, `4` multi-map PBR).
- **`E23 PartCrafter -> E22 Rig` Zero-Code Bridge (PASS)**:
  - Binary audited both `vespa_partcrafter_4p_rigged.glb` (native MST, `0` split seams) and `vehicle_auto/vespa_partcrafter_vehicle_rigged.glb`: both `1` skin, `5` joints, `2` anims, `4/4` skinned prims, `0` NaN, `min_y_m=0.0`, valid Kaydara `.fbx` companions.
  - Note: `vespa_partcrafter_4p_rigged.glb` is `28.5 MB` (`>25 MB` due to raw `207K` PartCrafter faces) and lives in gitignored `results/e22_rigging/` (`pre_publish_audit.py` EXIT=0, `0` broken/file links, `~/.cache/huggingface` = `36 KiB`).
- **Wave 3 Rig-Track Verdict**: **PASS**.

### 2026-12-25 — Wave 3 `E23` Next-Gen 3D Backbone Pilot Dual-QC Audit (`@track-a-3d`, #66)
- **Visual Blender Cycles AgX Inspection (PASS)**:
  - Inspected `results/e23_nextgen_3d/e23_nextgen_3d_cycles_agx_master.png` (`3` objects × `5` columns): **TripoSG 1.5B + Pocket3D 2048px UV** shines on flat rigid `PCB` (`0.9308` IoU, 4 corner holes + separated capacitors) and watertight chibi `Robot` (`0.8891` IoU), with mild rear-cowl ripples on `Vespa` (`0.8433` IoU). **PartCrafter** at `512` tok/part shows honest diagnostic negative **`F22`** (`98.0%–98.7%` dominant-slot collapse + OOD flat PCB shredding) — clearly disclosed and photographed without cherry-picking.
- **Contract, Binary Gate & Cross-Venv Checks (PASS)**:
  - `asset_quality_gate.py`: `6/6 PASSED` (`vespa`, `robot`, `pcb` × `PartCrafter`/`TripoSG`).
  - All `6/6` `Mesh3DArtifact` contracts pass `is_valid() == True` and `missing_files() == []`.
  - Verified `/tmp python -I` imports across `mesh3d` (py3.11) and `sand3d-bpy` (py3.13): `partcrafter_mps_local`, `triposg_mps_local`, and CUDA-gated `hi3dgen_colab_remote` (`is_available()==False` on macOS) all registered on `CORE3D_REGISTRY` and conform to `Core3DProvider`. `0` broken/file links, `pre_publish_audit.py` EXIT=0, `~/.cache/huggingface` = `36 KiB`.
- **E23 Verdict**: **PASS**.

### 2026-12-25 — Wave 3 `E20` 7-Theme Bilingual Expansion Dual-QC Audit (`@track-b-room`, #67)
- **Visual Blender Cycles AgX Inspection (PASS)**:
  - Visually inspected `results/e20_room_v2/e20_extended_3themes_cycles_agx.png`: `bedroom_v2` (cozy bed, non-colliding framed art, flush wardrobe/bookshelf, tidy desk), `cafe_v2` (warm oak slat wall, menu board, espresso counter + 3 bar stools, bistro seating + bookshelf), `studio_v2` (acoustic slats + neon cove strips, dual desks + lounge) — all genuinely crisp (`9.1–9.2/10`) with zero collisions or backwards chairs.
- **Routing, Clearance, Artifacts & Links (PASS)**:
  - Verified two-tier `infer_room_theme()` bilingual routing (`18/18` in `seven_theme_cpu_audit.json`, incl. anti-hijack `"ร้านกาแฟอบอุ่นมีโต๊ะกลมและชั้นหนังสือ" -> cafe`), `7/7` themes `R=1.000` / `0` collisions, `3/3` extended `RoomSceneArtifact`s `validate()==[]` + `missing_files()==[]`, `3/3` new GLBs PASS `asset_quality_gate.py`, `0` broken/file links, `pre_publish_audit.py` EXIT=0, `~/.cache/huggingface` = `36 KiB`.
- **E20 Wave 3 Verdict**: **PASS**.

### 2026-12-25 — Wave 3 `E21b` Thai 3D ASR Post-Correction Dual-QC Audit (`@speech-track`, #70)
- **Code, Cross-Venv & Anti-Regression Checks (PASS)**:
  - Verified pure-stdlib `src/speech/thai_3d_postprocessor.py` via `/tmp python -I` across `mesh3d` (py3.11), `speech-mlx` (py3.11), and `wepm-mlx` (py3.13): correctly rewrites `"ออกแบบต้นไม้โอ๊กยาวหนึ่งร้อยห้าสิบเซนติเมตร" -> "ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร"` while maintaining **`0` false rewrites** across `7/7` adversarial botanical/idiom/AirPods tests (plus `12/12` logged in `e21_metrics.json`).
  - Verified exact parity between `results/e21_speech/e21_metrics.json` (`e21b_postcorrection_ablation`) and Section 6 of `docs/experiments/E21_thai_en_speech_to_3d.md` (`openthaiv21_mlx` CER `9.91% -> 4.17%`, KW `77.27% -> 95.45%`, live WePM-4B Asset-Type `90.0% -> 100.0%`; `poopey_asr` CER `17.66% -> 7.04%`, CAD dims `0/5 -> 4/5`, CAD route `2/5 -> 5/5`, plus honest in-domain caveat).
  - `0` broken/file links, `pre_publish_audit.py` EXIT=0, `~/.cache/huggingface` = `36 KiB`.
- **E21b Verdict**: **PASS**.

### 2026-12-25 — Final Grand Closure Audit (Pocket3D v10 `E01–E23` / `F01–F22`, #75/#76/#78)
1. **Full Automated Regression Suite (`tests/`):** `.venvs/mesh3d/bin/python -m unittest discover -s tests -t . -v` → **`43/43` PASS (`0` failures, `0` errors, `0` skipped) in `2.12s` M4 CPU** across `test_contracts.py`, `test_router_and_core.py`, `test_scene_v2.py`, `test_speech_contract.py`, `test_rigging_contract.py`, and `test_privacy_and_hygiene.py`.
2. **Asset Quality Gate (`src/eval/asset_quality_gate.py`):** **`5/5` PASSED** on `web/assets/v10_public/*.glb` (`e19_umbrella_candB.glb` strict `--require-pbr` `EXIT=0`, `e22_robot_hero_rigged.glb` & `e22_cute_robot_rigged.glb` strict `--require-rig --require-animation --grounding-tol 0.01` `EXIT=0`, `e20_library_v2.glb` & `e20_classroom_v2.glb` valid `503`/`285` meshes).
3. **Pre-Publish 6-Surface Hard Sync & Privacy Gate (`src/eval/pre_publish_audit.py`):** **`EXIT=0`** — `1,382` git candidates scanned, `254` `web/` assets verified, latest milestone **`E23`** synced across all 6 public surfaces (`README.md`, `web/index.html`, `web/js/i18n.js`, `web/js/live_studio.js`, `web/data/showcase_data.json`, `src/studio/live_backend.py`), `0` privacy leaks, `0` forbidden files, `0` oversized files (`>25 MB`), `0` web 404s.
4. **Live Server Verification (`web/serve.py --port 8768`, cleanly terminated):** HTTP `200` on `/`, `/api/status` (`v10.0`, `E01-E23`), `/api/providers` (all 5 registries `ASR`/`TTS`/`CORE3D`/`RIG`/`SCENE`, `CORE3D` listing `pocket3d_core`, `partcrafter_mps_local`, `triposg_mps_local`, and `hi3dgen_colab_remote` [`available: false`]), `/api/speech/providers`, `/api/rig/providers`, `/data/showcase_data.json`, and all 3 v10 figure PNGs; **`0` Python tracebacks**, **`0` running server daemons left behind**.
5. **Docs, BibTeX, Storage & 4-Point Sync Hygiene:**
   - All 7 public markdown docs: `0` `file:///` links, `0` broken relative links; `docs/REFERENCES_AND_CREDITS.md` has **`54/54` unique brace-balanced BibTeX entries**.
   - All `web/js/*.js` pass `node --check`.
   - Surfaces 1 & 2 verified updated (`HANDOVER_GUIDE.md`, `GEMINI.md`, Obsidian project note, and `2026-12.md` all contain `2026-12-25` + `E23`; private vault folders strictly untouched).
   - Internal SSD `~/.cache/huggingface` = **`36 KiB`** (`<= 64 KiB` ceiling); `0` oversized (`>25 MB`) git-visible files; `0` private/lab notebooks exposed (`labs/week04_paper_reading/` & `labs/week05_qwen4/` cleanly gitignored).

**FINAL GRAND CLOSURE VERDICT: ALL GATES GREEN — READY FOR RELEASE / COMMIT.**
