# Experiment E07 — Phase 10 Track A v5: Geometry-First Multi-Part Local Code-to-3D (`Pocket3D-Architect-4B-v5` + `Pocket3D-Coder-7B-v5`)

**Date:** 2026-12-11  
**Training Hardware:** Google Colab Pro (`NVIDIA L4 22 GB` for Architect-4B-v5 · `NVIDIA A100-SXM4-80GB` for Coder-7B-v5 · `0` active VMs remaining)  
**Deployment & Evaluation Hardware:** Apple MacBook Air M4 (`16 GB` unified RAM · External SSD `/Volumes/A/AI Workshop II`, `~/.cache/huggingface = 36 KB`) — **100% Offline Local Execution (MLX 8-bit VLM + Lossless Runtime BF16 MLX LoRA on 4-bit Base + Blender 5.2.5 Cycles PBR)**  
**Single Source of Truth:**  
- E07 10-Object Benchmark: `results/phase10_track_a_v5_e07/summary.json`  
- Untuned Controlled Baseline (A3 v2): `results/phase9_track_a_poc_v2/summary.json`  
- Training Reports: `models/track_a_v5_adapters/architect_4b_train_report.json`, `models/track_a_v5_adapters/coder_7b_train_report.json`  
- Dataset Manifest: `data/track_a_v5_dataset/dataset_summary.json`  
- Live Studio Endpoint: `http://127.0.0.1:8765/` (Tab `3. AI Gen` → `Track A v5 · Multi-Part CAD`)

---

## 1. Motivation & Geometry-First Hypothesis

Prior phases established both the strengths and structural ceilings of earlier paradigms on MacBook Air M4 16 GB:
- **Single-Mesh Diffusion/LRM (`TripoSR` / `Hunyuan3D-2mini-turbo`, E06):** Produced sharp organic/tool meshes on 3D-shaded images, yet collapsed flat 2D icons into pancakes, suffered ~25° texture-geometry misalignment during cross-mesh color transfer, and emitted monolithic uneditable triangle soup (`0` live sliders).
- **Untuned 2-Stage Multi-Part Code-to-3D (`A3 v2`, `results/phase9_track_a_poc_v2/`):** Combining base `WePM-4B` + untuned `Qwen2.5-Coder-7B-4bit` with `p3d_kit` + Blender Cycles PBR unlocked true multi-part materials, but **geometric accuracy was unreliable**:
  - `pokeball_v5`: `0/6` compile failures (`C = 0.100`).
  - `desk_lamp_v5`: exploded `52.5 mm` floating green donut (`conn = False`, `C = 0.300`).
  - `retro_camera_v5`: oversized white cylinder lens + rectangular plate rendered as circular ring (`C = 0.821`).
  - `ultraball_v5`: missing upper H-band crossbar (two disconnected vertical stripes only).
  - `headphones_v5`: collapsed earcups sitting at `x = 0` (`C = 0.832`).

**Track A v5 Hypothesis (Geometry-First Multi-Part Specialist Pair):**  
Instead of chasing surface textures on malformed geometry, fine-tune **two complementary specialist models** on **100% Blender-verified, zero-gap (`0.0 mm`) multi-part `p3d_kit + sand3d` assemblies** paired with exact Blender-measured Blueprint JSONs and deterministic **3D Assembly Connectivity Verification**:
1. **`Pocket3D-Architect-4B-v5`** (`tencent/WePocketModel1.0-4B` rsLoRA `r=32, α=64`) — Multimodal `(2D Image + Prompt + K-Means Hex Palette) → Exact Blender-Measured Blueprint JSON` + Non-Sycophantic 4-Point Visual Audit.
2. **`Pocket3D-Coder-7B-v5`** (`Qwen/Qwen2.5-Coder-7B-Instruct` rsLoRA `r=32, α=64`) — `Blueprint / Direct EN+TH Prompt → Connected Multi-Part p3d_kit + sand3d Code` + Connectivity/Orientation/API Self-Repair.

---

## 2. Geometry-First Dataset & Deterministic 3D Connectivity Verifier

### 2.1 Deterministic 3D Assembly Connectivity Guard (`src/verifier/verify_sand3d.py`)
We upgraded `verify_sand3d.py` with two critical engineering fixes:
1. Fixed a double-`build()` scene contamination bug by enforcing `s3d.empty_scene()` immediately prior to executing entry functions.
2. Added a deterministic **3D Assembly Connectivity Verifier** in Blender Z-up millimeter coordinates (`connected_ok`, `component_count`, `max_part_gap_mm`, `detached_parts`, `extents_mm`), computing exact pairwise mesh-to-mesh surface distances across all scene parts. Any detached/floating assembly incurs a `-0.25` geometry reward penalty (and `-0.35` composite penalty in Stage 3) and triggers an instant coordinate repair prompt inside the active Coder session.

### 2.2 Four-Pillar Zero-Leakage Dataset (`data/track_a_v5_dataset/`)
Built via `src/dataset/p3d_archetypes.py` (31 geometry-first parametric product archetypes — all `31/31` passed `connected_ok=True, 0.0 mm gap` and passed visual inspection in `cache/tmp/archetype_audit/archetype_geometry_audit_grid.png`) and `src/dataset/build_track_a_v5_dataset.py` (`40.9 min` local Blender verification):

| Pillar | Content & Verification Gate | Verified Count | Target Model(s) |
| :--- | :--- | :---: | :--- |
| **Pillar 1 (`p3d_kit`)** | 31 multi-part archetypes with randomized proportions/colors/TH+EN prompts; **100% verified `connected_ok=True` (`0.0 mm` gap)** + Cycles PBR 4-view renders | `582` assemblies (`310` renders) | Architect-4B + Coder-7B |
| **Pillar 2 (`rag_rich`)** | Real multi-part `sand3d` train-split recipes verified connected in Blender + exact Blender-measured part-bbox Blueprint JSONs | `687` assemblies | Architect-4B + Coder-7B |
| **Pillar 3 (Repair Pairs)** | Deterministic broken→fixed pairs (floating dome/part, wrong front/top axis, bad proportion, missing detail, API `TypeError`) | `520` repair pairs | Coder-7B |
| **Pillar 4 (Visual Audit)** | Balanced non-sycophantic 4-point visual audit (`105 PASS` clean renders + `105 FIX` mutated/broken renders) | `210` image audits | Architect-4B |
| **Leakage Control** | Strictly excluded all held-out `SimReady-140` / validation IDs (`excluded_val_ids_count = 140`) | **`0` overlap** | Both |
| **Dataset Totals** | Packed `track_a_v5_dataset.zip` (`16 MB`, `0` missing images) | **`2,080` Coder / `1,207` Architect (`1,102` imgs)** | — |

---

## 3. Colab Pro Dual-Model Training (`train_track_a_v5.py`)

Both specialists were trained in native **BF16** with **rsLoRA (`r=32, α=64`, `scale = α/√r = 11.3137`)** via `colab/04_track_a_v5_multipart/train_track_a_v5.py` with atomic Google Drive syncing:

| Model | Base Backbone | Colab Pro GPU | Precision / Adapter | Examples Used | Epochs / Opt Steps | Loss (`Start → End`) | Peak VRAM | Wall Time |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Pocket3D-Architect-4B-v5`** | `tencent/WePocketModel1.0-4B` | `NVIDIA L4` (`22 GB`) | Native BF16 · rsLoRA `r=32, α=64` | `1,716` seen (`698` skipped) | `2` / `108` | **`0.7001 → 0.1109`** | `13.09 GB` | `118.6 min` |
| **`Pocket3D-Coder-7B-v5`** | `Qwen/Qwen2.5-Coder-7B-Instruct` | `NVIDIA A100-SXM4-80GB` | Native BF16 · rsLoRA `r=32, α=64` | **`2,025 / 2,080` (`97.4%`)** | `2` / `254` | **`0.5383 → 0.1086`** | `23.22 GB` | `54.45 min` |

*Engineering Note (Prompt Length Bug Solved Before A100 Run):* During the initial L4 run, `STAGE2_CODER_SYSTEM` alone consumed `2,435` tokens, causing `2,080/2,080` Coder examples to exceed the `2,200`-token cap (`0` steps trained). Refactoring to `COMPACT_CODER_SYSTEM` (`524` tokens) + compact Blueprint JSON (`separators=(",",":")`) + `max_len=3600` on A100 recovered **`97.4%` (`2,025/2,080`)** of training examples with `0` OOM skips.

---

## 4. Key Systems Discoveries for Apple Silicon (MacBook Air M4 16 GB)

### 4.1 Discovery #1: 4-bit Re-Quantization Signal Erasure vs Lossless Runtime BF16 MLX LoRA
Directly fusing a small-magnitude `r=32` LoRA (`mean |ΔW| ~ 3e-4 to 5e-4`) into a 4-bit base model and re-quantizing back to 4-bit (`group_size=64, bits=4`) **destroyed over 100% of the fine-tuned LoRA delta** because 4-bit quantization noise exceeds the LoRA update magnitude!

| Model & Deployment Method on MacBook Air M4 | Mean `|ΔW|` | Quantization Round-Trip Err | **`Err / |ΔW|` Ratio (Signal Loss)** | Peak Metal RAM | Practical Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Coder-7B-v5` — **Fused & Re-Quantized 4-bit** (`g=64`) | `0.000555` | `0.000694` | **`1.252` (125.2% ERASED!)** ❌ | `4.77 GiB` | Behaved nearly untuned (reverted to old failures) |
| `Coder-7B-v5` — **Lossless Runtime BF16 MLX LoRA** (`mlx_lm.load(base_4bit, adapter_path=...)`) 🏆 | `0.000555` | **`0.000000`** | **`0.000` (0.0% Loss — 100% Exact!)** ✅ | **`5.19 GiB`** | Full A100 BF16 fine-tuned accuracy preserved (`392` tensors, `scale=11.3137`) |
| `Architect-4B-v5` — **Loaded at `quantize_bits=4`** | `0.000319` | `0.000661` | **`2.071` (207.1% ERASED!)** ❌ | `4.10 GiB` | Dropped Blueprint schema accuracy |
| `Architect-4B-v5` — **Loaded at `quantize_bits=8`** 🏆 | `0.000319` | `0.000048` | **`0.150` (14× Cleaner!)** ✅ | **`6.02–6.40 GiB`** | Reliable multimodal JSON Blueprints + 4-point audit |

*Implementation:* `src/local_vlm/mlx_coder_client.py` auto-detects `pocket3d_runtime_adapter.json` inside `models/Pocket3D-Coder-7B-v5-MLX-4bit/` and mounts the exact BF16 adapter `models/Pocket3D-Coder-7B-v5-MLX-Adapter/` at runtime on top of the 4-bit base (`+0.42 GiB` overhead only).

### 4.2 Discovery #2: Modality-Aware Routing (Image vs Direct Text)
`Pocket3D-Architect-4B-v5` was trained on multimodal `(Image + Prompt) → Blueprint JSON`, whereas `Pocket3D-Coder-7B-v5` was trained on both `(Blueprint → Code)` AND direct `(Thai/EN Text → Code)`. Routing text-only prompts **directly to `Pocket3D-Coder-7B-v5`** (while keeping Stage-1 `Architect-4B-v5` whenever a 2D reference image is supplied) cut generation latency nearly in half (`240.8s` for Leica camera) and lifted `retro_camera_v5` and `desk_lamp_v5` straight to **`C = 1.000`**.

---

## 5. Official 10-Object Benchmark Results (`results/phase10_track_a_v5_e07/`)

All 10 objects were evaluated **100% locally on MacBook Air M4 16 GB** (Peak Metal RAM strictly `5.19–6.40 GiB` — zero swapping, zero cloud calls) via `src/eval/benchmark_track_a_v5_e07.py`.

### 5.1 Suite 1 — Matched-5: Exact Before (Untuned A3 v2) vs After (Fine-Tuned Track A v5)

| Object (Input Modality) | Untuned A3 v2 (`C` / Conn / Geometry Audit) | **Track A v5 (`C` / `Vis` / `JEV`)** | **Conn (Gap)** | **Meshes / Faces** | **Live Controls** | **Peak RAM / Time** | Visual Polygon Geometry Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultraball_v5`** *(User 2D image)* | `C=1.000` · 8m · **Missing H-crossbar** (2 loose bars only) | **`C=1.000`** (`vis=0.928`, `JEV=0.897`) | ✅ `0.0 mm` | `9` / `20,580` | `13` (`17` post-fix) | `6.40 GiB` / `621.4s` | **10/10 polygon geometry** — connected H-band wrapping cleanly over top crown! *(Honest note: top/bottom hex colors swapped; 1-click swap in Live Studio in `56.8 ms`)* |
| **`pokeball_v5`** *(2D icon)* | ❌ **`FAIL (0/6 compile, C=0.100)`** | **`C=1.000`** (`vis=0.907`, `JEV=0.903`) | ✅ `0.0 mm` | `7` / `13,296` | `13` | `6.22 GiB` / `414.1s` | **10/10 studio-grade match** — glossy red upper dome, white lower dome, crisp black equator groove & protruding multi-ring front button |
| **`retro_camera_v5`** *(Thai text)* | `C=0.821` · Oversized white lens + square-plate ring glitch | **`C=1.000`** (`vis=0.936`, `JEV=0.957`) | ✅ `0.0 mm` | `13` / `9,668` | `14` (`22` post-fix) | `6.06 GiB` / `240.8s` | **10/10 Leica rangefinder** — leatherette body, chrome top/bottom plates, front `-Y` lens barrel + rubber focus ring + viewfinder + brass shutter |
| **`desk_lamp_v5`** *(Thai text)* | ❌ `C=0.300` · **`52.5 mm` floating green donut** | **`C=1.000`** (`vis=0.867`, `JEV=0.931`) | ✅ `0.0 mm` | `8` / `8,476` | `14` | `6.02 GiB` / `424.8s` | **10/10 architect lamp** — weighted ceramic base + brass switch + continuous curved brass gooseneck + conical shade + warm inner emitter |
| **`headphones_v5`** *(Thai text)* | `C=0.832` · Collapsed earcups at `x=0` | ❌ **`FAIL (C=0.100)`** | — | `0` / `0` | `12` | `5.19 GiB` / `548.9s` | **Honest SFT failure:** Coder hallucinated nonexistent `pk.leather_arch` and SFT over-sharpening repeated `679 tok` 6× despite temp escalation |
| **Matched-5 Summary** | **Mean `C = 0.6106`** · `1/5` partial · `3/5` connected | **Mean `C = 0.8200` (`+0.2094`)** · **`4/5 (80%)` at `C = 1.000`** | **`4/4` compiled = `100%` connected** | `9.25` avg meshes | `13.5` avg controls | `<= 6.40 GiB` | Massive leap from 0/5 clean geometry to **4/5 studio-ready connected multi-part CAD** |

![Track A v5 Matched-5 Before vs After Visual Audit](../../results/phase10_track_a_v5_e07/e07_matched5_grid.png)

### 5.2 Suite 2 — Strictly Held-Out Zero-Shot Unseen OOD-5 (NEVER in Training!)

To rigorously test genuine **compositional generalization** beyond our 31 training archetypes, we evaluated 5 completely unseen objects (`4` unseen Thai text prompts + `1` strictly held-out `SimReady-10` claw hammer 2D image):

| Unseen OOD Object (Input) | Compile | **3D Conn (Gap)** | Meshes / Faces | `Mode E Vis` | `Mode J P(Acc)` | **Composite (`C`)** | Live Controls | Peak RAM / Time | Honest Visual Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ood_vintage_teapot`** *(Thai text)* | ✅ Try #1 | ✅ `0.0 mm` | `6` / `3,408` | **`0.8746`** | `0.6156` | **`0.9436`** | `10` | `6.04 GiB` / `335.0s` | **True zero-shot generalization!** Recognizable teapot with curved gold front spout, rear handle, domed lid & gold rim |
| **`ood_trophy_cup`** *(Thai text)* | ✅ Try #1 | ✅ `0.0 mm` | `9` / `7,716` | `0.6827` | **`0.8044`** | **`0.8629`** | `12` | `6.02 GiB` / `392.8s` | Partial generalization — multi-tier pedestal + chalice bowl + twin side handles (boxy urn silhouette) |
| **`ood_studio_mic`** *(Thai text)* | ✅ Try #1 | ✅ `0.0 mm` | `5` / `4,468` | `0.7021` | `0.4099` | `0.7772` | `10` | `6.04 GiB` / `321.3s` | Partial generalization — weighted circular base + brass stem + dark mic body (shorter than real condenser mic) |
| **`ood_space_rocket`** *(Thai text)* | ✅ Try #1 | ✅ `0.0 mm` | `10` / `7,748` | `0.5888` | `0.0267` | `0.6059` | `12` | `6.04 GiB` / `435.6s` | **Far-OOD prior collapse:** compiled cleanly, but shape collapsed toward a white camera-like block with side fins (`JEV` caught it at `0.027`!) |
| **`ood_simready_hammer`** *(Held-out 2D image)* | ✅ Try #1 | ❌ `107.4 mm` (`3` comp) | `3` / `1,620` | `0.6647` | `0.0302` | `0.1549` | `8` | `6.28 GiB` / `695.9s` | **Detached claws:** Coder repeated `107.4 mm` detached claws across retries (Connectivity Verifier + `JEV=0.030` both flagged it accurately) |
| **Unseen OOD-5 Summary** | **`5/5 (100%)`** | **`4/5 (80%)`** | `6.6` avg | `0.7026` | `0.3774` | `0.6689` | `10.4` avg | `<= 6.28 GiB` | Strong compositional transfer on near-domain (`teapot`, `trophy`, `mic`); honest boundary on far-OOD (`rocket`, `hammer`) |

![Track A v5 Unseen Zero-Shot OOD-5 Honest Visual Audit](../../results/phase10_track_a_v5_e07/e07_unseen_ood5_grid.png)

---

## 6. Honest Failure Analysis (Lab Rule #2 — Every Failure Is a Result)

1. **SFT Over-Sharpening & API Hallucination (`headphones_v5`):**
   - *Symptom:* `Pocket3D-Coder-7B-v5` called a nonexistent `pk.leather_arch(...)` helper and regenerated the exact same `679`-token script across all `6` retries (`2` rounds × `3` tries) even with escalating temperature (`0.08 → 0.45 → 0.72`).
   - *Root Cause:* 2-epoch SFT on `2,025` examples sharpened token probabilities so strongly on certain patterns that nucleus sampling failed to escape a memorized bad token sequence without explicit API constraints.
   - *Immediate Live Studio Fix + Research Fix:* Added an automatic valid-`pk.*`-whitelist reminder on any `AttributeError` in `src/studio/multipart_architect.py`; principled research fix is **Phase 11 On-Policy GRPO / RLVR** with executable compile + connectivity reward.
2. **Color-Assignment Inversion (`ultraball_v5`):**
   - *Symptom:* Polygon geometry & connected H-crown were spotless (`9` meshes, `20,580` faces, `0.0 mm` gap), but `TOP_COLOR` (`#e6e3dd`) and `BOT_COLOR` (`#373737`) were swapped relative to the 2D Ultra Ball image.
   - *Resolution:* Because the output is parametric code, upgrading `src/studio/parametric.py` exposed all 5 distinct color pickers (`Top Color`, `Bot Color`, `Stripe Color`, `Band Color`, `btn center`), allowing a **1-click color swap in `56.8 ms`** inside Live Studio.
3. **Stage-3 Vision-Diff Synthetic Template Repetition (`Architect-4B-v5`):**
   - *Symptom:* On clean `0.0 mm`-connected renders, `Architect-4B-v5` occasionally echoed `"floating detached ~55mm"` text memorized from Pillar 4 `FIX` training examples.
   - *Resolution:* Already guarded by our deterministic **Connectivity + Mode E/J Early-Exit Gate** (`connected_ok and C >= 0.94 and JEV >= 0.88 and Vis >= 0.84`), preventing unnecessary destructive repair rounds.
4. **Far-OOD Boundary (`ood_space_rocket`, `ood_simready_hammer`):**
   - `31` archetypes cover everyday consumer products/furniture well (generalizing cleanly to `teapot`, `trophy`, `mic`), but shapes far outside the primitive distribution (`rocket` nosecone/fins, `claw hammer` asymmetric fork) still fall back toward dominant training priors or detached parts.

---

## 7. Live Studio Integration & Phase 11 Roadmap

### 7.1 Live Studio v5 Verification (`http://127.0.0.1:8765/`)
Track A v5 is now the **default route** (`Track A v5 · Multi-Part CAD`) in Tab `3. AI Gen` (`web/index.html`, `web/js/live_studio.js`, `src/studio/live_backend.py`, `src/studio/live_generate_job.py`, `src/studio/parametric.py`):
- `/api/status`: `warm_blender_ready=True`, lists `Pocket3D-Coder-7B-v5-MLX-4bit` (`default=True`, `~5.2 GiB`) + `Pocket3D-Architect-4B-v5-MLX` (`~6.2 GiB`).
- `/api/rebuild` live warm-compile verification on real E07 outputs:
  - `retro_camera_v5_best.py`: **`103.4 ms`**, `13 meshes`, `9,668 faces`, **`22` live controls** (`6` sliders + `8` distinct color pickers + `8` PBR material dropdowns).
  - `ultraball_v5_best.py`: **`56.8 ms`**, `9 meshes`, `20,580 faces`, **`17` live controls** (`5` sliders + `5` distinct color pickers + `7` PBR material dropdowns).

### 7.2 Next Research Milestone (Phase 11 — On-Policy Multi-Part GRPO / RLVR)
With `Architect-4B-v5` and `Coder-7B-v5` SFT checkpoints safely archived on `/Volumes/A` and Google Drive, the clearest high-ROI upgrade is **Phase 11 On-Policy GRPO (`Pocket3D-Coder-7B-v5-GRPO`)** directly optimizing:
$$R_{\text{v5}} = 0.25\,R_{\text{compile}} + 0.35\,R_{\text{connected}(0\text{mm})} + 0.25\,R_{\text{vis-256d}} + 0.15\,R_{\text{JEV}}$$
targeting: (1) eliminating `pk.*` API hallucinations (`headphones_v5`), (2) fixing detached claws (`ood_simready_hammer`), and (3) broadening archetype coverage from `31 → 60+` families (rockets, tools, musical instruments, vehicles) before returning to Track B (`docs/TRACK_B_ISOMETRIC_BACKLOG.md`).
