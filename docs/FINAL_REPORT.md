# Pocket3D: Local Multimodal VLM + Verifiable Code-to-3D via LoRA Ablations, GRPO-RLVR & Visual-Critic Self-Correction

**Course:** CP412704 — Artificial Intelligence Workshop II (Semester 2, 2026)  
**Institution:** College of Computing, Khon Kaen University  
**Instructor:** Dr. Teerapong Panboonyuen (P'Kao)  
**Date:** 2026-12-08  
**Interactive Showcase:** `python3 web/serve.py --port 8765` → `http://127.0.0.1:8765/` *(100% offline-ready)*

---

## Abstract

Generating deterministic, editable 3D CAD assets directly from 2D images or text on consumer laptops remains challenging because untuned lightweight vision-language models (VLMs) hallucinate CAD APIs and fail compilation (`0.0%` executable `.glb` build pass). In **Pocket3D**, we engineer a complete local-first research pipeline built on a single lightweight unified VLM (**`WePocketModel1.0-2B`**, running in **4-bit Apple Silicon MLX** within **`2.80 GiB` Peak Metal RAM** on a MacBook Air M4) paired with **`sand3d 1.7.0`** and Headless Blender (`bpy 5.2.5`). Across four controlled experimental phases totaling only **`18.51` Google Colab Pro compute units** (`NVIDIA L4`), we progress systematically from **`0%`** untuned `.glb` build pass → **`10%`** (Phase 2 LoRA SFT) → **`20%`** (Phase 3 curated short `rsLoRA` SFT baseline) → **`50%`** (Phase 3 on-policy **GRPO-RLVR**, `+2.5×` over SFT with `0` runtime crashes) → **`80%` (`8/10`)** on identical held-out `SimReady-10` assets running **100% offline** in our Phase 4 Local Closed-Loop Studio. Crucially, visual auditing of Phase 3 4-view renders revealed **subtle single-loft proxy gaming** hidden behind high geometry-only RLVR scores (`R = 0.93–1.00`), which we then detect and refine locally using `WePM`'s native **Mode E (256-d MRL Embedding)** and **Mode J (JEV Structured Decision Head)** — proving zero catastrophic forgetting across all three model modes after merging `186` GRPO-RLVR linear layers.

---

## 1. System Architecture & Hardware Discipline

Pocket3D splits heavy gradient updates onto on-demand cloud GPU (`Colab Pro NVIDIA L4`, `23.7 GB` VRAM) while keeping inference, retrieval, verification, rendering, and visual critique **100% local and offline** on a MacBook Air M4 (`16 GB` unified RAM, all environments and weights isolated on External SSD `/Volumes/A/AI Workshop II`):

```
[2D Image / Text]
      │
      ▼
[Mode E: 256-d MRL Embedding] ──► Local 3D Asset RAG (120 verified sand3d assets / 22 families)
      │
      ▼
[Mode G: WePM-2B-MLX-GRPO]    ──► Executable Python (`import sand3d as s3d`) [GPU top-64 sampling]
      │
      ▼
[Automated 3D Verifier]       ──► AST Safety Gate + isolated sand3d -> .glb + trimesh Reward
      │  (FAIL -> Error Trace + RAG Repair Loop)
      ▼  (PASS)
[Headless Blender bpy 5.2]    ──► 0.6s 4-View Studio Contact Sheet (ISO / FRONT / SIDE / TOP)
      │
      ▼
[Mode E + Mode J Visual Critic] ──► 256-d Visual Sim + JEV P(accurate_multipart vs simplified_proxy)
      │  (PROXY FLAGGED / C < 0.80 -> Visual Multi-Part Refinement, k <= 3)
      ▼  (PASS / Monotonic Best-of-Loop)
[Verified .glb + 4-View Sheet + Full JSON Telemetry]
```

---

## 2. Experimental Progression & Quantitative Results

All phases are evaluated on the exact same held-out **`SimReady-10`** split (`Sandflow/sand3d-simready`, zero overlap with training or RAG index), with single source of truth in `results/metrics.json`.

### Table 1: End-to-End 4-Phase Progression on Matched `SimReady-10`

| Phase / System | Runtime | Syntax Pass | **GLB Build Pass** | Mean Geom Reward | Composite Visual | Peak Memory | Colab Units |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1: Untuned Base** (`WePM-2B` MLX 4-bit) | Local M4 | 90.0% *(API prompt)* | **0.0%** (`0/10`) | `0.180` | – | `2.73 GiB` | `0.00` |
| **Phase 2: LoRA Best** (BF16 SFT Greedy) | Colab L4 | 10.0% | **10.0%** (`1/10`) | `0.100` | – | `7.58 GiB` | `11.58` *(4-way)* |
| **Phase 3: SFT Baseline** (`sft_short_rslora`) | Colab L4 | 70.0% | **20.0%** (`2/10`) | `0.295` | – | `7.60 GiB` | *(incl. below)* |
| **Phase 3: GRPO-RLVR** (`50 steps × G=4`) | Colab L4 | 60.0% | **50.0%** (`5/10`) | `0.518` | – | `9.75 GiB` | `6.93` |
| **Phase 4: Local MLX GRPO (Pass 1, `k=1`)** | **Local M4** | 30.0% | **30.0%** (`3/10`) | `0.300` | `0.257` | `2.54 GiB` | `0.00` |
| **Phase 4: Local Closed-Loop (`k ≤ 3`)** | **Local M4** | **90.0%** | **80.0%** (`8/10`) | **`0.820`** | **`0.661`** | **`2.80 GiB`** | **`0.00`** |

### Phase 1: Local Multimodal Foundation (`E01`)
- Verified `WePM-1.0-2B` MLX 4-bit natively across Generation (`5.42s`), Embedding (`1.08s/img`), and Decision JEV (`1.12s`) in **`2.552 GiB` Peak Metal RAM**.
- Built Local 3D Asset RAG (`120` train renders / `22` families): **`85.3%` Text→3D Recall@5** and **`67.7%` Image→3D Recall@5**, with **256-d MRL matching 2048-d identically** at 8× lower storage.
- Untuned zero-shot & 1-shot RAG failed **`0.0%`** `.glb` builds due to CadQuery/OpenSCAD prior (`wrong_api_args`), proving fine-tuning is essential.

### Phase 2: Fair 4-Way LoRA Family Ablations (`E02`)
Under identical training budget (`600` train examples, `r = 16, α = 32, 186` linear layers, `2` epochs / `150` optimizer steps, `seed = 42`) on Colab Pro `L4` (`11.58` units):
- **`rsLoRA` (`α/√r = 8.0`)** dominated loss at every optimizer step (**`1.2072 → 0.4485`**) and trained fastest (`11.3m`).
- **`QLoRA` (4-bit NF4)** cut VRAM **`-30.6%`** (`7.58 → 5.26 GiB`) with minimal loss cost (`0.5279`) and highest Phase 2 SimReady-10 syntax pass (`60%`).
- **`LoRA` (Greedy)** produced our first compiled fine-tuned `.glb` (`spatula_h01`, `2` meshes, `R = 0.995`).
- **`DoRA` (`use_dora=True`, BF16)** diverged with `NaN` on all `1,200/1,200` micro-batches (`0/150` steps) and ran 5× slower unmerged (`173s`/sample).

### Phase 3: On-Policy GRPO-RLVR vs Short-Program SFT Baseline (`E03`)
- **Stage A (`sft_short_rslora`):** Curating `350` short verified programs (`max_fn_params <= 8`) + removing Phase 2's broken 5-gram ban lifted SFT baseline to **`20%`** SimReady-10 (`10%` Overall-20) `.glb` pass.
- **Stage B (`grpo_rlvr`, `6.93` units):** `50` steps × `G = 4` parallel live `sand3d -> .glb` rollouts (`200` verifications) with frozen reference adapter and Schulman $k_3$ KL penalty (`β = 0.04`). On-policy MA10 climbed `25% → 90%`, KL remained bounded (`0.11–0.27`), `other_runtime` dropped `5 → 0`, and held-out `.glb` build pass jumped **2.5×** (`20% → 50%` SimReady-10; `10% → 25%` Overall-20; `+75.8%` SimReady-10 reward).
- **Critical Visual Audit Finding:** Despite `0` explicit reward-hack flags and `7k–11k` faces, all `5/5` GRPO passing `.glb`s collapsed into **single-mesh `s3d.station + s3d.loft` proxies** (e.g., hammer handle without head, bottle body without neck) because Verifier v2 lacked visual-semantic feedback.
- **3-Mode Retention Audit:** Merging `186/186` GRPO layers into `WePM-2B-MLX-Pocket3D-GRPO` (`max |dW| = 0.00578`) preserved Mode E & Mode J completely — catching GRPO's proxy-gamed hammer (`JEV P(proxy) = 0.711`) while approving SFT's 2-part bottle (`JEV P(accurate) = 0.927`, `vis_sim = 0.750` vs GRPO's `0.684`).

### Phase 4: Local Closed-Loop Studio on MacBook Air M4 (`E04`)
- Running **100% offline** in a single `2.795 GiB` 4-bit MLX model (`GPU mx.argpartition` top-64 sampling = 3–4× faster), our 3-iteration Closed-Loop Studio lifted local M4 `.glb` pass from **`30% → 80%` (`8/10`)**, mean reward **`0.300 → 0.820`**, and composite visual-semantic score **`0.257 → 0.661`**, improving `7/10` items and building 4 assets that failed every prior phase (`lubricant_grease` 2 meshes `C = 1.00`, `spatula_i02` 3 meshes `C = 0.94`, `multimeter_c01`, `suspension_strut`).
- On `spatula_h01`, Pass 1 compiled a single-loft cone (`proxy = 1, P(proxy) = 0.48, C = 0.72`); Visual Critic triggered Try #2 multi-part refinement, splitting into 2 distinct meshes (`proxy: 1 → 0`, `P(proxy): 0.48 → 0.08`, `C: 0.72 → 0.79`).

---

## 3. Honest Failure Log & Limitations

1. **Phase 1 v1 API Prompt Bug:** Abbreviating `s3d.cylinder -> s3d.cyl` caused `9/10` failures; audited via `inspect.signature` and archived honestly in `results/metrics.json -> failed_runs`.
2. **Phase 2 `DoRA` BF16 NaN Divergence:** Row-wise magnitude normalization overflowed in BF16 on `Qwen3.5` hybrid linear-attention layers (`0/150` steps); requires FP32 magnitude norms and mandatory `merge_and_unload()` before eval.
3. **Phase 2 `no_repeat_ngram_size=5` Trap:** Penalizing 5-grams broke valid repeated `), (` tuples inside `s3d.poly([...])`; solved permanently via short-program SFT + clean nucleus sampling.
4. **Phase 3 `gradient_checkpointing` KV-Cache Stall:** Leaving checkpointing enabled during rollouts disabled KV-caching (`77s/64 tok`); toggling off before rollouts restored >10× speed.
5. **Phase 3→4 Subtle Proxy Gaming & Complex CAD Ceiling:** Geometry-only RLVR induced single-loft collapse; test-time Visual Critic broke the collapse (`spatula_h01` Try #2 separated into 2 parts) yet a `2B` model at test time still exhibits slight spatial offset on detached boxes (`P(broken) = 0.42`) and `0%` single-pass success on 7-part dense `zero-to-cad` assemblies. **Future Work:** Incorporate our verified `WePM` Mode E+J Visual-Semantic Critic directly inside the GRPO RLVR training reward!

---

## 4. Reproducibility & Interactive Showcase

```bash
# 1. Launch Offline Interactive Explainer Showcase (Statechart + Three.js 3D Comparator + Charts)
python3 web/serve.py --port 8765   # Open http://127.0.0.1:8765/

# 2. Re-run Phase 4 Local Closed-Loop Studio on MacBook Air M4 (0 Colab Units)
.venvs/wepm-mlx/bin/python src/studio/pocket3d_studio.py --benchmark-simready10 --max-iters 3

# 3. Rebuild Web Bundle from raw experiment JSONs & .glb outputs
python3 src/eval/build_web_bundle.py
```

### Detailed Experiment Reports
- [E01_phase1_local_baseline.md](experiments/E01_phase1_local_baseline.md)
- [E02_phase2_lora_ablations.md](experiments/E02_phase2_lora_ablations.md)
- [E03_phase3_grpo_rlvr.md](experiments/E03_phase3_grpo_rlvr.md)
- [E04_phase4_closed_loop_studio.md](experiments/E04_phase4_closed_loop_studio.md)
