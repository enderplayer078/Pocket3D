# E24 — Game-Ready Retopology (`TreeMeshGPT` Probe + High→Low Cycles Normal-Baked Retopo) & `TripoSG 1.5B` Full v11 Multi-Mesh PBR Upgrade

> **Date:** December 25, 2026 | **Track:** Track A (Core 3D Engine & Modular Contracts, Pocket3D v11)
> **Hardware:** MacBook Air M4 16 GB Unified RAM (**0.00 Colab Units**, 100% Local Apple Silicon MPS + Blender `5.2.5 LTS` Cycles CPU)
> **Status:** **PASS (`6/6` Primary `.glb` Deliverables PASS `asset_quality_gate.py --require-pbr --grounding-tol 0.02`, Real Blender Cycles AgX Verified)**

---

## 1. Objective & Engineering Motivation

Dense AI-generated 3D meshes (`55K–306K` triangles with fragmented `xatlas` UV seams) are heavy for real-time WebGL, Godot, Unity, and Unreal Engine scenes, while naive decimation shreds split UV seams into open cracks and faceted shading. Simultaneously, our `E23` pilot ([E23_nextgen_3d_backbone_pilot.md](E23_nextgen_3d_backbone_pilot.md)) proved that **`VAST-AI/TripoSG` (1.5B, MIT)** beats or rivals `Hunyuan3D` on rigid geometry (`0.9308` IoU on `PCB`, `0.8891` IoU on `Robot`), but `E23` only evaluated single-mesh UV baking without semantic multi-mesh part splits or physically calibrated PBR maps.

`E24` closes both frontier gaps 100% locally on M4 16 GB:
1. **Part A.1 — Honest `TreeMeshGPT` (CVPR 2025, MIT) Feasibility Probe:** Audit architecture, dependencies, checkpoint distribution, and live Apple Silicon MPS KV-cache decode latency without faking viability.
2. **Part A.2 — Production Zero-CUDA Game-Ready Retopology & High→Low Cycles PBR Baker ([retopology_engine.py](../../src/mesh_3d/retopology_engine.py)):** Reduce dense `55K`-face multi-mesh PBR assets (`Vespa`, `PCB`, `Robot`) to clean **`~6K`-face (`-89.09%`)** game-ready `.glb` assets with **zero mesh defects**, explicit MikkTSpace tangents, `2048px` High→Low tangent-space normal maps, metal-safe albedo (Emission pass), and packed glTF 2.0 `metallicRoughnessTexture` (`R=High→Low cavity AO`, `G=Roughness`, `B=Metallic`).
3. **Part B — `TripoSG 1.5B` Full v11 Multi-Mesh PBR Upgrade ([nextgen_backbones.py](../../src/mesh_3d/nextgen_backbones.py)):** Chain `E16` SAM 2.1 semantic multi-mesh segmentation + `E17` PBR synthesis + `E19` `Marigold-IID-Appearance` neural delighting (+ High-L White Dielectric Guard + composable `E24` `6K` retopology) onto `TripoSG 1.5B` `PCB` and `Robot`, verified head-to-head against `Hunyuan3D v10` under real **Blender Cycles AgX**.

---

## 2. Visual Proof (Real Blender Cycles `AgX - Medium High Contrast`, 32 Samples)

> **Strict Rendering Protocol:** Every render below uses real **Blender `5.2.5 LTS` Cycles (`CYCLES`, `AgX - Medium High Contrast`, OpenImageDenoise)** — NEVER `BLENDER_WORKBENCH`. Full metrics: [e24_metrics.json](../../results/e24_retopo_triposg_pbr/e24_metrics.json).

### Master Contact Sheet (Part A Retopology + Part B TripoSG v11 PBR)
![E24 Master Cycles AgX Contact Sheet](../../results/e24_retopo_triposg_pbr/e24_retopo_and_triposg_pbr_master.png)

- Part A standalone comparison sheet: [e24_retopo_cycles_agx_comparison.png](../../results/e24_retopo_triposg_pbr/e24_retopo_cycles_agx_comparison.png)
- Part B standalone comparison sheet: [e24_triposg_v11_pbr_vs_hunyuan_cycles_agx.png](../../results/e24_retopo_triposg_pbr/e24_triposg_v11_pbr_vs_hunyuan_cycles_agx.png)

---

## 3. Part A.1 — Honest `TreeMeshGPT` (CVPR 2025, MIT) Feasibility Probe on M4 16 GB

We sparse-cloned upstream `sail-sg/TreeMeshGPT` into our external SSD (`third_party/TreeMeshGPT`), audited `inference.py`, `model/treemeshgpt_inference.py`, `model/custom_transformers_inference.py`, and `model/pc_encoder.py`, probed upstream Google Drive checkpoint headers, and executed a live bounded PyTorch MPS KV-cache microbenchmark (`probe_treemeshgpt_feasibility(run_mps_microbench=True, decode_steps=30)`; saved to [treemeshgpt_probe.json](../../results/e24_retopo_triposg_pbr/treemeshgpt_probe.json)).

| Dimension | Measured Fact (`sail-sg/TreeMeshGPT`, MIT) | Impact on Pocket3D v11 (M4 16 GB) |
|---|---|---|
| **Parameters** | **`420,504,514`** (`402.92M` 24-layer Transformer decoder + `5.31M` `CloudEncoder`) | `1.682 GB` FP32 / `0.841 GB` FP16 weight footprint |
| **Upstream Checkpoint Hosting** | Google Drive (`gdown`, not Hugging Face): `7-bit` = **`5,046,434,709 B` (`4.70 GiB`)**, `9-bit` = **`5,070,041,613 B` (`4.72 GiB`)** | Full training checkpoints (`3×` raw FP32 model size) |
| **M4 MPS Peak Memory (Microbench)** | **`1.846 GiB`** CPU RSS + **`3.141 GiB`** MPS driver (`mps_autocast_fp16`) | Fits comfortably under `<10 GiB` M4 RAM ceiling |
| **M4 MPS Autoregressive Throughput** | **`32.0 tok/s`** (`0.938s` for `30` KV-cached steps; `0.345s` PC encode + `2.784s` prefill) | **Lower bound: `171.9s`** for `5,500` faces (`7-bit`) / **`343.8s`** for `11,000` faces (`9-bit`) — excluding upstream `O(N)` duplicate-face scans & `3×` top-k multinomial per step |
| **Upstream CUDA/Dep Traps** | Hardcoded `.cuda()` in `inference.py:120`, `@autocast('cuda', enabled=False)` on RoPE, `open3d==0.18.0` + `pyvista==0.44.2` required in `fns.py`/`inference.py`, `pc_encoder(pc.float())` breaks pure fp16 weights | Requires custom shims + MPS porting before inference |
| **Structural Production Blocker (`F23`)** | Regenerates **untextured** single-mesh triangles on a quantized `7-bit` (`128³`) or `9-bit` (`512³`) vertex grid | **Destroys `E16` multi-mesh part splits, UV layouts, and `E17/E19` PBR maps**; slower (`>3 min`) than Blender Cycles High→Low baking (`12–37s`) |

**Honest Verdict (`F23`):** `TreeMeshGPT` fits in M4 unified memory (`~4.99 GiB` combined RSS+MPS) and runs KV-cached MPS attention at `32.0 tok/s`, **but** is unsuited as Pocket3D's default local retopologizer because (a) autoregressive face decoding takes `>=172–344s/mesh` (vs `12.2–37.4s` for our Cycles High→Low baker), (b) upstream relies on `5.05 GB` Google Drive checkpoints + hardcoded CUDA/Open3D/PyVista calls, and (c) regenerating untextured quantized triangles throws away our multi-mesh semantic parts and PBR materials. For cloud-tier artistic quad/mesh-token research, we keep `BPT 8K` in the Colab Pro L4 template (`Team_Starter_Kit/Update2/02_colab_pro_v11_frontier/`); for 100% local production, our **Zero-CUDA High→Low Cycles Normal-Baked Retopo Engine** wins on speed, fidelity, multi-part preservation, and game-engine readiness.

---

## 4. Part A.2 — Controlled 3-Object Game-Ready Retopology & Cycles `2048px` Normal Baking

### Pipeline Architecture (`src/mesh_3d/retopology_engine.py`)
1. **World-Space Detach & Proportional Multi-Part Face Budgeting:** Detaches glTF root Empties cleanly and allocates the `~6,000`-face target across sub-meshes with a small-part floor (`max(240, 5.5% * target)`) and `gamma=0.88` weighting so small hero parts (Vespa chrome headlight `589f`, leather seat `435f`, PCB black IC array `751f`) preserve crisp silhouettes.
2. **Pre-Decimate UV-Seam Welding & Zero-Defect Topology Cleanup:** Welds split `xatlas` UV vertices (`remove_doubles dist=1e-5`) BEFORE `DECIMATE (COLLAPSE)` so collapse creates zero cracks/tears, strips wire edges, degenerate faces, and `>2`-face non-manifold T-junctions, applies smooth shading, and triangulates cleanly BEFORE baking so Blender's tangent frame matches exported glTF MikkTSpace tangents (`export_tangents=True`) 1:1.
3. **Isolated Per-Part High→Low Cycles Baking (`Blender 5.2.5 LTS`):** Hides all non-active parts during each `high_i → low_i` bake (zero cross-part ray bleed!) with adaptive per-part ray cages (`cage_extrusion = min(0.022*diag, 0.32*min_dim)`):
   - **`2048px` Tangent-Space Normal Map** (`NORMAL`, `TANGENT`, OpenGL `+Y`, `Non-Color`) transferring both `55K` geometric curvature/bevels AND `E17/E19` micro-relief.
   - **`2048px` Metal-Safe Albedo** (`EMIT` from High `Base Color` → prevents Cycles `DIFFUSE` from turning `Metallic=0.88` Vespa chrome black!).
   - **`1024px` Packed glTF 2.0 ORM (`metallicRoughnessTexture`)**: `R` = High→Low geometric cavity `AO` (`0.72 + 0.28 * AO`), `G` = exact High `Roughness` (`EMIT`), `B` = exact High `Metallic` (`EMIT`).
4. **Exact Grounding & Zero-Dep QA Gate:** Snaps combined world `min_z = 0.0000m` (`glTF min_y_m = 0.0000m`) and verifies every `.glb` via [asset_quality_gate.py](../../src/eval/asset_quality_gate.py).

### Quantitative Benchmark Results (`Dense 55K` vs `Naive Decimate ~6K` vs `E24 Normal-Baked Retopo ~6K`)

| Asset | Arm | Parts | Faces (Reduction) | Mesh Verts (`glTF` Verts) | Wire / Non-Manifold / NaN | High→Low Surface Dev (`RMS` / `P95` % diag) | PBR Maps (`BC / MR / Norm`) | Runtime | Size (MB) | QA Gate (`--require-pbr`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Vespa Scooter** | Dense Baseline (`E19`) | 5 | `54,998` (`0.0%`) | `39,937` | `0 / 0 / 0` | `0.0000%` / `0.0000%` | `5 / 5 / 5` (`15` img) | — | `7.36` | PASS |
| **Vespa Scooter** | Naive Decimate (`~6K`) | 5 | `6,001` (`-89.09%`) | `8,944` (`18,003`) | **`1,149` wire** / `0 / 0` | `0.1805%` / `0.4042%` | `5 / 5 / 5` (torn UVs) | `0.73s` | `6.55` | Visual FAIL (cracks) |
| **Vespa Scooter** | **E24 Baked Retopo (`~6K`)** | **5** | **`5,998` (`-89.09%`)** | **`3,870` (`7,075`)** | **`0 / 0 / 0`** | **`0.0721%` / `0.1963%`** | **`5 / 5 / 5` (`15` img, `2048px`)** | `37.42s` | `11.10` | **PASS (`minY=0.0m`)** |
| **Electronics PCB** | Dense Baseline (`E19`) | 3 | `54,998` (`0.0%`) | `41,732` | `0 / 0 / 0` | `0.0000%` / `0.0000%` | `3 / 3 / 3` (`9` img) | — | `11.73` | PASS |
| **Electronics PCB** | Naive Decimate (`~6K`) | 3 | `6,000` (`-89.09%`) | `9,360` | **`1,934` wire** / `0 / 0` | `0.1138%` / `0.2669%` | `3 / 3 / 3` (torn UVs) | `0.65s` | `10.89` | Visual FAIL (cracks) |
| **Electronics PCB** | **E24 Baked Retopo (`~6K`)** | **3** | **`5,999` (`-89.09%`)** | **`3,779` (`6,190`)** | **`0 / 0 / 0`** | **`0.0146%` / `0.1055%`** | **`3 / 3 / 3` (`9` img, `2048px`)** | `15.34s` | `8.72` | **PASS (`minY=0.0m`)** |
| **Chibi Robot Hero** | Dense Baseline (`v9.5`) | 1 | `54,998` (`0.0%`) | `39,153` | `0 / 0 / 0` | `0.0000%` / `0.0000%` | `1 / 0 / 0` (`1` img) | — | `2.31` | PASS (no PBR) |
| **Chibi Robot Hero** | Naive Decimate (`~6K`) | 1 | `6,000` (`-89.09%`) | `8,371` | **`1,434` wire** / `0 / 0` | `0.1355%` / `0.3000%` | `1 / 0 / 0` (shredded) | `0.50s` | `1.51` | Visual FAIL (holes) |
| **Chibi Robot Hero** | **E24 Baked Retopo (`~6K`)** | **1** | **`6,000` (`-89.09%`)** | **`2,998` (`4,484`)** | **`0 / 0 / 0`** | **`0.0260%` / `0.0501%`** | **`1 / 1 / 1` (`3` img, `2048px`)** | `12.20s` | `4.07` | **PASS (`minY=0.0m`)** |

**Key Takeaways from Cycles AgX Inspection:**
- **Why Naive Decimate Fails Spectacularly:** `xatlas` UV seams duplicate vertices along every chart edge; direct decimation treats chart seams as open borders, tearing **`1,149–1,934` stray wire edges** and black crack holes across all three meshes while inflating RMS surface error `2.5×–7.8×`!
- **Why E24 Normal-Baked Retopo Succeeds:** Pre-decimate seam welding + clean Smart-UV + `2048px` High→Low Cycles Normal/Emission/ORM baking cuts geometry by **`-89.09%` faces** (and **`-90.3%` to `-92.3%` mesh vertices**) with **`0` defects** and **`0.0146%–0.0721%` RMS surface deviation**, achieving near-identical Cycles AgX specular curves on Vespa's mint lacquer, chrome headlight (`m=0.878, r=0.180`), PCB traces, and Robot armor!
- **v1 → v2 Visual QA Fix (PCB SMD Ray Cage):** Initial v1 inspection caught a small black ray-miss speck on a tall PCB SMD connector at `cage_extrusion=0.006m`. Widening the adaptive ray cage cap (`0.022*diag`, `0.32*min_dim`) eliminated the artifact completely in v2 (`0.0146%` RMS dev, `15.34s`).

---

## 5. Part B — `TripoSG 1.5B` Upgraded to Full v11 Multi-Mesh PBR

We added `upgrade_glb_to_multimesh_pbr(...)` and wired `extra={"enable_multimesh_pbr": True, "retopologize_target_faces": ...}` directly into `TripoSGProvider.generate()` in [nextgen_backbones.py](../../src/mesh_3d/nextgen_backbones.py), chaining:
`TripoSG 1.5B SDF` → `2048px Aligned-UV` → `E16 SAM 2.1 Multi-Mesh Split` → `E17 Physically Calibrated PBR` → `E19 Marigold-IID Neural Delight (candidate_a)` → **High-L White Dielectric Guard** → `Y=0` Grounding (+ optional `E24` `6K` Retopo).

### Quantitative & Visual A/B Summary (`TripoSG v11 Multi-Mesh PBR` vs `Hunyuan3D v10`)

| Subject | `E23` IoU | `TripoSG E23` (1p UV) | `TripoSG v11` (SAM2 + E19 PBR) | Parts & Calibrated PBR Classes | Runtime | QA Gate (`--require-pbr`) | Composable `6K` Retopo |
|---|---:|---|---|---|---|---|---|
| **Electronics PCB** | **`0.9308`** | `1` mesh, `55,000f`, PBR=N (`4.32 MB`) | **`3` meshes, `55,000f`, `9` PBR imgs (`19.41 MB`)** | SAM 2.1 `calibrated_flat_deck` (`11` masks, `1` split) → 3 `pcb_satin_mask` sub-meshes (`m=0.12, r=0.40`) | `123.01s` (incl. `6K` retopo) | **PASS (`minY=0.0000m`)** | **PASS (`3p`, `5,997f`, `14.00 MB`, `minY=0.0m`)** |
| **Chibi Robot Hero** | **`0.8891`** | `1` mesh, `55,000f`, PBR=N, `minY=+0.0238m` (`3.23 MB`) | **`2` meshes, `55,000f`, `6` PBR imgs (`10.10 MB`)** | `part_0_blue_core` (`satin_pbr`, `m=0.02, r=0.56`) + `part_1_white_upper-front` (`glossy_white_enamel_guarded`, `m=0.04, r=0.24`) | `54.44s` | **PASS (`minY=0.0000m`)** | Supported end-to-end |

### Honest v1 → v2 Visual QA Catch (White Dielectric Guard) & Remaining Nuances
- **Caught in v1 Cycles AgX Inspection:** Because the Robot prompt included `"robot ... metallic silver joints"`, `part_1_white_upper-front` (`L=88.35, C=4.92`) initially triggered `chrome_metal (m=0.88, r=0.18)`, turning the Robot's white visor and chest plate into crumpled silver foil. Adding a physically grounded **High-L White Dielectric Guard** (`L >= 80.0` or `"white"` part name clamped to `glossy_white_enamel`, `m=0.04, r=0.24`) inside `upgrade_glb_to_multimesh_pbr()` restored crisp glossy white visor & chest reflectance in v2!
- **Honest Geometry Note:** On **PCB**, `TripoSG v11` delivers cleaner beveled corners, 4 distinct corner mounting holes, and a sharper black capacitor row than `Hunyuan3D v10` while matching its 3-part PBR structure and composing seamlessly with `E24` `6K` retopology (`5,997f`). On **Robot**, `TripoSG v11` upgrades the single-mesh `Hunyuan3D v10` baseline to 2 true PBR sub-meshes (blue armor + glossy white visor) and fixes `E23`'s `+0.0238m` grounding offset to `0.0000m`, though it honestly retains a tiny residual SDF foot-bridge artifact inherited from `E23` `robot_triposg_raw.glb`.

---

## 6. Artifact Index & Verification Receipts

- **Engine & Contracts Code:** [retopology_engine.py](../../src/mesh_3d/retopology_engine.py), [nextgen_backbones.py](../../src/mesh_3d/nextgen_backbones.py)
- **Benchmark & Cycles Render Scripts:** [run_e24_benchmark.py](../../results/e24_retopo_triposg_pbr/run_e24_benchmark.py), [render_e24_cycles.py](../../results/e24_retopo_triposg_pbr/render_e24_cycles.py)
- **Structured Metrics:** [e24_metrics.json](../../results/e24_retopo_triposg_pbr/e24_metrics.json), [treemeshgpt_probe.json](../../results/e24_retopo_triposg_pbr/treemeshgpt_probe.json)
- **Certified Game-Ready Low-Poly `.glb`s (`6/6` QA PASS):**
  - [vespa_retopo_baked_6k.glb](../../results/e24_retopo_triposg_pbr/retopo/vespa_retopo_baked_6k.glb) (`5p`, `5,998f`, `-89.09%`, `11.10 MB`)
  - [pcb_retopo_baked_6k.glb](../../results/e24_retopo_triposg_pbr/retopo/pcb_retopo_baked_6k.glb) (`3p`, `5,999f`, `-89.09%`, `8.72 MB`)
  - [robot_retopo_baked_6k.glb](../../results/e24_retopo_triposg_pbr/retopo/robot_retopo_baked_6k.glb) (`1p`, `6,000f`, `-89.09%`, `4.07 MB`)
  - [pcb_triposg_multimesh_pbr.glb](../../results/e24_retopo_triposg_pbr/triposg_pbr/pcb_triposg_multimesh_pbr.glb) (`3p`, `55,000f`, `19.41 MB`)
  - [pcb_triposg_multimesh_pbr_retopo_6k.glb](../../results/e24_retopo_triposg_pbr/triposg_pbr/pcb_triposg_multimesh_pbr_retopo_6k.glb) (`3p`, `5,997f`, `14.00 MB`)
  - [robot_triposg_multimesh_pbr.glb](../../results/e24_retopo_triposg_pbr/triposg_pbr/robot_triposg_multimesh_pbr.glb) (`2p`, `55,000f`, `10.10 MB`)
- **Verification Summary:** `6/6` `asset_quality_gate.py --require-pbr --grounding-tol 0.02` PASS | `/tmp python -I` clean on `.venvs/mesh3d` (py3.11) & `.venvs/sand3d-bpy` (py3.13) | `pre_publish_audit.py` EXIT=0 | `~/.cache/huggingface <= 64K` | `0.00` Colab Units.
