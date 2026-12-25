# E28 — Colab Pro Cloud Frontier 3D Benchmark (`TRELLIS.2-4B` Probe & `TRELLIS-image-large` 1.2B SLAT) vs Local M4 Pocket3D

> **Date:** December 26, 2026 | **Track:** Track A (Core 3D Engine & Modular Contracts, Pocket3D v11.5)
> **Cloud Compute Ledger:** Colab Pro `Tesla T4 High-RAM` (`14.56 GB VRAM`, `51.0 GB RAM`, `SM 7.5`, `1.32 Units/hr`) — **Start: `200.00` Units → End: `199.03` Units → Total Spent: `0.97` Compute Units** (`Active assignments: 0` verified!)
> **Status:** **PASS (`8/8` Raw Cloud `.glb`s PASS `asset_quality_gate.py --grounding-tol 0.02`, `3/3` Cloud-Geometry + Local-PBR Hybrids PASS strict `--require-pbr --grounding-tol 0.02`, `Trellis2ExternalProvider` Contract Verified, Real Blender Cycles AgX Audited)**

---

## 1. Objective & Honest Hardware Pivot (`F24`)

`E28` evaluates cloud-tier MIT-licensed frontier 3D generation on Google Colab Pro against our 100% local Apple Silicon M4 16 GB Pocket3D v10/v11 baselines across **8 matched reference images** (`vespa`, `pcb`, `robot`, `tuktuk`, `fan`, `box`, `iron`, `cactus`), and proves zero-code modular integration via `Trellis2ExternalProvider` (`trellis2_4b_external`) on `CORE3D_REGISTRY`.

### Honest Colab Pro Capacity & `TRELLIS.2-4B` Pre-Flight Audit (`F24` — `0.00` Units Wasted)
Before renting GPUs, we inspected `microsoft/TRELLIS.2-4B` upstream `setup.sh` / `pipeline.json` and probed live Google Colab Pro (`subTier=1`, `asia-southeast1`) accelerator availability:

| Accelerator / Dependency Probe | Empirical Observation | Engineering Decision |
|---|---|---|
| **`A100 --high-mem` / `A100` / `L4` / `G4`** | All 4 returned **`HTTP 503 Service Unavailable`** during allocation (`asia-southeast1`) | Stopped after clean probe (`0.00` Units wasted) |
| **`H100`** | Rejected by backend (`subTier=1` Colab Pro entitlement) | Documented honestly |
| **`T4 --high-mem`** (`14.56 GB VRAM`, `51.0 GB RAM`, `SM 7.5`) | Allocated in **`~3 seconds`** (`1.32 Units/hr`) | Used for clean 8-object batch (`0.97` Units total) |
| **`microsoft/TRELLIS.2-4B` (`F24`)** | Requires **`>=24 GB VRAM` + `SM >= 8.0`** (BF16 weights + `FlexGEMM`/`CuMesh`/`o-voxel`) AND eager-loads **two gated HF repos** in `pipeline.json` (`briaai/RMBG-2.0` + `facebook/dinov3-vitl16-pretrain-lvd1689m`, HTTP 401 without token; ungated mirror `camenduru/dinov3-vitl16-pretrain-lvd1689m` verified for future A100 runs in [run_e28_colab_a100.py](../../results/e28_colab_trellis2/run_e28_colab_a100.py)) | Cleanly pivoted per budget/fallback rules to **100% MIT, 100% ungated `microsoft/TRELLIS-image-large` (CVPR 2025, 1.2B SLAT 3D Gaussians + Mesh)** running natively in FP16 on `T4` |
| **Colab Runtime `Python 3.13.18` + `PyTorch 2.14.1+cu130` (`CUDA 13.0`)** | `spconv`/`cumm` has no `cp313` binary wheel (triggers broken ninja JIT); `xformers 0.0.36` requires companion wheel `mslk`; `open3d` lacks `cp313` wheel | Built SM 7.5 `nvdiffrast` (`79.9s`) + `diff-gaussian-rasterization` (`71.2s`), installed `mslk` (`cu130`), and wrote a **bit-exact pure-PyTorch CUDA `SubMConv3d` shim** inside [run_e28_colab_t4_trellis.py](../../results/e28_colab_trellis2/run_e28_colab_t4_trellis.py) — ran all 8 objects at `1.49–1.90 it/s` (`10.08–11.14 GB` peak VRAM)! |

---

## 2. Visual Proof (Real Blender `5.2.5 LTS` Cycles `AgX - Medium High Contrast`, 32 Samples)

> **Strict Rendering Protocol:** All head-to-head renders below use real **Blender Cycles (`CYCLES`, `AgX - Medium High Contrast`, OpenImageDenoise)** — NEVER `BLENDER_WORKBENCH`. Full metrics: [e28_metrics.json](../../results/e28_colab_trellis2/e28_metrics.json).

### 2.1 Hero Suite (Set 1: `Vespa`, `PCB`, `Robot`, `Tuk-Tuk`) — Local M4 vs Colab `TRELLIS-image-large` (Front & Rear 360°)
![E28 Hero 4 Cycles AgX](../../results/e28_colab_trellis2/e28_hero4_cycles_agx.png)

### 2.2 Open-Surface & Props Suite (Set 2: `Fan`, `Box`, `Iron`, `Cactus`)
![E28 Extended 4 Cycles AgX](../../results/e28_colab_trellis2/e28_ext4_cycles_agx.png)

### 2.3 Cloud-Geometry + Local-PBR Hybrid Proof (`Vespa`, `PCB`, `Box`)
![E28 Hybrid Cloud Geometry + Local M4 PBR](../../results/e28_colab_trellis2/e28_hybrid_cloud_geom_local_pbr_cycles_agx.png)

- Full 8-object combined master sheet: [e28_colab_trellis_vs_local_m4_cycles_agx_master.png](../../results/e28_colab_trellis2/e28_colab_trellis_vs_local_m4_cycles_agx_master.png)

---

## 3. Quantitative Benchmark Results (8/8 Cloud + 3/3 Hybrid PBR)

### 3.1 Colab `T4` `microsoft/TRELLIS-image-large` (1.2B MIT, `2048px` UV, `simplify=0.92`)

| Asset | Faces | Vertices | Size (MB) | Diffusion (`gen`) | 100-View Bake (`post`) | Total Time | Peak VRAM | Grounding (`min_y_m`) | QA Gate | Honest Visual Verdict vs Local M4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Vespa Scooter** | `30,736` | `24,106` | `5.52` | `16.83s` | `61.19s` | `78.02s` | `10.14 GB` | `+0.0000m` | **PASS** | **Strong Cloud Win (360°):** true rear taillight, yellow plate, hollow front fork, zero back-smearing |
| **Electronics PCB** | `26,526` | `20,197` | `5.24` | `17.33s` | `64.53s` | `81.86s` | `10.23 GB` | `+0.0000m` | **PASS** | **Strong Cloud Win:** sharp 3D capacitors, DIP header, gold-rimmed holes, crisp traces |
| **Chibi Robot Hero** | `28,306` | `22,887` | `5.14` | `21.93s` | `63.02s` | `84.95s` | `11.02 GB` | `+0.0000m` | **PASS** | **Local M4 Win (Honest Negative):** TRELLIS hallucinated dark charcoal visor & blue Gaussian floaters around helmet/ankles |
| **Thai Tuk-Tuk** | `38,086` | `26,760` | `4.85` | `17.68s` | `60.36s` | `78.04s` | `10.10 GB` | `+0.0000m` | **PASS** | **Mixed:** dramatically cleaner 3D canopy pillars & cabin than Local M4, but `E13` input mask rescued ground shadow → flat black floor plate |
| **Standing Fan** | `43,797` | `41,147` | `6.86` | `20.39s` | `83.58s` | `103.97s` | `10.33 GB` | `+0.0000m` | **PASS** | **Cloud Win on 360° Back/Motor:** real rear motor hub & articulated neck vs Local M4 flat disc; front wire grill still partially fused at `64³` SLAT |
| **Wooden Box** | `28,876` | `17,779` | `4.49` | `29.16s` | `73.20s` | `102.36s` | `11.14 GB` | `+0.0000m` | **PASS** | **Strong Cloud Win:** crisp 3D metal side handles, front clasp, rear hinges, continuous 4-side wood grain |
| **Steam Iron** | `16,084` | `12,071` | `3.97` | `17.84s` | `60.63s` | `78.48s` | `10.08 GB` | `+0.0000m` | **PASS** | **Cloud Win:** sculpted handle hole & dial/nozzle buttons; mild rear heel shadow darkening |
| **Cactus Pot** | `19,222` | `14,207` | `4.02` | `17.51s` | `57.75s` | `75.26s` | `10.08 GB` | `+0.0000m` | **PASS** | **Cloud Win:** clean 3D ribs, pink blossom, soil pebbles; minor wispy Gaussian speckles outside terracotta rim |

**Summary Scoreboard:** **`6/8`** clear Cloud TRELLIS wins on 360° multi-view geometry (`Vespa`, `PCB`, `Box`, `Iron`, `Fan`, `Cactus`), **`1/8`** mixed (`Tuk-Tuk` superior 3D body + input shadow-mask plate), **`1/8`** Local M4 win (`Robot` cleaner stylized glossy white visor & zero floaters). Total cloud batch runtime: **`725.8s` (`12m 06s`)** for all 8 assets (`~75–104s/asset`, **`~0.12` Colab Units/asset**).

### 3.2 Hybrid Cloud-Geometry + Local M4 Multi-Mesh PBR Composability Proof
Because `TRELLIS-image-large` outputs single-mesh matte UV `.glb`s (`PBR=N`, `1` image), we chained our local M4 `E16` SAM 2.1 Multi-Mesh + `E17/E19` Neural Delighted PBR pipeline (`upgrade_glb_to_multimesh_pbr`) onto the 3 strongest Cloud geometry winners (**`0.00` extra Colab Units**):

| Hybrid Asset | Source Cloud GLB | Local M4 Multi-Mesh PBR Parts | Calibrated PBR Classes | Embedded PBR Imgs | `min_y_m` | Runtime | QA Gate (`--require-pbr`) |
|---|---|---:|---|---:|---:|---:|---|
| **Vespa Hybrid** | `vespa_trellis_slat_2k.glb` | **`4`** | `glossy_lacquer` (`m=0.10,r=0.24`), `chrome_metal` (`m=0.88,r=0.18`), `satin_leather_wood` (`r=0.60`), `matte_dark_rubber_fabric` (`r=0.86`) | `12` | `+0.0000m` | `270.96s` | **PASS** |
| **PCB Hybrid** | `pcb_trellis_slat_2k.glb` | **`4`** | `pcb_satin_mask` (`m=0.12,r=0.40`), `satin_black_polymer` (`m=0.02,r=0.48`) | `12` | `+0.0000m` | `84.35s` | **PASS** |
| **Box Hybrid** | `box_trellis_slat_2k.glb` | **`2`** | `matte_organic` (`m=0.00,r=0.84`) separating box body & 3D handles/hardware | `6` | `+0.0000m` | `77.98s` | **PASS** |

---

## 4. Modular Contract Registration (`CORE3D_REGISTRY`)

We implemented and registered **`Trellis2ExternalProvider`** (`trellis2_4b_external`, priority `6`, non-default) in [cloud_trellis2_provider.py](../../src/mesh_3d/cloud_trellis2_provider.py):
- Pure Python stdlib at top level (zero eager `torch`/`bpy`/`trimesh` imports; passes `/tmp python -I` on Python 3.11 & 3.13).
- Dynamically reports `is_available() == True` when Colab outputs exist in `results/e28_colab_trellis2/outputs/` (or `POCKET3D_TRELLIS2_DIR` / `POCKET3D_TRELLIS2_ENDPOINT`), reads sidecar metadata (`backbone_id`), audits binary glTF geometry/PBR maps, and emits a validated `Mesh3DArtifact` (`validate() == []`).
- Ready to seamlessly serve future `TRELLIS.2-4B` A100 `1024_cascade` O-Voxel `.glb`s drop-in with zero downstream code changes whenever Colab A100 capacity is available (pre-built script ready at [run_e28_colab_a100.py](../../results/e28_colab_trellis2/run_e28_colab_a100.py)).

---

## 5. Artifact Index & Verification Receipts

- **Modular Provider:** [cloud_trellis2_provider.py](../../src/mesh_3d/cloud_trellis2_provider.py)
- **Colab Runners & Local Scripts:** [run_e28_colab_t4_trellis.py](../../results/e28_colab_trellis2/run_e28_colab_t4_trellis.py), [run_e28_colab_a100.py](../../results/e28_colab_trellis2/run_e28_colab_a100.py), [finalize_e28_local.py](../../results/e28_colab_trellis2/finalize_e28_local.py), [render_e28_cycles.py](../../results/e28_colab_trellis2/render_e28_cycles.py), [render_e28_hybrid.py](../../results/e28_colab_trellis2/render_e28_hybrid.py)
- **Structured Metrics:** [e28_metrics.json](../../results/e28_colab_trellis2/e28_metrics.json), [e28_cloud_metrics.json](../../results/e28_colab_trellis2/outputs/e28_cloud_metrics.json)
- **Raw Cloud `.glb`s (`8/8` PASS):** `results/e28_colab_trellis2/outputs/{vespa,pcb,robot,tuktuk,fan,box,iron,cactus}_trellis_slat_2k.glb`
- **Hybrid Cloud+Local PBR `.glb`s (`3/3` strict `--require-pbr` PASS):** `results/e28_colab_trellis2/outputs_pbr/{vespa,pcb,box}_trellis_multimesh_pbr.glb`
- **Verification Summary:** `8/8` raw Cloud + `3/3` Hybrid PBR PASS `asset_quality_gate.py --grounding-tol 0.02` | `colab sessions` = `0` active (`199.03` Units left, `0.97` Units spent) | `/tmp python -I` clean on py3.11 & py3.13 | `pre_publish_audit.py` EXIT=0 | `~/.cache/huggingface <= 64K`.
