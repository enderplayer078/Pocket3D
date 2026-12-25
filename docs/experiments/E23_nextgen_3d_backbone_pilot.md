# E23: Next-Gen 3D Backbone Plug-in Pilot (`PartCrafter` & `TripoSG 1.5B` on MacBook Air M4 16 GB, `0` Colab Units)

> **Date:** 2026-12-25  
> **Hardware:** MacBook Air M4 (`16 GB` Unified RAM, Apple Silicon MPS FP16, 100% local offline execution from External SSD `/Volumes/A`)  
> **Compute Cost:** **`0.00` Colab Units** (`431.35` Units preserved, `0` active VMs)  
> **Plug-in Module:** `src/mesh_3d/nextgen_backbones.py` (registers `partcrafter_mps_local`, `triposg_mps_local`, and CUDA-gated `hi3dgen_colab_remote` on `contracts.mesh3d.CORE3D_REGISTRY`)  
> **Local Models Downloaded Strictly to External SSD (`models/`):**
> - `wgsxm/PartCrafter` (NeurIPS 2025, **MIT**, `3.97 GB`) — native compositional multi-part 3D generation
> - `VAST-AI/TripoSG` (2025, **MIT**, `7.95 GB`) — `1.5B` Rectified Flow SDF Transformer (license-clean: replaced `briaai/RMBG-1.4` with our MIT `rembg` U²-Net and skipped CC-BY-NC `diso` in favor of `skimage` Lewiner marching cubes)

---

## Executive Summary

Guided by [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](../research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md), Experiment **E23** proves that Pocket3D v10's modular `Core3DProvider` / `CORE3D_REGISTRY` contract (`src/contracts/mesh3d.py`) lets next-generation 2025–2026 3D backbones drop straight into our local Apple Silicon M4 stack with **zero edits to downstream UV baking, rigging, room composition, or Live Studio**.

Running a controlled 3-object head-to-head (`Vespa`, `Robot`, `PCB`) under **real Blender Cycles AgX** (`32` samples) surfaced **4 crucial Apple Silicon MPS engineering discoveries** and **honest, differentiated verdicts** across the 3 frontier models:

1. **Four Real MPS Porting Fixes Unlocked `PartCrafter` & `TripoSG` Under `< 8 GiB` RAM on M4 16 GB:**
   - **`diffusers >= 0.43` Compatibility:** Restored removed `diffusers.models.normalization.LayerNorm = torch.nn.LayerNorm`, injected a zero-CUDA inference-only `torch_cluster.fps` stub, and pre-imported custom repo components required by `diffusers >= 0.40` security policies.
   - **Hardcoded `device='cuda'` & Narrow-Band SDF Bug:** Upstream `expand_edge_region_fast` hardcoded `device='cuda'`, and its FP32 band filter `|2 * sigmoid(x) - 1| < 1.0` matched ~99% of volume voxels instead of the surface! Replacing it with exact sign-change + `|logit| < 2.2` surface detection reduced SDF queries by **`~25×`** (`~10s/part` at `256³` octree depth `6 → 8`).
   - **DiT CPU Offload Before VAE Decoding + Per-Step MPS Sync:** Offloading the `2.9 GB` DiT + DINOv2 off MPS prior to hierarchical SDF decoding reclaimed **`~4.7 GiB` Metal RAM** (`8.79 → 4.07 GiB`) and capped peak unified RAM to **`7.53–7.95 GiB`** across all 6 runs (zero OOM, zero swap freeze).
2. **`TripoSG 1.5B` (`VAST-AI/TripoSG`, MIT) — Strong Opt-In High-Precision Local Geometry Contender:**
   - Plugged **directly** into Pocket3D's `silhouette_texture.py` (`2048px` UV baker + Harmonic Laplacian back) with zero code changes (`3/3` `uv_ok=True`, `0` contract validation errors, `7.84–7.95 GiB` peak RAM).
   - **Standout Win — Rigid Flat Electronics (`PCB`):** Produced a ruler-flat beveled circuit board with **4 crisp recessed corner mounting holes**, **individually separated standing capacitors**, clean IC blocks, and **`0.9308` Silhouette IoU** — rivaling or exceeding `E14 Hunyuan3D-2.0-turbo (1.1B)`!
   - **Strong Organic/Character (`Robot`):** Clean watertight (`watertight=True`, `271,686` raw faces, `0.8891` IoU) chibi A-Pose silhouette with zero limb fusion.
   - **Honest Tradeoffs:** Mild SDF ringing on the Vespa's curved rear engine cowl (`0.8433` IoU) and **`298–399s` (`5.0–6.6 min`)** on M4 MPS for 30-step Rectified Flow (`~3.5–5×` slower than 5-step `Hunyuan3D-2mini-turbo`). **Action:** Register `triposg_mps_local` as an opt-in precision provider on `CORE3D_REGISTRY`; keep `aligned_uv_auto` (`Hunyuan3D`) as interactive default.
3. **`PartCrafter` (`wgsxm/PartCrafter`, NeurIPS 2025, MIT) — Honest Diagnostic Negative at M4 512-Token Budget (`F22`):**
   - Runs cleanly at **`7.53–7.91 GiB` peak RAM** (`374–549s`) and exports valid multi-mesh `.glb`s (`validate() == []`) that even plugged **zero-change** into `E22`'s `local_prop_articulator` (`5` joints, `0` seam splits, `0` NaN — verified independently in [E22_auto_rig_articulation.md](./E22_auto_rig_articulation.md)!).
   - **Honest Visual QA Failure (`F22` — Native Multi-Part Dominant-Slot & OOD Collapse):** Under M4-tractable `512` tokens/part (vs paper's `1024–2048` on A100), **`98.0%–98.7%` of faces collapsed into 1 single dominant part slot** while the remaining slots devolved into tiny floating shards (`Vespa`: `204,792` faces in slot 1 vs `8 / 1,112 / 1,512` in slots 0/2/3; `Robot`: `356,166` faces in slot 1 vs `2,562 / 4,578` with a messy visor overhang), and flat top-down **`PCB` suffered severe OOD collapse** (`18,174` shredded vertical fragments — PCB boards are absent from PartCrafter's furniture/prop Objaverse-Part training mix). **Action:** Keep `E16 SAM 2.1` lifting (`8.90/10`, `5–13s`) as Pocket3D's production multi-mesh splitter on M4; reserve `PartCrafter` `1024–2048`-token ablations for Colab Pro A100/L4 in v11.
4. **`Hi3DGen` (`Stable-X/trellis-normal-v0-1`, MIT, `2.65 GB`) — Honest CUDA Availability Gate:**
   - Verified `Hi3DGenColabStubProvider` cleanly reports `is_available() == False` on Apple Silicon macOS (requires CUDA `spconv` + `xformers`) and activates automatically when `POCKET3D_HI3DGEN_ENDPOINT` is supplied for Colab T4/L4 execution.

---

## 1. Controlled 3-Object Head-to-Head Benchmark (`M4 16 GB`, Blender Cycles AgX)

All models received the **exact same 2D reference images** and were audited under identical Blender `5.2.5 LTS` **Cycles** (`32` samples, OpenImageDenoise, `AgX - Medium High Contrast`) lighting + `src/eval/asset_quality_gate.py` (`6/6 PASSED`).

### Table 1 — Runtime, Unified Memory & Geometry Metrics (`e23_metrics.json`)

| Asset | Provider (`CORE3D_REGISTRY`) | Parts (`Valid / Req`) | Dominant Part Share | Raw Faces (`Watertight`) | UV Align IoU | Load (s) | Denoise (s) | Decode (s) | **Total (s)** | **Peak RAM** | Cycles AgX Visual QA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vespa** | `pocket3d_v10_local` *(Hunyuan+E16+E19)* | **`5 / 5`** | `70.7%` | `54,998` (`True`) | `~0.91` | `45.3s` | `~58s` | — | **`~115s`** | **`5.70 GiB`** | **Winner (`9.2/10`)** — full multi-part PBR + chrome + crisp cowl |
| **Vespa** | `partcrafter_mps_local` *(MIT, 512 tok)* | `4 / 4` | `98.7%` *(collapsed)* | `207,424` (`3/4`) | — *(clay)* | `17.1s` | `433.8s` | `83.0s` | `549.2s` | `7.53 GiB` | **Negative (`4.8/10`)** — 98.7% monolith + 3 floating micro-shards (`F22`) |
| **Vespa** | `triposg_mps_local` *(MIT, 1.5B + UV)* | `1 / 1` | `100%` | `290,460` (`False`) | `0.8433` | `23.8s` | `275.7s` | `60.5s` | `398.6s` | `7.95 GiB` | **Good (`7.8/10`)** — clean front/wheels, mild rear-cowl SDF ripples |
| **Robot** | `pocket3d_v10_local` *(Hunyuan+UV)* | `1 / 1` | `100%` | `54,998` (`True`) | `~0.92` | `45.3s` | `~55s` | — | **`~110s`** | **`5.70 GiB`** | **Co-Winner (`8.8/10`)** — clean chibi A-Pose, ready for E22 humanoid rig |
| **Robot** | `partcrafter_mps_local` *(MIT, 512 tok)* | `3 / 4` | `98.0%` *(collapsed)* | `363,306` (`2/3`) | — *(clay)* | `14.1s` | `362.3s` | `99.5s` | `494.7s` | `7.56 GiB` | **Negative (`5.5/10`)** — clean limbs but 98% fused + melted visor shelf (`F22`) |
| **Robot** | `triposg_mps_local` *(MIT, 1.5B + UV)* | `1 / 1` | `100%` | `271,686` (**`True`**) | `0.8891` | `18.7s` | `231.9s` | `77.3s` | `352.8s` | `7.84 GiB` | **Strong (`8.5/10`)** — watertight smooth clay + crisp plug-in 2048px UV |
| **PCB** | `pocket3d_v10_local` *(E14 1.1B+E16+E19)* | **`3 / 3`** | `84.3%` | `54,998` (`True`) | `~0.91` | `112.7s` | `~60s` | — | **`~195s`** | **`6.17 GiB`** | **Co-Winner (`9.1/10`)** — flat FR-4 + E16 split + E19 delighted PBR |
| **PCB** | `partcrafter_mps_local` *(MIT, 512 tok)* | `2 / 3` | `98.4%` *(OOD)* | `18,174` (`2/2`) | — *(clay)* | `23.4s` | `299.5s` | `38.5s` | `374.4s` | `7.91 GiB` | **Severe Negative (`1.5/10`)** — OOD flat board shredded into fragments (`F22`) |
| **PCB** | `triposg_mps_local` *(MIT, 1.5B + UV)* | `1 / 1` | `100%` | `306,278` (**`True`**) | **`0.9308`** | `19.0s` | `211.6s` | `34.2s` | `298.0s` | `7.91 GiB` | **Geometry Winner (`9.2/10` geom)** — ruler-flat beveled board + 4 corner holes + separated caps! |

### Visual Comparison — Real Blender Cycles AgX (`3 Objects × 5 Columns`)

![E23 Next-Gen 3D Backbones Real Blender Cycles AgX Comparison](../../results/e23_nextgen_3d/e23_nextgen_3d_cycles_agx_master.png)

Per-object 2-angle Cycles AgX sheets (Front 3/4 + Back 3/4):
- [vespa_e23_cycles_agx.png](../../results/e23_nextgen_3d/vespa_e23_cycles_agx.png)
- [robot_e23_cycles_agx.png](../../results/e23_nextgen_3d/robot_e23_cycles_agx.png)
- [pcb_e23_cycles_agx.png](../../results/e23_nextgen_3d/pcb_e23_cycles_agx.png)

---

## 2. Architecture Validation & Failure Taxonomy Entry (`F22`)

- **Zero-Code Cross-Track Interoperability Verified:**
  1. **Next-Gen Backbone → Pocket3D UV Baker:** `TripoSGProvider` (`triposg_mps_local`) fed raw `271K–306K`-face meshes directly into `silhouette_texture.py` (`bake_aligned_uv_texture`), producing crisp `2048px` textured `.glb`s (`IoU 0.843–0.931`) with zero pipeline changes.
  2. **Next-Gen Multi-Part → Track 3 Auto-Rig (`E23 → E22`):** `vespa_partcrafter_4p.glb` plugged directly into `RIG_REGISTRY.get("local_prop_articulator")` (`5` joints, `0` seam splits, `0` NaN, `minY=0.0000m`, verified in [E22_auto_rig_articulation.md](./E22_auto_rig_articulation.md)).
  3. **Asset Quality Gate (`src/eval/asset_quality_gate.py`):** All `6/6` exported E23 `.glb`s passed (`0` NaN weights, grounded within `<= 0.024m`).
- **New Failure Taxonomy Entry (`F22` — Native Multi-Part Dominant-Slot Collapse & Flat-Electronics OOD Failure on Low-Token Local MPS):**
  - Running `PartCrafter` (`wgsxm/PartCrafter`) locally at `512` tokens/part on M4 16 GB yields `98.0%–98.7%` face concentration inside a single dominant part slot (leaving other requested slots as tiny floating debris) and fails completely on flat thin electronics (`PCB`, `18K` shredded fragments) outside its furniture/prop training distribution.
  - **Mitigation:** Retain `Hunyuan3D-2mini/2.0` (`aligned_uv_auto`) + `E16` SAM 2.1 semantic lifting (`8.90/10`, `5–13s`) as default on M4 16 GB; expose `triposg_mps_local` as an opt-in high-precision geometry backbone (`POCKET3D_MESH3D_PROVIDER=triposg_mps_local`), and reserve full-token `PartCrafter` (`1024–2048` tok) and `TRELLIS.2-4B` / `Hi3DGen` for Colab Pro A100/L4 in v11.

---

## 3. Reproducibility & Verification Commands

- **Contract & Provider Registry Check (py3.11 + py3.13):**
  ```bash
  cd /tmp && "/Volumes/A/AI Workshop II/.venvs/mesh3d/bin/python" -I -c \
    "import sys; sys.path.insert(0, '/Volumes/A/AI Workshop II/src'); import mesh_3d.nextgen_backbones; from contracts.mesh3d import CORE3D_REGISTRY; print(CORE3D_REGISTRY.ids(), CORE3D_REGISTRY.available())"
  ```
- **Full Structured Metrics JSON:** [`results/e23_nextgen_3d/e23_metrics.json`](../../results/e23_nextgen_3d/e23_metrics.json)
