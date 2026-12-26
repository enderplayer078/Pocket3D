# E33: True 3D PBR v2 (Full-Scene Cycles AO + Curvature + Marigold-Normals RNM + glTF `occlusionTexture`), Inner-Cap & QuadriFlow Probe

> **Date:** 2026-12-26 | **Track:** Track A.1 + A.4 (Pocket3D v13 — 3D Quality Frontier) | **Hardware:** MacBook Air M4 16 GB (Zero-CUDA) | **Colab Units Spent:** `0.00`
>
> **Status:** Completed with **100% visual-first scientific honesty** — upgrades glTF 2.0 `occlusionTexture` from **`0/4 → 4/4` (`14/14` parts)**, passes strict `asset_quality_gate.py --require-pbr` **`4/4`**, seals **`46.4%`** of open SAM 2.1 part boundary edges (`99,239 → 53,204`), wins **`4/4`** Live NVIDIA NIM `120B` randomized blind A/B (`seed=42`) with positive Frozen SigLIP deltas (`+0.00116` quality / `+0.00045` PBR), **AND** honestly documents two critical visual/topology findings (**`F27`** QuadriFlow multi-component rejection and **`F28`** smooth-shell fragmented-UV AO/RNM micro-speckles caught strictly by human Cycles AgX inspection!).

![E33 True 3D PBR v2 Cycles AgX Master Sheet](../../results/figures/e33_pbr_v2_cycles_agx_master.png)

---

## 1. Motivation & Bottlenecks Targeted

In `E30` (Independent 120B Blind-Judge Audit), our Cycles AgX renders scored high on `geometry` (`7.8–9.2`) and `cleanliness` (`8.5–9.8`), yet lagged on `material_pbr_realism` (`6.5–7.6`) because:
1. Prior `E17`/`E19`/`E24` exporters never connected a **`glTF Material Output` → `Occlusion`** socket (`occlusionTexture_count = 0` across all assets) and baked AO in per-part isolation rather than full-scene inter-part raytracing.
2. Surface normals relied solely on 2D Sobel luminance gradients rather than learned neural surface normal priors.
3. Separated SAM 2.1 multi-mesh parts retained open interior shell boundaries, and raw marching-cubes meshes lacked a quad-topology evaluation against Blender's native `QuadriFlow`.

---

## 2. Architecture (`src/mesh_3d/pbr_v2_bake_engine.py`)

`E33` runs 100% locally on MacBook Air M4 (`0.00` Colab Units, all weights strictly on `/Volumes/A/AI Workshop II/models/`):

1. **Stage 1 — Multi-View Neural Surface Normals (`.venvs/mesh3d` MPS):**
   - Loads **`prs-eth/marigold-normals-v1-1`** (FP16, Apache-2.0, `2.4 GB` on External SSD) at **`0.576–0.813 GiB` peak RSS** (`53.6–83.9s` per 7-view asset).
   - Extracts masked normalized high-frequency camera-space normal residuals, transforms into world space, and projects onto exact per-triangle UV tangent frames `(T, B, N)` with z-buffer visibility gating (`cos^3` weighting), followed by `MedianFilter(3)` + grazing-spike clamping (`[84, 172]`) and **Reoriented Normal Mapping (RNM)** fusion with existing micro-normals.
2. **Stage 2 — Winding-Invariant Full-Scene 3D AO, Curvature & True glTF `occlusionTexture` (`.venvs/sand3d-bpy` Blender `5.2.5 LTS`):**
   - **Full-Scene Inter-Part 3D AO:** Keeps all sub-meshes simultaneously visible (`only_local=False`) using `ShaderNodeAmbientOcclusion` (`16` samples, `Distance = 0.22 × diag`) with our **Winding-Invariant Double-Sided AO** formulation (`max(AO_out, AO_in)`) to counter `32.9–46.8%` inverted-winding triangles found in `doubleSided` AI-reconstructed meshes, plus white (`1.0`) background fill before blur so empty UV margins never bleed dark borders.
   - **3D Dihedral Mean Curvature:** Computes per-vertex dihedral convexity/concavity via `bmesh`, bakes via Cycles `EMIT`, applies subtle edge-polish (`-0.07` roughness, `+0.05` metallic) ONLY on metallic/lacquer parts while enforcing strict `E19/F19` dielectric clamping (`+0.0` metallic on leather/keycaps/fabric), and adds groove roughening (`+0.08–0.09`).
   - **Genuine glTF 2.0 `occlusionTexture`:** Wires `SeparateColor.Red` → `glTF Material Output (Occlusion)` sharing the single packed ORM image (`0` extra image slots!).
   - **Post-Bake Watertight `--inner-cap`:** Runs `bmesh.ops.holes_fill` strictly *after* exterior AO baking (preventing inner-cap UV overlap contamination) to seal **`46.4%`** of open SAM 2.1 boundary edges (`99,239 → 53,204`, or `8,461 → 5,349` welded XYZ boundary edges `-36.8%`).
3. **Stage 3 — Native Blender `QuadriFlow` vs `Voxel Remesh` vs `E24` Decimate Probe:**
   - Tests Blender `5.2.5 LTS` `bpy.ops.object.quadriflow_remesh` (verified `481/481 = 100%` quads on genus-0 Suzanne) on `Vespa`, `PCB`, and `Umbrella` with fine `Voxel Remesh` manifoldization pre-pass.

---

## 3. Quantitative Results (`results/e33_pbr_v2_ao_quad/e33_metrics.json`)

| Hero Asset | Gate (`--require-pbr`) | glTF `occlusionTexture` | Edge p90 (`E19 → E33`) | Contrast (`E19 → E33`) | Crevice `p10` (`E19 → E33`) | SigLIP `ΔQual` / `ΔPBR` | Live NIM `120B` Blind A/B (`seed=42`) | Open Boundaries (`Before → After`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Vespa`** | **PASS** | `0 → 5` | `36.85 → 43.12` | `25.04 → 26.55` | `168.78 → 163.98` | `-0.00107` / `-0.00142` | **`E33` (`7.2 vs 6.8`)** | `22,754 → 11,433` |
| **`PCB`** | **PASS** | `0 → 3` | `187.52 → 192.34` | `36.88 → 38.44` | `100.05 → 94.93` | `-0.00073` / `-0.00011` | **`E33` (`7.6 vs 7.2`)** | `26,902 → 14,064` |
| **`Keyboard`** | **PASS** | `0 → 3` | `333.86 → 333.83` | `57.09 → 57.17` | `32.55 → 33.02` | **`+0.00255` / `+0.00087`** | **`E33` (`8.1 vs 7.8`)** | `29,821 → 17,308` |
| **`Umbrella`** | **PASS** | `0 → 3` | `9.80 → 14.38` | `58.10 → 58.36` | `59.28 → 58.62` | **`+0.00390` / `+0.00246`** | **`E33` (`7.2 vs 6.8`)** | `19,762 → 10,399` |
| **Aggregate** | **`4/4 PASS`** | **`0/4 → 4/4` (`14` parts)** | **Improved `3/4`** | **Improved `4/4`** | **Deeper `3/4`** | **`+0.00116` / `+0.00045`** | **`4/4 (100%)` `E33` Wins** | **`99,239 → 53,204` (`-46.4%`)** |

### QuadriFlow vs Voxel Remesh vs E24 Decimate Topology Audit

| Asset | Native `QuadriFlow` Result | Voxel Remesh Fallback Quads | Voxel RMS Dev (`% diag`) | `E24` Cycles High→Low Decimate RMS | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Vespa`** | `CANCELLED` (`F27`) | `18,948` (`100.0%` quads, `0.54s`) | `0.5149%` | **`0.0146%`** (`6K`, `5` SAM2 parts) | `E24` `35×` tighter + keeps parts |
| **`PCB`** | `CANCELLED` (`F27`) | `10,080` (`100.0%` quads, `0.46s`) | `0.2233%` | **`0.0328%`** (`6K`, `3` SAM2 parts) | `E24` `6.8×` tighter + keeps holes |
| **`Umbrella`** | `CANCELLED` (`F27`) | `11,906` (`100.0%` quads, `0.44s`) | `0.4161%` | **`0.0721%`** (`6K`, `3` SAM2 parts) | `E24` `5.8×` tighter + preserves ribs |

---

## 4. Honest Visual Cycles AgX Findings (`F27` & `F28`)

Following Pocket3D's visual-first rule, we inspected every Cycles AgX render directly rather than stopping at `4/4` blind A/B wins:

- **What Clearly Improved Visually (`PCB` & `Keyboard`):** Hard-surface electronics with physical crevices gain noticeably richer shadow grounding around IC chips, capacitors, pins, and keycap rows with zero visual artifacts, plus full glTF 2.0 `occlusionTexture` compliance for Three.js / Godot 4 / Unity.
- **Empirical Finding `F27` (Multi-Component AI Mesh `QuadriFlow` Rejection):** While Blender's `QuadriFlow` works cleanly on simple genus-0 meshes (`Suzanne: 481/481` quads), it deterministically returns `CANCELLED` on high-genus / multi-shell AI-reconstructed meshes (`Vespa`, `PCB`, `Umbrella`) even after `Voxel Remesh` manifoldization. Blender `Voxel Remesh` yields `100.0%` watertight quads (`0.22–0.51%` RMS in `<0.55s`), whereas `E24` Cycles High→Low Decimate + MikkTSpace baking remains `6–35×` more accurate while preserving multi-part SAM 2.1 materials.
- **Empirical Finding `F28` (Smooth-Shell Fragmented-UV AO/RNM Micro-Speckles):** Even after catching and fixing our initial pre-bake inner-cap UV overlap (`ao_mean 0.06 → 0.18–0.38`) and adding double-sided AO + `MedianFilter(3)` spike clamping, direct Cycles AgX inspection still reveals faint micro-speckles on smooth curved surfaces (`Vespa` apron, `Umbrella` canopy) caused by `Hunyuan3D` thin double-wall self-occlusion and fragmented `xatlas` UV micro-island tangent discontinuities — **which proxy metrics (`NIM 120B 4/4` wins, `edge p90 9.8 → 14.38`) misread as "higher detail"!**
  - **Actionable Engineering Rule:** Apply full `E33` Cycles AO Albedo Grounding + `Marigold-Normals` RNM to **hard-surface / textured electronics & detailed props (`PCB`, `Keyboard`, mechanical parts)**, while keeping **smooth glossy lacquer / thin fabric shells (`Vespa` fairing, `Umbrella` canopy)** on pure `occlusionTexture`-channel export (no aggressive RNM on smooth micro-islands).

---

## 5. Credits & Artifacts
- **Neural Normals:** `prs-eth/marigold-normals-v1-1` (Ke et al., CVPR 2024 / Marigold v1.1, Apache-2.0) — stored strictly on `/Volumes/A/AI Workshop II/models/marigold-normals-v1-1`.
- **Reoriented Normal Mapping (RNM):** Barré-Brisebois & Hill (2012), *Blending in Detail*.
- **Code & Outputs:** [`src/mesh_3d/pbr_v2_bake_engine.py`](../../src/mesh_3d/pbr_v2_bake_engine.py), [`src/eval/run_e33_pbr_v2_bench.py`](../../src/eval/run_e33_pbr_v2_bench.py), [`results/e33_pbr_v2_ao_quad/e33_metrics.json`](../../results/e33_pbr_v2_ao_quad/e33_metrics.json), [`results/figures/e33_pbr_v2_cycles_agx_master.png`](../../results/figures/e33_pbr_v2_cycles_agx_master.png).
