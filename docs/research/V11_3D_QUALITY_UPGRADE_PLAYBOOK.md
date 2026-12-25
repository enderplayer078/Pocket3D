# Pocket3D v11 3D Quality Upgrade Playbook — Geometry, Artist Topology, Native Parts & PBR Frontier (2025–2026)

> **Project:** Pocket3D (`CP412704 — Artificial Intelligence Workshop II`, College of Computing, Khon Kaen University, Academic Year 2026s2)
> **Scope:** Actionable v11/v12 engineering playbook mapping the 2025–2026 3D generation frontier onto our plug-and-play `src/contracts/mesh3d.py` (`Core3DProvider` / `CORE3D_REGISTRY`) with explicit **MacBook Air M4 16 GB Local** vs **Colab Pro A100/L4 (`431.35` Compute Units budget)** execution recipes, verified licenses, and zero hype.
> **Cross-References:** [V10_DEEP_RESEARCH_REPORT.md](./V10_DEEP_RESEARCH_REPORT.md) · [TEAM_OVERVIEW.md](../TEAM_OVERVIEW.md) · [REFERENCES_AND_CREDITS.md](../REFERENCES_AND_CREDITS.md)

---

## 1. Strategic Bottleneck Map: Where Pocket3D v10 Ends & v11 Begins

After `E12–E19`, Pocket3D v10 achieves strong offline results on MacBook Air M4 (`16 GB` unified RAM, `0` cloud cost): `Hunyuan3D-2mini-turbo` (`0.6B`) / `Hunyuan3D-2.0-turbo` (`1.1B`) geometry, `E16` SAM 2.1 semantic multi-mesh (`8.90/10`), and `E17–E19` delighting + PBR (`8.93/10`). Four structural ceilings remain that define the **v11 quality frontier**:

1. **Geometry & Open-Surface Ceiling:** Iso-surface SDF/marching-cubes backbones (`Hunyuan3D-2mini/2.0`) thicken paper-thin fabric, foliage, blades, and hollow cages into closed watertight slabs and cap fine detail below `1024³` (`E13/E14`).
2. **Dense Marching-Cubes Triangle Soup:** Decimated SDF meshes lack **artist-grade edge flow and quad/low-poly topology**, making UV unwrapping, subdivision, and deformation rigging harder than clean Artist-Created Meshes (AMs).
3. **Post-Hoc Part Separation vs Native Compositional Parts:** `E16` SAM 2.1 lifting splits exterior faces cleanly (`8.90/10`), but internal contact surfaces (e.g., behind Vespa handlebars or under keycaps) remain hollow/unmodeled unless generated **part-by-part natively**.
4. **Baked Lighting & View-Inconsistent Textures (`F16` / `F18`):** Single-view 2D→UV projection + heuristic PBR cannot synthesize true view-consistent metallic/roughness/normal SVBRDFs across occluded back faces as accurately as native PBR 3D diffusion.

---

## 2. Primary-Source Frontier Audit (2025–2026)

Every model ID, checkpoint size, GitHub repo, license, and native CUDA/MPS dependency below is verified directly against Hugging Face Hub, GitHub, and arXiv.

### 2.1 Pillar 1 — High-Resolution Geometry & Native PBR Backbones

| Model | Venue & arXiv | Exact HF ID / GitHub | License | Size | Core Breakthrough | M4 16 GB Local? | Colab Pro L4 (22G) / A100 (40–80G) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **TRELLIS.2-4B** 🏆 | arXiv Dec 2025 (`arXiv:2512.14692`) | HF `microsoft/TRELLIS.2-4B` · GH `microsoft/TRELLIS.2` | **MIT** *(Cleanest!)* | `16.24 GB` (4B DiT + SC-VAE) | **O-Voxel** field-free sparse representation: handles **open/thin/non-manifold** geometry (leaves, cloth, glass) AND generates native **Base Color + Roughness + Metallic + Opacity** PBR up to `1536³` (`3s` @ `512³`, `17s` @ `1024³` on H100). | ❌ CUDA-only (`flash-attn`, `nvdiffrast`, `nvdiffrec`, `cumesh`, `o-voxel`, `flexgemm`) | **✅ A100 40/80G** (`~24–32 GB` VRAM; primary v11 hero backbone) |
| **Hunyuan3D 2.1** | arXiv Jun 2025 (`arXiv:2506.15442`) | HF `tencent/Hunyuan3D-2.1` · GH `Tencent-Hunyuan/Hunyuan3D-2.1` | **⚠️ Community License** *(Excludes EU/UK/KR; `<1M MAU`)* | `14.91 GB` (shape `7.37 GB` + PBR paint `~6.6 GB`) | Direct lineage upgrade over our v9.8 `Hunyuan3D-2.0`: adds **`Hunyuan3D-Paint-v2-1`** multi-view PBR synthesis (albedo + metallic + roughness). | ⚠️ Shape-only (`10 GB` fp16) borderline on MPS; **PBR Paint needs `21 GB` + CUDA `custom_rasterizer`** | **✅ L4 22G** (`--low_vram_mode` sequential) / **A100 40G** (`29 GB` combined) |
| **TripoSG** | arXiv Feb 2025 (`arXiv:2502.06608`) | HF `VAST-AI/TripoSG` (`TripoSG-scribble`) · GH `VAST-AI-Research/TripoSG` | **MIT** *(Note: demo `briaai/RMBG-1.4` is non-commercial — swap in our `rembg`!)* | `7.95 GB` (`4.71 GB` scribble) | `1.5B` Rectified Flow SDF Transformer with pure `diffusers` dependencies (**no `flash-attn`/`spconv` required**; `diso` optional CC BY-NC!). Sharpest hard-surface/organic SDF geometry in pure PyTorch. | **✅ HIGHEST-PRIORITY LOCAL M4 TEST!** Pure `diffusers`/`transformers` (`≥8 GB` VRAM, ~`9–11 GiB` fp16 MPS with sequential offload + `rembg`!) | **✅ T4 15G / L4 22G** (`~8–10 GB` VRAM, fast batch inference) |
| **Hi3DGen** | arXiv Mar 2025 (`arXiv:2503.22236`) | HF `Stable-X/trellis-normal-v0-1` · GH `Stable-X/Hi3DGen` | **MIT** *(TRELLIS-derived)* | `2.65 GB` (`fp16` safetensors) | **Normal Bridging:** Runs `StableNormal` first to decouple lighting from fine geometry, then conditions TRELLIS normal DiT for razor-sharp reliefs/engravings. | ❌ Requires `spconv` + `xformers` (CUDA-only) | **✅ T4 15G / L4 22G** (`~10–12 GB` VRAM, tiny `2.65 GB` weights!) |
| **Direct3D-S2** | **NeurIPS 2025** (`arXiv:2505.17412`) | HF `wushuang98/Direct3D-S2` · GH `DreamTechAI/Direct3D-S2` | **MIT** | `8.51 GB` (`v1.0` + `v1.1`, ~`2.6 GB`/variant) | **Spatial Sparse Attention (SSA)** over sparse `1024³` volumes — gigascale geometric crispness without dense cubic memory explosion. | ❌ Requires `torchsparse` + CUDA 12.1 | **✅ L4 22G** (`512³`: `10 GB`, not recommended by authors) / **A100 40G** (`1024³`: **`~24 GB` VRAM**) |
| **Step1X-3D** | arXiv May 2025 (`arXiv:2505.07747`) | HF `stepfun-ai/Step1X-3D` · GH `stepfun-ai/Step1X-3D` | **Apache-2.0** | `19.64 GB` (`1.3B` geom + `3.5B` SDXL tex) | Open 800K curated UID list + `1.3B` TSDF DiT + SDXL texture module supporting **2D LoRA style transfer directly into 3D**! | ❌ Requires `torch-cluster`, `pytorch3d`, `kaolin==0.17.0`, CUDA `custom_rasterizer` | **✅ A100 40G** (`27–29 GB` VRAM, `152s` @ 50 steps) |

### 2.2 Pillar 2 — Native Compositional Multi-Part 3D Generation & Segmentation

| Model | Venue & arXiv | Exact HF ID / GitHub | License | Size | Core Breakthrough | M4 16 GB Local? | Colab Pro L4 / A100 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **PartCrafter** 🏆 | **NeurIPS 2025** (`arXiv:2506.05573`) | HF `wgsxm/PartCrafter` · GH `wgsxm/PartCrafter` | **MIT** | **`3.97 GB`** (`diffusers` on TripoSG) | Generates **multiple complete, watertight semantic parts AND full internal contact surfaces in one shot** from a single RGB image (object-level `1024` tokens/part, scene-level `2048`). Directly eliminates `F16` color spillover & hollow part interiors! | **✅ STRONGEST LOCAL M4 v11 CANDIDATE!** Pure `diffusers`, `3.97 GB` weights, `≥8 GB` VRAM (can reduce token/part budget on MPS). | **✅ T4 15G / L4 22G** (`~8–12 GB` VRAM) |
| **OmniPart** | **SIGGRAPH Asia 2025** (`arXiv:2507.06165`) | HF `omnipart/OmniPart` · GH `HKU-MMLab/OmniPart` | **MIT** | `3.01 GB` | Semantic decoupling + structural cohesion over TRELLIS sparse latents; allows controllable part counts & articulated editing. | ❌ TRELLIS `spconv`/CUDA stack | **✅ L4 22G / A100** (`~12–16 GB` VRAM) |
| **PartField** | **ICCV 2025** (`arXiv:2504.11451`) | HF `mikaelaangel/partfield-ckpt` · GH `nv-tlabs/PartField` | **⚠️ NVIDIA License** *(Research/Non-Commercial)* | `1.24 GB` (`model_objaverse.ckpt`) | Learns continuous 3D part feature fields directly on meshes/point clouds/Gaussian splats (works across hidden back faces where 2D SAM 2.1 lifting loses visibility). | ❌ Requires `torch-scatter` (CUDA) + `mesh2sdf`/`tetgen` | **✅ T4 / L4** (`<8 GB` VRAM — academic eval only due to license) |

### 2.3 Pillar 3 — Artist-Grade Clean Topology (Retopology / Autoregressive Mesh Tokenizers)

Raw SDF marching-cubes meshes produce `50K–200K` isotropic triangles. Adding an optional post-pass **Artist-Created Mesh (AM) Retopologizer** turns dense Pocket3D meshes into crisp `1.6K–8K`-face game-ready topology:

| Model | Venue & arXiv | Exact HF ID / GitHub | License | Size | Face Budget & Breakthrough | M4 16 GB Local? | Colab Pro L4 / A100 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **TreeMeshGPT** 🏆 | **CVPR 2025** (`arXiv:2503.11629`) | GH `sail-sg/TreeMeshGPT` (7-bit / 9-bit ckpts via gdown) | **MIT** | `<2 GB` | **Autoregressive Tree Sequencing** grows faces locally outward along triangle adjacency — sharp normal orientation consistency up to **`5,500` faces**; pure PyTorch `≥2.5` + `open3d`/`trimesh`/`accelerate` (**no `flash-attn` mandatory for inference!**). | **⚠️ Testable on M4 CPU/MPS** (PyTorch `≥2.5`, pure Python deps — verify FlexAttention fallback to SDPA in inference!). | **✅ T4 / L4** (`~8–12 GB` VRAM) |
| **BPT** *(Blocked & Patchified Tokenization)* | arXiv Nov 2024 (`arXiv:2411.07025`, Tencent Hunyuan) | HF `whaohan/BPT` · GH `Tencent-Hunyuan/bpt` | **MIT** *(HF card)* | **`1.64 GB`** (`bpt-8-16-500m.pt`) | Block-wise Cartesian indexing + patch aggregation compresses mesh token sequences **`-75%`**, generating clean artist topology exceeding **`8,000` faces** from point clouds (`~12 GB` FP16 VRAM, `~2 min`/mesh). | ⚠️ Needs `torch_geometric` + `mesh2sdf` + `12 GB` VRAM (tight on 16 GB M4 Air) | **✅ T4 15G / L4 22G** (`~12 GB` FP16 VRAM) |
| **MeshAnythingV2** | arXiv Aug 2024 (`arXiv:2408.02555`) | HF `Yiwen-ntu/MeshAnythingV2` · GH `buaacyw/MeshAnythingV2` | **MIT** | `2.00 GB` (`model.safetensors`, `350M`) | **Adjacent Mesh Tokenization (AMT)** halves token count vs MeshGPT to generate clean artist meshes up to **`1,600` faces** conditioned on our Hunyuan3D point cloud. | ❌ Explicitly requires `flash-attn` (CUDA) | **✅ T4 15G / L4 22G** (`~8–10 GB` VRAM) |

### 2.4 Pillar 4 — Next-Gen PBR Material Synthesis & Intrinsic Decomposition

| Model | Venue & arXiv | Exact HF ID / GitHub | License | Size | Core Breakthrough | M4 16 GB Local? | Colab Pro L4 / A100 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **Chord** *(Ubisoft LaForge)* | **SIGGRAPH Asia 2025** (`arXiv:2509.09952`) | HF `Ubisoft/ubisoft-laforge-chord` | **⚠️ Ubisoft ML License (Research-Only Copyleft, `gated: auto`)** | `2.76 GB` (`chord_v1.safetensors`) | **Chain-of-Rendering Decomposition:** Generates tileable textures, then extracts full SVBRDF (Base Color, Normal, Height, Roughness, Metalness) via single-step chained diffusion trained on `MatSynth`. | ⚠️ Research-only copyleft — do NOT bundle in commercial/public app; benchmark reference only | **✅ T4 / L4** (`<10 GB` VRAM, academic eval only) |
| **RGB↔X** | **SIGGRAPH 2024** (`arXiv:2405.00666`) | HF `zheng95z/rgb-to-x` & `x-to-rgb` · GH `zheng95z/rgbx` | **⚠️ Adobe Research License (Non-Commercial Only)** | `5.16 GB` each (`diffusers`) | Bidirectional intrinsic decomposition (`RGB → Albedo/Normal/Roughness/Metallic/Irradiance`) and neural relighting (`X → RGB`). **Catch:** Upstream README warns the combined roughness+metallicity checkpoint was lost during migration; use **`Marigold-IID-Appearance`** (`OpenRAIL++`) instead for Pocket3D! | ✅ Pure `diffusers`, but **superseded by `Marigold-IID-Appearance`** (smaller fp16 + no missing roughness/metallic ckpt + less restrictive license) | Academic comparison only |
| **MaterialAnything** | arXiv Nov 2024 (`arXiv:2411.15138`) | GH `xhuangcv/MaterialAnything` | **⚠️ Weights NOT publicly released on HF** *(GH repo contains 58-byte project stub only)* | N/A (closed/unreleased) | Triple-head PBR diffusion + confidence mask + UV-space material refiner for textured or untextured 3D meshes. | ❌ No public weights available | ❌ Watchlist only until weights drop |

### 2.5 Pillar 5 — Tech Radar Companion Tools (Scan, Paint, Pure-Code Props & Demo Reels)

| Tool (Verified Primary Source) | Repo & License | Disk / Runtime | Concrete Role in Pocket3D v11/v12 |
| :--- | :--- | :---: | :--- |
| **Solv3R** (`arXiv:2611.02857`) | GH `ubc-vision/solv3r` (Code **Apache-2.0**; Weights **NVIDIA Research-Only**) · HF `jgkwak/solv3r` | `1.23 GB` peak VRAM for 128 frames (`504×280`) | Academic benchmark / room-scan `.ply` point-cloud reference from smartphone video (clean deps: `torch`, `onnxruntime`, `opencv`; strictly non-commercial). |
| **Material Painter** (`v0.1.8`) | GH `alla2001/material-painter` (**GPL-3.0**) | `95.2 MB` macOS Universal `.dmg` (Rust + `wgpu` Metal) | Manual/MCP-assisted PBR touch-up (layer stack, wear/dust smart masks, AO/Curvature bake, 2,900 CC0 Poly Haven/ambientCG materials) on hero showcase assets (`1K–2K` on M4 Air). |
| **img2threejs** (`v2.0.1`) | GH `hoainho/img2threejs` (**Apache-2.0**, `23.2K★`) | `45.4 MB` repo (keep on `/Volumes/A`, project-level only!) | Pure TypeScript `THREE.Group` + Python stdlib 0-dep QA gate for lightweight hard-surface web props (chests, buildings, kiosks) without Blender compilation overhead. |
| **Open 3D Skills** (`v1.1.0`) | GH `Moh4696/open-3d-skills` (**MIT**, `835★`) | `309 KB` skills (`render-reel`, `exploded-view`, `frame-capture`) | 60 fps product showcase turntables, section-cut exploded part views of `E16` multi-mesh assets, and headless Chrome capture via local `CHROME_PATH` (0 MB extra Chromium). |
| **ThreeRT** | GH `meshy-dev/ThreeRT` (**MIT** SDK; closed-source macOS app) | `9.9 MB` installed native app (`--renderer webgpu`) | Future native macOS packaging of Pocket3D Live Studio (`45×` smaller than Electron) + M4 Metal hardware ray-traced viewport showcase. |
| **C++ 3D Styles** & **Lemo-Opuscar** | GH `petergpt/cpp-3d-styles` (**MIT**, `2.5K★`, `33 MB` skill) · GH `lemomo-ai/lemo-opuscar` (**Split: Code MIT / `STYLE.md` CC BY-NC 4.0**) | Web viewer `0 MB`; keep clones on `/Volumes/A` | Deterministic code-to-1080p final presentation teaser / explainer video for CP412704 demo day (`cpp-3d-styles` preferred for pure MIT cleanliness; `Lemo-Opuscar` allowed for non-commercial university coursework). |

---

## 3. Clean `src/contracts/mesh3d.py` Integration Blueprint (`CORE3D_REGISTRY`)

Because every Pocket3D v10 downstream module (`RigAnimProvider`, `SceneComposerProvider`, Live Studio UI, and `tests/test_contracts.py`) consumes **`Mesh3DArtifact`** and **`Core3DProvider`**, upgrading from v10 to v11 requires **ZERO edits to downstream pipelines**:

```python
# Example: Dropping a v11 backbone (Local TripoSG/PartCrafter OR Remote Colab TRELLIS.2) into CORE3D_REGISTRY
from contracts.mesh3d import (
    CORE3D_REGISTRY,
    CanonicalPose,
    Core3DProvider,
    Mesh3DArtifact,
    Mesh3DRequest,
    PBRMapSet,
    PartManifestEntry,
)

class Trellis2ColabProvider:
    provider_id = "trellis2_4b_remote"
    backbone_id = "microsoft/TRELLIS.2-4B"

    def is_available(self) -> bool:
        return bool(os.environ.get("POCKET3D_TRELLIS2_ENDPOINT"))

    def generate(self, request: Mesh3DRequest) -> Mesh3DArtifact:
        # 1. Send normalized image/prompt to Colab Pro A100 batch worker or local MPS engine
        # 2. Receive native O-Voxel PBR .glb (BaseColor + Roughness + Metallic + Opacity)
        # 3. Populate standard Mesh3DArtifact fields so Rigging, Room Composer & Cycles QA work unchanged!
        return Mesh3DArtifact(
            item_id=request.item_id,
            backbone_id=self.backbone_id,
            glb_path=str(out_glb),
            pbr_maps=PBRMapSet(
                delight_mode="neural",  # Native PBR already delighted!
                material_classes=["native_ovoxel_pbr"],
            ),
            canonical_pose=CanonicalPose(up_axis="+Y", front_axis="+Z", grounded=True),
            parts_manifest=[...],  # Populated natively by PartCrafter or via E16 SAM2 lifting
            prompt=request.prompt,
            engine=self.provider_id,
            metrics={"resolution": "1024^3", "infer_sec": 17.2},
        )

# Register lazily (no heavy imports at startup!) — select at runtime via POCKET3D_MESH3D_PROVIDER=trellis2_4b_remote
CORE3D_REGISTRY.register("trellis2_4b_remote", Trellis2ColabProvider, priority=90)
```

### Contract Mapping Table Across v11 Upgrades

| Future Provider (`CORE3D_REGISTRY` key) | `backbone_id` | Populates `parts_manifest` | Populates `pbr_maps` | Optional Post-Pass |
| :--- | :--- | :--- | :--- | :--- |
| `pocket3d_v10_local` *(Current Default)* | `hunyuan3d-2mini` / `2.0` | `E16` SAM 2.1 lifting | `E17–E19` Delight + PBR | `rig_ready_prep.py` |
| `triposg_mps_local` *(v11.0 M4 Local)* | `VAST-AI/TripoSG` | `E16` SAM 2.1 lifting | `E19` StableDelight + Marigold-IID + UV | `TreeMeshGPT` (optional) |
| `partcrafter_mps_local` *(v11.1 M4 Local)* | `wgsxm/PartCrafter` | **Native per-part meshes!** | Per-part UV + `E17/E19` PBR | Direct part-pivot prop rigging! |
| `trellis2_4b_colab` *(v11.2 Colab A100)* | `microsoft/TRELLIS.2-4B` | `E16` SAM 2.1 lifting (or `OmniPart`) | **Native O-Voxel PBR (Albedo+R+M+α)** | `BPT` 8K artist retopology |
| `hunyuan3d21_colab` *(v11.2 Alt Colab)* | `tencent/Hunyuan3D-2.1` | `E16` SAM 2.1 lifting | **Native `Hunyuan3D-Paint-v2-1` PBR** | Region-gated (academic KKU Thailand OK; non-EU/UK/KR) |

---

## 4. Two-Tier Execution Recipes: Local M4 16 GB vs Colab Pro (`431.35` Units Budget)

### Tier 1 — 100% Free Local MacBook Air M4 (`16 GB` RAM · `0.00` Colab Units · External SSD Only)
Always export `HF_HOME="/Volumes/A/AI Workshop II/cache/hf"` and wrap runs with `scripts/with_gpu_lock.sh`.

1. **Experiment `E23` (v11.0 Local): `PartCrafter` (`3.97 GB`, MIT) Native Multi-Part Probe on M4 MPS**
   - **Why first:** Directly solves `F16` (color spillover) and hollow interior faces with pure `diffusers` (`3.97 GB`, zero `flash-attn`/`spconv`!).
   - **Controlled A/B:** Compare `PartCrafter` native multi-part `.glb` vs `E16` SAM 2.1 lifting on the 4-object `E17` suite (`Vespa`, `PCB`, `Keyboard`, `Umbrella`) using real **Blender Cycles AgX** renders. Reduce `num_tokens_per_part` from `1024 → 512` if MPS RAM nears `12 GiB`.
2. **Experiment `E24` (v11.0 Local): `TripoSG` (`7.95 GB`, MIT) Geometry A/B vs `Hunyuan3D-2mini/2.0` on M4 MPS**
   - **Guardrails:** Replace non-commercial `briaai/RMBG-1.4` with our MIT `rembg` (`U²-Net`), skip `diso` (CC BY-NC), run `float16` + `enable_model_cpu_offload()` on MPS, and benchmark sharp mechanical/thin-part silhouettes (`Umbrella`, `Tuk-Tuk`, `PCB`, `Keyboard`).
3. **Experiment `E25` (v11.0 Local): `TreeMeshGPT` (MIT, `<2 GB`) Retopology Feasibility on M4**
   - Test PyTorch `≥2.5` SDPA fallback on MPS/CPU to convert one dense `Hunyuan3D` mesh into a clean `≤5.5K`-face artist mesh and inspect wireframe + Cycles AgX shading.

### Tier 2 — Surgical Colab Pro Batch Runs (Budget Guard: Spend `< 25` of `431.35` Remaining Units!)

> **Compute Discipline Rule:** Never keep an interactive Colab GPU idle. Pack a fixed 8–12 asset benchmark manifest (`Vespa`, `PCB`, `Keyboard`, `Umbrella`, `Tuk-Tuk`, `Steam Iron`, `Knight`, `Thai Chair`, etc.), run one headless batch notebook, zip `.glb` + JSON metrics back to Google Drive / `/Volumes/A/AI Workshop II/results/`, and **terminate the VM immediately**.

| Batch Experiment | Recommended GPU & Cost | Target Deliverables & Evaluation Gate |
| :--- | :--- | :--- |
| **`E26` — `TRELLIS.2-4B` (`MIT`) Hero PBR Benchmark** | **Colab Pro A100-40/80GB** · ~`25 min` (~`4–6` Units) | Generate `512³` & `1024³` O-Voxel native PBR `.glb` for the 8-asset benchmark suite (`~17s`/asset after 5-min build/download). Download `.glb`s to M4 and render real **Blender Cycles AgX** head-to-head against Pocket3D v10 (`E19`) + `Hunyuan3D-2.1`. |
| **`E27` — `Hunyuan3D-2.1` + `Hi3DGen` + `Direct3D-S2` (`1024³`) Geometry/PBR Bake-Off** | **Colab Pro A100-40/80GB** · ~`35 min` (~`6–8` Units) | Head-to-head geometry & PBR ablation on identical reference images (`Z-Image-Turbo` / real photos): compare Chamfer/silhouette sharpness, open-surface handling, metallic/roughness realism, and license usability (`TRELLIS.2` MIT vs `Hunyuan3D-2.1` regional Community License). |
| **`E28` — `BPT` (`8K` Artist Retopo) + `UniRig` (`MIT`) Cloud Rigging Verification** | **Colab Pro L4-22GB** · ~`20 min` (~`1–2` Units) | Run `BPT` (`12 GB` VRAM, MIT) + `UniRig` (`8+ GB` VRAM, MIT) on 6 generated characters/creatures/props from `E26`, verify `skins` + `gait-motion` retargeting locally on M4 Blender 5.3, and validate `RigAnimProvider` hot-swap in `RIG_REGISTRY`! |

**Total Budget for Full v11 Frontier Benchmark (`E26–E28`):** Only **`~11–16` Colab Units** (preserving **`>415` Units** for future RLVR/fine-tuning experiments!).

---

## 5. License Red-Lines Summary for v11

- **Safe for Public MIT/Apache Pocket3D Repo:** `TRELLIS.2-4B` (MIT), `TripoSG` (MIT — *swap out `RMBG-1.4` & `diso`!*), `Hi3DGen` (MIT), `Direct3D-S2` (MIT), `Step1X-3D` (Apache-2.0), `PartCrafter` (MIT), `OmniPart` (MIT), `TreeMeshGPT` (MIT), `BPT` (MIT), `MeshAnythingV2` (MIT), `UniRig` (MIT), `img2threejs` (Apache-2.0), `open-3d-skills` (MIT), `cpp-3d-styles` (MIT).
- **Conditional / Non-Commercial Academic Only (Keep strictly optional / isolated):** `Hunyuan3D-2.1` (Community License excluding EU/UK/South Korea, `<1M MAU`), `PartField` (NVIDIA License), `Chord` (Ubisoft Research-Only Copyleft, gated), `RGB↔X` (Adobe Research Non-Commercial), `Solv3R` weights (NVIDIA Research-Only), `Lemo-Opuscar` `STYLE.md` (`CC BY-NC 4.0`).
