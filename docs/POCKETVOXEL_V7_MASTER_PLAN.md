# PocketVoxel v7 — Master Development Plan: Open-Vocabulary Stylized 3D via Resolution-Independent Primitive-to-Voxel Code on Apple Silicon M4 16 GB

> **Project:** Pocket3D (`CP412704 — Artificial Intelligence Workshop II`, KKU 2026s2)
> **Hardware Target:** MacBook Air M4 16 GB Unified Memory (100% Local Offline Inference on `/Volumes/A/AI Workshop II`, zero internal SSD bloat)
> **Cloud Training Budget:** Google Colab Pro (`A100 40/80 GB` / `L4 24 GB`, estimated **~18–26 Compute Units** total across SFT + GRPO)
> **Status:** Research + Empirical High-Resolution M4 Benchmarks (`32³ / 64³ / 128³ / 256³ / 384³`) **COMPLETE** — Awaiting User Sign-Off to Launch Implementation!

---

## 1. Strategic Pivot Rationale (Why PocketVoxel v7 Solves Every Prior Bottleneck)

Across Phases 1–10 (`E01–E07`) and Phase 11 v6 experiments, we empirically proved two hard physical limits on a 16 GB laptop:
1. **Smooth Continuous CAD (`sand3d / p3d_kit`) on 7B LLMs** excels at in-distribution rigid industrial products (`4/5` at `C=1.000` on Leica Camera, Desk Lamp, Pokéball, Ultra Ball) — **but breaks on open-vocabulary organic shapes and living creatures** (`Violin` hit 900s timeout; cats/dinosaurs/characters cannot be authored from continuous spline/loft math by a 7B model).
2. **Single-View Local Mesh + UV Projection (`Hunyuan3D-2mini + Screened Poisson`)** excels at uniform-material organic silhouettes (`Violin 8.9/10`), **but degrades multi-zone colored toys** (`Ultra Ball`, `Master Ball`) into "front stickers with blurred backs" because Mac 16 GB cannot run CUDA multi-view texture diffusion (`Hunyuan3D-2.1 Paint` / `TRELLIS.2`).

**User's Breakthrough Design Insight:**
> Define a **Signature Stylized 3D Art Style** (*Beveled MagicaVoxel / Lego / Teardown Voxel-Craft*) where **ANY object or living creature in the universe** (animals, dragons, instruments, vehicles, toys, weapons, characters, furniture) is represented in one clean, unified, symmetric geometric code language — trading unnecessary photorealistic surface curves for **100% open-vocabulary recognizability, crisp 360° solid geometry, zero blurred backs, and instant live sliders**!

---

## 2. Literature & Open-Source GitHub Survey (2024–2026)

| Paper / Project | Venue / Year | GitHub / HuggingFace | Core Mechanism | What PocketVoxel v7 Adopts (and Why) |
| :--- | :--- | :--- | :--- | :--- |
| **BrickGPT (LegoGPT)** *(CMU)* | **ICCV 2025 Best Paper (Marr Prize)** | `AvaLovelace1/BrickGPT` · HF `AvaLovelace/StableText2Brick` | Autoregressive LLM (`Llama-3.2-1B` LoRA) generates `20³` LEGO bricks bottom-up + **Physics-Aware Rollback** on `47K` stable structures (`28K` objects) | Proves small LLMs (`1B–7B`) excel at structured block assembly with **verifier-guided rollback**! We generalize beyond `20³` single-color ShapeNet bricks to **full-color `64³–128³` open-vocabulary objects + creatures**. |
| **SuperDec** *(ETH/Stanford)* | **ICCV 2025 Oral** | `elisabettafedele/superdec` | Feed-forward transformer decomposes arbitrary 3D point clouds into **compact Superquadric primitives** (`12–30` primitives/object) + optional LM refinement (pretrained checkpoints open!) | **KEY DATASET ENGINE!** Lets us auto-distill **5,000+ diverse Objaverse `.glb` meshes** (cats, dogs, dragons, cars, guitars, toys, furniture) into compact `15–35`-line analytical primitive code automatically! |
| **SuperFit** *(Adobe Research)* | **CVPR 2026 Oral** | `BardOfCodes/superfit` | Residual Primitive Fitting (**ResFit**) using SuperFrusta, cuboids & superquadrics on *Part-Objaverse* & *Toys4K* (precomputed assemblies on HF!) | Validates **residual iterative fitting** (fit major body first, then residual ears/legs/details) + `SuperFrusta` (`cone`/tapered limbs) for creatures & organic objects! |
| **PrimitiveAnything** *(Tencent + Tsinghua)* | **SIGGRAPH 2025** | `PrimitiveAnything/PrimitiveAnything` · HF `hyz317/PrimitiveAnything` | Auto-regressive primitive assembly transformer (`cube, sphere, cylinder, cone`) with **ambiguity-free parameterization** trained on human-crafted abstractions | Adopts **ambiguity-free primitive parameterization** + provides open `hyz317/PrimitiveAnything` demo/test assemblies for evaluation & SFT enrichment! |
| **ShapeLLM-Omni** | **NeurIPS 2025 Spotlight** | `JAMESYJL/ShapeLLM-Omni` | `Qwen2.5-VL-7B` + 3D-VQVAE compressing **`64³` voxels → `1,024` discrete tokens** (`3D-Alpaca` dataset) | Confirms **`64³`** as a major 3D-LLM structural sweet spot — but its raw VQ-VAE outputs uncolored clay (`24 GB VRAM` FP16, zero sliders). Our **Analytic Code-to-Voxel** beats it on M4 16 GB with **full color, `64³–128³`, live sliders, and `~5.2 GiB` RAM**. |
| **TRELLIS.2 & SparseFlex (TripoSF)** | **2025–2026** | `microsoft/TRELLIS.2` · `VAST-AI-Research/TripoSF` | Sparse O-Voxel / FlexiCubes (`512³–1536³`, CUDA `spconv` + `nvdiffrast`, `24+ GB VRAM`) | Shows why neural `512³–1024³` requires CUDA sparse convs (incompatible with Mac 16 GB); inspires our **CPU Sparse Exposed-Face Culling + 2D Greedy Quad Meshing** (`navis-org/sparse-cubes`). |
| **LL3M & VoxelCodeBench** | **2025–2026** | `threedle/ll3m` · `VoxelCodeBench` · `gfodor/text2vox` | Multi-agent LLM Python 3D code-writing + automated visual screenshot verification loops | Reinforces our existing **`WePM-4B` Visual Critic + Self-Repair Loop** paradigm! |

---

## 3. Core Architectural Breakthrough: Resolution-Independent `PocketVoxel` DSL

Instead of making the 7B LLM emit `300–1,500` raw voxel cubes (which fails above `24³` due to Attention Drift and $O(N^2)$ token explosion), we **completely decouple LLM Code Length from Output Voxel Resolution**:

1. **Compact Symmetric Primitive DSL (`15–35` lines, `~350–700 tokens`, `~15–25s` on M4!):**
   - Canonical normalized coordinates: `X ∈ [-1, +1]` (left/right), `Y ∈ [-1, +1]` (`-Y` = front), `Z ∈ [0, 2]` (bottom rests on `Z=0`).
   - Universal primitives (`src/voxel_3d/pocket_voxel.py`):
     - `v.superquadric(c, r, color, e1, e2, rot, sym, mode)` (smoothly spans box / rounded box / cylinder / ellipsoid / diamond!)
     - `v.sphere(...)`, `v.ellipsoid(...)`, `v.box(...)`, `v.cyl(...)`, `v.cone(...)`, `v.tube(points, r, ...)`
     - **`sym=True`**: mathematically mirrors `X → -X` in 1 line → **100% bilateral symmetry guaranteed, zero drift, ~45% fewer tokens!**
     - **`mode="add" | "cut" | "paint"`**: supports crisp 3D grooves/sockets (`cut`) and flush 360° surface stripes/logos/eyes (`paint`)!
2. **Resolution Slider (`32³ / 64³ / 128³ / 256³`) with Sparse Exposed-Face Culling + 2D Greedy Quad Merging:**
   - The **exact same 25-line Python script** generated by the 7B LLM compiles instantaneously into ANY resolution on M4 CPU (`0.03s` at `64³`, `0.15–0.22s` at `128³`, `0.9–1.3s` at `256³`!), exporting linear-color-calibrated PBR `.glb` + ray-traced `ShaderNodeBevel` Cycles studio renders!

---

## 4. Empirical MacBook Air M4 High-Resolution Benchmark (`32³ → 384³`)

Measured live on this exact MacBook Air M4 16 GB (`src/voxel_3d/pocket_voxel.py`, pure NumPy CPU, zero GPU):

| Target Object | Res | Build Time | Triangles (After 2D Greedy Merge) | `.glb` Size | Peak RAM | Visual QA Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Master Ball** *(24-line DSL)* | `32³` | `0.02s` | `3,458` | `0.15 MB` | `0.10 GiB` | Chunky retro toy; `'M'` jagged |
| **Master Ball** *(24-line DSL)* | **`64³`** | **`0.05s`** | **`13,472`** | **`0.57 MB`** | **`0.10 GiB`** | **Crisp classic MagicaVoxel / Lego; clear groove & `'M'`** |
| **Master Ball** *(24-line DSL)* | **`128³`** | **`0.22s`** | **`51,488`** | **`2.16 MB`** | **`0.15 GiB`** | **#1 HERO SWEET SPOT! Razor-sharp 360° `'M'`, bezel & pads** |
| **Master Ball** *(24-line DSL)* | `256³` | `1.31s` | `197,832` | `8.30 MB` | `0.56 GiB` | Voxel identity disappears; looks like matte clay sphere |
| **Master Ball** *(Stress Probe)* | `384³` | `4.05s` | `443,578` | `18.61 MB` | `1.74 GiB` | Runs cleanly on M4, but 0% voxel charm & heavy for WebGL |
| **Orange Cat** *(26-line DSL)* | `32³` | `0.01s` | `2,382` | `0.10 MB` | `0.56 GiB` | Cute silhouette; eyes/cheeks slightly muddy |
| **Orange Cat** *(26-line DSL)* | **`64³`** | **`0.03s`** | **`9,278`** | **`0.39 MB`** | **`0.56 GiB`** | **Huge charm spike! Eyes, pupils, stripes, paws all pop!** |
| **Orange Cat** *(26-line DSL)* | **`128³`** | **`0.15s`** | **`34,946`** | **`1.47 MB`** | **`0.56 GiB`** | **Super crisp micro-voxel creature, 100% symmetric 360°** |
| **Orange Cat** *(26-line DSL)* | `256³` | `0.92s` | `136,918` | `5.75 MB` | `0.57 GiB` | Diminishing returns: exposes raw CSG joins without voxel charm |
| **Dinosaur** *(Objaverse Real)* | `64³ / 128³ / 256³` | `0.06 / 0.15 / 0.75s` | `1.4k / 5.5k / 22.4k` | `0.06 / 0.23 / 0.94 MB` | `1.74 GiB` | `64³` cute, **`128³` sculptural winner**, `256³` shows contour ribbing |
| **Motorcycle** *(Objaverse Real)* | `64³ / 128³ / 256³` | `0.16 / 0.35 / 1.47s` | `4.6k / 35.8k / 203.8k` | `0.19 / 1.50 / 8.55 MB` | `1.74 GiB` | **`64³` cleanest**; `256³` exposes non-watertight Swiss-cheese pits |

### Key Recommendation from Empirical Evidence
- **Default Hero Resolution:** **`128³` (`0.15–0.35s`, `0.2–2.2 MB`)** — best visual clarity + unmistakable micro-voxel style + fast WebGL!
- **Instant Live-Slider / Classic Voxel Mode:** **`64³` (`0.03–0.05s`, `<0.6 MB`)** — instantaneous live dragging (~40 ms!) & classic bold MagicaVoxel/*Teardown* aesthetic!
- **Optional Ultra-Fine Export Toggle (`256³`):** Keep as a **1-click Export Resolution selector** in Live Studio (since the exact same 25-line code supports it in `~1s`!), while defaulting the viewport to **`64³` (fast) / `128³` (hero)**!

---

## 5. Dual-Model Role Confirmation (Keeping `WePM-4B` + `7B Coder` Together!)

| Model | Quantization & RAM on M4 | Role in PocketVoxel v7 |
| :--- | :--- | :--- |
| **`WePM-4B` (`PocketVoxel-Architect-4B`)** | 8-bit MLX (`~6.2 GiB`, or 4-bit `~4.2 GiB`) | **(1) Vision Eye:** Inspects uploaded 2D images + extracts color palette -> structured Part Blueprint; **(2) Mode E (256-d):** Neural RAG over distilled PocketVoxel library + 4-view visual similarity; **(3) Mode J:** Quality Audit & Self-Repair Critic! |
| **`Qwen2.5-Coder-7B` (`PocketVoxel-Coder-7B-v7`)** | 4-bit Base + **Lossless BF16 Runtime MLX LoRA** (`err/delta = 0.000%`, `~5.2 GiB`) | **Code Synthesizer:** Translates Thai/English prompt (or `WePM-4B` Blueprint) into **15–35 line symmetric `PocketVoxel` Python code** (`~15–25s` on M4!) + repairs errors from deterministic Verifier & Visual Critic! |

*(Note: Both models stay strictly within 16 GB unified memory via sequential stage unloading, and `Hunyuan3D` / `TripoSR` remain cleanly archived as Phase 7 scientific baselines—no longer polluting Live Studio's default generation quality!)*

---

## 6. Full 4-Stage Implementation Roadmap

### Stage 1 — Automated Open-Vocabulary Dataset Distillation (`0` Colab Units · Local M4 + Optional Colab Batch)
- **Goal:** Build **`PocketVoxel-5K` (`3,500–5,000` verified, multi-color, 360°-solid, open-vocabulary `(Caption + 4-View Render) → PocketVoxel Python Code` pairs)** covering **100+ diverse categories** (animals/creatures, fantasy/dragons, musical instruments, vehicles, toys/collectibles, weapons, food, plants, electronics, furniture)!
- **3 Clean Data Sources (Zero Manual 31-Archetype Bottleneck!):**
  1. **Automated `SuperDec` / Residual Superquadric Distillation on Objaverse+Cap3D (`~2,500–3,500` assets):**
     - Pre-filter clean Objaverse `.glb` objects (watertight / largest connected component / no ground planes / clean Cap3D captions across animals, creatures, vehicles, instruments, weapons, toys, furniture).
     - Fit **`12–30` Superquadrics + Tapered Frusta (`SuperDec` / PyTorch MPS ResFit)** per mesh + sample exact calibrated sRGB color per primitive from Blender-baked surface colors + enforce automatic X-symmetry detection (`sym=True`)!
     - Auto-verify every distilled script: compiles in `PocketVoxel(res=64)`, `1` connected 3D component (0 floating voxels!), Chamfer/IoU `>= 0.72` vs original Objaverse mesh!
  2. **Precomputed `SuperFit` (`BardOfCodes/superfit` HF) & `PrimitiveAnything` (`hyz317/PrimitiveAnything` HF) Assemblies (`~1,000` assets):**
     - Convert open human-crafted primitive assemblies directly into `PocketVoxel` Python syntax (with exact colors & bilingual EN/TH captions!).
  3. **High-Craft Iconic & Self-Repair Pairs (`~500` examples):**
     - Clean multi-part stylized showcases (Master Ball, Ultra Ball, Pokéball, Cat, Dragon, Violin, Camera, Swords, Houses) + **Broken/Detached/Monochrome → Fixed** repair pairs so GRPO/SFT cures every failure mode cleanly!

### Stage 2 — Colab Pro Dual Fine-Tuning: SFT + Verifiable On-Policy GRPO-RLVR (`~18–26` Compute Units)
- **Stage 2A — Clean SFT (`PocketVoxel-Coder-7B-v7-SFT`, A100 ~45 min, ~8–10 Units):**
  - Base: `Qwen/Qwen2.5-Coder-7B-Instruct` with `rsLoRA r=32, alpha=64` (BF16).
  - Compact `PocketVoxel` system prompt (`~350` tokens), assistant-only loss, trained on `PocketVoxel-5K` (EN + TH bilingual prompts + Blueprint→Code + Repair pairs).
  - Syncs BF16 LoRA adapter atomically to Google Drive every epoch!
- **Stage 2B — On-Policy Multi-Objective GRPO-RLVR (`PocketVoxel-Coder-7B-v7-GRPO`, A100 ~50 min, ~10–14 Units):**
  - `G=4` on-policy rollouts per prompt evaluated **live in `< 0.08s` per rollout** inside pure-NumPy `PocketVoxel(res=64)` (10× faster than Blender `bpy` rollouts!!):
    $$R_{\text{voxel}} = 0.15\,R_{\text{compile}} + 0.25\,R_{\text{connected}} + 0.20\,R_{\text{color\_diversity}} + 0.25\,R_{\text{vis\_256d}} + 0.15\,R_{\text{silhouette\_richness}}$$
  - Includes **BrickGPT-style validity/connectivity checks** (0 disconnected floating islands, 0 degenerate thin boxes, multi-color fidelity, balanced 3D proportions)!
- *(Optional Stage 2C — `WePM-4B` Vision Blueprint Refresh if needed, ~4–6 Units on L4, with 0% `#888888` poisoning!)*

### Stage 3 — Deploy 100% Locally on MacBook Air M4 + Live Studio v7 (`0` Colab Units)
- Load `PocketVoxel-Coder-7B-v7-GRPO` via **Lossless Runtime BF16 MLX LoRA** (`err/delta = 0.000%`, `~5.2 GiB` RAM) alongside `WePM-4B` (`Mode E/G/J`).
- Add **`PocketVoxel Studio`** directly into Live Studio (`http://127.0.0.1:8765/`):
  - **Live Resolution Switcher:** `32³` (Retro Lego) · **`64³`** (Fast Live Sliders ~40ms) · **`128³`** (Hero Showcase ~200ms) · `256³` (Ultra-Fine Export ~1.0s)!
  - **Live Color Pickers & Proportion Sliders** auto-extracted from the 25-line Python script!
  - **Dual-Style Mode:** Users can switch cleanly between **`PocketVoxel v7 (Any Object / Creature)`** and **`Track A v5 Smooth CAD (Exact-mm Industrial Products)`**!

### Stage 4 — Formal Open-Vocabulary Evaluation (`E08`) & Academic Showcase Update (`0` Colab Units)
- Benchmark **`PocketVoxel-v7-SFT` vs `PocketVoxel-v7-GRPO` vs Untuned 7B vs Track A v5 Smooth CAD** on a **20-Object Strictly Held-Out Open-Vocabulary Suite** spanning **5 unseen domains**:
  - 4 Living Creatures (Cat, Penguin, Dragon, Owl)
  - 4 Musical Instruments / Organic (Violin, Acoustic Guitar, Trumpet, Mushroom)
  - 4 Collectibles / Toys (Master Ball, Great Ball, Rubber Duck, Mech Robot)
  - 4 Vehicles / Weapons (Retro Car, Biplane, Pixel Sword, Medieval Shield)
  - 4 Everyday Objects (Vintage Camera, Espresso Machine, Bonsai Tree, Castle Tower)
- Measure Compile %, 3D Connectivity %, Color Audit %, `WePM-4B Mode E` 4-View Visual Sim, `Mode J P(Accurate)`, Human/Visual Quality Audit, Latency (`s`), and `.glb` Size (`MB`) -> publish `docs/experiments/E08_pocketvoxel_v7.md`, update `results/metrics.json`, Showcase v3, and Obsidian!

---

## 7. Honest Risk Assessment & Mitigations

| Risk | Likelihood | Concrete Mitigation |
| :--- | :---: | :--- |
| Objaverse raw meshes have ground planes, bad rotation, or missing textures | High | Pre-filter with largest-component check, aspect/flat-plane rejection, and Blender PBR color bake before SuperDec/ResFit fitting. |
| Primitive fitting (`15–35` superquadrics) misses tiny fine details (e.g., thin guitar strings) | Medium | Add dedicated thin `v.tube(...)` / `v.paint(...)` detail pass for high-contrast color markings & thin structures; set realistic stylized expectations (Lego/MagicaVoxel aesthetic). |
| `7B` generates disconnected floating limbs on novel creatures | Medium | Enforce `sym=True` + deterministic 3D 6-neighbor connected-component check inside GRPO reward (`0.25 * R_connected`) + instant local repair loop! |
| Smooth-surface `256³` loses voxel aesthetic | Confirmed | Default viewport to **`128³` (Hero)** and **`64³` (Fast/Classic)**, keeping `256³` as an optional export toggle. |
