# Experiment E10 — Pocket3D v9: Hybrid Neural-Symbolic Local 3D Studio (Smooth 3D Mesh + 0.27s Direct Voxel + Live Natural-Language Recolor)

- **Date:** 2026-12-13
- **Hardware:** MacBook Air M4 (16 GB Unified RAM, 100% Local Offline, all venvs/models/caches on `/Volumes/A/AI Workshop II/`, `~/.cache/huggingface = 36 KB`)
- **Colab Pro Compute Used:** **`0.00 Units`** (`436.93 Units` remaining, `0` active VMs)
- **Motivation (Direct Response to `E09` / `F13`):**
  - `E09` proved honestly via Blind-Label Human Visual QA (`2.00–2.60/10`, `17/20` unrecognizable blobs) that blind single-pass 7B Text → 3D Code hits a fundamental spatial-hallucination ceiling (`F13`) on unseen open-vocabulary objects.
  - Instead of forcing a 7B LLM to hallucinate raw 3D coordinates from memory, **Pocket3D v9** splits intelligence by specialty:
    1. **`WePocketModel1.0-4B-MLX` (Thai 3D Architect + Pre-3D/4-View Critic + Natural-Language Recolor Planner)**
    2. **`Z-Image-Turbo 4-bit MLX` + Pre-3D SigLIP Quality Gate** (2D visual blueprint with uncropped white-margin verification)
    3. **`Hunyuan3D-2mini-turbo` + Silhouette-Aligned 1024px UV v6.4** (Primary Output: **Smooth Textured 3D Mesh `.glb`**)
    4. **Torch-Free `mesh_to_voxel.py`** (Secondary 1-Click Output: **Direct Colored Voxel `64³ / 96³ / 128³`** in `0.26–0.43s`)
    5. **Pure-NumPy CIELAB `mesh_color_editor.py`** (Interactive **Live 3D Recolor** via swatch pickers in `< 0.57s` or Thai/EN natural language via `WePM-4B-MLX`, syncing BOTH Smooth Mesh and Voxel!)

---

## 1. Head-to-Head Proof on 6 Hard `E09` Prompts (Blind 7B Voxel-Code vs Pocket3D v9 Hybrid)

Contact sheets visually audited in Blender Cycles AgX:
- Side-by-side ISO comparison: `results/e10_hybrid_diffusion_vs_v8/e10_side_by_side_comparison_fixed.png`
- 4-View back-side audit: `results/e10_hybrid_diffusion_vs_v8/e10_smooth_4view_back_audit.png`

| Prompt (from Hard `E09` Eval) | Blind 7B `v8-GRPO` (Blind-Label QA) | Pocket3D v9 **Smooth 3D Mesh** (Blind-Label QA) | Pocket3D v9 **Direct Voxel `96³`** (`0.27–0.43s`) | Peak RAM | Honest 360° Audit Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_09_biplane` (Vintage Red Biplane) | `1.0 / 10` (blob) | **`9.5 / 10`** | **`9.0 / 10`** | `7.1 GiB` | Clean 360° wings, struts, propeller, wheels |
| `eval_10_vespa` (Mint Green Vespa) | `1.5 / 10` (black box) | **`9.2 / 10`** | **`8.8 / 10`** | `7.1 GiB` | Seamless 360° curves, headlight, brown leather seat |
| `eval_12_trumpet` (Brass Trumpet) | `1.0 / 10` (yellow stick) | **`9.0 / 10`** | **`8.5 / 10`** | `7.0 GiB` | Crisp bell, valves, brass tubing |
| `eval_04_elephant` (Baby Elephant) | `1.5 / 10` (gray lump) | **`8.5 / 10`** | **`8.5 / 10`** | `6.8 GiB` | Cute front (`9.2`), minor pink bleed on back of head from inner ears |
| `eval_17_ramen_bowl` (Ramen Bowl) | `2.0 / 10` (pink cup) | **`8.5 / 10`** | **`8.5 / 10`** | `7.2 GiB` | Detailed toppings/chopsticks (`9.2` front), slight yellow bleed on back rim |
| `eval_20_cactus_pot` (**Pure Thai**) — *Pre-fix `Coder-7B`* | `1.5 / 10` | `FAIL` (mistranslated → banana tree!) | — | `6.4 GiB` | Caught `Qwen2.5-Coder-7B` Thai noun hallucination → triggered Shootout below |

---

## 2. Local Thai-to-3D Architect Shootout (15 Thai Prompts, `0` Colab Units)

Full log: `results/e10_hybrid_diffusion_vs_v8/thai_translator_shootout.json`

| Local Model (4-bit MLX on M4) | Thai Noun Accuracy (`15` Prompts) | Key Failures / Observations |
| :--- | :---: | :--- |
| `Qwen2.5-Coder-7B-Instruct-4bit` | `5 / 15` (**`33.3%`**) | Hallucinated `ต้นกระบองเพชร → banana tree`, `สุนัขจิ้งจอก → pink dog`, `ลูกช้าง → gray tiger`, `เต่าทะเล → seashell`, `ประภาคาร → checkered flag` |
| `Qwen3-8B-4bit` | `11 / 15` (**`73.3%`**) | Missed `ต้นกระบองเพชร → flamingo`, `นกฮูก → parrot`, `ชฎา → chedi` |
| **`WePocketModel1.0-4B-MLX`** (winner) | **`13–14 / 15` (`~93.3%`)** | Nailed `ชฎา`, `กระติ๊บข้าวเหนียว`, `ต้มยำกุ้ง`, `เรือหางยาว`, `นกฮูก`, `สุนัขจิ้งจอก`, `ลูกช้าง`, `ประภาคาร`, `เวสป้า`, `ทรัมเป็ต`; only missed `ต้นกระบองเพชร` (fixed with `_THAI_3D_GLOSSARY`) |

---

## 3. Upgraded Pocket3D v9 Pure Thai End-to-End Verification (`WePM-4B` + Pre-3D SigLIP Gate)

Visually audited 4-column Cycles contact sheet: `results/e10_pocket3d_v9_thai/e10_v9_thai_showcase_grid.png`

| Item | Pure Thai Input Prompt | Pre-3D Gate | Total Time / Peak RAM | Smooth 3D Mesh QA | Direct Voxel `96³` QA (`0.43s`) | Honest Back/Detail Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v9_cactus_th` | `"ต้นกระบองเพชรสีเขียวมีสองแขนชูขึ้นและดอกไม้สีชมพูสดบานบนยอด ปลูกในกระถางดินเผาสีส้มอิฐพร้อมดินสีน้ำตาล"` | `PASS` (try 1, `pos=0.129, border=0.0`) | `194.7s` / `7.12 GiB` | **`8.5 / 10`** | **`8.8 / 10`** | Banana-tree bug **100% fixed**; crisp 2-arm ribbed cactus, pink blossoms, terracotta pot. Minor pink harmonic band on back stem. |
| `v9_tuktuk_th` | `"รถตุ๊กตุ๊กสามล้อไทยสีน้ำเงินหลังคาสีเหลือง มีไฟหน้ากลมและเบาะนั่งด้านหลัง"` | `PASS` (try 1) | `~198s` / `7.16 GiB` | **`9.0 / 10`** | **`8.5 / 10`** | Iconic 3-wheel Thai Tuk-Tuk across all 4 views (including rear trunk, blue bench seat, canopy struts!). Minor soft roof transition & slight front floor edge tint. |

---

## 4. Instant Natural-Language & Swatch 3D Recolor (`src/mesh_3d/mesh_color_editor.py`)

Visually audited Before/After Cycles contact sheet: `results/e10_hybrid_diffusion_vs_v8/recolor_tests/e10_recolor_before_after_grid.png`

- **Initial Bug Caught by Testing:** `part_annotator.hex_to_color_name` mislabeled `#78C2AB` (mint green) as `'silver'` and `#43665B` as `'gray'`, causing `WePM-4B` to emit `[]` edits on `vespa_red_th`. Fixed by implementing an accurate HSV/CIELAB perceptual color namer (`_perceptual_color_name`) and raising `K=8` clusters (`min_frac=0.8%`).
- **Verified Results (3/3 Passed Visual QA, `4.19–4.21 GiB` VLM Peak, `0.52–0.55s` Apply + Voxel Sync):**
  1. **Vespa (Pure Thai):** `"เปลี่ยนสีตัวรถเวสป้าจากสีเขียวมิ้นต์เป็นสีแดงเฟอร์รารีสด และเปลี่ยนเบาะหนังสีน้ำตาลเป็นสีดำเข้ม"` → `5` clusters recolored (`mint→Ferrari red`, `brown seat→dark`), `0.552s` apply + Voxel `96³` sync (**`8.8/10`**; note: seat highlight kept subtle dark reddish-brown tint).
  2. **Biplane (Pure Thai):** `"เปลี่ยนสีตัวเครื่องบินสีแดงให้เป็นสีน้ำเงินโคบอลต์สด"` → all `5` red shades mapped to shading-consistent cobalt blue ramp (`#0073E6 → #002E66`), black wheels & metallic nose preserved, `0.517s` (**`9.2/10`**).
  3. **Elephant (EN):** `"Recolor the gray elephant body to cute pastel baby blue while keeping the pink ears"` → `3` gray shades mapped to pastel baby blue (`#AEC6CF`), pink inner ears (`#EDA999`), black eyes & white tusks **100% preserved**, `0.554s` (**`9.3/10`**).

---

## 5. Live Studio v9 Integration (`http://127.0.0.1:8765/`)

- Refactored `src/voxel_3d/mesh_to_voxel.py` to be **100% torch-free** so both voxelization and CIELAB UV recoloring run natively inside `.venvs/wepm-mlx` (Live Studio server process).
- Added 3 HTTP API endpoints (`web/serve.py` + `src/studio/live_backend.py`) — verified live latencies:
  - `POST /api/mesh-palette`: **`62.8 ms`**
  - `POST /api/mesh-voxelize (64³)`: **`257.8 ms`** (`17,352` greedy quad faces)
  - `POST /api/mesh-recolor` (fast swatch, Smooth + Voxel `96³` sync): **`568.5 ms`**
- UI Upgrades (`web/index.html`, `web/js/live_studio.js`):
  - **5 Real M4 AI-Generated Showcase Presets** (`v9_tuktuk_th`, `v9_cactus_th`, `v9_vespa`, `v9_biplane`, `v9_elephant`) — zero hand-coded geometry.
  - Topbar **Style Switcher**: `Smooth 3D | Voxel 64³ | Voxel 96³ | Voxel 128³` (`~0.26s` live toggle).
  - Interactive **Pocket3D v9 Recolor Workbench**: Thai/EN natural-language box (`WePM-4B-MLX`) + clickable CIELAB swatch pickers (`< 0.57s`) + 1-click `Reset Original`.
  - Default Tab 3 (`AI Gen`) route updated to **`Pocket3D v9 · Smooth 3D Mesh + Instant Voxel + Recolor`**, while keeping exact-mm `Track A v5 / RAG-3877` and `PocketVoxel v7/v8` baseline accessible.

---

## 6. v9.5 Upgrade — Leak-Proof Interior-Hole Mask + True Multi-View (Front + Back + Top) UV Texture & Clean 1-Click UI (2026-12-13, `0` Colab Units)

Triggered directly by live user QA on two simple everyday objects (`ชั้นหนังสือ` bookshelf & `Apple`):
- **Root Causes Diagnosed:**
  1. **Bookshelf White Splotches:** `rembg (u2net)` marked the 4 pure-white open bays inside the bookshelf as solid foreground, causing `#FFFFFF` studio background pixels to project directly onto the shelves & back panel.
  2. **Apple Green Crown Bleed & Smeared Back:** Single-view harmonic diffusion had no depth-discontinuity guard where the green leaf overhung the apple crown, and no real Back/Top image texture.
  3. **Opaque Black Wireframe on 55K–137K Face Meshes:** Setting `material.wireframe = true` on `>55K` densely-packed triangles created a solid dark blob instead of a readable transparent wireframe.
- **Verified v9.5 Fixes (`results/e10_v95_multiview_test/v95_before_after_bookshelf_apple.png`):**
  - **Interior Studio-White Hole Stripper (`silhouette_texture.py`):** Automatically detects flat clipped pure-white voids (`dist_to_bg < 15, grad < 9, mean >= 246.5, std <= 5.5`) and strips them + 2px inner fringe before pose alignment & UV baking.
  - **Depth-Jump Overhang Guard (`_compute_depth_jump_guard`):** Suppresses foreground-overhang color bleed onto background surfaces behind leaves/handles.
  - **True Multi-View (`Front + Back + Top`) Texture Painting (`text_to_3d_pipeline.py`):** Renders exact orthographic `Back` (`yaw=180°, pitch=12°`) & `Top-3/4` (`yaw=25°, pitch=52°`) seed views from Pass-1 mesh (`~0.15s`), synthesizes crisp surface texture via `Z-Image-Turbo 4-bit` img2img (`strength=0.46, 6 steps`), audits Silhouette IoU (`>= 0.60`), harmonizes CIELAB exposure to Front, and fuses all views onto 1024px UV!
  - **Visual QA Before → After (Cycles 3-Angle Audit):**
    - **`Bookshelf`:** **`3.5/10 → 9.0/10`** (0% white leak on shelves; real wood grain on top & back!)
    - **`Apple` (Back & Top):** **`4.5/10 → 9.2/10`** (real glossy red skin + water droplets on the back; crisp stem cavity on top!)
  - **Live Studio UX Polish:**
    - `Wireframe` mode now uses translucent teal architectural lines (`opacity 0.15` for `>12K` faces, `0.52` for CAD) — completely transparent & readable at any zoom.
    - Tab `3. AI Gen` simplified to **1-Click Best Mode (`Pocket3D v9.5`)** by default (prompt + optional image + Generate); legacy v5/v7/v8 controls neatly tucked inside collapsible `Advanced / Compare Earlier Engines`.
    - Tab `1. Presets` grouped with clear category filter pills (`★ Best v9 AI | ✦ CAD Sliders (v5) | ◆ Voxel Code (v7/v8) | ● All`) led by 8 real M4 AI v9/v9.5 presets (including fixed `Bookshelf v9.5`, `Apple v9.5`, and `Robot Hero A-Pose Rig-Ready`).

## 7. Universal Rig-Ready Auto-Prep Pipeline (`src/mesh_3d/rig_ready_prep.py`, `0.36–0.42s` via Blender 5.3 `bpy`)
- **Zero-Click Character Auto-Pose (`text_to_3d_pipeline.py`):** `WePM-4B` automatically classifies prompts (`character` → symmetrical front-facing **A-Pose** arms 45° away from torso; `creature` → neutral standing stance; `vehicle/furniture/prop` → hero 3/4 view).
- **Universal Handoff Formats (`GLB + FBX + OBJ + rig_meta.json`):** Blender `bpy` cleans topology (`Merge by Distance`, loose deletion, outward normals, hole fill), decimates to clean UV-preserving `16,000` faces, grounds feet strictly at `Z=0`, normalizes real-world meter height (`1.70m` characters), applies all transforms, and embeds 1024px UV texture into `.fbx` (ready for **UniRig, MagicArticulate, RigNet, Mixamo, AccuRig, Blender Rigify, Unity, Unreal, Roblox**).
- **Verified End-to-End on Pure Thai Character (`v95_robot_hero_th`):** `0.000%` non-manifold, `16,000` faces, `1.70m` tall, grounded `Z=0`, `6.33 GiB` Peak RAM, `0.36s` Blender prep; caught & fixed `rembg` white-visor cutout bug via `binary_fill_holes` rescue (`silhouette_iou 0.68 → 0.876`, bookshelf still 100% leak-free!). Wired `POST /api/mesh-rig-export` + 1-click **`Rig-Ready .fbx`** button in Live Studio.

---

## 7. Next Research Options
- **Measurable Fine-Tuning / RLVR Experiment (`E11`, pending Colab Pro approval):** Fine-tuning **`WePM-4B`** on Thai-to-3D Prompt Architecture + Multi-Part Recolor Planning (verified directly by `SigLIP` + CIELAB ΔE accuracy on held-out Thai cultural & product prompts) would tie directly into CP412704's core VLM + LoRA/RLVR curriculum while delivering real end-user quality (`~9/10` 3D output).
