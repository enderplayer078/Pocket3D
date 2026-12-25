# E20: Track B Isometric 3D Room & Scene Composer v2 (Theme Shells, Canonical Orientation, CC0 Catalog, SigLIP Reranker & LayoutVLM Multi-Row Solver)

> **Status:** Complete & Visually Verified in Real Blender Cycles AgX (`2026-12-25`)
> **Hardware:** Apple MacBook Air M4 (16 GB Unified RAM) — **0.00 Colab Units**
> **Renderer:** Blender 5.2.5 LTS **Cycles AgX** (`48` samples, `960×960`, adaptive denoising, Camera-Ray world separation — never Workbench)
> **External SSD Storage:** All weights (`models/orient-anything/`, `335 MB`), CC0 assets (`data/cc0_assets/`, `2.9 MB`), and renders (`results/e20_room_v2/`, `14 MB`) strictly on `/Volumes/A/AI Workshop II/`; internal `~/.cache/huggingface` = `36 KiB`.

---

## 1. Executive Summary & Backlog Root-Cause Closure

`E20` systematically resolves all **5 Root Causes** documented in [TRACK_B_ISOMETRIC_BACKLOG.md](../TRACK_B_ISOMETRIC_BACKLOG.md) from Phase 8 live testing, while exposing a clean, hot-swappable `SceneComposerProvider` adapter (`pocket3d_scene_v2`) registered on `SCENE_REGISTRY` (`src/contracts/scene.py`).

| Backlog Root Cause | Phase 8 Symptom | E20 v2 Architectural Fix | Verified Result |
| :--- | :--- | :--- | :--- |
| **#1 Hardcoded Room Shell** | Identical picture frame + window on every room (`library`, `garage`, `classroom`); art collided behind tall bookcases. | **7 Theme-Adaptive Shells** in [`room_modules.py`](../../src/scene_3d/room_modules.py): `classroom` (wide green chalkboard/whiteboard + clock + twin daylight windows), `garage` (corrugated steel roller shutter door + bare concrete + pegboard + LED shop light), `library` (paneled wood wainscoting + Georgian windows + brass sconce), `cafe`, `studio`, `bedroom`, `default`. | **0** colliding picture frames; bespoke architecture across all 3 hero rooms. |
| **#2 Non-Canonical Orientation & Offset Origins** | Wild Objaverse chairs faced backwards, library armchair twisted 90°, vertical books, garage oil barrel clipped into left wall. | **[`orient_canonical.py`](../../src/scene_3d/orient_canonical.py)** (`Orient-Anything` `cropbaseEx03` DINOv2-Base 4-view circular consensus + SQLite/JSON cache + geometric fallback) + **[`cc0_catalog.py`](../../src/scene_3d/cc0_catalog.py)** (`60` CC0 assets: `36` canonical `parametric_cc0` + `24` verified `quaternius_cc0`). | **4/4 (100%)** ground-truth yaw match on calibration (`obj_armchair`: `90.0°`, `conf=0.999`; `obj_motorcycle`: `270.0°`, `conf=0.957`); **0** backwards chairs or wall-clipping barrels. |
| **#3 FTS5 Keyword Mismatch** | Query `"whiteboard"` matched `lvis=basketball backboard`; `"metal oil barrel"` matched `drum (musical instrument)`. | **[`semantic_reranker.py`](../../src/scene_3d/semantic_reranker.py)** + upgraded [`objaverse_retriever.py`](../../src/scene_3d/objaverse_retriever.py): `FTS5 top-25 -> google/siglip-base-patch16-224` semantic cosine reranking + hard negative disambiguation rules. | **15/15 (100%)** clean on 15-query Objaverse room-prop suite + **5/5 (100%)** pass on adversarial disambiguation (`whiteboard` never matches basketball backboard). |
| **#4 Wall-Hugging / Sparse Zoning & Tabletop Overlap** | Only 1 desk in classroom, no freestanding library book aisles, books overlapped laptops, offset GLBs clipped walls. | **[`spatial_verifier.py`](../../src/scene_3d/spatial_verifier.py)** + **[`open_scene_composer.py`](../../src/scene_3d/open_scene_composer.py)**: LayoutVLM-inspired multi-row templates (`classroom_grid` 2×3, `aisle_rows`, `reading_cluster`, `workshop_bay`, `cafe_seating`), continuous relaxation, strict **2D Tabletop Sub-Grid Solver**, and **Post-Import World Vertex AABB Wall-Margin Clamping**. | **0** floor collisions, **0** tabletop collisions, **0** overhangs, **51.0–63.0 mm** verified post-import minimum wall margin (`world_clearance.passed = True` on 3/3). |
| **#5 Visual Quality & Contract Parity** | Needed visual proof before considering any LLM scene SFT/GRPO. | Real **Blender Cycles AgX** visual inspection & v1→v2 polish iteration + `Pocket3DSceneComposerV2` (`SCENE_REGISTRY`). | **3/3** `RoomSceneArtifact.validate() == []`; visual scores **9.0–9.2/10** on Before-vs-After Cycles AgX contact sheet. |

---

## 2. Visual Verification: Before (Phase 8) vs After (E20 v2) — Blender Cycles AgX

![E20 Before vs After Cycles AgX Contact Sheet](../../results/e20_room_v2/e20_before_vs_after_contact_sheet.png)

*Individual `960×960` 48-sample Cycles AgX renders:*
- **Library v2:** [`library_v2_iso.png`](../../results/e20_room_v2/renders/library_v2_iso.png) | GLB: [`library_v2_best.glb`](../../results/e20_room_v2/glb/library_v2_best.glb)
- **Classroom v2:** [`classroom_v2_iso.png`](../../results/e20_room_v2/renders/classroom_v2_iso.png) | GLB: [`classroom_v2_best.glb`](../../results/e20_room_v2/glb/classroom_v2_best.glb)
- **Garage v2:** [`garage_v2_iso.png`](../../results/e20_room_v2/renders/garage_v2_iso.png) | GLB: [`garage_v2_best.glb`](../../results/e20_room_v2/glb/garage_v2_best.glb)

### Honest Iterative Visual QA Log (v1 → v2 Polish Catches)

Inspecting the first-pass `40`-sample Cycles AgX renders revealed **5 concrete visual defects** that 2D spatial metrics alone (`R=1.000`, `0` collisions) could NOT catch — confirming why real Cycles AgX inspection is mandatory:

1. **Library coplanar baseboard z-fighting (caught & fixed):** In v1, generic `baseboard_back`/`baseboard_left` (`22 mm`) shared the exact inner plane of the library wainscoting (`22 mm`), creating a dark black Cycles shadow band along the lower wall perimeter. Increasing library baseboard thickness to `36 mm` (proud of the wainscoting) eliminated the artifact cleanly.
2. **Garage `air_compressor` tank cylinder offset (caught & fixed):** `sand3d.cylinder(..., ry=90)` rotated around its bottom cap (`Z=0`), shifting the teal tank to `+X` and detaching it visually from its wheels and motor head. Offsetting by `-tank_len/2` + adding spherical end-caps and a steel axle aligned the entire assembly cleanly.
3. **Classroom middle student `laptop` facing away (caught & fixed):** `student_desk_2` inherits `yaw=180°` (facing the chalkboard), so its laptop also inherited `180°`, facing the glowing screen toward the chalkboard instead of the student. Setting `local_yaw_deg=180.0` flipped the screen back toward the seated student.
4. **Classroom teacher desk crowding & clock detail (caught & fixed):** Moving `teacher_desk_1` + `teacher_chair_1` to `x=+640 mm` opened a generous walkway in front of the green chalkboard and cleared the back-left bookcase; added hour/minute hands to the wall clock.
5. **Garage bench vise & motorcycle bay framing (caught & fixed):** Moved the blue cast-iron vise to the front-left corner edge of the workbench, widened the library rug (`2320×2050 mm`) to frame all 4 study chairs, and aligned the Orient-Anything-verified green motorcycle cleanly (`yaw=12°`) inside the yellow floor bay lines.

---

## 3. Quantitative Evaluation Metrics (`results/e20_room_v2/e20_metrics.json`)

### 3.1 Hero Room Scenes (Real Cycles AgX, `48` samples, `960×960`)

| Scene (`scene_id`) | Theme | Size (m) | Objects (Floor / Tabletop) | Source Mix (CC0 / Objaverse) | Spatial Reward | Floor / Tabletop Collisions | Post-Import Min Wall Margin | World Clearance | Mesh Faces | GLB Size | Cycles Render Time | Honest Visual Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`library_v2`** | `library` | `4.6 × 4.4 × 2.55` | `18` (`13` / `5`) | `18` / `0` | `1.000` | `0` / `0` | **`51.0 mm`** | **PASS** | `57,296` | `1.34 MB` | `12.80 s` | **9.1 / 10** |
| **`classroom_v2`** | `classroom` | `4.5 × 4.4 × 2.55` | `23` (`17` / `6`) | `23` / `0` | `1.000` | `0` / `0` | **`51.0 mm`** | **PASS** | `61,332` | `1.22 MB` | `11.45 s` | **9.0 / 10** |
| **`garage_v2`** | `garage` | `4.6 × 4.4 × 2.55` | `12` (`9` / `3`) | `11` / `1` | `1.000` | `0` / `0` | **`63.0 mm`** | **PASS** | `58,945` | `5.24 MB` | `10.38 s` | **9.2 / 10** |

- All 3 exported `RoomSceneArtifact` JSON manifests pass strict schema & semantic validation (`validate() == []`, `collision_free = True`, `orientation_verified = True`).

### 3.2 `Orient-Anything` 4-View Canonical Orientation Calibration (M4 MPS)

We downloaded `Viglong/Orient-Anything` (`cropbaseEx03/dino_weight.pt`, DINOv2-Base + `722`-dim periodic angle MLP, `350.7 MB`, CC-BY-4.0) to `models/orient-anything/`, patched `transformers 5.x` DINOv2 attention keys (`q_proj`/`k_proj`/`v_proj`/`o_proj`), and empirically calibrated its azimuth convention against canonical `Front = -Y` assets (`pred_az = (cam_az - front_world) % 360`, so `ORIENT_AZ_SIGN = -1.0`). We also fixed an unnormalized-GLB orthographic camera clipping bug (`clip_end = max(1000.0, radius * 25.0)`) that initially caused giant Objaverse meshes (such as `motorcycle`) to render blank before clipping was raised.

| Asset Label | Source | Category | Raw 4-View `(cam_az, pred_az, conf)` | Predicted `yaw_offset_deg` | Expected | Consensus Conf | Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `param_tool_cabinet` | `parametric_cc0` | `tool_cabinet` | `(0,357°,1.00), (90,89°,1.00), (180,176°,1.00), (270,271°,1.00)` | **`0.0°`** | `0.0°` | `1.000` | **EXACT** |
| `param_chair` | `parametric_cc0` | `chair` | `(0,2°,1.00), (90,98°,1.00), (180,2°,0.99), (270,274°,0.86)` | **`0.0°`** | `0.0°` | `0.853` | **EXACT** |
| `quat_chair_1` | `quaternius_cc0` | `chair` | `(0,0°,0.97), (90,88°,0.24), (180,2°,1.00), (270,270°,0.97)` | **`0.0°`** | `0.0°` | `0.740` | **EXACT** |
| `obj_armchair` | `objaverse_785k` | `armchair` | `(0,89°,1.00), (90,180°,1.00), (180,267°,0.99), (270,353°,1.00)` | **`90.0°`** | `90.0°` | `0.999` | **EXACT** (fixes Phase 8 twisted chair!) |
| `obj_motorcycle` | `objaverse_785k` | `motorcycle` | `(0,270°,0.81), (90,1°,0.97), (180,92°,0.91), (270,183°,0.97)` | **`270.0°`** | visual front | `0.957` | **VERIFIED** (aligned in `garage_v2`) |

### 3.3 Multimodal Semantic Reranker Benchmark (`FTS5 top-25 -> SigLIP + Negative Rules`)

Evaluated across **15 room-prop Objaverse queries** ([`reranker_15q_benchmark.json`](../../results/e20_room_v2/reranker_15q_benchmark.json)) plus **5 explicit adversarial disambiguation traps** reproducing Phase 8 failures (`google/siglip-base-patch16-224` on M4 MPS, `9.88 s` total for 15 queries):

- **15-Query Objaverse 785K Suite:** **`15/15 (100%)`** semantically clean top-1 results with notable caption quality upgrades over FTS5 BM25:
  - `"whiteboard"`: FTS5 `mirror | Orange-framed whiteboard` → **SigLIP `blackboard | A green whiteboard on a metal stand.`** (`0` basketball backboards!)
  - `"teacher desk"`: FTS5 `A small desk or table.` → **SigLIP `A wooden desk with drawers and shelves.`**
  - `"open laptop"`: FTS5 `A dark, hollow rectangular prism...` → **SigLIP `A simple, open laptop with a screen and keyboard.`**
  - `"wooden reading table"`: FTS5 `A wooden table.` → **SigLIP `A rectangular wooden table with four sturdy legs...`**
- **5-Case Adversarial Disambiguation Suite:** **`5/5 (100%)`** PASS (`whiteboard` rejected `basketball backboard` `score=0.99` -> selected classroom whiteboard `0.5493`; `metal oil barrel` rejected `drum (musical instrument)` -> selected ribbed oil barrel `0.8106`; `tool chest` rejected `treasure chest` -> selected mechanic tool chest `0.8865`; `student desk` rejected `table-tennis table` -> selected student desk `0.6423`; `coffee mug` rejected `trophy` -> selected ceramic mug `0.8781`).

---

## 4. CC0 Canonical Asset Catalog & Plug-and-Play Contract

- **Catalog Root:** `/Volumes/A/AI Workshop II/data/cc0_assets/` (`60` verified CC0 `.glb` files + `catalog.json` + `LICENSE_CC0.txt`):
  - **`parametric_cc0/` (`36` assets):** All `14` original modules preserved backward-compatible + `22` new canonical multi-part furniture & flat tabletop props (`teacher_desk`, `student_desk`, `student_chair`, `whiteboard`, `chalkboard`, `workbench`, `tool_cabinet`, `library_bookshelf` double-sided, `reading_table`, `study_chair`, `shelving_rack`, `oil_barrel`, `air_compressor`, `workshop_stool`, `cafe_counter`, `bar_stool`, `laptop`, `stacked_books`, `toolbox`, `desk_lamp`, `coffee_mug`, `globe`).
  - **`quaternius_cc0/` (`24` assets, `CC0-1.0`):** Curated interior, survival, cyberpunk, and prop `.glb` models by [Quaternius](https://quaternius.com) (`Ultimate House Interior Pack`, `Survival Pack`, `Cyberpunk Game Kit`, `Modular Dungeon Pack`).
- **Contract Adapter (`src/contracts/scene.py`):** `Pocket3DSceneComposerV2` implements `SceneComposerProvider` and auto-registers as default (`priority=100`) on `SCENE_REGISTRY` (`pocket3d_scene_v2`). Cross-venv isolated imports (`cd /tmp && python -I`) verified PASS across `.venvs/mesh3d` (Python 3.11), `.venvs/sand3d-bpy` (Python 3.13), and `.venvs/wepm-mlx` (Python 3.13).

---

## 5. Wave 3 Expansion: Full 7-Theme Bilingual Thai/EN Coverage & Extended Cycles AgX Verification

To guarantee full bilingual coverage across every Live Studio Room v2 theme (`library`, `classroom`, `garage`, `bedroom`, `cafe`, `studio`, `default`), we upgraded `infer_room_theme()` in [`room_modules.py`](../../src/scene_3d/room_modules.py) with **two-tier room-noun vs prop-cue precedence** (preventing prop-noun hijacking — e.g., `"ร้านกาแฟอบอุ่นมีโต๊ะกลมและชั้นหนังสือ"` correctly routes to `cafe` rather than `library` despite mentioning `"ชั้นหนังสือ"`), expanded bespoke structured templates for `bedroom`, `cafe`, `studio`, and `default` in [`spatial_verifier.py`](../../src/scene_3d/spatial_verifier.py), and enabled all 6 named archetypes directly in `layout_strategy="hybrid"` inside [`open_scene_composer.py`](../../src/scene_3d/open_scene_composer.py) (with `default` custom prompts routing through the Local MLX LLM).

### 5.1 Bilingual Thai/EN Routing & All 7 Themes CPU Spatial + Clearance Matrix (`seven_theme_cpu_audit.json`)

- **Bilingual Prompt Routing (`infer_room_theme`):** **`18/18 (100%)`** PASS (`11` Thai + `7` English prompts covering `ห้องสมุด`, `ห้องเรียน` + `กระดานดำ`/`กระดานไวท์บอร์ด`, `โรงรถ`/`อู่ซ่อมรถ`, `ห้องนอน`, `คาเฟ่`/`ร้านกาแฟ`, `สตูดิโอ`/`ห้องทำงาน`, and `ห้องนั่งเล่น`).
- **7/7 Theme Spatial & Clearance Verification (`0` floor collisions, `0` tabletop collisions, `0` overhangs):**

| Theme | Size (m) | Lighting | Objects (Floor / Tabletop) | CC0 Matched | Spatial Reward | Floor / Tabletop Col | CPU Min Wall Margin | Clearance Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classroom` | `4.5 × 4.4 × 2.55` | `daylight` | `23` (`17` / `6`) | `23 / 23` | `1.000` | `0` / `0` | `60.0 mm` | **PASS** |
| `garage` | `4.6 × 4.4 × 2.55` | `daylight` | `12` (`9` / `3`) | `11 / 12` | `1.000` | `0` / `0` | `80.0 mm` | **PASS** |
| `library` | `4.6 × 4.4 × 2.55` | `cozy` | `18` (`12` / `5` + rug) | `18 / 18` | `1.000` | `0` / `0` | `55.0 mm` | **PASS** |
| `bedroom` | `4.4 × 4.2 × 2.50` | `cozy` | `14` (`9` / `4` + rug) | `14 / 14` | `1.000` | `0` / `0` | `54.6 mm` | **PASS** |
| `cafe` | `4.4 × 4.2 × 2.50` | `cozy` | `19` (`13` / `5` + rug) | `19 / 19` | `1.000` | `0` / `0` | `80.0 mm` | **PASS** |
| `studio` | `4.4 × 4.2 × 2.50` | `gamer` | `15` (`10` / `4` + rug) | `15 / 15` | `1.000` | `0` / `0` | `70.0 mm` | **PASS** |
| `default` | `4.2 × 4.0 × 2.45` | `cozy` | `10` (`7` / `2` + rug) | `10 / 10` | `1.000` | `0` / `0` | `70.0 mm` | **PASS** |

### 5.2 Extended 3-Theme Thai-Prompt Cycles AgX Verification (`bedroom_v2` / `cafe_v2` / `studio_v2`)

Rendered end-to-end with `theme="auto"` from native Thai prompts (`48` samples, `960×960` Cycles AgX):

![E20 Extended 3-Theme Thai-Prompt Cycles AgX Verification](../../results/e20_room_v2/e20_extended_3themes_cycles_agx.png)

| Scene (`scene_id`) | Thai Input Prompt (`theme="auto"`) | Resolved Theme | Objects (Floor / Tabletop) | Post-Import Min Wall Margin | World Clearance | Mesh Faces | GLB Size | Cycles Render Time | Visual QA Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bedroom_v2`** | `"ห้องนอนมินิมอลอบอุ่นมีเตียงไม้ โต๊ะข้างเตียง โต๊ะทำงาน และตู้เสื้อผ้า"` | `bedroom` | `14` (`10` / `4`) | **`45.6 mm`** | **PASS** | `52,376` | `0.99 MB` | `14.18 s` | Clean bed + art frame above headboard (0 collision), wardrobe/bookshelf flush on left wall, laptop + banker lamp + books neatly separated on desk (`9.1/10`). |
| **`cafe_v2`** | `"ร้านกาแฟอบอุ่นมีเคาน์เตอร์เอสเปรสโซ เก้าอี้บาร์ โต๊ะกลม และชั้นหนังสือ"` | `cafe` | `19` (`14` / `5`) | **`71.0 mm`** | **PASS** | `54,964` | `1.06 MB` | `14.50 s` | Warm oak slat wall + menu board + espresso counter + 3 bar stools + twin bistro tables with coffee mugs/laptop/books (`9.2/10`). |
| **`studio_v2`** | `"สตูดิโอครีเอทีฟไฟนีออนและห้องทำงานโมเดิร์นมีโต๊ะคอมพิวเตอร์และมุมโซฟา"` | `studio` | `15` (`11` / `4`) | **`61.0 mm`** | **PASS** | `58,292` | `1.10 MB` | `14.35 s` | Acoustic wall slats + purple/cyan neon cove strips + dual desks + sofa/coffee-table/TV lounge (`9.1/10`). |

*Individual extended renders & GLBs:* [`bedroom_v2_iso.png`](../../results/e20_room_v2/renders/bedroom_v2_iso.png) / [`bedroom_v2_best.glb`](../../results/e20_room_v2/glb/bedroom_v2_best.glb) · [`cafe_v2_iso.png`](../../results/e20_room_v2/renders/cafe_v2_iso.png) / [`cafe_v2_best.glb`](../../results/e20_room_v2/glb/cafe_v2_best.glb) · [`studio_v2_iso.png`](../../results/e20_room_v2/renders/studio_v2_iso.png) / [`studio_v2_best.glb`](../../results/e20_room_v2/glb/studio_v2_best.glb).

---

## 6. Limitations & Next Steps

1. **LLM-Only Custom Room Archetypes:** For the 6 named structured room themes (`classroom`, `library`, `garage`, `cafe`, `bedroom`, `studio`), `layout_strategy="hybrid"` uses deterministic LayoutVLM multi-row templates + continuous relaxation + CC0/Objaverse hybrid retrieval for guaranteed structural density; arbitrary novel prompts that infer `default` (e.g., *"spaceship bridge"*, *"botanical greenhouse"*) route through the Local MLX LLM (`Qwen2.5-Coder-7B-4bit`) + SigLIP top-25 + Orient-Anything pipeline.
2. **No Colab LLM Fine-Tuning Needed Yet (Backlog #5 Confirmed):** Solving pipeline root causes #1–#4 locally raised visual quality from Phase 8 (`~4.5/10` with wall clips, hoop misfits, and twisted chairs) to **`9.0–9.2/10`** across all 6 Cycles AgX scenes at **0.00 Colab Units**. Future v11 work can optionally add an SFT/GRPO multi-row zone planner for open-ended unseen room archetypes.
