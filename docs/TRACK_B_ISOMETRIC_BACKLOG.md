# Track B Backlog (Paused) — Isometric 3D Room / Scene Composer

> **Status:** Paused on `2026-12-10` — project focus shifted to **Track A (High-Craft Multi-Part Local Code-to-3D)** so our core deliverable achieves maximum realism & polish first. Everything below is preserved intact for future resumption.

## 1. Files Already Built (Working on `/Volumes/A/AI Workshop II`)
- `src/scene_3d/room_modules.py` — Cutaway diorama room shell (`build_room_shell`) + 14 parametric `sand3d` furniture modules (`bed`, `desk`, `chair`, `sofa`, `coffee_table`, `dining_table`, `bookshelf`, `nightstand`, `wardrobe`, `tv_stand`, `floor_lamp`, `potted_plant`, `rug`, `round_rug`).
- `src/scene_3d/spatial_verifier.py` — 2D rotated-AABB collision/bounds verifier (`verify_room_layout`) + Semantic-Zone solver (`resolve_semantic_layout`).
- `src/scene_3d/render_isometric_room.py` — Blender 5.2.5 LTS Cycles PBR Orthographic Isometric renderer (`cozy`, `gamer`, `daylight` moods, AgX tone mapping, Camera-Ray backdrop separation).
- `src/scene_3d/objaverse_retriever.py` — SQLite FTS5 index over **785,506** Objaverse + Cap3D + LVIS `.glb` models (`data/objaverse_index/objaverse_660k.sqlite`, `<5ms` search, cached GLBs in `cache/objaverse/glbs/`).
- `src/scene_3d/open_scene_composer.py` — Unified Open-Vocabulary 785K + Path 1 fallback 2-layer (`floor` + `on_top_of`) scene composer wired into Live Studio (`Tab 4. 3D Room`, `POST /api/generate-room`).

## 2. Exact Issues & Root Causes Found During Live Testing (Must Fix Upon Resuming)
1. **Hardcoded Room Shell Geometry (`room_modules.py`):**
   - `build_room_shell()` places the exact same wall picture frame and window at identical coordinates for every room (`library`, `garage`, `classroom`), causing wall art to collide behind tall bookcases and making every room look like a recolor of the same shell.
   - **Fix needed:** Theme-adaptive architectural shells (e.g., `classroom` = wide chalkboard/whiteboard + side windows, no picture frame; `garage` = steel roller shutter door + bare concrete walls, no picture frame; `library` = tall mullioned windows + paneled wood walls).
2. **Non-Canonical Orientation & Up-Axis in Wild Objaverse `.glb` Assets:**
   - Artist models from Objaverse 785K lack standardized front (`-Y`) and upright (`+Z`) axes → chairs face away from desks (`Classroom`), sofas twist off-angle (`library`), books stand vertically instead of lying flat on tables, and cylindrical props with offset origins clip into walls (`garage` yellow oil barrel).
   - **Fix needed:** Replace unverified Objaverse pulls with canonical-oriented CC0 asset kits (e.g., **Quaternius / Kenney** 300–500 assets sharing one unified art style & canonical front) as the primary catalog, plus a **VLM 4-view Canonical Orientation Check** (`WePM-4B`) before importing any rare Objaverse `.glb`.
3. **FTS5 Keyword Retrieval Semantic Mismatch:**
   - Query `"whiteboard"` in `Classroom` matched `lvis=basketball backboard ("A basketball hoop with a whiteboard")`, placing a basketball hoop inside a classroom.
   - **Fix needed:** Replace keyword-only SQLite FTS5 top-1 selection with **Multimodal Visual/Text Reranking (`WePM-4B Mode E`)** comparing rendered thumbnails against the requested object description.
4. **Wall-Hugging / Sparse Room Zoning (`open_scene_composer.py`):**
   - Current solver pushes almost everything into `back_*`/`left_*` wall slots and scatters remaining props loosely in front → `library` gets bookcases only on one wall (missing 2–3 freestanding book aisles), `classroom` spawns only 1 desk instead of 2×2 or 2×3 student desk rows, and `garage` lacks realistic functional zones.
   - **Fix needed:** Support **Multi-Row Aisle / Grid Zone Templates** (e.g., `aisle_rows`, `classroom_grid`, `reading_cluster`, `workshop_bay`) + strict **Tabletop 2D Sub-Grid Collision Solver** (so books lie flat and never overlap a laptop on the same desk) + true world-space bounding-box wall margin check after GLB import.
5. **Do Not Fine-Tune Scene Architect LLM on Colab Pro Before Fixing Items #1–#4:**
   - Fine-tuning the LLM alone cannot fix hardcoded shells, non-canonical Objaverse axes, or FTS5 retrieval errors. Resolve pipeline items #1–#4 locally first (0 Colab Units), then evaluate whether SFT+GRPO scene training is warranted.
