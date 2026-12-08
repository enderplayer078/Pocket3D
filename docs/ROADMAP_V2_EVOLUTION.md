# Pocket3D — Season 2 Evolution Roadmap & Research Decision Journal (`Phase 6 → Phase 10`)

**Created:** 2026-12-08 (Week 02 of 16 · ~13–14 weeks remaining in CP412704)  
**Colab Pro Budget Remaining:** `572.89 / 591.40 compute units` *(only `3.1%` spent across Phases 0–5!)*  
**Purpose:** Track every strategic insight, honest live-test observation, and multi-phase upgrade from **Pocket3D v1 (Proof-of-Concept Research Prototype)** to **Pocket3D v2–v3 (High-Fidelity Multi-Part Local 3D Studio + Cross-Model/Cross-Paradigm Benchmark + Offline Thai Voice-to-3D + Beginner-Friendly Web Showcase)**.

---

## 1. Research Decision Log — Why We Are Expanding Beyond v1 (`2026-12-08`)

After completing **Phases 0–5** early in Week 02 (`0% → 80%` executable `.glb` build pass on matched `SimReady-10` in `2.80 GiB` Metal RAM + offline Showcase Web), we conducted an **honest Out-of-Distribution (OOD) stress test** using a 2D cartoon **Pokéball** image (`test_pokeball`, 100% local MacBook Air M4, `58.1s` total across 3 iterations):
- **What Worked:** Compiled real `.glb` in 2/3 attempts (`R = 1.00`, `12,092 faces`), named function `pokeball()`, extracted exact Pokéball red (`color="#e92520"`), and Visual Critic caught Try #1 as proxy (`P(proxy)=0.73`) and improved silhouette roundness (`vis_sim: 0.691 → 0.747`, `Composite: 0.639 → 0.769`).
- **What Exposed v1's Real Ceiling:**
  1. Output remained a **single-mesh red dome (`1 mesh`)** — failed to decompose red/white hemispheres, dark equatorial band, and front button.
  2. **Root Causes Identified:** (a) tiny `2B` model capacity, (b) only `350` SFT training items (<2% of Sandflow's full CC BY 4.0 datasets), (c) Phase 3 GRPO rewarded *compilation/geometry only* (reinforcing the single-loft shortcut), and (d) no Parametric Editor / RAG-Remix UI yet to showcase Code-to-3D's true real-world advantage over Mesh Diffusion.
  3. **Website Presentation Insight:** The v1 Showcase Web (`Phase 5`) was structured as a dense ML research paper (`Statechart`, `Proxy Gaming`, `rsLoRA`, `SimReady-10`), which was difficult for non-AI readers to grasp immediately.

**Strategic Decision (2026-12-08):** Keep `Pocket3D` as our deep flagship research arc and execute **ALL** major upgrades systematically across the remaining 13+ weeks (`Phase 6 → Phase 10`), logging every decision and milestone as a living development journal for weekly Lab Meetings and the Final Demo!

---

## 2. Season 2 Master Roadmap (`Phase 6 → Phase 10`)

### Phase 6 — `Pocket3D v2`: Model Scaling (`WePM-4B`) + Multi-Part SFT + Visual-Grounded GRPO v2
- **Goal:** Eliminate Single-Loft Proxy Gaming *at the training source* and achieve visibly accurate multi-part 3D silhouettes + colors.
- **Concrete Upgrades (Colab Pro `L4 / A100`, est. `~25–40` units):**
  1. **Upgrade Backbone:** `WePocketModel1.0-2B` → **`WePocketModel1.0-4B`** (still runs 100% offline in 4-bit MLX on MacBook Air M4 16 GB at `~4.2 GiB` Peak Metal RAM!).
  2. **Scale Curated Multi-Part SFT (`350 → 2,000+` verified examples):** Pull across Sandflow's broader datasets (`sand3d-simready`, `sand3d-cad`, furniture/props), prioritizing clean multi-part assemblies (`mesh_count >= 2`, `s3d.cylinder / s3d.box / s3d.revolve / s3d.assembly`).
  3. **Visual-Grounded GRPO v2 (RLVR + Visual Reward):** Render each GRPO rollout on Colab GPU (`bpy` 4-view, `~0.5s`) and score **Visual Similarity (`WePM` Mode E 256-d cosine vs target render) + Multi-Part Bonus + Color Match** directly inside the GRPO reward function!
  4. **Merge `WePM-4B-MLX-Pocket3D-v2`** back to MacBook Air M4 and benchmark directly against v1 `2B` on `SimReady-10` + OOD test set (including `Pokéball`!).

### Phase 7 — Cross-Model & Cross-Paradigm Benchmarks
- **Goal:** Answer two sharp research questions with hard data and side-by-side 3D visuals:
  1. **Cross-Model Scaling (`2B` vs `4B` vs `7B`):** Compare Local `WePM-2B` (4-bit MLX) vs Local `WePM-4B` (4-bit MLX) vs Cloud `Qwen2.5-VL-7B` (QLoRA on Colab `L4/A100`) on identical held-out splits — measuring accuracy vs VRAM vs latency.
  2. **Cross-Paradigm (`Code-to-3D` vs `Open-Source 3D Mesh Diffusion / 3DGS`):** Run open-source mesh/3DGS generators (e.g., **`TripoSR`**, **`TRELLIS`**, or **`PartCrafter`** on Colab Pro) on the exact same test images (`Pokéball`, `beerBottle`, `spatula`, `multimeter`, `lubricant_grease`) and place them side-by-side in our Three.js comparator:
     - Shows objectively **where Mesh Diffusion wins** (organic toys, characters, Pokéball-like details)
     - Shows objectively **where Code-to-3D wins** (parametric CAD, exact millimeter sliders, editable parts, 100% offline laptop runtime in `2.8–4.2 GiB` RAM).

### Phase 8 — Real-World Use Case: Live Local Parametric 3D Studio + RAG-Remix (`web/serve.py` API)
- **Goal:** Turn Pocket3D from a static research benchmark into a **genuinely useful offline 3D CAD tool** on MacBook Air M4.
- **Features to Build:**
  1. **Backend API in `web/serve.py`:** `POST /api/generate`, `POST /api/rebuild`, `GET /api/rag-search` connected directly to `Pocket3DStudio` + `sand3d 1.7.0`.
  2. **Live Parametric Sliders (The Code-to-3D Superpower!):** Auto-parse Python function parameters (`def bottle_body(w=56, h=130, neck_w=26, color="#2e5a27")`) into live HTML range/color sliders — drag any slider → re-compile `.glb` locally in `~1s` → update Three.js viewport live + 1-click `.glb` / `.py` download!
  3. **RAG-Remix Mode:** Upload an image or type a description → retrieve Top-3 verified `sand3d` templates from our 3D Asset RAG (`85.3%` R@5) → let the user pick a base template and ask the local VLM to **edit/extend** it instead of guessing coordinates from scratch.

### Phase 9 — Course Week 8–9 Synergy: Offline Thai Voice-to-3D (`Whisper + LoRA` → `Pocket3D`)
- **Goal:** Unify P'Kao's Week 8–9 **Thai ASR (`Whisper + LoRA`, measuring WER/CER)** directly into Pocket3D for an unforgettable Final Demo!
- **Pipeline (100% Offline on MacBook Air M4):**
  - Speak Thai into microphone (*"สร้างขวดแก้วทรงสูงแล้วปรับคอขวดให้ยาวขึ้นเป็น 40 มิลลิเมตร"*) → Fine-tuned **`Whisper + LoRA` Thai ASR** → `Pocket3D` (`WePM-4B` + Parametric Engine) → Live updated `.glb` in Three.js!

### Phase 10 — Interactive Showcase Website v2 (Readability-First Storytelling Overhaul)
- **MANDATORY USER DESIGN PRINCIPLE (Logged 2026-12-08):**
  > **"ให้ความสำคัญกับการอ่านง่ายไว้ก่อน — คนที่ไม่เคยเรียน AI มาก่อนต้องเปิดมาแล้วเข้าใจทันทีว่าโปรเจกต์นี้คืออะไร ทำงานอย่างไรทีละ Step และมีประโยชน์จริงตรงไหน"**
- **Concrete Redesign Rules for Web v2:**
  1. **Plain-Language First, Jargon Optional:** Lead every section with a crystal-clear 1–2 sentence plain explanation (Thai + English) and visual analogy (*"วิศวกรเขียนโค้ด 3D vs ช่างปั้นดินน้ำมัน"*), hiding deep ML formulas/JSON inside expandable *"For Researchers / Technical Details"* drawers!
  2. **Step-by-Step Guided Walkthrough (`Step 1 → Step 2 → Step 3 → Step 4 → Step 5`):** Walk the reader cleanly through the exact flow (`Input → Find Example → Write 3D Code → Build & Check → Visual Inspect & Fix`) before showing advanced charts.
  3. **Development Timeline Journal (`v1 → v2 → v3`):** Present our real chronological story across the 15-week semester — including what we tried, what failed (`DoRA NaN`, `Pokéball` single-dome test), what we learned, and how each upgrade fixed the previous bottleneck!
  4. **Embedded Live Local Studio + Parametric Sliders + Cross-Paradigm 3D Comparator** right in the same clean interface, while preserving our museum-grade warm archival paper aesthetic & `gridlines` optical alignment.

---

## 3. Execution Discipline
- Keep every experiment logged in `docs/experiments/E0X_*.md` and `results/metrics.json`.
- Always check Colab Pro compute units before & after GPU sessions (`Active assignments: 0`).
- Update this journal and Obsidian (`02_Projects/CP412704 AI Workshop II.md`) whenever a milestone or design decision is made.
