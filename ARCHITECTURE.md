# Pocket3D — System Architecture & Master Plan

> **Local Multimodal VLM (`WePocketModel`) + SFT/LoRA & RLVR (`GRPO`) for Verifiable Code-to-3D Generation (`sand3d`) and Visual Self-Critique**

## 1. Core Thesis
Most 3D generative models either produce non-editable point clouds/splats (`.ply`) or require massive cloud GPUs. **Pocket3D** tests an alternative **Local-First + Verifiable Code-as-3D** approach:
1. Represent 3D hard-surface objects deterministically as compact Python DSL code via **`sand3d`** (`Sandflow-ai/sand3d`, Apache-2.0, backed by 6 CC BY 4.0 datasets on Hugging Face) compiled with **Headless Blender**.
2. Use a single lightweight unified VLM — **`WePocketModel (WePM 1.0)`** (2B/4B, Apache-2.0, running **MLX 4-bit** in `2.76–4.25 GiB` RAM on Apple Silicon M4 16 GB) — across all 3 of its native capabilities:
   - **Generation:** Text / 2D Image → `sand3d` Python code (and iterative repair).
   - **Multimodal Embedding (MRL):** Offline 3D Asset RAG retrieving reference `.glb` renders + `sand3d` snippets.
   - **Structured Decision (`JEV`):** Local 3D Visual Critic scoring 4-view renders (`pass`/`fail` + geometric critique).
3. Systematically improve code-to-3D reliability on **Colab Pro GPUs (`L4`/`A100`)** via:
   - **Stage 1 (Baseline):** Zero-shot & Few-shot 3D RAG.
   - **Stage 2 (SFT + Adapter Ablation):** Fair budget comparison of `LoRA` vs `QLoRA` vs `DoRA` (plus optional `rsLoRA`/`PiSSA`).
   - **Stage 3 (RLVR via `GRPO`):** Optimize directly against an **Automated 3D Verifier** (and compare strictly against the SFT Baseline).

---

## 2. End-to-End Closed-Loop Pipeline

```mermaid
flowchart LR
    IN["Text Prompt / 2D Reference Image"] --> RAG["3D Asset RAG<br/>(WePM Multimodal Embedding)"]
    RAG --> GEN["Code-to-3D Generator<br/>(WePM 1.0 + SFT/GRPO Adapter)"]
    GEN --> CAD["sand3d + Headless Blender<br/>(.glb + 4-View Studio Renders)"]
    CAD --> VER["Automated 3D Verifier<br/>(Syntax + Mesh + BBox/Visual)"]
    VER -->|Pass| OUT["Verified .glb + Preview"]
    VER -->|Fail / Score < Threshold| CRIT["Local 3D Visual Critic<br/>(WePM JEV Decision Mode)"]
    CRIT -->|Feedback Loop 1-2 rounds| GEN
```

---

## 3. Automated 3D Verifier Design (for Eval & GRPO-RLVR)
Every generated `sand3d` program is executed inside an isolated timeout-guarded runner and scored deterministically in `[0.0, 1.0]`:
- **R1 — Python & DSL Syntax (`0.20`):** Valid AST, imports only safe `sand3d` / math primitives (no shell/filesystem side effects).
- **R2 — Execution & Valid `.glb` Mesh (`0.40`):** Runs cleanly within timeout, exports non-empty `.glb`, finite vertices/faces (`tris > 0`, no NaN/Inf, valid bounding box volume `> 0`).
- **R3 — Geometric & Semantic Alignment (`0.40`):**
  - Aspect ratio / bounding-box sanity check & component connectivity (no floating disconnected debris unless specified).
  - Multimodal visual similarity (`WePM` / CLIP cosine score between 4-view renders and prompt/reference image).
- **Reward Hacking Guards:** Penalize trivial single-cube outputs (`min_primitive_diversity` / `min_code_entropy`), hard timeout per sample, and log every suspicious high-reward degenerate sample for manual inspection.

---

## 4. Scope Guardrails (Why This Will Actually Succeed)
- **Target Domain:** Hard-surface props, furniture, containers, lamps, tables, chairs, and simple mechanical parts (avoid organic characters/sculpts where 2B–4B code-to-3D models fail).
- **Training Fallback Plan:** If `WePM 1.0`'s custom `verl`/FSDP2 fine-tuning stack hits compatibility friction with Hugging Face `PEFT`/`TRL` on a single Colab Pro `A100`, we will benchmark **`Qwen2.5-VL-3B` / `Qwen3-VL-4B`** (same Qwen-VL lineage, native `PEFT`/`TRL`/`Unsloth` support) alongside `WePM 1.0` so W4–W12 ablation & GRPO experiments never block!
- **Related Work / Visual Baselines (No Training Needed):** Compare our Procedural Code-to-3D approach qualitatively against Neural 3DGS (`Idol`) and Looped 3D Reconstruction (`Solv3R`) in our final report & showcase.

---

## 5. Master Roadmap & Directory Map

| Phase | Weeks | Focus | Compute | Key Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | W2 | Workspace setup (`/Volumes/A`), `Colab CLI` auth, Team Sheet | Mac + Colab CLI | `ARCHITECTURE.md`, `GEMINI.md`, verified `colab` auth |
| **Phase 1** | W2–3 | Local `WePM 1.0` (MLX 4-bit) + `sand3d` + 3D RAG + Zero-shot Eval | MacBook Air M4 | `src/local_vlm/`, `src/cad_3d/`, `src/rag_3d/`, Baseline metrics |
| **Phase 2** | W4–7 | SFT Fine-tuning & LoRA Family Ablations (`LoRA` / `QLoRA` / `DoRA`) | Colab Pro (`L4`/`A100`) | `colab/01_sft_lora_ablations/`, comparison table & plots |
| **Phase 3** | W8–12 | Automated 3D Verifier + `GRPO` (RLVR) vs SFT Baseline | Colab Pro (`A100`) | `src/verifier/`, `colab/02_rlvr_grpo/`, reward curves |
| **Phase 4** | W13–14 | Closed-Loop Local Prototype (`Text/Img → RAG → Gen → Render → Critic`) | MacBook Air M4 | Integrated local CLI/UI prototype |
| **Phase 5** | W15–16 | **Interactive Explainer Showcase Web** (Statechart + Three.js `.glb` compare) + Report + Demo | Local Web / GH Pages | `web/`, `results/showcase_assets/`, Final Report |
