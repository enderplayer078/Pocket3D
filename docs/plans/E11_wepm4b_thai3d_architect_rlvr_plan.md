# Experiment Plan E11 — Fine-Tuning (`rsLoRA SFT`) + Verifiable Visual/CIELAB RLVR (`GRPO`) on `WePocketModel1.0-4B` as a Zero-Glossary Thai-to-3D Architect & Semantic Recolor Planner

- **Status:** **PROPOSED PLAN — Awaiting Explicit User Approval Before Launching Colab Pro**
- **Course Alignment (`CP412704 — AI Workshop II`):**
  - Directly tests **Local VLM Fine-Tuning (`rsLoRA`) vs Post-Training RLVR (`GRPO`) vs Untuned Baseline** (Lab Rule #1) on a task where **`WePM-4B`** actually drives the **`8.5–9.5/10`** end-user output of `Pocket3D v9.5`!
  - Eliminates our current heuristic crutches (hardcoded `_THAI_3D_GLOSSARY` and keyword regexes) by teaching `WePM-4B` natively to reason in Thai + Vision about 3D physical structure, routing, rigging rest-pose, and CIELAB material recoloring.
- **Compute Budget Estimate:**
  - **Target GPU:** Colab Pro `NVIDIA L4` (`22 GB VRAM`, `2.73 Units/hr`)
  - **Estimated Wall Time:** Stage 1 SFT (`~1.2h`, `~3.3 Units`) + Stage 2 GRPO-RLVR (`~1.8h`, `~4.9 Units`) = **`~8.2 Compute Units` total** (`< 1.9%` of remaining **`436.93 Units`**!)
  - **Deployment on MacBook Air M4 16 GB:** Lossless Runtime BF16/8-bit MLX adapter (`~3.8–4.2 GiB` Peak RAM, `0.0%` quantization erasure, strictly on `/Volumes/A/AI Workshop II/models/WePM-4B-v9-Architect-GRPO-MLX`).

---

## 1. Research Question & Hypothesis
> **RQ:** Can joint **rsLoRA SFT + Verifiable GRPO-RLVR** on `WePocketModel1.0-4B` (without ANY hardcoded Thai glossary at test time) outperform Untuned `WePM-4B`, `Qwen3-8B`, and `Qwen2.5-Coder-7B` on:
> 1. **Task A — Thai/EN → Concrete 3D Structural Blueprint & Smart Routing JSON:** Translating ambiguous 1-word or descriptive Thai/EN prompts (e.g. `พัดลม`, `ต้นกระบองเพชร`, `ชฎา`, `กระติ๊บ`, `ต้นไม้`, `หุ่นยนต์นักผจญภัย`, `โต๊ะไม้ 150 ซม.`) into exact `{route, asset_type, rest_pose, core_3d_desc}` with zero homonym failures (`พัดลม ≠ yellow flower`) and solid sculptable geometry (`Tree ≠ floating dots`), AND
> 2. **Task B — Thai/EN Semantic 3D Recolor Planning:** Mapping natural Thai/English color-edit instructions + extracted `K=8` CIELAB UV palette clusters onto exact shading-consistent `[{from_hex, to_hex, part}]` edits without bleeding onto untouched parts.

---

## 2. Strictly Held-Out Evaluation Benchmark (`E11-Bench-50`, 0% Training Overlap)
Built cleanly BEFORE training so there is zero data leakage:
1. **Suite A — `Thai3D-Hard-25` (25 Strictly Held-Out Thai Prompts, ZERO Glossary Used at Eval!):**
   - **5 Thai Homonym Traps** (words that fail literal translation): e.g., `พัดลม` (electric fan vs hand fan), `ต้นกระบองเพชร` (cactus vs banana tree), `หอยทาก`, `ม้านั่ง` (bench vs horse), `เตารีด` (clothing iron vs metal iron).
   - **5 Thai Cultural Objects:** e.g., `รถตุ๊กตุ๊ก`, `ชฎา`, `กระติ๊บข้าวเหนียว`, `ปิ่นโต`, `เรือหางยาว`.
   - **5 Everyday Appliances & Sculptable Foliage:** e.g., `ตู้เย็น`, `ไมโครเวฟ`, `กาน้ำร้อน`, `ต้นไม้`, `นาฬิกาปลุก`.
   - **5 Rig-Ready Characters / Creatures:** e.g., `ตัวละครหุ่นยนต์นักผจญภัย`, `อัศวินเกราะเงิน`, `ลูกช้างหูชมพู`, `นกฮูก`, `สุนัขจิ้งจอก`.
   - **5 Exact-mm Multi-Mesh CAD Furniture Prompts:** e.g., `โต๊ะไม้กว้าง 150 ซม.`, `เก้าอี้ไม้`, `ชั้นหนังสือ 4 ชั้น`, `โคมไฟตั้งโต๊ะ`, `โซฟา 3 ที่นั่ง`.
2. **Suite B — `Recolor-25` (25 Real Multi-Part Thai/EN Recolor Instructions across real v9.5 `.glb` palettes):**
   - Single-part swaps (e.g. `เปลี่ยนตัวเครื่องบินแดงเป็นสีน้ำเงินโคบอลต์`), multi-part swaps (`ตัวเวสป้าแดง เบาะดำ`), and negative constraints (`เปลี่ยนตัวช้างเป็นฟ้าพาสเทลแต่คงหูชมพูไว้`) — evaluated with **Exact Cluster F1**, **Untouched-Part Leakage Rate**, and **CIELAB ΔE Target Accuracy**.
3. **Suite C — End-to-End 3D Visual QA (`10` Selected Held-Out Thai Prompts through `Pocket3D v9.5` on M4):**
   - Real Cycles 4-view renders inspected blind-label (same honesty rule as `E09` & `E10`!).

---

## 3. Training Dataset Design (`data/e11_wepm4b_architect/`, Built 100% Locally on M4, `0` Colab Units)
- **Task A (`1,200` Verified SFT Examples + `200` GRPO Prompts):**
  - Diverse Thai + English everyday objects, Thai cultural items, furniture (CAD vs sculptural), characters (A-Pose), creatures (Neutral Stance), plants (Solid Foliage), and vehicles — curated across `~250` distinct categories (strictly excluding `Thai3D-Hard-25` slugs!).
  - Strict JSON schema output:
    ```json
    {
      "route": "parametric_cad | text_to_mesh",
      "asset_type": "character | creature | vehicle | furniture | prop",
      "rest_pose": "a_pose_front | neutral_standing | hero_3_4",
      "core_3d_desc": "18-35 concrete English words listing physical parts, solid geometry, realistic materials & natural colors"
    }
    ```
- **Task B (`800` Verified SFT Examples + `150` GRPO Prompts):**
  - Generated from real extracted `K=6..8` CIELAB UV palettes of our existing `Objaverse` / `Toys4K` / `E10` meshes + synthetic shading ramps (light / midtone / shadow clusters of the same painted material paired with contrasting untouched parts!).
  - Strict JSON array output: `[{"from_hex": "#78C4AC", "to_hex": "#E62117", "part": "body"}, ...]`.
- **Total Clean Dataset:** **`2,000` SFT rows (`1,850 train / 150 val`) + `350` GRPO prompts** — compact, clean, fast to train (`~1.2h` SFT on L4!).

---

## 4. Verifiable Multi-Term RLVR Reward (`GRPO` on Colab Pro L4, Fast `~5 ms/rollout`!)
Zero Blender and Zero Diffusion inside the GRPO loop (learned from `E08`/`E09` speed wins!):
1. **Task A Verifiable Reward (`R_arch ∈ [0, 1]`):**
   - `0.20 * R_json`: Valid JSON schema + exact allowed enum values (`route`, `asset_type`, `rest_pose`).
   - `0.25 * R_route_pose`: Exact match on `route` (`CAD` vs `v9.5`), `asset_type`, and `rest_pose` (`a_pose_front` for characters!).
   - `0.35 * R_semantic`: **Frozen `SigLIP` (`google/siglip-base-patch16-224`) Text-to-Text / Text-to-Reference Cosine Margin** against verified ground-truth English object anchors + hard-negative homonym traps (e.g., penalizes `flower`/`pinwheel` for `พัดลม`, `banana tree` for `ต้นกระบองเพชร`!).
   - `0.20 * R_sculptability`: Word-count discipline (`15–38` words), zero camera/background boilerplate leakage, positive physical-part richness, and penalty on thin/wispy foliage words for plants.
2. **Task B Verifiable Reward (`R_recolor ∈ [0, 1]`):**
   - `0.20 * R_json_subset`: Valid JSON array + 100% of `from_hex` codes exist verbatim in the input palette.
   - `0.40 * R_cluster_f1`: Exact F1 score on selecting ALL shaded clusters of the target part while leaving 100% of untouched/kept parts out!
   - `0.25 * R_color_lab`: Perceptual CIELAB `ΔE` accuracy between predicted `to_hex` and target color family (e.g. Ferrari red, cobalt blue, pastel baby blue, matte black).
   - `0.15 * R_shading_mono`: Reward when darker input `from_hex` clusters receive darker `to_hex` targets (preserving 3D shading contrast!).

---

## 5. Fair 4-Way Ablation Matrix & Verification Protocol
| Model (All 100% Local on MacBook Air M4 16 GB, **ZERO Hardcoded Glossary**) | Thai3D-Hard-25 Route+Pose Acc | Thai3D-Hard-25 Homonym/Noun Acc | Pre-3D Gate Pass@1 (10 Real 3D Runs) | Recolor-25 Exact Cluster F1 | Recolor Untouched Leakage | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `Qwen2.5-Coder-7B-4bit` (Untuned Baseline) | Measure | Measure | Measure | Measure | Measure | `~4.7 GiB` |
| 2. `WePM-4B` (Untuned, Zero Glossary) | Measure | Measure | Measure | Measure | Measure | `~3.8 GiB` |
| 3. `WePM-4B-v9-SFT` (`rsLoRA r=32`, Lossless MLX) | Measure | Measure | Measure | Measure | Measure | `~4.0 GiB` |
| 4. **`WePM-4B-v9-GRPO`** (`SFT + 100-step GRPO`, Lossless MLX) | **Target ≥ 96%** | **Target ≥ 96%** | **Target ≥ 90%** | **Target ≥ 0.90** | **Target ≤ 2%** | **`~4.0 GiB`** |

---

## 6. Execution Phases (Gated by User Approval)
- **Phase 1 (Local M4, `0` Colab Units, ~30 min):** Build `E11-Bench-50` + `data/e11_wepm4b_architect/` (`2,000` SFT + `350` GRPO), verify 0% leakage, and benchmark **Baseline 1 (`Coder-7B`) + Baseline 2 (`Untuned WePM-4B` zero-glossary)** so we have honest pre-training baselines!
- **Phase 2 (Colab Pro `NVIDIA L4`, `~8.2 Units` — REQUIRES USER APPROVAL FIRST):** Run `train_e11_wepm4b_sft_grpo.py` (Stage A `rsLoRA r=32` SFT → Stage B `100-step G=4` Verifiable GRPO) with Drive checkpoint backup, download & terminate VM immediately.
- **Phase 3 (Local M4, `0` Colab Units):** Convert Lossless MLX (`err/ΔW = 0.0%`), run full 4-way benchmark on `E11-Bench-50` + 10 real end-to-end 3D Cycles renders, wire `WePM-4B-v9-GRPO` into Live Studio v9.5, and publish `docs/experiments/E11_wepm4b_thai3d_rlvr.md` + Figures!
