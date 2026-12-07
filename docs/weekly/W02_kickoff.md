# Week 02 — Project Kickoff & Phase 1 Local Baseline (2026-12-07)

## What We Did
- Completed Week 02 Attention Lab (`CP412704_Week02_Attention_Lab_STUDENT.ipynb`).
- Finalized main project **Pocket3D** (`WePocketModel` + `sand3d` + LoRA Ablations + GRPO-RLVR) and set up `/Volumes/A/AI Workshop II` + `google-colab-cli` (`591.40` compute units verified on T4 GPU).
- Completed **Phase 1 Local Baseline** on MacBook Air M4 16 GB:
  1. Verified `WePM-1.0-2B` (4-bit MLX) across all 3 modes in **`2.55 GiB` Peak RAM**.
  2. Built **Local Multimodal 3D Asset RAG** (`120` assets, `22` families): **Text→3D Recall@5 = `85.3%`**, **Image→3D Recall@5 = `67.7%`** (`256-d MRL` matched `2048-d` at 8× smaller size).
  3. Built **Automated 3D Verifier v1** (AST security gate + isolated `sand3d 1.7.0` → `.glb` build + `trimesh` geometry reward) validated on ground-truth `sand3d-simready` models (`4/5` built cleanly in `2.5–10.8s`, `1/5` caught by `25s` timeout guard).
  4. Ran **Zero-Shot vs 1-Shot RAG Baseline** (`10` verified val items): `90%` / `70%` Python syntax pass, **`0.0%` GLB build pass** due to `wrong_api_args` (base model reverts to CadQuery/OpenSCAD priors like `width=/depth=/height=` or omits `name` arg even with exact API docs).
  5. Logged our v1 prompt-bug run honestly under `failed_runs` in `results/metrics.json`.

## Lab Meeting 1-Minute Cheat Sheet (สำหรับพูดใน Zoom วันนี้ 17:00 น.)
- **What I did:** เคลียร์ Lab Week 02 เสร็จแล้ว และเริ่มโปรเจกต์ **Pocket3D** (Local VLM `WePocketModel 2B` รัน MLX 4-bit บน MacBook Air M4 คู่กับภาษาสร้าง 3D `sand3d` + เทรนต่อบน Colab Pro) — จบ **Phase 1 Local Baseline** แล้ววันนี้
- **What I got (ตัวเลข + กราฟ 2 รูป):**
  - `WePM-2B` รันครบ 3 โหมดบน Mac กิน RAM แค่ **`2.55 GiB`**
  - **Local 3D Asset RAG:** Text→3D Recall@5 **`85.3%`**, Image→3D Recall@5 **`67.7%`** (และ `256-d` MRL ได้ผลเท่า `2048-d` ประหยัดพื้นที่ 8 เท่า)
  - **Untuned Code-to-3D Baseline:** ผ่าน Python Syntax **`90%`** แต่สร้าง `.glb` ผ่าน **`0%`** (`wrong_api_args` 8/10 ตัว) เพราะโมเดล 2B ตัวเปล่าติด prior ของ CadQuery/OpenSCAD แม้ใส่เอกสาร API จริงใน Prompt แล้ว
- **Failed run to share:** รอบ v1 เราเขียน Cheat Sheet ผิดชื่อฟังก์ชันเอง (`s3d.cyl` แทน `s3d.cylinder`) พอเช็ก traceback เลยจับได้ บันทึกเป็น failed run แล้วแก้รัน v2 ใหม่จนยืนยันได้ว่าเป็นข้อจำกัดของ base model จริง ๆ
- **Plan for next week (Phase 2):** เอาชุดข้อมูล CC BY 4.0 ของ `Sandflow/sand3d` (`simready` + `cad`) ไปรัน **SFT Fine-tuning เปรียบเทียบ LoRA vs QLoRA vs DoRA** บน Colab Pro (`L4`/`A100`) เพื่อดัน GLB Build Pass จาก `0%` ขึ้นให้เห็นความต่างชัดเจน
