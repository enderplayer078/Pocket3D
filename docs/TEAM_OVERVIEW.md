# ภาพรวมโปรเจกต์กลุ่ม — Pocket3D v10 Modular Architecture (`CP412704 AI Workshop II`)

> **Pocket3D — Local-First Multimodal Voice-to-3D, Interactive Room & Auto-Rigging Studio**
> **Course:** `CP412704 — Artificial Intelligence Workshop II` (College of Computing, Khon Kaen University, Academic Year 2026s2)
> **Updated:** `2026-12-25` *(Upgraded from Phase 7 → **Pocket3D v9.8 / v10 Plug-and-Play Modular Architecture**)*
> **Related Docs:** [V10_DEEP_RESEARCH_REPORT.md](./research/V10_DEEP_RESEARCH_REPORT.md) · [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md) · [REFERENCES_AND_CREDITS.md](./REFERENCES_AND_CREDITS.md)

---

## 1. สถานะปัจจุบันของระบบ (Current System Status: v9.8 → v10)

Pocket3D พัฒนาต่อจากระบบ Code-to-3D พื้นฐาน (Phase 1–7) สู่ **ระบบสร้าง 3D แบบ Modular Local-First ครบวงจร** ที่รันออฟไลน์ได้จริงบน **MacBook Air M4 (`16 GB` Unified RAM · External SSD)** ด้วยต้นทุน Colab **`0` Units** และออกแบบให้เพื่อนร่วมทีมสามารถ **เสียบ/สลับโมเดลของตัวเองได้ทันที (Hot-Swap Plug-and-Play)** ผ่าน `src/contracts/` โดยไม่ต้องแก้โค้ด Core 3D หรือหน้าเว็บ Live Studio:

| Milestone | ความสามารถหลักที่ทำเสร็จและยืนยันผลแล้ว (Verified Capabilities) | ตัวเลขหลัก (Verified Metrics) |
| :--- | :--- | :--- |
| **Phase 1–7 (`E01–E06`)** | `WePM-4B-SFT` Local Closed-Loop CAD (`sand3d`), `RAG-3613/3877`, `Qwen2.5-Coder-7B` ไทย+อังกฤษ, `TripoSR` + `Hunyuan3D-2mini` + `Mode J Router` | `SimReady-10` **`100% (10/10)`** (`C=0.926`, `4.21 GiB`), Mode J Router **`100% (14/14)`** |
| **PocketVoxel (`E08–E09`)** | SuperDec colored primitive distillation + Visual-Semantic SigLIP Reward + GRPO-RLVR | Human QA correlation $\rho = -0.009 \rightarrow \mathbf{+0.852}$ ($p=0.0009$) |
| **Thai-3D Architect (`E11`)** | Zero-Glossary Thai→3D Architect & Shading-Preserving CIELAB Recoloring (`WePM-4B-v9-WiSE25` / `WiSE45`, Wortsman et al. CVPR'22) | Combined **`0.876`** (Route **`92%`**, Untouched Leakage **`1.67%`**, `4.06 GiB`, `0` extra GPU units for WiSE-FT) |
| **v9.8 Quality & Speed (`E12–E18`)** | **`E18` Smart Backbone Auto-Router** (`aligned_uv_auto`: `2mini 0.6B + E13` ↔ `2.0 1.1B`), **`E16` SAM 2.1 Semantic Multi-Mesh**, **`E17` True glTF 2.0 PBR Maps** (Cycles AgX verified), Pass-1 UV Cache (`2.11×` speedup), Warm Z-Image-Turbo batch | Multi-Mesh **`8.90/10`** (Umbrella `9.7`, Keyboard `9.2`, PCB `8.9`), Cycles PBR **`7.55 → 8.93/10` (`+1.38`)**, Auto-Router **`8/8` (`100%`)** |
| **v10 Modular Upgrade (`E19–E22`)** | **`src/contracts/`** (4 zero-dependency Python interfaces + JSON schemas + `ProviderRegistry`), `E19` Intrinsic Delighting & PBR (`StableDelight` / `Marigold-IID` / `MV-Adapter`), `E20` Orient-Anything + Differentiable Room Composer, `E21` Local Thai+EN Speech (`OpenThai2.1` / `Paxa PoopeyASR` / `F5-TTS`), `E22` Blender Auto-Rig + `gait-motion` BVH locomotion | Plug-and-play swap via `POCKET3D_<KIND>_PROVIDER` env vars; automated `tests/` regression & contract suite (`<30s` CPU) |

> **หมายเหตุ Google Colab (ฟรี T4 ก็ทำได้!):** เพื่อนร่วมทีมที่ใช้ **Colab Free (`T4 GPU 15 GB`)** ยังใช้เทมเพลต `Team_Starter_Kit/03_colab_lora_template/` (`4-bit + FP16`) ได้ทันที และไม่จำเป็นต้องใช้ Colab Pro ในการรันหรือทดสอบสัญญาเชื่อมต่อ `src/contracts/` (รันเทสต์บน CPU ได้ใน `<1s`)

---

## 2. สถาปัตยกรรมแบบ Plug-and-Play (`src/contracts/`) — แบ่งงานขนาน 100%

ทุกสายงานสื่อสารกันผ่าน **Standard Python Protocols & Dataclasses** ใน `src/contracts/` (Python stdlib ล้วน 0 heavy dependencies · ผ่านเทสต์ทั้ง Python 3.11 และ 3.13) พร้อม `ProviderRegistry` ที่สลับโมเดลได้จาก Environment Variable โดยไม่ต้องแก้โค้ดของสายงานอื่น:

```mermaid
flowchart LR
    V["1. Track Speech (E21)\nSpeechASRProvider / SpeechTTSProvider\n(OpenThai2.1 · PoopeyASR · Whisper+LoRA · F5-TTS)"]
    R["2. Router & Architect (E11/E18)\nWePM-4B-WiSE25/45 · Analytics Dashboard"]
    C["3. Core 3D Engine (E19 & v11+)\nCore3DProvider (CORE3D_REGISTRY)\n(Hunyuan3D · TripoSG · PartCrafter · TRELLIS.2)"]
    S["4a. Room Composer (E20)\nSceneComposerProvider (SCENE_REGISTRY)\n(Orient-Anything · LayoutVLM-style OBB · CC0 glTF)"]
    G["4b. Auto-Rig & Anim (E22)\nRigAnimProvider (RIG_REGISTRY)\n(Blender bpy · gait-motion · UniRig · MagicArticulate)"]

    V -- "SpeechTranscriptionResult (text_th/en)" --> R
    R -- "Mesh3DRequest / RoomSceneRequest" --> C
    R -- "RoomSceneRequest" --> S
    C -- "Mesh3DArtifact (.glb + PBR + parts_manifest)" --> G
    C -- "Mesh3DArtifact (canonical_pose)" --> S
    G -- "RigArtifact (rigged .glb/.fbx + clips)" --> V
    S -- "RoomSceneArtifact (scene.glb + Cycles PNG)" --> V
```

### ตารางสัญญาเชื่อมต่อกลาง (`src/contracts/` Quick Reference)

| Subsystem | Module & Protocol | Input → Output Dataclass | Registry & Hot-Swap Env Var |
| :--- | :--- | :--- | :--- |
| **Speech ASR** | `contracts.speech.SpeechASRProvider` | `audio_path` → `SpeechTranscriptionResult` (`text`, `language`, `segments`, `latency_ms`) | `ASR_REGISTRY` · `POCKET3D_ASR_PROVIDER` |
| **Speech TTS** | `contracts.speech.SpeechTTSProvider` | `text, output_path` → `SpeechSynthesisResult` (`audio_path`, `sample_rate`, `duration_sec`) | `TTS_REGISTRY` · `POCKET3D_TTS_PROVIDER` |
| **Core 3D** | `contracts.mesh3d.Core3DProvider` | `Mesh3DRequest` → `Mesh3DArtifact` (`glb_path`, `pbr_maps`, `parts_manifest`, `canonical_pose`) | `CORE3D_REGISTRY` · `POCKET3D_MESH3D_PROVIDER` |
| **Auto-Rig & Anim** | `contracts.rigging.RigAnimProvider` | `RigRequest` → `RigArtifact` (`rigged_glb`, `rigged_fbx`, `joints`, `animations`, `qa_metrics`) | `RIG_REGISTRY` · `POCKET3D_RIG_PROVIDER` |
| **3D Room Layout** | `contracts.scene.SceneComposerProvider` | `RoomSceneRequest` → `RoomSceneArtifact` (`scene_glb`, `render_png`, `objects_placed`, `collision_free`, `orientation_verified`) | `SCENE_REGISTRY` · `POCKET3D_SCENE_PROVIDER` |

ทุก Dataclass สืบทอดจาก `ContractBase` มีเมธอดครบพร้อมใช้: `.to_dict()`, `.to_json()`, `.save_json(p)`, `.from_dict(d)`, `.validate() -> list[str]`, `.is_valid()`, `.json_schema()` และเก็บฟิลด์เสริมของแต่ละทีมไว้ใน `.extra` อัตโนมัติ

---

## 3. แนวทางแต่ละสายงาน & วิธีเสียบโมเดลของเพื่อนร่วมทีม (Parallel Team Tracks)

### สายงานที่ 1 — ระบบเสียงภาษาไทย (Teammate Track 1: Thai+EN ASR & TTS · `E21`)
- **โมเดลฐานที่ทีมวิจัยคัดไว้ให้เทียบ/ต่อยอด (Verified Primary Sources):**
  - **Offline Accuracy #1:** `iapp/OpenThai2.1-ASR-Offline-20261212` (`3.24 GB`, Whisper large-v3-turbo 809M, OpenThai 1.1, Weighted CER `13.67`, **อีสานขอนแก่น `2.52%`**)
  - **Lightweight Live/Streaming + Word Boost:** `paxalabs/paxa-poopeyasr-50m` (`arXiv:2612.05198`, `54.3 MB` INT8 ONNX, Code Apache-2.0 / Weights CC BY-SA 4.0, `gated: auto` — ต้องกด accept ฟรี + `hf auth login`)
  - **Apache-2.0 / MLX Baselines:** `biodatlab/whisper-th-medium-combined` (`1.64 GB`, Apache-2.0) และ `mlx-community/whisper-large-v3-turbo` (`1.61 GB`, MIT)
  - **Local Thai/EN TTS:** `VIZINTZOR/F5-TTS-THAI` (CC-BY-4.0 — **โหลดเฉพาะ root `model_1000000.pt` `1.35 GB` + `vocab.txt` เท่านั้น ห้ามโหลดทั้งรีโป `102.5 GB`!**) และ `lucasnewman/f5-tts-mlx` (MIT, EN)
- **วิธีเสียบโมเดล Whisper+LoRA (หรืองาน W8–9) ของเพื่อนเข้า Pocket3D โดยไม่ต้องแก้ระบบหลัก:**
  ```python
  from pathlib import Path
  from contracts.speech import ASR_REGISTRY, SpeechTranscriptionResult

  class MyCustomThaiWhisperASR:
      provider_id = "teammate_whisper_lora"
      def is_available(self) -> bool: return True
      def transcribe(self, audio_path: str | Path, *, language: str = "th", **kwargs) -> SpeechTranscriptionResult:
          text = run_my_model(str(audio_path))
          return SpeechTranscriptionResult(text=text, language=language, provider_id=self.provider_id)

  ASR_REGISTRY.register("teammate_whisper_lora", MyCustomThaiWhisperASR, priority=100)
  # สลับใช้งานทันทีผ่าน env: POCKET3D_ASR_PROVIDER=teammate_whisper_lora
  ```

### สายงานที่ 2 — Router, Analytics Dashboard & Specialist Models
- **ขอบเขต:** วิเคราะห์คำสั่งไทย/อังกฤษ, เปรียบเทียบประสิทธิภาพโมเดลจาก `results/metrics.json` และ JSON contract artifacts (`.to_json()`), หรือฝึก Domain-Specialist LoRA / Router แยกตามหมวดหมู่ (เช่น `furniture`, `electronics`, `character`, `thai_cultural`) มาวัดเทียบกับ Generalist `WePM-4B-v9-WiSE25` (ถือหลัก CP412704 Week 05: **เลือก checkpoint จาก held-out benchmark เสมอ ไม่ใช่ training reward!**)
- **ข้อดีของสัญญาใหม่:** ทุก Artifact (`Speech*`, `Mesh3DArtifact`, `RigArtifact`, `RoomSceneArtifact`) ส่งออก `.metrics` / `.qa_metrics` และ `status` ในรูป JSON Schema เดียวกัน ทำให้ Dashboard ดึงข้อมูลอัตโนมัติได้ทันทีโดยไม่พังเวลาเปลี่ยนโมเดล

### สายงานที่ 3 — ระบบใส่กระดูกและแอนิเมชัน (Teammate Track 3: Auto-Rigging & Animation · `E22`)
- **ฐาน Local M4 (0 Colab Units):** Blender `bpy` Procedural Prop Articulation (ใช้ `parts_manifest` จาก `E16` SAM 2.1 multi-mesh!) + Humanoid Armature & Skinning + **`na-bey/gait-motion`** (**MIT**, `10 KB` Python stdlib 0-deps สร้าง 27-joint `walk.bvh`/`run.bvh`/`mix.bvh` + CSV ตรวจมุมเข่าและระยะเท้าติดพื้น `lowest_cm`)
- **วิธีเสียบโมเดล Neural Auto-Rig (เช่น `UniRig` MIT, `MagicArticulate` Apache-2.0, `Puppeteer` Apache-2.0, หรือ Custom Blender Rig บน Colab/GPU) ของเพื่อนเข้า Pocket3D:**
  ```python
  from contracts.rigging import RIG_REGISTRY, RigAnimationClip, RigArtifact, RigJoint, RigRequest

  class UniRigRemoteProvider:
      provider_id = "teammate_unirig"
      supported_skeletons = ("auto", "humanoid", "quadruped", "prop")
      def is_available(self) -> bool: return True
      def rig_and_animate(self, request: RigRequest) -> RigArtifact:
          # รัน UniRig / MagicArticulate / Blender script บน request.input_glb
          return RigArtifact(
              input_glb=request.input_glb,
              rigged_glb=out_glb,
              skeleton_type="humanoid",
              joints=[RigJoint(name="Hips", parent=None), RigJoint(name="Spine", parent="Hips")],
              animations=[RigAnimationClip(name="walk", duration_sec=1.07, fps=30.0, frame_count=32)],
              provider_id=self.provider_id,
              qa_metrics={"nan_weights": 0, "min_foot_y_m": 0.0},
          )

  RIG_REGISTRY.register("teammate_unirig", UniRigRemoteProvider, priority=100)
  # สลับใช้งานทันทีผ่าน env: POCKET3D_RIG_PROVIDER=teammate_unirig
  ```
- *ข้อควรระวัง License:* เลือกใช้ **`UniRig` (`MIT`)** หรือ **`MagicArticulate`/`Puppeteer` (`Apache-2.0`)** และหลีกเลี่ยง `RigAnything` (ติด **Adobe Research License** ห้ามใช้เชิงพาณิชย์)

### สายงานที่ 4 — Core 3D Engine (`E19`) & 3D Room Composer (`E20`) + เส้นทางอัปเกรด v11+
- **Core 3D (`CORE3D_REGISTRY`):** ปัจจุบันใช้ `aligned_uv_auto` (`Hunyuan3D-2mini/2.0` + `E16` SAM 2.1 + `E17/E19` Delight PBR) และพร้อมเสียบ Backbone รุ่นใหม่ในอนาคต (**`TripoSG` MIT**, **`PartCrafter` MIT**, **`TRELLIS.2-4B` MIT**, **`Hunyuan3D 2.1`**) เข้า `CORE3D_REGISTRY` ได้ทันทีโดยไม่กระทบ Live Studio, Room Composer หรือ Auto-Rigging (ดูรายละเอียดเต็มและสูตรรัน M4 vs Colab Pro ใน [V11_3D_QUALITY_UPGRADE_PLAYBOOK.md](./research/V11_3D_QUALITY_UPGRADE_PLAYBOOK.md))
- **Room Composer (`SCENE_REGISTRY`):** รวม `Orient-Anything` (`CC-BY-4.0`, canonical front pose) + LayoutVLM-style Differentiable OBB collision/wall-margin solver (pure CPU) + CC0 glTF packs (`Kenney Furniture Kit`, `Quaternius Interior/Furniture`)

---

## 4. สิ่งที่เตรียมไว้ให้เพื่อนร่วมทีมเริ่มได้ทันที (Starter Kit & Verification)

1. **`src/contracts/`:** สัญญา Interface กลางครบทั้ง 4 ระบบ (`speech.py`, `mesh3d.py`, `rigging.py`, `scene.py`) พร้อม unit test suite ใน `tests/` (รัน `PYTHONPATH=src python3 -m unittest discover -s tests -t . -v` เสร็จใน `<5s` บน CPU!)
2. **`Team_Starter_Kit/`:**
   - `02_sample_glb_for_rigging/` — ไฟล์ `.glb` ตัวอย่าง `19` ชิ้น สำหรับสาย Rig & Animation ทดสอบได้ทันที
   - `03_colab_lora_template/` — Notebook **Colab Free (`T4 15 GB` · FP16 + 4-bit)** ที่รันได้จริง (`01_Colab_Free_T4_Pocket3D_Demo.ipynb`, `02_Colab_Free_T4_QLoRA_Template.ipynb`)
   - `04_dashboard_data/` & `results/metrics.json` — ข้อมูลวัดผลกลางสำหรับสาย Router & Dashboard
   - `05_sample_sand3d_code/` — ตัวอย่างโค้ด `sand3d` สำหรับศึกษาและทดลองคอมไพล์บน CPU/Colab Free
3. **แนวทางการส่งมอบโค้ดสะอาด (Hygiene):** วางโมเดล/แคชขนาดใหญ่ไว้บน External SSD (`HF_HOME`), ไม่ commit `.ipynb` การบ้านส่วนตัวหรือไฟล์น้ำหนักโมเดล (`.safetensors`, `.pt`, `.ckpt`), และให้เครดิต/ไลเซนส์ครบใน [REFERENCES_AND_CREDITS.md](./REFERENCES_AND_CREDITS.md)
