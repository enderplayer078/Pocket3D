# Experiment E21 — Offline Bilingual Thai / EN / Isan Speech-to-3D & TTS Pipeline (`Track 1`)

- **Date:** 2026-12-25
- **Hardware:** MacBook Air M4 (`16 GB` Unified Memory · External SSD `/Volumes/A/AI Workshop II`, `0` internal SSD model/venv/cache writes)
- **Compute Used:** **`0.00` Colab Pro Compute Units** (`100%` local M4 MLX / MPS / ONNX CPU)
- **Dedicated Venv:** `.venvs/speech-mlx` (Python `3.11.17`, isolated from `.venvs/wepm-mlx`, `.venvs/mesh3d`, and `.venvs/sand3d-bpy`)
- **Model Storage:** `models/speech/` (`~7.5 GB` total across 4 ASR engines + 1 neural TTS engine)
- **Code Modules:** [src/speech/__init__.py](../../src/speech/__init__.py), [src/speech/asr_providers.py](../../src/speech/asr_providers.py), [src/speech/tts_engine.py](../../src/speech/tts_engine.py), [src/speech/thai_3d_postprocessor.py](../../src/speech/thai_3d_postprocessor.py), [src/speech/voice_to_3d_bridge.py](../../src/speech/voice_to_3d_bridge.py), [src/speech/audio_utils.py](../../src/speech/audio_utils.py), [src/speech/benchmark_e21.py](../../src/speech/benchmark_e21.py)
- **Structured Metrics & Audio Benchmark:** [results/e21_speech/e21_metrics.json](../../results/e21_speech/e21_metrics.json) · [results/e21_speech/bench_manifest.json](../../results/e21_speech/bench_manifest.json)

---

## 1. Research Question & Plug-and-Play Architecture

> **RQ (`E21`):** Which local offline ASR and TTS engines deliver the best accuracy, latency, and RAM footprint for **bilingual Thai / English / Thai-EN code-switched / Isan 3D design voice commands** on a `16 GB` MacBook Air M4, and can real noisy ASR transcripts drive `HybridRouter` + zero-glossary `WePM-4B-v9-WiSE25-MLX` reliably behind a **1-env-var hot-swappable plugin contract**?

### Plug-and-Play Contract Architecture (`src/contracts/speech.py`)

Every ASR and TTS backend implements `SpeechASRProvider` or `SpeechTTSProvider` from [src/contracts/speech.py](../../src/contracts/speech.py) and registers lazily onto `ASR_REGISTRY` / `TTS_REGISTRY` (zero heavy ML imports at startup; importable across Python `3.11` and `3.13`). Swapping in a teammate's custom fine-tuned Thai Whisper+LoRA, PoopeyASR, or custom Thai TTS requires **1 environment variable and ZERO edits to Core 3D or Live Studio**:

```bash
# Option A: HTTP Webhook microservice (e.g. teammate's FastAPI/Gradio custom Whisper+LoRA)
export POCKET3D_ASR_PROVIDER=http_webhook
export POCKET3D_ASR_WEBHOOK_URL="http://127.0.0.1:8001/transcribe"

# Option B: Local Python class/callable plugin
export POCKET3D_ASR_PROVIDER=teammate_plugin
export POCKET3D_ASR_PLUGIN_SPEC="my_pkg.thai_asr:CustomWhisperLoRA"

# Option C: Separate-venv CLI subprocess plugin
export POCKET3D_ASR_PROVIDER=teammate_plugin
export POCKET3D_ASR_PLUGIN_CMD="/path/to/venv/bin/python infer.py {audio_path} --lang {language}"
```

Both `http_webhook` (tested live against a local stdlib HTTP mock server) and `teammate_plugin` CLI hot-swap were verified `PASS` (`http_webhook_swap_ok: true`, `teammate_cli_plugin_ok: true` in [e21_metrics.json](../../results/e21_speech/e21_metrics.json)). Wave 2 Live Studio helpers (`transcribe_audio_bytes()`, `synthesize_status_wav()`, `list_speech_providers()`) are exposed from [voice_to_3d_bridge.py](../../src/speech/voice_to_3d_bridge.py) with structured JSON + `ok` boolean and safe offline error handling (`status="failed"`, `is_valid() == True`).

---

## 2. Benchmark Dataset & Honest Synthetic-Audio Caveat (`E21-Pocket3D-Bilingual-Speech-20`)

We built a reproducible **20-utterance bilingual 3D command audio suite** (`results/e21_speech/bench_audio/`, `16 kHz` mono `16-bit` PCM WAV, total audio `79.15s`, mean `3.96s/clip`) spanning four language groups and three Pocket3D studio intents (`create_3d`, `recolor_edit`, `scene_room`):

- **Standard Thai (`th`, `n=9`):** Vespa scooter, oak table `150 cm` CAD, green PCB with chips & capacitors, curved-handle black umbrella, Ferrari red recolor edit, isometric classroom with blackboard & `6` desks, three-blade desktop fan (Thai homonym trap), teak bookshelf `180 cm` CAD, steel flange `120 mm` CAD.
- **Isan-Lexical Thai (`isan`, `n=2`):** `"เฮ็ดโมเดลกระติ๊บข้าวเหนียวไม้ไผ่สานแบบอีสาน"`, `"สร้างเฮือนไม้ทรงอีสานมีบันไดไม้กับชานเรือน"`.
- **Thai-EN Code-Switched (`mixed`, `n=5`):** `"หุ่นยนต์ฮีโร่ท่า A-Pose สำหรับใส่กระดูก"`, Mechanical gaming keyboard, Ergonomic chair `85 cm`, Minimal brass desk lamp + LED, Low-Poly silver knight for Unity.
- **English (`en`, `n=4`):** Vintage mint green Vespa, oak dining table `160 cm`, symmetrical A-pose samurai hero for rigging, cozy isometric study room.

> **Scientific Honesty Caveat (Synthetic TTS Audio):** `19/20` clips were synthesized with `edge-tts` neural voices (`th-TH-PremwadeeNeural`, `th-TH-NiwatNeural`, `en-US-AriaNeural`, `en-US-GuyNeural`), and `1/20` (`u03_pcb_th`) fell back cleanly to offline macOS `say -v Kanya` after a transient `ConnectionClosedBeforeAudio` error (logged per clip in [bench_manifest.json](../../results/e21_speech/bench_manifest.json)). Clean synthetic speech has lower room reverberation and accent variance than live microphones — and central-Thai neural TTS mispronounces the Isan verb `"เฮ็ด"` (`u11`) and English loanwords like `"A-Pose"` (`u05`) and `"Low-Poly"` (`u16`). Real-world WER/CER on noisy rooms or native Khon Kaen Isan speakers will differ and should be measured on human mic recordings in Wave 2.

---

## 3. Controlled Local ASR Benchmark (`20` Bilingual 3D Commands, Isolated Subprocesses)

Each ASR configuration was run in its **own fresh isolated subprocess** on the exact same `20` `.wav` files with `language="auto"` (no oracle language hints) after 1 warmup call so **Peak RSS**, **Peak Metal**, and **warm latency** are uncontaminated. Scoring follows the Thai ASR Leaderboard convention: space-stripped NFKC lowercase **CER** (`CER_ns`), space-preserving **CER** (`CER_sp`), **bilingual WER** using `pythainlp.tokenize.word_tokenize(..., engine="newmm")` for Thai/mixed utterances, and **3D Domain Keyword Exact-Match** across `66` ground-truth 3D terms (`strict` and `num-aware` accepting Thai number words for Arabic digits).

| # | Local Offline ASR Engine (All `models/speech/`, `language="auto"`) | Params / Disk | Overall `CER_ns` ↓ | Overall `WER` ↓ | `th` CER (`n=9`) | `isan` CER (`n=2`) | `mixed` CER (`n=5`) | `en` CER (`n=4`) | 3D KW Exact (Num-Aware) ↑ | Warm Lat / Clip (RTF · ×RT) | Peak RSS (Metal) | License / Gate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **`openthaiv21_mlx`** *(our FP16 MLX conversion of `iapp/OpenThai2.1-ASR-Offline-20261212`)* 🏆 | `809M` / `1.54 GB` | **`9.91%`** | **`18.42%`** | **`7.89%`** | `13.96%` | **`19.55%`** | **`0.39%`** | **`77.3%`** (`78.8%`) | `5.452s` (`1.378` · `0.73×`) | `1.51 GiB` (`1.99 GiB`) | OpenThai Comm. v1.1 (`≤$10M` free, ungated) |
| 2 | `openthaiv21_offline` (`transformers` MPS, `beam=5`, iApp default) | `809M` / `3.09 GB` | `9.99%` | `18.80%` | **`7.89%`** | `13.96%` | **`19.55%`** | `0.79%` | **`77.3%`** (`78.8%`) | `6.303s` (`1.593` · `0.63×`) | `3.58 GiB` *(MPS `2.08`)* | OpenThai Comm. v1.1 (ungated) |
| 3 | `openthaiv21_offline` (`transformers` MPS, `beam=1`, greedy) | `809M` / `3.09 GB` | `10.64%` | `19.13%` | `9.51%` | `13.96%` | **`19.55%`** | **`0.39%`** | `75.8%` (`77.3%`) | `5.144s` (`1.300` · `0.77×`) | `3.61 GiB` *(MPS `2.05`)* | OpenThai Comm. v1.1 (ungated) |
| 4 | **`poopey_asr`** (`pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx`, INT8 ONNX CPU) ⚡ | `50.5M` / **`55 MB`** | `17.66%` | `35.23%` | `18.94%` | `8.14%` | `24.59%` | `10.84%` | `65.2%` (`71.2%`) | **`0.046s`** (**`0.012` · `86.46×`**) | **`0.46 GiB`** *(CPU only)* | CC-BY-SA-4.0 / Apache-2.0 *(upstream `paxalabs` gated)* |
| 5 | `mlx_whisper_turbo` (`mlx-community/whisper-large-v3-turbo`, MLX FP16 baseline) | `809M` / `1.54 GB` | `17.24%` | `44.15%` | `17.10%` | `18.78%` | `29.18%` | `1.89%` | `56.1%` (`56.1%`) | `5.176s` (`1.308` · `0.76×`) | `1.91 GiB` (`1.99 GiB`) | MIT (ungated) |
| 6 | `thonburian_whisper` (`biodatlab/whisper-th-medium-combined`, MPS `beam=1`) | `769M` / `1.53 GB` | `69.19%` | `103.19%` | `15.73%` | **`4.65%`** | `28.51%` | `272.58%` | `51.5%` (`54.5%`) | `3.874s` (`0.979` · `1.02×`) | `0.63 GiB` *(MPS `1.70`)* | Apache-2.0 (ungated) |

### Key ASR Engineering & Scientific Findings

1. **OpenThai2.1 MLX FP16 Conversion (`convert_hf_whisper_to_mlx`) Wins Accuracy & Cuts Host RSS by `2.4×`:**
   - Converting `iapp/OpenThai2.1-ASR-Offline-20261212` from `3.09 GB` FP32 `transformers` safetensors into `1.54 GB` native Apple Silicon MLX FP16 achieved the **best overall accuracy (`CER 9.91%`, `WER 18.42%`, `77.3%` 3D keyword match, `0.39%` EN CER)** while slashing host RSS from `3.58–3.61 GiB` down to **`1.51 GiB`** (`1.99 GiB` Metal peak) and outperforming `transformers` `beam=5` (`6.30s → 5.45s`).
   - **Critical MLX Conversion Pitfall Discovered & Fixed:** `OpenThai2.1`'s `generation_config.json` sets `"return_timestamps": false` (trained without timestamp tokens), and `config.json` saves `"use_cache": false`. Running `mlx_whisper` with default `without_timestamps=False` silently truncated opening Thai words (`u05`: dropped `"หุ่นยนต์"`, `u11`: dropped `"เฮ็ดโมเดลกระติ๊บ"`). Setting `without_timestamps=True` + `temperature=0.0` achieved exact parity with `transformers` MPS!
   - **Direct Fine-Tuning Value Proof:** Compared directly against `mlx-community/whisper-large-v3-turbo` (identical `809M` architecture), `OpenThai2.1` reduces overall CER by **`42.5%` relative (`17.24% → 9.91%`)**, overall WER by **`58.3%` relative (`44.15% → 18.42%`)**, and boosts 3D Keyword Exact-Match by **`+21.2` percentage points (`56.1% → 77.3%`)**.
2. **Paxa PoopeyASR `50.5M` INT8 ONNX (`arXiv:2612.05198`) Is a `86.46×` Real-Time CPU Monster (`45.8 ms/clip`, `0.46 GiB` RAM):**
   - **Gated vs. Ungated Honesty:** The official upstream repo `paxalabs/paxa-poopeyasr-50m` returned `HTTP 401` (`gated: auto`, CC-BY-SA-4.0). `PoopeyASRProvider` cleanly supports BOTH the gated upstream path (`source="paxalabs_gated"` with explicit auth instructions: accept CC-BY-SA-4.0 terms on HF → `hf auth login` → `pip install paxa-poopeyasr`) AND PyThaiNLP's public ungated CC-BY-SA-4.0 ONNX export (`pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx`, `~55 MB` INT8) via pure `onnxruntime` CPU!
   - At **`1/16`th the parameters** and **zero GPU/MPS contention** (so it can run concurrently with Hunyuan3D / Blender Cycles!), PoopeyASR ran **`113×` faster than `mlx_whisper_turbo`** (`0.046s` vs `5.18s`), scored **`0.0%` CER** on `u08_fan_homonym_th` and `u12_isan_house_isan`, and beat `mlx_whisper_turbo` on both WER (`35.23%` vs `44.15%`) and 3D Keywords (`65.2%` / `71.2%` vs `56.1%`).
   - **Number-Spelling Tradeoff for CAD Routing:** PoopeyASR spells out every number in Thai words (`"หนึ่งร้อยห้าสิบ"` instead of `"150"`, `"หนึ่งร้อยยี่สิบ"` instead of `"120"`), inflating strict CER on CAD dimension commands (`u02`, `u09`, `u10`, `u14`) and reducing match rate on digit-regex routers unless Thai spoken numbers are normalized to digits!
3. **Honest Negative Result — Monolingual Catastrophic Forgetting in Thonburian Whisper (`biodatlab/whisper-th-medium-combined`):**
   - While Thonburian Whisper performed well on pure Thai (`15.73%` CER) and Isan (`4.65%` CER), it suffered catastrophic Thai-hallucination repetition loops on English prompts under bilingual `language="auto"` (`en` CER **`272.58%`**, e.g. `u17_vespa_en` → `"สร้างรถสีสดสีสีสี..."` `409.1%` CER; `u20_study_room_en` → `"สร้างห้องเรียนการเรียน..."` `482.3%` CER). It is therefore **unsuitable for bilingual Thai/EN Live Studio** without an external language router.

---

## 4. Offline Thai / EN TTS Feedback Benchmark (`src/speech/tts_engine.py`)

We evaluated offline TTS providers on `4` realistic Pocket3D spoken status messages (`2` Thai, `1` Thai-EN mixed, `1` English) and measured **round-trip intelligibility** by transcribing the synthesized `.wav` files back through `openthaiv21_mlx`:

| TTS Provider (`TTS_REGISTRY`) | Offline & License | Languages Tested | OK Clips | Mean Latency (`RTF`) | Round-Trip `CER_ns` ↓ | Notes & Caveats |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`macos_say`** (`Kanya` TH / `Samantha` EN) 🏆 | `100%` offline, built-in macOS (`0 MB` weights) | TH + Mixed + EN | `4/4` | `1579.6 ms` *(warm `636–805 ms`, `RTF 0.10–0.17`)* | **`15.05%`** (`0.0%` EN, `7.9%` TH status) | Zero extra RAM (`1.29 GiB` in JSON reflects shared `openthaiv21_mlx` round-trip check process). Best default for bilingual Thai+EN Live Studio status voice! |
| **`mms_tts_tha`** (`facebook/mms-tts-tha`, VITS) | `100%` offline, `145 MB`, **CC-BY-NC-4.0** (non-commercial) | TH + Mixed *(EN skipped)* | `3/3` | **`769.8 ms`** (`RTF 0.128`, `7.8× RT`) | `24.60%` | Neural Thai VITS on CPU; requires phonetic Thai mapping for English acronyms (`A-Pose`, `GLB`, `CAD`) via `_normalize_text_for_mms_thai()`. |
| **`f5_tts_thai`** (`VIZINTZOR/F5-TTS-THAI`) | Ready-to-enable adapter, **CC-BY-4.0** | TH + EN | *Adapter ready* | — | — | **Storage Safety Warning:** Upstream HF repo is **`102.5 GB`** (dozens of `5.39 GB` optimizer checkpoints under `model/`). Adapter intentionally refuses full snapshot and documents exact 4-file `hf_hub_download` (`model_1000000.pt` `1.35 GB` + `vocab.txt` + `config.json` + `ref_audio.wav`). |

Generated sample WAVs are saved under `results/e21_speech/tts_samples/`.

---

## 5. End-to-End Voice → `HybridRouter` + Zero-Glossary `WePM-4B-v9-WiSE25-MLX` Bridge

Using the **real noisy transcripts** from `openthaiv21_mlx` (never ground-truth text!) on all `20` `.wav` clips for intent classification and on the `10`-clip `bridge_subset` for full **Voice → `HybridRouter` (`src/studio/hybrid_router.py`) + `WePM-4B-v9-WiSE25-MLX` Zero-Glossary Architect JSON** (`4-bit MLX`, `3.947 GiB` Metal peak, `10.11s` cold load):

| End-to-End Metric | Verified Result | Notes |
| :--- | :---: | :--- |
| **All-20 Voice Intent Accuracy** (`create_3d` / `recolor_edit` / `scene_room`) | **`100.0%` (`20/20`)** | Zero misclassifications across `th`, `isan`, `mixed`, `en` |
| **10-Clip `HybridRouter` Route Accuracy** (`text_to_mesh` vs `parametric_cad`) | **`100.0%` (`10/10`)** | Cleanly separated `150 cm` / `120 mm` / `160 cm` CAD from sculpted 3D meshes |
| **10-Clip `WePM-4B` Rest-Pose Accuracy** (`a_pose_front` vs `hero_3_4`) | **`100.0%` (`10/10`)** | Even with ASR noise (`"ท่า AirPods"` on `u05`), `WePM-4B` still selected `character / a_pose_front`! |
| **10-Clip `WePM-4B` Zero-Glossary Architect JSON Validity** | **`100.0%` (`10/10`)** | Valid 4-key JSON blueprints with concrete 3D physical descriptions |
| **10-Clip `WePM-4B` Asset-Type Accuracy** | **`90.0%` (`9/10`)** | See honest acoustic error propagation finding (`F21`) below |
| **Mean End-to-End Voice → Blueprint Latency** (`ASR + Router + WePM-4B`) | **`17.81s`** *(warm `13.0–24.3s`)* | Includes `~5.5s` MLX ASR + `~12.3s` WePM-4B planning (`0` GPU OOMs on `16 GB` M4) |

### Detailed 10-Command End-to-End Voice-to-3D Trace

| Clip (`lang`) | Real `openthaiv21_mlx` Transcript | Route (`GT`) | Asset / Pose (`GT`) | Zero-Glossary `WePM-4B-v9-WiSE25` `core_3d_desc` (excerpt) |
| :--- | :--- | :---: | :---: | :--- |
| `u01_vespa_th` (`th`) | `สร้างรถเวสป้าสีเขียวมิ้น` | `text_to_mesh` ✅ | `vehicle` / `hero_3_4` ✅ | *A mint green vintage Vespa scooter with curved step-through metal body, round headlight...* |
| `u02_oak_table_cad_th` (`th`) | `ออกแบบต้นไม้โอ๊กยาว 150 เซนติเมตร` | `parametric_cad` ✅ | `prop` ❌ (`furniture`) / `hero_3_4` ✅ | *A realistic tall oak tree 150 cm with thick sturdy brown trunk and dense sculpted green foliage...* |
| `u03_pcb_th` (`th`) | `แผงวงจรสีเขียวมีชิปและคาปาซิเกอร์` | `text_to_mesh` ✅ | `prop` / `hero_3_4` ✅ | *A realistic green printed circuit board with rectangular shape, copper traces, solder pads...* |
| `u04_umbrella_th` (`th`) | `ร่มสีดำแบบด้ามจับโค้ง` | `text_to_mesh` ✅ | `prop` / `hero_3_4` ✅ | *A sleek black handheld umbrella with a curved ergonomic handle, closed canopy...* |
| `u05_robot_apose_mixed` (`mixed`) | `หุ่นยนต์ฮีโร่ท่า AirPods สำหรับใส่กระดูก` | `text_to_mesh` ✅ | `character` / `a_pose_front` ✅ | *A heroic humanoid robot with a sleek metallic body, glowing blue visor eyes, chest reactor...* |
| `u08_fan_homonym_th` (`th`) | `สร้างพัดลมตั้งโต๊ะสีขาวแบบสามใบพัด` | `text_to_mesh` ✅ | `prop` / `hero_3_4` ✅ | *A white three-blade desktop fan with a circular metal frame, three angled plastic blades...* |
| `u10_flange_cad_th` (`th`) | `ออกแบบหน้าแปลเหล็กเส้นผ่านศูนย์กลาง 120 มิลลิเมตร` | `parametric_cad` ✅ | `prop` / `hero_3_4` ✅ | *A realistic steel pipe with 120mm outer diameter, featuring a smooth cylindrical body...* |
| `u11_kratib_isan` (`isan`) | `H model กระทิบข้าวเหนียวไม้ไผ่สารแบบอีสาน` | `text_to_mesh` ✅ | `prop` / `hero_3_4` ✅ | *A traditional Thai wooden rice cooker with a round bamboo body, metal lid...* |
| `u17_vespa_en` (`en`) | `create a vintage Mint Green Vespa Scooter with Brown Leather Seat` | `text_to_mesh` ✅ | `vehicle` / `hero_3_4` ✅ | *A vintage mint green Vespa scooter with curved step-through metal body, round headlight...* |
| `u18_table_cad_en` (`en`) | `design an oak wood dining table 160 cm long with four sturdy legs` | `parametric_cad` ✅ | `furniture` / `hero_3_4` ✅ | *A realistic oak wood dining table measuring 160 cm long with four sturdy legs...* |

### Honest Acoustic-to-3D Failure Analysis (`F21`: Phonetic Minimal-Pair Error Propagation)

On `u02_oak_table_cad_th` (`"ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร"`), **every** Thai ASR model (`OpenThai2.1`, `PoopeyASR`, `Thonburian`) transcribed `"โต๊ะไม้โอ๊ค"` (*oak wood table*, `[toʔ-máj]`) as `"ต้นไม้โอ๊ก"` (*oak tree*, `[tôn-máj]`) — a single coda minimal-pair confusion in fast Thai speech. `WePM-4B` faithfully produced a high-quality sculptable oak tree (`asset_type="prop"`), while `"150 เซนติเมตร"` still triggered `parametric_cad`. Similarly, on `u10_flange_cad_th`, `"หน้าแปลนเหล็ก"` (*steel flange*) was transcribed as `"หน้าแปลเหล็ก"` (missing final `-น`), causing `WePM-4B` to describe a steel pipe instead of a bolted flange.

**Actionable Engineering Implications for Wave 2 & Teammate Track 1:**
1. **Live Studio UX:** Always display the editable ASR transcript in the prompt box with a 1-click **Confirm & Generate** flow (never auto-launch a 90s 3D generation blindly on raw ASR text!).
2. **Dual-Engine Default:** Pair **`openthaiv21_mlx`** (highest bilingual accuracy: `9.91%` CER, `1.51 GiB` RSS) for final transcription with **`poopey_asr`** (`45.8 ms`, `0.46 GiB` CPU-only) as an instant live preview / low-RAM mode!
3. **Teammate Track 1 Upgrade Path:** Fine-tuning a lightweight 3D-domain LoRA on `OpenThai2.1` or enabling **PoopeyASR Word Boost** (`โต๊ะไม้โอ๊ค`, `หน้าแปลน`, `A-Pose`, `กระติ๊บ`, `Low-Poly`, `Ergonomic`) drops directly into `ASR_REGISTRY` via `POCKET3D_ASR_PROVIDER=teammate_plugin` or `http_webhook` with zero changes to Core 3D or Live Studio.

---

## 6. Experiment `E21b` — Controlled ASR Post-Correction Ablation (`Course Menu #5`, `F21` Fix)

To resolve `F21` acoustic minimal-pair propagation and `PoopeyASR`'s Thai spelled-out number limitation with **zero GPU overhead (`<0.04 ms/clip`, pure Python stdlib)**, we implemented [src/speech/thai_3d_postprocessor.py](../../src/speech/thai_3d_postprocessor.py) (`postprocess_3d_transcript()`) and wired it cleanly into [voice_to_3d_bridge.py](../../src/speech/voice_to_3d_bridge.py) (`enable_postprocess=True` default) and [multimodal_e2e_cli.py](../../src/studio/multimodal_e2e_cli.py):

1. **Thai Spoken-Number → Arabic Digit Normalizer (`normalize_thai_spoken_numbers()`):** Parses Thai integer phrases (`0–999,999`) preceding CAD dimension units (`เซนติเมตร`, `มิลลิเมตร`, `เมตร`, `นิ้ว`, `องศา`) and furniture counts (`ตัว`, `ชิ้น`, `ชั้น`) while intentionally preserving descriptive Thai idioms (`สามใบพัด`, `สามล้อ`).
2. **Context-Gated 3D Minimal-Pair Disambiguator (`postprocess_3d_transcript()`):** Repairs verified 3D acoustic confusions **only when domain context cues match and botanical guard terms are absent**:
   - `ต้นไม้(โอ๊ก/สัก)` → `โต๊ะไม้(โอ๊ค/สัก)` strictly when paired with furniture/CAD dimension cues (`ออกแบบ`, `ยาว/กว้าง ... ซม./มม.`, `เก้าอี้`) AND zero botanical terms (`ใบไม้`, `รากไม้`, `พุ่มไม้`, `กระถาง`, `ป่า`, `กระบองเพชร`, `บอนไซ`).
   - `หน้าแปลเหล็ก` → `หน้าแปลนเหล็ก`; `คาปาซิเกอร์` → `คาปาซิเตอร์` (in PCB context); `ท่า AirPods` / `symmetrical apos` → `A-Pose` (in rigging/character context); `กระทิบ` / `ไม้ไผ่สาร` → `กระติ๊บ` / `ไม้ไผ่สาน` (in Isan basket context); lamp `สไตล์มินิมัส` + `ไฟเหล็ก` → `สไตล์ Minimal` + `ไฟ LED`; common loanword spelling normalization (`สีเขียวมิ้นต์`, `สีแดงเฟอร์รารี`, `Mechanical`).

### Controlled Before-vs-After Ablation (`20` Saved `E21` Transcripts + Live `WePM-4B` Re-Eval)

| ASR Engine (`20` Clips, Pure CPU Post-Proc) | Stage | `CER_ns` ↓ | `WER` ↓ | 3D KW Exact ↑ | CAD Dim Regex (`n=5`) ↑ | CAD Route (`n=5`) ↑ | Intent (`n=20`) ↑ | Pure CPU Cost (`20` Clips) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openthaiv21_mlx`** | Before (`E21`) | `9.91%` | `18.42%` | `77.27%` (`51/66`) | `80.0%` (`4/5`) | `5/5` | `20/20` | — |
| **`openthaiv21_mlx` + Post-Corr** | **After (`E21b`)** | **`4.17%`** (`-5.74 pp`) | **`5.36%`** (`-13.05 pp`) | **`95.45%`** (`63/66`, `+18.18 pp`) | **`100.0%`** (`5/5`, `+20.0 pp`) | **`5/5`** | **`20/20`** | **`0.738 ms`** (`0.037 ms/clip`) |
| **`poopey_asr`** (`50.5M` INT8 ONNX) | Before (`E21`) | `17.66%` | `35.23%` | `65.15%` (`43/66`) | `0.0%` (`0/5`) | `2/5` | `20/20` | — |
| **`poopey_asr` + Post-Corr** | **After (`E21b`)** | **`7.04%`** (`-10.61 pp`) | **`17.06%`** (`-18.17 pp`) | **`87.88%`** (`58/66`, `+22.73 pp`) | **`80.0%`** (`4/5`, `+80.0 pp`) | **`5/5`** (`+3`) | **`20/20`** | **`0.345 ms`** (`0.017 ms/clip`) |

- **Live Zero-Glossary `WePM-4B-v9-WiSE25-MLX` Bridge-10 Re-Evaluation (`3.947 GiB` Metal):**
  - **Route Accuracy:** `100.0%` (`10/10`) · **Rest-Pose Accuracy:** `100.0%` (`10/10`) · **Architect JSON Valid:** `100.0%` (`10/10`)
  - **Asset-Type Accuracy:** **`90.0%` → `100.0%` (`10/10`, `+10.0 pp`)**!
  - **Concrete Semantic Upgrades Confirmed Live on `WePM-4B`:**
    - `u02_oak_table_cad_th`: `"ออกแบบต้นไม้โอ๊กยาว 150 เซนติเมตร"` (`asset=prop`, oak tree) → `"ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร"` (**`asset=furniture`**, *"A 150 cm long wooden dining table with rectangular top, four sturdy straight legs, and a central metal support frame, crafted in natural oak wood..."*).
    - `u10_flange_cad_th`: `"หน้าแปลเหล็ก"` → `"หน้าแปลนเหล็ก"` (now includes *"flared mounting flange at one end"*).
    - `u11_kratib_isan`: `"กระทิบข้าวเหนียวไม้ไผ่สาร"` (was *"wooden rice cooker"*) → `"กระติ๊บข้าวเหนียวไม้ไผ่สาน"` (**upgraded to *"A traditional Thai woven bamboo rice basket with oval woven body..."***!).
- **Botanical & Idiom Anti-Regression Guard (`12/12` = `100.0%` PASS, `0` False Rewrites):** Verified across `12` genuine plant/tree/idiom prompts (`สร้างต้นไม้ใหญ่พุ่มใบสีเขียวหนาแน่น`, `สร้างต้นกระบองเพชรในกระถางดินเผา`, `โมเดลต้นไม้โอ๊กสูง 3 เมตร มีใบไม้หนาทึบและรากแข็งแรง`, `ออกแบบต้นไม้บอนไซในกระถางเซรามิก`, `ต้นไม้สักในป่าพร้อมลำต้นและกิ่งก้าน`, `สร้างพัดลมตั้งโต๊ะสีขาวแบบสามใบพัด`, `สร้างรถตุ๊กตุ๊กสามล้อแบบไทย`, `หุ่นยนต์สีขาวใส่หูฟัง AirPods`, `ต้นไม้ปลอมสีเขียวสูง 150 เซนติเมตรในกระถาง`, etc.) — **zero** plants turned into tables, **zero** headphone AirPods turned into A-Pose, and **zero** idiomatic numbers corrupted.
- **Honest Caveat (In-Domain Evaluation):** Because these deterministic rules were designed directly from the `F21` error taxonomy observed on `E21-Pocket3D-Bilingual-Speech-20`, the `E21b` CER/WER numbers measure *in-domain* post-correction efficacy (`u18_table_cad_en`'s PoopeyASR English mishear `"unde sixty cm"` remains uncorrected `4/5` CAD dims). Generalized out-of-domain robustness on unseen human microphone commands remains a Wave 4 evaluation target (e.g., neural LLM/LoRA post-correction or PoopeyASR Word Boost). All structured numbers are logged under `e21b_postcorrection_ablation` in [results/e21_speech/e21_metrics.json](../../results/e21_speech/e21_metrics.json).
