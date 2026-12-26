# Experiment E32 — Opt-In NVIDIA NIM Frontier Provider & Live Studio Integration (`src/providers/nvidia_nim.py`)

**Date:** `2026-12-26` · **Version:** Pocket3D v12 (`E30–E32`)  
**Hardware:** Apple MacBook Air M4 (`16 GB` Unified Memory · External SSD `/Volumes/A/AI Workshop II` · `~/.cache/huggingface = 36 KiB`) + Opt-In Cloud NVIDIA NIM Build API (`https://integrate.api.nvidia.com/v1/chat/completions`)  
**Colab Pro Compute Units Spent:** **`0.00` Units** (`197.60 / 200.00` remaining · `Active assignments: 0`)  
**Related Reports:** [E30 120B VLM Blind-Judge Audit](E30_120b_vlm_blind_judge.md) · [E31 Local M4 vs Cloud Pareto](E31_local_vs_cloud_frontier_pareto.md) · [FINAL_REPORT.md](../FINAL_REPORT.md)

---

## 1. Objective & Design Principles

Pocket3D is architected from day one as a **100% offline-first** bilingual 3D creation studio on a `16 GB` MacBook Air M4. In **v12 (`E30–E32`)**, we introduced an **opt-in cloud frontier bridge** to the NVIDIA NIM Build API (`integrate.api.nvidia.com/v1`) without violating any offline, privacy, or zero-dependency contract invariants:

1. **Zero-Dependency Portability (`src/providers/nvidia_nim.py`):** Pure Python stdlib (`urllib.request`, `json`, `base64`, `time`, `re`, `pathlib`) with lazy-imported `PIL` (and raw PNG fallback) and **zero** top-level `from src.` imports — imports cleanly in isolated `/tmp python -I` across every Pocket3D venv (`.venvs/mesh3d` Python 3.11, `.venvs/sand3d-bpy` Python 3.13, `.venvs/speech-mlx`, `.venvs/wepm-mlx`).
2. **Strict Offline-Safe Graceful Degradation:** If no `NVIDIA_API_KEY` is configured (or the host has no internet access, or when hosted on static GitHub Pages), Pocket3D stays **100% operational with zero exceptions, zero 404s, and zero UI regressions**. Local offline `openthaiv21_mlx` / `poopey_asr` remain the default `ASR_REGISTRY` providers.
3. **Zero-Leak Secret Discipline:** API credentials live strictly in environment variables (`NVIDIA_API_KEY`) or a gitignored local `.env` file (`chmod 600`). Secret bytes are never printed, logged, serialized into `metrics.json`, or returned by any HTTP endpoint, and `src/eval/pre_publish_audit.py` hard-blocks NVIDIA API key tokens (matching the standard `nvapi` + hyphen prefix) across every repository file.
4. **Resilience Against Cloud Failure Modes (`F25` & `F26`):** Live studio and CLI flows explicitly handle both empirically discovered v12 cloud failure modes — **`F25`** (Nemotron-3 Nano Omni Thai phonetic mishearing & reasoning-token exhaustion) and **`F26`** (hosted `nemotron-3.5-super-vl-120b-a12b` deterministic HTTP 503 on `image_url` payloads) — by falling back cleanly to local M4 modules.

---

## 2. Architecture of `src/providers/nvidia_nim.py`

![Pocket3D v12 NVIDIA NIM Frontier Suite (E30-E32)](../../results/figures/e30_e32_v12_nvidia_nim_suite.png)

### 2.1 Core Configuration & Credential Loader

| Symbol / Constant | Role & Verified Behavior |
| :--- | :--- |
| `NVIDIA_NIM_ENDPOINT` | `"https://integrate.api.nvidia.com/v1/chat/completions"` (OpenAI-compatible HTTPS API) |
| `DEFAULT_VL_JUDGE_MODEL` | `"nvidia/nemotron-3.5-super-vl-120b-a12b"` (`120B` total / `12B` active hybrid Mamba-Transformer MoE VL judge) |
| `DEFAULT_ARCHITECT_MODEL` | `"nvidia/nemotron-3.5-lightning-30b-a3b"` (`30B` total / `3B` active fast reasoning & JSON planner) |
| `DEFAULT_OMNI_MODEL` | `"nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"` (`30B` total / `3B` active audio+vision+text omni model) |
| `load_nvidia_api_key(env_path=None)` | Reads `os.environ["NVIDIA_API_KEY"]` first, then falls back to workspace-root `.env` (strictly `KEY=VALUE` parse, quote-stripping, never raises, never logs key material) |
| `is_available(env_path=None)` | Returns `True` iff a non-empty key (`len >= 8`) is resolved; drives offline-safe gating across Live Studio & unit tests |
| `encode_image_data_uri(path, max_side=768, jpeg_quality=88)` | Resizes render thumbnails safely via lazy `PIL` into compact JPEG data URIs (with raw PNG base64 fallback if `PIL` is absent) |
| `extract_json(text)` | Strips `<think>...</think>`, unclosed `<think>` reasoning traces, and markdown code fences, then recovers the first valid JSON object/array via `json.JSONDecoder.raw_decode` (yielded `100%` first-try JSON parse across all `27/27` live `E30` calls) |

### 2.2 Rate-Limited Client & Three Pluggable Adapters

1. **`NvidiaNIMClient(min_interval_sec=1.65, max_retries=4, timeout_sec=120.0)`**
   - Enforces polite developer-tier pacing (`~36 RPM`, safely below the `40 RPM` NIM free preview cap) and exponential backoff on transient HTTP `429 / 500 / 502 / 503 / 504` responses while returning `(status_code, response_dict, latency_ms)`.
   - Never prints authorization headers or raw API key strings in tracebacks or error dicts.
2. **`NvidiaNemotronVLJudge`** (`.score_single_render()`, `.compare_ab_pair()`)
   - Powers both `E30` blind evaluation and the Live Studio `"120B AI Critique (NIM)"` button.
   - Emits calibrated rubric JSON (`overall`, `geometry`, `material_pbr`, `prompt_fit`, `strengths`, `defects`, `summary`) and randomized A/B preference verdicts.
3. **`NvidiaNemotronArchitect`** (`.generate_json()`)
   - Powers `E31` cloud `30B` & `120B` `E11-Bench-50` benchmarks (Task A zero-glossary Thai routing + Task B CIELAB multi-part recoloring) and zero-shot Thai ASR post-correction.
4. **`NvidiaOmniSpeechProvider`** (`provider_id = "nvidia_omni_30b"`, implements `src/contracts/speech.py:SpeechASRProvider`)
   - Encodes `.wav` inputs to `input_audio` base64 (`wav`) payloads for `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`.
   - Registered lazily via `register_nvidia_providers()` on `ASR_REGISTRY` with **`default=False, priority=2`** so local `openthaiv21_mlx` and `poopey_asr` always stay primary.
   - Because **`F25`** proved `Omni-30B` fails Thai speech (`content=""` after `1,536` reasoning tokens) despite `0.0%` CER on English, `nvidia_omni_30b` is explicitly documented as an **opt-in English/experimental cloud probe**, never a Thai default.

---

## 3. Live Studio Integration (`src/studio/live_backend.py` & `web/`)

To integrate NVIDIA NIM cleanly into Pocket3D Live Studio (`python3 web/serve.py --port 8765`) without breaking static GitHub Pages (`enderplayer078.github.io/Pocket3D/`):

| Surface / Endpoint | Opt-In Online Behavior (`NVIDIA_API_KEY` Set) | Offline / Static Pages Behavior (No Key / GitHub Pages) |
| :--- | :--- | :--- |
| **`GET /api/providers`** | Lazily runs `register_nvidia_providers()` (exposing `nvidia_omni_30b` on `ASR_REGISTRY`) and returns safe `nvidia_nim` metadata (`available: true`, model IDs, `key_source: "env"\|"dotenv"`, `f26_vision_fallback: true`) — **zero key chars leaked** | Returns `nvidia_nim: {available: false, key_source: null, ...}` cleanly with HTTP `200`; all 4 local tracks stay `default` |
| **`POST /api/vlm-critique`** | Validates render path strictly inside `results/` or `web/assets/` (HTTP `400` on `..` or absolute paths); attempts live `120B` VL critique and, on deterministic `F26` HTTP `503` (`content safety screening is temporarily unavailable`), transparently falls back to **local OpenCV/signal telemetry + live `120B` text rubric auditor** (`mode: "nim_120b_telemetry_fallback"`) | Returns clean HTTP `503` JSON (`{ok: false, offline: true, error: "NVIDIA_API_KEY not configured"}`) without raising uncaught exceptions |
| **Live Studio UI (`web/js/live_studio.js`)** | Shows and enables `"120B AI Critique (NIM)"` button next to showcase renders on live local `:8765` backend when `nvidia_nim.available === true`; displays rubric breakdown + honest `F26` fallback badge | Hidden/disabled cleanly on static GitHub Pages (`window.location.hostname` guard) — **zero 404s, zero console errors** |

### Security & Pre-Publish Audit Enforcement
1. **Path Traversal Protection:** `POST /api/vlm-critique` resolves requested image paths via `Path.resolve()` and strictly enforces membership inside `REPO_ROOT / "results"` or `REPO_ROOT / "web" / "assets"`. Any `../` escape or absolute path outside those two directories is rejected with HTTP `400`.
2. **Secret-Leak Hard Blocker:** `.env` is listed in `.gitignore` with `chmod 600` permissions on External SSD. `src/eval/pre_publish_audit.py` scans every tracked and untracked text/code/doc/web file for NVIDIA API key prefixes (`nvapi` + hyphen), GitHub tokens, Google API keys, and local macOS/Obsidian paths before any commit or push.

---

## 4. Synthesis of `E30–E32`: Why Local-First + Opt-In Cloud Wins

Across `E30`, `E31`, and `E32` (**`0.00` Colab Units spent**), evaluating NVIDIA's `30B–120B` frontier models alongside our `16 GB` MacBook Air M4 stack crystallized a clear engineering thesis:

| Capability | Local MacBook Air M4 (`$0` · Offline) | Cloud NVIDIA NIM (`30B–120B` · Opt-In) | Pocket3D v12 Production Decision |
| :--- | :--- | :--- | :--- |
| **Thai/EN/Isan Speech ASR (`E21/E26/E31`)** | `OpenThai2.1-MLX + E21b` **`4.17%` CER**; `PoopeyASR + E21b` **`~30 ms`, `7.04%` CER** | `Omni-30B` **`0.0%` CER on EN**, **fails Thai (`F25`, `content=""`)** | **Local M4 Mandatory Default** (`nvidia_omni_30b` opt-in EN probe only) |
| **Thai 3D ASR Post-Correction (`E21b/E31`)** | `thai_3d_postprocessor.py` **`0.017–0.037 ms`**, **`4.17%` CER**, `12/12` plant guards | `Nemotron-3.5-30B` `932–948 ms` (`9.29%` CER, good OOD English typo repair) | **Local `E21b` Default (`25,600–54,200×` faster)**; optional `30B` OOD fallback |
| **Thai 3D Planning & CIELAB Recolor (`E11/E31`)** | **`WePM-4B-WiSE25` `0.8757`** (beats `7.5×` Cloud `30B` `0.8364`!) · **`WiSE45` Task B `0.9542`** (beats `30×` Cloud `120B` `0.9299`!) | **`Nemotron-3.5-120B` `0.9510`** Composite (`Task A 0.9721`, `0` traps) | **Local `WePM-4B-WiSE25/45` Default**; Cloud `120B` optional high-difficulty verifier |
| **3D Visual QA & Render Auditing (`E30/E32`)** | Frozen `SigLIP-224` (**`ρ = 0.7724`** vs QA) + OpenCV telemetry + untrained `WePM-4B` (`3.78 GiB`) | `Nemotron-3.5-120B` Blind Auditor (**`8/8 = 100%` A/B agreement**, `-0.914` strict scale; **`F26` HTTP 503** on hosted `image_url`) | **Local Telemetry + Opt-In `120B` Rubric Auditor** via `/api/vlm-critique` with automatic `F26` fallback |

### Key Takeaway
Cloud APIs can experience sudden modality outages (`F26` HTTP 503) and severe low-resource language blind spots (`F25` Thai phonetic failure), whereas a domain-adapted `4B` model + deterministic `<0.04 ms` post-processor running locally on a `16 GB` laptop beats a `7.5×` larger zero-shot cloud `30B` model overall and beats a `30×` larger `120B` model on specialized CIELAB multi-part recoloring. Treating NVIDIA NIM strictly as a **zero-dependency, offline-safe opt-in provider** gives Pocket3D v12 the best of both worlds: unstoppable local privacy/reliability plus frontier `120B` auditing whenever online.

---

## 5. Verification Checklist

- **Standalone Provider Tests (`tests/test_v12_nvidia_nim.py`):** Offline `is_available()`, `load_nvidia_api_key()`, `extract_json()` (including `<think>` stripping & malformed fence recovery), `NvidiaOmniSpeechProvider` offline error contract, `register_nvidia_providers()` preserving local defaults (`default=False`), and Live Studio `/api/vlm-critique` path-traversal rejection (`400`) & offline `503` handling.
- **Zero-Leak Gate:** `python3 src/eval/pre_publish_audit.py` verifies `0` secret leaks, `0` private paths, `0` broken links, and `0` static-page regressions.
- **Colab Pro Budget Impact:** **`0.00` Units** (`197.60 / 200.00` remaining, `Active assignments: 0`).
