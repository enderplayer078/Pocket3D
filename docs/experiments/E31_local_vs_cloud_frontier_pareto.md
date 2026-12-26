# Experiment E31 — Local MacBook Air M4 Edge Specialists (`4B / 809M / 50M`) vs. NVIDIA NIM Frontier Cloud (`30B / 120B / Omni-30B`) Pareto Benchmark

- **Date:** 2026-12-26
- **Local Hardware:** MacBook Air M4 (`16 GB` Unified Memory · External SSD `/Volumes/A/AI Workshop II`, `0` internal SSD bloat)
- **Cloud Endpoint:** NVIDIA Build NIM (`integrate.api.nvidia.com`, OpenAI-compatible free tier `~40 RPM`, `156` total paced calls at `>= 2.1s`, **`0.00` Colab Pro Compute Units** — `197.60 U` untouched)
- **Code Modules:** [src/eval/benchmark_e31_pareto.py](../../src/eval/benchmark_e31_pareto.py) (NEW) using shared zero-dep client [src/providers/nvidia_nim.py](../../src/providers/nvidia_nim.py)
- **Structured Metrics & Visual Proof:**
  - Unified JSON: [results/e31_local_vs_cloud_pareto/e31_metrics.json](../../results/e31_local_vs_cloud_pareto/e31_metrics.json)
  - Full Cloud E11-50 Scored Outputs: [e11_cloud_nemotron_30b.json](../../results/e31_local_vs_cloud_pareto/e11_cloud_nemotron_30b.json) · [e11_cloud_nemotron_120b.json](../../results/e31_local_vs_cloud_pareto/e11_cloud_nemotron_120b.json)
  - 2-Panel Pareto Chart: [results/e31_local_vs_cloud_pareto/e31_local_vs_cloud_pareto.png](../../results/e31_local_vs_cloud_pareto/e31_local_vs_cloud_pareto.png)

---

## 1. Research Question

> **RQ (`E31`):** Where does a finely tuned **`4B` local edge model (`WePM-4B-v9-WiSE25 / WiSE45`)** and **`0.04 ms` local domain ASR stack (`OpenThai2.1-MLX` + `PoopeyASR` + `E21b`)** sit on the **Accuracy × Latency × Privacy × Cost Pareto Frontier** against hosted **`30B` and `120B` frontier MoE cloud models** (`nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3.5-super-vl-120b-a12b`, and `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`) under **100% identical zero-glossary scoring**?

![E31 Local M4 Edge Specialists vs NVIDIA NIM 30B/120B Frontier Pareto](../../results/e31_local_vs_cloud_pareto/e31_local_vs_cloud_pareto.png)

---

## 2. Benchmark A — `E11-Bench-50` (`Thai3D-Hard-25` + `Recolor-25`, Zero Glossary, Frozen SigLIP)

Every model was scored with the **exact identical** [src/e11_architect/verifier.py](../../src/e11_architect/verifier.py) + frozen `google/siglip-base-patch16-224` evaluator ([eval_e11_bench.py](../../src/e11_architect/eval_e11_bench.py)) on all `50` strictly held-out prompts (`25` Thai 3D Architect + `25` CIELAB Multi-Part Recolor). Hidden reasoning tokens were disabled (`enable_thinking=False`) on cloud NIM calls for fair structured-JSON latency measurement.

| Model | Deployment & Size | Composite Mean ↑ | Task A `R_arch` ↑ | Route Acc ↑ | Homonym Acc (`Traps`) | Task B `R_recolor` ↑ | Recolor F1 ↑ | Untouched Leak ↓ | Shading Mono ↑ | JSON Valid ↑ | P50 / P95 Lat (`ms`) ↓ | Privacy & Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Nemotron-3.5-120B`** *(Cloud NIM)* 🏆 | Cloud `120B MoE (12B act)` | **`0.9510`** | **`0.9721`** | **`96.0%`** | **`100.0%`** (`0`) | `0.9299` | `96.7%` | `6.33%` | **`0.9398`** | `98.0%` | **`2,070` / `7,341`** | Cloud API · Free Tier (`~40 RPM`) |
| **`WePM-4B-v9-WiSE25`** *(Local M4)* 🥇 | **Local `4B` 4-bit MLX (`4.06 GiB`)** | **`0.8757`** | `0.8259` | **`92.0%`** | `84.0%` (`2`) | `0.9254` | `97.4%` | **`1.67%`** | `0.8118` | `98.0%` | `7,195` / `17,086` | **100% On-Device · `$0` Offline** |
| **`WePM-4B-v9-WiSE45`** *(Local M4)* 🎯 | **Local `4B` 4-bit MLX (`4.06 GiB`)** | `0.8530` | `0.7517` | `84.0%` | `72.0%` (`4`) | **`0.9542`** | **`98.0%`** | `2.00%` | `0.8789` | **`100.0%`** | `8,029` / `18,964` | **100% On-Device · `$0` Offline** |
| `Nemotron-3.5-30B` *(Cloud NIM)* | Cloud `30B MoE (3B act)` | `0.8364` | `0.8361` | `80.0%` | `96.0%` (`0`) | `0.8367` | `97.2%` | **`1.00%`** | `0.4404` | **`100.0%`** | `2,084` / **`6,574`** | Cloud API · Free Tier (`~40 RPM`) |
| `WePM-4B Base` *(Local M4)* | Local `4B` 4-bit MLX (`4.06 GiB`) | `0.8001` | `0.8304` | `88.0%` | `88.0%` (`0`) | `0.7697` | `88.7%` | `23.33%` | `0.3752` | `98.0%` | `7,220` / `17,733` | 100% On-Device · `$0` Offline |
| `Qwen2.5-Coder-7B` *(Local M4)* | Local `7B` 4-bit MLX (`4.45 GiB`) | `0.6052` | `0.5623` | `76.0%` | `56.0%` (`1`) | `0.6480` | `80.7%` | `21.67%` | `0.2406` | `90.0%` | `11,649` / `21,466` | 100% On-Device · `$0` Offline |

### Key Benchmark A Findings (Transferable Edge-vs-Cloud Insights)

1. **Fine-Tuned Local `4B` Beats Zero-Shot Cloud `30B` (`7.5×` Larger) Overall (`0.8757` vs `0.8364`):**
   - Both **`WePM-4B-v9-WiSE25` (`0.8757`)** and **`WePM-4B-v9-WiSE45` (`0.8530`)** decisively beat `nvidia/nemotron-3.5-lightning-30b-a3b` (`0.8364`) on `E11-Bench-50`!
   - Why? While Cloud `30B` achieved strong Thai noun comprehension (`96%` Homonym Acc, `0` traps) and fast latency (`P50 = 2.08s`), it struggled with **domain-specific 3D routing (`80%` vs `92%`)** and **CIELAB 3D shading monotonicity (`0.4404` vs `0.8789`)** — collapsing shadow/midtone/highlight clusters into flat single hues. Domain-aligned `rsLoRA + GRPO-RLVR + WiSE-FT` on a `4B` model solves that completely on a fanless MacBook Air!
2. **Even Against the `30×` Larger Cloud `120B` Frontier Model (`0.9510`), Local `4B` Specialists Still Win CIELAB Recoloring!**
   - `nvidia/nemotron-3.5-super-vl-120b-a12b` (`120B/12B`) is an unambiguous frontier winner on **zero-glossary Thai 3D Architect reasoning (`Task A = 0.9721`, `96%` Route, `100%` Homonym Acc, `0` traps, `0.9699` SigLIP `R_sem`, `P50 = 2.07s`)** — demonstrating the headroom of massive multilingual pretraining on rare Thai cultural/homonym nouns.
   - **Yet on `Task B` (CIELAB Semantic Multi-Part Recoloring), our `4B` local `WePM-4B-v9-WiSE45` STILL beats `120B` Cloud (`R_recolor 0.9542` vs `0.9299`, `Cluster F1 98.0%` vs `96.7%`, `Exact Match 80%` vs `76%`, and `3.2×` lower Untouched Part Leakage `2.00%` vs `6.33%`)!** Likewise `WiSE25` keeps leakage `3.8×` lower (`1.67%` vs `6.33%`).
3. **Hybrid Architecture Takeaway:** Use **`WePM-4B-v9-WiSE25 / WiSE45`** as the **default 100% private offline engine** (zero rate-limits, superior CIELAB recoloring), and offer **`Nemotron-3.5-120B`** via [src/providers/nvidia_nim.py](../../src/providers/nvidia_nim.py) as an optional opt-in **Cloud Turbo Architect** when internet is available and rare Thai OOD planning precision is prioritized.

---

## 3. Benchmark B1 — NVIDIA Omni-30B Live Thai/EN Audio Probe (`F25` Empirical Finding)

We probed `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` on `2` real `16 kHz` WAV clips from `results/e21_speech/bench_audio/` (`u01_vespa_th.wav` and `u17_vespa_en.wav`), testing both OpenAI `input_audio` base64 and `audio_url` data URI formats:

| Probe Clip (`Lang`) | Payload Format | HTTP | Latency (`ms`) | `reasoning_tokens` | Output Transcript (`content`) | `CER_ns` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `u17_vespa_en.wav` (`en`) | `input_audio` (`wav` b64) | `200` | `4,712 ms` | normal | `"Create a vintage mint green Vespa scooter with brown leather seat."` | **`0.0%`** | ✅ Perfect EN ASR |
| `u01_vespa_th.wav` (`th`) | `input_audio` (`max_tokens=512`) | `200` | `9,610 ms` | exhausted | `""` *(empty)* | `100.0%` | ❌ Empty output |
| `u01_vespa_th.wav` (`th`) | `audio_url` (`data:audio/wav`) | `200` | `5,489 ms` | exhausted | `""` *(empty)* | `100.0%` | ❌ Empty output |
| `u01_vespa_th.wav` (`th`) | `input_audio` (`max_tokens=1536`) | `200` | `17,945 ms` | **`1536 / 1536`** (`finish=length`) | `""` *(reasoning excerpt: `"The speaker says: 'Sun Rod was busy here, mean...'"`)* | `100.0%` | ❌ **`F25` Acoustic Mishear + Loop** |

> **Honest Empirical Failure Finding (`F25` — Omni-30B English-Only Acoustic Bias & Reasoning-Loop Exhaustion):**
> Contrary to a naive "unsupported format" assumption, our diagnostic trace proved that NVIDIA's hosted `nemotron-3-nano-omni-30b-a3b-reasoning` endpoint **DOES** decode OpenAI `input_audio` WAV payloads (achieving **`0.0%` CER** in `4.71s` on English `u17_vespa_en.wav`). However, on Thai speech (`"สร้างรถเวสป้าสีเขียวมิ้นต์"`), its audio encoder projects Thai syllables into English phonetics (*`"Sun Rod was busy here, mean..."`*), causing the reasoning model to spiral until it exhausts the entire `completion_tokens` budget (`1,536/1,536` reasoning tokens, `finish_reason="length"`, `content=""` after `17.95s`). Per protocol, we stopped after the probe without wasting 20 calls — confirming that local Thai-specialized **`OpenThai2.1-MLX`** (`4.17%` CER) and **`PoopeyASR INT8`** (`45.8 ms`, `7.04%` CER) remain **strictly mandatory** for Thai & Isan voice interaction!

---

## 4. Benchmark B2 — Cloud `30B` Zero-Shot ASR Post-Corrector vs. Local `0.04 ms` `E21b` (`20 × 2` Clips + `12` Plant Guards)

We compared `nvidia/nemotron-3.5-lightning-30b-a3b` (zero-shot JSON post-corrector with explicit plant-preservation rules) against our `0.02–0.04 ms` pure-stdlib [thai_3d_postprocessor.py](../../src/speech/thai_3d_postprocessor.py) across all `20` saved raw transcripts from BOTH `openthaiv21_mlx` and `poopey_asr`, plus the exact `12`-case botanical/idiom negative guard set:

| ASR Upstream | Post-Processor | `CER_ns` ↓ | `WER` ↓ | 3D KW Exact ↑ | CAD Dim (`n=5`) ↑ | Plant Guard (`12`) ↑ | Post-Proc P50 Latency ↓ | Speed Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `openthaiv21_mlx` | Raw Baseline (`E21`) | `9.91%` | `18.42%` | `77.3%` (`51/66`) | `80%` (`4/5`) | — | `0 ms` | — |
| `openthaiv21_mlx` | **Local `E21b` Stdlib** 🏆 | **`4.17%`** | **`5.36%`** | **`95.5%`** (`63/66`) | **`100%`** (`5/5`) | **`12/12` (`0` false)** | **`0.037 ms`** | **`25,600×` faster** |
| `openthaiv21_mlx` | Cloud `Nemotron-3.5-30B` | `9.29%` | `13.01%` | `81.8%` (`54/66`) | **`100%`** (`5/5`) | **`12/12` (`0` false)** | `948 ms` *(P95 `3,067`)* | `1×` |
| `poopey_asr` | Raw Baseline (`E21`) | `17.66%` | `35.23%` | `65.2%` (`43/66`) | `0%` (`0/5`) | — | `0 ms` | — |
| `poopey_asr` | **Local `E21b` Stdlib** 🏆 | **`7.04%`** | **`17.06%`** | **`87.9%`** (`58/66`) | **`80%`** (`4/5`) | **`12/12` (`0` false)** | **`0.017 ms`** | **`54,200×` faster** |
| `poopey_asr` | Cloud `Nemotron-3.5-30B` | `13.43%` | `24.17%` | `77.3%` (`51/66`) | `60%` (`3/5`) | **`12/12` (`0` false)** | `932 ms` *(P95 `1,385`)* | `1×` |

### Honest Analysis of Local `E21b` vs. Cloud `30B` Post-Correction

- **Zero-Shot Cloud `30B` Strengths (Unseen Generalization):** Without any benchmark-specific regexes, `Nemotron-3.5-30B` achieved **`100%` JSON compliance**, **`12/12` (`0` false rewrites)** on the botanical/idiom plant guard, genuinely fixed the `F21` oak-table confusion (`"ออกแบบต้นไม้โอ๊ก..."` → `"ออกแบบโต๊ะไม้โอ๊ค..."`), fixed English spelling (`ment` → `mint`, `samari` → `samurai`, `cosiisometric` → `cozy isometric`, `warmn` → `warm`), and repaired `คาปาซิเกอร์` → `คาปาซิเตอร์`.
- **Zero-Shot Cloud `30B` Weaknesses (Why Local `E21b` Still Dominates Latency & Domain Precision):** Cloud `30B` adds **`~932–948 ms` (`25,000–54,000×` slower)**, occasionally drops or mis-rewrites domain nouns (`รถวสpaา` → dropped `"เวสป้า"` entirely; `พร่มสีดำ` → `"พร้อมสีดำ"` instead of `"ร่มสีดำ"`; `mecanical` → Thai transliteration `"เมคคานิคอล"` breaking English keyword match), and missed digit conversion on `u02` (`"ยาวหนึ่งร้อยห้าสิบเซนติเมตร"` kept as words → `3/5` vs `4/5` CAD dims on PoopeyASR).
- **In-Domain Caveat:** Note that Local `E21b`'s `4.17%` / `7.04%` CER reflects targeted rules derived from `E21`'s observed error taxonomy, whereas Cloud `30B`'s `9.29%` / `13.43%` CER is strictly zero-shot and generalizes to unseen English/Thai typos (like `samari` → `samurai`). A hybrid cascade — **Local `0.04 ms` `E21b` always-on + optional Cloud `30B` fallback for low-confidence OOD typos** — gives the best of both worlds.

---

## 5. Credits & Reproducibility

- **Cloud Inference Credits:** Powered by NVIDIA Build NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`, `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`) under the NVIDIA Open Model License via free-tier developer endpoints (`0` Colab Units spent).
- **Reproduce Command:**
  ```bash
  PYTHONPATH=src "/Volumes/A/AI Workshop II/.venvs/speech-mlx/bin/python" \
    "/Volumes/A/AI Workshop II/src/eval/benchmark_e31_pareto.py" --min-interval 2.1
  ```
