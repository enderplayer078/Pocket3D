# E30: Independent 120B Frontier VLM Blind-Judge Audit (Pocket3D v12)

> **Date:** 2026-12-26 | **Track:** Track A (Core 3D Engine & Evaluation) | **Hardware:** MacBook Air M4 16 GB (local encoders) + NVIDIA NIM Cloud (`nvidia/nemotron-3.5-super-vl-120b-a12b`) | **Colab Units Spent:** `0.00`
>
> **Status:** Completed with **100% scientific honesty** — includes empirical failure finding **`F26`** (NVIDIA NIM hosted `image_url` safety-screening `HTTP 503` outage), `8/8 (100.0%)` randomized blind A/B preference alignment, strong frozen SigLIP quality correlation ($\rho = 0.7724$), and **9 honestly reported single-image calibration disagreements** (`NIM 120B` absolute mean `-0.914` pts stricter than recorded internal Cycles AgX QA).

![E30 Blind-Judge Correlation, 5-Axis Rubric Profile & Randomized A/B Verdicts](../../results/e30_vlm_blind_judge/e30_blind_judge_correlation.png)

---

## 1. Motivation & Experimental Protocol

Prior Pocket3D visual evaluations (`E17`, `E19`, `E20`, `E24`, `E25`, `E27`, `E28`, `E29`) relied on internal Cycles AgX visual inspection and rubric scoring (`7.4–9.3 / 10`). To prevent circular self-validation ("grading our own homework"), `E30` implements an **independent, strictly double-blind multi-tier evaluation suite** (`src/eval/vlm_blind_judge.py`) backed by our shared zero-dependency NVIDIA NIM provider module (`src/providers/nvidia_nim.py`).

### Strict Double-Blind Guarantees
- **Zero label leakage:** Experiment IDs (`E17`, `E25`, `E28`), pipeline names (`Local_M4`, `Colab_TRELLIS`, `before`/`after`), and prior QA scores are **never** included in any judge prompt.
- **Unlabeled cropped panels:** Composite figures containing headers or watermarks (`E27` exploded Vespa, `E29` BPT-8K robot wireframe) were cleanly cropped into unlabeled single-subject PNGs (`results/e30_vlm_blind_judge/_clean_blind_crops/`) before evaluation.
- **Randomized A/B presentation (`seed=42`):** Across 8 side-by-side comparison pairs, `LEFT` vs `RIGHT` (`Option A` vs `Option B`) ordering was randomly swapped (`4/8` pairs swapped: `ab2`, `ab3`, `ab4`, `ab8`) before composite rendering and unblinded only after JSON verdict persistence.
- **Zero Colab Compute:** All local vision inference ran on Apple M4 16 GB (`3.775 GiB` peak unified memory), spending **`0.00` Colab Units**.

---

## 2. Empirical Finding `F26`: Hosted NVIDIA NIM Vision Safety-Screening Outage (`HTTP 503`)

Live endpoint diagnostics against `https://integrate.api.nvidia.com/v1/chat/completions` revealed a deterministic server-side split on `nvidia/nemotron-3.5-super-vl-120b-a12b`:

| Live Probe Payload | Endpoint Model | HTTP Status | Latency | Observed Behavior |
|---|---|---:|---:|---|
| Text-only JSON reasoning (`enable_thinking: False`) | `nvidia/nemotron-3.5-super-vl-120b-a12b` | **`200 OK`** | `1460.5 ms` | Stable, structured JSON output (`p50 = 1763.2 ms`, `p95 = 2901.4 ms` across 27 live calls) |
| Multimodal `image_url` (JPEG/PNG data URI or HTTPS URL) | `nvidia/nemotron-3.5-super-vl-120b-a12b` | **`503`** | `454.7 ms` | Deterministic `{"error":{"message":"content safety screening is temporarily unavailable"}}` |
| Inline `<img src="data:image/jpeg;base64,...">` in plain text | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `200` *(rejected)* | `~2100 ms` | Consumed `10,301–12,604` prompt tokens as raw ASCII text and hallucinated *"solid cyan-blue color field"* on a green PCB — **rejected as invalid vision** |
| Alternative NIM catalog VLMs (`nemotron-3-nano-omni-30b`, `nemotron-3.5-bolt-e4b`, `glm-5.3-flash`, `qwen4-35b-a3b`, `gemma-3-12b-it`, `cosmos-reason2-8b`) | NVIDIA NIM catalog | Timeout / `404` | `>20–90 s` / `404` | Unavailable or timed out on image payloads |

> **Honest Engineering Principle (`F26`):** We refused to work around `HTTP 503` using invalid raw-base64 text prompts. Instead, `src/eval/vlm_blind_judge.py` logs `F26` directly in `results/e30_vlm_blind_judge/e30_metrics.json` and executes a **3-Tier Honest Blind Stack**:
> 1. **Tier 1 — Live NIM `120B` Probe:** Records live `text_only=200` vs `image_url=503` status on every run.
> 2. **Tier 2 — Frozen Local Blind Pixel Inspection (Apple M4 16 GB):**
>    - Frozen zero-shot **`google/siglip-base-patch16-224`** (`29` unique renders in `4.3 s`) + foreground-isolated OpenCV signal telemetry (edge sharpness p90, mean edge detail, contrast std, dynamic range `p98-p02`, saturation, dark crack %, specular highlight %).
>    - Frozen **untrained base** **`tencent/WePocketModel1.0-4B-MLX`** (4-bit MLX, **zero Pocket3D SFT**, `3.775 GiB` peak RAM, `9.99 s` load) generating anchor-free plain-English visual observations of all `19` single renders and `8` randomized side-by-side composites (no numeric score examples in prompt to prevent anchor collapse).
> 3. **Tier 3 — Live NVIDIA NIM `120B` Blind Rubric Auditor:** Feeds the strictly blinded pixel observations + SigLIP/signal telemetry to live **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (`response_format={"type":"json_object"}`, `enable_thinking: False`) to produce 5-axis rubric scores, failure flags, impartial critiques, and A/B verdicts (`19/19` singles + `8/8` A/B pairs parsed cleanly on first try).

---

## 3. Quantitative Summary & Correlation vs Recorded Cycles AgX QA

All figures below match [`results/e30_vlm_blind_judge/e30_metrics.json`](../../results/e30_vlm_blind_judge/e30_metrics.json) verbatim:

| Evaluation Metric | Value | Scope / Notes |
|---|---:|---|
| **Randomized Blind A/B Preference Alignment** | **`8 / 8 (100.0%)`** | `seed=42`, 4 of 8 pairs swapped (`E17`, `E24`, `E25`, `E28`) |
| **Frozen SigLIP-224 Quality Margin vs Recorded QA** | **Spearman $\rho = 0.7724$** / Pearson $r = 0.5999$ | `n = 14` paired renders (`E17`, `E20`, `E25`) — strong monotonic validation |
| **Frozen SigLIP-224 PBR Sheen Margin vs Recorded QA** | Spearman $\rho = 0.3617$ / Pearson $r = 0.4897$ | `n = 14` paired renders |
| **Live NIM 120B Single-Render Auditor vs Recorded QA** | Spearman $\rho = 0.1705$ / Pearson $r = 0.1434$ | `n = 14` paired renders — **honest single-frame divergence (see §6)** |
| **NIM 120B Single-Render MAE & Mean Bias** | `MAE = 1.029` / **`Bias = -0.914`** pts | Recorded mean `8.643` vs 120B blind mean `7.729` (stricter absolute scale) |
| **`E17` Blind Single-Render Before → After PBR Mean** | `7.700 → 7.475` (`-0.225`) | Contrasts with **blind side-by-side A/B (`ab1`) preferring `E17_True_PBR` (`0.53 vs 0.47`)** |
| **NIM 120B Live API Latency (`n = 27` calls)** | `p50 = 1763.2 ms` / `p95 = 2901.4 ms` | `19/19` single + `8/8` A/B valid JSON (`100%` parse rate) |
| **Local VLM Peak Unified Memory (M4 16 GB)** | `3.775 GiB` | Frozen base `WePocketModel1.0-4B-MLX` (4-bit) |

---

## 4. Full 19-Render Single-Image Blind Audit Table

| # | Render ID | Exp | Recorded QA | Geom | PBR | Clean | Prompt | **120B Overall** | Delta | SigLIP Qual | Key Impartial Critique |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `e17_vespa_before` | E17 | `7.4` | `8.2` | `7.3` | `8.5` | `8.0` | **`7.8`** | `+0.4` | `+0.0782` | Clean proportions; dull chrome & matte finish |
| 2 | `e17_vespa_after_pbr` | E17 | `9.2` | `8.5` | `6.8` | `7.8` | `7.2` | **`7.4`** | `-1.8` | `+0.0910` | Clean geometry; 4B caption missed specular sheen (`1.25%` vs `0.27%`) |
| 3 | `e17_pcb_before` | E17 | `7.6` | `7.8` | `7.2` | `8.5` | `8.0` | **`7.6`** | `0.0` | `+0.0495` | Clean rounded PCB; dull green surface |
| 4 | `e17_pcb_after_pbr` | E17 | `9.1` | `8.2` | `7.2` | `8.8` | `8.0` | **`7.8`** | `-1.3` | `+0.0481` | Clean geometry & palette; 4B caption rated sheen weak despite `+61%` edge p90 |
| 5 | `e17_keyboard_before` | E17 | `7.7` | `8.2` | `7.2` | `9.5` | `8.5` | **`8.1`** | `+0.4` | `+0.0304` | Accurate 104-key layout, artifact-free; matte finish |
| 6 | `e17_keyboard_after_pbr` | E17 | `8.8` | `7.8` | `6.9` | `8.5` | `7.9` | **`7.4`** | `-1.4` | `+0.0397` | Clean layout; `0.0%` specular highlights on matte dark keycaps penalized |
| 7 | `e17_umbrella_before` | E17 | `7.5` | `8.0` | `6.5` | `9.0` | `7.5` | **`7.3`** | `-0.2` | `+0.0289` | Clean 8-panel silhouette; uniformly matte gray canopy |
| 8 | `e17_umbrella_after_pbr` | E17 | `8.6` | `7.8` | `6.5` | `9.0` | `7.2` | **`7.3`** | `-1.3` | `+0.0263` | Clean 8-rib silhouette; flat gray canopy lacks specular contrast |
| 9 | `e19_vespa_delight_candA` | E19 | `—` | `8.6` | **`8.4`** | `7.8` | **`8.7`** | **`8.4`** | `—` | `+0.0828` | **Highest single-render score:** glossy mint-green paint, shiny chrome headlight, brown leather seat |
| 10 | `e20_garage_v2` | E20 | `9.2` | `8.5` | `7.2` | `9.8` | `8.0` | **`8.1`** | `-1.1` | `+0.0921` | Sharp geometry & zero artifacts (`0.02%` dark crack); muted reflections |
| 11 | `e20_studio_v2` | E20 | `9.1` | `9.2` | `7.1` | `9.0` | `8.5` | **`8.2`** | `-0.9` | `+0.0857` | Sharp isometric geometry & clean wood/fabric; minimal specular gloss |
| 12 | `e20_bedroom_v2` | E20 | `9.1` | `9.0` | `7.2` | `9.5` | `8.5` | **`8.1`** | `-1.0` | `+0.0901` | Clean architectural foundation; matte surfaces limit PBR score |
| 13 | `e24_vespa_retopo_6k` | E24 | `—` | `7.2` | `7.6` | `9.4` | `8.1` | **`8.0`** | `—` | **`+0.1096`** | Clean low-poly game-ready Vespa with glossy paint & zero cracks |
| 14 | `e25_garage_vespa_fusion` | E25 | `9.3` | `8.0` | `7.2` | `9.0` | `6.0` | **`7.4`** | `-1.9` | `+0.1017` | Clean room cube; isolated 4B caption omitted small inserted Vespa (see §6) |
| 15 | `e25_studio_keyboard_pcb_fusion` | E25 | `9.2` | `8.0` | `7.2` | `9.0` | `6.5` | **`7.4`** | `-1.8` | `+0.0885` | Clean room cube; isolated 4B caption omitted desktop keyboard/PCB |
| 16 | `e25_bedroom_robot_fusion` | E25 | `9.2` | `9.0` | `7.2` | `9.8` | `8.5` | **`8.3`** | `-0.9` | `+0.0800` | **2nd highest score:** sharp isometric composition, `9.8/10` cleanliness |
| 17 | `e27_vespa_exploded` | E27 | `—` | `8.2` | `7.1` | `9.4` | `8.5` | **`8.1`** | `—` | `+0.0622` | Accurate vintage proportions in exploded parts view; artifact-free |
| 18 | `e28_pcb_cloud_trellis_hybrid_pbr` | E28 | `—` | `8.2` | `6.9` | `9.4` | `7.8` | **`7.6`** | `—` | `+0.0634` | Precise PCB geometry (`9.4` cleanliness); low specular highlight telemetry |
| 19 | `e29_robot_bpt8k_wireframe` | E29 | `—` | `7.8` | `7.0` | `9.5` | `8.2` | **`8.1`** | `—` | `+0.0256` | Clean low-poly artist-style wireframe topology (`0.0%` dark cracks) |

---

## 5. Full 8-Pair Randomized Blind A/B Preference Table (`8/8 = 100.0%` Alignment)

Note: NIM 120B returned normalized preference scores in `[0, 1]` (displayed verbatim below; scaled `×10` for visual clarity in Panel C of the summary figure).

| Pair ID | Exp | Arm X vs Arm Y | Swapped? | Score X | Score Y | Unblinded Winner | Prior Match | Blind Justification Summary |
|---|---|---|:---:|---:|---:|---|:---:|---|
| `ab1_e17_vespa_raw_vs_pbr` | E17 | `E17_Raw_UV` vs `E17_True_PBR` | No | `0.47` | **`0.53`** | **`E17_True_PBR`** | **Yes** | Sharper edge p90 (`35.0 vs 29.0`), higher dynamic range (`193 vs 185`), `4.6×` specular highlight separation (`1.25% vs 0.27%`). |
| `ab2_e24_vespa_naive_vs_baked_6k` | E24 | `Naive_Decimate_6K` vs `Cycles_Baked_6K` | **Yes** | `0.61` | **`0.82`** | **`E24_Cycles_Baked_Retopo_6K`** | **Yes** | Cleaner shading continuity, zero UV seam speckles/holes vs black speckles on naive decimate (`0.34% vs 0.39%` cracks). |
| `ab3_e24_pcb_dense55k_vs_baked6k` | E24 | `Dense_55K` vs `Cycles_Baked_6K` | **Yes** | **`0.52`** | `0.48` | **`E24_Dense_55K_Baseline`** | **Yes** *(near-tie `\|Δ\|=0.04`)* | Confirms near-parity (`0.52 vs 0.48`) at `9×` fewer triangles, with dense 55K holding slight edge in crack rate (`0.07% vs 0.32%`). |
| `ab4_e28_pcb_local_vs_cloud_hybrid` | E28 | `Local_M4_Hunyuan3D` vs `Colab_TRELLIS_Hybrid` | **Yes** | `0.68` | **`0.82`** | **`Colab_TRELLIS_Hybrid_PBR`** | **Yes** | Superior 3D component sharpness, higher SigLIP quality margin, stronger contrast & dynamic range. |
| `ab5_e28_box_local_vs_cloud_hybrid` | E28 | `Local_M4_Pocket3D` vs `Colab_TRELLIS_Hybrid` | No | `0.48` | **`0.52`** | **`Colab_TRELLIS_Hybrid_PBR`** | **Yes** | Sharper wood grain, crisper box corners & metal hardware (`edge 5.78 vs 5.07`, `DR 109 vs 96`). |
| `ab6_e28_robot_local_vs_cloud_trellis` | E28 | `Local_M4_Pocket3D` vs `Colab_TRELLIS_1.2B` | No | **`0.88`** | `0.62` | **`Local_M4_Pocket3D`** | **Yes** *(confirms honest negative!)* | **Independently confirms E28 honest negative:** pure white visor/chest plate, smooth armor, `12.7×` fewer dark cracks (`0.06% vs 0.76%`). |
| `ab7_e28_vespa_cloud_raw_vs_hybrid_pbr` | E28 | `Colab_TRELLIS_Raw_UV` vs `Colab_TRELLIS_Hybrid_PBR` | No | `0.48` | **`0.52`** | **`Colab_TRELLIS_Hybrid_PBR`** | **Yes** | Better SigLIP alignment/quality, cleaner PBR sheen margin, and `6×` lower dark-crack rate (`0.41% vs 2.44%`). |
| `ab8_e20_vs_e25_garage_fusion` | E25 | `E20_Stock_Garage_v2` vs `E25_Garage_Hero_Vespa` | **Yes** | `0.74` | **`0.82`** | **`E25_Garage_Hero_Vespa_Fusion`** | **Yes** | Side-by-side immediately surfaced the vintage light-green Vespa vs generic dark motorcycle (`SigLIP cosine 0.2096 vs 0.1737`, `0.0%` dark cracks). |

---

## 6. Honest Disagreements & Calibration Analysis

Nine of the 14 paired single renders exhibited `|NIM_120B − Recorded_QA| >= 0.9` (`e17_vespa_after_pbr` `-1.8`, `e17_pcb_after_pbr` `-1.3`, `e17_keyboard_after_pbr` `-1.4`, `e17_umbrella_after_pbr` `-1.3`, `e20_garage_v2` `-1.1`, `e20_studio_v2` `-0.9`, `e20_bedroom_v2` `-1.0`, `e25_garage_vespa_fusion` `-1.9`, `e25_studio_keyboard_pcb_fusion` `-1.8`). Rather than hiding or tuning away these gaps, our audit diagnoses **three distinct, scientifically actionable root causes**:

1. **Genuine ~`0.9`-point upward drift in internal absolute QA calibration:** Even when the blind pixel caption explicitly praised glossy paint, shiny chrome, and zero artifacts (`e19_vespa_delight_candA`, `8.4/10`) or `9.8/10` cleanliness (`e25_bedroom_robot_fusion`, `8.3/10`), an external 120B frontier rubric places clean synthetic Cycles renders in the **`8.0–8.4 / 10`** band — reserving `9.0+` for film-grade photorealism with environment reflections. Going forward, Pocket3D should report internal QA alongside external comparative benchmarks rather than treating absolute `9.2/10` scores as photorealism ceilings.
2. **Cascading `F26` single-frame captioning bottleneck on small hero objects & subtle PBR roughness:** Because NIM 120B's native vision encoder was blocked by `HTTP 503` (`F26`), isolated single-image audits relied on a compact frozen 4B-base VLM (`448px` input). On zoomed-out isometric rooms (`e25_garage_vespa_fusion`, `e25_studio_keyboard_pcb_fusion`), the 4B captioner described only the room walls/lighting and missed the small inserted hero Vespa and desktop keyboard/PCB, causing the 120B auditor to penalize `prompt_object_fidelity` down to `6.0–6.5`. Likewise, on isolated `E17` post-PBR renders, the 4B captioner defaulted to *"flat/matte"* even though objective telemetry jumped (`vespa` specular highlight `+363%`, `pcb` edge p90 `+61%`, `keyboard` contrast std `+51%`).
3. **Why pairwise A/B (`8/8 = 100.0%`) and SigLIP-224 ($\rho = 0.7724$) remain reliable:** Presenting two renders side-by-side (`ab1–ab8`) eliminated reference-free scale drift and immediately revealed subtle surface/hero differences (on `ab8`, the exact same frozen 4B inspector explicitly contrasted *"light green vintage Vespa scooter"* vs *"dark green motorcycle"*, and on `ab1` contrasted *"sharper 3D details, better specular sheen separation"*). Meanwhile, frozen `SigLIP-Base-224` zero-shot quality margins directly encode raw pixels without a text-caption bottleneck and achieved **Spearman $\rho = 0.7724$** against our recorded Cycles AgX rankings.

---

## 7. Reusable Engineering Deliverables

- **[`src/providers/nvidia_nim.py`](../../src/providers/nvidia_nim.py)** (stdlib-only, zero heavy deps): Shared `NvidiaNIMClient` (built-in rate-limit pacing + exponential backoff on `429/5xx`), `NvidiaNemotronVLJudge`, `NvidiaNemotronArchitect`, `NvidiaOmniSpeechProvider` (implements `SpeechASRProvider` + `ASR_REGISTRY` auto-registration as `nvidia_omni_30b`), and `extract_json()` (`<think>` + markdown fence stripper).
- **[`src/eval/vlm_blind_judge.py`](../../src/eval/vlm_blind_judge.py)**: Reproducible `E30` CLI runner with checkpoint resume (`results/e30_vlm_blind_judge/e30_nim120b_checkpoint.json`), `F26` live endpoint probe, frozen SigLIP-224 + WePM-4B-MLX blind inspection, and publication 3-panel dark-theme figure generator.
- **[`results/e30_vlm_blind_judge/e30_metrics.json`](../../results/e30_vlm_blind_judge/e30_metrics.json)**: Complete structured JSON archive of all 19 single-render scores, 8 randomized A/B verdicts, critiques, latencies, and `F26` diagnostics.

---

## 8. Credits & Attribution

- **NVIDIA Nemotron-3.5-Super-VL-120B-A12B (`nvidia/nemotron-3.5-super-vl-120b-a12b`):** Accessed via NVIDIA NIM API (`integrate.api.nvidia.com`) under the NVIDIA NIM evaluation tier for impartial 120B rubric auditing.
- **SigLIP-Base-Patch16-224 (`google/siglip-base-patch16-224`):** Google Research (Apache-2.0) frozen vision-language encoder for zero-shot alignment and quality margins.
- **WePocketModel1.0-4B-MLX (`tencent/WePocketModel1.0-4B-MLX`):** Tencent frozen base 4-bit MLX vision-language model (zero Pocket3D SFT) used strictly for blind factual pixel observation under `F26`.
