# Experiment E26 — Real-World Acoustic & Microphone ASR Robustness (`E21c`) & 3-Turn Thai Voice-Edit Dialogue Session

- **Date:** 2026-12-25
- **Hardware:** MacBook Air M4 (`16 GB` Unified Memory · External SSD `/Volumes/A/AI Workshop II`, `0` internal SSD bloat)
- **Compute Used:** **`0.00` Colab Pro Compute Units** (`100%` local M4 MLX / ONNX CPU / Blender 5.2.5 Cycles AgX)
- **Code Modules:** [src/speech/robustness_bench.py](../../src/speech/robustness_bench.py) (NEW), [src/speech/voice_dialogue_session.py](../../src/speech/voice_dialogue_session.py) (NEW)
- **Metrics & Visual Proofs:**
  - Unified JSON: [results/e26_speech_robustness/e26_metrics.json](../../results/e26_speech_robustness/e26_metrics.json)
  - Full 200-clip acoustic breakdown: [results/e26_speech_robustness/e26_robustness_metrics.json](../../results/e26_speech_robustness/e26_robustness_metrics.json)
  - Robustness Degradation Plot: [results/e26_speech_robustness/e26_asr_robustness_curves.png](../../results/e26_speech_robustness/e26_asr_robustness_curves.png)
  - 3-Turn Voice Dialogue Receipt: [results/e26_speech_robustness/voice_dialogue_vespa/dialogue_session_receipt.json](../../results/e26_speech_robustness/voice_dialogue_vespa/dialogue_session_receipt.json)
  - Real Blender Cycles AgX 3-Step Visual Proof: [results/e26_speech_robustness/e26_voice_dialogue_3turn_cycles.png](../../results/e26_speech_robustness/e26_voice_dialogue_3turn_cycles.png)

---

## 1. Research Questions

1. **Part A (`E21c` Acoustic & Microphone Robustness):** How steeply do our two champion offline Thai/EN/Isan ASR engines — **`openthaiv21_mlx`** (`809M` FP16 MLX) and **`poopey_asr`** (`50.5M` INT8 ONNX CPU) — degrade under realistic **café/classroom noise (`SNR 15 dB` & `8 dB`)**, **laptop-mic bandpass (`300–3400 Hz`) + room reverberation (`RT60 ≈ 0.4s`)**, and **fast speech (`1.20×`)**, and how much accuracy does our zero-GPU **`E21b` post-processor** ([thai_3d_postprocessor.py](../../src/speech/thai_3d_postprocessor.py)) recover across noisy regimes?
2. **Part B (Multi-Turn Thai Voice-Edit 3D Dialogue):** Can a stateful **`VoiceDialogueSession`** chain **3 consecutive Thai spoken commands** (`Create` → `Part-Exact Recolor` → `Auto-Rig & Animate`) over a single evolving `Mesh3DArtifact` → `RigArtifact` while passing `asset_quality_gate.py` (`EXIT=0`) and emitting offline Thai TTS confirmations at every turn?

---

## 2. Part A (`E21c`) — Controlled 5-Condition × 20-Clip Acoustic Robustness Benchmark (`200` Inferences)

All `20` bilingual 3D commands from `E21-Pocket3D-Bilingual-Speech-20` (`9 th`, `2 isan`, `5 mixed`, `4 en`) were deterministically degraded in pure NumPy/SciPy (seeded SHA-256 per `(condition, clip_id)`):

1. **Clean Studio (`clean`):** Original `16 kHz` mono PCM WAV.
2. **Café / Classroom Noise (`noise_snr15`):** `1/f^0.55` pink noise modulated by multi-band syllabic chatter envelopes (`1.4–5.3 Hz`), calibrated against active-speech RMS to **`SNR 15 dB`**.
3. **Heavy Noise (`noise_snr8`):** Same chatter-modulated noise calibrated to **`SNR 8 dB`**.
4. **Laptop Mic + Room Reverb (`laptop_mic_reverb`):** 4th-order zero-phase Butterworth bandpass (`300–3400 Hz`) convolved with a synthetic classroom impulse response (`4` early reflections `12–54 ms` + low-passed exponential tail, **`RT60 = 0.40s`**).
5. **Fast Speech (`fast_speech_1_2x`):** Pitch-preserving **`1.20×`** phase-vocoder time stretch.

![E26 Acoustic & Microphone ASR Robustness Curves](../../results/e26_speech_robustness/e26_asr_robustness_curves.png)

### Complete Degradation Matrix (`Raw → +E21b Post-Correction`, `language="auto"`)

| Engine (`Device / Lat`) | Acoustic Condition | `CER_ns` ↓ (`Raw → +E21b`) | `WER` ↓ (`Raw → +E21b`) | 3D KW Exact ↑ (`Raw → +E21b`) | CAD Dim Regex (`n=5`) ↑ (`Raw → +E21b`) | Intent (`n=20`) ↑ | Mean Lat (`RTF`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openthaiv21_mlx`** (`809M`, Metal) | Clean Studio | `9.91% →` **`4.17%`** | `18.42% →` **`5.36%`** | `77.3% →` **`95.5%`** | `4/5 (80%) →` **`5/5 (100%)`** | `100%` | `2.880s` (`0.728`) |
| **`openthaiv21_mlx`** | Café Noise (`SNR 15 dB`) | `14.44% →` **`6.94%`** | `26.53% →` **`14.77%`** | `72.7% →` **`87.9%`** | `1/5 (20%) →` **`4/5 (80%)`** | `100%` | `5.601s` (`1.415`) |
| **`openthaiv21_mlx`** | Heavy Noise (`SNR 8 dB`) | `18.59% →` **`9.71%`** | `30.82% →` **`19.30%`** | `66.7% →` **`81.8%`** | `1/5 (20%) →` **`4/5 (80%)`** | `100%` | `5.974s` (`1.510`) |
| **`openthaiv21_mlx`** | Laptop Mic + Reverb (`RT60 0.4s`) | `22.31% →` **`15.34%`** | `42.58% →` **`34.26%`** | `57.6% →` **`66.7%`** | `0/5 (0%) →` **`3/5 (60%)`** | `100%` | `5.919s` (`1.407`) |
| **`openthaiv21_mlx`** | Fast Speech (`1.20×`) | `20.26% →` **`17.24%`** | `46.52% →` **`42.63%`** | `51.5% →` **`56.1%`** | `3/5 (60%) →` **`5/5 (100%)`** | `95%` | `6.303s` (`1.911`) |
| **`poopey_asr`** (`50.5M`, INT8 CPU) | Clean Studio | `17.66% →` **`7.04%`** | `35.23% →` **`17.06%`** | `65.2% →` **`87.9%`** | `0/5 (0%) →` **`4/5 (80%)`** | `100%` | **`0.029s`** (`0.007`) |
| **`poopey_asr`** | Café Noise (`SNR 15 dB`) | `19.15% →` **`11.43%`** | `41.34% →` **`31.60%`** | `57.6% →` **`69.7%`** | `0/5 (0%) →` **`4/5 (80%)`** | `100%` | **`0.029s`** (`0.007`) |
| **`poopey_asr`** | Heavy Noise (`SNR 8 dB`) | `25.31% →` **`17.74%`** | `51.21% →` **`42.19%`** | `51.5% →` **`62.1%`** | `0/5 (0%) →` **`4/5 (80%)`** | `100%` | **`0.030s`** (`0.008`) |
| **`poopey_asr`** | Laptop Mic + Reverb (`RT60 0.4s`) | `31.25% →` **`24.21%`** | `58.83% →` **`52.39%`** | `43.9% →` **`50.0%`** | `0/5 (0%) →` **`4/5 (80%)`** | `100%` | **`0.033s`** (`0.008`) |
| **`poopey_asr`** | Fast Speech (`1.20×`) | `34.24% →` **`27.31%`** | `68.65% →` **`62.83%`** | `25.8% →` **`31.8%`** | `0/5 (0%) →` **`4/5 (80%)`** | `90%` | **`0.030s`** (`0.009`) |

### Key Acoustic Robustness Findings

1. **`OpenThai2.1 MLX + E21b` Stays Sub-10% CER Even Under Heavy `SNR 8 dB` Café Chatter (`9.71%` CER, `81.8%` 3D KW, `100%` Intent):**
   - Remarkably, noise pushes raw `OpenThai2.1` to spell out Thai CAD numbers as words (causing raw CAD Dim Regex to collapse from `80%` → `20%` at `15/8 dB` and `0%` under laptop-mic reverb!). Our `E21b` spoken-number normalizer rescues CAD extraction right back up to **`80%` (`4/5`) at `15 dB` / `8 dB`** and **`60%` (`3/5`) under reverb** (+`60 pp` jump!).
2. **`PoopeyASR 50M INT8 + E21b` Holds Flat `80%` (`4/5`) CAD Dimension Extraction Across ALL 5 Conditions at `~30 ms` CPU!**
   - Even at `SNR 8 dB` and `RT60 = 0.4s` reverb, `poopey_asr + E21b` beat `openthaiv21_mlx + E21b` on reverberant CAD dimension recall (`4/5` vs `3/5`) at **`180–200×` faster latency (`0.029–0.033s` vs `5.6–6.3s`)** and zero GPU contention.
3. **Honest Vulnerability Discovery — Fast Speech (`1.20×`) & Room Reverb (`RT60 0.4s`) Are the Hardest Regimes:**
   - Fast speech (`1.20×`) degraded `poopey_asr` 3D KW from `87.9% → 31.8%` (and `openthaiv21_mlx` from `95.5% → 56.1%`) because syllable-rate compression blurs English loanwords (`A-Pose`, `Low-Poly`, `Mechanical`, `Ergonomic`). Live Studio UI should recommend normal speaking cadence + near-field mic (or browser WebAudio noise suppression) and keep editable transcript confirmation enabled.
   - **Caveat:** Degradations are synthetic DSP simulations applied to clean TTS clips rather than live human microphone recordings; real room acoustics with non-stationary speech interference should still be tested with human speakers in a user study.

---

## 3. Part B — Verified 3-Turn Stateful Thai Voice-Edit 3D Dialogue Session (`Vespa`)

`VoiceDialogueSession` ([voice_dialogue_session.py](../../src/speech/voice_dialogue_session.py)) maintains active `Mesh3DArtifact` + `RigArtifact` state across turns, classifying multi-turn `create_3d` / `recolor_edit` / `rig_animate` intents and dispatching cleanly across `ASR_REGISTRY`, `CORE3D_REGISTRY`, `WePM-4B-v9-WiSE45-MLX` + `mesh_color_editor.py`, `RIG_REGISTRY`, `asset_quality_gate.py`, and `TTS_REGISTRY`.

![E26 3-Turn Thai Voice-Edit Vespa Cycles AgX Proof](../../results/e26_speech_robustness/e26_voice_dialogue_3turn_cycles.png)

### Turn-by-Turn Verified Execution Trace (`3/3` OK, `3/3` Quality Gate `EXIT=0`)

| Turn | Spoken Thai Command (`.wav`) | ASR Raw → `+E21b` Transcript | Intent & Pipeline Executed | Artifact Produced & Quality Gate | Offline Thai TTS Confirmation |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | `u01_vespa_th.wav` | `สร้างรถเวสป้าสีเขียวมิ้น` → **`สร้างรถเวสป้าสีเขียวมิ้นต์`** | `create_3d` → `HybridRouter` (`text_to_mesh`) → `CORE3D_REGISTRY` (`pocket3d_v10_cached`, E19 5-part Multi-Mesh PBR Vespa) | `vespa_v10_pbr.glb` (`54,998` faces, `5` PBR materials, `min_y=0.0`) · **`asset_quality_gate --require-pbr` PASS (`EXIT=0`)** | `turn_01_tts.wav` (`macos_say:Kanya`) |
| **2** | `u06_recolor_ferrari_th.wav` | `เปลี่ยนสีตัวรถเป็นสีแดงเฟอรารี` → **`เปลี่ยนสีตัวรถเป็นสีแดงเฟอร์รารี`** | `recolor_edit` → `WePM-4B-v9-WiSE45-MLX` (`3.975 GiB`) + **Semantic Part-Scope Guard** + `mesh_color_editor.py` (`multimesh_part_exact_e12`) | `vespa_recolored.glb` (**only `part_0_mint_green_core` recolored `#C81018`**; `3` secondary seat/chrome edits safely guarded → **`0.0%` spillover** on brown seat, black tires & chrome!) · **`--require-pbr` PASS (`EXIT=0`)** | `turn_02_tts.wav` (`macos_say:Kanya`) |
| **3** | `turn3_rig_animate_th.wav` (`edge-tts`) | `ใส่กระดูกและทำให้เคลื่อนไหวได้` → **`ใส่กระดูกและทำให้เคลื่อนไหวได้`** | `rig_animate` → `RIG_REGISTRY` (`local_prop_articulator`, `archetype="vehicle"`) on the active Turn-2 red Vespa | `vespa_dialogue_rigged.glb` + `.fbx` (**`5` joints** `root/chassis/wheel_front/wheel_rear/steering_handlebar`, **`2` clips** `['articulate_demo', 'idle']`, `0` NaN, `min_y=0.0`) · **`--require-rig --require-animation` PASS (`EXIT=0`)** | `turn_03_tts.wav` (`macos_say:Kanya`) |

### Visual Dual-QC Iteration Caught & Fixed During E26

During our real Blender Cycles AgX inspection of v1, we caught and fixed **two concrete cross-track engineering issues**:
1. **Multi-Mesh VLM Part-Scope Leakage (`Turn 2`):** When `WePM-4B-v9-WiSE45-MLX` saw all 5 Vespa multi-mesh part colors (`mint green`, `black`, `gray`, `brown`, `brown`) for `"เปลี่ยนสีตัวรถเป็นสีแดงเฟอร์รารี"`, it mapped `4/5` clusters (including the brown leather seat & gray chrome!) to shades of red. Adding a **Semantic Part-Scope Guard** in `voice_dialogue_session.py` (when a body-only request targets a multi-mesh object with a dominant `>40%`-area primary body part and does not mention seat/chrome/tires, drop secondary-part edits) restored crisp **Ferrari red body + original brown leather seat + dark tires** (`edited_parts=['part_0_mint_green_core']`, `3` secondary edits dropped).
2. **Blender glTF Importer `Icosphere` Framing Bug (`Turn 3`):** Importing rigged `.glb`s creates a 2 m diameter `Icosphere` custom-bone-shape helper mesh (`42` verts) that inflated the auto-camera bounding box (`span=2.0m` vs `0.298m` Vespa), making Turn 3 appear tiny. Filtering out the `Icosphere` helper (`len(verts) <= 64`) matched framing across all 3 Cycles AgX tiles and clearly showcased the Turn-3 steered handlebar & banked chassis at Frame 16!
