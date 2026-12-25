"""E26 Part A (`E21c`) — Real-World Acoustic & Microphone Robustness Benchmark for Thai/EN/Isan ASR.

Applies deterministic pure NumPy/SciPy acoustic degradations across all 20 `E21` bilingual
3D command WAV clips:
  1. ``clean``                  : original 16 kHz mono studio WAV
  2. ``noise_snr15``            : café/classroom pink + speech-rate amplitude-modulated chatter (SNR 15 dB)
  3. ``noise_snr8``             : heavy background noise (SNR 8 dB)
  4. ``laptop_mic_reverb``      : laptop-mic Butterworth bandpass (300–3400 Hz) + synthetic room reverb (RT60 ≈ 0.4s)
  5. ``fast_speech_1_2x``       : 1.20× fast speech via phase-preserving STFT/librosa time-stretch (or resampled fallback)

Evaluates BOTH ``openthaiv21_mlx`` (MLX GPU/Metal under ``with_gpu_lock.sh``) and ``poopey_asr``
(50.5M INT8 ONNX CPU) raw AND ``+ E21b thai_3d_postprocessor.py``, reporting exact CER, WER,
3D Keyword Exact-Match, CAD Dimension Extraction accuracy, and generating a publication-ready
degradation curve chart ``results/e26_speech_robustness/e26_asr_robustness_curves.png``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from speech.audio_utils import TARGET_SR, ensure_ssd_env, load_audio_16k_mono
from speech.benchmark_e21 import MANIFEST_PATH, _keyword_matches, compute_cer_wer
from speech.thai_3d_postprocessor import postprocess_3d_transcript

RESULTS_E26 = ROOT / "results" / "e26_speech_robustness"
DEGRADED_AUDIO_DIR = RESULTS_E26 / "degraded_audio"
ROBUSTNESS_JSON = RESULTS_E26 / "e26_robustness_metrics.json"
CURVE_PNG = RESULTS_E26 / "e26_asr_robustness_curves.png"
WEPM_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"

CONDITIONS: list[tuple[str, str]] = [
    ("clean", "Clean Studio"),
    ("noise_snr15", "Café Noise (15 dB)"),
    ("noise_snr8", "Heavy Noise (8 dB)"),
    ("laptop_mic_reverb", "Laptop Mic + Reverb"),
    ("fast_speech_1_2x", "Fast Speech (1.20×)"),
]


def _seed_for(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _active_speech_rms(x: np.ndarray) -> float:
    """Estimate active speech RMS (ignoring leading/trailing silence) for accurate SNR calibration."""
    if x.size == 0:
        return 1e-6
    abs_x = np.abs(x)
    thresh = max(float(np.percentile(abs_x, 30)), 0.01 * float(np.max(abs_x)))
    active = x[abs_x >= thresh]
    ref = active if active.size >= max(160, x.size // 20) else x
    return float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)) + 1e-12)


def _generate_cafe_modulated_pink_noise(n_samples: int, sr: int, seed: int) -> np.ndarray:
    """Generate deterministic pink (1/f) noise with slow multi-band chatter envelope modulation."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    # 1/f^0.55 amplitude shaping (~pink noise) + gentle low-mid classroom hum shelf
    shaping = np.ones_like(freqs)
    nz = freqs > 0
    shaping[nz] = 1.0 / np.power(np.maximum(freqs[nz], 40.0) / 100.0, 0.55)
    shaping[0] = 0.0
    pink = np.fft.irfft(spec * shaping, n=n_samples)

    # Multi-voice babble-like slow amplitude modulation (2.5–6.5 Hz syllabic envelopes)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    env = (
        0.65
        + 0.18 * np.sin(2.0 * np.pi * 3.1 * t + rng.uniform(0, 2 * np.pi))
        + 0.12 * np.sin(2.0 * np.pi * 5.3 * t + rng.uniform(0, 2 * np.pi))
        + 0.10 * np.sin(2.0 * np.pi * 1.4 * t + rng.uniform(0, 2 * np.pi))
    )
    noise = pink * np.clip(env, 0.25, 1.35)
    rms = float(np.sqrt(np.mean(noise**2)) + 1e-12)
    return (noise / rms).astype(np.float32)


def _add_noise_at_snr(x: np.ndarray, sr: int, snr_db: float, seed: int) -> np.ndarray:
    speech_rms = _active_speech_rms(x)
    noise = _generate_cafe_modulated_pink_noise(len(x), sr, seed=seed)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    y = x.astype(np.float64) + noise.astype(np.float64) * target_noise_rms
    peak = float(np.max(np.abs(y))) if y.size else 1.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def _apply_laptop_mic_and_reverb(x: np.ndarray, sr: int, seed: int, rt60: float = 0.40) -> np.ndarray:
    """Apply telephone/laptop mic Butterworth bandpass (300–3400 Hz) + synthetic room RIR (RT60 ≈ 0.4s)."""
    from scipy.signal import butter, fftconvolve, sosfiltfilt

    # 1. Room impulse response (direct delta + early reflections + exponentially decaying velvet tail)
    rng = np.random.default_rng(seed)
    rir_len = int(sr * (rt60 * 1.15))
    t = np.arange(rir_len, dtype=np.float64) / float(sr)
    # RT60: amplitude drops by 60 dB (1e-3) at t = rt60 -> exp(-6.9078 * t / rt60)
    decay = np.exp(-6.907755 * t / max(rt60, 0.05))
    tail = rng.standard_normal(rir_len) * decay * 0.12
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[0] = 1.0
    # Early reflections at 12ms, 23ms, 37ms, 54ms (small classroom/office)
    for delay_ms, amp in ((12.0, 0.34), (23.0, -0.24), (37.0, 0.17), (54.0, -0.11)):
        idx = int(sr * delay_ms / 1000.0)
        if idx < rir_len:
            rir[idx] += amp
    start_tail = int(sr * 0.015)
    rir[start_tail:] += tail[start_tail:]
    # Gentle low-pass absorption on the reverb tail
    lp_sos = butter(2, 4200.0 / (0.5 * sr), btype="low", output="sos")
    rir = sosfiltfilt(lp_sos, rir)
    rir[0] = max(rir[0], 0.85)
    rir /= float(np.sqrt(np.sum(rir**2)) + 1e-12)

    rev = fftconvolve(x.astype(np.float64), rir, mode="full")[: len(x) + int(sr * 0.25)]

    # 2. Laptop microphone bandpass 300–3400 Hz
    bp_sos = butter(4, [300.0 / (0.5 * sr), 3400.0 / (0.5 * sr)], btype="bandpass", output="sos")
    out = sosfiltfilt(bp_sos, rev)

    # Match original active RMS and soft-limit
    in_rms = _active_speech_rms(x)
    out_rms = _active_speech_rms(out.astype(np.float32))
    out = out * (in_rms / max(out_rms, 1e-8))
    peak = float(np.max(np.abs(out))) if out.size else 1.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def _apply_fast_speech(x: np.ndarray, sr: int, rate: float = 1.20) -> np.ndarray:
    """Pitch-preserving 1.20× fast speech via librosa phase vocoder (falls back to pure SciPy STFT)."""
    try:
        import librosa  # type: ignore

        y = librosa.effects.time_stretch(x.astype(np.float32), rate=rate)
    except Exception:
        from scipy.signal import istft, stft

        nperseg, noverlap = 512, 384
        hop = nperseg - noverlap
        _, _, Z = stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
        n_frames = Z.shape[1]
        new_steps = np.arange(0.0, max(1, n_frames - 1), rate)
        phase_acc = np.angle(Z[:, 0])
        mag_out = np.zeros((Z.shape[0], len(new_steps)), dtype=np.float64)
        phase_out = np.zeros_like(mag_out)
        omega = 2.0 * np.pi * hop * np.arange(Z.shape[0]) / nperseg
        for i, step in enumerate(new_steps):
            k0 = int(np.floor(step))
            k1 = min(k0 + 1, n_frames - 1)
            frac = step - k0
            mag_out[:, i] = (1.0 - frac) * np.abs(Z[:, k0]) + frac * np.abs(Z[:, k1])
            dphi = np.angle(Z[:, k1]) - np.angle(Z[:, k0]) - omega
            dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
            phase_acc += omega + dphi
            phase_out[:, i] = phase_acc
        _, y = istft(mag_out * np.exp(1j * phase_out), fs=sr, nperseg=nperseg, noverlap=noverlap)

    peak = float(np.max(np.abs(y))) if y.size else 1.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    return np.asarray(y, dtype=np.float32)


def degrade_audio(x: np.ndarray, sr: int, condition: str, *, clip_id: str) -> np.ndarray:
    """Apply deterministic named degradation to float32 16 kHz mono audio."""
    seed = _seed_for(f"e26:{condition}:{clip_id}")
    if condition == "clean":
        return x.astype(np.float32, copy=True)
    if condition == "noise_snr15":
        return _add_noise_at_snr(x, sr, snr_db=15.0, seed=seed)
    if condition == "noise_snr8":
        return _add_noise_at_snr(x, sr, snr_db=8.0, seed=seed)
    if condition == "laptop_mic_reverb":
        return _apply_laptop_mic_and_reverb(x, sr, seed=seed, rt60=0.40)
    if condition == "fast_speech_1_2x":
        return _apply_fast_speech(x, sr, rate=1.20)
    raise ValueError(f"Unknown acoustic condition: {condition!r}")


def prepare_degraded_audio_suite() -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic degraded WAV files for all 5 conditions × 20 E21 clips on external SSD."""
    import soundfile as sf

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    utts = manifest["utterances"]
    suite: dict[str, list[dict[str, Any]]] = {}

    for cond, _ in CONDITIONS:
        cond_dir = DEGRADED_AUDIO_DIR / cond
        cond_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for u in utts:
            src_wav = ROOT / u["audio_file"]
            dst_wav = cond_dir / f"{u['id']}.wav"
            if cond == "clean":
                wav_path = src_wav
                audio, sr = load_audio_16k_mono(src_wav)
            else:
                audio, sr = load_audio_16k_mono(src_wav)
                deg = degrade_audio(audio, sr, cond, clip_id=u["id"])
                sf.write(str(dst_wav), deg, sr, subtype="PCM_16")
                wav_path = dst_wav
                audio = deg
            items.append({
                "id": u["id"],
                "lang": u["lang"],
                "ref": u["text"],
                "domain_keywords": u["domain_keywords"],
                "expected_intent": u["expected_intent"],
                "wav_path": str(wav_path),
                "duration_s": round(float(len(audio)) / float(sr), 3),
            })
        suite[cond] = items
    return suite


def evaluate_provider_across_conditions(provider_id: str, suite: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Benchmark one ASR provider across all 5 acoustic conditions (Raw AND + E21b Post-Correction)."""
    ensure_ssd_env()
    from speech import ASR_REGISTRY, register_default_providers
    from speech.voice_to_3d_bridge import classify_voice_intent
    from studio.hybrid_router import EXACT_MEASUREMENT_RE

    register_default_providers()
    provider = ASR_REGISTRY.get(provider_id, require_available=True)

    # Warm up once on first clean clip
    first_clip = Path(suite["clean"][0]["wav_path"])
    provider.transcribe(first_clip, language="auto")

    cad_ids = {u["id"] for u in suite["clean"] if EXACT_MEASUREMENT_RE.search(u["ref"])}
    cond_results: dict[str, Any] = {}

    for cond, label in CONDITIONS:
        items = suite[cond]
        raw_cer, pp_cer = [], []
        raw_wer, pp_wer = [], []
        raw_kw, pp_kw, tot_kw = 0, 0, 0
        raw_cad, pp_cad = 0, 0
        raw_int, pp_int = 0, 0
        latencies = []
        tot_audio = 0.0
        tot_infer = 0.0
        per_clip = []

        for it in items:
            res = provider.transcribe(it["wav_path"], language="auto")
            hyp_raw = res.text if res.status == "ok" else ""
            pp = postprocess_3d_transcript(hyp_raw)
            hyp_pp = pp.corrected_text

            sc_raw = compute_cer_wer(it["ref"], hyp_raw)
            sc_pp = compute_cer_wer(it["ref"], hyp_pp)
            raw_cer.append(sc_raw["cer_nospace"])
            pp_cer.append(sc_pp["cer_nospace"])
            raw_wer.append(sc_raw["wer"])
            pp_wer.append(sc_pp["wer"])

            kr, _, nk = _keyword_matches(hyp_raw, it["domain_keywords"])
            kp, _, _ = _keyword_matches(hyp_pp, it["domain_keywords"])
            raw_kw += kr
            pp_kw += kp
            tot_kw += nk

            raw_int += int(classify_voice_intent(hyp_raw)["intent"] == it["expected_intent"])
            pp_int += int(classify_voice_intent(hyp_pp)["intent"] == it["expected_intent"])

            if it["id"] in cad_ids:
                raw_cad += int(bool(EXACT_MEASUREMENT_RE.search(hyp_raw)))
                pp_cad += int(bool(EXACT_MEASUREMENT_RE.search(hyp_pp)))

            inf_s = round(res.latency_ms / 1000.0, 4)
            latencies.append(inf_s)
            tot_audio += float(it["duration_s"])
            tot_infer += inf_s
            per_clip.append({
                "id": it["id"],
                "lang": it["lang"],
                "ref": it["ref"],
                "hyp_raw": hyp_raw,
                "hyp_pp": hyp_pp,
                "cer_raw": sc_raw["cer_nospace"],
                "cer_pp": sc_pp["cer_nospace"],
                "wer_raw": sc_raw["wer"],
                "wer_pp": sc_pp["wer"],
                "kw_raw": f"{kr}/{nk}",
                "kw_pp": f"{kp}/{nk}",
                "latency_s": inf_s,
            })

        cond_results[cond] = {
            "label": label,
            "n_clips": len(items),
            "mean_latency_s": round(statistics.mean(latencies), 4),
            "rtf": round(tot_infer / max(tot_audio, 1e-6), 4),
            "raw": {
                "mean_cer_nospace": round(statistics.mean(raw_cer), 4),
                "mean_wer": round(statistics.mean(raw_wer), 4),
                "keyword_exact_match_pct": round(100.0 * raw_kw / max(tot_kw, 1), 2),
                "keyword_hits": f"{raw_kw}/{tot_kw}",
                "cad_dim_extract_pct": round(100.0 * raw_cad / max(len(cad_ids), 1), 2),
                "cad_dim_hits": f"{raw_cad}/{len(cad_ids)}",
                "intent_accuracy_pct": round(100.0 * raw_int / max(len(items), 1), 2),
            },
            "postprocessed": {
                "mean_cer_nospace": round(statistics.mean(pp_cer), 4),
                "mean_wer": round(statistics.mean(pp_wer), 4),
                "keyword_exact_match_pct": round(100.0 * pp_kw / max(tot_kw, 1), 2),
                "keyword_hits": f"{pp_kw}/{tot_kw}",
                "cad_dim_extract_pct": round(100.0 * pp_cad / max(len(cad_ids), 1), 2),
                "cad_dim_hits": f"{pp_cad}/{len(cad_ids)}",
                "intent_accuracy_pct": round(100.0 * pp_int / max(len(items), 1), 2),
            },
            "clips": per_clip,
        }
        print(
            f"  [{provider_id} | {cond:18s}] "
            f"CER: {cond_results[cond]['raw']['mean_cer_nospace']*100:5.2f}% -> {cond_results[cond]['postprocessed']['mean_cer_nospace']*100:5.2f}% | "
            f"WER: {cond_results[cond]['raw']['mean_wer']*100:5.2f}% -> {cond_results[cond]['postprocessed']['mean_wer']*100:5.2f}% | "
            f"KW: {cond_results[cond]['raw']['keyword_exact_match_pct']:5.1f}% -> {cond_results[cond]['postprocessed']['keyword_exact_match_pct']:5.1f}% | "
            f"CAD: {cond_results[cond]['raw']['cad_dim_hits']} -> {cond_results[cond]['postprocessed']['cad_dim_hits']} | "
            f"Lat={cond_results[cond]['mean_latency_s']:.3f}s",
            flush=True,
        )
    return cond_results


def render_robustness_plot(metrics_path: Path = ROBUSTNESS_JSON, out_png: Path = CURVE_PNG) -> Path:
    """Render publication-ready 2x2 robustness degradation curves using matplotlib (via wepm-mlx if needed)."""
    plot_code = r"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_png = Path(sys.argv[2])
out_png.parent.mkdir(parents=True, exist_ok=True)

cond_keys = ["clean", "noise_snr15", "noise_snr8", "laptop_mic_reverb", "fast_speech_1_2x"]
cond_labels = ["Clean\nStudio", "Café Noise\n(SNR 15 dB)", "Heavy Noise\n(SNR 8 dB)", "Laptop Mic\n+ Reverb", "Fast Speech\n(1.20×)"]
x = np.arange(len(cond_keys))

series = [
    ("openthaiv21_mlx", "raw", "OpenThai2.1 MLX (Raw)", "#1d4ed8", "--", "o", 1.8),
    ("openthaiv21_mlx", "postprocessed", "OpenThai2.1 MLX + E21b", "#1d4ed8", "-", "o", 2.6),
    ("poopey_asr", "raw", "PoopeyASR 50M INT8 (Raw)", "#ea580c", "--", "s", 1.8),
    ("poopey_asr", "postprocessed", "PoopeyASR 50M + E21b", "#ea580c", "-", "s", 2.6),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
})

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=180)
fig.patch.set_facecolor("#ffffff")

panels = [
    (axes[0, 0], "mean_cer_nospace", 100.0, "Character Error Rate (CER %, lower is better ↓)", "CER (%)", (0, None)),
    (axes[0, 1], "mean_wer", 100.0, "Word Error Rate (WER %, lower is better ↓)", "WER (%)", (0, None)),
    (axes[1, 0], "keyword_exact_match_pct", 1.0, "3D Domain Keyword Exact-Match (%, higher is better ↑)", "Exact Match (%)", (0, 108)),
    (axes[1, 1], "cad_dim_extract_pct", 1.0, "CAD Dimension Regex Extraction (n=5, %, higher is better ↑)", "CAD Dim Acc (%)", (-5, 112)),
]

for ax, field, scale, title, ylabel, ylim in panels:
    for eng, stage, label, color, ls, mk, lw in series:
        if eng not in metrics["engines"]:
            continue
        ys = [metrics["engines"][eng][c][stage][field] * scale for c in cond_keys]
        ax.plot(x, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=6.5)
        # Annotate postprocessed curves cleanly with non-overlapping per-panel offsets
        if stage == "postprocessed":
            for xi, yi in zip(x, ys):
                if field == "cad_dim_extract_pct":
                    offset_y = 8 if eng == "openthaiv21_mlx" else -15
                    if eng == "openthaiv21_mlx" and xi == 3:
                        offset_y = -15
                elif field == "keyword_exact_match_pct":
                    offset_y = 8 if eng == "openthaiv21_mlx" else -15
                    if eng == "poopey_asr" and xi in (3, 4):
                        offset_y = 7
                elif field in ("mean_cer_nospace", "mean_wer"):
                    offset_y = -14 if eng == "openthaiv21_mlx" else 8
                    if eng == "poopey_asr" and field == "mean_cer_nospace" and xi == 0:
                        offset_y = -13
                else:
                    offset_y = 7
                ax.annotate(
                    f"{yi:.1f}%" if scale == 100.0 or field != "cad_dim_extract_pct" else f"{yi:.0f}%",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=color,
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.78},
                )
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#0f172a")
    ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=8.5)
    if ylim[1] is not None:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(bottom=0)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9.2)
fig.suptitle("Pocket3D v11 (E26 / E21c): Real-World Acoustic & Microphone ASR Robustness (20 Bilingual 3D Commands)", fontsize=13, fontweight="bold", y=0.985, color="#0f172a")
fig.text(0.5, 0.012, "MacBook Air M4 16 GB | Deterministic NumPy/SciPy acoustic degradations (Pink+Modulated Noise, 300-3400Hz Laptop Mic + RT60=0.4s Reverb, 1.20x Fast Speech) | 0 Colab Units", ha="center", fontsize=8.3, color="#64748b")
plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.905])
fig.savefig(out_png, dpi=180)
print(f"Saved plot: {out_png} ({out_png.stat().st_size} bytes)")
"""
    try:
        import matplotlib  # noqa: F401

        py_exe = sys.executable
    except ImportError:
        py_exe = str(WEPM_PYTHON)
    subprocess.run([py_exe, "-c", plot_code, str(metrics_path), str(out_png)], check=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="E26 (E21c) Real-World Acoustic & Microphone ASR Robustness Benchmark")
    ap.add_argument("--engines", type=str, default="poopey_asr,openthaiv21_mlx", help="Comma-separated ASR provider ids")
    ap.add_argument("--merge", action="store_true", help="Merge into existing e26_robustness_metrics.json")
    ap.add_argument("--plot-only", action="store_true", help="Only render curve chart from existing JSON")
    args = ap.parse_args()

    RESULTS_E26.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        render_robustness_plot()
        return

    t0 = time.monotonic()
    print("[E26 Part A] Preparing 5 acoustic conditions × 20 E21 bilingual WAV clips ...", flush=True)
    suite = prepare_degraded_audio_suite()

    if args.merge and ROBUSTNESS_JSON.is_file():
        data = json.loads(ROBUSTNESS_JSON.read_text(encoding="utf-8"))
    else:
        data = {
            "experiment": "E26_partA_acoustic_robustness_e21c",
            "hardware": "MacBook Air M4 16 GB (External SSD /Volumes/A)",
            "colab_units_used": 0,
            "conditions": [{"id": c, "label": lbl} for c, lbl in CONDITIONS],
            "engines": {},
        }

    for pid in [x.strip() for x in args.engines.split(",") if x.strip()]:
        print(f"\n[E26 Part A] Evaluating {pid} across 100 clips (5 conditions × 20) ...", flush=True)
        data["engines"][pid] = evaluate_provider_across_conditions(pid, suite)

    data["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    ROBUSTNESS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {ROBUSTNESS_JSON} ({data['elapsed_seconds']}s)", flush=True)

    if "poopey_asr" in data["engines"] and "openthaiv21_mlx" in data["engines"]:
        render_robustness_plot(ROBUSTNESS_JSON, CURVE_PNG)


if __name__ == "__main__":
    main()
