"""Lightweight audio I/O & memory measurement utilities for Pocket3D E21 Speech.

Stdlib-first at import time so ``src/speech`` can be imported cheaply from any venv
(including ``wepm-mlx``, ``mesh3d``, ``sand3d-bpy``, and ``speech-mlx``).
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SPEECH_MODELS_DIR = ROOT / "models" / "speech"
HF_CACHE_DIR = ROOT / "cache" / "hf"
TMP_CACHE_DIR = ROOT / "cache" / "tmp"

TARGET_SR = 16000


def ensure_ssd_env() -> None:
    """Keep all HuggingFace, PyTorch, pip, and temp caches on the external SSD."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
    os.environ.setdefault("TMPDIR", str(TMP_CACHE_DIR))


def wav_duration_and_sr(path: str | Path) -> tuple[float, int]:
    """Return (duration_sec, sample_rate) for WAV (via stdlib) or any audio via soundfile/ffprobe."""
    p = Path(path)
    if not p.is_file():
        return 0.0, TARGET_SR
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                return (round(n_frames / sr, 4) if sr > 0 else 0.0), int(sr)
        except wave.Error:
            pass
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(p))
        return round(float(info.duration), 4), int(info.samplerate)
    except Exception:
        pass
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=sample_rate,duration",
                    "-of",
                    "default=noprint_wrappers=1",
                    str(p),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            sr, dur = TARGET_SR, 0.0
            for ln in r.stdout.splitlines():
                if ln.startswith("sample_rate=") and ln.split("=", 1)[1].isdigit():
                    sr = int(ln.split("=", 1)[1])
                elif ln.startswith("duration="):
                    try:
                        dur = float(ln.split("=", 1)[1])
                    except ValueError:
                        pass
            return round(dur, 4), sr
        except Exception:
            pass
    return 0.0, TARGET_SR


def load_audio_16k_mono(path: str | Path) -> tuple[Any, int]:
    """Load any audio file (wav/mp3/m4a/webm/ogg/flac) into float32 mono numpy array at 16 kHz."""
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    # Fast path via soundfile
    try:
        import soundfile as sf  # type: ignore

        audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != TARGET_SR:
            try:
                import librosa  # type: ignore

                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            except ImportError:
                from scipy.signal import resample_poly  # type: ignore
                import math

                g = math.gcd(TARGET_SR, sr)
                audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32), TARGET_SR
    except Exception:
        pass

    # Universal fallback via ffmpeg (handles m4a, webm, opus, mp4, etc.)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Cannot decode {p.name}: soundfile failed and ffmpeg is not installed.")
    r = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(p),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    if r.returncode != 0 or not r.stdout:
        err = r.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"ffmpeg failed to decode {p.name}: {err}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy(), TARGET_SR


def write_bytes_to_temp_audio(audio_bytes: bytes, filename: str = "audio.wav") -> Path:
    """Persist uploaded audio bytes to external SSD temp dir and return Path."""
    TMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix or ".wav"
    fd, tmp_path = tempfile.mkstemp(prefix="p3d_audio_", suffix=suffix, dir=str(TMP_CACHE_DIR))
    with os.fdopen(fd, "wb") as f:
        f.write(audio_bytes)
    return Path(tmp_path)


def process_peak_rss_gib() -> float:
    """Return process peak resident set size in GiB (macOS ru_maxrss is in bytes)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = float(1024**3) if sys.platform == "darwin" else float(1024**2)
    return round(ru / divisor, 4)


def detect_script_language(text: str) -> str:
    """Fast heuristic language tag ('th', 'en', or 'mixed') for status/transcript metadata."""
    has_th = any("\u0e00" <= ch <= "\u0e7f" for ch in text)
    has_en = any(("a" <= ch.lower() <= "z") for ch in text)
    if has_th and has_en:
        return "mixed"
    if has_th:
        return "th"
    if has_en:
        return "en"
    return "th"
