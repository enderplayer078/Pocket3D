"""E21d — 1-Click macOS Live-Mic Thai / Khon Kaen Isan / EN Field-Bench CLI.

Zero-extra-dependency CLI tool ready for real classroom & Khon Kaen student microphone testing:
  1. 12 curated Thai Central + Khon Kaen Isan + Thai-EN code-switched + English 3D prompts
     (including hard CAD dimensions & F21 minimal pairs) with interactive terminal prompt cards.
  2. macOS microphone capture via ``ffmpeg -f avfoundation`` (auto-detects built-in mic,
     supports Thai/EN macOS device names, saves 16 kHz mono 16-bit PCM WAV cleanly).
  3. Deterministic pure-stdlib ``audio_preflight_check()`` measuring duration, peak clipping %,
     RMS dBFS, estimated speech-to-silence SNR dB, and flagging ``TOO_QUIET`` / ``CLIPPED`` /
     ``TOO_SHORT`` before ASR runs.
  4. Side-by-side scoring across ``poopey_asr`` (fast CPU) and ``openthaiv21_mlx`` (opt-in GPU
     automatically wrapped with ``scripts/with_gpu_lock.sh``), Raw vs ``+ E21b`` post-correction,
     plus ``HybridRouter`` route & intent accuracy → outputs ``field_bench_report.json`` and
     human-readable ``field_bench_summary.md``.

Usage:
  # Interactive live microphone session (12 prompts, macOS built-in mic):
  PYTHONPATH=src "/Volumes/A/AI Workshop II/.venvs/speech-mlx/bin/python" -m speech.field_mic_bench --live

  # Automated offline replay verification (e.g. on saved WAV clips):
  PYTHONPATH=src "/Volumes/A/AI Workshop II/.venvs/speech-mlx/bin/python" -m speech.field_mic_bench \\
      --replay-dir "/Volumes/A/AI Workshop II/results/e21_speech/bench_audio" \\
      --engines poopey_asr \\
      --out-dir "/Volumes/A/AI Workshop II/results/v11_field_mic_bench"
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

GPU_LOCK_SCRIPT = ROOT / "scripts" / "with_gpu_lock.sh"
SPEECH_PYTHON = ROOT / ".venvs" / "speech-mlx" / "bin" / "python"
DEFAULT_OUT_DIR = ROOT / "results" / "v11_field_mic_bench"

# 12 curated Thai Central + Khon Kaen Isan + Thai-EN Code-Switched + EN 3D Field Prompts
# IDs align directly with `results/e21_speech/bench_audio/` so `--replay-dir` works 1-to-1!
FIELD_PROMPTS_12: list[dict[str, Any]] = [
    {
        "id": "u01_vespa_th",
        "lang": "th",
        "category": "Single Object (TH)",
        "text": "สร้างรถเวสป้าสีเขียวมิ้นต์",
        "domain_keywords": ["เวสป้า", "เขียวมิ้นต์"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "พูดชัดๆ ด้วยความเร็วปกติ",
    },
    {
        "id": "u02_oak_table_cad_th",
        "lang": "th",
        "category": "CAD Dimension + F21 Minimal Pair (TH)",
        "text": "ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร",
        "domain_keywords": ["โต๊ะ", "ไม้โอ๊ค", "150", "เซนติเมตร"],
        "expected_intent": "create_3d",
        "expected_route": "parametric_cad",
        "tip": "ทดสอบคู่เสียง โต๊ะไม้โอ๊ค vs ต้นไม้โอ๊ก + ตัวเลข CAD",
    },
    {
        "id": "u03_pcb_th",
        "lang": "th",
        "category": "Technical Electronics (TH)",
        "text": "แผงวงจรสีเขียวมีชิปและคาปาซิเตอร์",
        "domain_keywords": ["แผงวงจร", "ชิป", "คาปาซิเตอร์"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "ทดสอบคำทับศัพท์เทคนิค ชิป / คาปาซิเตอร์",
    },
    {
        "id": "u05_robot_apose_mixed",
        "lang": "mixed",
        "category": "Rigging Code-Switch (TH+EN)",
        "text": "หุ่นยนต์ฮีโร่ท่า A-Pose สำหรับใส่กระดูก",
        "domain_keywords": ["หุ่นยนต์", "a-pose", "กระดูก"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "ออกเสียง A-Pose (เอ-โพส) ให้ชัด",
    },
    {
        "id": "u06_recolor_ferrari_th",
        "lang": "th",
        "category": "Multi-Turn Recolor Edit (TH)",
        "text": "เปลี่ยนสีตัวรถเป็นสีแดงเฟอร์รารี",
        "domain_keywords": ["เปลี่ยนสี", "สีแดง", "เฟอร์รารี"],
        "expected_intent": "recolor_edit",
        "expected_route": "recolor_edit",
        "tip": "คำสั่งแก้สีเฉพาะส่วน",
    },
    {
        "id": "u07_classroom_scene_th",
        "lang": "th",
        "category": "Isometric Room Scene (TH)",
        "text": "ห้องเรียนแบบไอโซเมตริกมีกระดานดำและโต๊ะนักเรียน 6 ตัว",
        "domain_keywords": ["ห้องเรียน", "ไอโซเมตริก", "กระดานดำ", "โต๊ะนักเรียน"],
        "expected_intent": "scene_room",
        "expected_route": "scene_room",
        "tip": "คำสั่งจัดฉากห้องเรียน Track B",
    },
    {
        "id": "u08_fan_homonym_th",
        "lang": "th",
        "category": "Thai Homonym Guard (TH)",
        "text": "สร้างพัดลมตั้งโต๊ะสีขาวแบบสามใบพัด",
        "domain_keywords": ["พัดลม", "สีขาว", "ใบพัด"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "ทดสอบสำนวน 'สามใบพัด' (ต้องไม่แปลงเป็นเลข 3)",
    },
    {
        "id": "u10_flange_cad_th",
        "lang": "th",
        "category": "Mechanical CAD + F21 Coda (TH)",
        "text": "ออกแบบหน้าแปลนเหล็กเส้นผ่านศูนย์กลาง 120 มิลลิเมตร",
        "domain_keywords": ["หน้าแปลน", "เหล็ก", "120", "มิลลิเมตร"],
        "expected_intent": "create_3d",
        "expected_route": "parametric_cad",
        "tip": "ทดสอบคำว่า หน้าแปลน + มิลลิเมตร",
    },
    {
        "id": "u11_kratib_isan",
        "lang": "isan",
        "category": "Khon Kaen Isan Dialect",
        "text": "เฮ็ดโมเดลกระติ๊บข้าวเหนียวไม้ไผ่สานแบบอีสาน",
        "domain_keywords": ["กระติ๊บ", "ข้าวเหนียว", "ไม้ไผ่"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "เว้าสำเนียงอีสานขอนแก่นธรรมชาติได้เลย!",
    },
    {
        "id": "u12_isan_house_isan",
        "lang": "isan",
        "category": "Khon Kaen Isan Architecture",
        "text": "สร้างเฮือนไม้ทรงอีสานมีบันไดไม้กับชานเรือน",
        "domain_keywords": ["เฮือน", "อีสาน", "บันได"],
        "expected_intent": "create_3d",
        "expected_route": "text_to_mesh",
        "tip": "ทดสอบคำว่า เฮือนไม้ / ชานเรือน",
    },
    {
        "id": "u14_chair_ergonomic_mixed",
        "lang": "mixed",
        "category": "CAD Code-Switch (TH+EN)",
        "text": "สร้างเก้าอี้ทำงาน Ergonomic สูง 85 เซนติเมตร",
        "domain_keywords": ["เก้าอี้", "ergonomic", "85"],
        "expected_intent": "create_3d",
        "expected_route": "parametric_cad",
        "tip": "ทดสอบคำทับศัพท์ Ergonomic + ขนาด 85 ซม.",
    },
    {
        "id": "u18_table_cad_en",
        "lang": "en",
        "category": "English CAD Prompt (EN)",
        "text": "Design an oak wood dining table 160 cm long with four sturdy legs",
        "domain_keywords": ["oak", "table", "160", "legs"],
        "expected_intent": "create_3d",
        "expected_route": "parametric_cad",
        "tip": "Speak naturally in English with exact dimension",
    },
]

_PUNCT_RE = re.compile(r"[^\w\u0e00-\u0e7f\s]", flags=re.UNICODE)


# ---------------------------------------------------------------------------
# 1. Pure-stdlib deterministic audio_preflight_check()
# ---------------------------------------------------------------------------


@dataclass
class AudioPreflightResult:
    """Deterministic acoustic quality receipt before running ASR."""

    audio_path: str
    passed: bool
    flags: list[str] = field(default_factory=list)
    duration_sec: float = 0.0
    sample_rate: int = 16000
    channels: int = 1
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    clipping_pct: float = 0.0
    estimated_snr_db: float = 0.0
    speech_frame_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_path": self.audio_path,
            "passed": self.passed,
            "flags": list(self.flags),
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "rms_dbfs": self.rms_dbfs,
            "peak_dbfs": self.peak_dbfs,
            "clipping_pct": self.clipping_pct,
            "estimated_snr_db": self.estimated_snr_db,
            "speech_frame_ratio": self.speech_frame_ratio,
        }


def _read_pcm16_wav_mono(wav_path: Path) -> tuple[list[float], int, int]:
    """Read a PCM WAV file using pure stdlib ``wave`` + ``array`` into normalized float [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0 or sr <= 0:
        return [], sr, ch
    if sw == 2:
        ints = array.array("h")
        ints.frombytes(raw)
        scale = 32768.0
    elif sw == 4:
        ints = array.array("i")
        ints.frombytes(raw)
        scale = 2147483648.0
    elif sw == 1:
        # 8-bit unsigned PCM
        u = array.array("B")
        u.frombytes(raw)
        ints = [v - 128 for v in u]
        scale = 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if ch == 1:
        samples = [v / scale for v in ints]
    else:
        samples = [
            sum(ints[i + c] for c in range(ch)) / (ch * scale)
            for i in range(0, len(ints) - ch + 1, ch)
        ]
    return samples, sr, ch


def audio_preflight_check(
    wav_path: str | Path,
    *,
    min_duration_sec: float = 0.50,
    min_rms_dbfs: float = -42.0,
    max_clipping_pct: float = 0.50,
    min_snr_db: float = 6.0,
) -> AudioPreflightResult:
    """Pure-stdlib pre-ASR acoustic preflight check flagging TOO_SHORT / TOO_QUIET / CLIPPED / LOW_SNR."""
    p = Path(wav_path)
    if not p.is_file():
        return AudioPreflightResult(audio_path=str(p), passed=False, flags=["MISSING_FILE"])
    try:
        samples, sr, ch = _read_pcm16_wav_mono(p)
    except Exception as exc:  # noqa: BLE001
        return AudioPreflightResult(audio_path=str(p), passed=False, flags=[f"INVALID_WAV:{type(exc).__name__}"])

    n = len(samples)
    if n == 0 or sr <= 0:
        return AudioPreflightResult(audio_path=str(p), passed=False, flags=["TOO_SHORT", "TOO_QUIET"], sample_rate=sr, channels=ch)

    dur_sec = round(n / float(sr), 4)
    abs_s = [abs(x) for x in samples]
    peak = max(abs_s)
    rms = math.sqrt(sum(x * x for x in samples) / n)
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-6)), 2)

    # Full-scale clipping threshold (~>= 0.990 of 16-bit full scale)
    clipped = sum(1 for a in abs_s if a >= 0.990)
    clipping_pct = round(100.0 * clipped / n, 4)

    # 20 ms frame energies for speech-vs-silence SNR estimation
    frame_len = max(1, int(sr * 0.020))
    frame_rms: list[float] = []
    for i in range(0, n, frame_len):
        chunk = samples[i : i + frame_len]
        if len(chunk) < frame_len // 2 and frame_rms:
            break
        frame_rms.append(math.sqrt(sum(x * x for x in chunk) / len(chunk)))

    sorted_f = sorted(frame_rms)
    nf = len(sorted_f)
    # 15th percentile approximates noise floor; 85th percentile approximates active speech energy
    noise_floor = sorted_f[max(0, int(0.15 * (nf - 1)))] if nf else 1e-6
    speech_lvl = sorted_f[max(0, int(0.85 * (nf - 1)))] if nf else 1e-6
    # Guard against perfectly digital-zero silence padding inflating SNR unrealistically
    noise_floor = max(noise_floor, 1e-4)
    snr_db = round(20.0 * math.log10(max(speech_lvl, 1e-6) / noise_floor), 2)

    active_thresh = max(noise_floor * 2.5, 0.008)
    speech_ratio = round(sum(1 for f in frame_rms if f >= active_thresh) / max(nf, 1), 3)

    flags: list[str] = []
    if dur_sec < min_duration_sec:
        flags.append("TOO_SHORT")
    if rms_dbfs < min_rms_dbfs:
        flags.append("TOO_QUIET")
    if clipping_pct > max_clipping_pct:
        flags.append("CLIPPED")
    if snr_db < min_snr_db and dur_sec >= min_duration_sec and rms_dbfs >= min_rms_dbfs:
        flags.append("LOW_SNR")

    # Hard blockers are TOO_SHORT / TOO_QUIET / CLIPPED; LOW_SNR is reported as warning flag
    passed = not any(f in ("TOO_SHORT", "TOO_QUIET", "CLIPPED", "MISSING_FILE") or f.startswith("INVALID_WAV") for f in flags)
    return AudioPreflightResult(
        audio_path=str(p),
        passed=passed,
        flags=flags,
        duration_sec=dur_sec,
        sample_rate=sr,
        channels=ch,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clipping_pct=clipping_pct,
        estimated_snr_db=snr_db,
        speech_frame_ratio=speech_ratio,
    )


# ---------------------------------------------------------------------------
# 2. macOS AVFoundation Microphone Discovery & Recording
# ---------------------------------------------------------------------------


def list_macos_audio_devices() -> list[dict[str, str]]:
    """Parse ``ffmpeg -f avfoundation -list_devices true`` for available macOS audio inputs."""
    if sys.platform != "darwin" or not shutil.which("ffmpeg"):
        return []
    proc = subprocess.run(
        ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
        timeout=10,
    )
    devices: list[dict[str, str]] = []
    in_audio = False
    for line in (proc.stderr or "").splitlines():
        if "AVFoundation audio devices:" in line:
            in_audio = True
            continue
        if "AVFoundation video devices:" in line:
            in_audio = False
            continue
        if in_audio:
            m = re.search(r"\[(\d+)\]\s+(.+)$", line)
            if m:
                raw_name = m.group(2).strip()
                uid_m = re.search(r"\[uid:([^\]]+)\]", raw_name)
                uid = uid_m.group(1).strip() if uid_m else ""
                name = re.sub(r"\s*\[uid:[^\]]+\]", "", raw_name).strip()
                devices.append({"index": m.group(1), "name": name, "uid": uid})
    return devices


def detect_default_macos_mic_index() -> tuple[str, str]:
    """Auto-detect built-in macOS microphone index (prefers BuiltInMicrophoneDevice / MacBook mic)."""
    devs = list_macos_audio_devices()
    if not devs:
        return "0", "default (:0)"
    for d in devs:
        if "builtinmicrophone" in d["uid"].lower() or any(
            k in d["name"].lower() for k in ("macbook", "built-in", "ไมโครโฟน")
        ):
            return d["index"], d["name"]
    return devs[0]["index"], devs[0]["name"]


def record_macos_mic_wav(
    out_wav: str | Path,
    *,
    device_index: str | None = None,
    max_duration_sec: float = 7.0,
    push_to_stop: bool = True,
) -> Path:
    """Record 16 kHz mono 16-bit PCM WAV from macOS built-in mic via ``ffmpeg -f avfoundation``."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for macOS microphone capture (`brew install ffmpeg`).")
    idx = device_index if device_index is not None else detect_default_macos_mic_index()[0]
    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "avfoundation",
        "-i",
        f":{idx}",
        "-t",
        str(float(max_duration_sec)),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(out_p),
    ]
    if not push_to_stop:
        subprocess.run(cmd, check=True, timeout=max_duration_sec + 10)
        return out_p

    # Interactive mode: user presses Enter to stop early, or auto-stops at max_duration_sec
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        input(f"    [REC ●] กำลังอัดเสียง (สูงสุด {max_duration_sec:.0f} วินาที) — กด Enter เมื่อพูดจบ: ")
    except EOFError:
        pass
    if proc.poll() is None:
        try:
            if proc.stdin:
                proc.stdin.write(b"q")
                proc.stdin.flush()
            proc.wait(timeout=4)
        except Exception:
            proc.terminate()
            proc.wait(timeout=4)
    if not out_p.is_file() or out_p.stat().st_size <= 44:
        err = (proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "")[:300]
        raise RuntimeError(f"Microphone capture failed (check macOS Mic permission for Terminal): {err}")
    return out_p


# ---------------------------------------------------------------------------
# 3. Lightweight Self-Contained CER / WER / Keyword / Router Scoring
# ---------------------------------------------------------------------------


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Pure-stdlib Levenshtein edit distance so scoring works with zero external deps."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _norm_text(text: str, *, strip_spaces: bool = True) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _PUNCT_RE.sub("", s)
    return re.sub(r"\s+", "" if strip_spaces else " ", s).strip()


def _tokenize_words(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _PUNCT_RE.sub(" ", s)
    if any("\u0e00" <= ch <= "\u0e7f" for ch in s):
        try:
            from pythainlp.tokenize import word_tokenize  # type: ignore

            return [t.strip() for t in word_tokenize(s, engine="newmm", keep_whitespace=False) if t.strip()]
        except ImportError:
            pass
    return [t for t in s.split() if t]


def score_transcript_pair(ref: str, hyp: str, keywords: list[str]) -> dict[str, Any]:
    r_ns, h_ns = _norm_text(ref, strip_spaces=True), _norm_text(hyp, strip_spaces=True)
    cer = (_levenshtein(r_ns, h_ns) / len(r_ns)) if r_ns else (0.0 if not h_ns else 1.0)
    r_tok, h_tok = _tokenize_words(ref), _tokenize_words(hyp)
    wer = (_levenshtein(r_tok, h_tok) / len(r_tok)) if r_tok else (0.0 if not h_tok else 1.0)

    h_sp = _norm_text(hyp, strip_spaces=False)
    kw_hits = sum(
        1 for kw in keywords if (_norm_text(kw, strip_spaces=True) in h_ns) or (kw.lower() in h_sp)
    )
    return {
        "cer_nospace": round(cer, 4),
        "wer": round(wer, 4),
        "kw_hits": kw_hits,
        "kw_total": len(keywords),
    }


def _evaluate_route_and_intent(text: str, expected_intent: str, expected_route: str) -> dict[str, Any]:
    from speech.voice_to_3d_bridge import classify_voice_intent
    from studio.hybrid_router import EXACT_MEASUREMENT_RE, decide_hybrid_route

    intent_info = classify_voice_intent(text)
    pred_intent = intent_info["intent"]
    if pred_intent == "create_3d":
        pred_route = decide_hybrid_route(None, prompt=text, requested_mode="auto").route
    else:
        pred_route = pred_intent
    return {
        "pred_intent": pred_intent,
        "intent_ok": pred_intent == expected_intent,
        "pred_route": pred_route,
        "route_ok": pred_route == expected_route,
        "has_cad_dim": bool(EXACT_MEASUREMENT_RE.search(text)),
    }


def _transcribe_batch_for_engine(
    provider_id: str,
    clip_entries: list[tuple[str, str]],
    *,
    use_gpu_lock: bool = True,
) -> dict[str, dict[str, Any]]:
    """Transcribe a list of (clip_id, wav_path) pairs cleanly.

    Automatically wraps GPU/MLX engines (e.g. ``openthaiv21_mlx``, ``openthaiv21_offline``,
    ``mlx_whisper_turbo``) with ``scripts/with_gpu_lock.sh`` so field tests never contend with
    Hunyuan3D/Cycles. CPU-only ``poopey_asr`` runs directly in-process with zero GPU lock needed.
    """
    gpu_engines = {"openthaiv21_mlx", "openthaiv21_offline", "mlx_whisper_turbo", "thonburian_whisper"}
    needs_lock = use_gpu_lock and (provider_id in gpu_engines) and GPU_LOCK_SCRIPT.is_file()

    if not needs_lock:
        from speech import ASR_REGISTRY, register_default_providers

        register_default_providers()
        prov = ASR_REGISTRY.get(provider_id, require_available=True)
        # Warm up on first clip
        if clip_entries:
            prov.transcribe(clip_entries[0][1], language="auto")
        out: dict[str, dict[str, Any]] = {}
        for cid, wpath in clip_entries:
            res = prov.transcribe(wpath, language="auto")
            out[cid] = {
                "status": res.status,
                "text": res.text if res.status == "ok" else "",
                "language": res.language,
                "latency_ms": res.latency_ms,
                "error": res.error,
            }
        return out

    # GPU/MLX engine -> isolated subprocess wrapped in with_gpu_lock.sh
    sub_code = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/Volumes/A/AI Workshop II/src")
import speech
from contracts.speech import ASR_REGISTRY
payload = json.loads(sys.stdin.read())
prov = ASR_REGISTRY.get(payload["provider_id"], require_available=True)
clips = payload["clips"]
if clips:
    prov.transcribe(clips[0][1], language="auto")
out = {}
for cid, wp in clips:
    r = prov.transcribe(wp, language="auto")
    out[cid] = {"status": r.status, "text": r.text if r.status == "ok" else "", "language": r.language, "latency_ms": r.latency_ms, "error": r.error}
print("__FIELD_ASR__" + json.dumps(out, ensure_ascii=False))
"""
    py_exe = str(SPEECH_PYTHON) if SPEECH_PYTHON.is_file() else sys.executable
    env = os.environ.copy()
    env["POCKET3D_LOCK_OWNER"] = "speech-field-bench"
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [str(GPU_LOCK_SCRIPT), py_exe, "-c", sub_code],
        input=json.dumps({"provider_id": provider_id, "clips": clip_entries}, ensure_ascii=False),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("__FIELD_ASR__"):
            return json.loads(ln[len("__FIELD_ASR__") :])
    raise RuntimeError(f"GPU-locked ASR failed for {provider_id} (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")


# ---------------------------------------------------------------------------
# 4. Field-Bench Runner & Human-Readable Markdown Summary Generator
# ---------------------------------------------------------------------------


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Pocket3D v11.1 (`E21d`) — Field-Mic Thai / Isan / EN ASR Benchmark Summary",
        "",
        f"- **Mode:** `{report['mode']}` · **Speaker/Session:** `{report['session_label']}`",
        f"- **Clips Evaluated:** `{report['clips_evaluated']}/{report['prompts_total']}` · **Preflight Passed:** `{report['preflight_summary']['passed']}/{report['clips_evaluated']}`",
        f"- **Audio Stats (Mean):** Duration `{report['preflight_summary']['mean_duration_sec']}s`, RMS `{report['preflight_summary']['mean_rms_dbfs']} dBFS`, Est. SNR `{report['preflight_summary']['mean_snr_db']} dB`, Clipping `{report['preflight_summary']['max_clipping_pct']}%` max",
        f"- **JSON Report:** `{report['report_json_rel']}`",
        "",
        "## Engine Scorecard (Raw vs. `+ E21b` Post-Correction)",
        "",
        "| Engine | Stage | Mean `CER_ns` ↓ | Mean `WER` ↓ | 3D KW Exact ↑ | CAD Dim (`n=4`) ↑ | Route Acc ↑ | Intent Acc ↑ | Mean Lat (`ms`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for eng, edata in report["engines"].items():
        for stage_key, stage_lbl in (("raw", "Raw"), ("postprocessed", "**+ E21b**")):
            s = edata[stage_key]
            lines.append(
                f"| `{eng}` | {stage_lbl} | `{s['mean_cer_nospace']*100:.2f}%` | `{s['mean_wer']*100:.2f}%` | "
                f"`{s['keyword_exact_match_pct']:.1f}%` (`{s['keyword_hits']}`) | "
                f"`{s['cad_dim_extract_pct']:.1f}%` (`{s['cad_dim_hits']}`) | "
                f"`{s['route_accuracy_pct']:.1f}%` (`{s['route_hits']}`) | "
                f"`{s['intent_accuracy_pct']:.1f}%` (`{s['intent_hits']}`) | `{edata['mean_latency_ms']:.1f} ms` |"
            )

    lines.extend([
        "",
        "## Per-Prompt Preflight & Transcript Breakdown",
        "",
        "| ID (`Lang`) | Preflight (`SNR` / `RMS`) | Ground Truth | Best Engine (`+ E21b`) Transcript | Route |",
        "| :--- | :---: | :--- | :--- | :---: |",
    ])
    first_eng = next(iter(report["engines"].keys()), None)
    by_id_eng = (
        {c["id"]: c for c in report["engines"][first_eng]["clips"]} if first_eng else {}
    )
    for pf in report["preflight_clips"]:
        cid = pf["id"]
        pf_badge = "PASS" if pf["passed"] else f"WARN({','.join(pf['flags'])})"
        if pf["passed"] and pf["flags"]:
            pf_badge = f"PASS({','.join(pf['flags'])})"
        row = by_id_eng.get(cid, {})
        hyp_pp = row.get("hyp_pp", "—")
        r_ok = "✅" if row.get("route_ok_pp") else "❌"
        lines.append(
            f"| `{cid}` (`{pf['lang']}`) | {pf_badge} (`{pf['estimated_snr_db']} dB` / `{pf['rms_dbfs']} dBFS`) | "
            f"{pf['ref']} | {hyp_pp} | {r_ok} `{row.get('pred_route_pp', '—')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_field_bench(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    replay_dir: str | Path | None = None,
    live: bool = False,
    engines: list[str] | None = None,
    session_label: str = "replay_e21_bench",
    device_index: str | None = None,
    max_duration_sec: float = 7.0,
    prompts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the complete E21d field-mic benchmark (live capture OR replay dir) and save JSON + MD."""
    t0 = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    rec_dir = out_p / "recordings"
    prompt_list = prompts if prompts is not None else FIELD_PROMPTS_12
    eng_list = engines or ["poopey_asr"]

    audio_map: list[tuple[dict[str, Any], Path]] = []

    if live:
        mic_idx, mic_name = (
            (device_index, f"device :{device_index}")
            if device_index is not None
            else detect_default_macos_mic_index()
        )
        rec_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Pocket3D v11.1 (E21d) Live-Mic Thai/Isan Field-Bench ===")
        print(f"Mic: [{mic_idx}] {mic_name} | Prompts: {len(prompt_list)} | Engines: {', '.join(eng_list)}\n")
        for idx, item in enumerate(prompt_list, 1):
            wav_p = rec_dir / f"{item['id']}.wav"
            while True:
                print(f"[{idx:02d}/{len(prompt_list)}] {item['category']} ({item['lang'].upper()})")
                print(f"  Prompt : {item['text']}")
                print(f"  Tip    : {item['tip']}")
                cmd_in = input("  กด Enter เพื่อเริ่มอัด (หรือพิมพ์ 's' เพื่อข้าม): ").strip().lower()
                if cmd_in == "s":
                    break
                record_macos_mic_wav(wav_p, device_index=mic_idx, max_duration_sec=max_duration_sec, push_to_stop=True)
                pf = audio_preflight_check(wav_p)
                print(
                    f"  Preflight: {'PASS' if pf.passed else 'FAIL'} | dur={pf.duration_sec:.2f}s | "
                    f"RMS={pf.rms_dbfs} dBFS | SNR={pf.estimated_snr_db} dB | clip={pf.clipping_pct}% | flags={pf.flags}"
                )
                if pf.passed:
                    audio_map.append((item, wav_p))
                    break
                retry = input("  สัญญาณเสียงติดธงเตือน — พิมพ์ 'r' อัดใหม่ หรือ Enter เพื่อใช้ไฟล์นี้ต่อ: ").strip().lower()
                if retry != "r":
                    audio_map.append((item, wav_p))
                    break
    else:
        if replay_dir is None:
            raise ValueError("Specify either --live or --replay-dir <directory_with_wavs>.")
        rdir = Path(replay_dir)
        if not rdir.is_dir():
            raise FileNotFoundError(f"Replay directory not found: {rdir}")
        for item in prompt_list:
            cand = rdir / f"{item['id']}.wav"
            if cand.is_file():
                audio_map.append((item, cand))
        if not audio_map:
            raise FileNotFoundError(f"No matching prompt WAVs found in {rdir}")

    # Step 1: Deterministic audio preflight on every clip
    preflight_clips: list[dict[str, Any]] = []
    for item, wav_p in audio_map:
        pf = audio_preflight_check(wav_p)
        d = pf.to_dict()
        d["id"] = item["id"]
        d["lang"] = item["lang"]
        d["ref"] = item["text"]
        preflight_clips.append(d)

    preflight_summary = {
        "total": len(preflight_clips),
        "passed": sum(1 for x in preflight_clips if x["passed"]),
        "failed": sum(1 for x in preflight_clips if not x["passed"]),
        "mean_duration_sec": round(statistics.mean(x["duration_sec"] for x in preflight_clips), 3),
        "mean_rms_dbfs": round(statistics.mean(x["rms_dbfs"] for x in preflight_clips), 2),
        "mean_snr_db": round(statistics.mean(x["estimated_snr_db"] for x in preflight_clips), 2),
        "max_clipping_pct": round(max(x["clipping_pct"] for x in preflight_clips), 4),
    }

    # Step 2: Run each requested ASR engine side-by-side (Raw + E21b Post-Correction + HybridRouter)
    from speech.thai_3d_postprocessor import postprocess_3d_transcript
    from studio.hybrid_router import EXACT_MEASUREMENT_RE

    cad_ids = {item["id"] for item, _ in audio_map if EXACT_MEASUREMENT_RE.search(item["text"])}
    clip_pairs = [(item["id"], str(wav_p)) for item, wav_p in audio_map]
    engines_out: dict[str, Any] = {}

    for eng in eng_list:
        raw_map = _transcribe_batch_for_engine(eng, clip_pairs, use_gpu_lock=True)
        per_clip: list[dict[str, Any]] = []
        r_cer, p_cer = [], []
        r_wer, p_wer = [], []
        r_kw, p_kw, t_kw = 0, 0, 0
        r_cad, p_cad = 0, 0
        r_route, p_route = 0, 0
        r_int, p_int = 0, 0
        lats: list[float] = []

        for item, wav_p in audio_map:
            cid = item["id"]
            rec = raw_map[cid]
            hyp_raw = rec["text"]
            pp = postprocess_3d_transcript(hyp_raw)
            hyp_pp = pp.corrected_text

            sc_r = score_transcript_pair(item["text"], hyp_raw, item["domain_keywords"])
            sc_p = score_transcript_pair(item["text"], hyp_pp, item["domain_keywords"])
            rt_r = _evaluate_route_and_intent(hyp_raw, item["expected_intent"], item["expected_route"])
            rt_p = _evaluate_route_and_intent(hyp_pp, item["expected_intent"], item["expected_route"])

            r_cer.append(sc_r["cer_nospace"])
            p_cer.append(sc_p["cer_nospace"])
            r_wer.append(sc_r["wer"])
            p_wer.append(sc_p["wer"])
            r_kw += sc_r["kw_hits"]
            p_kw += sc_p["kw_hits"]
            t_kw += sc_r["kw_total"]
            r_route += int(rt_r["route_ok"])
            p_route += int(rt_p["route_ok"])
            r_int += int(rt_r["intent_ok"])
            p_int += int(rt_p["intent_ok"])
            if cid in cad_ids:
                r_cad += int(rt_r["has_cad_dim"])
                p_cad += int(rt_p["has_cad_dim"])
            lats.append(float(rec["latency_ms"]))

            per_clip.append({
                "id": cid,
                "lang": item["lang"],
                "ref": item["text"],
                "hyp_raw": hyp_raw,
                "hyp_pp": hyp_pp,
                "postprocess_edits": pp.edits,
                "cer_raw": sc_r["cer_nospace"],
                "cer_pp": sc_p["cer_nospace"],
                "wer_raw": sc_r["wer"],
                "wer_pp": sc_p["wer"],
                "kw_raw": f"{sc_r['kw_hits']}/{sc_r['kw_total']}",
                "kw_pp": f"{sc_p['kw_hits']}/{sc_p['kw_total']}",
                "pred_route_raw": rt_r["pred_route"],
                "route_ok_raw": rt_r["route_ok"],
                "pred_route_pp": rt_p["pred_route"],
                "route_ok_pp": rt_p["route_ok"],
                "intent_ok_raw": rt_r["intent_ok"],
                "intent_ok_pp": rt_p["intent_ok"],
                "latency_ms": round(float(rec["latency_ms"]), 2),
            })

        n = len(audio_map)
        n_cad = max(len(cad_ids), 1)
        engines_out[eng] = {
            "mean_latency_ms": round(statistics.mean(lats), 2) if lats else 0.0,
            "raw": {
                "mean_cer_nospace": round(statistics.mean(r_cer), 4),
                "mean_wer": round(statistics.mean(r_wer), 4),
                "keyword_exact_match_pct": round(100.0 * r_kw / max(t_kw, 1), 2),
                "keyword_hits": f"{r_kw}/{t_kw}",
                "cad_dim_extract_pct": round(100.0 * r_cad / n_cad, 2),
                "cad_dim_hits": f"{r_cad}/{len(cad_ids)}",
                "route_accuracy_pct": round(100.0 * r_route / max(n, 1), 2),
                "route_hits": f"{r_route}/{n}",
                "intent_accuracy_pct": round(100.0 * r_int / max(n, 1), 2),
                "intent_hits": f"{r_int}/{n}",
            },
            "postprocessed": {
                "mean_cer_nospace": round(statistics.mean(p_cer), 4),
                "mean_wer": round(statistics.mean(p_wer), 4),
                "keyword_exact_match_pct": round(100.0 * p_kw / max(t_kw, 1), 2),
                "keyword_hits": f"{p_kw}/{t_kw}",
                "cad_dim_extract_pct": round(100.0 * p_cad / n_cad, 2),
                "cad_dim_hits": f"{p_cad}/{len(cad_ids)}",
                "route_accuracy_pct": round(100.0 * p_route / max(n, 1), 2),
                "route_hits": f"{p_route}/{n}",
                "intent_accuracy_pct": round(100.0 * p_int / max(n, 1), 2),
                "intent_hits": f"{p_int}/{n}",
            },
            "clips": per_clip,
        }

    report_json_path = out_p / "field_bench_report.json"
    summary_md_path = out_p / "field_bench_summary.md"
    try:
        rel_json = str(report_json_path.relative_to(ROOT))
    except ValueError:
        rel_json = str(report_json_path)

    report = {
        "tool": "pocket3d_e21d_field_mic_bench",
        "version": "1.0",
        "mode": "live_mic" if live else "replay_dir",
        "session_label": session_label,
        "replay_dir": str(replay_dir) if replay_dir else None,
        "prompts_total": len(prompt_list),
        "clips_evaluated": len(audio_map),
        "cad_prompt_ids": sorted(cad_ids),
        "preflight_summary": preflight_summary,
        "preflight_clips": preflight_clips,
        "engines": engines_out,
        "report_json_rel": rel_json,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }

    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pocket3D v11.1 (E21d) — 1-Click macOS Live-Mic Thai/Isan Field-Bench CLI")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Interactive macOS microphone recording session (12 prompts)")
    mode.add_argument("--replay-dir", type=Path, help="Replay & score saved 16 kHz WAV clips from a directory")
    mode.add_argument("--list-devices", action="store_true", help="List detected macOS AVFoundation audio input devices")
    ap.add_argument("--engines", type=str, default="poopey_asr", help="Comma-separated ASR engines (e.g. poopey_asr,openthaiv21_mlx)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON + Markdown report")
    ap.add_argument("--session-label", type=str, default="field_session_01", help="Speaker / room label for report metadata")
    ap.add_argument("--device-index", type=str, default=None, help="Explicit macOS AVFoundation audio input index (e.g. 0)")
    ap.add_argument("--max-sec", type=float, default=7.0, help="Max recording seconds per prompt in --live mode")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_devices:
        devs = list_macos_audio_devices()
        idx, name = detect_default_macos_mic_index()
        print(json.dumps({"default_index": idx, "default_name": name, "devices": devs}, ensure_ascii=False, indent=2))
        return 0

    engs = [e.strip() for e in args.engines.split(",") if e.strip()]
    rep = run_field_bench(
        out_dir=args.out_dir,
        replay_dir=args.replay_dir,
        live=args.live,
        engines=engs,
        session_label=args.session_label,
        device_index=args.device_index,
        max_duration_sec=args.max_sec,
    )
    print(
        f"[E21d Field-Bench] mode={rep['mode']} | clips={rep['clips_evaluated']}/{rep['prompts_total']} | "
        f"preflight={rep['preflight_summary']['passed']}/{rep['clips_evaluated']} | "
        f"elapsed={rep['elapsed_seconds']}s | report={Path(args.out_dir) / 'field_bench_summary.md'}"
    )
    for eng, ed in rep["engines"].items():
        r, p = ed["raw"], ed["postprocessed"]
        print(
            f"  {eng}: CER {r['mean_cer_nospace']*100:.2f}% -> {p['mean_cer_nospace']*100:.2f}% | "
            f"KW {r['keyword_exact_match_pct']:.1f}% -> {p['keyword_exact_match_pct']:.1f}% | "
            f"CAD {r['cad_dim_hits']} -> {p['cad_dim_hits']} | "
            f"Route {r['route_hits']} -> {p['route_hits']} | Lat={ed['mean_latency_ms']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
