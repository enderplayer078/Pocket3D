"""Plug-and-play Offline Thai/EN TTS engines behind ``contracts.speech.SpeechTTSProvider``.

Provides:
  - ``MMSTTSThaiProvider``: 100% offline neural VITS Thai TTS (``facebook/mms-tts-tha``, ~145 MB, CC-BY-NC-4.0)
  - ``MacOSSayTTSProvider``: 100% offline zero-RAM macOS built-in ``say`` (``Kanya`` TH / ``Samantha`` EN)
  - ``F5TTSThaiProvider``: ready-to-enable adapter for ``VIZINTZOR/F5-TTS-THAI`` / ``f5-tts-mlx``
  - ``HTTPWebhookTTSProvider`` & ``TeammatePluginTTSProvider``: 1-env-var teammate hot-swap adapters
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

from contracts.speech import SpeechSynthesisResult
from speech.audio_utils import SPEECH_MODELS_DIR, detect_script_language, ensure_ssd_env, wav_duration_and_sr

# Common Pocket3D English/acronym terms mapped to Thai phonetics for Thai-script-only VITS models (MMS-TTS-Tha)
_MMS_THAI_PHONETIC_MAP: list[tuple[str, str]] = [
    ("Pocket3D", "พ็อกเก็ตสามดี"),
    ("pocket3d", "พ็อกเก็ตสามดี"),
    ("Hunyuan3D", "ฮุนหยวนสามดี"),
    ("Parametric CAD", "พาราเมตริกแคด"),
    ("parametric_cad", "พาราเมตริกแคด"),
    ("text_to_mesh", "สร้างเมชสามมิติ"),
    ("A-Pose", "ท่าเอโพส"),
    ("a-pose", "ท่าเอโพส"),
    ("A-pose", "ท่าเอโพส"),
    ("GLB", "จีแอลบี"),
    ("FBX", "เอฟบีเอ็กซ์"),
    ("CAD", "แคด"),
    ("PBR", "พีบีอาร์"),
    ("PCB", "พีซีบี"),
    ("UV", "ยูวี"),
    ("3D", "สามดี"),
    ("Mesh", "เมช"),
    ("mesh", "เมช"),
    ("Rig", "ริก"),
    ("LED", "แอลอีดี"),
    ("Vespa", "เวสป้า"),
]


def _failed_tts(provider_id: str, text: str, language: str, voice: str, error: str, *, latency_ms: float = 0.0, extra: dict[str, Any] | None = None) -> SpeechSynthesisResult:
    return SpeechSynthesisResult(
        audio_path=None,
        text=text,
        language=language,
        voice=voice,
        provider_id=provider_id,
        duration_sec=0.0,
        sample_rate=16000,
        latency_ms=round(max(0.0, latency_ms), 2),
        status="failed",
        error=error,
        extra=extra or {},
    )


def _normalize_text_for_mms_thai(text: str) -> str:
    """Convert digits and known 3D acronyms into Thai script so MMS-TTS-Tha VITS never drops OOV tokens."""
    out = text
    for src, rep in _MMS_THAI_PHONETIC_MAP:
        out = out.replace(src, f" {rep} ")

    # Convert integers to Thai spoken words if pythainlp is available
    try:
        from pythainlp.util import num_to_thaiword  # type: ignore

        def _num_sub(m: re.Match[str]) -> str:
            try:
                return f" {num_to_thaiword(int(m.group(0)))} "
            except Exception:
                return m.group(0)

        out = re.sub(r"\b\d+\b", _num_sub, out)
    except ImportError:
        pass

    # Strip remaining ASCII punctuation/letters not in Thai VITS vocab (keep Thai + spaces)
    out = re.sub(r"[^\u0e00-\u0e7f\s]", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out or "พร้อมทำงานแล้วครับ"


def _write_pcm16_wav(path: Path, samples: Any, sample_rate: int) -> None:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


class MMSTTSThaiProvider:
    """100% offline neural Thai VITS TTS (``facebook/mms-tts-tha``, ~145 MB, CC-BY-NC-4.0)."""

    provider_id = "mms_tts_tha"
    repo_id = "facebook/mms-tts-tha"

    def __init__(self, model_dir: str | Path | None = None, *, local_files_only: bool = True) -> None:
        ensure_ssd_env()
        self.model_dir = Path(model_dir) if model_dir else (SPEECH_MODELS_DIR / "mms-tts-tha")
        self.local_files_only = local_files_only
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_ms: float = 0.0

    def _has_local_weights(self) -> bool:
        return (
            self.model_dir.is_dir()
            and (self.model_dir / "config.json").is_file()
            and (
                (self.model_dir / "model.safetensors").is_file()
                or (self.model_dir / "pytorch_model.bin").is_file()
            )
        )

    def is_available(self) -> bool:
        if not self._has_local_weights():
            return False
        try:
            importlib.import_module("torch")
            importlib.import_module("transformers")
            return True
        except ImportError:
            return False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        ensure_ssd_env()
        from transformers import AutoTokenizer, VitsModel

        t0 = time.monotonic()
        src = str(self.model_dir) if self._has_local_weights() else self.repo_id
        local_only = self.local_files_only and self._has_local_weights()
        self._tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
        # VITS runs super fast on M4 CPU (~0.1-0.25s) and avoids MPS stochastic duration bugs
        self._model = VitsModel.from_pretrained(src, local_files_only=local_only).eval()
        self._load_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult:
        out_p = Path(output_path)
        t0 = time.monotonic()
        clean_text = (text or "").strip()
        if not clean_text:
            return _failed_tts(self.provider_id, text, language, voice or "mms-tha", "Empty text for TTS synthesis.")
        try:
            self._ensure_loaded()
            import torch

            spoken = _normalize_text_for_mms_thai(clean_text)
            inputs = self._tokenizer(spoken, return_tensors="pt")
            t_inf = time.monotonic()
            with torch.no_grad():
                waveform = self._model(**inputs).waveform[0].cpu().numpy()
            infer_ms = round((time.monotonic() - t_inf) * 1000.0, 2)

            sr = int(self._model.config.sampling_rate)
            _write_pcm16_wav(out_p, waveform, sr)
            dur_sec = round(float(len(waveform)) / float(sr), 4)
            return SpeechSynthesisResult(
                audio_path=str(out_p),
                text=clean_text,
                language=language or "th",
                voice=voice or "mms-tha-vits",
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                sample_rate=sr,
                latency_ms=infer_ms,
                status="ok",
                extra={
                    "repo_id": self.repo_id,
                    "license": "CC-BY-NC-4.0",
                    "normalized_thai_input": spoken,
                    "device": "cpu",
                    "load_ms": self._load_ms,
                    "rtf": round((infer_ms / 1000.0) / max(dur_sec, 1e-6), 4),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_tts(
                self.provider_id,
                clean_text,
                language,
                voice or "mms-tha",
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class MacOSSayTTSProvider:
    """100% offline zero-RAM macOS native TTS using ``say`` (``Kanya`` TH / ``Samantha`` EN) -> WAV."""

    provider_id = "macos_say"

    def __init__(self, *, thai_voice: str = "Kanya", english_voice: str = "Samantha", sample_rate: int = 22050) -> None:
        self.thai_voice = thai_voice
        self.english_voice = english_voice
        self.sample_rate = int(sample_rate)

    def is_available(self) -> bool:
        return sys.platform == "darwin" and bool(shutil.which("say")) and bool(
            shutil.which("afconvert") or shutil.which("ffmpeg")
        )

    def _pick_voice(self, text: str, language: str, explicit_voice: str | None) -> str:
        if explicit_voice:
            return explicit_voice
        lang = (language or "auto").lower()
        if lang in ("en", "english", "en-us", "en-gb"):
            return self.english_voice
        if lang in ("th", "thai", "isan", "th-th"):
            return self.thai_voice
        detected = detect_script_language(text)
        return self.english_voice if detected == "en" else self.thai_voice

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult:
        out_p = Path(output_path)
        t0 = time.monotonic()
        clean_text = (text or "").strip()
        chosen_voice = self._pick_voice(clean_text, language, voice)
        if not clean_text:
            return _failed_tts(self.provider_id, text, language, chosen_voice, "Empty text for TTS synthesis.")
        if not self.is_available():
            return _failed_tts(self.provider_id, clean_text, language, chosen_voice, "macOS `say` / audio converter not available.")

        out_p.parent.mkdir(parents=True, exist_ok=True)
        aiff_p = out_p.with_suffix(".aiff")
        try:
            cmd_say = ["say", "-v", chosen_voice]
            rate_wpm = kwargs.get("rate_wpm")
            if rate_wpm:
                cmd_say.extend(["-r", str(int(rate_wpm))])
            cmd_say.extend(["-o", str(aiff_p), clean_text])
            r_say = subprocess.run(cmd_say, capture_output=True, text=True, timeout=60)
            if r_say.returncode != 0 or not aiff_p.is_file():
                return _failed_tts(
                    self.provider_id,
                    clean_text,
                    language,
                    chosen_voice,
                    f"say failed: {r_say.stderr.strip()[:250]}",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                )

            if shutil.which("afconvert"):
                r_conv = subprocess.run(
                    [
                        "afconvert",
                        "-f",
                        "WAVE",
                        "-d",
                        f"LEI16@{self.sample_rate}",
                        "-c",
                        "1",
                        str(aiff_p),
                        str(out_p),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            else:
                r_conv = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(aiff_p),
                        "-ac",
                        "1",
                        "-ar",
                        str(self.sample_rate),
                        "-sample_fmt",
                        "s16",
                        str(out_p),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            aiff_p.unlink(missing_ok=True)
            if r_conv.returncode != 0 or not out_p.is_file():
                return _failed_tts(
                    self.provider_id,
                    clean_text,
                    language,
                    chosen_voice,
                    f"WAV conversion failed: {r_conv.stderr.strip()[:250]}",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                )

            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            dur_sec, sr = wav_duration_and_sr(out_p)
            return SpeechSynthesisResult(
                audio_path=str(out_p),
                text=clean_text,
                language=language or detect_script_language(clean_text),
                voice=chosen_voice,
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                sample_rate=sr,
                latency_ms=latency_ms,
                status="ok",
                extra={
                    "backend": "macos-say",
                    "offline": True,
                    "rtf": round((latency_ms / 1000.0) / max(dur_sec, 1e-6), 4),
                },
            )
        except Exception as exc:  # noqa: BLE001
            aiff_p.unlink(missing_ok=True)
            return _failed_tts(
                self.provider_id,
                clean_text,
                language,
                chosen_voice,
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class F5TTSThaiProvider:
    """Ready-to-enable adapter for VIZINTZOR/F5-TTS-THAI (CC-BY-4.0) / f5-tts-mlx.

    WARNING: Do NOT run full snapshot_download on VIZINTZOR/F5-TTS-THAI (102.5 GB of intermediate
    training checkpoints). Fetch ONLY ``model_1000000.pt`` (1.35 GB), ``vocab.txt``, and ``config.json``
    into ``/Volumes/A/AI Workshop II/models/speech/f5-tts-thai/`` and install ``f5-tts-th``.
    """

    provider_id = "f5_tts_thai"
    SETUP_NOTE = (
        "F5-TTS-THAI weights/package not installed. To enable without downloading 102.5 GB of intermediate checkpoints: "
        "(1) `hf_hub_download('VIZINTZOR/F5-TTS-THAI', f, local_dir='/Volumes/A/AI Workshop II/models/speech/f5-tts-thai')` "
        "for ONLY ['model_1000000.pt', 'vocab.txt', 'config.json', 'sample/ref_audio.wav']; "
        "(2) install `f5-tts-th` into `/Volumes/A/AI Workshop II/.venvs/speech-mlx`."
    )

    def __init__(self, model_dir: str | Path | None = None) -> None:
        ensure_ssd_env()
        self.model_dir = Path(model_dir) if model_dir else (SPEECH_MODELS_DIR / "f5-tts-thai")
        self._tts: Any = None

    def is_available(self) -> bool:
        has_ckpt = (self.model_dir / "model_1000000.pt").is_file() and (self.model_dir / "vocab.txt").is_file()
        if not has_ckpt:
            return False
        try:
            importlib.import_module("f5_tts_th")
            return True
        except ImportError:
            return False

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult:
        out_p = Path(output_path)
        t0 = time.monotonic()
        if not self.is_available():
            return _failed_tts(
                self.provider_id,
                text,
                language,
                voice or "f5-tts-thai",
                self.SETUP_NOTE,
                extra={"repo_id": "VIZINTZOR/F5-TTS-THAI", "license": "CC-BY-4.0"},
            )
        try:
            from f5_tts_th.tts import TTS  # type: ignore

            if self._tts is None:
                self._tts = TTS(model="v1")
            ref_audio = str(kwargs.get("ref_audio") or (self.model_dir / "sample" / "ref_audio.wav"))
            ref_text = str(
                kwargs.get("ref_text")
                or "ฉันเดินทางไปเที่ยวที่จังหวัดเชียงใหม่ในช่วงฤดูหนาวเพื่อสัมผัสอากาศเย็นสบาย"
            )
            wav = self._tts.infer(
                ref_audio=ref_audio,
                ref_text=ref_text,
                gen_text=text,
                step=int(kwargs.get("steps", 16)),
                cfg=float(kwargs.get("cfg", 2.0)),
                speed=float(kwargs.get("speed", 1.0)),
            )
            _write_pcm16_wav(out_p, wav, 24000)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            dur_sec, sr = wav_duration_and_sr(out_p)
            return SpeechSynthesisResult(
                audio_path=str(out_p),
                text=text,
                language=language,
                voice=voice or "f5-tts-thai-v1",
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                sample_rate=sr,
                latency_ms=latency_ms,
                status="ok",
                extra={"repo_id": "VIZINTZOR/F5-TTS-THAI", "license": "CC-BY-4.0"},
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_tts(
                self.provider_id,
                text,
                language,
                voice or "f5-tts-thai",
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class HTTPWebhookTTSProvider:
    """Plug-and-play HTTP webhook TTS adapter (1 env var: ``POCKET3D_TTS_WEBHOOK_URL``)."""

    provider_id = "http_webhook_tts"

    def __init__(self, url: str | None = None, *, token: str | None = None, timeout_sec: float = 60.0) -> None:
        self.url = (url if url is not None else os.environ.get("POCKET3D_TTS_WEBHOOK_URL", "")).strip()
        self.token = (token if token is not None else os.environ.get("POCKET3D_TTS_WEBHOOK_TOKEN", "")).strip()
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        return bool(self.url)

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult:
        out_p = Path(output_path)
        t0 = time.monotonic()
        if not self.url:
            return _failed_tts(self.provider_id, text, language, voice or "webhook", "POCKET3D_TTS_WEBHOOK_URL is not configured.")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        payload = {"text": text, "language": language, "voice": voice, "options": kwargs}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if "json" in ctype:
                data = json.loads(raw.decode("utf-8"))
                audio_b64 = data.get("audio_base64")
                if not audio_b64:
                    return _failed_tts(self.provider_id, text, language, voice or "webhook", str(data.get("error") or "Missing audio_base64"))
                out_p.write_bytes(base64.b64decode(audio_b64))
            else:
                out_p.write_bytes(raw)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            dur_sec, sr = wav_duration_and_sr(out_p)
            return SpeechSynthesisResult(
                audio_path=str(out_p),
                text=text,
                language=language,
                voice=voice or "webhook",
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                sample_rate=sr,
                latency_ms=latency_ms,
                status="ok",
                extra={"webhook_url": self.url},
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_tts(
                self.provider_id,
                text,
                language,
                voice or "webhook",
                f"Webhook TTS error ({type(exc).__name__}): {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class TeammatePluginTTSProvider:
    """Drop-in local Python plugin adapter for a teammate's custom TTS (``POCKET3D_TTS_PLUGIN_SPEC``)."""

    provider_id = "teammate_plugin_tts"

    def __init__(self, plugin_spec: str | None = None) -> None:
        self.plugin_spec = (plugin_spec if plugin_spec is not None else os.environ.get("POCKET3D_TTS_PLUGIN_SPEC", "")).strip()
        self._target: Any = None

    def _resolve(self) -> Any:
        if self._target is not None:
            return self._target
        if not self.plugin_spec or ":" not in self.plugin_spec:
            return None
        mod, _, attr = self.plugin_spec.partition(":")
        obj = getattr(importlib.import_module(mod), attr)
        self._target = obj() if isinstance(obj, type) else obj
        return self._target

    def is_available(self) -> bool:
        if not self.plugin_spec:
            return False
        try:
            return self._resolve() is not None
        except Exception:
            return False

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult:
        out_p = Path(output_path)
        t0 = time.monotonic()
        if not self.plugin_spec:
            return _failed_tts(self.provider_id, text, language, voice or "plugin", "POCKET3D_TTS_PLUGIN_SPEC is not configured.")
        try:
            target = self._resolve()
            if hasattr(target, "synthesize"):
                out = target.synthesize(text, out_p, language=language, voice=voice, **kwargs)
                if isinstance(out, SpeechSynthesisResult):
                    return out
            elif callable(target):
                target(text, str(out_p), language=language, voice=voice, **kwargs)
            else:
                return _failed_tts(self.provider_id, text, language, voice or "plugin", f"Invalid plugin target {self.plugin_spec!r}")
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            dur_sec, sr = wav_duration_and_sr(out_p)
            return SpeechSynthesisResult(
                audio_path=str(out_p),
                text=text,
                language=language,
                voice=voice or "plugin",
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                sample_rate=sr,
                latency_ms=latency_ms,
                status="ok",
                extra={"plugin_spec": self.plugin_spec},
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_tts(
                self.provider_id,
                text,
                language,
                voice or "plugin",
                f"Plugin TTS error ({type(exc).__name__}): {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
