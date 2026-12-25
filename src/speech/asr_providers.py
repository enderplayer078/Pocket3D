"""Plug-and-play Bilingual Thai/EN/Isan ASR providers behind ``contracts.speech.SpeechASRProvider``.

All heavy ML libraries (torch, transformers, mlx_whisper, onnxruntime, pythaiasr) are
imported lazily inside provider methods so ``src/speech`` loads cleanly in any venv
and unit tests run in <1s on CPU.
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from contracts.speech import SpeechSegment, SpeechTranscriptionResult
from speech.audio_utils import (
    SPEECH_MODELS_DIR,
    detect_script_language,
    ensure_ssd_env,
    load_audio_16k_mono,
    wav_duration_and_sr,
)


def _failed_asr(provider_id: str, audio_path: str | Path, error: str, *, latency_ms: float = 0.0, extra: dict[str, Any] | None = None) -> SpeechTranscriptionResult:
    return SpeechTranscriptionResult(
        text="",
        language="th",
        provider_id=provider_id,
        duration_sec=0.0,
        latency_ms=round(max(0.0, latency_ms), 2),
        audio_path=str(audio_path),
        status="failed",
        error=error,
        extra=extra or {},
    )


def _normalize_whisper_lang(language: str | None) -> str | None:
    if not language:
        return None
    low = language.strip().lower()
    if low in ("auto", "detect", "mixed", "bilingual"):
        return None
    if low in ("th", "thai", "isan", "th-th"):
        return "th"
    if low in ("en", "english", "en-us", "en-gb"):
        return "en"
    return low


def _select_torch_device(requested: str = "auto") -> tuple[str, Any]:
    import torch

    req = (requested or "auto").lower()
    if req == "mps" or (req == "auto" and torch.backends.mps.is_available()):
        return "mps", torch.float16
    if req == "cuda" and torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


class _HFWhisperBaseProvider:
    """Shared offline-first HuggingFace Whisper backend for OpenThai2.1 & Thonburian Whisper."""

    provider_id: str = "hf_whisper"
    default_repo_id: str = ""
    default_local_dirname: str = ""
    default_num_beams: int = 1
    default_language_when_auto: str | None = None

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str = "auto",
        num_beams: int | None = None,
        local_files_only: bool = True,
    ) -> None:
        ensure_ssd_env()
        self.model_dir = Path(model_dir) if model_dir else (SPEECH_MODELS_DIR / self.default_local_dirname)
        self.device_pref = device
        self.num_beams = self.default_num_beams if num_beams is None else int(num_beams)
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._load_ms: float = 0.0

    def _has_local_weights(self) -> bool:
        return (
            self.model_dir.is_dir()
            and (self.model_dir / "config.json").is_file()
            and (
                (self.model_dir / "model.safetensors").is_file()
                or (self.model_dir / "pytorch_model.bin").is_file()
                or any(self.model_dir.glob("model-*.safetensors"))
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
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        t0 = time.monotonic()
        src = str(self.model_dir) if self._has_local_weights() else self.default_repo_id
        local_only = self.local_files_only and self._has_local_weights()
        self._device, self._dtype = _select_torch_device(self.device_pref)

        self._processor = WhisperProcessor.from_pretrained(src, local_files_only=local_only)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            src,
            dtype=self._dtype,
            local_files_only=local_only,
        )
        # Re-enable KV cache at inference (training checkpoints like OpenThai2.1 sometimes save use_cache=false)
        if hasattr(self._model.config, "use_cache"):
            self._model.config.use_cache = True
        if hasattr(self._model, "generation_config") and self._model.generation_config is not None:
            self._model.generation_config.forced_decoder_ids = None
            self._model.generation_config.use_cache = True
            self._model.generation_config.max_length = None
        if hasattr(self._model.config, "forced_decoder_ids"):
            self._model.config.forced_decoder_ids = None

        self._model = self._model.to(self._device).eval()
        # MPS stability: keep model weights aligned with compute dtype
        if self._device == "mps":
            torch.mps.empty_cache()
        self._load_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult:
        p = Path(audio_path)
        t0 = time.monotonic()
        if not p.is_file():
            return _failed_asr(self.provider_id, p, f"Audio file not found: {p}")
        try:
            audio, sr = load_audio_16k_mono(p)
            duration_sec = round(float(len(audio)) / float(sr), 4)
            self._ensure_loaded()
            import torch
            inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
            input_features = inputs.input_features.to(device=self._device, dtype=self._dtype)

            lang_code = _normalize_whisper_lang(language)
            if lang_code is None:
                lang_code = self.default_language_when_auto

            beams = int(kwargs.get("num_beams", self.num_beams))
            gen_kwargs: dict[str, Any] = {
                "task": "transcribe",
                "num_beams": beams,
                "use_cache": True,
                "max_new_tokens": int(kwargs.get("max_new_tokens", 224)),
            }
            if lang_code:
                gen_kwargs["language"] = lang_code

            t_inf = time.monotonic()
            with torch.no_grad():
                pred_ids = self._model.generate(input_features, **gen_kwargs)
            if self._device == "mps":
                torch.mps.synchronize()
            infer_ms = round((time.monotonic() - t_inf) * 1000.0, 2)

            text = self._processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            total_ms = round((time.monotonic() - t0) * 1000.0, 2)
            if not text:
                return _failed_asr(
                    self.provider_id,
                    p,
                    "Empty transcription produced by model.",
                    latency_ms=total_ms,
                )

            detected_lang = lang_code or detect_script_language(text)
            return SpeechTranscriptionResult(
                text=text,
                language=detected_lang,
                provider_id=self.provider_id,
                duration_sec=duration_sec,
                latency_ms=infer_ms,
                segments=[SpeechSegment(start_sec=0.0, end_sec=duration_sec, text=text)],
                audio_path=str(p),
                status="ok",
                extra={
                    "repo_id": self.default_repo_id,
                    "device": self._device,
                    "num_beams": beams,
                    "load_ms": self._load_ms,
                    "total_call_ms": total_ms,
                    "rtf": round((infer_ms / 1000.0) / max(duration_sec, 1e-6), 4),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_asr(
                self.provider_id,
                p,
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class OpenThai21ASRProvider(_HFWhisperBaseProvider):
    """iApp OpenThai2.1 ASR Offline (809M Whisper large-v3-turbo, #1 Thai ASR Leaderboard, Isan 2.52%)."""

    provider_id = "openthaiv21_offline"
    default_repo_id = "iapp/OpenThai2.1-ASR-Offline-20261212"
    default_local_dirname = "OpenThai2.1-ASR-Offline-20261212"
    default_num_beams = 1  # Greedy default for low latency; pass num_beams=5 for iApp beam-search mode
    default_language_when_auto = None  # Allows Whisper native language detection across Thai & pure English


class ThonburianWhisperASRProvider(_HFWhisperBaseProvider):
    """Biodatlab Thonburian Whisper Medium Combined (769M Whisper-medium, Apache-2.0)."""

    provider_id = "thonburian_whisper"
    default_repo_id = "biodatlab/whisper-th-medium-combined"
    default_local_dirname = "whisper-th-medium-combined"
    default_num_beams = 1
    default_language_when_auto = None


def convert_hf_whisper_to_mlx(src_dir: str | Path, dst_dir: str | Path, *, dtype: str = "float16") -> Path:
    """Convert a local HuggingFace Whisper safetensors checkpoint (e.g. OpenThai2.1) into mlx-whisper format."""
    import mlx.core as mx
    from safetensors.numpy import load_file

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    hf_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    mlx_cfg = {
        "n_mels": int(hf_cfg["num_mel_bins"]),
        "n_audio_ctx": int(hf_cfg["max_source_positions"]),
        "n_audio_state": int(hf_cfg["d_model"]),
        "n_audio_head": int(hf_cfg["encoder_attention_heads"]),
        "n_audio_layer": int(hf_cfg["encoder_layers"]),
        "n_vocab": int(hf_cfg["vocab_size"]),
        "n_text_ctx": int(hf_cfg["max_target_positions"]),
        "n_text_state": int(hf_cfg["d_model"]),
        "n_text_head": int(hf_cfg["decoder_attention_heads"]),
        "n_text_layer": int(hf_cfg["decoder_layers"]),
        "model_type": "whisper",
    }

    # Load all safetensors shards
    hf_weights: dict[str, Any] = {}
    single = src / "model.safetensors"
    if single.is_file():
        hf_weights.update(load_file(str(single)))
    else:
        for shard in sorted(src.glob("model-*.safetensors")):
            hf_weights.update(load_file(str(shard)))

    def _map_key(k: str) -> str | None:
        if k.startswith("model."):
            k = k[len("model.") :]
        if k in ("proj_out.weight", "encoder.embed_positions.weight"):
            return None  # proj_out tied with decoder.token_embedding; encoder pos is fixed sinusoids in mlx-whisper
        # Top-level embeddings / norms / convs
        exact = {
            "encoder.conv1.weight": "encoder.conv1.weight",
            "encoder.conv1.bias": "encoder.conv1.bias",
            "encoder.conv2.weight": "encoder.conv2.weight",
            "encoder.conv2.bias": "encoder.conv2.bias",
            "encoder.layer_norm.weight": "encoder.ln_post.weight",
            "encoder.layer_norm.bias": "encoder.ln_post.bias",
            "decoder.embed_tokens.weight": "decoder.token_embedding.weight",
            "decoder.embed_positions.weight": "decoder.positional_embedding",
            "decoder.layer_norm.weight": "decoder.ln.weight",
            "decoder.layer_norm.bias": "decoder.ln.bias",
        }
        if k in exact:
            return exact[k]

        parts = k.split(".")
        if len(parts) < 4 or parts[1] != "layers":
            return None
        side = parts[0]  # encoder | decoder
        idx = parts[2]
        rest = ".".join(parts[3:])
        block_map = {
            "self_attn.q_proj.weight": "attn.query.weight",
            "self_attn.q_proj.bias": "attn.query.bias",
            "self_attn.k_proj.weight": "attn.key.weight",
            "self_attn.v_proj.weight": "attn.value.weight",
            "self_attn.v_proj.bias": "attn.value.bias",
            "self_attn.out_proj.weight": "attn.out.weight",
            "self_attn.out_proj.bias": "attn.out.bias",
            "self_attn_layer_norm.weight": "attn_ln.weight",
            "self_attn_layer_norm.bias": "attn_ln.bias",
            "encoder_attn.q_proj.weight": "cross_attn.query.weight",
            "encoder_attn.q_proj.bias": "cross_attn.query.bias",
            "encoder_attn.k_proj.weight": "cross_attn.key.weight",
            "encoder_attn.v_proj.weight": "cross_attn.value.weight",
            "encoder_attn.v_proj.bias": "cross_attn.value.bias",
            "encoder_attn.out_proj.weight": "cross_attn.out.weight",
            "encoder_attn.out_proj.bias": "cross_attn.out.bias",
            "encoder_attn_layer_norm.weight": "cross_attn_ln.weight",
            "encoder_attn_layer_norm.bias": "cross_attn_ln.bias",
            "fc1.weight": "mlp1.weight",
            "fc1.bias": "mlp1.bias",
            "fc2.weight": "mlp2.weight",
            "fc2.bias": "mlp2.bias",
            "final_layer_norm.weight": "mlp_ln.weight",
            "final_layer_norm.bias": "mlp_ln.bias",
        }
        mapped = block_map.get(rest)
        if mapped is None:
            return None
        return f"{side}.blocks.{idx}.{mapped}"

    target_dtype = mx.float16 if dtype == "float16" else mx.float32
    mlx_weights: dict[str, Any] = {}
    for k, arr in hf_weights.items():
        mk = _map_key(k)
        if mk is None:
            continue
        # Conv1d weights: PyTorch (out, in, kernel) -> MLX (out, kernel, in)
        if mk in ("encoder.conv1.weight", "encoder.conv2.weight") and arr.ndim == 3:
            arr = arr.transpose(0, 2, 1)
        mlx_weights[mk] = mx.array(arr).astype(target_dtype)

    (dst / "config.json").write_text(json.dumps(mlx_cfg, indent=2) + "\n", encoding="utf-8")
    mx.save_safetensors(str(dst / "weights.safetensors"), mlx_weights)
    return dst


class MLXWhisperASRProvider:
    """Fast Apple Silicon native MLX Whisper provider (supports whisper-large-v3-turbo & converted OpenThai2.1)."""

    provider_id = "mlx_whisper_turbo"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        provider_id: str | None = None,
        repo_id: str = "mlx-community/whisper-large-v3-turbo",
        default_language_when_auto: str | None = None,
        without_timestamps: bool = False,
    ) -> None:
        ensure_ssd_env()
        if provider_id:
            self.provider_id = provider_id
        self.repo_id = repo_id
        self.model_dir = Path(model_dir) if model_dir else (SPEECH_MODELS_DIR / "whisper-large-v3-turbo-mlx")
        self.default_language_when_auto = default_language_when_auto
        self.without_timestamps = without_timestamps

    def _has_local_weights(self) -> bool:
        return (
            self.model_dir.is_dir()
            and (self.model_dir / "config.json").is_file()
            and (
                (self.model_dir / "weights.safetensors").is_file()
                or (self.model_dir / "weights.npz").is_file()
            )
        )

    def is_available(self) -> bool:
        if not self._has_local_weights():
            return False
        try:
            importlib.import_module("mlx_whisper")
            return True
        except ImportError:
            return False

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult:
        p = Path(audio_path)
        t0 = time.monotonic()
        if not p.is_file():
            return _failed_asr(self.provider_id, p, f"Audio file not found: {p}")
        try:
            import mlx.core as mx
            import mlx_whisper

            dur_sec, _ = wav_duration_and_sr(p)
            lang_code = _normalize_whisper_lang(language)
            if lang_code is None:
                lang_code = self.default_language_when_auto

            decode_opts: dict[str, Any] = {
                "path_or_hf_repo": str(self.model_dir),
                "fp16": True,
                "temperature": float(kwargs.get("temperature", 0.0)),
                "without_timestamps": bool(kwargs.get("without_timestamps", self.without_timestamps)),
                "verbose": False,
                "condition_on_previous_text": False,
            }
            if lang_code:
                decode_opts["language"] = lang_code

            t_inf = time.monotonic()
            out = mlx_whisper.transcribe(str(p), **decode_opts)
            infer_ms = round((time.monotonic() - t_inf) * 1000.0, 2)

            text = str(out.get("text") or "").strip()
            if not text:
                return _failed_asr(
                    self.provider_id,
                    p,
                    "Empty transcription produced by mlx-whisper.",
                    latency_ms=infer_ms,
                )

            segs: list[SpeechSegment] = []
            for s in out.get("segments") or []:
                st = max(0.0, float(s.get("start", 0.0)))
                en = max(st, float(s.get("end", st)))
                stxt = str(s.get("text") or "").strip()
                if stxt:
                    segs.append(SpeechSegment(start_sec=round(st, 3), end_sec=round(en, 3), text=stxt))

            detected_lang = str(out.get("language") or lang_code or detect_script_language(text))
            peak_metal_gib = round(mx.get_peak_memory() / float(1024**3), 4)
            return SpeechTranscriptionResult(
                text=text,
                language=detected_lang,
                provider_id=self.provider_id,
                duration_sec=dur_sec,
                latency_ms=infer_ms,
                segments=segs or [SpeechSegment(start_sec=0.0, end_sec=dur_sec, text=text)],
                audio_path=str(p),
                status="ok",
                extra={
                    "repo_id": self.repo_id,
                    "model_dir": str(self.model_dir),
                    "backend": "mlx-whisper",
                    "peak_metal_gib": peak_metal_gib,
                    "rtf": round((infer_ms / 1000.0) / max(dur_sec, 1e-6), 4),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_asr(
                self.provider_id,
                p,
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class OpenThai21MLXASRProvider(MLXWhisperASRProvider):
    """OpenThai2.1 ASR Offline converted to native Apple Silicon MLX FP16 format."""

    provider_id = "openthaiv21_mlx"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        super().__init__(
            model_dir=model_dir or (SPEECH_MODELS_DIR / "OpenThai2.1-ASR-Offline-MLX"),
            provider_id="openthaiv21_mlx",
            repo_id="iapp/OpenThai2.1-ASR-Offline-20261212 (MLX FP16 conversion)",
            default_language_when_auto=None,
            without_timestamps=True,
        )


class PoopeyASRProvider:
    """Ultra-light Paxa PoopeyASR 50.5M INT8 ONNX provider (arXiv:2612.05198, CC-BY-SA-4.0).

    Supports two clean modes:
      - ``source="pythaiasr_onnx"`` (default): uses PyThaiNLP's public ungated CC-BY-SA-4.0 ONNX
        export (``pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx``, ~55 MB INT8) via pure ONNX Runtime CPU.
      - ``source="paxalabs_gated"``: ready-to-enable adapter for the official gated upstream
        ``paxalabs/paxa-poopeyasr-50m`` (requires accepting CC-BY-SA-4.0 terms on HF + ``hf auth login``).
    """

    provider_id = "poopey_asr"
    GATED_AUTH_STEPS = (
        "Upstream paxalabs/paxa-poopeyasr-50m is gated (gated: auto, CC-BY-SA-4.0). "
        "To enable the official gated package: (1) Visit https://huggingface.co/paxalabs/paxa-poopeyasr-50m "
        "and accept the CC-BY-SA-4.0 terms; (2) run `hf auth login` with your token; "
        "(3) install `pip install paxa-poopeyasr` in `/Volumes/A/AI Workshop II/.venvs/speech-mlx`. "
        "Alternatively, use the ungated PyThaiNLP ONNX export (`source='pythaiasr_onnx'`)."
    )

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        precision: str = "int8",
        source: str = "pythaiasr_onnx",
        num_threads: int = 4,
    ) -> None:
        ensure_ssd_env()
        self.model_dir = Path(model_dir) if model_dir else (SPEECH_MODELS_DIR / "paxa-poopeyasr-50m-onnx")
        self.precision = precision.lower()
        self.source = source
        self.num_threads = num_threads
        self._engine: Any = None
        self._load_ms: float = 0.0

    def _has_onnx_files(self) -> bool:
        needed = [
            "config.json",
            "front.fp32.onnx",
            "pos.fp32.onnx",
            "cut.fp32.onnx",
            f"frame_encoder.{self.precision}.onnx",
            f"syllable_reader.{self.precision}.onnx",
        ]
        return self.model_dir.is_dir() and all((self.model_dir / f).is_file() for f in needed)

    def is_available(self) -> bool:
        if self.source == "paxalabs_gated":
            try:
                importlib.import_module("poopeyasr")
                return bool(os.environ.get("HF_TOKEN") or (Path.home() / ".cache" / "huggingface" / "token").is_file())
            except ImportError:
                return False
        if not self._has_onnx_files():
            return False
        try:
            importlib.import_module("onnxruntime")
            importlib.import_module("pythaiasr.paxa_poopeyasr")
            return True
        except ImportError:
            return False

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        t0 = time.monotonic()
        if self.source == "paxalabs_gated":
            try:
                import poopeyasr  # type: ignore
            except ImportError as exc:
                raise RuntimeError(self.GATED_AUTH_STEPS) from exc
            self._engine = poopeyasr.load(weights=self.precision)
        else:
            from pythaiasr.paxa_poopeyasr import PaxaPoopeyASR

            self._engine = PaxaPoopeyASR(
                model_dir=str(self.model_dir),
                device="cpu",
                precision=self.precision,
                num_threads=self.num_threads,
            )
        self._load_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult:
        p = Path(audio_path)
        t0 = time.monotonic()
        if not p.is_file():
            return _failed_asr(self.provider_id, p, f"Audio file not found: {p}")
        if self.source == "paxalabs_gated" and not self.is_available():
            return _failed_asr(
                self.provider_id,
                p,
                self.GATED_AUTH_STEPS,
                extra={"gated": True, "upstream_repo": "paxalabs/paxa-poopeyasr-50m"},
            )
        try:
            audio, sr = load_audio_16k_mono(p)
            duration_sec = round(float(len(audio)) / float(sr), 4)
            self._ensure_loaded()

            t_inf = time.monotonic()
            if self.source == "paxalabs_gated":
                res = self._engine.transcribe(str(p))
            else:
                res = self._engine.transcribe(audio, sampling_rate=sr, return_timestamps=True)
            infer_ms = round((time.monotonic() - t_inf) * 1000.0, 2)

            text = str(res.get("text") if isinstance(res, dict) else res).strip()
            if not text:
                return _failed_asr(self.provider_id, p, "PoopeyASR returned empty transcript.", latency_ms=infer_ms)

            segs: list[SpeechSegment] = []
            if isinstance(res, dict):
                for s in res.get("syllables") or []:
                    st = max(0.0, float(s.get("start", 0.0)))
                    en = max(st, float(s.get("end", st)))
                    stxt = str(s.get("text") or "").strip()
                    if stxt:
                        segs.append(SpeechSegment(start_sec=round(st, 3), end_sec=round(en, 3), text=stxt))

            return SpeechTranscriptionResult(
                text=text,
                language=detect_script_language(text),
                provider_id=self.provider_id,
                duration_sec=duration_sec,
                latency_ms=infer_ms,
                segments=segs or [SpeechSegment(start_sec=0.0, end_sec=duration_sec, text=text)],
                audio_path=str(p),
                status="ok",
                extra={
                    "source": self.source,
                    "precision": self.precision,
                    "upstream_repo": "paxalabs/paxa-poopeyasr-50m",
                    "onnx_repo": "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx",
                    "license": "CC-BY-SA-4.0 (weights) / Apache-2.0 (code)",
                    "device": "cpu (onnxruntime)",
                    "load_ms": self._load_ms,
                    "rtf": round((infer_ms / 1000.0) / max(duration_sec, 1e-6), 4),
                    "gated_upstream_note": self.GATED_AUTH_STEPS,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_asr(
                self.provider_id,
                p,
                f"{type(exc).__name__}: {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class HTTPWebhookASRProvider:
    """Plug-and-play HTTP webhook ASR adapter for swapping in a teammate's custom ASR service.

    Set ``POCKET3D_ASR_PROVIDER=http_webhook`` and ``POCKET3D_ASR_WEBHOOK_URL=http://host:port/transcribe``
    to route all Pocket3D voice transcription to a teammate's custom Thai Whisper+LoRA or PoopeyASR API
    with ZERO changes to Core 3D or Live Studio.
    """

    provider_id = "http_webhook"

    def __init__(
        self,
        url: str | None = None,
        *,
        token: str | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self.url = (url if url is not None else os.environ.get("POCKET3D_ASR_WEBHOOK_URL", "")).strip()
        self.token = (token if token is not None else os.environ.get("POCKET3D_ASR_WEBHOOK_TOKEN", "")).strip()
        self.timeout_sec = float(os.environ.get("POCKET3D_ASR_WEBHOOK_TIMEOUT", timeout_sec))

    def is_available(self) -> bool:
        return bool(self.url)

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult:
        p = Path(audio_path)
        t0 = time.monotonic()
        if not self.url:
            return _failed_asr(self.provider_id, p, "POCKET3D_ASR_WEBHOOK_URL is not configured.")
        if not p.is_file():
            return _failed_asr(self.provider_id, p, f"Audio file not found: {p}")

        dur_sec, sr = wav_duration_and_sr(p)
        payload = {
            "filename": p.name,
            "language": language,
            "sample_rate": sr,
            "audio_base64": base64.b64encode(p.read_bytes()).decode("ascii"),
            "options": kwargs,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            infer_ms = round((time.monotonic() - t0) * 1000.0, 2)
            text = str(data.get("text") or "").strip()
            if not text:
                return _failed_asr(
                    self.provider_id,
                    p,
                    str(data.get("error") or "Webhook returned empty transcript."),
                    latency_ms=infer_ms,
                )
            segs = [
                SpeechSegment.from_dict(s) if isinstance(s, dict) else SpeechSegment(0.0, dur_sec, str(s))
                for s in (data.get("segments") or [])
            ]
            conf = data.get("confidence")
            return SpeechTranscriptionResult(
                text=text,
                language=str(data.get("language") or detect_script_language(text)),
                provider_id=str(data.get("provider_id") or self.provider_id),
                confidence=float(conf) if conf is not None else None,
                duration_sec=float(data.get("duration_sec") or dur_sec),
                latency_ms=infer_ms,
                segments=segs,
                audio_path=str(p),
                status="ok",
                extra={"webhook_url": self.url, **(data.get("extra") or {})},
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_asr(
                self.provider_id,
                p,
                f"Webhook error ({type(exc).__name__}): {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )


class TeammatePluginASRProvider:
    """Drop-in local plugin adapter for a teammate's custom ASR class, function, or CLI script.

    Swap via ONE env var (zero edits to Core 3D or Live Studio):
      - Python target: ``POCKET3D_ASR_PLUGIN_SPEC="my_module:MyWhisperLoRA"`` (class or callable)
      - Subprocess CLI: ``POCKET3D_ASR_PLUGIN_CMD="/path/to/python transcribe.py {audio_path} {language}"``
    """

    provider_id = "teammate_plugin"

    def __init__(
        self,
        plugin_spec: str | None = None,
        *,
        plugin_cmd: str | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.plugin_spec = (plugin_spec if plugin_spec is not None else os.environ.get("POCKET3D_ASR_PLUGIN_SPEC", "")).strip()
        self.plugin_cmd = (plugin_cmd if plugin_cmd is not None else os.environ.get("POCKET3D_ASR_PLUGIN_CMD", "")).strip()
        self.timeout_sec = timeout_sec
        self._loaded_target: Any = None

    def _resolve_target(self) -> Any:
        if self._loaded_target is not None:
            return self._loaded_target
        if not self.plugin_spec or ":" not in self.plugin_spec:
            return None
        mod_name, _, attr_name = self.plugin_spec.partition(":")
        obj = getattr(importlib.import_module(mod_name), attr_name)
        self._loaded_target = obj() if isinstance(obj, type) else obj
        return self._loaded_target

    def is_available(self) -> bool:
        if self.plugin_spec:
            try:
                return self._resolve_target() is not None
            except Exception:
                return False
        return bool(self.plugin_cmd)

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult:
        p = Path(audio_path)
        t0 = time.monotonic()
        if not p.is_file():
            return _failed_asr(self.provider_id, p, f"Audio file not found: {p}")
        dur_sec, _ = wav_duration_and_sr(p)

        try:
            if self.plugin_spec:
                target = self._resolve_target()
                if hasattr(target, "transcribe"):
                    out = target.transcribe(p, language=language, **kwargs)
                elif callable(target):
                    out = target(str(p), language=language, **kwargs)
                else:
                    return _failed_asr(self.provider_id, p, f"Plugin target {self.plugin_spec!r} is neither SpeechASRProvider nor callable.")

                infer_ms = round((time.monotonic() - t0) * 1000.0, 2)
                if isinstance(out, SpeechTranscriptionResult):
                    return out
                if isinstance(out, dict):
                    text = str(out.get("text") or "").strip()
                    if not text:
                        return _failed_asr(self.provider_id, p, str(out.get("error") or "Plugin returned empty text."), latency_ms=infer_ms)
                    return SpeechTranscriptionResult(
                        text=text,
                        language=str(out.get("language") or detect_script_language(text)),
                        provider_id=str(out.get("provider_id") or self.provider_id),
                        duration_sec=float(out.get("duration_sec") or dur_sec),
                        latency_ms=infer_ms,
                        audio_path=str(p),
                        status="ok",
                        extra={"plugin_spec": self.plugin_spec, **(out.get("extra") or {})},
                    )
                text = str(out or "").strip()
                if not text:
                    return _failed_asr(self.provider_id, p, "Plugin callable returned empty string.", latency_ms=infer_ms)
                return SpeechTranscriptionResult(
                    text=text,
                    language=detect_script_language(text),
                    provider_id=self.provider_id,
                    duration_sec=dur_sec,
                    latency_ms=infer_ms,
                    audio_path=str(p),
                    status="ok",
                    extra={"plugin_spec": self.plugin_spec},
                )

            if self.plugin_cmd:
                formatted = self.plugin_cmd.replace("{audio_path}", shlex.quote(str(p))).replace(
                    "{language}", shlex.quote(language)
                )
                r = subprocess.run(
                    shlex.split(formatted),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                )
                infer_ms = round((time.monotonic() - t0) * 1000.0, 2)
                if r.returncode != 0:
                    return _failed_asr(self.provider_id, p, f"Plugin CLI exited {r.returncode}: {r.stderr.strip()[:300]}", latency_ms=infer_ms)
                stdout = r.stdout.strip()
                try:
                    data = json.loads(stdout)
                    if isinstance(data, dict) and data.get("text"):
                        text = str(data["text"]).strip()
                        return SpeechTranscriptionResult(
                            text=text,
                            language=str(data.get("language") or detect_script_language(text)),
                            provider_id=str(data.get("provider_id") or self.provider_id),
                            duration_sec=dur_sec,
                            latency_ms=infer_ms,
                            audio_path=str(p),
                            status="ok",
                            extra={"plugin_cmd": self.plugin_cmd},
                        )
                except json.JSONDecodeError:
                    pass
                if not stdout:
                    return _failed_asr(self.provider_id, p, "Plugin CLI produced empty stdout.", latency_ms=infer_ms)
                return SpeechTranscriptionResult(
                    text=stdout,
                    language=detect_script_language(stdout),
                    provider_id=self.provider_id,
                    duration_sec=dur_sec,
                    latency_ms=infer_ms,
                    audio_path=str(p),
                    status="ok",
                    extra={"plugin_cmd": self.plugin_cmd},
                )

            return _failed_asr(
                self.provider_id,
                p,
                "Configure POCKET3D_ASR_PLUGIN_SPEC='module:Attr' or POCKET3D_ASR_PLUGIN_CMD to enable teammate_plugin.",
            )
        except Exception as exc:  # noqa: BLE001
            return _failed_asr(
                self.provider_id,
                p,
                f"Plugin error ({type(exc).__name__}): {exc}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
