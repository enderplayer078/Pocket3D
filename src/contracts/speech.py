"""Plug-and-play Speech ASR & TTS contracts for Pocket3D (E21).

Teammates can swap in any Thai/English ASR or TTS backend (MLX Whisper, Typhoon-ASR,
Pathumma-Whisper, F5-TTS-Thai, edge-tts, Kokoro, VachanTTS, etc.) by implementing
``SpeechASRProvider`` or ``SpeechTTSProvider`` and registering it on ``ASR_REGISTRY`` / ``TTS_REGISTRY``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ._base import CONTRACT_VERSION, ContractBase, Status, status_errors
from .registry import ProviderNotFoundError, ProviderRegistry

__all__ = [
    "SpeechSegment",
    "SpeechTranscriptionResult",
    "SpeechSynthesisResult",
    "SpeechASRProvider",
    "SpeechTTSProvider",
    "ProviderRegistry",
    "ProviderNotFoundError",
    "ASR_REGISTRY",
    "TTS_REGISTRY",
    "SPEECH_SCHEMAS",
]


@dataclass
class SpeechSegment(ContractBase):
    """Timestamped ASR transcript segment."""

    start_sec: float
    end_sec: float
    text: str
    confidence: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if self.start_sec < 0 or self.end_sec < self.start_sec:
            errs.append(f"invalid segment bounds [{self.start_sec}, {self.end_sec}]")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            errs.append(f"segment confidence {self.confidence} outside [0, 1]")
        return errs


@dataclass
class SpeechTranscriptionResult(ContractBase):
    """Output of any ``SpeechASRProvider.transcribe(...)`` call."""

    text: str
    language: str = "th"
    provider_id: str = "unknown"
    confidence: float | None = None
    duration_sec: float = 0.0
    latency_ms: float = 0.0
    segments: list[SpeechSegment] = field(default_factory=list)
    audio_path: str | None = None
    status: Status = "ok"
    error: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("audio_path",)

    def _semantic_errors(self) -> list[str]:
        errs = status_errors(self, required_when_ok=("provider_id",))
        if self.status == "ok" and not self.text.strip():
            errs.append("status=ok requires non-empty transcript 'text'")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            errs.append(f"confidence {self.confidence} outside [0, 1]")
        if self.duration_sec < 0 or self.latency_ms < 0:
            errs.append("duration_sec and latency_ms must be >= 0")
        for i, seg in enumerate(self.segments):
            errs.extend(f"segments[{i}]: {e}" for e in seg._semantic_errors())
        return errs


@dataclass
class SpeechSynthesisResult(ContractBase):
    """Output of any ``SpeechTTSProvider.synthesize(...)`` call."""

    audio_path: str | None
    text: str
    language: str = "th"
    voice: str = "default"
    provider_id: str = "unknown"
    duration_sec: float = 0.0
    sample_rate: int = 24000
    latency_ms: float = 0.0
    status: Status = "ok"
    error: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("audio_path",)

    def _semantic_errors(self) -> list[str]:
        errs = status_errors(self, required_when_ok=("audio_path", "provider_id"))
        if self.sample_rate <= 0:
            errs.append("sample_rate must be > 0")
        if self.duration_sec < 0 or self.latency_ms < 0:
            errs.append("duration_sec and latency_ms must be >= 0")
        return errs


@runtime_checkable
class SpeechASRProvider(Protocol):
    """Hot-swappable Automatic Speech Recognition provider."""

    provider_id: str

    def is_available(self) -> bool: ...

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> SpeechTranscriptionResult: ...


@runtime_checkable
class SpeechTTSProvider(Protocol):
    """Hot-swappable Text-to-Speech provider."""

    provider_id: str

    def is_available(self) -> bool: ...

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        language: str = "th",
        voice: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesisResult: ...


ASR_REGISTRY = ProviderRegistry("asr", SpeechASRProvider)
TTS_REGISTRY = ProviderRegistry("tts", SpeechTTSProvider)

SPEECH_SCHEMAS: dict[str, dict[str, Any]] = {
    "SpeechSegment": SpeechSegment.json_schema(),
    "SpeechTranscriptionResult": SpeechTranscriptionResult.json_schema(),
    "SpeechSynthesisResult": SpeechSynthesisResult.json_schema(),
}
