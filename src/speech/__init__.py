"""Pocket3D v10 Track 1 — Offline Bilingual Thai/EN/Isan Speech-to-3D & TTS Subsystem (E21).

Registers all local & plug-and-play ASR/TTS providers lazily onto ``contracts.speech.ASR_REGISTRY``
and ``contracts.speech.TTS_REGISTRY``. Swapping in a teammate's custom fine-tuned Thai Whisper+LoRA,
PoopeyASR, or Thai TTS requires only setting ``POCKET3D_ASR_PROVIDER`` / ``POCKET3D_TTS_PROVIDER``
with ZERO changes to Core 3D or Live Studio.
"""
from __future__ import annotations

from contracts.speech import (
    ASR_REGISTRY,
    TTS_REGISTRY,
    SpeechASRProvider,
    SpeechSegment,
    SpeechSynthesisResult,
    SpeechTranscriptionResult,
    SpeechTTSProvider,
)
from speech.audio_utils import SPEECH_MODELS_DIR, ensure_ssd_env
from speech.thai_3d_postprocessor import (
    PostProcessResult,
    normalize_thai_spoken_numbers,
    parse_thai_number_phrase,
    postprocess_3d_transcript,
)
from speech.voice_to_3d_bridge import (
    VoiceTo3DBridge,
    classify_voice_intent,
    format_status_feedback,
    list_speech_providers,
    synthesize_status_wav,
    transcribe_audio_bytes,
)

_REGISTERED = False


def register_default_providers(*, force: bool = False) -> None:
    """Lazily register all Pocket3D E21 ASR & TTS providers on the shared contract registries."""
    global _REGISTERED
    if _REGISTERED and not force:
        return

    ensure_ssd_env()

    # ASR providers (lazy strings so zero heavy ML imports happen at registration time)
    ASR_REGISTRY.register(
        "openthaiv21_mlx",
        "speech.asr_providers:OpenThai21MLXASRProvider",
        default=True,
        priority=100,
        description="iApp OpenThai2.1 ASR Offline (809M) converted to native Apple Silicon MLX FP16",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "openthaiv21_offline",
        "speech.asr_providers:OpenThai21ASRProvider",
        priority=90,
        description="iApp OpenThai2.1 ASR Offline (809M Whisper large-v3-turbo, #1 Thai ASR Leaderboard, MPS/CPU)",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "poopey_asr",
        "speech.asr_providers:PoopeyASRProvider",
        priority=80,
        description="Paxa PoopeyASR 50.5M INT8 ONNX CPU (arXiv:2612.05198, ~55 MB, syllable-rate TH/EN/Isan)",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "mlx_whisper_turbo",
        "speech.asr_providers:MLXWhisperASRProvider",
        priority=70,
        description="mlx-community/whisper-large-v3-turbo (809M native Apple Silicon MLX baseline)",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "thonburian_whisper",
        "speech.asr_providers:ThonburianWhisperASRProvider",
        priority=60,
        description="biodatlab/whisper-th-medium-combined (769M Apache-2.0 Thai Whisper baseline)",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "http_webhook",
        "speech.asr_providers:HTTPWebhookASRProvider",
        priority=40,
        description="Plug-and-play teammate HTTP webhook ASR (set POCKET3D_ASR_WEBHOOK_URL)",
        overwrite=True,
    )
    ASR_REGISTRY.register(
        "teammate_plugin",
        "speech.asr_providers:TeammatePluginASRProvider",
        priority=30,
        description="Plug-and-play teammate local Python/CLI ASR plugin (set POCKET3D_ASR_PLUGIN_SPEC or _CMD)",
        overwrite=True,
    )

    # TTS providers
    TTS_REGISTRY.register(
        "macos_say",
        "speech.tts_engine:MacOSSayTTSProvider",
        default=True,
        priority=90,
        description="100% offline zero-RAM macOS built-in TTS (Kanya TH / Samantha EN -> WAV)",
        overwrite=True,
    )
    TTS_REGISTRY.register(
        "mms_tts_tha",
        "speech.tts_engine:MMSTTSThaiProvider",
        priority=80,
        description="facebook/mms-tts-tha offline neural Thai VITS (~145 MB, CC-BY-NC-4.0)",
        overwrite=True,
    )
    TTS_REGISTRY.register(
        "f5_tts_thai",
        "speech.tts_engine:F5TTSThaiProvider",
        priority=70,
        description="VIZINTZOR/F5-TTS-THAI ready-to-enable zero-shot Thai neural TTS adapter (CC-BY-4.0)",
        overwrite=True,
    )
    TTS_REGISTRY.register(
        "http_webhook_tts",
        "speech.tts_engine:HTTPWebhookTTSProvider",
        priority=40,
        description="Plug-and-play teammate HTTP webhook TTS (set POCKET3D_TTS_WEBHOOK_URL)",
        overwrite=True,
    )
    TTS_REGISTRY.register(
        "teammate_plugin_tts",
        "speech.tts_engine:TeammatePluginTTSProvider",
        priority=30,
        description="Plug-and-play teammate local Python TTS plugin (set POCKET3D_TTS_PLUGIN_SPEC)",
        overwrite=True,
    )

    _REGISTERED = True


register_default_providers()

__all__ = [
    "ASR_REGISTRY",
    "TTS_REGISTRY",
    "SPEECH_MODELS_DIR",
    "SpeechASRProvider",
    "SpeechTTSProvider",
    "SpeechSegment",
    "SpeechTranscriptionResult",
    "SpeechSynthesisResult",
    "PostProcessResult",
    "VoiceTo3DBridge",
    "classify_voice_intent",
    "format_status_feedback",
    "list_speech_providers",
    "normalize_thai_spoken_numbers",
    "parse_thai_number_phrase",
    "postprocess_3d_transcript",
    "register_default_providers",
    "synthesize_status_wav",
    "transcribe_audio_bytes",
]
