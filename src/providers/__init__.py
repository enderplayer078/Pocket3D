"""Shared external/cloud inference provider adapters for Pocket3D."""
from __future__ import annotations

from .nvidia_nim import (
    DEFAULT_ARCHITECT_MODEL,
    DEFAULT_OMNI_MODEL,
    DEFAULT_VL_JUDGE_MODEL,
    NVIDIA_NIM_BASE_URL,
    NvidiaNIMClient,
    NvidiaNemotronArchitect,
    NvidiaNemotronVLJudge,
    NvidiaOmniSpeechProvider,
    extract_json,
    is_available,
    load_nvidia_api_key,
    register_nvidia_providers,
)

__all__ = [
    "NVIDIA_NIM_BASE_URL",
    "DEFAULT_VL_JUDGE_MODEL",
    "DEFAULT_ARCHITECT_MODEL",
    "DEFAULT_OMNI_MODEL",
    "load_nvidia_api_key",
    "is_available",
    "extract_json",
    "NvidiaNIMClient",
    "NvidiaNemotronVLJudge",
    "NvidiaNemotronArchitect",
    "NvidiaOmniSpeechProvider",
    "register_nvidia_providers",
]
