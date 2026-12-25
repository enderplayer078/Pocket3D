"""Pocket3D v10 shared plug-and-play contracts (zero heavy dependencies).

Subsystems import their dataclasses, Protocols, JSON schemas, and ``ProviderRegistry``
from here or from the dedicated submodules:

* ``contracts.speech``  — ``SpeechASRProvider``, ``SpeechTTSProvider``, ``ASR_REGISTRY``, ``TTS_REGISTRY``
* ``contracts.mesh3d``  — ``Core3DProvider``, ``Mesh3DRequest``, ``Mesh3DArtifact``, ``CORE3D_REGISTRY``
* ``contracts.rigging`` — ``RigAnimProvider``, ``RigRequest``, ``RigArtifact``, ``RIG_REGISTRY``
* ``contracts.scene``   — ``SceneComposerProvider``, ``RoomSceneRequest``, ``RoomSceneArtifact``, ``SCENE_REGISTRY``
"""
from __future__ import annotations

from typing import Any

from ._base import CONTRACT_VERSION, ContractBase, Status, validate_against_schema
from .mesh3d import (
    CORE3D_REGISTRY,
    MESH3D_SCHEMAS,
    CanonicalPose,
    Core3DProvider,
    DelightMode,
    Mesh3DArtifact,
    Mesh3DRequest,
    PartManifestEntry,
    PBRMapSet,
)
from .registry import ProviderNotFoundError, ProviderRegistry
from .rigging import (
    RIG_REGISTRY,
    RIGGING_SCHEMAS,
    RigAnimationClip,
    RigAnimProvider,
    RigArtifact,
    RigJoint,
    RigRequest,
    SkeletonType,
)
from .scene import (
    SCENE_REGISTRY,
    SCENE_SCHEMAS,
    PlacedSceneObject,
    RoomSceneArtifact,
    RoomSceneRequest,
    SceneComposerProvider,
)
from .speech import (
    ASR_REGISTRY,
    SPEECH_SCHEMAS,
    TTS_REGISTRY,
    SpeechASRProvider,
    SpeechSegment,
    SpeechSynthesisResult,
    SpeechTranscriptionResult,
    SpeechTTSProvider,
)

ALL_SCHEMAS: dict[str, dict[str, Any]] = {
    **SPEECH_SCHEMAS,
    **MESH3D_SCHEMAS,
    **RIGGING_SCHEMAS,
    **SCENE_SCHEMAS,
}

REGISTRIES: dict[str, ProviderRegistry] = {
    "asr": ASR_REGISTRY,
    "tts": TTS_REGISTRY,
    "mesh3d": CORE3D_REGISTRY,
    "rig": RIG_REGISTRY,
    "scene": SCENE_REGISTRY,
}

__all__ = [
    "CONTRACT_VERSION",
    "ContractBase",
    "Status",
    "validate_against_schema",
    "ProviderRegistry",
    "ProviderNotFoundError",
    "REGISTRIES",
    "ALL_SCHEMAS",
    # speech
    "SpeechSegment",
    "SpeechTranscriptionResult",
    "SpeechSynthesisResult",
    "SpeechASRProvider",
    "SpeechTTSProvider",
    "ASR_REGISTRY",
    "TTS_REGISTRY",
    "SPEECH_SCHEMAS",
    # mesh3d
    "DelightMode",
    "CanonicalPose",
    "PBRMapSet",
    "PartManifestEntry",
    "Mesh3DRequest",
    "Mesh3DArtifact",
    "Core3DProvider",
    "CORE3D_REGISTRY",
    "MESH3D_SCHEMAS",
    # rigging
    "SkeletonType",
    "RigJoint",
    "RigAnimationClip",
    "RigRequest",
    "RigArtifact",
    "RigAnimProvider",
    "RIG_REGISTRY",
    "RIGGING_SCHEMAS",
    # scene
    "PlacedSceneObject",
    "RoomSceneRequest",
    "RoomSceneArtifact",
    "SceneComposerProvider",
    "SCENE_REGISTRY",
    "SCENE_SCHEMAS",
]
