"""Plug-and-play 3D Room / Scene Composition contracts for Pocket3D (E20).

Standardizes requests & verified scene artifacts across room-composer implementations
(themed shell composer, Objaverse retriever + tabletop solver, future open-world layouts).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ._base import CONTRACT_VERSION, ContractBase, Status, status_errors
from .registry import ProviderRegistry

__all__ = [
    "PlacedSceneObject",
    "RoomSceneRequest",
    "RoomSceneArtifact",
    "SceneComposerProvider",
    "SCENE_REGISTRY",
    "SCENE_SCHEMAS",
]


@dataclass
class PlacedSceneObject(ContractBase):
    """Single object placed in a 3D room scene with spatial/orientation audit fields."""

    object_id: str
    name: str
    category: str = "prop"
    source_glb: str | None = None
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    support_surface: str = "floor"
    front_yaw_deg: float = 0.0
    collision_free: bool = True
    orientation_verified: bool = True
    source_provider: str = "parametric"
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("source_glb",)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        for attr in ("position", "rotation_deg", "scale"):
            v = getattr(self, attr)
            if len(v) != 3:
                errs.append(f"object '{self.object_id}'.{attr} must have length 3, got {len(v)}")
        if len(self.scale) == 3 and any(s <= 0 for s in self.scale):
            errs.append(f"object '{self.object_id}'.scale components must be > 0")
        return errs


@dataclass
class RoomSceneRequest(ContractBase):
    """Input request for any ``SceneComposerProvider.compose(...)`` call."""

    prompt: str
    scene_id: str = "room_001"
    out_dir: str = ""
    theme: str = "auto"
    room_size_m: list[float] = field(default_factory=lambda: [4.5, 4.0, 2.8])
    objects: list[str] = field(default_factory=list)
    render_engine: Literal["CYCLES", "EEVEE"] = "CYCLES"
    samples: int = 48
    seed: int = 42
    provider_id: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if not self.prompt.strip():
            errs.append("RoomSceneRequest requires a non-empty 'prompt'")
        if len(self.room_size_m) != 3 or any(d <= 0 for d in self.room_size_m):
            errs.append("room_size_m must be 3 positive dimensions [W, D, H]")
        if self.samples <= 0:
            errs.append("samples must be > 0")
        return errs


@dataclass
class RoomSceneArtifact(ContractBase):
    """Output of any ``SceneComposerProvider.compose(...)`` call."""

    scene_glb: str | None = None
    render_png: str | None = None
    objects_placed: list[PlacedSceneObject] = field(default_factory=list)
    collision_free: bool = False
    orientation_verified: bool = False
    theme: str = "auto"
    room_size_m: list[float] = field(default_factory=lambda: [4.5, 4.0, 2.8])
    provider_id: str = "unknown"
    qa_metrics: dict[str, Any] = field(default_factory=dict)
    status: Status = "ok"
    error: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("scene_glb", "render_png")

    def _semantic_errors(self) -> list[str]:
        errs = status_errors(self, required_when_ok=("scene_glb", "provider_id"))
        if len(self.room_size_m) != 3 or any(d <= 0 for d in self.room_size_m):
            errs.append("room_size_m must be 3 positive dimensions [W, D, H]")
        for i, obj in enumerate(self.objects_placed):
            errs.extend(f"objects_placed[{i}]: {e}" for e in obj._semantic_errors())
        if self.collision_free and any(not o.collision_free for o in self.objects_placed):
            errs.append("scene claims collision_free=True but at least one placed object is False")
        if self.orientation_verified and any(not o.orientation_verified for o in self.objects_placed):
            errs.append("scene claims orientation_verified=True but at least one placed object is False")
        return errs


@runtime_checkable
class SceneComposerProvider(Protocol):
    """Hot-swappable 3D room / scene composer provider."""

    provider_id: str

    def is_available(self) -> bool: ...

    def compose(self, request: RoomSceneRequest) -> RoomSceneArtifact: ...


SCENE_REGISTRY = ProviderRegistry("scene", SceneComposerProvider)

SCENE_SCHEMAS: dict[str, dict[str, Any]] = {
    "PlacedSceneObject": PlacedSceneObject.json_schema(),
    "RoomSceneRequest": RoomSceneRequest.json_schema(),
    "RoomSceneArtifact": RoomSceneArtifact.json_schema(),
}
