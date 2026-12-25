"""Plug-and-play Auto-Rigging & Procedural/Neural Animation contracts for Pocket3D (E22).

Allows swapping prop/humanoid/quadruped auto-riggers (Blender armature riggers, UniRig,
RigNet, Mixamo-compatible humanoid rigs, custom teammate models) without touching the
3D generator, room composer, or Studio UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ._base import CONTRACT_VERSION, ContractBase, Status, status_errors
from .registry import ProviderRegistry

__all__ = [
    "SkeletonType",
    "RigJoint",
    "RigAnimationClip",
    "RigRequest",
    "RigArtifact",
    "RigAnimProvider",
    "RIG_REGISTRY",
    "RIGGING_SCHEMAS",
]

SkeletonType = Literal["auto", "humanoid", "quadruped", "prop", "rigid", "none"]


@dataclass
class RigJoint(ContractBase):
    """Single bone / joint in an exported skeleton."""

    name: str
    parent: str | None = None
    head: list[float] | None = None
    tail: list[float] | None = None
    roll: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if not self.name.strip():
            errs.append("joint name must be non-empty")
        for attr in ("head", "tail"):
            v = getattr(self, attr)
            if v is not None and len(v) != 3:
                errs.append(f"joint '{self.name}'.{attr} must have length 3")
        return errs


@dataclass
class RigAnimationClip(ContractBase):
    """Animation clip baked into a rigged glTF/FBX artifact."""

    name: str
    duration_sec: float
    fps: float = 30.0
    frame_count: int = 0
    loop: bool = True
    source: str = "procedural"
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if not self.name.strip():
            errs.append("animation clip name must be non-empty")
        if self.duration_sec <= 0 or self.fps <= 0:
            errs.append(f"animation '{self.name}' requires duration_sec > 0 and fps > 0")
        if self.frame_count < 0:
            errs.append(f"animation '{self.name}' frame_count must be >= 0")
        return errs


@dataclass
class RigRequest(ContractBase):
    """Input request for any ``RigAnimProvider.rig_and_animate(...)`` call."""

    input_glb: str
    out_dir: str = ""
    item_id: str = "rigged_asset"
    skeleton_type: SkeletonType = "auto"
    animations: list[str] = field(default_factory=lambda: ["idle"])
    export_fbx: bool = True
    ground_feet: bool = True
    provider_id: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("input_glb",)

    def _semantic_errors(self) -> list[str]:
        return [] if self.input_glb.strip() else ["RigRequest requires non-empty 'input_glb'"]


@dataclass
class RigArtifact(ContractBase):
    """Output of any ``RigAnimProvider.rig_and_animate(...)`` call."""

    input_glb: str
    rigged_glb: str | None = None
    rigged_fbx: str | None = None
    skeleton_type: SkeletonType = "prop"
    joints: list[RigJoint] = field(default_factory=list)
    animations: list[RigAnimationClip] = field(default_factory=list)
    provider_id: str = "unknown"
    qa_metrics: dict[str, Any] = field(default_factory=dict)
    preview_render_path: str | None = None
    status: Status = "ok"
    error: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("input_glb", "rigged_glb", "rigged_fbx", "preview_render_path")

    def _semantic_errors(self) -> list[str]:
        errs = status_errors(self, required_when_ok=("input_glb", "provider_id"))
        if self.status == "ok" and not (self.rigged_glb or self.rigged_fbx):
            errs.append("status=ok requires 'rigged_glb' or 'rigged_fbx'")
        if self.status == "ok" and self.skeleton_type != "none" and not self.joints:
            errs.append("status=ok with active skeleton requires at least 1 joint in 'joints'")
        joint_names = {j.name for j in self.joints}
        for i, j in enumerate(self.joints):
            errs.extend(f"joints[{i}]: {e}" for e in j._semantic_errors())
            if j.parent and j.parent not in joint_names:
                errs.append(f"joints[{i}] '{j.name}' references unknown parent '{j.parent}'")
        for i, clip in enumerate(self.animations):
            errs.extend(f"animations[{i}]: {e}" for e in clip._semantic_errors())
        return errs


@runtime_checkable
class RigAnimProvider(Protocol):
    """Hot-swappable auto-rigging & animation provider."""

    provider_id: str
    supported_skeletons: tuple[str, ...]

    def is_available(self) -> bool: ...

    def rig_and_animate(self, request: RigRequest) -> RigArtifact: ...


RIG_REGISTRY = ProviderRegistry("rig", RigAnimProvider)

RIGGING_SCHEMAS: dict[str, dict[str, Any]] = {
    "RigJoint": RigJoint.json_schema(),
    "RigAnimationClip": RigAnimationClip.json_schema(),
    "RigRequest": RigRequest.json_schema(),
    "RigArtifact": RigArtifact.json_schema(),
}
