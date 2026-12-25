"""Plug-and-play Core 3D Generation contracts for Pocket3D (E19 & future v11/v12 backbones).

Decouples downstream rigging, room layout, web UI, and QA from the underlying 3D backbone
(Hunyuan3D-2mini-turbo, TripoSR, Hunyuan3D-2.1, TRELLIS.2, SAM3D, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ._base import CONTRACT_VERSION, ContractBase, Status, status_errors
from .registry import ProviderRegistry

__all__ = [
    "DelightMode",
    "CanonicalPose",
    "PBRMapSet",
    "PartManifestEntry",
    "Mesh3DRequest",
    "Mesh3DArtifact",
    "Core3DProvider",
    "CORE3D_REGISTRY",
    "MESH3D_SCHEMAS",
]

DelightMode = Literal["off", "auto", "neural"]


@dataclass
class CanonicalPose(ContractBase):
    """Canonical glTF 2.0 orientation & grounding metadata for a 3D asset."""

    up_axis: Literal["+Y", "+Z"] = "+Y"
    front_axis: Literal["+Z", "-Z", "+X", "-X", "+Y", "-Y"] = "+Z"
    unit: Literal["meter"] = "meter"
    grounded: bool = True
    bbox_min: list[float] | None = None
    bbox_max: list[float] | None = None
    scale_meters: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        for name in ("bbox_min", "bbox_max", "scale_meters"):
            vec = getattr(self, name)
            if vec is not None and len(vec) != 3:
                errs.append(f"canonical_pose.{name} must have length 3, got {len(vec)}")
        if self.bbox_min and self.bbox_max and len(self.bbox_min) == 3 and len(self.bbox_max) == 3:
            if any(lo > hi for lo, hi in zip(self.bbox_min, self.bbox_max)):
                errs.append("canonical_pose.bbox_min has component > bbox_max")
        return errs


@dataclass
class PBRMapSet(ContractBase):
    """Paths & summary stats for glTF 2.0 PBR texture maps."""

    albedo_path: str | None = None
    normal_path: str | None = None
    metallic_roughness_path: str | None = None
    ao_path: str | None = None
    delight_mode: DelightMode = "off"
    material_classes: list[str] = field(default_factory=list)
    mean_metallic: float | None = None
    mean_roughness: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("albedo_path", "normal_path", "metallic_roughness_path", "ao_path")

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        for name in ("mean_metallic", "mean_roughness"):
            v = getattr(self, name)
            if v is not None and not (0.0 <= v <= 1.0):
                errs.append(f"pbr_maps.{name}={v} outside [0, 1]")
        return errs


@dataclass
class PartManifestEntry(ContractBase):
    """Per-part geometry & material metadata (SAM2 / part-aware PBR / rigging handoff)."""

    part_id: str
    label: str
    material_class: str = "satin_pbr"
    face_count: int = 0
    vertex_count: int = 0
    bbox_min: list[float] | None = None
    bbox_max: list[float] | None = None
    mean_metallic: float | None = None
    mean_roughness: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if self.face_count < 0 or self.vertex_count < 0:
            errs.append(f"part '{self.part_id}' has negative face/vertex count")
        return errs


@dataclass
class Mesh3DRequest(ContractBase):
    """Input request for any ``Core3DProvider.generate(...)`` call."""

    prompt: str
    item_id: str = "asset_001"
    out_dir: str = ""
    engine: str = "aligned_uv_auto"
    input_image_path: str | None = None
    img_size: int = 640
    steps: int = 8
    seed: int = 42
    multiview_paint: bool = True
    delight_mode: DelightMode = "auto"
    enable_pbr_maps: bool = True
    asset_type: str = "auto"
    rest_pose: str = "auto"
    backbone_id: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = ("input_image_path",)

    def _semantic_errors(self) -> list[str]:
        errs: list[str] = []
        if not self.prompt.strip() and not self.input_image_path:
            errs.append("Mesh3DRequest requires a non-empty 'prompt' or 'input_image_path'")
        if self.img_size <= 0 or self.steps <= 0:
            errs.append("img_size and steps must be > 0")
        return errs


@dataclass
class Mesh3DArtifact(ContractBase):
    """Standardized 3D asset output consumed by rigging, room composer, studio UI, and QA."""

    item_id: str
    backbone_id: str
    glb_path: str | None = None
    fbx_path: str | None = None
    obj_path: str | None = None
    ref_image_path: str | None = None
    render_sheet_path: str | None = None
    parts_manifest: list[PartManifestEntry] = field(default_factory=list)
    parts_manifest_path: str | None = None
    pbr_maps: PBRMapSet = field(default_factory=PBRMapSet)
    canonical_pose: CanonicalPose = field(default_factory=CanonicalPose)
    metrics: dict[str, Any] = field(default_factory=dict)
    prompt: str = ""
    engine: str = "aligned_uv_auto"
    status: Status = "ok"
    error: str | None = None
    contract_version: str = CONTRACT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    PATH_FIELDS = (
        "glb_path",
        "fbx_path",
        "obj_path",
        "ref_image_path",
        "render_sheet_path",
        "parts_manifest_path",
    )

    def _semantic_errors(self) -> list[str]:
        errs = status_errors(self, required_when_ok=("item_id", "backbone_id"))
        if self.status == "ok" and not (self.glb_path or self.fbx_path or self.obj_path):
            errs.append("status=ok requires at least one mesh path (glb_path, fbx_path, or obj_path)")
        errs.extend(self.canonical_pose._semantic_errors())
        errs.extend(self.pbr_maps._semantic_errors())
        for i, part in enumerate(self.parts_manifest):
            errs.extend(f"parts_manifest[{i}]: {e}" for e in part._semantic_errors())
        return errs


@runtime_checkable
class Core3DProvider(Protocol):
    """Hot-swappable 3D asset generation backbone."""

    provider_id: str
    backbone_id: str

    def is_available(self) -> bool: ...

    def generate(self, request: Mesh3DRequest) -> Mesh3DArtifact: ...


CORE3D_REGISTRY = ProviderRegistry("mesh3d", Core3DProvider)

MESH3D_SCHEMAS: dict[str, dict[str, Any]] = {
    "CanonicalPose": CanonicalPose.json_schema(),
    "PBRMapSet": PBRMapSet.json_schema(),
    "PartManifestEntry": PartManifestEntry.json_schema(),
    "Mesh3DRequest": Mesh3DRequest.json_schema(),
    "Mesh3DArtifact": Mesh3DArtifact.json_schema(),
}
