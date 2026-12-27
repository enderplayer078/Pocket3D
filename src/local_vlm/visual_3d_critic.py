"""E36: Offline Local Multimodal 3D Visual Critic (`WePM-4B-3D-Critic` on Apple Silicon MLX).

Zero eager MLX/torch imports at module load. Evaluates any Blender Cycles AgX render image offline
on MacBook Air M4 16 GB (~3.8 GiB RAM, $0 cloud cost, immune to NVIDIA NIM HTTP 503 F26 outage!)
and returns structured quality scores, defect taxonomy, and automated closed-loop repair action.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
DEFAULT_CRITIC_MLX_DIR = ROOT / "models" / "WePM-4B-3D-Critic-MLX"
DEFAULT_BASE_MLX_DIR = ROOT / "models" / "WePocketModel1.0-4B-MLX"

VALID_DEFECT_CLASSES = (
    "clean_pbr_hero",
    "flat_raw_uv",
    "untextured_clay",
    "mesh_tears_artifacts",
    "part_collapse",
    "severe_blob_fail",
)
VALID_REPAIR_ACTIONS = (
    "accept",
    "enable_pbr_maps",
    "apply_uv_and_pbr",
    "retopo_cycles_bake",
    "fallback_sam2_lifting",
    "switch_diffusion_backbone",
)

CRITIC_PROMPT = (
    "Inspect this 3D asset render carefully. Evaluate its geometry, PBR material realism, "
    "and surface cleanliness, identify any defect class, and recommend the next Pocket3D pipeline action. "
    "Return ONLY valid JSON with keys: overall_score (1.0-10.0), geometry_score (1.0-10.0), "
    "pbr_score (1.0-10.0), cleanliness_score (1.0-10.0), defect_class "
    "(one of: clean_pbr_hero, flat_raw_uv, untextured_clay, mesh_tears_artifacts, part_collapse, severe_blob_fail), "
    "repair_action (one of: accept, enable_pbr_maps, apply_uv_and_pbr, retopo_cycles_bake, fallback_sam2_lifting, switch_diffusion_backbone), "
    "and verdict (one concise sentence)."
)


def is_critic_model_available(model_dir: Path | str = DEFAULT_CRITIC_MLX_DIR) -> bool:
    p = Path(model_dir)
    return p.is_dir() and (p / "config.json").is_file() and any(p.glob("model-*.safetensors"))


def parse_critic_json(raw_text: str) -> dict[str, Any]:
    """Robustly extract structured critic JSON from model text (handles fences & trailing tokens)."""
    txt = str(raw_text or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    m_fence = re.search(r"```(?:json)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        txt = m_fence.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        cand = txt[start : end + 1]
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def validate_critic_payload(parsed: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Validate and normalize parsed critic JSON into strict closed-loop schema."""
    if not isinstance(parsed, dict) or not parsed:
        return False, {}
    try:
        ov = float(parsed["overall_score"])
        gm = float(parsed.get("geometry_score", ov))
        pb = float(parsed.get("pbr_score", ov))
        cl = float(parsed.get("cleanliness_score", ov))
    except Exception:
        return False, {}
    dc = str(parsed.get("defect_class", "")).strip()
    ra = str(parsed.get("repair_action", "")).strip()
    if dc not in VALID_DEFECT_CLASSES or ra not in VALID_REPAIR_ACTIONS:
        return False, {}
    norm = {
        "overall_score": round(max(1.0, min(10.0, ov)), 2),
        "geometry_score": round(max(1.0, min(10.0, gm)), 2),
        "pbr_score": round(max(1.0, min(10.0, pb)), 2),
        "cleanliness_score": round(max(1.0, min(10.0, cl)), 2),
        "defect_class": dc,
        "repair_action": ra,
        "verdict": str(parsed.get("verdict", "")).strip()[:240],
    }
    return True, norm


def recommend_closed_loop_patch(critic_out: dict[str, Any]) -> dict[str, Any]:
    """Translate critic JSON into concrete Pocket3D pipeline auto-repair kwargs."""
    action = str(critic_out.get("repair_action", "accept"))
    mapping: dict[str, dict[str, Any]] = {
        "accept": {"needs_repair": False, "pipeline_patch": {}, "note": "Asset meets hero quality bar."},
        "enable_pbr_maps": {
            "needs_repair": True,
            "pipeline_patch": {"enable_pbr_maps": True, "delight_mode": "auto"},
            "note": "Activate E17/E19 calibrated glTF 2.0 metallic/roughness & normal maps.",
        },
        "apply_uv_and_pbr": {
            "needs_repair": True,
            "pipeline_patch": {"uv_texture_size": 2048, "enable_pbr_maps": True, "sam2_mode": "auto"},
            "note": "Run silhouette-aligned 2048px UV projection + SAM 2.1 multi-mesh PBR upgrade.",
        },
        "retopo_cycles_bake": {
            "needs_repair": True,
            "pipeline_patch": {"retopo_mode": "cycles_high_to_low_6k", "smooth_shell_ao_guard": True},
            "note": "Repair surface tears/speckles via E24 MikkTSpace Cycles High-to-Low bake or smooth-shell guard.",
        },
        "fallback_sam2_lifting": {
            "needs_repair": True,
            "pipeline_patch": {"mesh_backbone": "aligned_uv_auto", "sam2_mode": "force"},
            "note": "Replace collapsed native parts (F22) with watertight backbone + E16 SAM 2.1 semantic lifting.",
        },
        "switch_diffusion_backbone": {
            "needs_repair": True,
            "pipeline_patch": {"route": "hybrid_diffusion_3d", "best_of_n_2d": 3},
            "note": "Escalate from blind code-to-voxel failure (F13) to Best-of-3 Z-Image + Hybrid Diffusion 3D.",
        },
    }
    return mapping.get(action, mapping["accept"])


class LocalVisual3DCritic:
    """Offline Apple Silicon MLX wrapper for `WePM-4B-3D-Critic`."""

    def __init__(self, model_dir: Path | str = DEFAULT_CRITIC_MLX_DIR, quantize_bits: int = 4) -> None:
        self.model_dir = Path(model_dir)
        self.quantize_bits = int(quantize_bits)
        self._vlm: Any = None

    def load(self) -> None:
        if self._vlm is not None:
            return
        src_dir = str(Path(__file__).resolve().parent.parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from local_vlm.wepm_client import PocketVLM

        self._vlm = PocketVLM(self.model_dir, quantize_bits=self.quantize_bits)

    def critique_image(self, image_path: Path | str, max_new_tokens: int = 180, max_side_px: int = 336) -> dict[str, Any]:
        import tempfile
        from PIL import Image

        self.load()
        src_p = Path(image_path)
        tmp_path: Path | None = None
        use_path = src_p
        if max_side_px and max_side_px > 0:
            im = Image.open(src_p).convert("RGB")
            if max(im.size) > max_side_px:
                im.thumbnail((max_side_px, max_side_px), Image.Resampling.LANCZOS)
                tf = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                tmp_path = Path(tf.name)
                tf.close()
                im.save(tmp_path, format="JPEG", quality=92)
                use_path = tmp_path
        t0 = time.monotonic()
        try:
            out = self._vlm.generate(CRITIC_PROMPT, images=[use_path], max_new_tokens=max_new_tokens, temperature=0.0)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        raw = str(out.get("text", ""))
        parsed = parse_critic_json(raw)
        valid, norm = validate_critic_payload(parsed)
        patch = recommend_closed_loop_patch(norm) if valid else {"needs_repair": False, "pipeline_patch": {}, "note": "Unparsed"}
        return {
            "ok": valid,
            "model_dir": str(self.model_dir),
            "latency_ms": latency_ms,
            "peak_memory_gib": self._vlm.peak_memory_gib(),
            "raw_text": raw,
            "parsed": norm if valid else parsed,
            "closed_loop_repair": patch,
        }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pocket3D v13.5 Offline Local WePM-4B-3D-Critic CLI")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_CRITIC_MLX_DIR)
    ap.add_argument("--max-tokens", type=int, default=180)
    args = ap.parse_args()
    critic = LocalVisual3DCritic(model_dir=args.model_dir, quantize_bits=4)
    print(json.dumps(critic.critique_image(args.image, max_new_tokens=args.max_tokens), ensure_ascii=False))
