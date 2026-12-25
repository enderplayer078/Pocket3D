"""E19: Intrinsic Delighting & Learned Neural PBR Material Fusion (MacBook Air M4 16 GB).

Solves baked-in 2D studio specular highlights & cast shadows on UV-baked 3D meshes by combining:
  1. **Marigold-IID-Appearance** (`prs-eth/marigold-iid-appearance-v1-1`, fp16 safetensors on MPS,
     native `diffusers.MarigoldIntrinsicsPipeline`) predicting per-pixel Albedo, Roughness, and
     Metallicity in a single pass under <6 GiB unified RAM.
  2. **Chroma-Anchored Specular Delighting + High-Frequency Detail Preservation**: eliminates
     InteriorVerse white-balance/black-level drift (keeping jet-black umbrellas/keyboards deep
     black and mint/emerald tones hue-faithful) while preserving crisp 2048px micro-detail.
  3. **Physics-Constrained Intrinsic PBR Fusion (`fuse_intrinsic_pbr_maps`)**: fuses learned
     per-pixel Roughness & Metallicity with E16 SAM 2.1 semantic part priors & E17 high-pass
     tangent-space Normal + Micro-AO maps (preventing dielectric foil-glare regressions).
  4. **Multi-View Coherent Mesh-Space Projection (`delight_glb_multiview_pbr`)**: renders clean
     unlit orthographic views of any existing multi-mesh `.glb`, runs neural IID in-distribution
     on coherent 2D views (NEVER raw fragmented UV charts!), and back-projects onto exact UVs.
  5. **Zero-Dep Analytical Fallback (`delight_albedo_analytical`)**: fast CPU specular-hotspot
     attenuation when `delight_mode="auto"` runs offline without neural weights/MPS.
"""
from __future__ import annotations

import gc
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from .pbr_materials import (  # noqa: E402
        _ELECTRONICS_RE,
        _METAL_PROMPT_RE,
        classify_part_pbr_profile,
        synthesize_pbr_maps,
    )
except ImportError:
    from pbr_materials import (  # noqa: E402
        _ELECTRONICS_RE,
        _METAL_PROMPT_RE,
        classify_part_pbr_profile,
        synthesize_pbr_maps,
    )

DelightMode = Literal["off", "auto", "neural"]

DEFAULT_MARIGOLD_IID_DIR = ROOT / "models" / "marigold-iid-appearance-v1-1"
DEFAULT_MARIGOLD_REPO_ID = "prs-eth/marigold-iid-appearance-v1-1"

# Strict dielectric semantic classes where metallic noise MUST stay near zero (E17 keycap/seat lesson)
_STRICT_DIELECTRIC_CLASSES = frozenset({
    "matte_fabric_rubber",
    "matte_dark_rubber_fabric",
    "matte_organic",
    "satin_pbt_abs",
    "satin_leather_wood",
    "satin_black_polymer",
    "satin_polymer",
})
_STRONG_METAL_CLASSES = frozenset({
    "bare_metal",
    "chrome_metal",
    "gold_brass_metal",
})


def _peak_rss_gib() -> float:
    """Process peak CPU RSS + active MPS Metal driver memory in GiB (honest M4 unified RAM)."""
    r = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    cpu_gib = r / (1024.0 ** 3) if sys.platform == "darwin" else r / (1024.0 ** 2)
    mps_gib = 0.0
    try:
        import torch

        if torch.backends.mps.is_available():
            mps_gib = float(torch.mps.driver_allocated_memory()) / (1024.0 ** 3)
    except Exception:
        pass
    return round(cpu_gib + mps_gib, 3)


def neural_delight_available(model_dir: Path | str | None = None) -> bool:
    """Return True if local Marigold-IID fp16 weights + diffusers + MPS/CUDA are available."""
    mdir = Path(model_dir) if model_dir else DEFAULT_MARIGOLD_IID_DIR
    if not (mdir / "model_index.json").is_file():
        return False
    if not (mdir / "unet" / "diffusion_pytorch_model.fp16.safetensors").is_file():
        return False
    try:
        import diffusers  # noqa: F401
        import torch

        return bool(
            hasattr(diffusers, "MarigoldIntrinsicsPipeline")
            and (torch.backends.mps.is_available() or torch.cuda.is_available())
        )
    except Exception:
        return False


@dataclass
class IntrinsicPrediction:
    """Per-pixel intrinsic maps in [0..1] float32 (sRGB albedo, linear roughness & metallicity)."""

    albedo: np.ndarray  # [H, W, 3] float32 sRGB in [0, 1]
    roughness: np.ndarray | None  # [H, W] float32 in [0, 1]
    metallicity: np.ndarray | None  # [H, W] float32 in [0, 1]
    infer_seconds: float
    peak_memory_gib: float
    device: str
    model_id: str


class MarigoldIntrinsicDecomposer:
    """Lazy-loaded Marigold-IID-Appearance wrapper tuned for Apple Silicon M4 16 GB (<6 GiB RAM)."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MARIGOLD_IID_DIR,
        *,
        device: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._requested_device = device
        self._pipe: Any = None
        self.device: str = "cpu"
        self.load_seconds: float = 0.0

    def load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import MarigoldIntrinsicsPipeline

        if self._requested_device:
            dev = self._requested_device
        elif torch.backends.mps.is_available():
            dev = "mps"
        elif torch.cuda.is_available():
            dev = "cuda"
        else:
            dev = "cpu"
        self.device = dev
        dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32

        t0 = time.monotonic()
        src = str(self.model_dir) if (self.model_dir / "model_index.json").is_file() else DEFAULT_MARIGOLD_REPO_ID
        pipe = MarigoldIntrinsicsPipeline.from_pretrained(
            src,
            variant="fp16",
            dtype=dtype,
            use_safetensors=True,
            local_files_only=(self.model_dir / "model_index.json").is_file(),
        )
        pipe = pipe.to(dev)
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self.load_seconds = round(time.monotonic() - t0, 2)

    def unload(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            gc.collect()
            try:
                import torch

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass

    def predict(
        self,
        image: Image.Image | np.ndarray,
        *,
        fg_mask: np.ndarray | None = None,
        processing_resolution: int = 512,
        num_inference_steps: int = 4,
        ensemble_size: int = 1,
        seed: int = 42,
        neutral_bg_gray: int = 128,
    ) -> IntrinsicPrediction:
        """Predict coherent 2D (albedo, roughness, metallicity) from a studio render or photo."""
        import torch

        self.load()
        assert self._pipe is not None

        if isinstance(image, Image.Image):
            rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        else:
            rgb_u8 = np.asarray(image, dtype=np.uint8)[:, :, :3]

        # Composite onto neutral mid-gray so pure #FFFFFF studio backdrops don't bias indoor exposure!
        feed_u8 = rgb_u8.copy()
        if fg_mask is not None:
            m = np.asarray(fg_mask, dtype=bool)
            if m.shape[:2] == feed_u8.shape[:2]:
                feed_u8[~m] = neutral_bg_gray
        feed_pil = Image.fromarray(feed_u8, mode="RGB")

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        t0 = time.monotonic()
        with torch.no_grad():
            out = self._pipe(
                feed_pil,
                num_inference_steps=int(num_inference_steps),
                ensemble_size=int(ensemble_size),
                processing_resolution=int(processing_resolution),
                match_input_resolution=True,
                generator=gen,
                output_type="np",
            )
        if self.device == "mps":
            torch.mps.synchronize()
        infer_s = round(time.monotonic() - t0, 3)

        pred = np.asarray(out.prediction, dtype=np.float32)  # [T, H, W, 3] in [0, 1]
        props = getattr(self._pipe, "target_properties", {}) or {}
        t_names = list(props.get("target_names", ["albedo", "material"]))

        albedo = np.clip(pred[0], 0.0, 1.0)
        roughness: np.ndarray | None = None
        metallicity: np.ndarray | None = None

        for idx, name in enumerate(t_names):
            if idx >= pred.shape[0]:
                break
            arr = np.clip(pred[idx], 0.0, 1.0)
            p_info = props.get(name, {}) or {}
            space = p_info.get("prediction_space", "srgb")
            if name == "albedo":
                if space == "linear":
                    albedo = np.power(np.clip(arr, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
                else:
                    albedo = arr.astype(np.float32)
            elif space == "stack":
                sub_names = p_info.get("sub_target_names", ["roughness", "metallicity", None])
                for ci, sname in enumerate(sub_names):
                    if sname == "roughness":
                        roughness = np.clip(arr[:, :, ci], 0.0, 1.0).astype(np.float32)
                    elif sname == "metallicity":
                        metallicity = np.clip(arr[:, :, ci], 0.0, 1.0).astype(np.float32)

        return IntrinsicPrediction(
            albedo=albedo,
            roughness=roughness,
            metallicity=metallicity,
            infer_seconds=infer_s,
            peak_memory_gib=_peak_rss_gib(),
            device=self.device,
            model_id="marigold-iid-appearance-v1-1",
        )


# ---------------------------------------------------------------------------
# Color-Science Guardrails: Analytical Fallback & Chroma-Anchored Neural Blend
# ---------------------------------------------------------------------------
def _srgb_u8_to_lab_f(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB -> true CIE L* [0..100], a* [-128..127], b* [-128..127]."""
    lab_cv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = np.empty_like(lab_cv)
    lab[:, :, 0] = lab_cv[:, :, 0] * (100.0 / 255.0)
    lab[:, :, 1] = lab_cv[:, :, 1] - 128.0
    lab[:, :, 2] = lab_cv[:, :, 2] - 128.0
    return lab


def _lab_f_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    lab_cv = np.empty_like(lab, dtype=np.float32)
    lab_cv[:, :, 0] = np.clip(lab[:, :, 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[:, :, 1] = np.clip(lab[:, :, 1] + 128.0, 0.0, 255.0)
    lab_cv[:, :, 2] = np.clip(lab[:, :, 2] + 128.0, 0.0, 255.0)
    return cv2.cvtColor(np.clip(np.rint(lab_cv), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def delight_albedo_analytical(
    rgb_u8: np.ndarray,
    fg_mask: np.ndarray | None = None,
    *,
    strength: float = 0.65,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fast CPU-only analytical specular-hotspot & studio-shading delighter (zero weights).

    Suppresses baked-in glossy specular streaks (locally elevated L* coupled with desaturated
    chroma relative to the local material neighborhood) while preserving jet blacks, saturated
    pigments, and crisp 1-4px micro-details.
    """
    arr = np.asarray(rgb_u8, dtype=np.uint8)[:, :, :3]
    mask = np.ones(arr.shape[:2], dtype=bool) if fg_mask is None else np.asarray(fg_mask, dtype=bool)
    if int(mask.sum()) < 32:
        return arr.copy(), {"method": "analytical_noop", "specular_px_frac": 0.0}

    lab = _srgb_u8_to_lab_f(arr)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    C = np.hypot(A, B)

    # Local material reference via large-radius Gaussian (computed safely inside foreground)
    m_f = mask.astype(np.float32)
    sigma = max(12.0, min(arr.shape[:2]) * 0.045)
    denom = np.maximum(cv2.GaussianBlur(m_f, (0, 0), sigmaX=sigma), 1e-4)
    L_loc = cv2.GaussianBlur(L * m_f, (0, 0), sigmaX=sigma) / denom
    C_loc = cv2.GaussianBlur(C * m_f, (0, 0), sigmaX=sigma) / denom
    A_loc = cv2.GaussianBlur(A * m_f, (0, 0), sigmaX=sigma) / denom
    B_loc = cv2.GaussianBlur(B * m_f, (0, 0), sigmaX=sigma) / denom

    # Specular core signature: brighter than local neighborhood AND less chromatic than surrounding pigment
    bright_excess = np.clip((L - L_loc - 6.0) / 24.0, 0.0, 1.0)
    desat_drop = np.clip((C_loc - C - 2.0) / np.maximum(C_loc * 0.65, 8.0), 0.0, 1.0)
    # Also catch glossy glare on dark neutral objects (black rubber/leather/canopy with L_loc < 32 & L > L_loc+12)
    dark_sheen = ((L_loc < 34.0) & (C_loc < 10.0)).astype(np.float32) * np.clip((L - L_loc - 10.0) / 22.0, 0.0, 1.0)
    spec_w = np.clip(np.maximum(bright_excess * (0.35 + 0.65 * desat_drop), dark_sheen * 0.75), 0.0, 1.0) * m_f
    spec_w = cv2.GaussianBlur(spec_w, (0, 0), sigmaX=1.5) * m_f

    s = float(np.clip(strength, 0.0, 1.0))
    # Pull specular L* down toward local diffuse L*, and restore washed-out chroma from surrounding pigment
    L_out = L - spec_w * s * np.clip(L - (L_loc + 2.5), 0.0, 32.0)
    # Gently compress extreme dark cast shadows only when surrounding material is mid/bright (never lift true jet black!)
    shadow_w = np.clip((L_loc - L - 14.0) / 28.0, 0.0, 1.0) * np.clip((L_loc - 26.0) / 20.0, 0.0, 1.0) * m_f
    L_out = L_out + shadow_w * (s * 0.35) * np.clip(L_loc - L, 0.0, 18.0)

    chroma_rec = spec_w * (s * 0.75) * np.clip((C_loc - 6.0) / 14.0, 0.0, 1.0)
    A_out = A * (1.0 - chroma_rec) + A_loc * chroma_rec
    B_out = B * (1.0 - chroma_rec) + B_loc * chroma_rec

    out_lab = np.stack([np.clip(L_out, 0.0, 100.0), A_out, B_out], axis=-1)
    out_u8 = _lab_f_to_srgb_u8(out_lab)
    out_u8[~mask] = arr[~mask]

    return out_u8, {
        "method": "analytical_specular_delight",
        "specular_px_frac": round(float((spec_w[mask] > 0.25).mean()), 4),
        "mean_luma_delta": round(float((L_out[mask] - L[mask]).mean()), 2),
    }


def anchor_neural_albedo(
    raw_rgb_u8: np.ndarray,
    neural_albedo_f: np.ndarray,
    fg_mask: np.ndarray | None = None,
    *,
    blend_strength: float = 0.82,
    luma_anchor: float = 0.78,
    chroma_anchor: float = 0.88,
    preserve_hf_sigma: float = 1.6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Anchor Marigold-IID albedo to the true studio object's CIELAB gamut & high-frequency sharpness.

    Why this is essential:
      - `Marigold-IID-Appearance` is trained on indoor rooms (InteriorVerse), so its raw albedo
        lifts jet-black objects (`L*=11 -> 30`) and shifts white-balance on studio renders.
      - Anchoring foreground median `(L*, a*, b*)` eliminates global tone/hue drift while letting
        Marigold's **spatial de-lighting** remove directional specular glints & baked shadows.
      - Transferring the 1-4px high-frequency luminance/chroma band preserves 2048px sharpness!
    """
    raw_u8 = np.asarray(raw_rgb_u8, dtype=np.uint8)[:, :, :3]
    neu_u8 = np.clip(np.rint(np.clip(neural_albedo_f, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    if neu_u8.shape[:2] != raw_u8.shape[:2]:
        neu_u8 = cv2.resize(neu_u8, (raw_u8.shape[1], raw_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

    mask = np.ones(raw_u8.shape[:2], dtype=bool) if fg_mask is None else np.asarray(fg_mask, dtype=bool)
    if int(mask.sum()) < 32:
        return raw_u8.copy(), {"method": "neural_noop"}

    raw_lab = _srgb_u8_to_lab_f(raw_u8)
    neu_lab = _srgb_u8_to_lab_f(neu_u8)

    raw_med = np.median(raw_lab[mask], axis=0)
    neu_med = np.median(neu_lab[mask], axis=0)
    raw_c = np.hypot(raw_lab[:, :, 1], raw_lab[:, :, 2])
    neu_c = np.hypot(neu_lab[:, :, 1], neu_lab[:, :, 2])

    # 1. Anchor global median white-balance & dark-material black level
    #    (extra tight L-anchor for genuinely dark monochrome objects like black umbrella/keyboard!)
    dark_obj_boost = float(np.clip((28.0 - raw_med[0]) / 16.0, 0.0, 1.0))
    eff_l_anchor = float(np.clip(luma_anchor + 0.22 * dark_obj_boost, 0.0, 0.96))

    aligned = neu_lab.copy()
    aligned[:, :, 0] = np.clip(neu_lab[:, :, 0] + (raw_med[0] - neu_med[0]) * eff_l_anchor, 0.0, 100.0)
    aligned[:, :, 1] = neu_lab[:, :, 1] + (raw_med[1] - neu_med[1]) * chroma_anchor
    aligned[:, :, 2] = neu_lab[:, :, 2] + (raw_med[2] - neu_med[2]) * chroma_anchor

    # Preserve vibrant saturation scale if InteriorVerse washed out saturated paint (e.g. Vespa mint / PCB green)
    raw_c_p75 = float(np.percentile(raw_c[mask], 75))
    neu_c_p75 = float(np.percentile(np.hypot(aligned[:, :, 1][mask], aligned[:, :, 2][mask]), 75))
    if raw_c_p75 > 12.0 and neu_c_p75 > 2.0:
        c_gain = float(np.clip(raw_c_p75 / neu_c_p75, 0.85, 1.45))
        c_gain = 1.0 + (c_gain - 1.0) * 0.65
        aligned[:, :, 1] *= c_gain
        aligned[:, :, 2] *= c_gain

    # 2. Specular-boosted blend weight: trust neural delighted albedo MORE strongly on baked specular highlights!
    m_f = mask.astype(np.float32)
    sigma_loc = max(10.0, min(raw_u8.shape[:2]) * 0.04)
    denom = np.maximum(cv2.GaussianBlur(m_f, (0, 0), sigmaX=sigma_loc), 1e-4)
    L_loc = cv2.GaussianBlur(raw_lab[:, :, 0] * m_f, (0, 0), sigmaX=sigma_loc) / denom
    C_loc = cv2.GaussianBlur(raw_c * m_f, (0, 0), sigmaX=sigma_loc) / denom
    spec_spot = np.clip((raw_lab[:, :, 0] - L_loc - 5.0) / 18.0, 0.0, 1.0) * (
        0.45 + 0.55 * np.clip((C_loc - raw_c) / np.maximum(C_loc, 8.0), 0.0, 1.0)
    )
    w_neu = np.clip(blend_strength + (1.0 - blend_strength) * 0.85 * spec_spot, 0.0, 0.96) * m_f

    # 3. High-frequency detail preservation (keeps razor-sharp PCB silkscreen, traces, keycap bevels!)
    if preserve_hf_sigma > 0.2:
        raw_L_low = cv2.GaussianBlur(raw_lab[:, :, 0], (0, 0), sigmaX=preserve_hf_sigma)
        raw_hf = np.clip(raw_lab[:, :, 0] - raw_L_low, -14.0, 14.0)
        # Attenuate HF transfer inside blown-out specular highlight cores so sharp glare rims vanish
        hf_gate = (1.0 - 0.70 * spec_spot) * m_f
    else:
        raw_hf = 0.0
        hf_gate = 0.0

    blended = np.empty_like(raw_lab)
    blended[:, :, 0] = np.clip(
        (1.0 - w_neu) * raw_lab[:, :, 0] + w_neu * aligned[:, :, 0] + raw_hf * hf_gate * 0.55,
        0.0,
        100.0,
    )
    # Keep chroma tightly clean without losing delighted specular color recovery
    w_ab = np.clip(w_neu * 0.78, 0.0, 0.90)
    blended[:, :, 1] = (1.0 - w_ab) * raw_lab[:, :, 1] + w_ab * aligned[:, :, 1]
    blended[:, :, 2] = (1.0 - w_ab) * raw_lab[:, :, 2] + w_ab * aligned[:, :, 2]

    out_u8 = _lab_f_to_srgb_u8(blended)
    out_u8[~mask] = raw_u8[~mask]

    # Quantitative delighting metrics (specular std reduction + color fidelity ΔE)
    raw_l_std = float(raw_lab[:, :, 0][mask].std())
    out_l_std = float(blended[:, :, 0][mask].std())
    delta_e_med = float(np.linalg.norm(np.median(blended[mask], axis=0) - raw_med))
    meta = {
        "method": "marigold_iid_anchored",
        "raw_L_std": round(raw_l_std, 2),
        "delighted_L_std": round(out_l_std, 2),
        "L_std_reduction_pct": round(100.0 * (raw_l_std - out_l_std) / max(raw_l_std, 1e-4), 1),
        "median_delta_e": round(delta_e_med, 2),
        "raw_median_L": round(float(raw_med[0]), 2),
        "out_median_L": round(float(np.median(blended[:, :, 0][mask])), 2),
    }
    return out_u8, meta


def delight_image_2d(
    image: Image.Image | np.ndarray,
    *,
    mode: DelightMode = "auto",
    fg_mask: np.ndarray | None = None,
    processing_resolution: int = 512,
    num_inference_steps: int = 4,
    decomposer: MarigoldIntrinsicDecomposer | None = None,
) -> tuple[np.ndarray, IntrinsicPrediction | None, dict[str, Any]]:
    """Delight a 2D studio image before UV baking (used by `silhouette_texture.py`)."""
    rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8) if isinstance(image, Image.Image) else np.asarray(image, dtype=np.uint8)[:, :, :3]
    if mode == "off":
        return rgb_u8, None, {"delight_mode": "off", "used_neural": False}

    use_neural = mode == "neural" or (mode == "auto" and (decomposer is not None or neural_delight_available()))
    if use_neural:
        try:
            dec = decomposer or MarigoldIntrinsicDecomposer()
            pred = dec.predict(
                rgb_u8,
                fg_mask=fg_mask,
                processing_resolution=processing_resolution,
                num_inference_steps=num_inference_steps,
            )
            delighted, a_meta = anchor_neural_albedo(rgb_u8, pred.albedo, fg_mask=fg_mask)
            if decomposer is None:
                dec.unload()
            return delighted, pred, {
                "delight_mode": mode,
                "used_neural": True,
                "model_id": pred.model_id,
                "infer_seconds": pred.infer_seconds,
                "peak_memory_gib": pred.peak_memory_gib,
                **a_meta,
            }
        except Exception as exc:
            if mode == "neural":
                raise
            delighted, a_meta = delight_albedo_analytical(rgb_u8, fg_mask=fg_mask)
            return delighted, None, {
                "delight_mode": "auto_fallback_analytical",
                "used_neural": False,
                "neural_error": f"{type(exc).__name__}: {exc}",
                **a_meta,
            }

    delighted, a_meta = delight_albedo_analytical(rgb_u8, fg_mask=fg_mask)
    return delighted, None, {"delight_mode": "auto_analytical", "used_neural": False, **a_meta}


# ---------------------------------------------------------------------------
# Candidate B: Physics-Constrained Fusion of Marigold-IID + E16/E17 PBR Priors
# ---------------------------------------------------------------------------
def fuse_intrinsic_pbr_maps(
    base_color_pil: Image.Image,
    *,
    iid_roughness: np.ndarray | None = None,
    iid_metallic: np.ndarray | None = None,
    iid_valid_mask: np.ndarray | None = None,
    part_lab: np.ndarray | list[float] | None = None,
    prompt_hint: str = "",
    part_name: str = "",
    map_size: int = 512,
    iid_weight: float = 0.55,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Fuse Marigold-IID per-pixel (Roughness, Metallicity) with E16 SAM2 part priors & E17 Normals.

    Returns `(metallic_roughness_pil, normal_pil, meta)` 100% compliant with glTF 2.0 / Cycles AgX.
    """
    # Start from E17 high-pass Normal + Micro-AO + physical part envelope
    e17_mr_pil, norm_pil, e17_meta = synthesize_pbr_maps(
        base_color_pil,
        part_lab=part_lab,
        prompt_hint=prompt_hint,
        part_name=part_name,
        map_size=map_size,
    )
    if iid_roughness is None and iid_metallic is None:
        return e17_mr_pil, norm_pil, {**e17_meta, "iid_fused": False}

    e17_mr = np.asarray(e17_mr_pil, dtype=np.float32) / 255.0
    micro_ao = e17_mr[:, :, 0]
    r_e17 = e17_mr[:, :, 1]
    m_e17 = e17_mr[:, :, 2]

    profile = classify_part_pbr_profile(part_lab, prompt_hint=prompt_hint, part_name=part_name)
    m_class = str(profile["material_class"])
    base_r = float(profile["roughness"])
    base_m = float(profile["metallic"])

    def _resize_map(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        f = np.asarray(arr, dtype=np.float32)
        if f.shape != (map_size, map_size):
            f = cv2.resize(f, (map_size, map_size), interpolation=cv2.INTER_LINEAR)
        return np.clip(f, 0.0, 1.0)

    r_iid = _resize_map(iid_roughness)
    m_iid = _resize_map(iid_metallic)
    v_mask = _resize_map(iid_valid_mask.astype(np.float32)) if iid_valid_mask is not None else np.ones((map_size, map_size), dtype=np.float32)
    w = float(np.clip(iid_weight, 0.0, 0.85)) * np.clip(v_mask, 0.0, 1.0)

    # 1. Roughness fusion: blend Marigold-IID spatial roughness INSIDE a physics-safe envelope around E16 prior!
    if r_iid is not None:
        if m_class in _STRICT_DIELECTRIC_CLASSES:
            r_lo = max(0.32, base_r - 0.16)
            r_hi = min(0.95, base_r + 0.12)
        elif m_class in _STRONG_METAL_CLASSES:
            r_lo, r_hi = 0.12, 0.38
        elif m_class == "glossy_lacquer":
            r_lo, r_hi = 0.14, 0.44
        else:
            r_lo = max(0.16, base_r - 0.22)
            r_hi = min(0.92, base_r + 0.22)
        r_clamped = np.clip(r_iid, r_lo, r_hi)
        r_out = np.clip((1.0 - w) * r_e17 + w * r_clamped, r_lo, r_hi)
    else:
        r_out = r_e17

    # 2. Metallicity fusion: strictly respect dielectric boundaries (zero foil-glare keycaps/seats/fabric/tires!)
    p_low = f"{prompt_hint} {part_name}".lower()
    allow_metal = bool(_METAL_PROMPT_RE.search(p_low) or _ELECTRONICS_RE.search(p_low))
    part_L = float(part_lab[0]) if (part_lab is not None and len(part_lab) >= 1) else 50.0
    is_dark_nonmetal = (
        part_L < 28.0
        and m_class not in _STRONG_METAL_CLASSES
        and not any(k in part_name.lower() for k in ("shaft", "metal", "chrome", "blade", "components"))
    )
    if m_iid is not None:
        if m_class in _STRICT_DIELECTRIC_CLASSES or is_dark_nonmetal:
            # Strict dielectric cap — Marigold-IID hallucinates high metallicity on dark rubber/leather/PBT!
            m_out = np.clip(m_e17, 0.0, 0.04)
        elif m_class in _STRONG_METAL_CLASSES:
            m_clamped = np.clip(m_iid, 0.72, 0.96)
            m_out = np.clip((1.0 - w * 0.5) * m_e17 + (w * 0.5) * m_clamped, 0.72, 0.96)
        elif allow_metal:
            # Mixed material (e.g. PCB fiberglass + copper/solder pins, or Vespa body + metallic trim)
            # Only let high-confidence learned metallic (>0.38) elevate metallic specks above part prior
            m_boost = np.clip((m_iid - 0.35) / 0.50, 0.0, 1.0) * 0.72
            m_cand = np.clip(np.maximum(m_e17, base_m + m_boost * 0.75), 0.0, 0.90)
            m_out = np.clip((1.0 - w) * m_e17 + w * m_cand, 0.0, 0.90)
        else:
            m_out = np.clip((1.0 - w * 0.4) * m_e17 + (w * 0.4) * np.clip(m_iid, 0.0, 0.20), 0.0, 0.25)
    else:
        m_out = m_e17

    mr_u8 = np.stack(
        [
            np.clip(np.rint(micro_ao * 255.0), 0, 255),
            np.clip(np.rint(r_out * 255.0), 0, 255),
            np.clip(np.rint(m_out * 255.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    meta = {
        **e17_meta,
        "iid_fused": True,
        "iid_weight": round(float(iid_weight), 3),
        "mean_metallic": round(float(m_out.mean()), 3),
        "mean_roughness": round(float(r_out.mean()), 3),
        "iid_raw_mean_roughness": round(float(r_iid[v_mask > 0.3].mean()), 3) if (r_iid is not None and (v_mask > 0.3).any()) else None,
        "iid_raw_mean_metallic": round(float(m_iid[v_mask > 0.3].mean()), 3) if (m_iid is not None and (v_mask > 0.3).any()) else None,
    }
    return Image.fromarray(mr_u8, mode="RGB"), norm_pil, meta


# ---------------------------------------------------------------------------
# Multi-View Coherent Mesh-Space Intrinsic Projection (Exact E16 Geometry/UVs)
# ---------------------------------------------------------------------------
def _rot_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    ay, ax, az = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy, cx, sx, cz, sz = np.cos(ay), np.sin(ay), np.cos(ax), np.sin(ax), np.cos(az), np.sin(az)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ rx @ ry


def _rasterize_scene_ortho_unlit(
    parts: list[dict[str, Any]],
    center: np.ndarray,
    *,
    yaw_deg: float,
    pitch_deg: float,
    res: int = 512,
    pad_frac: float = 0.10,
    bg_gray: float = 0.502,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast pure-NumPy orthographic unlit software rasterizer for multi-mesh UV-textured scenes.

    Returns `(rgb_u8 [H,W,3], fg_mask [H,W], zbuf [H,W], part_id_buf [H,W], cam_meta)`.
    """
    R = _rot_ypr(yaw_deg, pitch_deg, 0.0)
    all_vc = []
    for p in parts:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            vc = np.ascontiguousarray(p["verts"] - center[None, :]) @ R.T
        p["_vc"] = vc
        all_vc.append(vc)
    vc_cat = np.concatenate(all_vc, axis=0)

    xmin, xmax = float(vc_cat[:, 0].min()), float(vc_cat[:, 0].max())
    ymin, ymax = float(vc_cat[:, 1].min()), float(vc_cat[:, 1].max())
    zmin, zmax = float(vc_cat[:, 2].min()), float(vc_cat[:, 2].max())
    pw, ph = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    side = max(pw, ph)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    sc = (float(res) * (1.0 - 2.0 * pad_frac)) / side
    diag = float(np.sqrt(pw * pw + ph * ph + max(zmax - zmin, 1e-6) ** 2))

    zbuf = np.full((res, res), -1e9, dtype=np.float32)
    img = np.full((res, res, 3), bg_gray, dtype=np.float32)
    part_id_buf = np.full((res, res), -1, dtype=np.int32)

    for pid_idx, p in enumerate(parts):
        vc = p["_vc"]
        faces = p["faces"]
        uvs = p["uvs"]
        tex = p["tex_f"]  # [Th, Tw, 3] float32 in [0, 1]
        th, tw = tex.shape[0], tex.shape[1]

        sx = ((vc[:, 0] - cx) * sc + res * 0.5).astype(np.float32)
        sy = ((cy - vc[:, 1]) * sc + res * 0.5).astype(np.float32)
        sz = vc[:, 2].astype(np.float32)

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        p0x, p0y = sx[f0], sy[f0]
        p1x, p1y = sx[f1], sy[f1]
        p2x, p2y = sx[f2], sy[f2]
        area = (p1x - p0x) * (p2y - p0y) - (p1y - p0y) * (p2x - p0x)
        # Render both sides (some thin UV meshes have flipped winding)
        valid = np.abs(area) > 1e-5
        if not np.any(valid):
            continue
        vi = np.nonzero(valid)[0]
        p0x, p0y = p0x[vi], p0y[vi]
        p1x, p1y = p1x[vi], p1y[vi]
        p2x, p2y = p2x[vi], p2y[vi]
        area_v = area[vi]
        f0v, f1v, f2v = f0[vi], f1[vi], f2[vi]

        bx0 = np.clip(np.floor(np.minimum(np.minimum(p0x, p1x), p2x)).astype(np.int32), 0, res - 1)
        bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0x, p1x), p2x)).astype(np.int32), 0, res - 1)
        by0 = np.clip(np.floor(np.minimum(np.minimum(p0y, p1y), p2y)).astype(np.int32), 0, res - 1)
        by1 = np.clip(np.ceil(np.maximum(np.maximum(p0y, p1y), p2y)).astype(np.int32), 0, res - 1)
        bw = bx1 - bx0 + 1
        bh = by1 - by0 + 1
        counts = bw * bh

        n_tri = len(vi)
        i = 0
        while i < n_tri:
            acc = 0
            j = i
            while j < n_tri and (acc + int(counts[j]) <= 400_000 or j == i):
                acc += int(counts[j])
                j += 1
            c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
            tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
            starts = np.cumsum(c_cnt) - c_cnt
            loc = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
            bw_rep = np.repeat(c_bw, c_cnt)
            xp = np.repeat(c_bx0, c_cnt) + (loc % bw_rep)
            yp = np.repeat(c_by0, c_cnt) + (loc // bw_rep)

            fx = xp.astype(np.float32) + 0.5
            fy = yp.astype(np.float32) + 0.5
            a_t = area_v[tri_ids]
            w0 = ((p1x[tri_ids] - fx) * (p2y[tri_ids] - fy) - (p1y[tri_ids] - fy) * (p2x[tri_ids] - fx)) / a_t
            w1 = ((p2x[tri_ids] - fx) * (p0y[tri_ids] - fy) - (p2y[tri_ids] - fy) * (p0x[tri_ids] - fx)) / a_t
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.01) & (w1 >= -0.01) & (w2 >= -0.01)
            if np.any(inside):
                ix, iy, ti = xp[inside], yp[inside], tri_ids[inside]
                b0 = np.clip(w0[inside], 0.0, 1.0)
                b1 = np.clip(w1[inside], 0.0, 1.0)
                b2 = np.clip(w2[inside], 0.0, 1.0)
                bs = np.maximum(b0 + b1 + b2, 1e-6)
                b0, b1, b2 = b0 / bs, b1 / bs, b2 / bs
                t0, t1, t2 = f0v[ti], f1v[ti], f2v[ti]
                zv = b0 * sz[t0] + b1 * sz[t1] + b2 * sz[t2]

                # Sort ascending by z so farthest writes first, closest wins!
                order = np.argsort(zv)
                ix, iy, zv = ix[order], iy[order], zv[order]
                b0, b1, b2 = b0[order], b1[order], b2[order]
                t0, t1, t2 = t0[order], t1[order], t2[order]

                u_s = b0 * uvs[t0, 0] + b1 * uvs[t1, 0] + b2 * uvs[t2, 0]
                v_s = b0 * uvs[t0, 1] + b1 * uvs[t1, 1] + b2 * uvs[t2, 1]
                tx = np.clip(np.rint(u_s * (tw - 1)).astype(np.int32), 0, tw - 1)
                ty = np.clip(np.rint((1.0 - v_s) * (th - 1)).astype(np.int32), 0, th - 1)
                col = tex[ty, tx]

                cur_z = zbuf[iy, ix]
                keep = zv >= cur_z
                if np.any(keep):
                    zbuf[iy[keep], ix[keep]] = zv[keep]
                    img[iy[keep], ix[keep]] = col[keep]
                    part_id_buf[iy[keep], ix[keep]] = pid_idx
            i = j

    fg_mask = zbuf > -1e8
    rgb_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    cam_meta = {"R": R, "cx": cx, "cy": cy, "sc": sc, "res": res, "diag": diag}
    return rgb_u8, fg_mask, zbuf, part_id_buf, cam_meta


def _rasterize_submesh_uv_world(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tex_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize one sub-mesh's UV islands into world `(pos [H,W,3], nrm [H,W,3], valid [H,W])`."""
    ux = uvs[:, 0] * (tex_size - 1.0)
    uy = (1.0 - uvs[:, 1]) * (tex_size - 1.0)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    p0x, p0y = ux[f0].astype(np.float32), uy[f0].astype(np.float32)
    p1x, p1y = ux[f1].astype(np.float32), uy[f1].astype(np.float32)
    p2x, p2y = ux[f2].astype(np.float32), uy[f2].astype(np.float32)
    area = (p1x - p0x) * (p2y - p0y) - (p1y - p0y) * (p2x - p0x)
    valid = np.abs(area) > 1e-6
    vi = np.nonzero(valid)[0]

    pos_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    val_buf = np.zeros((tex_size, tex_size), dtype=bool)
    if len(vi) == 0:
        return pos_buf, nrm_buf, val_buf

    p0x, p0y, p1x, p1y, p2x, p2y = p0x[vi], p0y[vi], p1x[vi], p1y[vi], p2x[vi], p2y[vi]
    area_v = area[vi]
    f0v, f1v, f2v = f0[vi], f1[vi], f2[vi]
    vf = verts.astype(np.float32)
    nf = normals.astype(np.float32)

    bx0 = np.clip(np.floor(np.minimum(np.minimum(p0x, p1x), p2x)).astype(np.int32), 0, tex_size - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0x, p1x), p2x)).astype(np.int32), 0, tex_size - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(p0y, p1y), p2y)).astype(np.int32), 0, tex_size - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(p0y, p1y), p2y)).astype(np.int32), 0, tex_size - 1)
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1
    counts = bw * bh

    n_tri = len(vi)
    i = 0
    while i < n_tri:
        acc = 0
        j = i
        while j < n_tri and (acc + int(counts[j]) <= 450_000 or j == i):
            acc += int(counts[j])
            j += 1
        c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
        tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
        starts = np.cumsum(c_cnt) - c_cnt
        loc = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
        bw_rep = np.repeat(c_bw, c_cnt)
        xp = np.repeat(c_bx0, c_cnt) + (loc % bw_rep)
        yp = np.repeat(c_by0, c_cnt) + (loc // bw_rep)

        fx = xp.astype(np.float32) + 0.5
        fy = yp.astype(np.float32) + 0.5
        a_t = area_v[tri_ids]
        w0 = ((p1x[tri_ids] - fx) * (p2y[tri_ids] - fy) - (p1y[tri_ids] - fy) * (p2x[tri_ids] - fx)) / a_t
        w1 = ((p2x[tri_ids] - fx) * (p0y[tri_ids] - fy) - (p2y[tri_ids] - fy) * (p0x[tri_ids] - fx)) / a_t
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.015) & (w1 >= -0.015) & (w2 >= -0.015)
        if np.any(inside):
            ix, iy, ti = xp[inside], yp[inside], tri_ids[inside]
            b0 = np.clip(w0[inside], 0.0, 1.0)[:, None]
            b1 = np.clip(w1[inside], 0.0, 1.0)[:, None]
            b2 = np.clip(w2[inside], 0.0, 1.0)[:, None]
            bs = np.maximum(b0 + b1 + b2, 1e-6)
            b0, b1, b2 = b0 / bs, b1 / bs, b2 / bs
            t0, t1, t2 = f0v[ti], f1v[ti], f2v[ti]
            pos_buf[iy, ix] = b0 * vf[t0] + b1 * vf[t1] + b2 * vf[t2]
            ni = b0 * nf[t0] + b1 * nf[t1] + b2 * nf[t2]
            nrm_buf[iy, ix] = ni / np.maximum(np.linalg.norm(ni, axis=1, keepdims=True), 1e-6)
            val_buf[iy, ix] = True
        i = j

    return pos_buf, nrm_buf, val_buf


def _bilinear_2d(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = arr.shape[0], arr.shape[1]
    xc = np.clip(xs, 0.0, float(W - 1))
    yc = np.clip(ys, 0.0, float(H - 1))
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    if arr.ndim == 3:
        wx, wy = wx[:, None], wy[:, None]
    return (
        arr[y0, x0] * ((1.0 - wx) * (1.0 - wy))
        + arr[y0, x1] * (wx * (1.0 - wy))
        + arr[y1, x0] * ((1.0 - wx) * wy)
        + arr[y1, x1] * (wx * wy)
    )


def delight_glb_multiview_pbr(
    in_glb: Path | str,
    out_glb: Path | str,
    *,
    variant: Literal["candidate_a", "candidate_b", "analytical"] = "candidate_b",
    prompt_hint: str = "",
    map_size: int = 512,
    render_res: int = 512,
    processing_resolution: int = 512,
    num_inference_steps: int = 4,
    iid_weight: float = 0.55,
    decomposer: MarigoldIntrinsicDecomposer | None = None,
    debug_dir: Path | str | None = None,
    camera_views: list[tuple[str, float, float]] | None = None,
    precomputed_views: list[dict[str, Any]] | None = None,
    return_views: bool = False,
) -> dict[str, Any]:
    """Upgrade an existing UV-textured or E16 Multi-Mesh `.glb` with coherent Neural Intrinsic PBR.

    Preserves 100% identical geometry, UVs, and E16 SAM 2.1 multi-mesh part splits so A/B/C
    Blender Cycles AgX comparisons isolate texture/material light transport with zero confounds!

    Variants:
      - ``candidate_a``: Neural Delighted Albedo (Marigold-IID anchored) + E17 Part-Aware PBR
      - ``candidate_b``: Neural Delighted Albedo + Learned Marigold-IID Roughness/Metallicity
                         fused with E16 SAM2 Part Priors + E17 Micro-Normal
      - ``analytical``:  CPU analytical specular delighting + E17 Part-Aware PBR
    """
    import trimesh

    t0 = time.monotonic()
    in_p = Path(in_glb)
    out_p = Path(out_glb)
    loaded = trimesh.load(str(in_p))

    if isinstance(loaded, trimesh.Scene):
        geom_items = [
            (name, g)
            for name, g in loaded.geometry.items()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
    elif isinstance(loaded, trimesh.Trimesh):
        geom_items = [("mesh_0", loaded)]
    else:
        raise ValueError(f"Unsupported glb payload: {type(loaded)}")

    parts: list[dict[str, Any]] = []
    all_verts = []
    for name, g in geom_items:
        uvs = getattr(g.visual, "uv", None)
        mat = getattr(g.visual, "material", None)
        bc_pil = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if uvs is None or bc_pil is None:
            parts.append({"name": name, "geom": g, "has_uv": False})
            continue
        tex_u8 = np.asarray(bc_pil.convert("RGB"), dtype=np.uint8)
        v = np.asarray(g.vertices, dtype=np.float64)
        vn = np.nan_to_num(np.asarray(g.vertex_normals, dtype=np.float64), nan=0.0)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
        all_verts.append(v)
        parts.append({
            "name": name,
            "geom": g,
            "has_uv": True,
            "verts": v,
            "normals": vn,
            "faces": np.asarray(g.faces, dtype=np.int32),
            "uvs": np.asarray(uvs, dtype=np.float32),
            "tex_u8": tex_u8,
            "tex_f": tex_u8.astype(np.float32) / 255.0,
        })

    uv_parts = [p for p in parts if p["has_uv"]]
    if not uv_parts:
        raise ValueError(f"No UV-textured sub-meshes found in {in_p}")

    v_all = np.concatenate(all_verts, axis=0)
    center = 0.5 * (v_all.min(axis=0) + v_all.max(axis=0))

    views = camera_views or [
        ("front_l", -35.0, 18.0),
        ("front_r", 35.0, 18.0),
        ("side_l", -105.0, 14.0),
        ("side_r", 105.0, 14.0),
        ("back", 180.0, 16.0),
        ("top", 18.0, 62.0),
    ]

    use_neural = variant in ("candidate_a", "candidate_b")
    dec = decomposer if (decomposer is not None or not use_neural or precomputed_views is not None) else MarigoldIntrinsicDecomposer()

    rendered_views: list[dict[str, Any]] = []
    iid_infer_total = 0.0
    peak_ram = _peak_rss_gib()
    dbg_p = Path(debug_dir) if debug_dir else None
    if dbg_p:
        dbg_p.mkdir(parents=True, exist_ok=True)

    if precomputed_views is not None:
        rendered_views = precomputed_views
    else:
        for vname, vyaw, vpitch in views:
            rgb_u8, fg_mask, zbuf, part_id_buf, cam_meta = _rasterize_scene_ortho_unlit(
                uv_parts, center, yaw_deg=vyaw, pitch_deg=vpitch, res=render_res
            )
            if int(fg_mask.sum()) < 64:
                continue
            # Erode foreground core slightly so gray backdrop fringes never bleed onto thin shafts/rims
            fg_eroded = cv2.erode(fg_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
            fg_safe = fg_eroded if int(fg_eroded.sum()) >= 64 else fg_mask
            _, near_idx = distance_transform_edt(~fg_safe, return_indices=True)

            if use_neural:
                assert dec is not None
                pred = dec.predict(
                    rgb_u8,
                    fg_mask=fg_mask,
                    processing_resolution=processing_resolution,
                    num_inference_steps=num_inference_steps,
                )
                iid_infer_total += pred.infer_seconds
                peak_ram = max(peak_ram, pred.peak_memory_gib)
                delighted_u8, v_meta = anchor_neural_albedo(rgb_u8, pred.albedo, fg_mask=fg_mask)
                alb_extrap = (delighted_u8.astype(np.float32) / 255.0)[near_idx[0], near_idx[1]]
                r_extrap = pred.roughness[near_idx[0], near_idx[1]] if pred.roughness is not None else None
                m_extrap = pred.metallicity[near_idx[0], near_idx[1]] if pred.metallicity is not None else None
            else:
                delighted_u8, v_meta = delight_albedo_analytical(rgb_u8, fg_mask=fg_mask)
                alb_extrap = (delighted_u8.astype(np.float32) / 255.0)[near_idx[0], near_idx[1]]
                r_extrap, m_extrap = None, None

            if dbg_p and vname in ("front_l", "top", "top_f"):
                Image.fromarray(rgb_u8).save(dbg_p / f"{vname}_input.png")
                Image.fromarray(delighted_u8).save(dbg_p / f"{vname}_albedo.png")
                if r_extrap is not None:
                    Image.fromarray(np.clip(np.rint(r_extrap * 255), 0, 255).astype(np.uint8)).save(dbg_p / f"{vname}_roughness.png")
                if m_extrap is not None:
                    Image.fromarray(np.clip(np.rint(m_extrap * 255), 0, 255).astype(np.uint8)).save(dbg_p / f"{vname}_metallic.png")

            zbuf_max = cv2.dilate(zbuf, np.ones((3, 3), dtype=np.float32))
            rendered_views.append({
                "name": vname,
                "cam": cam_meta,
                "zbuf_max": zbuf_max,
                "part_id_buf": part_id_buf,
                "fg_f": fg_safe.astype(np.float32),
                "alb_extrap": alb_extrap,
                "r_extrap": r_extrap,
                "m_extrap": m_extrap,
                "meta": v_meta,
            })

    if use_neural and decomposer is None and precomputed_views is None and dec is not None:
        dec.unload()

    # Back-project coherent multi-view Albedo + Roughness + Metallicity onto each sub-mesh's EXACT UV atlas!
    out_scene = trimesh.Scene()
    parts_report: list[dict[str, Any]] = []
    uv_part_id_map = {id(up): idx for idx, up in enumerate(uv_parts)}
    for p in parts:
        g = p["geom"].copy()
        if not p["has_uv"]:
            out_scene.add_geometry(g, node_name=p["name"], geom_name=p["name"])
            continue

        this_pid = uv_part_id_map[id(p)]
        orig_u8 = p["tex_u8"]
        orig_h, orig_w = orig_u8.shape[0], orig_u8.shape[1]
        # Work at map_size (512) for fast multi-view G-buffer projection, then transfer smooth illumination
        # correction onto the full-res (1024/2048px) UV albedo to retain 100% crisp original micro-detail!
        proj_size = min(orig_w, max(map_size, 512))
        pos_w, nrm_w, valid_uv = _rasterize_submesh_uv_world(
            p["verts"], p["normals"], p["faces"], p["uvs"], tex_size=proj_size
        )
        vy, vx = np.where(valid_uv)
        if len(vy) == 0:
            out_scene.add_geometry(g, node_name=p["name"], geom_name=p["name"])
            continue

        # Measure ORIGINAL sub-mesh CIELAB statistics BEFORE delighting:
        #   1) Preserves exact E16 material classification (e.g. Vespa chrome headlight stays chrome_metal!)
        #   2) Adaptive specular-need gate: already-uniform matte parts (L_std < 4.5) skip unnecessary washout!
        valid_full = cv2.resize(valid_uv.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
        o_lab = _srgb_u8_to_lab_f(orig_u8)[valid_full]
        orig_part_lab_med = np.median(o_lab, axis=0)
        orig_l_std = float(o_lab[:, 0].std())
        orig_l_spread = float(np.percentile(o_lab[:, 0], 95) - orig_part_lab_med[0])
        # Smooth [0..1] gate: 0.0 when part is already flat matte (L_std <= 3.5 & p95-med <= 8), 1.0 when glared!
        delight_need = float(np.clip(max((orig_l_std - 3.5) / 4.5, (orig_l_spread - 8.0) / 10.0), 0.0, 1.0))
        # Preserve tiny thin/metallic sub-meshes (<1.5% faces) from 512px edge bleed if already low-glare
        part_profile_orig = classify_part_pbr_profile(orig_part_lab_med, prompt_hint=prompt_hint, part_name=p["name"])
        if part_profile_orig["material_class"] in _STRONG_METAL_CLASSES:
            # Metal parts need crisp original chrome base tone without neighbor paint spill!
            delight_need = min(delight_need, 0.30)

        pw_pts = pos_w[vy, vx] - center[None, :]
        nw_pts = nrm_w[vy, vx]

        w_acc = np.zeros(len(vy), dtype=np.float32)
        alb_acc = np.zeros((len(vy), 3), dtype=np.float32)
        r_acc = np.zeros(len(vy), dtype=np.float32)
        m_acc = np.zeros(len(vy), dtype=np.float32)
        has_rm = False

        for rv in rendered_views:
            cam = rv["cam"]
            R = cam["R"]
            res = int(cam["res"])
            z_tol = 0.025 * max(float(cam["diag"]), 1e-4)

            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                pc = np.ascontiguousarray(pw_pts) @ R.T
                nc = np.ascontiguousarray(nw_pts) @ R.T
            cos_t = nc[:, 2]

            px = (pc[:, 0] - float(cam["cx"])) * float(cam["sc"]) + res * 0.5
            py = (float(cam["cy"]) - pc[:, 1]) * float(cam["sc"]) + res * 0.5
            in_b = (px >= 1.0) & (px <= res - 2.0) & (py >= 1.0) & (py <= res - 2.0)
            ix_z = np.clip(np.rint(px).astype(np.int32), 0, res - 1)
            iy_z = np.clip(np.rint(py).astype(np.int32), 0, res - 1)
            vis = (pc[:, 2] >= (rv["zbuf_max"][iy_z, ix_z] - z_tol)) & in_b

            # E19 v2 Cross-Part Bleed Guard: reject pixels owned by a DIFFERENT sub-mesh (e.g. green body
            # bleeding into chrome headlight rim, or gray backdrop bleeding into 3px umbrella shaft!)
            if "part_id_buf" in rv:
                same_part = (rv["part_id_buf"][iy_z, ix_z] == this_pid)
                vis = vis & same_part

            # Soft grazing angle gate
            c_pos = np.maximum(cos_t, 0.0)
            t_nv = np.clip((c_pos - 0.14) / (0.60 - 0.14), 0.0, 1.0)
            wv = (t_nv * t_nv * (3.0 - 2.0 * t_nv)) ** 1.4 * vis.astype(np.float32)

            fg_s = _bilinear_2d(rv["fg_f"], px, py)
            wv *= np.clip((fg_s - 0.35) / 0.50, 0.0, 1.0)

            alb_s = _bilinear_2d(rv["alb_extrap"], px, py)
            alb_acc += wv[:, None] * alb_s
            if rv["r_extrap"] is not None:
                has_rm = True
                r_acc += wv * _bilinear_2d(rv["r_extrap"], px, py)
            if rv["m_extrap"] is not None:
                has_rm = True
                m_acc += wv * _bilinear_2d(rv["m_extrap"], px, py)
            w_acc += wv

        # Assemble projected maps at proj_size & seamlessly fill unseen crevices with original UV color
        orig_small = cv2.resize(orig_u8, (proj_size, proj_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        cov_mask = np.zeros((proj_size, proj_size), dtype=np.float32)
        alb_proj = orig_small.copy()

        seen = w_acc > 0.05
        if np.any(seen) and delight_need > 0.02:
            blend_w = np.clip(w_acc[seen] / 0.38, 0.0, 1.0) * delight_need
            pred_c = alb_acc[seen] / np.maximum(w_acc[seen, None], 1e-5)
            # Per-part median CIELAB lock: prevents one part's color (e.g. black IC / dark tire / chrome)
            # from shifting hue/brightness due to global scene white-balance inside Marigold-IID!
            pred_u8_vec = np.clip(np.rint(pred_c * 255.0), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
            orig_u8_vec = np.clip(np.rint(orig_small[vy[seen], vx[seen]] * 255.0), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
            p_lab_v = _srgb_u8_to_lab_f(pred_u8_vec).reshape(-1, 3)
            o_lab_v = _srgb_u8_to_lab_f(orig_u8_vec).reshape(-1, 3)
            med_shift = (np.median(o_lab_v, axis=0) - np.median(p_lab_v, axis=0))
            p_lab_v[:, 0] = np.clip(p_lab_v[:, 0] + med_shift[0] * 0.75, 0.0, 100.0)
            p_lab_v[:, 1] += med_shift[1] * 0.85
            p_lab_v[:, 2] += med_shift[2] * 0.85
            pred_c = _lab_f_to_srgb_u8(p_lab_v.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32) / 255.0

            alb_proj[vy[seen], vx[seen]] = blend_w[:, None] * pred_c + (1.0 - blend_w[:, None]) * orig_small[vy[seen], vx[seen]]
            cov_mask[vy[seen], vx[seen]] = np.clip(w_acc[seen] / 0.38, 0.0, 1.0)
        elif np.any(seen):
            cov_mask[vy[seen], vx[seen]] = np.clip(w_acc[seen] / 0.38, 0.0, 1.0)

        # Dilate projected albedo across UV chart borders so mipmapping never bleeds seams
        valid_dil = valid_uv
        if np.any(valid_dil):
            _, uv_near = distance_transform_edt(~valid_dil, return_indices=True)
            alb_proj = alb_proj[uv_near[0], uv_near[1]]

        # Apply smooth low/mid-frequency delighted delta onto full-res UV texture (keeps 100% 2048px sharpness!)
        if (orig_h, orig_w) != (proj_size, proj_size):
            alb_up = cv2.resize(alb_proj, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            orig_f = orig_u8.astype(np.float32) / 255.0
            orig_lp = cv2.GaussianBlur(orig_f, (0, 0), sigmaX=max(2.0, orig_w / 512.0 * 1.4))
            orig_hp = np.clip(orig_f - orig_lp, -0.22, 0.22)
            final_alb_f = np.clip(alb_up + orig_hp * 0.85, 0.0, 1.0)
        else:
            final_alb_f = np.clip(alb_proj, 0.0, 1.0)
        final_alb_u8 = np.clip(np.rint(final_alb_f * 255.0), 0, 255).astype(np.uint8)
        final_alb_pil = Image.fromarray(final_alb_u8, mode="RGB")

        # ALWAYS classify physical PBR profile from ORIGINAL E16 part_lab_med (prevents chrome -> plastic drift!)
        part_lab_med = orig_part_lab_med

        # Build Roughness/Metallicity/Normal maps according to candidate variant
        iid_r_map: np.ndarray | None = None
        iid_m_map: np.ndarray | None = None
        if variant == "candidate_b" and has_rm and np.any(seen):
            r_buf = np.zeros((proj_size, proj_size), dtype=np.float32)
            m_buf = np.zeros((proj_size, proj_size), dtype=np.float32)
            r_buf[vy[seen], vx[seen]] = r_acc[seen] / np.maximum(w_acc[seen], 1e-5)
            m_buf[vy[seen], vx[seen]] = m_acc[seen] / np.maximum(w_acc[seen], 1e-5)
            seen_2d = np.zeros((proj_size, proj_size), dtype=bool)
            seen_2d[vy[seen], vx[seen]] = True
            _, rm_near = distance_transform_edt(~seen_2d, return_indices=True)
            iid_r_map = r_buf[rm_near[0], rm_near[1]]
            iid_m_map = m_buf[rm_near[0], rm_near[1]]
            mr_pil, norm_pil, pbr_meta = fuse_intrinsic_pbr_maps(
                final_alb_pil,
                iid_roughness=iid_r_map,
                iid_metallic=iid_m_map,
                iid_valid_mask=cov_mask,
                part_lab=part_lab_med,
                prompt_hint=prompt_hint,
                part_name=p["name"],
                map_size=map_size,
                iid_weight=iid_weight,
            )
        else:
            mr_pil, norm_pil, pbr_meta = synthesize_pbr_maps(
                final_alb_pil,
                part_lab=part_lab_med,
                prompt_hint=prompt_hint,
                part_name=p["name"],
                map_size=map_size,
            )

        mat = trimesh.visual.material.PBRMaterial(
            name=f"mat_{p['name']}",
            baseColorTexture=final_alb_pil,
            baseColorFactor=[255, 255, 255, 255],
            metallicRoughnessTexture=mr_pil,
            normalTexture=norm_pil,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
        g.visual = trimesh.visual.TextureVisuals(uv=p["uvs"], material=mat)
        out_scene.add_geometry(g, node_name=p["name"], geom_name=p["name"])

        # Measure UV albedo luminance variance reduction (honest quantitative specular-flattening metric!)
        n_lab = _srgb_u8_to_lab_f(final_alb_u8)[valid_full]
        parts_report.append({
            "name": p["name"],
            "faces": int(len(p["faces"])),
            "delight_need": round(delight_need, 3),
            "uv_view_coverage": round(float(seen.mean()), 4),
            "orig_L_std": round(float(o_lab[:, 0].std()), 2),
            "new_L_std": round(float(n_lab[:, 0].std()), 2),
            "orig_L_p95": round(float(np.percentile(o_lab[:, 0], 95)), 2),
            "new_L_p95": round(float(np.percentile(n_lab[:, 0], 95)), 2),
            "median_delta_e": round(float(np.linalg.norm(np.median(n_lab, axis=0) - np.median(o_lab, axis=0))), 2),
            "pbr": pbr_meta,
        })

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_scene.export(str(out_p))

    res = {
        "ok": True,
        "in_glb": str(in_p),
        "out_glb": str(out_p),
        "glb_bytes": out_p.stat().st_size,
        "variant": variant,
        "views_used": len(rendered_views),
        "iid_infer_seconds": round(iid_infer_total, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_memory_gib": round(max(peak_ram, _peak_rss_gib()), 3),
        "parts": parts_report,
    }
    if return_views:
        res["_views"] = rendered_views
    return res
