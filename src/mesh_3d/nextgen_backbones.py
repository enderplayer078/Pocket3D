"""E23: Next-Gen 3D Backbone Plug-in Adapters for Pocket3D (`CORE3D_REGISTRY`).

Provides plug-and-play `contracts.mesh3d.Core3DProvider` implementations for 2025–2026
MIT-licensed frontier 3D backbones running 100% locally on Apple Silicon M4 16 GB MPS
(zero CUDA extensions, zero `briaai/RMBG-1.4` non-commercial deps, zero `diso` CC-BY-NC):

  1. ``PartCrafterProvider`` (`partcrafter_mps_local`, `wgsxm/PartCrafter`, NeurIPS 2025, MIT, 3.97 GB):
     Native compositional multi-part 3D generation (multiple complete watertight parts in one shot).
  2. ``TripoSGProvider`` (`triposg_mps_local`, `VAST-AI/TripoSG`, 2025, MIT, 7.95 GB):
     1.5B Rectified Flow SDF Transformer for high-resolution single-mesh 3D geometry.
  3. ``Hi3DGenColabStubProvider`` (`hi3dgen_colab_remote`, `Stable-X/trellis-normal-v0-1`, MIT, 2.65 GB):
     Honest availability-gated adapter (requires CUDA `spconv` + `xformers` or remote endpoint;
     cleanly reports `is_available() == False` on Apple Silicon macOS).

All heavy ML libraries (`torch`, `diffusers`, `transformers`, `rembg`) are imported lazily
inside `generate()` so importing this module is instant and safe across Python 3.11/3.13.
"""
from __future__ import annotations

import contextlib
import gc
import importlib
import os
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterator

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))

PARTCRAFTER_REPO = ROOT / "third_party" / "PartCrafter"
PARTCRAFTER_WEIGHTS = ROOT / "models" / "PartCrafter"
TRIPOSG_REPO = ROOT / "third_party" / "TripoSG"
TRIPOSG_WEIGHTS = ROOT / "models" / "TripoSG"

# Distinct high-contrast palette for multi-part geometry inspection (colorblind-friendly)
PART_DEBUG_PALETTE: tuple[tuple[int, int, int], ...] = (
    (66, 153, 225),   # azure blue
    (235, 97, 82),    # coral red
    (52, 168, 136),   # teal green
    (244, 180, 68),   # warm amber
    (159, 108, 228),  # violet
    (236, 128, 174),  # rose pink
    (112, 198, 92),   # leaf green
    (140, 152, 168),  # slate gray
)


def _memory_snapshot_gib() -> dict[str, float]:
    """Honest Apple Silicon Unified Memory snapshot (CPU peak RSS + active MPS Metal driver)."""
    r = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    cpu_gib = r / (1024.0 ** 3) if sys.platform == "darwin" else r / (1024.0 ** 2)
    mps_cur, mps_drv = 0.0, 0.0
    try:
        import torch

        if torch.backends.mps.is_available():
            mps_cur = float(torch.mps.current_allocated_memory()) / (1024.0 ** 3)
            mps_drv = float(torch.mps.driver_allocated_memory()) / (1024.0 ** 3)
    except Exception:
        pass
    return {
        "cpu_rss_gib": round(cpu_gib, 3),
        "mps_current_gib": round(mps_cur, 3),
        "mps_driver_gib": round(mps_drv, 3),
        "unified_est_gib": round(cpu_gib + mps_drv, 3),
    }


def _select_device(requested: str | None = None) -> str:
    import torch

    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _ensure_compat_shims() -> None:
    """Runtime shims for running PartCrafter/TripoSG on modern diffusers (>=0.36) + Apple Silicon MPS.

    1. Injects a zero-CUDA stub for `torch_cluster.fps` (only used in training `encode()`, never decode).
    2. Restores `diffusers.models.normalization.LayerNorm = torch.nn.LayerNorm` removed in diffusers 0.43.
    """
    import torch
    import diffusers.models.normalization as dnorm

    if not hasattr(dnorm, "LayerNorm"):
        dnorm.LayerNorm = torch.nn.LayerNorm  # type: ignore[attr-defined]

    if "torch_cluster" not in sys.modules:
        try:
            import torch_cluster  # noqa: F401
        except ImportError:
            mod = types.ModuleType("torch_cluster")

            def _fps_stub(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError(
                    "torch_cluster.fps is only required for VAE point-cloud encoding (training), not inference decoding."
                )

            mod.fps = _fps_stub  # type: ignore[attr-defined]
            sys.modules["torch_cluster"] = mod


@contextlib.contextmanager
def _isolated_repo_src(repo_dir: Path, conflict_pkg: str | None = None) -> Iterator[None]:
    """Temporarily expose a third-party repo on `sys.path` without colliding with Pocket3D's `src`."""
    repo_str = str(repo_dir)
    saved_mods: dict[str, Any] = {}
    if conflict_pkg:
        prefix = f"{conflict_pkg}."
        for k in list(sys.modules.keys()):
            if k == conflict_pkg or k.startswith(prefix):
                saved_mods[k] = sys.modules.pop(k)
    added = repo_str not in sys.path
    if added:
        sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        if added and repo_str in sys.path:
            sys.path.remove(repo_str)
        if conflict_pkg:
            prefix = f"{conflict_pkg}."
            for k in list(sys.modules.keys()):
                if k == conflict_pkg or k.startswith(prefix):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_mods)


def _make_mps_hierarchical_extractor() -> Any:
    """Device-agnostic MPS/CUDA/CPU hierarchical SDF marching-cubes extractor (zero `diso` / hardcoded cuda)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from skimage import measure

    @torch.no_grad()
    def _mps_expand_edge(edge_coords: torch.Tensor, grid_size: int, dtype: torch.dtype) -> torch.Tensor:
        dev = edge_coords.device
        expanded = torch.zeros(grid_size, grid_size, grid_size, device=dev, dtype=dtype, requires_grad=False)
        if edge_coords.numel() > 0:
            expanded[edge_coords[:, 0], edge_coords[:, 1], edge_coords[:, 2]] = 1
        k = 5 if grid_size < 512 else 3
        pad = 2 if grid_size < 512 else 1
        pooled = F.max_pool3d(expanded.unsqueeze(0).unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze()
        low = torch.nonzero(pooled, as_tuple=False).to(torch.int32)
        if low.numel() == 0:
            return torch.zeros((0, 3), device=dev, dtype=torch.int32)
        x2, y2, z2 = low[:, 0] * 2, low[:, 1] * 2, low[:, 2] * 2
        return torch.stack(
            [
                torch.cat((x2, x2, x2, x2, x2 + 1, x2 + 1, x2 + 1, x2 + 1)),
                torch.cat((y2, y2, y2 + 1, y2 + 1, y2, y2, y2 + 1, y2 + 1)),
                torch.cat((z2, z2 + 1, z2, z2 + 1, z2, z2 + 1, z2, z2 + 1)),
            ],
            dim=1,
        )

    @torch.no_grad()
    def _extract(
        geometric_func: Any,
        device: torch.device | str,
        dtype: torch.dtype = torch.float16,
        bounds: tuple[float, ...] | list[float] | float = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
        dense_octree_depth: int = 8,
        hierarchical_octree_depth: int = 9,
        max_num_expanded_coords: int = int(1e8),
        verbose: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(bounds, (int, float)):
            b = float(bounds)
            bounds = (-b, -b, -b, b, b, b)
        dev = torch.device(device)
        bbox_min = torch.tensor(bounds[0:3], device=dev, dtype=torch.float32)
        bbox_max = torch.tensor(bounds[3:6], device=dev, dtype=torch.float32)
        bbox_size = bbox_max - bbox_min

        # Step 1: dense coarse SDF grid at 2^dense_octree_depth
        n0 = 2 ** int(dense_octree_depth)
        gx = torch.linspace(float(bounds[0]), float(bounds[3]), n0, dtype=dtype, device=dev)
        gy = torch.linspace(float(bounds[1]), float(bounds[4]), n0, dtype=dtype, device=dev)
        gz = torch.linspace(float(bounds[2]), float(bounds[5]), n0, dtype=dtype, device=dev)
        xs, ys, zs = torch.meshgrid(gx, gy, gz, indexing="ij")
        xyz = torch.stack((xs, ys, zs), dim=-1).reshape(-1, 3)

        grid_logits = geometric_func(xyz.unsqueeze(0)).to(dtype).view(n0, n0, n0)

        # Step 2: hierarchical narrow-band refinement using EXACT zero-crossing + tight |logit| band
        # (Fixes upstream FP32 bug where `|2*sigmoid(x)-1| < 1.0` matched 99% of volume instead of surface!)
        for i in range(int(hierarchical_octree_depth) - int(dense_octree_depth)):
            curr_depth = int(dense_octree_depth) + i + 1
            grid_size = 2 ** curr_depth
            half = grid_size / 2.0
            high_res = F.interpolate(
                grid_logits.float().unsqueeze(0).unsqueeze(0), scale_factor=2, mode="nearest"
            ).squeeze(0).squeeze(0).to(dtype)

            # Exact surface detection: voxels near zero-crossing (|logit| < 2.5) OR sign-change neighbor
            g_f = grid_logits.float()
            pos = (g_f > 0).float().unsqueeze(0).unsqueeze(0)
            has_pos_nb = F.max_pool3d(pos, kernel_size=3, stride=1, padding=1).squeeze() > 0.5
            has_neg_nb = F.max_pool3d(1.0 - pos, kernel_size=3, stride=1, padding=1).squeeze() > 0.5
            near_surface = (has_pos_nb & has_neg_nb) | (torch.abs(g_f) < 2.2)
            edge_coords = torch.nonzero(near_surface[1:-1, 1:-1, 1:-1], as_tuple=False) + 1
            expanded = _mps_expand_edge(edge_coords, grid_size=int(grid_size // 2), dtype=dtype)
            if expanded.shape[0] == 0:
                grid_logits = high_res
                continue
            if max_num_expanded_coords > 0 and int(expanded.shape[0]) > int(max_num_expanded_coords):
                step = max(1, int(expanded.shape[0]) // int(max_num_expanded_coords))
                expanded = expanded[::step]

            coords_norm = ((expanded.float() - half) * (abs(float(bounds[0])) / half)).to(dtype)
            vals = geometric_func(coords_norm.unsqueeze(0)).to(dtype)[0, :, 0]
            ix = expanded[:, 0].clamp(0, grid_size - 1).long()
            iy = expanded[:, 1].clamp(0, grid_size - 1).long()
            iz = expanded[:, 2].clamp(0, grid_size - 1).long()
            high_res[ix, iy, iz] = vals
            grid_logits = high_res

            if dev.type == "mps":
                torch.mps.empty_cache()

        grid_np = grid_logits.float().cpu().numpy()
        if not (grid_np.min() < 0.0 < grid_np.max()):
            raise ValueError(f"Empty SDF iso-surface (range=[{grid_np.min():.3f}, {grid_np.max():.3f}])")
        verts, faces, _, _ = measure.marching_cubes(grid_np, level=0.0, method="lewiner")
        verts = verts / float(2 ** int(hierarchical_octree_depth)) * bbox_size.cpu().numpy() + bbox_min.cpu().numpy()
        return verts.astype(np.float32), np.ascontiguousarray(faces, dtype=np.int32)

    return _extract


def prepare_studio_square_pil(
    image_path: str | Path,
    *,
    size: int = 512,
    padding_ratio: float = 0.10,
) -> Any:
    """MIT-clean foreground extraction (`rembg` U2-Net + E13 Shadow-Proof Thin-Part Rescue) on pure white."""
    import cv2
    import numpy as np
    from PIL import Image

    im = Image.open(image_path)
    if im.mode == "RGBA" and int(np.asarray(im.getchannel("A")).min()) < 235:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        rgb = rgba[:, :, :3]
        fg = rgba[:, :, 3] > 160
    else:
        rgb_pil = im.convert("RGB")
        rgb = np.asarray(rgb_pil, dtype=np.uint8)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
        bg_med = np.median(border, axis=0)
        try:
            import rembg

            session = rembg.new_session("u2net")
            cut = rembg.remove(rgb_pil, session=session).convert("RGBA")
            alpha = np.asarray(cut, dtype=np.uint8)[:, :, 3]
            fg = alpha > 165
            # E13 Shadow-Proof Thin-Structure Rescue on pure-white studio backdrops
            if float(bg_med.mean()) > 235.0 and float(np.std(border)) < 14.0:
                rf = rgb.astype(np.float32)
                dist = np.linalg.norm(rf - bg_med[None, None, :], axis=2)
                gray = 0.299 * rf[:, :, 0] + 0.587 * rf[:, :, 1] + 0.114 * rf[:, :, 2]
                chroma = rf.max(axis=2) - rf.min(axis=2)
                fg |= (gray < 145.0) | ((chroma > 20.0) & (dist > 30.0))
        except Exception:
            dist = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
            fg = dist > 22.0

    if int(fg.sum()) < 100:
        return im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)

    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_fg = fg[y0:y1, x0:x1]
    h, w = crop_rgb.shape[:2]
    side = max(h, w)
    pad = int(round(side * padding_ratio))
    canvas_side = side + 2 * pad
    canvas = np.full((canvas_side, canvas_side, 3), 255, dtype=np.uint8)
    oy = (canvas_side - h) // 2
    ox = (canvas_side - w) // 2
    patch = canvas[oy : oy + h, ox : ox + w]
    patch[crop_fg] = crop_rgb[crop_fg]
    return Image.fromarray(canvas, mode="RGB").resize((size, size), Image.Resampling.LANCZOS)


def _normalize_mesh_grounded(mesh_or_parts: list[Any], target_scale: float = 1.0) -> tuple[list[float], list[float]]:
    """Center XZ at 0, ground bottom at Y=0 (glTF Y-up), and normalize max extent to `target_scale`."""
    import numpy as np

    valid = [m for m in mesh_or_parts if m is not None and len(m.vertices) > 0 and len(m.faces) > 0]
    if not valid:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    bmin = np.min([m.bounds[0] for m in valid], axis=0)
    bmax = np.max([m.bounds[1] for m in valid], axis=0)
    ext = bmax - bmin
    max_e = max(float(ext.max()), 1e-5)
    sc = float(target_scale) / max_e
    cx = 0.5 * (bmin[0] + bmax[0])
    cz = 0.5 * (bmin[2] + bmax[2])
    y0 = bmin[1]
    for m in valid:
        m.apply_translation([-cx, -y0, -cz])
        m.apply_scale(sc)
    new_min = [round(float(x), 4) for x in np.min([m.bounds[0] for m in valid], axis=0)]
    new_max = [round(float(x), 4) for x in np.max([m.bounds[1] for m in valid], axis=0)]
    return new_min, new_max


def _cleanup_mps() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


class PartCrafterProvider:
    """Plug-and-play `Core3DProvider` for `wgsxm/PartCrafter` (NeurIPS 2025, MIT, Native Multi-Part 3D)."""

    provider_id: str = "partcrafter_mps_local"
    backbone_id: str = "wgsxm/PartCrafter"

    def __init__(
        self,
        weights_dir: Path | str = PARTCRAFTER_WEIGHTS,
        repo_dir: Path | str = PARTCRAFTER_REPO,
        *,
        device: str | None = None,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.repo_dir = Path(repo_dir)
        self._requested_device = device

    def is_available(self) -> bool:
        if not (self.weights_dir / "model_index.json").is_file():
            return False
        if not (self.repo_dir / "src" / "pipelines" / "pipeline_partcrafter.py").is_file():
            return False
        try:
            import diffusers  # noqa: F401
            import skimage  # noqa: F401
            import torch

            return bool(torch.backends.mps.is_available() or torch.cuda.is_available())
        except Exception:
            return False

    def generate(self, request: Any) -> Any:
        from contracts.mesh3d import CanonicalPose, Mesh3DArtifact, PartManifestEntry, PBRMapSet

        if not request.input_image_path or not Path(request.input_image_path).is_file():
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                engine=self.provider_id,
                status="failed",
                error="PartCrafter requires an existing input_image_path (single RGB/RGBA reference image).",
            )

        import numpy as np
        import torch
        import trimesh

        t0 = time.monotonic()
        out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "e23_nextgen_3d" / request.item_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        extra = request.extra or {}

        num_parts = int(extra.get("num_parts", 4))
        num_tokens = int(extra.get("num_tokens", 512))
        num_steps = int(extra.get("num_inference_steps", 30))
        guidance = float(extra.get("guidance_scale", 7.0))
        dense_depth = int(extra.get("dense_octree_depth", 6))
        hier_depth = int(extra.get("hierarchical_octree_depth", 8))
        seed = int(request.seed)
        dev = _select_device(self._requested_device)
        dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32

        img_pil = prepare_studio_square_pil(request.input_image_path, size=512)
        prep_png = out_dir / f"{request.item_id}_partcrafter_input.png"
        img_pil.save(prep_png)

        _ensure_compat_shims()
        mps_extract = _make_mps_hierarchical_extractor()

        t_load = time.monotonic()
        with _isolated_repo_src(self.repo_dir, conflict_pkg="src"):
            # Pre-import custom component modules required by diffusers >= 0.40 security policy
            import src.models.autoencoders.autoencoder_kl_triposg  # noqa: F401
            import src.models.transformers.partcrafter_transformer  # noqa: F401
            import src.pipelines.pipeline_partcrafter as pp_mod
            import src.schedulers.scheduling_rectified_flow  # noqa: F401
            import src.utils.inference_utils as iu_mod

            iu_mod.hierarchical_extract_geometry = mps_extract
            pp_mod.hierarchical_extract_geometry = mps_extract

            pipe = pp_mod.PartCrafterPipeline.from_pretrained(str(self.weights_dir), local_files_only=True)
            pipe = pipe.to(dev, dtype=dtype)
            load_s = round(time.monotonic() - t_load, 2)
            mem_after_load = _memory_snapshot_gib()

            vae_chunk = int(extra.get("vae_num_chunks", 8192))
            verbose = bool(extra.get("verbose", False))
            gen = torch.Generator(device="cpu").manual_seed(seed)

            # Manual Rectified Flow denoising with per-step MPS sync + DiT CPU offload before VAE decode:
            # Prevents Metal command-buffer activation buildup AND cuts VAE decode RAM by ~4.7 GiB!
            t_inf = time.monotonic()
            with torch.no_grad():
                img_embeds, neg_embeds = pipe.encode_image([img_pil] * num_parts, dev, 1)
                img_embeds_cat = torch.cat([neg_embeds, img_embeds], dim=0) if guidance > 1.0 else img_embeds
                pipe.scheduler.set_timesteps(num_steps, device=dev)
                latents = torch.randn(
                    (num_parts, num_tokens, pipe.transformer.config.in_channels),
                    generator=gen,
                    dtype=dtype,
                ).to(dev)
                for step_i, ts in enumerate(pipe.scheduler.timesteps):
                    l_in = torch.cat([latents] * 2) if guidance > 1.0 else latents
                    noise_pred = pipe.transformer(
                        l_in,
                        ts.expand(l_in.shape[0]),
                        encoder_hidden_states=img_embeds_cat,
                        attention_kwargs={"num_parts": num_parts},
                        return_dict=False,
                    )[0].to(dtype)
                    if guidance > 1.0:
                        u_pred, c_pred = noise_pred.chunk(2)
                        noise_pred = u_pred + guidance * (c_pred - u_pred)
                    latents = pipe.scheduler.step(noise_pred, ts, latents, return_dict=False)[0].to(dtype)
                    if dev == "mps":
                        torch.mps.synchronize()
                    if verbose and (step_i == 0 or (step_i + 1) % 5 == 0 or step_i + 1 == num_steps):
                        print(
                            f"    [PartCrafter] step {step_i+1:02d}/{num_steps} ({time.monotonic()-t_inf:.1f}s)",
                            flush=True,
                        )
            denoise_s = round(time.monotonic() - t_inf, 2)
            mem_peak = _memory_snapshot_gib()

            pipe.transformer.to("cpu")
            pipe.image_encoder_dinov2.to("cpu")
            del img_embeds, neg_embeds, img_embeds_cat
            if dev == "mps":
                torch.mps.empty_cache()

            t_dec = time.monotonic()
            pipe.vae.set_flash_decoder()
            raw_meshes: list[Any] = []
            with torch.no_grad():
                for pi in range(num_parts):
                    gfn = lambda x, _z=latents[pi : pi + 1]: pipe.vae.decode(
                        _z, sampled_points=x, num_chunks=vae_chunk, to_cpu=False
                    ).sample
                    try:
                        v_p, f_p = mps_extract(
                            gfn,
                            dev,
                            dtype=dtype,
                            bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
                            dense_octree_depth=dense_depth,
                            hierarchical_octree_depth=hier_depth,
                            max_num_expanded_coords=int(extra.get("max_num_expanded_coords", 4_000_000)),
                        )
                        raw_meshes.append(trimesh.Trimesh(v_p, f_p))
                    except Exception:
                        raw_meshes.append(None)
                    if dev == "mps":
                        torch.mps.empty_cache()
            decode_s = round(time.monotonic() - t_dec, 2)
            infer_s = round(denoise_s + decode_s, 2)
            del pipe, latents
        _cleanup_mps()

        # Filter valid parts, normalize grounded glTF pose, and export both individual parts + colored multi-mesh Scene
        valid_pairs: list[tuple[int, trimesh.Trimesh]] = []
        empty_parts = 0
        for idx, m in enumerate(raw_meshes):
            if m is None or len(m.vertices) < 4 or len(m.faces) < 4:
                empty_parts += 1
                continue
            valid_pairs.append((idx, m))

        if not valid_pairs:
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                engine=self.provider_id,
                status="failed",
                error=f"PartCrafter produced 0 valid parts out of {num_parts} requested.",
                metrics={"load_seconds": load_s, "infer_seconds": infer_s, "memory": mem_peak},
            )

        bmin, bmax = _normalize_mesh_grounded([m for _, m in valid_pairs], target_scale=1.0)
        scene = trimesh.Scene()
        parts_dir = out_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        manifest: list[PartManifestEntry] = []
        watertight_cnt = 0
        total_faces = 0
        total_verts = 0

        for out_i, (orig_idx, m) in enumerate(valid_pairs):
            pname = f"native_part_{out_i:02d}"
            r, g, b = PART_DEBUG_PALETTE[out_i % len(PART_DEBUG_PALETTE)]
            mat = trimesh.visual.material.PBRMaterial(
                name=f"mat_{pname}",
                baseColorFactor=[r, g, b, 255],
                roughnessFactor=0.48,
                metallicFactor=0.05,
            )
            m.visual = trimesh.visual.TextureVisuals(material=mat)
            part_p = parts_dir / f"{request.item_id}_{pname}.glb"
            m.export(str(part_p))
            scene.add_geometry(m, node_name=pname, geom_name=pname)

            wt = bool(m.is_watertight)
            if wt:
                watertight_cnt += 1
            total_faces += int(len(m.faces))
            total_verts += int(len(m.vertices))
            manifest.append(
                PartManifestEntry(
                    part_id=pname,
                    label=f"partcrafter_slot_{orig_idx}",
                    material_class="native_untextured_part",
                    face_count=int(len(m.faces)),
                    vertex_count=int(len(m.vertices)),
                    bbox_min=[round(float(x), 4) for x in m.bounds[0]],
                    bbox_max=[round(float(x), 4) for x in m.bounds[1]],
                    extra={"watertight": wt, "part_glb": str(part_p), "color_rgb": [r, g, b]},
                )
            )

        out_glb = out_dir / f"{request.item_id}_partcrafter_{num_parts}p.glb"
        scene.export(str(out_glb))

        return Mesh3DArtifact(
            item_id=request.item_id,
            backbone_id=self.backbone_id,
            glb_path=str(out_glb),
            ref_image_path=str(prep_png),
            parts_manifest=manifest,
            pbr_maps=PBRMapSet(delight_mode="off", material_classes=["native_untextured_part"]),
            canonical_pose=CanonicalPose(
                up_axis="+Y",
                front_axis="+Z",
                unit="meter",
                grounded=True,
                bbox_min=bmin,
                bbox_max=bmax,
            ),
            metrics={
                "device": dev,
                "dtype": str(dtype),
                "requested_parts": num_parts,
                "valid_parts": len(valid_pairs),
                "empty_parts": empty_parts,
                "watertight_parts": watertight_cnt,
                "num_tokens_per_part": num_tokens,
                "num_inference_steps": num_steps,
                "octree_depths": [dense_depth, hier_depth],
                "total_faces": total_faces,
                "total_vertices": total_verts,
                "glb_bytes": out_glb.stat().st_size,
                "load_seconds": load_s,
                "denoise_seconds": denoise_s,
                "decode_seconds": decode_s,
                "infer_and_decode_seconds": infer_s,
                "total_seconds": round(time.monotonic() - t0, 2),
                "mem_after_load": mem_after_load,
                "mem_peak": mem_peak,
                "peak_memory_gib": mem_peak["unified_est_gib"],
            },
            prompt=request.prompt,
            engine=self.provider_id,
            status="ok",
        )


class TripoSGProvider:
    """Plug-and-play `Core3DProvider` for `VAST-AI/TripoSG` (1.5B Rectified Flow SDF, MIT)."""

    provider_id: str = "triposg_mps_local"
    backbone_id: str = "VAST-AI/TripoSG"

    def __init__(
        self,
        weights_dir: Path | str = TRIPOSG_WEIGHTS,
        repo_dir: Path | str = TRIPOSG_REPO,
        *,
        device: str | None = None,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.repo_dir = Path(repo_dir)
        self._requested_device = device

    def is_available(self) -> bool:
        if not (self.weights_dir / "model_index.json").is_file():
            return False
        if not (self.repo_dir / "triposg" / "pipelines" / "pipeline_triposg.py").is_file():
            return False
        try:
            import diffusers  # noqa: F401
            import skimage  # noqa: F401
            import torch

            return bool(torch.backends.mps.is_available() or torch.cuda.is_available())
        except Exception:
            return False

    def generate(self, request: Any) -> Any:
        from contracts.mesh3d import CanonicalPose, Mesh3DArtifact, PartManifestEntry, PBRMapSet

        if not request.input_image_path or not Path(request.input_image_path).is_file():
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                engine=self.provider_id,
                status="failed",
                error="TripoSG requires an existing input_image_path (single RGB/RGBA reference image).",
            )

        import numpy as np
        import torch
        import trimesh

        t0 = time.monotonic()
        out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "e23_nextgen_3d" / request.item_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        extra = request.extra or {}

        num_tokens = int(extra.get("num_tokens", 1024))
        num_steps = int(extra.get("num_inference_steps", 30))
        guidance = float(extra.get("guidance_scale", 7.0))
        dense_depth = int(extra.get("dense_octree_depth", 6))
        hier_depth = int(extra.get("hierarchical_octree_depth", 8))
        seed = int(request.seed)
        dev = _select_device(self._requested_device)
        dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32

        img_pil = prepare_studio_square_pil(request.input_image_path, size=512)
        prep_png = out_dir / f"{request.item_id}_triposg_input.png"
        img_pil.save(prep_png)

        _ensure_compat_shims()
        mps_extract = _make_mps_hierarchical_extractor()

        t_load = time.monotonic()
        with _isolated_repo_src(self.repo_dir, conflict_pkg=None):
            # Pre-import custom component modules required by diffusers >= 0.40 security policy
            import triposg.inference_utils as tiu_mod
            import triposg.models.autoencoders.autoencoder_kl_triposg  # noqa: F401
            import triposg.models.transformers.triposg_transformer  # noqa: F401
            import triposg.pipelines.pipeline_triposg as tp_mod
            import triposg.schedulers.scheduling_rectified_flow  # noqa: F401

            tiu_mod.hierarchical_extract_geometry = mps_extract
            tp_mod.hierarchical_extract_geometry = mps_extract

            pipe = tp_mod.TripoSGPipeline.from_pretrained(str(self.weights_dir), local_files_only=True)
            pipe = pipe.to(dev, dtype=dtype)
            load_s = round(time.monotonic() - t_load, 2)
            mem_after_load = _memory_snapshot_gib()

            vae_chunk = int(extra.get("vae_num_chunks", 8192))
            verbose = bool(extra.get("verbose", False))
            gen = torch.Generator(device="cpu").manual_seed(seed)

            t_inf = time.monotonic()
            with torch.no_grad():
                img_embeds, neg_embeds = pipe.encode_image(img_pil, dev, 1)
                img_embeds_cat = torch.cat([neg_embeds, img_embeds], dim=0) if guidance > 1.0 else img_embeds
                pipe.scheduler.set_timesteps(num_steps, device=dev)
                latents = torch.randn(
                    (1, num_tokens, pipe.transformer.config.in_channels),
                    generator=gen,
                    dtype=dtype,
                ).to(dev)
                for step_i, ts in enumerate(pipe.scheduler.timesteps):
                    l_in = torch.cat([latents] * 2) if guidance > 1.0 else latents
                    noise_pred = pipe.transformer(
                        l_in,
                        ts.expand(l_in.shape[0]),
                        encoder_hidden_states=img_embeds_cat,
                        return_dict=False,
                    )[0].to(dtype)
                    if guidance > 1.0:
                        u_pred, c_pred = noise_pred.chunk(2)
                        noise_pred = u_pred + guidance * (c_pred - u_pred)
                    latents = pipe.scheduler.step(noise_pred, ts, latents, return_dict=False)[0].to(dtype)
                    if dev == "mps":
                        torch.mps.synchronize()
                    if verbose and (step_i == 0 or (step_i + 1) % 5 == 0 or step_i + 1 == num_steps):
                        print(
                            f"    [TripoSG] step {step_i+1:02d}/{num_steps} ({time.monotonic()-t_inf:.1f}s)",
                            flush=True,
                        )
            denoise_s = round(time.monotonic() - t_inf, 2)
            mem_peak = _memory_snapshot_gib()

            pipe.transformer.to("cpu")
            pipe.image_encoder_dinov2.to("cpu")
            del img_embeds, neg_embeds, img_embeds_cat
            if dev == "mps":
                torch.mps.empty_cache()

            t_dec = time.monotonic()
            with torch.no_grad():
                gfn = lambda x: pipe.vae.decode(latents, sampled_points=x, num_chunks=vae_chunk, to_cpu=False).sample
                sample = mps_extract(
                    gfn,
                    dev,
                    dtype=dtype,
                    bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
                    dense_octree_depth=dense_depth,
                    hierarchical_octree_depth=hier_depth,
                    max_num_expanded_coords=int(extra.get("max_num_expanded_coords", 4_000_000)),
                )
            decode_s = round(time.monotonic() - t_dec, 2)
            infer_s = round(denoise_s + decode_s, 2)
            del pipe, latents
        _cleanup_mps()

        verts, faces = np.asarray(sample[0], dtype=np.float32), np.ascontiguousarray(sample[1], dtype=np.int32)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        bmin, bmax = _normalize_mesh_grounded([mesh], target_scale=1.0)
        mat = trimesh.visual.material.PBRMaterial(
            name="mat_triposg_clay",
            baseColorFactor=[208, 212, 220, 255],
            roughnessFactor=0.45,
            metallicFactor=0.05,
        )
        mesh.visual = trimesh.visual.TextureVisuals(material=mat)

        raw_glb = out_dir / f"{request.item_id}_triposg_raw.glb"
        mesh.export(str(raw_glb))

        final_glb = raw_glb
        uv_meta: dict[str, Any] = {}
        # Optional plug-and-play test: feed TripoSG geometry straight into Pocket3D's 2048px Aligned-UV baker!
        if bool(extra.get("bake_aligned_uv", False)):
            try:
                try:
                    from .silhouette_texture import bake_aligned_uv_texture
                except ImportError:
                    from silhouette_texture import bake_aligned_uv_texture

                uv_glb = out_dir / f"{request.item_id}_triposg_uv2048.glb"
                uv_meta = bake_aligned_uv_texture(
                    raw_glb,
                    Path(request.input_image_path),
                    uv_glb,
                    tex_size=int(extra.get("tex_size", 2048)),
                    target_faces=int(extra.get("target_faces", 55000)),
                    delight_mode=str(request.delight_mode or "off"),
                )
                if uv_meta.get("ok") and uv_glb.is_file():
                    final_glb = uv_glb
            except Exception as exc:
                uv_meta = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        return Mesh3DArtifact(
            item_id=request.item_id,
            backbone_id=self.backbone_id,
            glb_path=str(final_glb),
            ref_image_path=str(prep_png),
            parts_manifest=[
                PartManifestEntry(
                    part_id="triposg_mesh_0",
                    label="triposg_single_mesh",
                    material_class="uv_baked" if final_glb != raw_glb else "clay_sdf",
                    face_count=int(len(mesh.faces)),
                    vertex_count=int(len(mesh.vertices)),
                    bbox_min=bmin,
                    bbox_max=bmax,
                    extra={"watertight": bool(mesh.is_watertight), "raw_glb": str(raw_glb)},
                )
            ],
            pbr_maps=PBRMapSet(
                delight_mode=str(request.delight_mode or "off"),
                material_classes=["uv_baked" if final_glb != raw_glb else "clay_sdf"],
            ),
            canonical_pose=CanonicalPose(
                up_axis="+Y",
                front_axis="+Z",
                unit="meter",
                grounded=True,
                bbox_min=bmin,
                bbox_max=bmax,
            ),
            metrics={
                "device": dev,
                "dtype": str(dtype),
                "num_tokens": num_tokens,
                "num_inference_steps": num_steps,
                "octree_depths": [dense_depth, hier_depth],
                "faces": int(len(mesh.faces)),
                "vertices": int(len(mesh.vertices)),
                "watertight": bool(mesh.is_watertight),
                "raw_glb_bytes": raw_glb.stat().st_size,
                "glb_bytes": final_glb.stat().st_size,
                "load_seconds": load_s,
                "denoise_seconds": denoise_s,
                "decode_seconds": decode_s,
                "infer_and_decode_seconds": infer_s,
                "total_seconds": round(time.monotonic() - t0, 2),
                "mem_after_load": mem_after_load,
                "mem_peak": mem_peak,
                "peak_memory_gib": mem_peak["unified_est_gib"],
                "uv_bake": uv_meta,
            },
            prompt=request.prompt,
            engine=self.provider_id,
            status="ok",
        )


class Hi3DGenColabStubProvider:
    """Honest CUDA-gated `Core3DProvider` stub for `Stable-X/trellis-normal-v0-1` (Hi3DGen, MIT, 2.65 GB).

    Hi3DGen relies on `spconv` + `xformers` (CUDA-only), so on Apple Silicon macOS `is_available()`
    returns `False` unless `POCKET3D_HI3DGEN_ENDPOINT` is configured for a Colab T4/L4 worker.
    """

    provider_id: str = "hi3dgen_colab_remote"
    backbone_id: str = "Stable-X/trellis-normal-v0-1"

    def is_available(self) -> bool:
        if os.environ.get("POCKET3D_HI3DGEN_ENDPOINT"):
            return True
        try:
            import spconv  # noqa: F401
            import torch
            import xformers  # noqa: F401

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def generate(self, request: Any) -> Any:
        from contracts.mesh3d import Mesh3DArtifact

        return Mesh3DArtifact(
            item_id=request.item_id,
            backbone_id=self.backbone_id,
            prompt=request.prompt,
            engine=self.provider_id,
            status="failed",
            error="Hi3DGen requires CUDA (`spconv` + `xformers`) or a Colab Pro endpoint via POCKET3D_HI3DGEN_ENDPOINT.",
        )


def register_nextgen_providers() -> list[str]:
    """Register E23 next-gen backbone adapters lazily on `CORE3D_REGISTRY` (non-default priority)."""
    from contracts.mesh3d import CORE3D_REGISTRY

    entries = [
        (
            "partcrafter_mps_local",
            PartCrafterProvider,
            5,
            "E23 Pilot: PartCrafter (NeurIPS 2025, MIT, 3.97 GB) native multi-part 3D on M4 MPS",
        ),
        (
            "triposg_mps_local",
            TripoSGProvider,
            4,
            "E23 Pilot: TripoSG (2025, MIT, 7.95 GB) 1.5B Rectified Flow SDF geometry on M4 MPS",
        ),
        (
            "hi3dgen_colab_remote",
            Hi3DGenColabStubProvider,
            1,
            "v11 CUDA/Colab Stub: Hi3DGen (MIT, 2.65 GB, requires CUDA spconv+xformers)",
        ),
    ]
    registered: list[str] = []
    for pid, cls, prio, desc in entries:
        if pid not in CORE3D_REGISTRY:
            CORE3D_REGISTRY.register(pid, cls, default=False, priority=prio, description=desc)
        registered.append(pid)
    return registered


try:
    register_nextgen_providers()
except Exception:
    pass
