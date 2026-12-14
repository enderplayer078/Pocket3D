"""Zero-Dependency Safe Parser for SuperFit Precomputed Primitive Assemblies (CC BY-NC 4.0).

Academic Attribution (see docs/REFERENCES_AND_CREDITS.md):
  Aditya Ganeshan, Matheus Gadelha, Thibault Groueix, Zhiqin Chen, Siddhartha Chaudhuri,
  Vladimir G. Kim, Wang Yifan, Daniel Ritchie (Brown Univ. & Adobe Research).
  "Residual Primitive Fitting of 3D Shapes with SuperFrusta", CVPR 2026 (Oral & Award Candidate).
  Dataset: https://huggingface.co/datasets/bardofcodes/superfit-primitive-assemblies (CC BY-NC 4.0 —
  used strictly for non-commercial university coursework & academic research).

Converts SuperFit's serialized `primitive_assembly.pkl` (Toys4K 105 categories) and
`primitive_assembly.pkl_textured.pkl` (PartObjaverse-Tiny 200 full-color objects) directly into
clean-room PocketVoxel v7 Python code (`v.superfrustum(...)`, `sym=True`) WITHOUT installing any
proprietary runtime!
"""
from __future__ import annotations

import ast
import io
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class _StubSymbol:
    """Safe pickle stub capturing sympy.Symbol name & state without importing sympy/geolipi."""

    def __new__(cls, *args: Any, **kwargs: Any) -> "_StubSymbol":
        obj = super().__new__(cls)
        obj._init_args = args
        obj._init_kwargs = kwargs
        obj._state = None
        return obj

    def __setstate__(self, state: Any) -> None:
        self._state = state

    @property
    def sym_name(self) -> str:
        if self._init_args and isinstance(self._init_args[0], str):
            return self._init_args[0]
        if isinstance(self._state, dict) and "name" in self._state:
            return str(self._state["name"])
        return ""


_STUB_CACHE: dict[str, type] = {}


class _SafeSuperFitUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if any(module.startswith(p) for p in ("superfit", "sysl", "geolipi", "sympy")):
            key = f"{module}.{name}"
            if key not in _STUB_CACHE:
                _STUB_CACHE[key] = type(name, (_StubSymbol,), {"_full_name": key})
            return _STUB_CACHE[key]
        return super().find_class(module, name)


def safe_load_superfit_pickle(pkl_path: str | Path) -> dict[str, Any]:
    """Load a SuperFit pickle safely onto CPU without requiring SuperFit/SySL/CUDA installed."""
    orig_loader = torch.storage._load_from_bytes
    try:
        torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        with Path(pkl_path).open("rb") as fh:
            return _SafeSuperFitUnpickler(fh).load()
    finally:
        torch.storage._load_from_bytes = orig_loader


# Axis permutation matrices matching SuperFrustum{Y,Z,X} local coordinate conventions:
#   SuperFrustumY: identity (taper along local Z)
#   SuperFrustumZ: p_sf = (p.y, p.z, p.x) -> local_p = P_Z @ p_sf where P_Z maps sf-Z -> local-X, etc.
#   SuperFrustumX: p_sf = (p.z, p.x, p.y)
_PERM_Y = np.eye(3, dtype=np.float32)
# If p_sf = M @ p_local, then p_local = M.T @ p_sf, so R_eff = R_world @ M.T!
# SuperFrustumZ: p_sf = [p_y, p_z, p_x] -> M_Z = [[0,1,0],[0,0,1],[1,0,0]], M_Z.T = [[0,0,1],[1,0,0],[0,1,0]]
_PERM_Z_T = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
# SuperFrustumX: p_sf = [p_z, p_x, p_y] -> M_X = [[0,0,1],[1,0,0],[0,1,0]], M_X.T = [[0,1,0],[0,0,1],[1,0,0]]
_PERM_X_T = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)


def _eval_ast_val(node: ast.AST, sym_lookup: dict[str, np.ndarray]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str) and node.value in sym_lookup:
            return sym_lookup[node.value]
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_ast_val(node.operand, sym_lookup)
        return -v
    if isinstance(node, (ast.Tuple, ast.List)):
        return np.array([float(_eval_ast_val(el, sym_lookup)) for el in node.elts], dtype=np.float32)
    return None


def _extract_rgb_from_grid(tex_tensor: np.ndarray) -> str:
    """Extract unbiased dominant sRGB hex color from a SuperFit SphericalRGBGrid3D (H, W, 3) float [0,1] tensor.
    Per SuperFit `reconf_sp_rgb`: values are clamped directly to [0.0, 1.0] sRGB.
    """
    arr = np.asarray(tex_tensor, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        h = arr.shape[0]
        # Sample central equator band (avoids polar UV pinch) and clamp to [0, 1] sRGB directly
        band = np.clip(arr[h // 5 : (4 * h) // 5, :, :].reshape(-1, 3), 0.0, 1.0)
        # Unbiased median preserves true dark blacks, whites, and vivid colors without hue bias!
        rgb = np.median(band, axis=0)
        c = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        return f"#{int(c[0]):02X}{int(c[1]):02X}{int(c[2]):02X}"
    if arr.size >= 3:
        v = np.clip(arr.ravel()[:3], 0.0, 1.0)
        c = np.clip(np.rint(v * 255.0), 0, 255).astype(np.uint8)
        return f"#{int(c[0]):02X}{int(c[1]):02X}{int(c[2]):02X}"
    return "#B0B4BC"


def _parse_expr_primitives(expr_str: str, sym_lookup: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Parse SuperFit `expr_str` AST into a flat list of world-space SuperFrustum records."""
    tree = ast.parse(expr_str, mode="eval").body
    found: list[dict[str, Any]] = []

    def walk(node: ast.AST, trans: np.ndarray, rot_mat: np.ndarray, color_hex: str | None) -> None:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return
        fn = node.func.id
        if fn in ("SmoothUnion", "Union", "PrimitiveMarker", "StochasticPrimitive", "VarAxisCombine"):
            for arg in node.args:
                if isinstance(arg, ast.Call):
                    walk(arg, trans, rot_mat, color_hex)
            return
        if fn == "Translate3D" and len(node.args) >= 2:
            t_vec = _eval_ast_val(node.args[1], sym_lookup)
            t_new = trans + (rot_mat @ np.asarray(t_vec, dtype=np.float32).ravel()[:3])
            walk(node.args[0], t_new, rot_mat, color_hex)
            return
        if fn == "AxisAngleRotate3D" and len(node.args) >= 2:
            aa = np.asarray(_eval_ast_val(node.args[1], sym_lookup), dtype=np.float32).ravel()[:3]
            # CRITICAL: SuperFit SDF evaluates p_local = R(aa) @ (p_world - t).
            # Therefore the local-to-world rotation matrix is R(aa).T = Rotation.from_rotvec(-aa)!
            R_l2w = Rotation.from_rotvec(aa).as_matrix().T.astype(np.float32)
            walk(node.args[0], trans, rot_mat @ R_l2w, color_hex)
            return
        if fn.startswith("MatSolid") and len(node.args) >= 2:
            # Extract color from second arg (SphericalRGBGrid3D or constant color)
            mat_node = node.args[1]
            c_hex = color_hex
            if isinstance(mat_node, ast.Call) and len(mat_node.args) >= 1:
                tex = _eval_ast_val(mat_node.args[0], sym_lookup)
                if isinstance(tex, np.ndarray):
                    c_hex = _extract_rgb_from_grid(tex)
            else:
                v = _eval_ast_val(mat_node, sym_lookup)
                if isinstance(v, np.ndarray):
                    c_hex = _extract_rgb_from_grid(v)
            walk(node.args[0], trans, rot_mat, c_hex)
            return
        if fn in ("SuperFrustumY", "SuperFrustumZ", "SuperFrustumX", "SuperFrustum", "VarAxisSF", "SolidSF"):
            # Args: (size[3], roundness[1], dilate_3d[1], taper_scale[1], bulge[1], onion[1], [axis_logits[3]])
            vals = [_eval_ast_val(a, sym_lookup) for a in node.args]
            sz = np.asarray(vals[0], dtype=np.float32).ravel()[:3]
            rnd = float(np.asarray(vals[1]).ravel()[0]) if len(vals) > 1 and vals[1] is not None else 0.25
            dil = float(np.asarray(vals[2]).ravel()[0]) if len(vals) > 2 and vals[2] is not None else 0.0
            tap = float(np.asarray(vals[3]).ravel()[0]) if len(vals) > 3 and vals[3] is not None else 1.0
            blg = float(np.asarray(vals[4]).ravel()[0]) if len(vals) > 4 and vals[4] is not None else 0.0

            # Resolve VarAxisSF axis logits: {0: xyz (Y), 1: yzx (Z), 2: zxy (X)}
            axis_fn = fn
            if fn in ("VarAxisSF", "SolidSF") and len(vals) > 6 and vals[6] is not None:
                logits = np.asarray(vals[6], dtype=np.float32).ravel()[:3]
                if len(logits) == 3:
                    axis_idx = int(np.argmax(logits))
                    axis_fn = ("SuperFrustumY", "SuperFrustumZ", "SuperFrustumX")[axis_idx]

            # Effective full size including 3D dilation + tiny SmoothUnion contact bridge (+0.024)
            sz_eff = np.maximum(sz + 2.0 * max(dil, 0.0) + 0.024, 0.03)
            if axis_fn == "SuperFrustumZ":
                sz_perm = np.array([sz_eff[1], sz_eff[2], sz_eff[0]], dtype=np.float32)
                R_eff = rot_mat @ _PERM_Z_T
            elif axis_fn == "SuperFrustumX":
                sz_perm = np.array([sz_eff[2], sz_eff[0], sz_eff[1]], dtype=np.float32)
                R_eff = rot_mat @ _PERM_X_T
            else:
                sz_perm = sz_eff
                R_eff = rot_mat @ _PERM_Y

            found.append({
                "trans": trans.copy(),
                "R": R_eff.copy(),
                "size": sz_perm.copy(),
                "roundness": float(np.clip(rnd, 0.0, 1.0)),
                "taper": float(np.clip(tap, 0.08, 2.2)),
                "bend": float(np.clip(blg * 0.75, -0.95, 0.95)),
                "color": color_hex or "#C8CCD4",
            })

    walk(tree, np.zeros(3, dtype=np.float32), np.eye(3, dtype=np.float32), None)
    return found


def _build_sym_lookup(expr_dict: dict[str, Any]) -> dict[str, np.ndarray]:
    """Map 'tensor_...' symbol names in `expr_str` to their numpy tensor arrays."""
    stm = expr_dict.get("symbol_tensor_map", {})
    if not stm:
        return {}
    # Extract ordered 'tensor_...' tokens from expr_str in case stub symbol names weren't stored
    import re
    expr_str = expr_dict["expr_str"]
    ordered_names = []
    seen = set()
    for m in re.finditer(r"'(tensor_\d+)'", expr_str):
        nm = m.group(1)
        if nm not in seen:
            seen.add(nm)
            ordered_names.append(nm)

    lookup: dict[str, np.ndarray] = {}
    items = list(stm.items())
    # First try direct sym_name attribute
    for k, v in items:
        nm = getattr(k, "sym_name", "")
        if nm and isinstance(v, torch.Tensor):
            lookup[nm] = v.detach().cpu().float().numpy()
    # If stub lost symbol name (pickle protocol 4 state), match in exact deterministic insertion order!
    if len(lookup) == 0 and len(ordered_names) == len(items):
        for nm, (_, v) in zip(ordered_names, items):
            if isinstance(v, torch.Tensor):
                lookup[nm] = v.detach().cpu().float().numpy()
    return lookup


# Complete 105-category realistic stylized multi-part palettes for untextured Toys4K assemblies
_CATEGORY_PALETTES: dict[str, list[str]] = {
    "airplane": ["#E8ECF2", "#D93E3E", "#2C5AA0", "#2A2D34", "#98A4B3"],
    "apple": ["#D63232", "#4E9A48", "#6B4226", "#E85648", "#3B7A38"],
    "banana": ["#F2CE3A", "#E2B422", "#6E4C28", "#F7DF6A", "#4A3218"],
    "bicycle": ["#C83838", "#2B2F36", "#B8C2CE", "#4A5260", "#D99238"],
    "boat": ["#E8ECF2", "#2C5AA0", "#A66A3E", "#C83E38", "#3B424E"],
    "bottle": ["#3C8C68", "#E6D8BE", "#8C5832", "#58A882", "#D4B888"],
    "bowl": ["#D87246", "#F2E6D4", "#B8522E", "#4A7A8C", "#E8C89E"],
    "bread": ["#C98842", "#E8C488", "#9C5E28", "#F2DDB4", "#7A481E"],
    "bunny": ["#EFE8DF", "#F2A8B4", "#D8CFC4", "#23232A", "#E88C9C"],
    "bus": ["#E8B02E", "#2B303A", "#D8DCE4", "#C83E38", "#6898C4"],
    "butterfly": ["#E87430", "#2A2428", "#F2C438", "#4CA0D8", "#9E4CC8"],
    "cake": ["#F5E6D3", "#E86A8C", "#6E3E26", "#F7C844", "#FFFFFF"],
    "candy": ["#E84C78", "#F2C844", "#4CA8D8", "#F7F3EC", "#7CC858"],
    "cat": ["#E8833A", "#F5DEC3", "#D46A28", "#222228", "#F2A0A0"],
    "chair": ["#A87446", "#855832", "#C99A6B", "#3A3E48", "#5C3D22"],
    "chess_piece": ["#E8DFCE", "#4A3E36", "#C8B89E", "#2B2420", "#D4A84C"],
    "chicken": ["#F2EAE0", "#D93E38", "#E89C2E", "#E0D4C4", "#23232A"],
    "closet": ["#9A6B42", "#7A5230", "#C4986A", "#4A3A2C", "#D4B058"],
    "cookie": ["#C88C4A", "#4A2E1B", "#DFAC6E", "#8C5A2B", "#623E24"],
    "cow": ["#F4F2EE", "#28282E", "#E8A4AE", "#C8B094", "#3E3E46"],
    "crab": ["#D94432", "#E86E4A", "#B22E22", "#F2C29B", "#23232A"],
    "cup": ["#4C8AA8", "#F2ECE2", "#386C88", "#D4B892", "#2C3540"],
    "cupcake": ["#E8749A", "#C88A52", "#F5E8D8", "#D93E48", "#F2C844"],
    "deer_moose": ["#9C6B3E", "#C99A6B", "#5C3D22", "#E8D5BA", "#2A2420"],
    "dinosaur": ["#4C9A4A", "#7EC262", "#E6D28B", "#2E6932", "#D97B38"],
    "dog": ["#C98A4B", "#F0DEC2", "#6E4726", "#23232A", "#D94A4A"],
    "dolphin": ["#5A8AB4", "#DCE8F2", "#3E6B94", "#7AA6CC", "#242A32"],
    "donut": ["#D99252", "#E86C98", "#6E3E26", "#F2D24A", "#F7EFE4"],
    "dragon": ["#C83838", "#E8A238", "#7A1F24", "#F2DFB0", "#2A2A32"],
    "drum": ["#C83E38", "#F2EAE0", "#D4A848", "#3A3E48", "#8C5832"],
    "elephant": ["#8A94A2", "#A8B2BF", "#F2EBD9", "#646E7A", "#C4989E"],
    "fan": ["#4C789C", "#D8DEE6", "#2E3642", "#88A8C4", "#586270"],
    "fish": ["#E87A2E", "#F5D042", "#3888C8", "#F7F7FA", "#232328"],
    "flower": ["#E05882", "#4BA04C", "#F2C838", "#C86B3C", "#78C268"],
    "fox": ["#E06624", "#F7F3EC", "#302824", "#B84A18", "#222228"],
    "fridge": ["#DCE2EA", "#B8C4D2", "#4A5462", "#7898B8", "#94A2B2"],
    "frog": ["#4BA64A", "#A8D96C", "#E8DC82", "#2B6B2E", "#232328"],
    "giraffe": ["#E8B648", "#8C5226", "#F2D88A", "#6B3C1A", "#2A2420"],
    "glass": ["#8CC2DC", "#D8EEF7", "#5894B4", "#B0D8EB", "#3E6E8A"],
    "guitar": ["#C96E2E", "#4A2C18", "#F2E2C4", "#D4B052", "#232328"],
    "hammer": ["#A67446", "#5C6470", "#383E46", "#7A5230", "#B8C0CC"],
    "hat": ["#48628A", "#C84B3E", "#E8D5B0", "#2C3545", "#D4A038"],
    "helicopter": ["#3E6B48", "#2B2F36", "#E6A82E", "#A4C2D8", "#4A525D"],
    "helmet": ["#C83838", "#2B303A", "#D4DCE6", "#E8B038", "#4A5260"],
    "horse": ["#8B542E", "#52311A", "#C48A5A", "#26201D", "#E6D2B8"],
    "ice_cream": ["#D99B58", "#F288A4", "#F7EFE0", "#6B3E26", "#D93E48"],
    "key": ["#D8AE48", "#B68C2E", "#E8CA74", "#8C681E", "#5A4418"],
    "keyboard": ["#2E333C", "#DCE2EA", "#4A5260", "#E87A38", "#687280"],
    "ladder": ["#B27C48", "#8C5E32", "#C99A6A", "#5C3E22", "#78828E"],
    "laptop": ["#5A6472", "#22262E", "#B8C2CE", "#4A88C4", "#383E48"],
    "lion": ["#E0A240", "#9E5620", "#F2D49B", "#6B3814", "#242228"],
    "lizard": ["#58A448", "#88C858", "#D8C85A", "#387432", "#262A24"],
    "microwave": ["#D4DCE6", "#262A32", "#586270", "#4A88B8", "#94A0AE"],
    "monitor": ["#2A2F38", "#4888C4", "#586270", "#B8C4D2", "#1C2028"],
    "monkey": ["#8C5832", "#DFB88C", "#5E381E", "#C89464", "#24201E"],
    "motorcycle": ["#D63232", "#22242A", "#B8C0CC", "#3A3E48", "#E8B038"],
    "mouse": ["#9A9EA8", "#F2A8B4", "#787C86", "#D8DCE4", "#23232A"],
    "mug": ["#3E7C8C", "#F4EEE4", "#5C3A24", "#C88A4A", "#2C5A68"],
    "mushroom": ["#D93838", "#F5ECD8", "#E8DFC8", "#B52828", "#C4B49A"],
    "octopus": ["#C85496", "#E07AB2", "#94356E", "#F2C6DC", "#222228"],
    "orange": ["#EE8022", "#4E9A48", "#D46418", "#68B258", "#6E4A28"],
    "panda": ["#F5F5F7", "#1F2026", "#353842", "#5CA84C", "#2A2C32"],
    "pc_mouse": ["#3A404C", "#B8C2CE", "#242830", "#4A90D4", "#687280"],
    "pear": ["#8EB842", "#B4D458", "#6E4A28", "#4E8A38", "#D8CC58"],
    "penguin": ["#1F242D", "#F5F7FA", "#F29D2E", "#3A4252", "#E07824"],
    "phone": ["#2A303C", "#4A88C8", "#B8C4D2", "#485262", "#1C2028"],
    "piano": ["#1F2026", "#F7F7FA", "#383A44", "#C9A24A", "#523522"],
    "pig": ["#F2A0B0", "#E08096", "#F7C4CE", "#C46278", "#28242A"],
    "pizza": ["#D99A4E", "#D63E32", "#F2CA48", "#4E9448", "#A85E28"],
    "plate": ["#EDE8DF", "#4A7C9E", "#D4CCC0", "#C8884A", "#385E7A"],
    "radio": ["#4A525E", "#C88848", "#2A2E36", "#DCE2EA", "#D95238"],
    "robot": ["#5B8AC4", "#D4DCE6", "#E06A38", "#2B3240", "#48C9B0"],
    "sandwich": ["#D49852", "#58A448", "#D64236", "#F2CC48", "#8C4E2C"],
    "saw": ["#B0BAC6", "#C87838", "#788492", "#8C4E24", "#3A4048"],
    "shark": ["#6A7E94", "#E6ECF2", "#4B5D70", "#2A323D", "#C86A74"],
    "sheep": ["#F2EFEA", "#3A3634", "#DCD6CC", "#58524E", "#242220"],
    "shoe": ["#3E6CA0", "#F2F0EC", "#C84238", "#2A2E36", "#D8A448"],
    "sink": ["#E8ECF2", "#9CA8B6", "#687482", "#C8D2DC", "#4A88B4"],
    "snake": ["#4E9848", "#8EC458", "#D8C248", "#2E6A32", "#C83E38"],
    "sofa": ["#4C7094", "#3A5875", "#7A9AB8", "#6B4A2E", "#D9C4A8"],
    "spider": ["#2A2830", "#4A4452", "#C83838", "#685E70", "#1A1820"],
    "spoon": ["#BCC4CE", "#8E98A6", "#DCE2EA", "#6A7482", "#A67446"],
    "submarine": ["#E8B42E", "#3A424E", "#C84238", "#78A8C8", "#586270"],
    "sword": ["#BCC6D2", "#D4A442", "#6E4226", "#8E98A6", "#3A404A"],
    "table": ["#A67244", "#82542E", "#C89868", "#4A3628", "#5C3E22"],
    "tank": ["#546E44", "#384A2E", "#2E322C", "#748C5E", "#484E44"],
    "teddy_bear": ["#A86E3E", "#DFBA92", "#7C4C28", "#C83E42", "#24201E"],
    "television": ["#2A2E38", "#4A84B8", "#8A6240", "#586270", "#C8D2DC"],
    "tent": ["#D86C34", "#E8C86A", "#4A6E58", "#8C5832", "#2E3632"],
    "toaster": ["#C4CCD6", "#383E48", "#D49448", "#8E98A4", "#C84238"],
    "toilet": ["#EEF2F6", "#D4DCE4", "#8E9CA8", "#B8C4CE", "#4A78A0"],
    "tractor": ["#488E42", "#262A2E", "#E8B832", "#C83E38", "#687480"],
    "train": ["#2E5E9E", "#C83E38", "#E8B838", "#262A32", "#D8DCE4"],
    "trash_can": ["#5A6E7E", "#3E4E5C", "#889AA8", "#2C3640", "#4E8E5A"],
    "tree": ["#4A8C42", "#7A5232", "#6CB054", "#366832", "#9A6E46"],
    "truck": ["#C84238", "#DCE2EA", "#282C34", "#3A6EA0", "#E8B038"],
    "turtle": ["#548A42", "#7EB45C", "#7A5632", "#3A642E", "#C8B068"],
    "umbrella": ["#C83E48", "#E8C448", "#3A6EA0", "#6E4A2E", "#2A2E36"],
    "vase": ["#4A7E9E", "#D8B894", "#325C78", "#E8DDD0", "#C86A42"],
    "violin": ["#9C4A22", "#5C2A12", "#222024", "#D4A448", "#C46E36"],
    "whale": ["#3E6E9A", "#DCE8F2", "#2B5074", "#6896BE", "#222830"],
    "wheel": ["#2A2E36", "#B8C2CE", "#4A525E", "#78828E", "#C84238"],
    "windmill": ["#D8CFC2", "#A6683E", "#C84238", "#7A4C2C", "#4A7898"],
    "wrench": ["#9EA8B4", "#6E7884", "#C4CCD6", "#C84238", "#3E444C"],
}
_DEFAULT_PALETTE = ["#5A82A8", "#D4884A", "#E2C468", "#589668", "#4A525E"]


def parse_superfit_assembly(
    pkl_path: str | Path,
    *,
    category: str | None = None,
    is_textured: bool = False,
) -> dict[str, Any]:
    """Convert a SuperFit `.pkl` or `.pkl_textured.pkl` into canonical Z-up PocketVoxel Python code."""
    d = safe_load_superfit_pickle(pkl_path)
    if is_textured and "material_expr" in d:
        expr_dict = d["material_expr"]
    else:
        # Pick final best_program or pruned_program
        expr_dict = None
        for key in ("best_program", "iter_10.best_program", "iter_9.best_program", "iter_8.best_program", "iter_7.best_program", "iter_6.best_program", "iter_5.best_program", "iter_4.best_program", "iter_3.best_program", "iter_2.best_program", "iter_1.best_program", "iter_0.best_program"):
            if key in d and isinstance(d[key], dict) and "expr_str" in d[key]:
                expr_dict = d[key]
                break
        if expr_dict is None:
            cand = [k for k in d.keys() if k.endswith(".best_program") and isinstance(d[k], dict) and "expr_str" in d[k]]
            if cand:
                cand.sort()
                expr_dict = d[cand[-1]]
        if expr_dict is None:
            raise ValueError(f"No best_program found in {pkl_path}")

    sym_lookup = _build_sym_lookup(expr_dict)
    raw_prims = _parse_expr_primitives(expr_dict["expr_str"], sym_lookup)
    if not raw_prims:
        raise ValueError(f"Parsed 0 primitives from {pkl_path}")

    # SuperFit operates in Y-up [-1, 1]^3 -> convert to PocketVoxel Z-up: (x, -z, y) via Rx(+90)
    Rx90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    # Estimate global bounding box in Z-up from primitive corners
    corners_all = []
    zup_prims = []
    for p in raw_prims:
        t_z = Rx90 @ p["trans"]
        R_z = Rx90 @ p["R"]
        hx, hy, hz = p["size"] * 0.5
        local_c = np.array(
            [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float32,
        )
        world_c = (R_z @ local_c.T).T + t_z[None, :]
        corners_all.append(world_c)
        zup_prims.append({**p, "t_z": t_z, "R_z": R_z, "vol": float(np.prod(p["size"]))})

    pts_box = np.concatenate(corners_all, axis=0)
    bmin, bmax = pts_box.min(axis=0), pts_box.max(axis=0)
    ext = bmax - bmin
    max_dim = float(max(ext.max(), 1e-5))
    s_canon = 1.56 / max_dim
    cx0 = 0.5 * (bmin[0] + bmax[0])
    cy0 = 0.5 * (bmin[1] + bmax[1])
    cz0 = float(bmin[2])

    # Sort largest parts first (coarse-to-fine!)
    zup_prims.sort(key=lambda x: x["vol"], reverse=True)
    pal = _CATEGORY_PALETTES.get((category or "").lower(), _DEFAULT_PALETTE)

    canon_prims: list[dict[str, Any]] = []
    for idx, p in enumerate(zup_prims):
        sz_c = p["size"] * s_canon
        if float(sz_c.max()) < 0.045 or float(sz_c.min()) < 0.010:
            continue
        # Clamp thin wings/tails/stems to >= 0.055 (>=1.8 voxels at 64^3) so they never snap into floating fragments!
        sz_c = np.maximum(sz_c, 0.055)
        c_c = np.array([
            (p["t_z"][0] - cx0) * s_canon,
            (p["t_z"][1] - cy0) * s_canon,
            (p["t_z"][2] - cz0) * s_canon + 0.02,
        ], dtype=np.float32)
        euler_deg = Rotation.from_matrix(p["R_z"]).as_euler("xyz", degrees=True)
        # Assign textured RGB or coherent multi-part stylized palette for untextured Toys4K
        if is_textured:
            col = p["color"]
        else:
            # Coherent part-size & height-based assignment (main body gets pal[0], secondary gets pal[1..])
            if idx == 0:
                col = pal[0]
            elif idx <= 2:
                col = pal[1 % len(pal)]
            else:
                col = pal[(idx % (len(pal) - 1)) + 1] if len(pal) > 1 else pal[0]

        canon_prims.append({
            "center": [round(float(v), 3) for v in c_c],
            "size": [round(float(v), 3) for v in sz_c],
            "roundness": round(float(p["roundness"]), 2),
            "taper": round(float(p["taper"]), 2),
            "bend": round(float(p["bend"]), 2),
            "rot": [round(float(v), 1) for v in euler_deg],
            "color": col,
            "sym": False,
        })

    # Collapse mirrored left/right pairs across X=0 into `sym=True`
    merged = _merge_sf_symmetry(canon_prims)
    code = superfrusta_to_pocketvoxel_code(merged)
    iou_val = float(d["best_iou"].item()) if "best_iou" in d and isinstance(d["best_iou"], torch.Tensor) else None
    return {
        "primitives": merged,
        "n_raw": len(canon_prims),
        "n_merged": len(merged),
        "best_iou": iou_val,
        "is_textured": is_textured,
        "code": code,
    }


def _merge_sf_symmetry(prims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    used = [False] * len(prims)
    out: list[dict[str, Any]] = []
    for i, a in enumerate(prims):
        if used[i]:
            continue
        cx = a["center"][0]
        if abs(cx) < 0.055:
            ac = dict(a)
            if abs(cx) < 0.025:
                ac["center"] = [0.0, a["center"][1], a["center"][2]]
            out.append(ac)
            used[i] = True
            continue
        best_j = -1
        best_err = 999.0
        for j in range(i + 1, len(prims)):
            if used[j]:
                continue
            b = prims[j]
            if cx * b["center"][0] >= 0:
                continue
            pos_err = math.sqrt(
                (cx + b["center"][0]) ** 2
                + (a["center"][1] - b["center"][1]) ** 2
                + (a["center"][2] - b["center"][2]) ** 2
            )
            sz_err = max(abs(a["size"][k] - b["size"][k]) for k in range(3))
            if pos_err < 0.11 and sz_err < 0.12 and pos_err < best_err:
                best_err = pos_err
                best_j = j
        if best_j >= 0:
            b = prims[best_j]
            used[i] = used[best_j] = True
            pos_p = a if a["center"][0] > 0 else b
            neg_p = b if pos_p is a else a
            m = dict(pos_p)
            m["center"] = [
                round(0.5 * (abs(pos_p["center"][0]) + abs(neg_p["center"][0])), 3),
                round(0.5 * (pos_p["center"][1] + neg_p["center"][1]), 3),
                round(0.5 * (pos_p["center"][2] + neg_p["center"][2]), 3),
            ]
            m["size"] = [round(0.5 * (pos_p["size"][k] + neg_p["size"][k]), 3) for k in range(3)]
            m["sym"] = True
            out.append(m)
        else:
            used[i] = True
            out.append(dict(a))
    return out


def superfrusta_to_pocketvoxel_code(prims: list[dict[str, Any]]) -> str:
    """Format canonical SuperFrustum records into clean parametric PocketVoxel v7 code (`PARAMS` + `def build(v, P):`)."""
    # Lift top distinct colors (up to 5) into live PARAMS color pickers!
    col_order: list[str] = []
    for p in prims:
        c = p["color"]
        if c not in col_order:
            col_order.append(c)
    param_names = ["col_primary", "col_secondary", "col_accent", "col_trim", "col_detail"]
    col_to_key: dict[str, str] = {}
    params_dict: dict[str, str] = {}
    for ci, c in enumerate(col_order[: len(param_names)]):
        k = param_names[ci]
        col_to_key[c] = k
        params_dict[k] = c

    params_str = ", ".join(f"'{k}': '{v}'" for k, v in params_dict.items())
    lines = [f"PARAMS = {{{params_str}}}", "", "def build(v, P):"]
    for p in prims:
        c = tuple(p["center"])
        sz = tuple(p["size"])
        rn = p["roundness"]
        tp = p["taper"]
        bd = p["bend"]
        rot = tuple(p["rot"])
        col = p["color"]
        col_expr = f"P['{col_to_key[col]}']" if col in col_to_key else f"'{col}'"
        sym = p.get("sym", False)
        has_rot = any(abs(a) >= 2.0 for a in rot)

        extras = []
        if has_rot:
            extras.append(f"rot=({rot[0]:.0f}, {rot[1]:.0f}, {rot[2]:.0f})")
        if sym:
            extras.append("sym=True")
        ext_s = (", " + ", ".join(extras)) if extras else ""

        # Use clean aliases when taper~1 and bend~0!
        if abs(tp - 1.0) <= 0.08 and abs(bd) <= 0.05:
            if rn <= 0.35:
                lines.append(f"    v.box({c}, {sz}, {col_expr}, roundness={max(0.08, rn):.2f}{ext_s})")
            elif rn >= 0.85 and abs(sz[0] - sz[1]) <= 0.04:
                r = round(0.25 * (sz[0] + sz[1]), 3)
                lines.append(f"    v.cyl({c}, {r}, {sz[2]}, {col_expr}{ext_s})")
            else:
                lines.append(f"    v.superfrustum({c}, {sz}, {col_expr}, roundness={rn}{ext_s})")
        else:
            sf_args = [f"roundness={rn}"]
            if abs(tp - 1.0) > 0.05:
                sf_args.append(f"taper={tp}")
            if abs(bd) > 0.05:
                sf_args.append(f"bend={bd}")
            lines.append(f"    v.superfrustum({c}, {sz}, {col_expr}, {', '.join(sf_args)}{ext_s})")
    return "\n".join(lines)
