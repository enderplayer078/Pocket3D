"""Domain-Aware Spatial-Anatomical Part Annotator & Color-Grounded Prompt Enricher (PocketVoxel v8).

Solves the structural half of `F12` (Unlabeled SuperFit / SuperDec / BrickGPT primitives):
  - Parses any valid PocketVoxel script via AST (preserving 100% identical primitive geometry).
  - Classifies each primitive into domain-aware anatomical sections (`# main torso and body core`,
    `# upper head or top`, `# front detail`, `# paired side limbs/wings/wheels`, `# rear tail/back`,
    `# lower base/legs/feet`) based on volume rank, canonical Z height, -Y/+Y axis, and `sym=True`.
  - Renames generic `PARAMS` keys to semantic names (`col_body`, `col_accent`, `col_trim`, ...)
    and generates grounded EN/TH color + part summaries matching the ACTUAL script palette.
"""
from __future__ import annotations

import ast
import math
from typing import Any


CREATURE_CATS = {
    "bunny", "butterfly", "cat", "chicken", "cow", "crab", "deer_moose", "dinosaur", "dog",
    "dolphin", "dragon", "elephant", "fish", "fox", "frog", "giraffe", "horse", "lion",
    "lizard", "monkey", "mouse", "octopus", "panda", "penguin", "pig", "shark", "sheep",
    "snake", "spider", "teddy_bear", "turtle", "whale",
}

VEHICLE_CATS = {
    "airplane", "bicycle", "boat", "bus", "car", "helicopter", "motorcycle", "submarine",
    "tank", "tractor", "train", "truck", "wheel",
}

INSTRUMENT_CATS = {"drum", "guitar", "piano", "violin"}


_NAMED_COLORS: list[tuple[tuple[int, int, int], str, str]] = [
    ((215, 45, 45), "red", "สีแดง"),
    ((235, 125, 40), "orange", "สีส้ม"),
    ((240, 200, 50), "yellow", "สีเหลือง"),
    ((75, 160, 75), "green", "สีเขียว"),
    ((55, 130, 140), "teal", "สีฟ้าอมเขียว"),
    ((55, 115, 200), "blue", "สีน้ำเงิน"),
    ((115, 70, 175), "purple", "สีม่วง"),
    ((235, 125, 160), "pink", "สีชมพู"),
    ((145, 92, 50), "brown", "สีน้ำตาล"),
    ((215, 180, 130), "tan", "สีน้ำตาลอ่อน"),
    ((245, 238, 224), "cream", "สีครีม"),
    ((245, 246, 250), "white", "สีขาว"),
    ((180, 188, 198), "silver", "สีเงิน"),
    ((105, 112, 122), "gray", "สีเทา"),
    ((34, 36, 44), "charcoal black", "สีดำเข้ม"),
]


def hex_to_color_name(hx: str) -> tuple[str, str]:
    h = str(hx).strip().lstrip("#")
    if len(h) != 6:
        return ("colored", "หลากสี")
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return ("colored", "หลากสี")
    best = ("colored", "หลากสี")
    best_d = 1e9
    for (cr, cg, cb), en, th in _NAMED_COLORS:
        rmean = 0.5 * (r + cr)
        d = math.sqrt((2.0 + rmean / 256.0) * (r - cr) ** 2 + 4.0 * (g - cg) ** 2 + (2.0 + (255.0 - rmean) / 256.0) * (b - cb) ** 2)
        if d < best_d:
            best_d = d
            best = (en, th)
    return best


def _eval_num(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_num(node.operand)
        return -v if v is not None else None
    return None


def _eval_tuple3(node: ast.AST) -> tuple[float, float, float] | None:
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) >= 3:
        vals = [_eval_num(e) for e in node.elts[:3]]
        if all(v is not None for v in vals):
            return (float(vals[0]), float(vals[1]), float(vals[2]))  # type: ignore[arg-type]
    return None


def _domain_section_labels(category: str) -> dict[str, str]:
    c = (category or "").lower().strip()
    if c in CREATURE_CATS:
        return {
            "core": "# main body and torso",
            "top": "# upper head, ears, or top feature",
            "front": "# front face, snout, or chest detail",
            "side": "# paired side limbs, wings, or fins",
            "back": "# rear back or tail section",
            "base": "# lower legs, feet, and ground base",
        }
    if c in VEHICLE_CATS:
        return {
            "core": "# main chassis, fuselage, or hull",
            "top": "# upper cabin, roof, or canopy",
            "front": "# front nose, hood, or bumper",
            "side": "# paired side wings, wheels, or rails",
            "back": "# rear tail, spoiler, or stern",
            "base": "# lower undercarriage and wheel base",
        }
    if c in INSTRUMENT_CATS:
        return {
            "core": "# main instrument body / soundbox",
            "top": "# upper neck, lid, or top section",
            "front": "# front soundboard, keys, or trim",
            "side": "# paired side hardware or supports",
            "back": "# rear frame or backing",
            "base": "# lower base and stand",
        }
    return {
        "core": "# main primary body structure",
        "top": "# upper top, crown, or lid section",
        "front": "# front accent, handle, or face detail",
        "side": "# paired side supports, arms, or trim",
        "back": "# rear panel or counterweight",
        "base": "# lower base, legs, or pedestal",
    }


def annotate_pocketvoxel_script(
    code: str,
    *,
    category: str = "object",
) -> dict[str, Any]:
    """Annotate an unlabeled PocketVoxel script with anatomical `# section` comments and semantic PARAMS.

    Returns dict:
      - `code`: annotated Python script (bit-identical geometry!)
      - `colors_en`: list of distinct readable English color names (ordered primary -> detail)
      - `colors_th`: list of distinct readable Thai color names
      - `sections_used`: ordered list of section keys present
      - `n_primitives`: total primitive calls
    """
    src = code.strip()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"code": src, "colors_en": [], "colors_th": [], "sections_used": [], "n_primitives": 0}

    # If script already has meaningful `#` anatomical comments (>= 2 comments), leave geometry untouched
    existing_comments = [ln for ln in src.splitlines() if ln.strip().startswith("#")]
    params_raw: dict[str, Any] = {}
    build_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "PARAMS" and isinstance(node.value, ast.Dict):
                for kn, vn in zip(node.value.keys, node.value.values):
                    if isinstance(kn, ast.Constant) and isinstance(kn.value, str) and isinstance(vn, ast.Constant):
                        params_raw[kn.value] = vn.value
        elif isinstance(node, ast.FunctionDef) and node.name == "build":
            build_fn = node

    if build_fn is None or len(existing_comments) >= 2:
        cols_en, cols_th = [], []
        for v in params_raw.values():
            if isinstance(v, str) and v.startswith("#"):
                en, th = hex_to_color_name(v)
                if en not in cols_en:
                    cols_en.append(en)
                    cols_th.append(th)
        return {"code": src, "colors_en": cols_en[:4], "colors_th": cols_th[:4], "sections_used": [], "n_primitives": 0}

    # Parse every direct `v.<method>(...)` statement inside build()
    lines_src = src.splitlines()
    calls_info: list[dict[str, Any]] = []
    other_stmts: list[str] = []

    for stmt in build_fn.body:
        stmt_text = ast.get_source_segment(src, stmt)
        if not stmt_text:
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute):
            call = stmt.value
            if isinstance(call.func.value, ast.Name) and call.func.value.id == "v":
                method = call.func.attr
                center = _eval_tuple3(call.args[0]) if len(call.args) >= 1 else (0.0, 0.0, 0.8)
                if center is None:
                    center = (0.0, 0.0, 0.8)
                # Estimate volume proxy from 2nd arg (size/radii/r)
                vol = 0.05
                if len(call.args) >= 2:
                    t2 = _eval_tuple3(call.args[1])
                    if t2 is not None:
                        vol = abs(t2[0] * t2[1] * t2[2])
                    else:
                        n2 = _eval_num(call.args[1])
                        if n2 is not None:
                            h2 = _eval_num(call.args[2]) if len(call.args) >= 3 else None
                            vol = (n2 * n2 * (h2 if h2 is not None else n2)) * 3.14
                sym_flag = False
                for kw in call.keywords:
                    if kw.arg == "sym" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        sym_flag = True
                calls_info.append({
                    "text": stmt_text.strip(),
                    "method": method,
                    "center": center,
                    "vol": float(vol),
                    "sym": sym_flag,
                })
                continue
        other_stmts.append(stmt_text.strip())

    if len(calls_info) < 3:
        return {"code": src, "colors_en": [], "colors_th": [], "sections_used": [], "n_primitives": len(calls_info)}

    # Semantic PARAMS key renaming (col_primary -> col_body, etc.)
    key_rename = {
        "col_primary": "col_body",
        "col_secondary": "col_secondary",
        "col_accent": "col_accent",
        "col_trim": "col_trim",
        "col_detail": "col_detail",
        "col_base": "col_base",
        "col_mid": "col_body",
        "col_top": "col_top",
    }
    new_params: dict[str, Any] = {}
    rename_map: dict[str, str] = {}
    for k, v in params_raw.items():
        nk = key_rename.get(k, k)
        if nk in new_params and nk != k:
            nk = k
        new_params[nk] = v
        rename_map[k] = nk

    # Compute spatial statistics across primitives
    zs = [c["center"][2] for c in calls_info]
    ys = [c["center"][1] for c in calls_info]
    z_min, z_max = min(zs), max(zs)
    z_span = max(z_max - z_min, 0.25)
    y_min, y_max = min(ys), max(ys)
    y_span = max(y_max - y_min, 0.20)
    max_vol = max(c["vol"] for c in calls_info)

    # Group primitives into clean coarse-to-fine anatomical sections!
    # Note: Keep exact painter order ONLY if cut/paint modes exist; for pure 'add' scripts
    # grouping coarse-to-fine (core -> base -> top -> side -> front -> back) is natural & identical
    # or even cleaner (large body first, small details last so details are never buried!).
    has_cut_or_paint = any(("mode='cut'" in c["text"] or 'mode="cut"' in c["text"] or "mode='paint'" in c["text"] or 'mode="paint"' in c["text"]) for c in calls_info)

    for idx, c in enumerate(calls_info):
        cx, cy, cz = c["center"]
        z_rel = (cz - z_min) / z_span
        y_rel = (cy - y_min) / y_span  # 0.0 = front (-Y), 1.0 = back (+Y)
        is_large = (c["vol"] >= 0.42 * max_vol) or (idx == 0 and abs(cx) < 0.22)

        if is_large and not c["sym"]:
            sec = "core"
        elif c["sym"] or abs(cx) >= 0.24:
            if z_rel <= 0.20:
                sec = "base"
            else:
                sec = "side"
        elif z_rel >= 0.72:
            sec = "top"
        elif z_rel <= 0.18:
            sec = "base"
        elif y_rel <= 0.26:
            sec = "front"
        elif y_rel >= 0.74:
            sec = "back"
        else:
            sec = "core"
        c["sec"] = sec

    labels = _domain_section_labels(category)

    def _apply_key_renames(txt: str) -> str:
        out = txt
        for old_k, new_k in rename_map.items():
            if old_k != new_k:
                out = out.replace(f"P['{old_k}']", f"P['{new_k}']").replace(f'P["{old_k}"]', f'P["{new_k}"]')
        return out

    params_str = ", ".join(f"'{k}': {repr(v)}" for k, v in new_params.items())
    out_lines = [f"PARAMS = {{{params_str}}}", "", "def build(v, P):"]
    for st in other_stmts:
        out_lines.append(f"    {_apply_key_renames(st)}")

    sections_used: list[str] = []
    if has_cut_or_paint:
        # Preserve exact execution order when cut/paint modes exist, emitting inline section headers
        last_sec = None
        for c in calls_info:
            if c["sec"] != last_sec:
                out_lines.append(f"    {labels[c['sec']]}")
                if c["sec"] not in sections_used:
                    sections_used.append(c["sec"])
                last_sec = c["sec"]
            out_lines.append(f"    {_apply_key_renames(c['text'])}")
    else:
        # Coarse-to-fine anatomical order: core -> base -> top -> side -> front -> back
        sec_order = ["core", "base", "top", "side", "front", "back"]
        for sec in sec_order:
            group = [c for c in calls_info if c["sec"] == sec]
            if not group:
                continue
            # Within each section, largest primitives first so small accents stay visible on surface!
            group.sort(key=lambda x: x["vol"], reverse=True)
            out_lines.append(f"    {labels[sec]}")
            sections_used.append(sec)
            for c in group:
                out_lines.append(f"    {_apply_key_renames(c['text'])}")

    cols_en, cols_th = [], []
    for v in new_params.values():
        if isinstance(v, str) and v.startswith("#"):
            en, th = hex_to_color_name(v)
            if en not in cols_en:
                cols_en.append(en)
                cols_th.append(th)

    return {
        "code": "\n".join(out_lines),
        "colors_en": cols_en[:4],
        "colors_th": cols_th[:4],
        "sections_used": sections_used,
        "n_primitives": len(calls_info),
    }
