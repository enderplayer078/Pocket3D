"""AST-based Parametric Control Extractor & Span-Safe Patcher for sand3d Python scripts.

Extracts editable dimensions (sliders), material presets (dropdowns), and hex colors (color pickers)
from any valid `sand3d` script—whether function-default style (SimReady/Articraft/Objaverse),
top-level constant style (sand3d-cad), or inline s3d.* primitive keyword arguments.
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from typing import Any

HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

SAND3D_MATERIAL_PRESETS = [
    "steel",
    "brushed_steel",
    "chrome",
    "aluminium",
    "brass",
    "copper",
    "painted_metal",
    "plastic",
    "glossy_plastic",
    "rubber",
    "glass",
    "ceramic",
    "oak",
    "walnut",
    "pine",
    "birch",
    "fabric",
    "velvet",
    "leather",
    "marble",
    "concrete",
]

P3D_MATERIAL_PRESETS = [
    "glossy_plastic",
    "satin_plastic",
    "matte_plastic",
    "matte_rubber",
    "anodized_metal",
    "brushed_steel",
    "chrome",
    "brass",
    "copper",
    "glass",
    "tinted_glass",
    "ceramic",
    "wood_oak",
    "wood_walnut",
    "leather",
    "fabric",
    "emissive",
]

ALL_MATERIAL_PRESETS = list(dict.fromkeys(SAND3D_MATERIAL_PRESETS + P3D_MATERIAL_PRESETS))

SOLID_PRIMITIVE_OPS = {
    "box", "cylinder", "sphere", "cone", "torus", "extrude", "revolve", "capsule", "pipe", "at",
    "dome", "spherical_patch", "tube_path", "bevel_box", "bevel_cyl", "rounded_ring",
}

DIMENSION_ARG_PRIORITY = {
    "w", "d", "h", "t", "r", "d2", "l", "radius", "length", "width", "height", "depth", "thickness",
    "diameter", "neck_w", "shoulder_w", "body_r", "neck_r", "tip_w", "corner", "fillet", "bevel",
    "rim", "recess", "pitch", "slope", "angle", "count", "nx", "ny",
}


@dataclass
class ParamSpec:
    id: str
    label: str
    group: str
    kind: str  # "number" | "color" | "material"
    value: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    is_int: bool = False
    options: list[str] | None = None
    start: int = 0
    end: int = 0

    def to_public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("start", None)
        d.pop("end", None)
        return d


def _build_line_offsets(src: str) -> list[int]:
    """Return 1-indexed start char offsets for each line (offsets[1] == 0)."""
    offsets = [0, 0]
    for line in src.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_span(node: ast.AST, line_offsets: list[int]) -> tuple[int, int]:
    start = line_offsets[node.lineno] + node.col_offset
    end = line_offsets[node.end_lineno] + node.end_col_offset
    return start, end


def _numeric_value(node: ast.AST) -> tuple[bool, float | int, bool]:
    """Return (is_num, value, is_int) for Constant or UnaryOp(-/+, Constant)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True, node.value, isinstance(node.value, int)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
        return True, val, isinstance(val, int)
    return False, 0.0, False


def _slider_bounds(name: str, val: float | int, is_int: bool) -> tuple[float, float, float]:
    lname = name.lower()
    if "roughness" in lname or "metallic" in lname or "metalness" in lname:
        return 0.02, 1.0, 0.02
    if any(k in lname for k in ("rx", "ry", "rz", "angle", "slope")):
        lo = min(-180.0, float(val) - 90.0) if val < 0 else (0.0 if "angle" in lname and val >= 0 else -90.0)
        hi = max(360.0, float(val) + 90.0) if "angle" in lname and val > 90 else max(90.0, float(val) * 2.0 + 15.0)
        return round(lo, 2), round(hi, 2), 1.0
    if is_int and (lname in ("n", "nx", "ny", "count", "bolt_count", "segments", "sides") or "count" in lname):
        lo = max(1, int(val // 2)) if val > 1 else 1
        hi = max(lo + 4, int(val * 2))
        return float(lo), float(hi), 1.0

    fv = float(val)
    if abs(fv) < 1e-6:
        return -50.0, 50.0, 0.5
    if fv > 0:
        lo = max(0.1 if fv >= 1 else 0.01, round(fv * 0.35, 3))
        hi = round(fv * 1.9, 3)
        if is_int and fv >= 4:
            lo = max(1.0, float(round(lo)))
            hi = max(lo + 2.0, float(round(hi)))
            step = 1.0 if (hi - lo) <= 200 else 2.0
        else:
            span = hi - lo
            if span <= 2.0:
                step = 0.05
            elif span <= 15.0:
                step = 0.2
            elif span <= 80.0:
                step = 0.5
            else:
                step = 1.0
                lo = max(1.0, float(round(lo)))
                hi = max(lo + 2.0, float(round(hi)))
        return lo, hi, step
    else:
        lo = round(fv * 1.9, 2)
        hi = round(fv * 0.2, 2)
        step = 0.5 if abs(hi - lo) <= 80 else 1.0
        return lo, hi, step


def _human_label(raw: str) -> str:
    clean = raw.replace("_", " ").strip()
    if not clean:
        return raw
    short_map = {
        "w": "Width (w)",
        "d": "Depth / Dia (d)",
        "h": "Height (h)",
        "t": "Thickness (t)",
        "r": "Radius (r)",
        "l": "Length (l)",
        "d2": "Top Dia (d2)",
    }
    if clean.lower() in short_map:
        return short_map[clean.lower()]
    return clean.title() if clean.isupper() else clean


def extract_parameters(code: str, *, max_numbers: int = 12, max_materials: int = 16) -> list[ParamSpec]:
    """Parse a sand3d script and return editable ParamSpecs with exact byte/char spans."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    line_offsets = _build_line_offsets(code)
    number_params: list[tuple[int, ParamSpec]] = []  # (priority_rank, spec)
    material_params: list[ParamSpec] = []
    seen_ids: set[str] = set()

    def unique_id(base: str) -> str:
        if base not in seen_ids:
            seen_ids.add(base)
            return base
        i = 2
        while f"{base}_{i}" in seen_ids:
            i += 1
        uid = f"{base}_{i}"
        seen_ids.add(uid)
        return uid

    # 1. Function default numeric arguments (standard SimReady / Articraft / Objaverse style)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = node.args.args
            defaults = node.args.defaults
            if not defaults:
                continue
            offset = len(args) - len(defaults)
            for idx, def_node in enumerate(defaults):
                arg_name = args[offset + idx].arg
                ok, val, is_int = _numeric_value(def_node)
                if not ok:
                    continue
                s, e = _node_span(def_node, line_offsets)
                lo, hi, step = _slider_bounds(arg_name, val, is_int)
                rank = 0 if arg_name.lower() in DIMENSION_ARG_PRIORITY else 1
                pid = unique_id(f"fn.{node.name}.{arg_name}")
                number_params.append(
                    (
                        rank,
                        ParamSpec(
                            id=pid,
                            label=_human_label(arg_name),
                            group=node.name.replace("_", " "),
                            kind="number",
                            value=val,
                            min=lo,
                            max=hi,
                            step=step,
                            is_int=is_int,
                            start=s,
                            end=e,
                        ),
                    )
                )

    # 2. Top-level numeric AND hex-color constants (e.g. OUTER_DIAMETER = 80.0, COLOR_YELLOW = "#e3b442")
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            if var_name.startswith("_"):
                continue
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                cval = node.value.value.strip()
                if HEX_COLOR_RE.match(cval):
                    s, e = _node_span(node.value, line_offsets)
                    pid = unique_id(f"const.{var_name}.color")
                    material_params.append(
                        ParamSpec(
                            id=pid,
                            label="Color",
                            group=_human_label(var_name),
                            kind="color",
                            value=cval.lower(),
                            start=s,
                            end=e,
                        )
                    )
                    continue
            ok, val, is_int = _numeric_value(node.value)
            if not ok:
                continue
            s, e = _node_span(node.value, line_offsets)
            lo, hi, step = _slider_bounds(var_name, val, is_int)
            pid = unique_id(f"const.{var_name}")
            number_params.append(
                (
                    0,
                    ParamSpec(
                        id=pid,
                        label=_human_label(var_name),
                        group="Dimensions",
                        kind="number",
                        value=val,
                        min=lo,
                        max=hi,
                        step=step,
                        is_int=is_int,
                        start=s,
                        end=e,
                    ),
                )
            )

    # 3. Fallback: Inline primitive keyword numeric literals if the script defines no defaults/constants
    if not number_params:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("s3d", "sand3d")
                and node.func.attr in SOLID_PRIMITIVE_OPS
            ):
                part_name = node.func.attr
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    part_name = node.args[0].value
                for kw in node.keywords:
                    if not kw.arg:
                        continue
                    ok, val, is_int = _numeric_value(kw.value)
                    if not ok:
                        continue
                    s, e = _node_span(kw.value, line_offsets)
                    lo, hi, step = _slider_bounds(kw.arg, val, is_int)
                    pid = unique_id(f"op.{part_name}.{kw.arg}")
                    number_params.append(
                        (
                            2,
                            ParamSpec(
                                id=pid,
                                label=_human_label(kw.arg),
                                group=part_name.replace("_", " "),
                                kind="number",
                                value=val,
                                min=lo,
                                max=hi,
                                step=step,
                                is_int=is_int,
                                start=s,
                                end=e,
                            ),
                        )
                    )

    # 4. Material presets & hex colors from s3d.material(...) OR pk.pbr(...)
    mat_idx = 0
    for node in ast.walk(tree):
        is_s3d_mat = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("s3d", "sand3d")
            and node.func.attr == "material"
        )
        is_pk_pbr = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("pk", "p3d_kit")
            and node.func.attr == "pbr"
        )
        if is_s3d_mat or is_pk_pbr:
            mat_idx += 1
            target_label = f"Part {mat_idx}"
            if node.args and isinstance(node.args[0], ast.Name):
                target_label = node.args[0].id.replace("_", " ")

            # Material preset (2nd positional arg or `kind=` / `preset=` kwarg)
            preset_node = node.args[1] if len(node.args) >= 2 else None
            if preset_node is None:
                for kw in node.keywords:
                    if kw.arg in ("kind", "preset"):
                        preset_node = kw.value
                        break
            valid_presets = P3D_MATERIAL_PRESETS if is_pk_pbr else SAND3D_MATERIAL_PRESETS
            if (
                preset_node is not None
                and isinstance(preset_node, ast.Constant)
                and isinstance(preset_node.value, str)
                and preset_node.value in valid_presets
            ):
                s, e = _node_span(preset_node, line_offsets)
                pid = unique_id(f"mat.{target_label}.preset")
                material_params.append(
                    ParamSpec(
                        id=pid,
                        label="Material",
                        group=target_label,
                        kind="material",
                        value=preset_node.value,
                        options=list(valid_presets),
                        start=s,
                        end=e,
                    )
                )

            # Color hex string & roughness
            for kw in node.keywords:
                if kw.arg == "color" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    cval = kw.value.value.strip()
                    if HEX_COLOR_RE.match(cval):
                        s, e = _node_span(kw.value, line_offsets)
                        pid = unique_id(f"mat.{target_label}.color")
                        material_params.append(
                            ParamSpec(
                                id=pid,
                                label="Color",
                                group=target_label,
                                kind="color",
                                value=cval.lower(),
                                start=s,
                                end=e,
                            )
                        )

    # Sort number params: priority dims first while preserving source order within each rank
    number_params.sort(key=lambda pair: (pair[0], pair[1].start))
    selected_nums = [p for _, p in number_params[:max_numbers]]
    selected_mats = material_params[:max_materials]
    return selected_nums + selected_mats


def apply_parameters(code: str, overrides: dict[str, Any]) -> str:
    """Apply {param_id: new_value} onto source code using exact AST character spans."""
    if not overrides:
        return code
    specs = extract_parameters(code, max_numbers=64, max_materials=32)
    by_id = {p.id: p for p in specs}

    edits: list[tuple[int, int, str]] = []
    for pid, new_val in overrides.items():
        spec = by_id.get(pid)
        if spec is None:
            continue
        if spec.kind == "number":
            try:
                fval = float(new_val)
            except (TypeError, ValueError):
                continue
            if spec.is_int:
                rep = str(int(round(fval)))
            else:
                rep = f"{fval:.3f}".rstrip("0").rstrip(".")
                if "." not in rep:
                    rep += ".0"
            edits.append((spec.start, spec.end, rep))
        elif spec.kind == "color":
            sval = str(new_val).strip()
            if HEX_COLOR_RE.match(sval):
                edits.append((spec.start, spec.end, f'"{sval.lower()}"'))
        elif spec.kind == "material":
            sval = str(new_val).strip()
            if sval in ALL_MATERIAL_PRESETS:
                edits.append((spec.start, spec.end, f'"{sval}"'))

    # Apply replacements from back to front so earlier character offsets remain untouched
    edits.sort(key=lambda item: item[0], reverse=True)
    patched = code
    for start, end, rep in edits:
        patched = patched[:start] + rep + patched[end:]
    return patched


# Built-in curated showcase parametric templates (guaranteed instant multi-part .glb builds!)
from rag_3d.curated_recipes import CURATED_RICH_RECIPES as _CURATED_RICH_RECIPES  # noqa: E402

STARTER_TEMPLATES: list[dict[str, Any]] = [
    *[
        {
            "id": r["id"],
            "name_en": r["name_en"],
            "name_th": r["name_th"],
            "family": r["family"].split()[0].title() + " · Rich",
            "desc_en": r["desc_en"],
            "desc_th": r["desc_th"],
            "code": r["code"],
        }
        for r in _CURATED_RICH_RECIPES[:6]
    ],
    {
        "id": "template-pokeball-multipart",
        "name_en": "Multi-Part Pokéball (Parametric)",
        "name_th": "โปเกบอล 4 ชิ้นส่วน (ปรับขนาด/สีสด)",
        "family": "Multi-Part Reference",
        "desc_en": "4 distinct components (red dome, white base, dark equatorial band, front button) — drag sliders or pick colors to watch live rebuild.",
        "desc_th": "ประกอบครบ 4 ชิ้นส่วนแยกสี (ฝาบนแดง ฐานล่างขาว แถบกลางดำ ปุ่มกดด้านหน้า) — ลองเลื่อนสไลเดอร์หรือเปลี่ยนสีเพื่อดูการรีบิลด์ 3D สดใน 0.1 วิ",
        "code": '''import sand3d as s3d


def pokeball(ball_d=88.0, band_h=9.0, button_d=24.0, button_depth=8.0, inner_d=14.0):
    r = ball_d / 2.0
    gap = band_h * 0.28

    top_half = s3d.sphere("top_shell", d=ball_d)
    cut_bot = s3d.at(s3d.box("cut_bot", ball_d * 1.4, ball_d * 1.4, r + gap), z=0.0)
    top_half = s3d.cut(top_half, cut_bot)
    s3d.material(top_half, "glossy_plastic", color="#e02424")

    bot_half = s3d.sphere("bottom_shell", d=ball_d)
    cut_top = s3d.at(s3d.box("cut_top", ball_d * 1.4, ball_d * 1.4, r + gap), z=r - gap)
    bot_half = s3d.cut(bot_half, cut_top)
    s3d.material(bot_half, "glossy_plastic", color="#f2f2ee")

    band = s3d.at(s3d.cylinder("center_band", d=ball_d * 0.96, h=band_h), z=r - band_h / 2.0)
    s3d.material(band, "rubber", color="#1e2024")

    bezel = s3d.at(
        s3d.cylinder("button_bezel", d=button_d, h=button_depth),
        rx=90,
        y=-r * 0.88,
        z=r,
    )
    s3d.material(bezel, "rubber", color="#1e2024")

    btn = s3d.at(
        s3d.cylinder("front_button", d=inner_d, h=button_depth * 0.65),
        rx=90,
        y=-r * 0.98,
        z=r,
    )
    s3d.material(btn, "glossy_plastic", color="#ffffff")

    return s3d.assembly("pokeball", top_half, bot_half, band, bezel, btn)
''',
    },
    {
        "id": "template-architect-lamp",
        "name_en": "Studio Desk Lamp (Parametric)",
        "name_th": "โคมไฟตั้งโต๊ะสตูดิโอ (ปรับสัดส่วนสด)",
        "family": "Parametric Furniture",
        "desc_en": "Brass & ceramic studio lamp with adjustable base width, stem height, shade cone diameter, and live material swaps.",
        "desc_th": "โคมไฟทองเหลือง-เซรามิก ปรับความกว้างฐาน ความสูงก้าน ขนาดโป๊ะโคม และสลับวัสดุ/สีได้ทันที",
        "code": '''import sand3d as s3d


def desk_lamp(base_d=115.0, base_h=16.0, stem_d=14.0, stem_h=175.0, shade_d=130.0, shade_top_d=44.0, shade_h=85.0):
    base = s3d.cylinder("lamp_base", d=base_d, h=base_h)
    base = s3d.fillet(base, r=3.0)
    s3d.material(base, "ceramic", color="#26383a")

    collar = s3d.at(s3d.cylinder("brass_collar", d=stem_d * 2.2, h=14.0), z=base_h)
    s3d.material(collar, "brass", color="#c9a24b")

    stem = s3d.at(s3d.cylinder("lamp_stem", d=stem_d, h=stem_h), z=base_h)
    s3d.material(stem, "brass", color="#c9a24b")

    shade = s3d.at(s3d.cone("lamp_shade", d=shade_d, h=shade_h, d2=shade_top_d), z=base_h + stem_h - 18.0)
    s3d.material(shade, "painted_metal", color="#0f766e")

    finial = s3d.at(s3d.sphere("top_finial", d=16.0), z=base_h + stem_h + shade_h - 14.0)
    s3d.material(finial, "brass", color="#c9a24b")

    return s3d.assembly("desk_lamp", base, collar, stem, shade, finial)
''',
    },
    {
        "id": "template-flange-cad",
        "name_en": "Mechanical Bolt Flange (CAD)",
        "name_th": "หน้าแปลนเจาะรูเครื่องกล (CAD)",
        "family": "Mechanical CAD",
        "desc_en": "Top-level parametric CAD flange with bolt circle, hole count, and central bore — demonstrates precision engineering edits.",
        "desc_th": "ชิ้นส่วนเครื่องกลแบบสคริปต์ CAD ปรับเส้นผ่านศูนย์กลาง ความหนา จำนวนรูโบลต์ และขนาดรูกลางได้ทันที",
        "code": '''import sand3d as s3d

OUTER_DIAMETER = 96.0
THICKNESS = 12.0
HUB_DIAMETER = 46.0
HUB_HEIGHT = 24.0
BORE_DIAMETER = 22.0
BOLT_CIRCLE_DIA = 72.0
BOLT_HOLE_DIA = 7.0
BOLT_COUNT = 6

flange = s3d.cylinder("flange_plate", d=OUTER_DIAMETER, h=THICKNESS)
hub = s3d.at(s3d.cylinder("center_hub", d=HUB_DIAMETER, h=HUB_HEIGHT), z=THICKNESS)
body = s3d.join(flange, hub)
s3d.hole(body, BORE_DIAMETER)
s3d.hole(body, BOLT_HOLE_DIA, on=s3d.ring(BOLT_COUNT, BOLT_CIRCLE_DIA / 2.0))
s3d.material(body, "brushed_steel", color="#8c969e")
''',
    },
]
