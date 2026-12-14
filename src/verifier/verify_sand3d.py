"""Automated 3D Verifier v1 for Pocket3D (Syntax/AST + Isolated sand3d->GLB + Geometry Reward)."""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

BANNED_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "http", "urllib",
    "requests", "pathlib", "ctypes", "importlib", "builtins", "pty", "signal",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}

RUNNER_SNIPPET = r'''
import inspect, json, sys, traceback
from pathlib import Path
sys.path.insert(0, "/Volumes/A/AI Workshop II/src/cad_3d")
import numpy as np
import sand3d as s3d
import p3d_kit as pk
import trimesh

code_path = Path(sys.argv[1])
glb_path = Path(sys.argv[2])
entry_hint = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None

code = code_path.read_text(encoding="utf-8")
s3d.empty_scene()
ns = {"__name__": "__sand3d_candidate__"}
exec(compile(code, str(code_path), "exec"), ns)

fn = None
if entry_hint and callable(ns.get(entry_hint)):
    fn = ns[entry_hint]
else:
    # Prefer first top-level function callable with zero required positional args
    for name, obj in ns.items():
        if name.startswith("_") or not callable(obj) or getattr(obj, "__module__", None) != None and obj.__module__ != ns.get("__name__"):
            continue
        if inspect.isfunction(obj):
            sig = inspect.signature(obj)
            req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if not req:
                fn = obj
                entry_hint = name
                break

if fn is not None:
    s3d.empty_scene()
    root = fn()
    if root is None:
        raise RuntimeError(f"Entry function '{entry_hint}' returned None.")
else:
    import bpy
    roots = [o for o in bpy.context.scene.objects if o.parent is None and o.type in ("MESH", "EMPTY")]
    if not roots:
        raise RuntimeError("No zero-argument entry function and no top-level scene meshes found in sand3d script.")
    root = roots[0] if len(roots) == 1 else s3d.assembly("scene_root", *roots)
    entry_hint = "__top_level__"

s3d.export(root, str(glb_path))
if not glb_path.is_file() or glb_path.stat().st_size == 0:
    raise RuntimeError("sand3d.export did not produce a non-empty GLB file.")

loaded = trimesh.load(str(glb_path))
part_aabbs_mm = []
if isinstance(loaded, trimesh.Scene):
    geoms = list(loaded.geometry.values())
    mesh_count = len(geoms)
    verts = sum(len(g.vertices) for g in geoms if hasattr(g, "vertices"))
    faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
    bounds = loaded.bounds
    for node_name in loaded.graph.nodes_geometry:
        mat, geom_name = loaded.graph[node_name]
        gm = loaded.geometry.get(geom_name)
        if gm is None or gm.bounds is None:
            continue
        corners = trimesh.bounds.corners(gm.bounds)
        tc = trimesh.transformations.transform_points(corners, mat)
        # Convert glTF Y-up meters (gx, gy, gz) -> Blender Z-up millimeters (bx, by, bz) = (gx, -gz, gy) * 1000
        bx = tc[:, 0] * 1000.0
        by = -tc[:, 2] * 1000.0
        bz = tc[:, 1] * 1000.0
        bmin = [float(bx.min()), float(by.min()), float(bz.min())]
        bmax = [float(bx.max()), float(by.max()), float(bz.max())]
        vol_mm3 = max(1e-3, (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * (bmax[2] - bmin[2]))
        part_aabbs_mm.append((str(node_name), bmin, bmax, vol_mm3))
else:
    mesh_count = 1
    verts = len(loaded.vertices)
    faces = len(loaded.faces)
    bounds = loaded.bounds

if bounds is None or not np.all(np.isfinite(bounds)):
    raise RuntimeError("Exported GLB has invalid or non-finite bounds.")

extents = (bounds[1] - bounds[0]).tolist()
# Blender Z-up mm order: (X, Y, Z) = (gltf_X, gltf_Z, gltf_Y) * 1000
extents_mm = [round(float(extents[0]) * 1000.0, 1), round(float(extents[2]) * 1000.0, 1), round(float(extents[1]) * 1000.0, 1)]
vol = float(extents[0] * extents[1] * extents[2])

# 3D Assembly Connectivity Verifier (millimeter world AABB graph)
connected_ok = True
component_count = 1
max_part_gap_mm = 0.0
detached_parts = []
if len(part_aabbs_mm) >= 2:
    n_parts = len(part_aabbs_mm)
    tol_mm = min(14.0, max(5.5, 0.035 * max(extents_mm)))

    def _box_gap_and_vec(a_min, a_max, b_min, b_max):
        d = [0.0, 0.0, 0.0]
        for k in range(3):
            if a_min[k] > b_max[k]:
                d[k] = a_min[k] - b_max[k]
            elif b_min[k] > a_max[k]:
                d[k] = -(b_min[k] - a_max[k])
        return float(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])), d

    adj = [[] for _ in range(n_parts)]
    pair_info = {}
    for i in range(n_parts):
        for j in range(i + 1, n_parts):
            g, vec = _box_gap_and_vec(part_aabbs_mm[i][1], part_aabbs_mm[i][2], part_aabbs_mm[j][1], part_aabbs_mm[j][2])
            pair_info[(i, j)] = (g, vec)
            pair_info[(j, i)] = (g, [-vec[0], -vec[1], -vec[2]])
            if g <= tol_mm:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n_parts
    comps = []
    for i in range(n_parts):
        if visited[i]:
            continue
        q = [i]
        visited[i] = True
        comp = []
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(comp)

    component_count = len(comps)
    if component_count > 1:
        connected_ok = False
        # Main component = largest number of parts, tie-break by total bbox volume
        comps.sort(key=lambda c: (len(c), sum(part_aabbs_mm[idx][3] for idx in c)), reverse=True)
        main_set = set(comps[0])
        for comp in comps[1:]:
            for idx in comp:
                best_g, best_vec, best_m = 1e9, [0.0, 0.0, 0.0], comps[0][0]
                for m_idx in main_set:
                    g, vec = pair_info[(idx, m_idx)]
                    if g < best_g:
                        best_g, best_vec, best_m = g, vec, m_idx
                max_part_gap_mm = max(max_part_gap_mm, best_g)
                p_name = part_aabbs_mm[idx][0]
                m_name = part_aabbs_mm[best_m][0]
                detached_parts.append(
                    f"FLOATING PART '{p_name}' detached by {best_g:.1f}mm from '{m_name}' "
                    f"(offset dx={best_vec[0]:+.1f}, dy={best_vec[1]:+.1f}, dz={best_vec[2]:+.1f}mm)"
                )

out = {
    "entry_used": entry_hint,
    "glb_bytes": glb_path.stat().st_size,
    "mesh_count": int(mesh_count),
    "vertices": int(verts),
    "faces": int(faces),
    "extents": [round(float(x), 4) for x in extents],
    "extents_mm": extents_mm,
    "bbox_volume": round(vol, 6),
    "connected_ok": bool(connected_ok),
    "component_count": int(component_count),
    "max_part_gap_mm": round(float(max_part_gap_mm), 1),
    "detached_parts": detached_parts[:10],
}
print("__VERIFIER_JSON__" + json.dumps(out))
'''


@dataclass
class VerifyResult:
    reward: float = 0.0
    r_syntax: float = 0.0
    r_build: float = 0.0
    r_geometry: float = 0.0
    syntax_ok: bool = False
    build_ok: bool = False
    error: str | None = None
    entry_used: str | None = None
    s3d_ops_count: int = 0
    s3d_unique_ops: list[str] = field(default_factory=list)
    glb_path: str | None = None
    glb_bytes: int = 0
    mesh_count: int = 0
    vertices: int = 0
    faces: int = 0
    extents: list[float] = field(default_factory=list)
    extents_mm: list[float] = field(default_factory=list)
    bbox_volume: float = 0.0
    connected_ok: bool = True
    component_count: int = 1
    max_part_gap_mm: float = 0.0
    detached_parts: list[str] = field(default_factory=list)
    aspect_sim: float | None = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(text: str) -> str:
    """Extract Python code block from VLM output without stripping leading Python imports."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    stripped = text.strip()
    # Keep intact if it already starts like Python code (so banned imports are never masked)
    if re.match(r"^(?:import\s+|from\s+|def\s+|class\s+|#)", stripped):
        return stripped
    idx = stripped.find("import sand3d")
    idx_pk = stripped.find("import p3d_kit")
    cands = [i for i in (idx, idx_pk) if i != -1]
    if cands:
        return stripped[min(cands):].strip()
    return stripped


def check_ast_and_safety(code: str) -> tuple[bool, str | None, list[str]]:
    if not code.strip():
        return False, "Empty code", []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})", []

    imports_s3d = False
    has_def = False
    s3d_aliases = {"s3d", "sand3d", "pk", "p3d_kit"}
    s3d_ops: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BANNED_IMPORTS:
                    return False, f"Banned import: {root_mod}", []
                if root_mod in ("sand3d", "p3d_kit"):
                    imports_s3d = True
                    if alias.asname:
                        s3d_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in BANNED_IMPORTS:
                return False, f"Banned import-from: {root_mod}", []
            if root_mod in ("sand3d", "p3d_kit"):
                imports_s3d = True
        elif isinstance(node, ast.FunctionDef):
            has_def = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                return False, f"Banned call: {node.func.id}()", []
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in s3d_aliases:
                    s3d_ops.add(node.func.attr)

    if not imports_s3d:
        return False, "Missing 'import sand3d'", []
    if not has_def and not s3d_ops:
        return False, "No function definition or sand3d operations found", []
    return True, None, sorted(s3d_ops)


def aspect_similarity(ext_a: list[float], ext_b: list[float]) -> float:
    a = sorted([max(float(x), 1e-6) for x in ext_a])
    b = sorted([max(float(x), 1e-6) for x in ext_b])
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return round(sum(x * y for x, y in zip(a, b)) / (na * nb + 1e-12), 4)


def verify_code(
    raw_code: str,
    *,
    entry_hint: str | None = None,
    save_glb_to: Path | None = None,
    gt_extents: list[float] | None = None,
    timeout: int = 25,
) -> VerifyResult:
    t0 = time.monotonic()
    res = VerifyResult()
    code = extract_python_code(raw_code)
    ok, err, ops = check_ast_and_safety(code)
    res.s3d_unique_ops = ops
    res.s3d_ops_count = len(ops)

    if not ok:
        res.error = err
        res.elapsed_seconds = round(time.monotonic() - t0, 3)
        return res

    res.syntax_ok = True
    res.r_syntax = 0.20

    with tempfile.TemporaryDirectory(prefix="pocket3d_ver_") as td:
        td_path = Path(td)
        code_file = td_path / "candidate.py"
        code_file.write_text(code, encoding="utf-8")
        glb_file = Path(save_glb_to) if save_glb_to else (td_path / "out.glb")
        glb_file.parent.mkdir(parents=True, exist_ok=True)
        runner_file = td_path / "runner.py"
        runner_file.write_text(RUNNER_SNIPPET, encoding="utf-8")

        cmd = [str(SAND3D_PYTHON), str(runner_file), str(code_file), str(glb_file), entry_hint or ""]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            res.error = f"Execution timeout (> {timeout}s)"
            res.reward = round(res.r_syntax, 4)
            res.elapsed_seconds = round(time.monotonic() - t0, 3)
            return res

        marker = "__VERIFIER_JSON__"
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith(marker):
                payload = json.loads(line[len(marker):])
                break

        if proc.returncode != 0 or payload is None:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            res.error = " | ".join(err_tail) if err_tail else f"Exit code {proc.returncode}"
            res.reward = round(res.r_syntax, 4)
            res.elapsed_seconds = round(time.monotonic() - t0, 3)
            return res

        res.entry_used = payload["entry_used"]
        res.glb_bytes = payload["glb_bytes"]
        res.mesh_count = payload["mesh_count"]
        res.vertices = payload["vertices"]
        res.faces = payload["faces"]
        res.extents = payload["extents"]
        res.extents_mm = payload.get("extents_mm") or []
        res.bbox_volume = payload["bbox_volume"]
        res.connected_ok = bool(payload.get("connected_ok", True))
        res.component_count = int(payload.get("component_count", 1))
        res.max_part_gap_mm = float(payload.get("max_part_gap_mm", 0.0))
        res.detached_parts = list(payload.get("detached_parts") or [])
        if save_glb_to:
            res.glb_path = str(glb_file)

        if res.faces > 0 and res.bbox_volume > 0:
            res.build_ok = True
            res.r_build = 0.40

            # R3: Geometry, connectivity & complexity (0.40 max)
            r_div = 0.15 * min(res.s3d_ops_count / 4.0, 1.0)
            min_ext = min(res.extents)
            max_ext = max(res.extents)
            non_degenerate = (min_ext > 1e-4) and (max_ext / max(min_ext, 1e-6) < 100.0) and (res.faces >= 24)
            r_prop = 0.15 if non_degenerate else 0.05
            if gt_extents and len(gt_extents) == 3:
                sim = aspect_similarity(res.extents, gt_extents)
                res.aspect_sim = sim
                r_align = 0.10 * max(0.0, (sim - 0.5) / 0.5)
            else:
                r_align = 0.10 if (res.mesh_count >= 2 or res.faces >= 100) else 0.05
            raw_geom = r_div + r_prop + r_align
            if not res.connected_ok:
                raw_geom = max(0.05, raw_geom - 0.25)
            res.r_geometry = round(raw_geom, 4)

    res.reward = round(res.r_syntax + res.r_build + res.r_geometry, 4)
    res.elapsed_seconds = round(time.monotonic() - t0, 3)
    return res


if __name__ == "__main__":
    # Self-test: 3 negative tests + 5 ground-truth sand3d-simready programs
    print("=== [1/2] Negative Safety & Error Tests ===")
    neg_cases = {
        "syntax_err": "import sand3d as s3d\ndef broken(:\n  pass",
        "banned_os": "import os\nimport sand3d as s3d\ndef hack(): os.system('echo hi')",
        "runtime_err": "import sand3d as s3d\ndef bad(): return s3d.nonexistent_op()",
    }
    for name, code in neg_cases.items():
        r = verify_code(code)
        print(f"  {name:12s} | reward={r.reward:.2f} | syntax={r.syntax_ok} | build={r.build_ok} | err={r.error}")
        assert not r.build_ok, f"Negative test {name} should not pass build!"

    print("\n=== [2/2] Ground-Truth sand3d-simready Validation (5 samples) ===")
    data_dir = ROOT / "data" / "sand3d_simready"
    rows = [json.loads(l) for l in (data_dir / "validation.jsonl").read_text().splitlines()[:5]]
    gt_dir = ROOT / "results" / "showcase_assets" / "gt_samples"
    gt_dir.mkdir(parents=True, exist_ok=True)
    passed = 0
    for row in rows:
        code = (data_dir / row["program_path"]).read_text(encoding="utf-8")
        glb_out = gt_dir / f"{row['safe_id']}.glb"
        r = verify_code(code, entry_hint=row.get("entry"), save_glb_to=glb_out)
        if r.build_ok:
            passed += 1
        print(f"  {row['safe_id']:38s} | reward={r.reward:.3f} | faces={r.faces:6d} | meshes={r.mesh_count:2d} | ext={r.extents} | {r.elapsed_seconds:.1f}s | err={r.error}")
    print(f"\nGround-truth build pass: {passed}/{len(rows)}")
