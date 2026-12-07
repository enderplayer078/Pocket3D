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
import numpy as np
import sand3d as s3d
import trimesh

code_path = Path(sys.argv[1])
glb_path = Path(sys.argv[2])
entry_hint = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None

code = code_path.read_text(encoding="utf-8")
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

if fn is None:
    raise RuntimeError("No zero-argument entry function found in sand3d script.")

root = fn()
if root is None:
    raise RuntimeError(f"Entry function '{entry_hint}' returned None.")

s3d.export(root, str(glb_path))
if not glb_path.is_file() or glb_path.stat().st_size == 0:
    raise RuntimeError("sand3d.export did not produce a non-empty GLB file.")

loaded = trimesh.load(str(glb_path))
if isinstance(loaded, trimesh.Scene):
    geoms = list(loaded.geometry.values())
    mesh_count = len(geoms)
    verts = sum(len(g.vertices) for g in geoms if hasattr(g, "vertices"))
    faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
    bounds = loaded.bounds
else:
    mesh_count = 1
    verts = len(loaded.vertices)
    faces = len(loaded.faces)
    bounds = loaded.bounds

if bounds is None or not np.all(np.isfinite(bounds)):
    raise RuntimeError("Exported GLB has invalid or non-finite bounds.")

extents = (bounds[1] - bounds[0]).tolist()
vol = float(extents[0] * extents[1] * extents[2])
out = {
    "entry_used": entry_hint,
    "glb_bytes": glb_path.stat().st_size,
    "mesh_count": int(mesh_count),
    "vertices": int(verts),
    "faces": int(faces),
    "extents": [round(float(x), 4) for x in extents],
    "bbox_volume": round(vol, 6),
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
    bbox_volume: float = 0.0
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
    if idx != -1:
        return stripped[idx:].strip()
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
    s3d_aliases = {"s3d", "sand3d"}
    s3d_ops: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BANNED_IMPORTS:
                    return False, f"Banned import: {root_mod}", []
                if root_mod == "sand3d":
                    imports_s3d = True
                    if alias.asname:
                        s3d_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in BANNED_IMPORTS:
                return False, f"Banned import-from: {root_mod}", []
            if root_mod == "sand3d":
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
    if not has_def:
        return False, "No function definition found", []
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
        res.bbox_volume = payload["bbox_volume"]
        if save_glb_to:
            res.glb_path = str(glb_file)

        if res.faces > 0 and res.bbox_volume > 0:
            res.build_ok = True
            res.r_build = 0.40

            # R3: Geometry & complexity (0.40 max)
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
            res.r_geometry = round(r_div + r_prop + r_align, 4)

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
