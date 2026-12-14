"""Persistent warm sand3d + Blender bpy compilation worker (JSON-lines over stdin/stdout).

Keeps `bpy` and `sand3d` pre-imported in memory inside `.venvs/sand3d-bpy` so live parametric
slider edits recompile into `.glb` in ~50–150 ms instead of ~1.2 s cold process startup.
Supports BOTH zero-argument entry functions (`def build():`) and top-level `sand3d-cad` scripts.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Redirect any noisy Blender C-level prints away from our JSON stdout channel
_ORIG_STDOUT = sys.stdout
sys.stdout = sys.stderr

sys.path.insert(0, "/Volumes/A/AI Workshop II/src/cad_3d")
import bpy  # noqa: E402
import numpy as np  # noqa: E402
import p3d_kit as pk  # noqa: E402
import sand3d as s3d  # noqa: E402
import trimesh  # noqa: E402


def _emit(obj: dict) -> None:
    _ORIG_STDOUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _ORIG_STDOUT.flush()


def _compile_one(code: str, glb_path: Path, entry_hint: str | None = None) -> dict:
    t0 = time.monotonic()
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    s3d.empty_scene()

    ns: dict = {"__name__": "__sand3d_live__"}
    exec(compile(code, "<live_sand3d>", "exec"), ns)

    fn = ns.get(entry_hint) if (entry_hint and callable(ns.get(entry_hint))) else None
    used_entry = entry_hint
    if fn is None:
        for name, obj in ns.items():
            if name.startswith("_") or not inspect.isfunction(obj):
                continue
            if getattr(obj, "__module__", None) not in (None, "__sand3d_live__"):
                continue
            sig = inspect.signature(obj)
            req = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if not req:
                fn = obj
                used_entry = name
                break

    if fn is not None:
        root = fn()
        if root is None:
            raise RuntimeError(f"Entry function '{used_entry}' returned None")
    else:
        roots = [o for o in bpy.context.scene.objects if o.parent is None and o.type in ("MESH", "EMPTY")]
        if not roots:
            raise RuntimeError("No zero-arg entry function and no top-level meshes found")
        root = roots[0] if len(roots) == 1 else s3d.assembly("scene_root", *roots)
        used_entry = "__top_level__"

    s3d.export(root, str(glb_path))
    if not glb_path.is_file() or glb_path.stat().st_size == 0:
        raise RuntimeError("sand3d.export produced an empty GLB")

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
        raise RuntimeError("Exported GLB has non-finite bounds")

    extents = [round(float(x) * 1000.0, 1) for x in (bounds[1] - bounds[0]).tolist()]  # mm
    return {
        "ok": True,
        "entry_used": used_entry,
        "glb_bytes": glb_path.stat().st_size,
        "mesh_count": int(mesh_count),
        "vertices": int(verts),
        "faces": int(faces),
        "extents_mm": extents,
        "build_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }


def main() -> None:
    _emit({"ready": True, "pid": os.getpid()})
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "ping":
                _emit({"ok": True, "pong": True})
                continue
            res = _compile_one(
                code=req["code"],
                glb_path=Path(req["glb_path"]),
                entry_hint=req.get("entry_hint"),
            )
            _emit(res)
        except Exception as e:
            tb = traceback.format_exc().strip().splitlines()
            msg = tb[-1] if tb else str(e)
            _emit({"ok": False, "error": msg[:400]})


if __name__ == "__main__":
    main()
