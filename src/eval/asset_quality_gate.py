"""Pocket3D v10 — Zero-CUDA 3D Asset Quality Gate CLI (Pure Python stdlib).

Inspired by Tech Radar ``hd2d-world-builder`` (``audit-art`` / ``check-clearance``) and
``AnyMachine`` automated asset QA pipelines. Parses binary glTF 2.0 (``.glb``) files
directly without Blender, PyTorch, NumPy, or Trimesh so it runs in milliseconds on any
CPU (Python 3.10–3.13) inside CI, pre-publish hooks, and teammate pipelines.

Audits every ``.glb`` for:
  1. **Binary & Schema Health:** valid glTF 2.0 header, JSON + BIN chunk boundaries.
  2. **Geometry Metrics:** mesh count, primitive count, total vertices & triangles/faces,
     non-empty degenerate checks, world-space bounding box (applying full node transform
     hierarchy!), dimensions, and grounding ``min_y_m`` (glTF Y-up floor check).
  3. **Material & Embedded PBR Maps:** material count, presence of ``baseColorTexture``,
     ``metallicRoughnessTexture``, ``normalTexture``, ``emissiveTexture``, and embedded
     image counts / MIME types.
  4. **Rigging & Animation Integrity:** ``skins`` count, joint count, finite
     ``inverseBindMatrices``, ``JOINTS_0`` / ``WEIGHTS_0`` coverage, strict NaN / Inf
     checks, per-vertex weight normalization (``|sum(w) - 1.0|``), and positive-duration
     ``animations`` with valid channel counts.

Exit codes:
  - ``0``: all audited assets PASSED all requested quality gates.
  - ``1``: one or more assets FAILED a quality gate (or file/parse error).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# glTF 2.0 componentType -> (struct_fmt, byte_size)
_COMPONENT_FMT: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

_TYPE_NUM_COMP: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


# ---------------------------------------------------------------------------
# Minimal 4x4 Column-Major Matrix Helpers (Pure stdlib)
# ---------------------------------------------------------------------------
def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: list[float], b: list[float]) -> list[float]:
    """Column-major 4x4 matrix multiply A @ B."""
    out = [0.0] * 16
    for col in range(4):
        b0, b1, b2, b3 = b[col * 4 : col * 4 + 4]
        for row in range(4):
            out[col * 4 + row] = (
                a[0 * 4 + row] * b0
                + a[1 * 4 + row] * b1
                + a[2 * 4 + row] * b2
                + a[3 * 4 + row] * b3
            )
    return out


def _mat4_from_trs(
    t: list[float] | None,
    r: list[float] | None,
    s: list[float] | None,
) -> list[float]:
    tx, ty, tz = (float(t[0]), float(t[1]), float(t[2])) if (t and len(t) == 3) else (0.0, 0.0, 0.0)
    qx, qy, qz, qw = (float(r[0]), float(r[1]), float(r[2]), float(r[3])) if (r and len(r) == 4) else (0.0, 0.0, 0.0, 1.0)
    sx, sy, sz = (float(s[0]), float(s[1]), float(s[2])) if (s and len(s) == 3) else (1.0, 1.0, 1.0)

    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-12:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _mat4_transform_point(m: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _node_local_matrix(node: dict[str, Any]) -> list[float]:
    if "matrix" in node and isinstance(node["matrix"], list) and len(node["matrix"]) == 16:
        return [float(x) for x in node["matrix"]]
    return _mat4_from_trs(node.get("translation"), node.get("rotation"), node.get("scale"))


def _compute_world_matrices(gltf: dict[str, Any]) -> dict[int, list[float]]:
    nodes = gltf.get("nodes", [])
    if not nodes:
        return {}
    has_parent: set[int] = set()
    for nd in nodes:
        for ch in nd.get("children", []):
            has_parent.add(int(ch))
    roots = [i for i in range(len(nodes)) if i not in has_parent]
    world: dict[int, list[float]] = {}

    def _visit(idx: int, parent_m: list[float]) -> None:
        if idx < 0 or idx >= len(nodes) or idx in world:
            return
        wm = _mat4_mul(parent_m, _node_local_matrix(nodes[idx]))
        world[idx] = wm
        for ch in nodes[idx].get("children", []):
            _visit(int(ch), wm)

    ident = _mat4_identity()
    for r in roots:
        _visit(r, ident)
    for i in range(len(nodes)):
        if i not in world:
            _visit(i, ident)
    return world


# ---------------------------------------------------------------------------
# Binary glTF 2.0 Accessor Reader
# ---------------------------------------------------------------------------
def _read_accessor_values(
    gltf: dict[str, Any],
    bin_chunk: bytes,
    accessor_idx: int,
    *,
    max_elements: int | None = None,
) -> list[tuple[float, ...]]:
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    if accessor_idx < 0 or accessor_idx >= len(accessors):
        return []
    acc = accessors[accessor_idx]
    if "bufferView" not in acc:
        return []
    bv = buffer_views[int(acc["bufferView"])]
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])
    count = int(acc["count"])
    if max_elements is not None:
        count = min(count, max_elements)
    if comp_type not in _COMPONENT_FMT or acc_type not in _TYPE_NUM_COMP:
        return []
    fmt_char, comp_bytes = _COMPONENT_FMT[comp_type]
    n_comp = _TYPE_NUM_COMP[acc_type]
    elem_bytes = comp_bytes * n_comp
    stride = int(bv.get("byteStride") or elem_bytes)
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    normalized = bool(acc.get("normalized", False))

    scale = 1.0
    if normalized:
        scale = {
            5120: 1.0 / 127.0,
            5121: 1.0 / 255.0,
            5122: 1.0 / 32767.0,
            5123: 1.0 / 65535.0,
        }.get(comp_type, 1.0)

    unpack_fmt = "<" + fmt_char * n_comp
    out: list[tuple[float, ...]] = []
    end_limit = len(bin_chunk)
    for i in range(count):
        pos = offset + i * stride
        if pos + elem_bytes > end_limit:
            break
        vals = struct.unpack_from(unpack_fmt, bin_chunk, pos)
        if normalized and scale != 1.0:
            out.append(tuple(max(-1.0, v * scale) for v in vals))
        else:
            out.append(tuple(float(v) for v in vals))
    return out


# ---------------------------------------------------------------------------
# Core Single-GLB Quality Audit
# ---------------------------------------------------------------------------
def audit_glb(
    glb_path: str | Path,
    *,
    require_pbr: bool = False,
    require_rig: bool = False,
    require_animation: bool = False,
    check_grounding: bool = True,
    grounding_tol_m: float = 0.05,
    max_file_mb: float | None = None,
    min_faces: int = 1,
) -> dict[str, Any]:
    """Audit a single `.glb` file and return a structured pass/fail QA report."""
    p = Path(glb_path)
    failures: list[str] = []
    warnings: list[str] = []

    if not p.is_file():
        return {
            "path": str(p),
            "name": p.name,
            "passed": False,
            "failures": [f"File not found: {p}"],
            "warnings": [],
        }

    raw = p.read_bytes()
    file_bytes = len(raw)
    if file_bytes < 20 or raw[:4] != b"glTF":
        return {
            "path": str(p),
            "name": p.name,
            "passed": False,
            "file_bytes": file_bytes,
            "failures": ["Invalid glTF 2.0 binary magic header"],
            "warnings": [],
        }

    version, declared_len = struct.unpack("<II", raw[4:12])
    if version != 2:
        failures.append(f"Unsupported glTF version {version} (expected 2)")
    if declared_len > file_bytes:
        failures.append(f"Truncated GLB: header declares {declared_len} bytes, file has {file_bytes}")

    # Parse JSON & optional BIN chunks
    offset = 12
    gltf: dict[str, Any] | None = None
    bin_chunk = b""
    while offset + 8 <= file_bytes:
        clen, ctype = struct.unpack("<II", raw[offset : offset + 8])
        offset += 8
        chunk_data = raw[offset : offset + clen]
        offset += clen
        if ctype == 0x4E4F534A and gltf is None:  # JSON
            try:
                gltf = json.loads(chunk_data.decode("utf-8"))
            except Exception as exc:
                failures.append(f"Invalid glTF JSON chunk: {exc}")
                break
        elif ctype == 0x004E4942 and not bin_chunk:  # BIN
            bin_chunk = chunk_data

    if gltf is None:
        return {
            "path": str(p),
            "name": p.name,
            "passed": False,
            "file_bytes": file_bytes,
            "failures": failures or ["Missing glTF JSON chunk"],
            "warnings": [],
        }

    if max_file_mb is not None and (file_bytes / (1024 * 1024)) > max_file_mb:
        failures.append(f"File size {file_bytes / (1024 * 1024):.2f} MB exceeds limit {max_file_mb:.2f} MB")

    # 1. Geometry & World Bounding Box Audit
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    accessors = gltf.get("accessors", [])
    world_mats = _compute_world_matrices(gltf)

    mesh_nodes: dict[int, list[int]] = {}
    for ni, nd in enumerate(nodes):
        if "mesh" in nd and nd["mesh"] is not None:
            mesh_nodes.setdefault(int(nd["mesh"]), []).append(ni)

    total_primitives = 0
    total_vertices = 0
    total_faces = 0
    skinned_primitives = 0
    nan_positions = 0
    nan_weights = 0
    unweighted_verts = 0
    max_weight_sum_err = 0.0
    checked_weight_verts = 0

    bb_min = [float("inf"), float("inf"), float("inf")]
    bb_max = [float("-inf"), float("-inf"), float("-inf")]

    for mi, mesh in enumerate(meshes):
        node_ids = mesh_nodes.get(mi, [-1])
        prims = mesh.get("primitives", [])
        for prim in prims:
            total_primitives += 1
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            v_count = 0
            if pos_idx is not None and 0 <= int(pos_idx) < len(accessors):
                pos_acc = accessors[int(pos_idx)]
                v_count = int(pos_acc.get("count", 0))
                total_vertices += v_count

                # Transform accessor AABB corners (fast & exact for axis-aligned/rotated nodes)
                pmin = pos_acc.get("min")
                pmax = pos_acc.get("max")
                if isinstance(pmin, list) and len(pmin) == 3 and isinstance(pmax, list) and len(pmax) == 3:
                    if not all(math.isfinite(float(x)) for x in (*pmin, *pmax)):
                        nan_positions += 1
                    else:
                        corners = [
                            (x, y, z)
                            for x in (float(pmin[0]), float(pmax[0]))
                            for y in (float(pmin[1]), float(pmax[1]))
                            for z in (float(pmin[2]), float(pmax[2]))
                        ]
                        for ni in node_ids:
                            wm = world_mats.get(ni, _mat4_identity())
                            for c in corners:
                                wx, wy, wz = _mat4_transform_point(wm, c)
                                bb_min[0], bb_min[1], bb_min[2] = min(bb_min[0], wx), min(bb_min[1], wy), min(bb_min[2], wz)
                                bb_max[0], bb_max[1], bb_max[2] = max(bb_max[0], wx), max(bb_max[1], wy), max(bb_max[2], wz)

            # Face / triangle count from indices or vertex count (mode 4 = TRIANGLES default)
            mode = int(prim.get("mode", 4))
            if "indices" in prim and 0 <= int(prim["indices"]) < len(accessors):
                idx_count = int(accessors[int(prim["indices"])].get("count", 0))
            else:
                idx_count = v_count
            if mode == 4:
                total_faces += idx_count // 3
            elif mode in (5, 6) and idx_count >= 3:
                total_faces += idx_count - 2

            # Skinning attributes audit (`JOINTS_0` + `WEIGHTS_0`)
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                skinned_primitives += 1
                w_rows = _read_accessor_values(gltf, bin_chunk, int(attrs["WEIGHTS_0"]))
                for row in w_rows:
                    checked_weight_verts += 1
                    if not all(math.isfinite(x) for x in row):
                        nan_weights += 1
                        continue
                    wsum = sum(row)
                    if wsum < 1e-4:
                        unweighted_verts += 1
                    else:
                        max_weight_sum_err = max(max_weight_sum_err, abs(wsum - 1.0))

    has_bbox = all(math.isfinite(x) for x in (*bb_min, *bb_max))
    dims = [round(bb_max[i] - bb_min[i], 5) for i in range(3)] if has_bbox else [0.0, 0.0, 0.0]
    min_y_m = round(bb_min[1], 5) if has_bbox else None
    max_dim = max(dims) if has_bbox else 0.0

    if len(meshes) == 0 or total_faces < min_faces:
        failures.append(f"Insufficient geometry: meshes={len(meshes)}, faces={total_faces} < {min_faces}")
    if nan_positions > 0:
        failures.append(f"Non-finite vertex bounds detected ({nan_positions} primitives)")
    if has_bbox and max_dim <= 1e-5:
        failures.append("Degenerate zero-size bounding box")

    # Grounding check: allow dioramas/rooms whose plinth sits slightly below Y=0 if within tolerance
    grounded_ok = True
    if has_bbox and min_y_m is not None:
        if abs(min_y_m) > grounding_tol_m:
            grounded_ok = False
            msg = f"Asset grounding min_y_m={min_y_m:+.4f}m exceeds tolerance ±{grounding_tol_m:.3f}m"
            if check_grounding:
                failures.append(msg)
            else:
                warnings.append(msg)

    # 2. Material & Embedded PBR Map Audit
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])
    pbr_basecolor_mats = 0
    pbr_mr_mats = 0
    pbr_normal_mats = 0
    pbr_occlusion_mats = 0
    pbr_emissive_mats = 0
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness", {}) or {}
        if "baseColorTexture" in pbr:
            pbr_basecolor_mats += 1
        if "metallicRoughnessTexture" in pbr:
            pbr_mr_mats += 1
        if "normalTexture" in mat:
            pbr_normal_mats += 1
        if "occlusionTexture" in mat:
            pbr_occlusion_mats += 1
        if "emissiveTexture" in mat:
            pbr_emissive_mats += 1

    has_pbr_maps = (pbr_basecolor_mats > 0) and (pbr_mr_mats > 0 or pbr_normal_mats > 0)
    if require_pbr and not has_pbr_maps:
        failures.append(
            f"Missing embedded PBR maps (baseColor={pbr_basecolor_mats}, metallicRoughness={pbr_mr_mats}, normal={pbr_normal_mats})"
        )

    # 3. Rigging & Animation Audit
    skins = gltf.get("skins", [])
    animations = gltf.get("animations", [])
    joint_indices = sorted({int(j) for s in skins for j in s.get("joints", [])})
    ibm_nan_count = 0
    for sk in skins:
        if "inverseBindMatrices" in sk:
            ibms = _read_accessor_values(gltf, bin_chunk, int(sk["inverseBindMatrices"]))
            for row in ibms:
                if not all(math.isfinite(x) for x in row):
                    ibm_nan_count += 1

    anim_summaries: list[dict[str, Any]] = []
    max_anim_dur = 0.0
    for idx, anim in enumerate(animations):
        aname = anim.get("name") or f"anim_{idx}"
        dur = 0.0
        for samp in anim.get("samplers", []):
            in_idx = samp.get("input")
            if in_idx is not None and 0 <= int(in_idx) < len(accessors):
                mx = accessors[int(in_idx)].get("max")
                if isinstance(mx, list) and mx:
                    dur = max(dur, float(mx[0]))
        max_anim_dur = max(max_anim_dur, dur)
        anim_summaries.append(
            {
                "name": aname,
                "channels": len(anim.get("channels", [])),
                "duration_sec": round(dur, 4),
            }
        )

    if nan_weights > 0:
        failures.append(f"Found {nan_weights} non-finite skinning weight rows")
    if ibm_nan_count > 0:
        failures.append(f"Found {ibm_nan_count} non-finite inverseBindMatrices")
    if unweighted_verts > 0:
        failures.append(f"Found {unweighted_verts} skinned vertices with zero weight sum")
    if checked_weight_verts > 0 and max_weight_sum_err > 1e-2:
        failures.append(f"Unnormalized skinning weights: max |sum(w)-1| = {max_weight_sum_err:.4f}")

    if require_rig:
        if len(skins) == 0 or len(joint_indices) == 0:
            failures.append("Required rig missing: 0 glTF skins/joints")
        if skinned_primitives == 0:
            failures.append("Required rig missing: 0 primitives with JOINTS_0/WEIGHTS_0")
    if require_animation:
        if len(animations) == 0 or max_anim_dur <= 0.0:
            failures.append("Required animation missing or zero-duration")

    return {
        "path": str(p),
        "name": p.name,
        "passed": len(failures) == 0,
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / (1024 * 1024), 3),
        "geometry": {
            "mesh_count": len(meshes),
            "node_count": len(nodes),
            "primitive_count": total_primitives,
            "vertices": total_vertices,
            "faces": total_faces,
            "bbox_min_m": [round(x, 5) for x in bb_min] if has_bbox else None,
            "bbox_max_m": [round(x, 5) for x in bb_max] if has_bbox else None,
            "dimensions_m": dims,
            "min_y_m": min_y_m,
            "grounded_ok": grounded_ok,
        },
        "materials": {
            "material_count": len(materials),
            "embedded_images": len(images),
            "image_mimes": sorted({str(im.get("mimeType", "unknown")) for im in images}),
            "baseColorTexture_count": pbr_basecolor_mats,
            "metallicRoughnessTexture_count": pbr_mr_mats,
            "normalTexture_count": pbr_normal_mats,
            "occlusionTexture_count": pbr_occlusion_mats,
            "emissiveTexture_count": pbr_emissive_mats,
            "has_pbr_maps": has_pbr_maps,
        },
        "rigging": {
            "has_skins": len(skins) > 0,
            "skin_count": len(skins),
            "joint_count": len(joint_indices),
            "skinned_primitives": skinned_primitives,
            "checked_weight_verts": checked_weight_verts,
            "nan_weights": nan_weights,
            "unweighted_vertices": unweighted_verts,
            "max_weight_sum_err": round(max_weight_sum_err, 6),
            "ibm_nan_count": ibm_nan_count,
            "has_animations": len(animations) > 0,
            "animation_count": len(animations),
            "animations": anim_summaries,
        },
        "failures": failures,
        "warnings": warnings,
    }


def audit_batch(
    paths: list[Path],
    *,
    require_pbr: bool = False,
    require_rig: bool = False,
    require_animation: bool = False,
    check_grounding: bool = True,
    grounding_tol_m: float = 0.05,
    max_file_mb: float | None = None,
    min_faces: int = 1,
) -> dict[str, Any]:
    """Audit a batch of `.glb` files and produce a structured summary receipt."""
    results = [
        audit_glb(
            p,
            require_pbr=require_pbr,
            require_rig=require_rig,
            require_animation=require_animation,
            check_grounding=check_grounding,
            grounding_tol_m=grounding_tol_m,
            max_file_mb=max_file_mb,
            min_faces=min_faces,
        )
        for p in paths
    ]
    n_pass = sum(1 for r in results if r["passed"])
    n_fail = len(results) - n_pass
    return {
        "tool": "pocket3d_asset_quality_gate",
        "version": "1.0",
        "summary": {
            "total": len(results),
            "passed": n_pass,
            "failed": n_fail,
            "all_passed": n_fail == 0 and len(results) > 0,
            "rigged_count": sum(1 for r in results if r.get("rigging", {}).get("has_skins")),
            "animated_count": sum(1 for r in results if r.get("rigging", {}).get("has_animations")),
            "pbr_textured_count": sum(1 for r in results if r.get("materials", {}).get("has_pbr_maps")),
        },
        "assets": results,
    }


def _expand_targets(raw_targets: list[str]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for item in raw_targets:
        p = Path(item)
        if p.is_dir():
            cands = sorted(p.rglob("*.glb"))
        elif p.is_file():
            cands = [p]
        else:
            cands = sorted(Path(m) for m in glob.glob(item, recursive=True) if Path(m).is_file())
        for c in cands:
            rc = c.resolve()
            if rc not in seen:
                seen.add(rc)
                out.append(c)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pocket3D v10 Zero-CUDA 3D Asset Quality Gate CLI")
    ap.add_argument("targets", nargs="+", help="One or more .glb files, directories, or glob patterns")
    ap.add_argument("--require-pbr", action="store_true", help="Fail if embedded baseColor + roughness/normal PBR maps are absent")
    ap.add_argument("--require-rig", action="store_true", help="Fail if glTF skins / JOINTS_0 / WEIGHTS_0 are absent")
    ap.add_argument("--require-animation", action="store_true", help="Fail if positive-duration animations are absent")
    ap.add_argument("--no-grounding-check", action="store_true", help="Downgrade min_y_m floor grounding checks to warnings")
    ap.add_argument("--grounding-tol", type=float, default=0.05, help="Max allowed |min_y_m| deviation in meters (default 0.05)")
    ap.add_argument("--max-mb", type=float, default=None, help="Optional max .glb file size in MB")
    ap.add_argument("--min-faces", type=int, default=1, help="Minimum triangle/face count (default 1)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON receipt")
    ap.add_argument("--quiet", action="store_true", help="Only print summary JSON")
    args = ap.parse_args(argv)

    paths = _expand_targets(args.targets)
    if not paths:
        print(json.dumps({"error": "No matching .glb files found", "targets": args.targets}), file=sys.stderr)
        return 1

    receipt = audit_batch(
        paths,
        require_pbr=args.require_pbr,
        require_rig=args.require_rig,
        require_animation=args.require_animation,
        check_grounding=not args.no_grounding_check,
        grounding_tol_m=args.grounding_tol,
        max_file_mb=args.max_mb,
        min_faces=args.min_faces,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.quiet:
        for r in receipt["assets"]:
            tag = "PASS" if r["passed"] else "FAIL"
            g = r.get("geometry", {})
            m = r.get("materials", {})
            rg = r.get("rigging", {})
            print(
                f"[{tag}] {r['name']:34s} "
                f"meshes={g.get('mesh_count', 0):3d} faces={g.get('faces', 0):6d} "
                f"minY={g.get('min_y_m', 0.0):+7.4f}m "
                f"PBR={'Y' if m.get('has_pbr_maps') else 'N'}(img={m.get('embedded_images', 0)}) "
                f"rig={rg.get('joint_count', 0):2d}j/{rg.get('animation_count', 0)}a "
                f"nanW={rg.get('nan_weights', 0)} ({r.get('file_mb', 0):.2f}MB)"
            )
            for f in r.get("failures", []):
                print(f"       ERROR: {f}")
        s = receipt["summary"]
        print(f"=== Asset Quality Gate: {s['passed']}/{s['total']} PASSED (rigged={s['rigged_count']}, animated={s['animated_count']}, pbr={s['pbr_textured_count']}) ===")
    else:
        print(json.dumps(receipt["summary"]))

    return 0 if receipt["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
