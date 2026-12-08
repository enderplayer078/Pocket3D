"""Phase 8 Live Local Parametric 3D Studio + RAG-Remix Backend for Pocket3D (`web/serve.py`).

Uses zero third-party web frameworks (stdlib Python only in the HTTP server process), delegating:
  - Live parametric `.glb` compilation (~50-150ms) to a persistent warm `.venvs/sand3d-bpy` worker
  - Neural 256-d Mode E RAG & Local Closed-Loop 3D generation to `.venvs/wepm-mlx` subprocess jobs
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
WEB_DIR = ROOT / "web"
LIVE_DIR = WEB_DIR / "assets" / "live"
RAG_THUMB_DIR = WEB_DIR / "assets" / "rag_thumbs"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"
RAG5000_DIR = INDEX_DIR / "rag_5000"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MLX_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"
WORKER_SCRIPT = ROOT / "src" / "studio" / "sand3d_worker.py"
GEN_JOB_SCRIPT = ROOT / "src" / "studio" / "live_generate_job.py"

sys.path.insert(0, str(ROOT / "src"))
from studio.parametric import STARTER_TEMPLATES, apply_parameters, extract_parameters  # noqa: E402

BANNED_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "http", "urllib",
    "requests", "pathlib", "ctypes", "importlib", "builtins", "pty", "signal",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}

THAI_SYNONYMS: dict[str, list[str]] = {
    "ขวด": ["bottle", "beerbottle", "beverage", "drink", "jar"],
    "เบียร์": ["beerbottle", "bottle", "beverage"],
    "ตะหลิว": ["spatula", "kitchenware"],
    "ช้อน": ["spoon", "kitchenware"],
    "เทียน": ["candle", "decor"],
    "ค้อน": ["hammer", "tool"],
    "กระป๋อง": ["canister", "lubricant", "grease", "can", "consumable"],
    "สเปรย์": ["lubricant", "grease", "canister", "spray"],
    "ไม้บรรทัด": ["ruler", "measurement", "speedsquare"],
    "มิเตอร์": ["multimeter", "testingtool"],
    "โช้ค": ["strut", "suspension"],
    "เครื่องมือ": ["tool", "hammer", "wrench", "screwdriver"],
    "ครัว": ["kitchenware", "spatula", "spoon", "bowl", "pot"],
    "อาหาร": ["food", "produce", "egg", "peach", "fruit", "beverage"],
    "แก้ว": ["cup", "mug", "glass", "bottle"],
    "จาน": ["plate", "dish", "bowl"],
    "กล่อง": ["box", "container", "case"],
    "โคมไฟ": ["lamp", "light", "lantern"],
    "เก้าอี้": ["chair", "stool", "seat", "bench", "furniture"],
    "โต๊ะ": ["table", "desk", "stand", "furniture"],
    "น็อต": ["bolt", "nut", "screw", "flange", "mechanical", "cad"],
    "เฟือง": ["gear", "mechanical", "cad", "wheel"],
    "ลูกบอล": ["ball", "sphere", "orb"],
    "หุ่นยนต์": ["robot", "articraft", "axis", "module", "joint"],
    "มีด": ["knife", "blade", "cutlery", "kitchenware"],
    "ส้อม": ["fork", "cutlery", "kitchenware"],
    "แจกัน": ["vase", "pot", "urn", "decor"],
    "ถ้วย": ["cup", "bowl", "mug", "tableware"],
    "หม้อ": ["pot", "pan", "cookware", "kitchenware"],
    "รองเท้า": ["shoe", "boot", "footwear"],
    "แว่นตา": ["glasses", "eyewear"],
    "นาฬิกา": ["clock", "watch"],
    "กล้อง": ["camera", "lens"],
    "รถ": ["car", "vehicle", "truck", "wheel"],
    "ประตู": ["door", "gate", "frame"],
    "ชั้นวาง": ["shelf", "rack", "cabinet", "storage"],
}


def check_sand3d_safety(code: str) -> tuple[bool, str | None]:
    """AST Safety Gate supporting both `def build():` and top-level `sand3d-cad` scripts."""
    if not code or not code.strip():
        return False, "Code is empty."
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError on line {e.lineno}: {e.msg}"

    imports_s3d = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod in BANNED_IMPORTS:
                    return False, f"Blocked unsafe import: '{mod}'"
                if mod == "sand3d":
                    imports_s3d = True
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BANNED_IMPORTS:
                return False, f"Blocked unsafe import: '{mod}'"
            if mod == "sand3d":
                imports_s3d = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                return False, f"Blocked unsafe call: '{node.func.id}()'"
    if not imports_s3d:
        return False, "Code must include `import sand3d as s3d`."
    return True, None


class WarmSand3DBuilder:
    """Thread-safe persistent sand3d+bpy subprocess pool (~50-150ms warm builds)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._ready = False
        LIVE_DIR.mkdir(parents=True, exist_ok=True)

    def _start_locked(self) -> None:
        self._stop_locked()
        if not SAND3D_PYTHON.is_file():
            raise RuntimeError(f"Missing sand3d venv Python at {SAND3D_PYTHON}")
        proc = subprocess.Popen(
            [str(SAND3D_PYTHON), "-u", str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if not line:
            err = (proc.stderr.read() if proc.stderr else "")[:400]
            raise RuntimeError(f"Warm sand3d worker failed to start: {err}")
        hdr = json.loads(line)
        if not hdr.get("ready"):
            raise RuntimeError(f"Unexpected worker handshake: {hdr}")
        self._proc = proc
        self._ready = True

    def _stop_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        self._ready = False

    def is_warm(self) -> bool:
        return self._ready and self._proc is not None and self._proc.poll() is None

    def warmup_async(self) -> None:
        def _run() -> None:
            with self._lock:
                if not self.is_warm():
                    try:
                        self._start_locked()
                    except Exception:
                        pass

        threading.Thread(target=_run, daemon=True).start()

    def _prune_live_cache(self, max_files: int = 40) -> None:
        glbs = sorted(LIVE_DIR.glob("live_*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in glbs[max_files:]:
            old.unlink(missing_ok=True)

    def compile_code(self, code: str, *, timeout: float = 18.0) -> dict[str, Any]:
        safe_ok, safe_err = check_sand3d_safety(code)
        if not safe_ok:
            return {"ok": False, "error": safe_err}

        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:14]
        glb_name = f"live_{digest}.glb"
        glb_path = LIVE_DIR / glb_name

        with self._lock:
            if not self.is_warm():
                self._start_locked()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

            req = json.dumps({"code": code, "glb_path": str(glb_path)}) + "\n"
            result_box: list[dict[str, Any] | None] = [None]
            err_box: list[str | None] = [None]

            def _io() -> None:
                try:
                    self._proc.stdin.write(req)
                    self._proc.stdin.flush()
                    resp_line = self._proc.stdout.readline()
                    if not resp_line:
                        err_box[0] = "Worker closed stdout unexpectedly"
                        return
                    result_box[0] = json.loads(resp_line)
                except Exception as exc:
                    err_box[0] = str(exc)

            t = threading.Thread(target=_io, daemon=True)
            t.start()
            t.join(timeout=timeout)
            if t.is_alive():
                self._stop_locked()
                return {"ok": False, "error": f"Build timed out after {timeout:.0f}s (worker restarted cleanly)."}
            if err_box[0] or result_box[0] is None:
                self._stop_locked()
                return {"ok": False, "error": err_box[0] or "Unknown worker error"}

            res = result_box[0]
            if res.get("ok"):
                res["glb_url"] = f"./assets/live/{glb_name}?t={int(time.time() * 1000)}"
                self._prune_live_cache()
            return res


class LiveStudioBackend:
    """Orchestrates live parametric rebuilds, 120-asset RAG-Remix, and async Local M4 VLM jobs."""

    def __init__(self) -> None:
        self.builder = WarmSand3DBuilder()
        self.builder.warmup_async()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()
        self._rag_meta: list[dict[str, Any]] = []
        self._rag_is_5000: bool = False
        rag5000_meta = RAG5000_DIR / "rag_5000_meta.json"
        if rag5000_meta.is_file():
            self._rag_meta = json.loads(rag5000_meta.read_text(encoding="utf-8"))
            self._rag_is_5000 = True
        else:
            meta_path = INDEX_DIR / "simready_meta.json"
            if meta_path.is_file():
                self._rag_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        RAG_THUMB_DIR.mkdir(parents=True, exist_ok=True)
        LIVE_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ Discovery
    def discover_models(self) -> list[dict[str, Any]]:
        """Auto-discover local MLX models in models/ (auto-promotes Phase 6 4B-v2 once merged!)."""
        catalog = [
            (
                "WePM-4B-MLX-Pocket3D-SFT",
                "WePM-4B Pocket3D SFT (High-Fidelity Multi-Part · vis=0.85)",
                "WePM-4B Pocket3D SFT (รูปทรงคมสุด vis=0.85 + ซ่อมโค้ด 3 รอบ)",
                "4B · ~4.1 GiB",
                True,
            ),
            (
                "WePM-4B-MLX-Pocket3D-v2",
                "WePM-4B Pocket3D v2 GRPO (90% Pass@1 Fast)",
                "WePM-4B Pocket3D v2 GRPO (คอมไพล์ผ่านรอบแรก 90%)",
                "4B · ~4.1 GiB",
                True,
            ),
            (
                "WePM-2B-MLX-Pocket3D-GRPO",
                "WePM-2B Pocket3D GRPO (Phase 3–4 · Light RAM)",
                "WePM-2B Pocket3D GRPO (ประหยัด RAM · Phase 3–4)",
                "2B · ~2.8 GiB",
                False,
            ),
            (
                "WePM-2B-MLX-Pocket3D-rsLoRA",
                "WePM-2B rsLoRA SFT (Phase 2)",
                "WePM-2B rsLoRA SFT (Phase 2)",
                "2B · ~2.6 GiB",
                False,
            ),
            (
                "WePocketModel1.0-4B-MLX",
                "WePM-4B Base (Untuned · 91.2% RAG)",
                "WePM-4B Base (ยังไม่เทรน · RAG 91.2%)",
                "4B · ~4.0 GiB",
                False,
            ),
            (
                "WePocketModel1.0-2B-MLX",
                "WePM-2B Base (Untuned)",
                "WePM-2B Base (ยังไม่เทรน)",
                "2B · ~2.5 GiB",
                False,
            ),
        ]
        found: list[dict[str, Any]] = []
        default_assigned = False
        for folder, label_en, label_th, badge, preferred in catalog:
            p = MODELS_DIR / folder
            if p.is_dir() and (p / "config.json").is_file():
                is_def = preferred and not default_assigned
                if is_def:
                    default_assigned = True
                found.append(
                    {
                        "id": folder,
                        "label_en": label_en,
                        "label_th": label_th,
                        "badge": badge,
                        "is_default": is_def,
                    }
                )
        if found and not default_assigned:
            found[0]["is_default"] = True
        return found

    def get_status(self) -> dict[str, Any]:
        models = self.discover_models()
        rag_indexes = []
        if (RAG5000_DIR / "rag_5000_wepm4b.npz").is_file():
            rag_indexes.append({"id": "rag_5000", "label": "WePM-4B RAG-3613 (4 Datasets · 256-d)", "size": len(self._rag_meta)})
        if (INDEX_DIR / "simready_wepm4b.npz").is_file():
            rag_indexes.append({"id": "wepm4b", "label": "WePM-4B SimReady-120 (91.2% R@5)", "size": 120})
        if (INDEX_DIR / "simready_wepm2b.npz").is_file():
            rag_indexes.append({"id": "wepm2b", "label": "WePM-2B SimReady-120 (85.3% R@5)", "size": 120})
        return {
            "ok": True,
            "live_api": True,
            "warm_blender_ready": self.builder.is_warm(),
            "mlx_ready": MLX_PYTHON.is_file(),
            "models": models,
            "rag_count": len(self._rag_meta),
            "rag_indexes": rag_indexes,
            "has_4b_v2": any(m["id"] == "WePM-4B-MLX-Pocket3D-v2" for m in models),
        }

    # ------------------------------------------------------------------ Presets
    def get_presets(self) -> dict[str, Any]:
        presets: list[dict[str, Any]] = []
        # 1. Built-in curated multi-part & CAD starter templates
        for tpl in STARTER_TEMPLATES:
            params = [p.to_public() for p in extract_parameters(tpl["code"])]
            presets.append(
                {
                    "id": tpl["id"],
                    "name_en": tpl["name_en"],
                    "name_th": tpl["name_th"],
                    "family": tpl["family"],
                    "category": "starter",
                    "desc_en": tpl["desc_en"],
                    "desc_th": tpl["desc_th"],
                    "code": tpl["code"],
                    "params": params,
                    "thumb_url": None,
                }
            )

        # 2. Full SimReady-10 Ground Truth recipes (real dataset code, untruncated!)
        val_jsonl = DATA_DIR / "validation.jsonl"
        sim10_order = [
            ("simready-kitchenware_spatula_h01", "Kitchen Spatula H01 (SimReady)", "ตะหลิว H01 (SimReady)"),
            ("simready-food_beverage_beerBottle_h01", "Glass Bottle H01 (SimReady)", "ขวดแก้ว H01 (SimReady)"),
            ("simready-consumable_lubricant_grease_white_lithium_a01", "Lubricant Canister (SimReady)", "กระป๋องสเปรย์จาระบี (SimReady)"),
            ("simready-kitchenware_spatula_i02", "Slotted Spatula I02 (SimReady)", "ตะหลิวมีร่อง I02 (SimReady)"),
            ("simready-decor_candle_h01", "Jar Candle H01 (SimReady)", "เทียนหอม H01 (SimReady)"),
            ("simready-tool_hammer_a03", "Claw Hammer A03 (SimReady)", "ค้อนหงอน A03 (SimReady)"),
            ("simready-kitchenware_spoon_k01", "Serving Spoon K01 (SimReady)", "ช้อน K01 (SimReady)"),
        ]
        if val_jsonl.is_file():
            val_map = {
                r["id"]: r
                for r in (json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
            }
            for rid, name_en, name_th in sim10_order:
                row = val_map.get(rid)
                if not row:
                    continue
                prog_p = DATA_DIR / row["program_path"]
                if not prog_p.is_file():
                    continue
                code = prog_p.read_text(encoding="utf-8").strip()
                params = [p.to_public() for p in extract_parameters(code)]
                slug = rid.replace("simready-", "")
                thumb_rel = f"./assets/targets/{slug}.png" if (WEB_DIR / "assets" / "targets" / f"{slug}.png").is_file() else None
                presets.append(
                    {
                        "id": rid,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": row.get("family", "SimReady"),
                        "category": "simready",
                        "desc_en": f"Real Sandflow SimReady recipe ({len(params)} auto-detected parameters) — resize dimensions or swap materials live.",
                        "desc_th": f"สูตร 3D จริงจากชุดข้อมูล SimReady (พบ {len(params)} พารามิเตอร์อัตโนมัติ) — ปรับสัดส่วนและวัสดุสดได้ทันที",
                        "code": code,
                        "params": params,
                        "thumb_url": thumb_rel,
                    }
                )
        return {"ok": True, "presets": presets}

    # ------------------------------------------------------------------ Parse & Rebuild
    def parse_params(self, code: str) -> dict[str, Any]:
        safe_ok, safe_err = check_sand3d_safety(code)
        params = [p.to_public() for p in extract_parameters(code)] if safe_ok else []
        return {"ok": safe_ok, "error": safe_err, "params": params}

    def rebuild(self, code: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        patched = apply_parameters(code, overrides) if overrides else code
        res = self.builder.compile_code(patched)
        params = [p.to_public() for p in extract_parameters(patched)] if res.get("ok") else [p.to_public() for p in extract_parameters(code)]
        res["code"] = patched
        res["params"] = params
        return res

    # ------------------------------------------------------------------ RAG-Remix Search
    def _ensure_rag_thumb(self, render_rel_or_abs: str | None) -> str | None:
        if not render_rel_or_abs:
            return None
        src = Path(render_rel_or_abs)
        if not src.is_absolute():
            cand_5000 = RAG5000_DIR / src
            src = cand_5000 if cand_5000.is_file() else (DATA_DIR / src)
        if not src.is_file():
            return None
        dst = RAG_THUMB_DIR / src.name
        if not dst.is_file():
            try:
                shutil.copy2(src, dst)
            except Exception:
                return None
        return f"./assets/rag_thumbs/{src.name}"

    def _expand_query_tokens(self, query: str) -> list[str]:
        q = query.strip().lower()
        tokens = [t for t in re.split(r"[\s,/_-]+", q) if t]
        expanded = list(tokens)
        for th_word, en_list in THAI_SYNONYMS.items():
            if th_word in q:
                expanded.extend(en_list)
        return list(dict.fromkeys(expanded))

    def rag_search(self, query: str, *, top_k: int = 8, mode: str = "fast") -> dict[str, Any]:
        q = (query or "").strip()
        if mode == "neural" and q and MLX_PYTHON.is_file():
            models = self.discover_models()
            # Prefer WePM-4B-MLX (91.2% R@5!) for neural Mode E retrieval when available
            rag_model = next((m["id"] for m in models if "4b" in m["id"].lower()), models[0]["id"] if models else None)
            if rag_model:
                proc = subprocess.run(
                    [
                        str(MLX_PYTHON),
                        str(GEN_JOB_SCRIPT),
                        "rag",
                        "--model-dir",
                        str(MODELS_DIR / rag_model),
                        "--query",
                        q,
                        "--top-k",
                        str(top_k),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                for line in proc.stdout.splitlines():
                    if line.startswith("__LIVE_JSON__"):
                        data = json.loads(line[len("__LIVE_JSON__") :])
                        for hit in data.get("hits", []):
                            hit["thumb_url"] = self._ensure_rag_thumb(hit.pop("render_path", None))
                            hit["name"] = hit["id"].replace("simready-", "").replace("_", " ")
                        return data

        # Fast instant search (<25ms) across all indexed assets (3,613 RAG-5000 or 120 SimReady)
        tokens = self._expand_query_tokens(q)
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, row in enumerate(self._rag_meta):
            rid = row.get("id", "")
            fam = row.get("family", "")
            src_tag = row.get("source", "")
            hay = f"{rid} {fam} {src_tag}".lower().replace("_", " ").replace("-", " ")
            if not tokens:
                # Diverse default showcase: prefer multi-part items across domains
                parts_bonus = min(int(row.get("ast_parts", 1)), 5) * 0.02
                score = 0.85 + parts_bonus - idx * 0.0001
            else:
                hits_cnt = sum(1 for tok in tokens if tok in hay)
                if hits_cnt == 0:
                    continue
                exact_bonus = 0.25 if any(tok in fam.lower() for tok in tokens) else 0.0
                score = min(0.99, 0.55 + 0.35 * (hits_cnt / len(tokens)) + exact_bonus)
            scored.append((score, row))

        # If query had no keyword match, show diverse top items with a polite hint
        fallback_used = False
        if not scored and self._rag_meta:
            fallback_used = True
            seen_fams: set[str] = set()
            for row in self._rag_meta:
                if row.get("family") not in seen_fams:
                    seen_fams.add(row.get("family", ""))
                    scored.append((0.40, row))
                if len(scored) >= top_k:
                    break

        scored.sort(key=lambda x: x[0], reverse=True)
        out_hits = []
        for sc, row in scored[:top_k]:
            if self._rag_is_5000:
                code = str(row.get("program", "")).strip()
                thumb_ref = row.get("thumb")
                clean_name = re.sub(r"^(simready|objaverse|articraft|zero-to-cad)-", "", row["id"]).replace("_", " ")
                if re.fullmatch(r"[0-9a-f\-]{16,}", clean_name) or len(clean_name) > 36:
                    clean_name = f"{row.get('family', '3D Asset')} · {clean_name[:8]}"
            else:
                prog_p = DATA_DIR / row["program_path"]
                code = prog_p.read_text(encoding="utf-8").strip() if prog_p.is_file() else ""
                thumb_ref = row.get("render")
                clean_name = row["id"].replace("simready-", "").replace("_", " ")
            out_hits.append(
                {
                    "id": row["id"],
                    "name": clean_name,
                    "family": row.get("family", "object"),
                    "source": row.get("source", "simready").replace("_train", ""),
                    "similarity": round(float(sc), 3),
                    "thumb_url": self._ensure_rag_thumb(thumb_ref),
                    "code": code,
                    "params_count": len(extract_parameters(code)),
                }
            )
        return {
            "ok": True,
            "mode": "fast_keyword",
            "fallback": fallback_used,
            "total_indexed": len(self._rag_meta),
            "hits": out_hits,
        }

    # ------------------------------------------------------------------ Async Local AI Generation
    def start_generate_job(
        self,
        *,
        prompt: str,
        image_b64: str | None = None,
        model_id: str | None = None,
        max_iters: int = 3,
    ) -> dict[str, Any]:
        if not MLX_PYTHON.is_file():
            return {"ok": False, "error": "Local MLX Python venv not found."}
        models = self.discover_models()
        if not models:
            return {"ok": False, "error": "No local MLX models found in models/."}

        chosen = next((m["id"] for m in models if m["id"] == model_id), None)
        if chosen is None:
            chosen = next((m["id"] for m in models if m["is_default"]), models[0]["id"])

        job_id = f"gen_{uuid.uuid4().hex[:8]}"
        job_dir = LIVE_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        prog_file = job_dir / "progress.json"

        img_path: Path | None = None
        if image_b64:
            # Strip optional data:image/...;base64, prefix
            b64_clean = image_b64.split(",", 1)[-1]
            raw_bytes = base64.b64decode(b64_clean)
            img_path = job_dir / "input_image.png"
            img_path.write_bytes(raw_bytes)

        init_state = {
            "job_id": job_id,
            "prompt": prompt.strip() or ("2D Reference Image" if img_path else "3D object"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "queued",
            "step": 1,
            "total_steps": 4,
            "stage_en": f"Starting local MLX job on MacBook Air M4 ({chosen})...",
            "stage_th": f"กำลังเริ่มงานสร้าง 3D บน MacBook Air M4 ({chosen})...",
            "model": chosen,
        }
        prog_file.write_text(json.dumps(init_state, ensure_ascii=False), encoding="utf-8")
        with self._jobs_lock:
            self._jobs[job_id] = {"progress_file": prog_file, "job_dir": job_dir, "state": init_state}

        def _worker() -> None:
            cmd = [
                str(MLX_PYTHON),
                "-u",
                str(GEN_JOB_SCRIPT),
                "generate",
                "--job-id",
                job_id,
                "--model-dir",
                str(MODELS_DIR / chosen),
                "--prompt",
                prompt.strip() or "3D object",
                "--out-dir",
                str(job_dir),
                "--progress-file",
                str(prog_file),
                "--max-iters",
                str(max(1, min(3, int(max_iters)))),
            ]
            if img_path is not None:
                cmd.extend(["--image", str(img_path)])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                parsed = None
                for line in proc.stdout.splitlines():
                    if line.startswith("__LIVE_JSON__"):
                        parsed = json.loads(line[len("__LIVE_JSON__") :])
                if parsed is None:
                    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
                    parsed = {
                        "status": "error",
                        "ok": False,
                        "error": " | ".join(err_tail) or f"Exit code {proc.returncode}",
                    }
                else:
                    # Convert local filesystem paths into web-servable ./assets/live/... URLs
                    if parsed.get("best_glb_path") and Path(parsed["best_glb_path"]).is_file():
                        rel = Path(parsed["best_glb_path"]).relative_to(WEB_DIR)
                        parsed["glb_url"] = f"./{rel.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("best_render_path") and Path(parsed["best_render_path"]).is_file():
                        rel_r = Path(parsed["best_render_path"]).relative_to(WEB_DIR)
                        parsed["render_url"] = f"./{rel_r.as_posix()}?t={int(time.time() * 1000)}"
                    if img_path is not None and img_path.is_file():
                        rel_i = img_path.relative_to(WEB_DIR)
                        parsed["input_image_url"] = f"./{rel_i.as_posix()}"
                    parsed.setdefault("prompt", init_state["prompt"])
                    parsed.setdefault("created_at", init_state["created_at"])
                parsed["job_id"] = job_id
                prog_file.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
                with self._jobs_lock:
                    self._jobs[job_id]["state"] = parsed
            except Exception as exc:
                err_state = {"job_id": job_id, "status": "error", "ok": False, "error": str(exc)}
                prog_file.write_text(json.dumps(err_state, ensure_ascii=False), encoding="utf-8")
                with self._jobs_lock:
                    self._jobs[job_id]["state"] = err_state

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "job_id": job_id, "model": chosen}

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
        if not entry:
            return {"ok": False, "status": "not_found", "error": f"Unknown job_id: {job_id}"}
        pf: Path = entry["progress_file"]
        if pf.is_file():
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
                data["job_id"] = job_id
                return data
            except Exception:
                pass
        return entry["state"]

    # ------------------------------------------------------------------ Generated History Gallery
    def list_history(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if not LIVE_DIR.is_dir():
            return {"ok": True, "items": items}
        dirs = sorted(
            [p for p in LIVE_DIR.glob("gen_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for jdir in dirs[:40]:
            pf = jdir / "progress.json"
            if not pf.is_file():
                continue
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                continue
            job_id = data.get("job_id") or jdir.name
            if data.get("status") not in ("done", "error"):
                continue
            glb_url = data.get("glb_url")
            if not glb_url:
                best_glb = jdir / "glb" / f"{job_id}_best.glb"
                if best_glb.is_file():
                    glb_url = f"./{best_glb.relative_to(WEB_DIR).as_posix()}"
            render_url = data.get("render_url")
            if not render_url:
                best_ren = jdir / "renders" / f"{job_id}_best_4view.png"
                if best_ren.is_file():
                    render_url = f"./{best_ren.relative_to(WEB_DIR).as_posix()}"
            input_img = jdir / "input_image.png"
            input_image_url = f"./{input_img.relative_to(WEB_DIR).as_posix()}" if input_img.is_file() else None
            created_at = data.get("created_at") or time.strftime("%Y-%m-%d %H:%M", time.localtime(pf.stat().st_mtime))
            best_att = None
            atts = data.get("attempts") or []
            b_idx = int(data.get("best_attempt_idx") or 1)
            if 1 <= b_idx <= len(atts):
                best_att = atts[b_idx - 1]
            items.append(
                {
                    "job_id": job_id,
                    "prompt": data.get("prompt") or ("2D Image Upload" if input_image_url else job_id),
                    "created_at": created_at,
                    "model": data.get("model") or "Local MLX",
                    "status": data.get("status"),
                    "best_build_ok": bool(data.get("best_build_ok")),
                    "best_composite": float(data.get("best_composite") or 0.0),
                    "best_reward": float(data.get("best_reward") or 0.0),
                    "mesh_count": int((best_att or {}).get("mesh_count") or 0),
                    "faces": int((best_att or {}).get("faces") or 0),
                    "total_seconds": float(data.get("total_seconds") or 0.0),
                    "peak_memory_gib": float(data.get("peak_memory_gib") or 0.0),
                    "glb_url": glb_url,
                    "render_url": render_url,
                    "input_image_url": input_image_url,
                    "code": data.get("code") or "",
                    "params": data.get("params") or [],
                    "attempts": atts,
                }
            )
        return {"ok": True, "items": items}

    def delete_history(self, job_id: str) -> dict[str, Any]:
        if not re.match(r"^gen_[a-f0-9]{6,16}$", job_id or ""):
            return {"ok": False, "error": "Invalid job_id"}
        target = (LIVE_DIR / job_id).resolve()
        if target.parent != LIVE_DIR.resolve() or not target.is_dir():
            return {"ok": False, "error": "History item not found"}
        shutil.rmtree(target)
        with self._jobs_lock:
            self._jobs.pop(job_id, None)
        return {"ok": True, "deleted": job_id}
