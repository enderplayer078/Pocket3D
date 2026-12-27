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
import os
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
RAG_RICH_DIR = INDEX_DIR / "rag_rich"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MLX_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"
MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
SPEECH_PYTHON = ROOT / ".venvs" / "speech-mlx" / "bin" / "python"
WORKER_SCRIPT = ROOT / "src" / "studio" / "sand3d_worker.py"
GEN_JOB_SCRIPT = ROOT / "src" / "studio" / "live_generate_job.py"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from rag_3d.retriever import THAI_TO_EN_LEXICON  # noqa: E402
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
                if mod in ("sand3d", "p3d_kit"):
                    imports_s3d = True
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BANNED_IMPORTS:
                return False, f"Blocked unsafe import: '{mod}'"
            if mod in ("sand3d", "p3d_kit"):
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
        self._rag_index_tag: str = "simready"
        rag_rich_meta = RAG_RICH_DIR / "rag_rich_meta.json"
        rag5000_meta = RAG5000_DIR / "rag_5000_meta.json"
        if rag_rich_meta.is_file():
            self._rag_meta = json.loads(rag_rich_meta.read_text(encoding="utf-8"))
            self._rag_is_5000 = True
            self._rag_index_tag = "rag_rich"
        elif rag5000_meta.is_file():
            self._rag_meta = json.loads(rag5000_meta.read_text(encoding="utf-8"))
            self._rag_is_5000 = True
            self._rag_index_tag = "rag_5000"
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
                "PocketVoxel-Coder-7B-v7-GRPO-MLX",
                "PocketVoxel-Coder-7B-v7 GRPO (Lossless BF16 LoRA · Open-Vocab 32³–256³)",
                "PocketVoxel-Coder-7B-v7 GRPO (เทรนใหม่ v7 · Lossless BF16 LoRA · ปั้นได้ทุกสิ่ง 32³–256³)",
                "7B-v7 · ~5.2 GiB",
                True,
            ),
            (
                "PocketVoxel-Coder-7B-v7-SFT-MLX",
                "PocketVoxel-Coder-7B-v7 SFT (Lossless BF16 LoRA · PocketVoxel-5K)",
                "PocketVoxel-Coder-7B-v7 SFT (เทรน PocketVoxel-5K · Lossless BF16 LoRA)",
                "7B-v7 · ~5.2 GiB",
                True,
            ),
            (
                "Pocket3D-Coder-7B-v5-MLX-4bit",
                "Pocket3D-Coder-7B-v5 (Track A v5 · Lossless BF16 LoRA · Multi-Part CAD)",
                "Pocket3D-Coder-7B-v5 (เทรนใหม่ Track A v5 · Lossless BF16 LoRA · ปั้นแยกชิ้น)",
                "7B-v5 · ~5.2 GiB",
                True,
            ),
            (
                "Pocket3D-Architect-4B-v5-MLX",
                "Pocket3D-Architect-4B-v5 (8-bit Multimodal VLM Blueprint & 4-Point Audit)",
                "Pocket3D-Architect-4B-v5 (VLM 8-bit แตกชิ้นส่วนจากภาพ 2D + ตรวจคุณภาพ)",
                "4B-v5 · ~6.2 GiB",
                False,
            ),
            (
                "WePM-4B-v9-WiSE25-MLX",
                "WePM-4B v9 WiSE-FT λ=0.25 (E11 Champion · 0.876 Mean · 92% Route · 1.67% Leak)",
                "WePM-4B v9 WiSE-FT λ=0.25 (แชมป์ E11 · 0.876 รวม · Route 92% · รั่ว 1.67%)",
                "4B-E11 · ~4.06 GiB",
                True,
            ),
            (
                "WePM-4B-v9-WiSE45-MLX",
                "WePM-4B v9 WiSE-FT λ=0.45 (E11 Recolor Specialist · 98.1% F1 · 0.879 Shading)",
                "WePM-4B v9 WiSE-FT λ=0.45 (แชมป์เปลี่ยนสี E11 · F1 98.1% · แสงเงา 0.879)",
                "4B-E11 · ~4.06 GiB",
                False,
            ),
            (
                "Qwen2.5-Coder-7B-Instruct-4bit",
                "Qwen2.5-Coder-7B 4-bit (Base Retrieve-then-Edit & Room Planner)",
                "Qwen2.5-Coder-7B 4-bit (โมเดลพื้นฐาน Retrieve-then-Edit และวางผังห้อง)",
                "7B · ~4.7 GiB",
                True,
            ),
            (
                "WePM-4B-MLX-Pocket3D-SFT",
                "WePM-4B Pocket3D SFT (Champion Image-to-Code · 100% SimReady-10)",
                "WePM-4B Pocket3D SFT (แชมป์ภาพ→โค้ด 100% SimReady-10 + Critic)",
                "4B · ~4.2 GiB",
                True,
            ),
            (
                "Qwen3-8B-4bit",
                "Qwen3-8B 4-bit MLX (Retrieve-then-Edit Runner-up · 87.5%)",
                "Qwen3-8B 4-bit MLX (อันดับ 2 Retrieve-then-Edit · 87.5%)",
                "8B · ~5.1 GiB",
                False,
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
            if p.is_dir() and ((p / "config.json").is_file() or (p / "pocket3d_runtime_adapter.json").is_file()):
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

    def discover_mesh_engines(self) -> list[dict[str, Any]]:
        engines: list[dict[str, Any]] = []
        if not MESH_PYTHON.is_file():
            return engines
        has_tsr = (MODELS_DIR / "TripoSR-weights" / "model.ckpt").is_file()
        has_hy = (MODELS_DIR / "Hunyuan3D-2mini" / "hunyuan3d-dit-v2-mini-turbo" / "model.fp16.safetensors").is_file()
        has_hy_v2 = (MODELS_DIR / "Hunyuan3D-2" / "hunyuan3d-dit-v2-0-turbo" / "model.fp16.safetensors").is_file()
        has_hy_mv = (MODELS_DIR / "Hunyuan3D-2mv" / "hunyuan3d-dit-v2-mv-turbo" / "model.fp16.safetensors").is_file()
        if has_hy:
            engines.append(
                {
                    "id": "aligned_uv_auto",
                    "label_en": "Pocket3D v9.8 Auto · Smart 2mini↔1.1B + SAM2 Multi-Mesh + True PBR (Recommended)",
                    "label_th": "Pocket3D v9.8 อัตโนมัติ · สลับ 2mini↔1.1B + แยกชิ้น SAM2 + True PBR (แนะนำ!)",
                    "is_default": True,
                }
            )
            engines.append(
                {
                    "id": "aligned_uv",
                    "label_en": "E13+E16+E17 · Hunyuan3D-2mini (0.6B) + Thin-Part Rescue + SAM2 & True PBR (8.53/10)",
                    "label_th": "E13+E16+E17 · Hunyuan3D-2mini (0.6B) + กันก้านบางหาย + SAM2 & True PBR (8.53/10)",
                    "is_default": False,
                }
            )
        if has_hy_v2:
            engines.append(
                {
                    "id": "aligned_uv_v2",
                    "label_en": "E14 Flagship · Hunyuan3D-2.0-turbo (1.1B) + 2048px True PBR (Best for Rigid PCB · 9.1/10)",
                    "label_th": "E14 รุ่นใหญ่ · Hunyuan3D-2.0-turbo (1.1B) + True PBR (คมพิเศษสำหรับแผงวงจร 9.1/10)",
                    "is_default": False,
                }
            )
        if has_hy_mv:
            engines.append(
                {
                    "id": "aligned_uv_mv",
                    "label_en": "E15 Multi-View · Hunyuan3D-2mv-turbo (True Multi-View 3D Geometry · 4.6 GB)",
                    "label_th": "E15 Multi-View · Hunyuan3D-2mv-turbo (ปั้น 3D จากหลายมุมพร้อมกัน · 4.6 GB)",
                    "is_default": False,
                }
            )
        if has_tsr and has_hy:
            engines.append(
                {
                    "id": "hybrid_color",
                    "label_en": "Hybrid Hunyuan3D Geometry + TripoSR Vertex Color (Legacy v4)",
                    "label_th": "Hybrid โครง Hunyuan3D + สี Vertex TripoSR (รุ่น v4 เดิม)",
                    "is_default": False,
                }
            )
        if has_tsr:
            engines.append(
                {
                    "id": "triposr",
                    "label_en": "TripoSR (Fast Vertex-Color Mesh · ~3.6 GiB MPS)",
                    "label_th": "TripoSR (เมชมีสีเร็ว ~29 วิ · ~3.6 GiB MPS)",
                    "is_default": not has_hy,
                }
            )
        if has_hy:
            engines.append(
                {
                    "id": "hunyuan3d",
                    "label_en": "Hunyuan3D-2mini-turbo (High-Res Clay Geometry · ~5.7 GiB MPS)",
                    "label_th": "Hunyuan3D-2mini-turbo (โครงละเอียด 300K faces สีเทา · ~5.7 GiB MPS)",
                    "is_default": False,
                }
            )
        return engines

    def _nvidia_nim_status(self) -> dict[str, Any]:
        """Probe opt-in NVIDIA NIM availability without ever exposing any API key characters."""
        try:
            from providers.nvidia_nim import (
                DEFAULT_ARCHITECT_MODEL,
                DEFAULT_OMNI_MODEL,
                DEFAULT_VL_JUDGE_MODEL,
                is_available,
            )

            avail = bool(is_available())
            return {
                "available": avail,
                "vl_judge_model": DEFAULT_VL_JUDGE_MODEL,
                "architect_model": DEFAULT_ARCHITECT_MODEL,
                "omni_model": DEFAULT_OMNI_MODEL,
                "key_source": ".env/env" if avail else "none",
                "f26_vision_fallback": True,
            }
        except Exception:
            return {
                "available": False,
                "vl_judge_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "architect_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
                "omni_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                "key_source": "none",
                "f26_vision_fallback": True,
            }

    def get_status(self) -> dict[str, Any]:
        models = self.discover_models()
        mesh_engines = self.discover_mesh_engines()
        rag_indexes = []
        if (RAG_RICH_DIR / "rag_rich_wepm4b.npz").is_file():
            rag_indexes.append({"id": "rag_rich", "label": f"WePM-4B RAG-Rich ({len(self._rag_meta)} Assets incl. Furniture)", "size": len(self._rag_meta)})
        if (RAG5000_DIR / "rag_5000_wepm4b.npz").is_file():
            rag_indexes.append({"id": "rag_5000", "label": "WePM-4B RAG-3613 (4 Datasets · 256-d)", "size": 3613})
        if (INDEX_DIR / "simready_wepm4b.npz").is_file():
            rag_indexes.append({"id": "wepm4b", "label": "WePM-4B SimReady-120 (91.2% R@5)", "size": 120})
        if (INDEX_DIR / "simready_wepm2b.npz").is_file():
            rag_indexes.append({"id": "wepm2b", "label": "WePM-2B SimReady-120 (85.3% R@5)", "size": 120})
        nim_status = self._nvidia_nim_status()
        local_critic_ready = False
        try:
            from local_vlm.visual_3d_critic import is_critic_model_available

            local_critic_ready = bool(MLX_PYTHON.is_file() and is_critic_model_available())
        except Exception:
            local_critic_ready = False
        return {
            "ok": True,
            "version": "v13.5",
            "milestones": "E01-E36",
            "live_api": True,
            "hybrid_studio": True,
            "warm_blender_ready": self.builder.is_warm(),
            "mlx_ready": MLX_PYTHON.is_file(),
            "mesh_ready": bool(mesh_engines),
            "speech_ready": SPEECH_PYTHON.is_file(),
            "rig_ready": SAND3D_PYTHON.is_file(),
            "retopo_ready": SAND3D_PYTHON.is_file(),
            "exploded_ready": SAND3D_PYTHON.is_file(),
            "hero_fusion_ready": SAND3D_PYTHON.is_file(),
            "cloud_frontier_ready": True,
            "local_3d_critic_available": local_critic_ready,
            "nvidia_nim": nim_status,
            "models": models,
            "mesh_engines": mesh_engines,
            "delight_modes": ["off", "auto", "neural"],
            "room_v2_themes": ["auto", "library", "classroom", "garage", "bedroom", "cafe", "studio"],
            "hero_fusion_zones": ["floor_bay", "desk_top", "rug_center", "display_pedestal"],
            "rag_count": len(self._rag_meta),
            "rag_index_tag": self._rag_index_tag,
            "rag_indexes": rag_indexes,
            "has_4b_v2": any(m["id"] == "WePM-4B-MLX-Pocket3D-v2" for m in models),
        }

    # ------------------------------------------------------------------ Pocket3D v10 Modular Provider Registries (E19-E22)
    def _ssd_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["HF_HOME"] = str(ROOT / "cache" / "hf")
        env["TMPDIR"] = str(ROOT / "cache" / "tmp")
        env["PIP_CACHE_DIR"] = str(ROOT / "cache" / "pip")
        env["TORCH_HOME"] = str(ROOT / "cache" / "torch")
        env["U2NET_HOME"] = str(ROOT / "cache" / "u2net")
        env["HY3DGEN_MODELS"] = str(ROOT / "models")
        env["PYTHONPATH"] = str(ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        return env

    def _speech_availability_map(self) -> tuple[dict[str, bool], dict[str, bool]]:
        """Fast filesystem/env availability probe for ASR & TTS providers (zero heavy ML imports)."""
        has_venv = SPEECH_PYTHON.is_file()
        sm = MODELS_DIR / "speech"
        nim_avail = bool(self._nvidia_nim_status().get("available"))
        asr_avail = {
            "openthaiv21_mlx": has_venv and (sm / "OpenThai2.1-ASR-Offline-MLX").is_dir(),
            "openthaiv21_offline": has_venv and (sm / "OpenThai2.1-ASR-Offline-20261212").is_dir(),
            "poopey_asr": has_venv and (sm / "poopeyasr-50m-onnx").is_dir(),
            "mlx_whisper_turbo": has_venv,
            "thonburian_whisper": has_venv and (sm / "whisper-th-medium-combined").is_dir(),
            "nvidia_omni_30b": nim_avail,
            "http_webhook": bool(os.environ.get("POCKET3D_ASR_WEBHOOK_URL")),
            "teammate_plugin": bool(os.environ.get("POCKET3D_ASR_PLUGIN_SPEC") or os.environ.get("POCKET3D_ASR_PLUGIN_CMD")),
        }
        tts_avail = {
            "macos_say": sys.platform == "darwin" and shutil.which("say") is not None,
            "mms_tts_tha": has_venv and (sm / "mms-tts-tha").is_dir(),
            "f5_tts_thai": has_venv and (sm / "F5-TTS-THAI").is_dir(),
            "http_webhook_tts": bool(os.environ.get("POCKET3D_TTS_WEBHOOK_URL")),
            "teammate_plugin_tts": bool(os.environ.get("POCKET3D_TTS_PLUGIN_SPEC")),
        }
        return asr_avail, tts_avail

    def _ensure_v10_registries(self) -> dict[str, Any]:
        """Lazily register all Pocket3D v10 contract providers without importing torch/mlx/bpy."""
        from contracts import (
            ASR_REGISTRY,
            CONTRACT_VERSION,
            CORE3D_REGISTRY,
            RIG_REGISTRY,
            SCENE_REGISTRY,
            TTS_REGISTRY,
        )
        from speech import register_default_providers

        register_default_providers()
        if "pocket3d_core" not in CORE3D_REGISTRY:
            CORE3D_REGISTRY.register(
                "pocket3d_core",
                "mesh_3d.text_to_3d_pipeline:Pocket3DCoreProvider",
                default=True,
                priority=100,
                description="Pocket3D v10 Core 3D (Smart 2mini/1.1B + E13 Rescue + E16 SAM2 + E17/E19 Delight PBR)",
            )
        # Lazily surface E23 Next-Gen 3D Backbone Pilot & E28-E29 Colab Frontier external adapters (zero heavy ML imports)
        try:
            from mesh_3d.nextgen_backbones import register_nextgen_providers

            register_nextgen_providers()
        except Exception:
            pass
        try:
            from mesh_3d.cloud_trellis2_provider import register_cloud_trellis2_provider

            register_cloud_trellis2_provider()
        except Exception:
            pass
        try:
            from mesh_3d.cloud_rig_retopo_providers import register_cloud_rig_retopo_providers

            register_cloud_rig_retopo_providers()
        except Exception:
            pass
        try:
            from providers.nvidia_nim import register_nvidia_providers

            register_nvidia_providers()
        except Exception:
            pass
        if "local_auto_rigger" not in RIG_REGISTRY:
            RIG_REGISTRY.register(
                "local_auto_rigger",
                "mesh_3d.auto_rig_humanoid:LocalAutoRiggerProvider",
                default=True,
                priority=50,
                description="Pocket3D v10 default unified auto-rigger (routes SAM2 multi-mesh props & A-Pose humanoids)",
            )
        if "local_humanoid_autorig" not in RIG_REGISTRY:
            RIG_REGISTRY.register(
                "local_humanoid_autorig",
                "mesh_3d.auto_rig_humanoid:LocalHumanoidAutoRigProvider",
                priority=30,
                description="Zero-CUDA Blender bpy A-Pose Humanoid Auto-Rigger (21-bone heat+fallback + gait-motion IK)",
            )
        if "local_prop_articulator" not in RIG_REGISTRY:
            RIG_REGISTRY.register(
                "local_prop_articulator",
                "mesh_3d.auto_rig_prop:LocalPropArticulatorProvider",
                priority=20,
                description="Zero-CUDA Blender bpy SAM2 Multi-Mesh articulated prop rigger (rigid 1.0 weights, exact pivots)",
            )
        if "pocket3d_scene_v2" not in SCENE_REGISTRY:
            SCENE_REGISTRY.register(
                "pocket3d_scene_v2",
                "scene_3d.open_scene_composer:Pocket3DSceneComposerV2",
                default=True,
                priority=100,
                description="Pocket3D Track B v2 Theme-Adaptive CC0 + SigLIP + Orient-Anything Isometric Room Composer",
            )
        if "pocket3d_hero_room_fusion" not in SCENE_REGISTRY:
            SCENE_REGISTRY.register(
                "pocket3d_hero_room_fusion",
                "scene_3d.hero_room_fusion:Pocket3DHeroRoomFusionProvider",
                default=False,
                priority=90,
                description="Pocket3D v11 E25 Track A/Rig Hero Asset-in-Room Fusion Composer",
            )
        return {
            "contract_version": CONTRACT_VERSION,
            "asr": ASR_REGISTRY,
            "tts": TTS_REGISTRY,
            "mesh3d": CORE3D_REGISTRY,
            "rig": RIG_REGISTRY,
            "scene": SCENE_REGISTRY,
        }

    def get_speech_providers(self) -> dict[str, Any]:
        """GET /api/speech/providers — E21 modular bilingual ASR & offline TTS provider discovery."""
        regs = self._ensure_v10_registries()
        asr_avail, tts_avail = self._speech_availability_map()
        asr_list = regs["asr"].describe()
        tts_list = regs["tts"].describe()
        for item in asr_list:
            item["available"] = bool(asr_avail.get(item["provider_id"], False))
        for item in tts_list:
            item["available"] = bool(tts_avail.get(item["provider_id"], False))
        return {
            "ok": True,
            "speech_venv_ready": SPEECH_PYTHON.is_file(),
            "asr_env_var": regs["asr"].env_var,
            "tts_env_var": regs["tts"].env_var,
            "active_asr_env": os.environ.get(regs["asr"].env_var) or None,
            "active_tts_env": os.environ.get(regs["tts"].env_var) or None,
            "default_asr": next((x["provider_id"] for x in asr_list if x.get("default")), "openthaiv21_mlx"),
            "default_tts": next((x["provider_id"] for x in tts_list if x.get("default")), "macos_say"),
            "asr_providers": asr_list,
            "tts_providers": tts_list,
            "teammate_swap_guide": {
                "asr_webhook": "export POCKET3D_ASR_PROVIDER=http_webhook POCKET3D_ASR_WEBHOOK_URL=http://127.0.0.1:8001/transcribe",
                "asr_python_plugin": "export POCKET3D_ASR_PROVIDER=teammate_plugin POCKET3D_ASR_PLUGIN_SPEC=my_pkg.asr:CustomWhisperLoRA",
                "asr_cli_plugin": "export POCKET3D_ASR_PROVIDER=teammate_plugin POCKET3D_ASR_PLUGIN_CMD='/path/to/python infer.py {audio_path}'",
                "tts_webhook": "export POCKET3D_TTS_PROVIDER=http_webhook_tts POCKET3D_TTS_WEBHOOK_URL=http://127.0.0.1:8002/synthesize",
            },
        }

    def get_rig_providers(self) -> dict[str, Any]:
        """GET /api/rig/providers — E22 zero-CUDA prop/humanoid & E29 UniRig external auto-rig provider discovery."""
        regs = self._ensure_v10_registries()
        has_bpy = SAND3D_PYTHON.is_file()
        has_unirig = (
            bool(os.environ.get("UNIRIG_REPO_DIR"))
            or bool(os.environ.get("POCKET3D_EXTERNAL_RIG_DIR"))
            or ((ROOT / "results" / "e29_colab_bpt_unirig" / "unirig_outputs").is_dir() and any((ROOT / "results" / "e29_colab_bpt_unirig" / "unirig_outputs").glob("*.glb")))
        )
        rig_list = regs["rig"].describe()
        for item in rig_list:
            pid = item["provider_id"]
            if pid.startswith("local_"):
                item["available"] = has_bpy
            elif pid == "unirig_external":
                item["available"] = has_unirig
            else:
                item["available"] = bool(os.environ.get("POCKET3D_RIG_PROVIDER"))
        return {
            "ok": True,
            "rig_venv_ready": has_bpy,
            "rig_env_var": regs["rig"].env_var,
            "active_rig_env": os.environ.get(regs["rig"].env_var) or None,
            "default_rig": next((x["provider_id"] for x in rig_list if x.get("default")), "local_auto_rigger"),
            "supported_skeletons": ["auto", "prop", "humanoid", "quadruped"],
            "default_clips": {"prop": ["articulate_demo", "idle"], "humanoid": ["idle", "wave", "walk"]},
            "rig_providers": rig_list,
            "teammate_swap_guide": {
                "unirig_external": "export POCKET3D_RIG_PROVIDER=unirig_external POCKET3D_EXTERNAL_RIG_DIR=results/e29_colab_bpt_unirig/unirig_outputs",
            },
        }

    def get_providers(self) -> dict[str, Any]:
        """GET /api/providers — Unified Pocket3D v11.5 modular contract registry discovery (E19-E29)."""
        regs = self._ensure_v10_registries()
        speech_info = self.get_speech_providers()
        rig_info = self.get_rig_providers()

        mesh_list = regs["mesh3d"].describe()
        has_mesh = bool(self.discover_mesh_engines())
        has_pc = (ROOT / "third_party" / "PartCrafter").is_dir() and (MODELS_DIR / "PartCrafter").is_dir()
        has_tsg = (ROOT / "third_party" / "TripoSG").is_dir() and (MODELS_DIR / "TripoSG").is_dir()
        e28_out = ROOT / "results" / "e28_colab_trellis2" / "outputs"
        has_trellis = bool(os.environ.get("POCKET3D_TRELLIS2_ENDPOINT")) or (e28_out.is_dir() and any(e28_out.glob("*.glb")))
        e29_bpt = ROOT / "results" / "e29_colab_bpt_unirig" / "bpt_outputs"
        has_bpt = bool(os.environ.get("BPT_REPO_DIR")) or (e29_bpt.is_dir() and any(e29_bpt.glob("*.glb")))
        e35_hi = ROOT / "results" / "e35_colab_frontier" / "outputs" / "hi3dgen"
        has_hi3dgen = bool(os.environ.get("POCKET3D_HI3DGEN_ENDPOINT")) or (e35_hi.is_dir() and any(e35_hi.glob("*.glb")))
        for item in mesh_list:
            pid = item["provider_id"]
            if pid == "partcrafter_mps_local":
                item["available"] = has_mesh and has_pc
            elif pid == "triposg_mps_local":
                item["available"] = has_mesh and has_tsg
            elif pid == "trellis2_4b_external":
                item["available"] = has_trellis
            elif pid == "bpt_8k_external":
                item["available"] = has_bpt
            elif pid == "hi3dgen_colab_remote":
                item["available"] = has_hi3dgen
            else:
                item["available"] = has_mesh

        scene_list = regs["scene"].describe()
        has_bpy = SAND3D_PYTHON.is_file()
        for item in scene_list:
            item["available"] = has_bpy

        nim_status = self._nvidia_nim_status()
        local_critic_ready = False
        try:
            from local_vlm.visual_3d_critic import is_critic_model_available

            local_critic_ready = bool(MLX_PYTHON.is_file() and is_critic_model_available())
        except Exception:
            local_critic_ready = False
        return {
            "ok": True,
            "version": "v13.5",
            "milestones": "E01-E36",
            "contract_version": regs["contract_version"],
            "local_3d_critic_available": local_critic_ready,
            "nvidia_nim": nim_status,
            "registries": {
                "ASR": {
                    "env_var": speech_info["asr_env_var"],
                    "active_env": speech_info["active_asr_env"],
                    "default": speech_info["default_asr"],
                    "providers": speech_info["asr_providers"],
                },
                "TTS": {
                    "env_var": speech_info["tts_env_var"],
                    "active_env": speech_info["active_tts_env"],
                    "default": speech_info["default_tts"],
                    "providers": speech_info["tts_providers"],
                },
                "CORE3D": {
                    "env_var": regs["mesh3d"].env_var,
                    "active_env": os.environ.get(regs["mesh3d"].env_var) or None,
                    "default": next((x["provider_id"] for x in mesh_list if x.get("default")), "pocket3d_core"),
                    "providers": mesh_list,
                },
                "RIG": {
                    "env_var": rig_info["rig_env_var"],
                    "active_env": rig_info["active_rig_env"],
                    "default": rig_info["default_rig"],
                    "providers": rig_info["rig_providers"],
                },
                "SCENE": {
                    "env_var": regs["scene"].env_var,
                    "active_env": os.environ.get(regs["scene"].env_var) or None,
                    "default": next((x["provider_id"] for x in scene_list if x.get("default")), "pocket3d_scene_v2"),
                    "providers": scene_list,
                },
            },
            "teammate_env_overrides": {
                "ASR": "POCKET3D_ASR_PROVIDER=openthaiv21_mlx|poopey_asr|nvidia_omni_30b|http_webhook|teammate_plugin",
                "TTS": "POCKET3D_TTS_PROVIDER=macos_say|mms_tts_tha|f5_tts_thai|http_webhook_tts",
                "CORE3D": "POCKET3D_MESH3D_PROVIDER=pocket3d_core|triposg_mps_local|partcrafter_mps_local|trellis2_4b_external|bpt_8k_external|hi3dgen_colab_remote",
                "RIG": "POCKET3D_RIG_PROVIDER=local_auto_rigger|local_prop_articulator|local_humanoid_autorig|unirig_external",
                "SCENE": "POCKET3D_SCENE_PROVIDER=pocket3d_scene_v2|pocket3d_hero_room_fusion",
            },
        }

    def voice_to_3d(
        self,
        *,
        audio_b64: str | None = None,
        audio_bytes: bytes | None = None,
        audio_path: str | None = None,
        filename: str = "recording.webm",
        language: str = "auto",
        provider_id: str | None = None,
    ) -> dict[str, Any]:
        """POST /api/voice-to-3d — E21 Bilingual ASR + Intent + Route for HITL confirmation (F21)."""
        raw_bytes: bytes | None = audio_bytes
        src_path: Path | None = None

        if raw_bytes is None and audio_b64:
            try:
                clean_b64 = audio_b64.split(",", 1)[-1]
                raw_bytes = base64.b64decode(clean_b64)
            except Exception as exc:
                return {"ok": False, "error": f"Invalid audio_b64 payload: {exc}"}

        if raw_bytes is None and audio_path:
            cand = Path(audio_path)
            if not cand.is_absolute():
                cand = (ROOT / cand).resolve()
            else:
                cand = cand.resolve()
            try:
                cand.relative_to(ROOT.resolve())
            except ValueError:
                return {"ok": False, "error": "audio_path must reside inside the Pocket3D workspace"}
            if not cand.is_file():
                return {"ok": False, "error": f"audio_path not found: {audio_path}"}
            src_path = cand
            filename = cand.name

        if raw_bytes is None and src_path is None:
            return {"ok": False, "error": "Provide audio_b64, raw audio bytes, or audio_path."}

        tmp_dir = ROOT / "cache" / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cleanup_file: Path | None = None
        if src_path is None:
            suffix = Path(filename or "recording.webm").suffix or ".webm"
            if len(suffix) > 8 or not re.fullmatch(r"\.[a-zA-Z0-9]+", suffix):
                suffix = ".webm"
            cleanup_file = tmp_dir / f"studio_voice_{uuid.uuid4().hex[:10]}{suffix}"
            cleanup_file.write_bytes(raw_bytes or b"")
            target_audio = cleanup_file
        else:
            target_audio = src_path

        py_exe = str(SPEECH_PYTHON) if SPEECH_PYTHON.is_file() else sys.executable
        runner = r"""
import json, sys
from pathlib import Path
ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
from speech import ASR_REGISTRY, classify_voice_intent, register_default_providers
from studio.hybrid_router import decide_hybrid_route

payload = json.loads(sys.stdin.read())
register_default_providers()
provider_id = payload.get("provider_id") or None
language = payload.get("language") or "auto"
audio_path = Path(payload["audio_path"])

try:
    prov = ASR_REGISTRY.get(provider_id)
    res = prov.transcribe(audio_path, language=language)
    out = res.to_dict()
    out["ok"] = res.status == "ok"
    if out["ok"]:
        text = (res.text or "").strip()
        intent_info = classify_voice_intent(text)
        out["transcript"] = text
        out["intent"] = intent_info
        if intent_info["intent"] == "create_3d":
            dec = decide_hybrid_route(None, prompt=text, requested_mode="auto")
            out["suggested_route"] = dec.route
            out["router_decision"] = dec.to_dict()
        else:
            out["suggested_route"] = intent_info["intent"]
            out["router_decision"] = {"route": intent_info["intent"], "reason_en": intent_info["reason"]}
        out["routed_prompt"] = text
        out["confirm_required"] = True
        out["f21_notice_en"] = "Review/edit the transcript before generating (F21 human-in-the-loop safeguard against acoustic minimal pairs)."
        out["f21_notice_th"] = "กรุณาตรวจสอบหรือแก้ไขข้อความก่อนกดปั้น 3D (มาตรการ F21 ป้องกันคำพ้องเสียง เช่น โต๊ะไม้โอ๊ค↔ต้นไม้โอ๊ก)"
    print("__VOICE_ASR__" + json.dumps(out, ensure_ascii=False))
except Exception as exc:
    print("__VOICE_ASR__" + json.dumps({"ok": False, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
"""
        try:
            proc = subprocess.run(
                [py_exe, "-c", runner],
                input=json.dumps(
                    {
                        "audio_path": str(target_audio),
                        "language": language if language in ("auto", "th", "en") else "auto",
                        "provider_id": provider_id or None,
                    },
                    ensure_ascii=False,
                ),
                capture_output=True,
                text=True,
                timeout=120,
                env=self._ssd_env(),
            )
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__VOICE_ASR__"):
                    return json.loads(ln[len("__VOICE_ASR__") :])
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-320:] or "Speech transcription failed"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if cleanup_file is not None:
                cleanup_file.unlink(missing_ok=True)

    def tts_reply(
        self,
        *,
        text: str,
        language: str = "th",
        voice: str | None = None,
        provider_id: str | None = None,
    ) -> dict[str, Any]:
        """POST /api/tts-reply — E21 Offline Thai/EN spoken status feedback via synthesize_status_wav."""
        clean_text = (text or "").strip()
        if not clean_text:
            return {"ok": False, "error": "text is required for TTS synthesis."}
        if len(clean_text) > 600:
            clean_text = clean_text[:600]
        clean_lang = language if language in ("auto", "th", "en") else "th"

        # macos_say uses zero ML deps; run in-process when selected, otherwise dispatch to speech-mlx venv
        active_tts = provider_id or os.environ.get("POCKET3D_TTS_PROVIDER") or "macos_say"
        if active_tts == "macos_say":
            try:
                from speech import synthesize_status_wav

                res = synthesize_status_wav(clean_text, language=clean_lang, voice=voice, provider_id="macos_say", include_base64=True)
                res["mime_type"] = "audio/wav"
                return res
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        py_exe = str(SPEECH_PYTHON) if SPEECH_PYTHON.is_file() else sys.executable
        runner = r"""
import json, sys
from pathlib import Path
ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
from speech import synthesize_status_wav

payload = json.loads(sys.stdin.read())
res = synthesize_status_wav(
    payload["text"],
    language=payload.get("language", "th"),
    voice=payload.get("voice"),
    provider_id=payload.get("provider_id"),
    include_base64=True,
)
res["mime_type"] = "audio/wav"
print("__VOICE_TTS__" + json.dumps(res, ensure_ascii=False))
"""
        try:
            proc = subprocess.run(
                [py_exe, "-c", runner],
                input=json.dumps({"text": clean_text, "language": clean_lang, "voice": voice, "provider_id": provider_id}, ensure_ascii=False),
                capture_output=True,
                text=True,
                timeout=90,
                env=self._ssd_env(),
            )
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__VOICE_TTS__"):
                    return json.loads(ln[len("__VOICE_TTS__") :])
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-320:] or "TTS synthesis failed"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def auto_rig_mesh(
        self,
        glb_url: str,
        *,
        skeleton_type: str = "auto",
        provider_id: str | None = None,
        animations: list[str] | None = None,
        archetype: str = "auto",
        export_fbx: bool = True,
        ground_feet: bool = True,
    ) -> dict[str, Any]:
        """POST /api/auto-rig — E22 Zero-CUDA Prop Articulation & Humanoid Auto-Rigging via RIG_REGISTRY."""
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source GLB not found inside web assets"}
        if not SAND3D_PYTHON.is_file():
            return {"ok": False, "error": "Blender sand3d-bpy venv not found"}

        clean_skel = skeleton_type if skeleton_type in ("auto", "prop", "humanoid", "rigid") else "auto"
        clean_arch = archetype if archetype in ("auto", "umbrella", "vehicle", "hinged_box", "keyboard", "generic_multipart") else "auto"
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", re.sub(r"_(smooth|best|voxel\d+|rigged)$", "", glb_path.stem))[:36] or "asset"
        out_dir = LIVE_DIR / "auto_rig" / f"{stem}_{clean_skel}_{uuid.uuid4().hex[:6]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        if animations and isinstance(animations, list):
            clips = [str(c).strip() for c in animations if str(c).strip()][:5]
        elif clean_skel == "humanoid":
            clips = ["idle", "wave", "walk"]
        elif clean_skel in ("prop", "rigid"):
            clips = ["articulate_demo", "idle"]
        else:
            name_low = stem.lower()
            is_hum = any(k in name_low for k in ("robot", "hero", "human", "char", "astronaut", "avatar", "apose", "a_pose"))
            clips = ["idle", "wave", "walk"] if is_hum else ["articulate_demo", "idle"]

        runner = r"""
import json, sys, time
from pathlib import Path
ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
import mesh_3d.auto_rig_prop  # noqa: F401 - registers local_prop_articulator
import mesh_3d.auto_rig_humanoid  # noqa: F401 - registers local_humanoid_autorig & local_auto_rigger
from contracts.rigging import RIG_REGISTRY, RigRequest

payload = json.loads(sys.stdin.read())
t0 = time.monotonic()
req = RigRequest(
    input_glb=payload["input_glb"],
    out_dir=payload["out_dir"],
    item_id=payload["item_id"],
    skeleton_type=payload["skeleton_type"],
    animations=payload["animations"],
    export_fbx=bool(payload.get("export_fbx", True)),
    ground_feet=bool(payload.get("ground_feet", True)),
    provider_id=payload.get("provider_id") or None,
    extra={"archetype": payload.get("archetype", "auto")},
)
prov = RIG_REGISTRY.get(req.provider_id)
art = prov.rig_and_animate(req)
out = art.to_dict()
out["ok"] = art.status == "ok"
out["elapsed_sec"] = round(time.monotonic() - t0, 2)
print("__AUTO_RIG_JSON__" + json.dumps(out, ensure_ascii=False))
"""
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [str(SAND3D_PYTHON), "-u", "-c", runner],
                input=json.dumps(
                    {
                        "input_glb": str(glb_path),
                        "out_dir": str(out_dir),
                        "item_id": stem,
                        "skeleton_type": clean_skel,
                        "animations": clips,
                        "export_fbx": bool(export_fbx),
                        "ground_feet": bool(ground_feet),
                        "provider_id": provider_id or None,
                        "archetype": clean_arch,
                    },
                    ensure_ascii=False,
                ),
                capture_output=True,
                text=True,
                timeout=180,
                env=self._ssd_env(),
            )
            parsed = None
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__AUTO_RIG_JSON__"):
                    parsed = json.loads(ln[len("__AUTO_RIG_JSON__") :])
                    break
            if not parsed or not parsed.get("ok"):
                err = (parsed or {}).get("error") or (proc.stderr or proc.stdout).strip()[-300:] or "Auto-rigging failed"
                return {"ok": False, "error": err}

            ts = int(time.time() * 1000)
            rig_glb_p = Path(parsed["rigged_glb"]) if parsed.get("rigged_glb") else None
            rig_fbx_p = Path(parsed["rigged_fbx"]) if parsed.get("rigged_fbx") else None
            rig_glb_url = f"./{rig_glb_p.relative_to(WEB_DIR).as_posix()}?t={ts}" if (rig_glb_p and rig_glb_p.is_file()) else None
            rig_fbx_url = f"./{rig_fbx_p.relative_to(WEB_DIR).as_posix()}?t={ts}" if (rig_fbx_p and rig_fbx_p.is_file()) else None
            joints = parsed.get("joints") or []
            anims = parsed.get("animations") or []
            return {
                "ok": True,
                "rigged_glb_url": rig_glb_url,
                "rigged_fbx_url": rig_fbx_url,
                "skeleton_type": parsed.get("skeleton_type", clean_skel),
                "provider_id": parsed.get("provider_id", provider_id or "local_auto_rigger"),
                "joint_count": len(joints),
                "joints": joints,
                "animations": anims,
                "qa_metrics": parsed.get("qa_metrics") or {},
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------ Pocket3D v11 Frontier Endpoints (E24-E27)
    def retopologize_mesh(
        self,
        glb_url: str,
        *,
        target_faces: int = 6000,
        tex_size: int = 2048,
        mr_tex_size: int = 1024,
        bake_samples: int = 8,
        naive_only: bool = False,
    ) -> dict[str, Any]:
        """POST /api/retopologize — E24 Zero-CUDA Game-Ready 6K Retopology + High->Low Cycles Normal/PBR Baker."""
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source GLB not found inside web assets"}
        if not SAND3D_PYTHON.is_file():
            return {"ok": False, "error": "Blender sand3d-bpy venv not found"}

        clean_faces = max(1000, min(24000, int(target_faces)))
        clean_tex = int(tex_size) if int(tex_size) in (512, 1024, 2048) else 2048
        clean_mr = int(mr_tex_size) if int(mr_tex_size) in (512, 1024) else 1024
        clean_spp = max(2, min(32, int(bake_samples)))
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", re.sub(r"_(smooth|best|voxel\d+|retopo\d*k?)$", "", glb_path.stem))[:36] or "asset"
        out_dir = LIVE_DIR / "retopo_v11"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_glb = out_dir / f"{stem}_retopo_{clean_faces // 1000}k_{uuid.uuid4().hex[:6]}.glb"

        cmd = [
            str(SAND3D_PYTHON),
            "-u",
            str(ROOT / "src" / "mesh_3d" / "retopology_engine.py"),
            "--in-glb",
            str(glb_path),
            "--out-glb",
            str(out_glb),
            "--target-faces",
            str(clean_faces),
            "--tex-size",
            str(clean_tex),
            "--mr-tex-size",
            str(clean_mr),
            "--bake-samples",
            str(clean_spp),
        ]
        if naive_only:
            cmd.append("--naive-only")

        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=self._ssd_env())
            parsed = None
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__E24_RETOPO__"):
                    parsed = json.loads(ln[len("__E24_RETOPO__") :])
                    break
            if not parsed or not parsed.get("ok") or not out_glb.is_file():
                err = (parsed or {}).get("error") or (proc.stderr or proc.stdout).strip()[-300:] or "Retopology failed"
                return {"ok": False, "error": err}
            ts = int(time.time() * 1000)
            return {
                "ok": True,
                "retopo_glb_url": f"./{out_glb.relative_to(WEB_DIR).as_posix()}?t={ts}",
                "engine": parsed.get("engine", "blender_cycles_high_to_low_retopo_v1"),
                "mesh_count": int(parsed.get("mesh_count") or 1),
                "orig_faces": int(parsed.get("orig_faces") or 0),
                "low_faces": int(parsed.get("low_faces") or 0),
                "poly_reduction_pct": float(parsed.get("poly_reduction_pct") or 0.0),
                "topology_summary": parsed.get("topology_summary") or {},
                "surface_deviation_summary": parsed.get("surface_deviation_summary") or {},
                "out_glb_bytes": out_glb.stat().st_size,
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def explode_view_mesh(
        self,
        glb_url: str,
        *,
        archetype: str = "auto",
        explode_scale: float = 1.0,
        fps: float = 30.0,
        frames: int = 90,
    ) -> dict[str, Any]:
        """POST /api/explode-view — E27 Automatic Non-Overlapping Exploded-View PBR Assembly GLB."""
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source GLB not found inside web assets"}
        if not SAND3D_PYTHON.is_file():
            return {"ok": False, "error": "Blender sand3d-bpy venv not found"}

        clean_arch = archetype if archetype in ("auto", "vespa", "umbrella", "keyboard", "pcb", "box", "generic") else "auto"
        clean_scale = max(0.4, min(2.5, float(explode_scale)))
        clean_fps = max(12.0, min(60.0, float(fps)))
        clean_frames = max(30, min(180, int(frames)))
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", re.sub(r"_(smooth|best|voxel\d+|exploded)$", "", glb_path.stem))[:32] or "asset"
        out_dir = LIVE_DIR / "exploded_v11" / f"{stem}_{uuid.uuid4().hex[:6]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(SAND3D_PYTHON),
            "-u",
            str(ROOT / "src" / "mesh_3d" / "exploded_view_reel.py"),
            "--in-glb",
            str(glb_path),
            "--out-dir",
            str(out_dir),
            "--item-id",
            stem,
            "--archetype",
            clean_arch,
            "--explode-scale",
            str(clean_scale),
            "--fps",
            str(clean_fps),
            "--frames",
            str(clean_frames),
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=self._ssd_env())
            parsed = None
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__EXPLODED_MANIFEST__"):
                    parsed = json.loads(ln[len("__EXPLODED_MANIFEST__") :])
                    break
            if not parsed or not parsed.get("exploded_glb"):
                err = (proc.stderr or proc.stdout).strip()[-300:] or "Exploded view export failed"
                return {"ok": False, "error": err}
            exp_p = Path(parsed["exploded_glb"])
            if not exp_p.is_file():
                return {"ok": False, "error": f"Exploded GLB missing at {exp_p}"}
            ts = int(time.time() * 1000)
            return {
                "ok": True,
                "exploded_glb_url": f"./{exp_p.relative_to(WEB_DIR).as_posix()}?t={ts}",
                "part_count": int(parsed.get("part_count") or 1),
                "strategy": parsed.get("strategy", "auto"),
                "exploded_overlaps": int(parsed.get("exploded_overlaps") or 0),
                "min_part_clearance_m": parsed.get("min_part_clearance_m"),
                "animation": parsed.get("animation") or {},
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def hero_room_fusion(
        self,
        glb_url: str,
        *,
        room_prompt: str = "",
        theme: str = "auto",
        target_zone: str = "floor_bay",
        scale_m: float = 1.2,
        pose_clip: str | None = None,
        samples: int = 24,
        res: int = 768,
    ) -> dict[str, Any]:
        """POST /api/hero-room-fusion — E25 Place Track A / Rig GLB inside an E20 Isometric Room v2."""
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Hero GLB not found inside web assets"}
        if not SAND3D_PYTHON.is_file():
            return {"ok": False, "error": "Blender sand3d-bpy venv not found"}

        clean_theme = theme if theme in ("auto", "library", "classroom", "garage", "bedroom", "cafe", "studio", "default") else "auto"
        clean_zone = target_zone if target_zone in ("floor_bay", "desk_top", "rug_center", "display_pedestal") else "floor_bay"
        clean_scale = max(0.15, min(2.4, float(scale_m)))
        clean_spp = max(12, min(48, int(samples)))
        clean_res = max(512, min(1024, int(res)))
        prompt_txt = (room_prompt or "").strip()
        if not prompt_txt:
            prompt_map = {
                "garage": "โรงรถซ่อมมอเตอร์ไซค์ พื้นคอนกรีต ประตูม้วนเหล็ก โต๊ะช่าง ตู้เครื่องมือ",
                "studio": "สตูดิโอครีเอเตอร์ทันสมัย มีโต๊ะทำงานคอมพิวเตอร์ เก้าอี้ ชั้นวางของ",
                "bedroom": "ห้องนอนอบอุ่น มีเตียงนอน พรมกลางห้อง ตู้เสื้อผ้า โต๊ะอ่านหนังสือ",
                "library": "ห้องสมุดคลาสสิกผนังไม้คิ้วบัว มีชั้นหนังสือ โต๊ะอ่านหนังสือ",
                "classroom": "ห้องเรียนไอโซเมตริกมีกระดานดำ โต๊ะนักเรียน โต๊ะครู",
                "cafe": "ร้านกาแฟสไตล์ญี่ปุ่นอบอุ่น พื้นไม้ เคาน์เตอร์บาร์",
            }
            prompt_txt = prompt_map.get(clean_theme, prompt_map["garage"])

        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", glb_path.stem)[:24] or "hero"
        scene_id = f"fusion_{stem}_{uuid.uuid4().hex[:6]}"
        out_dir = LIVE_DIR / "hero_fusion_v11" / scene_id
        out_dir.mkdir(parents=True, exist_ok=True)

        py_exe = str(MESH_PYTHON) if MESH_PYTHON.is_file() else (str(MLX_PYTHON) if MLX_PYTHON.is_file() else sys.executable)
        cmd = [
            py_exe,
            "-u",
            str(ROOT / "src" / "scene_3d" / "hero_room_fusion.py"),
            "--prompt",
            prompt_txt,
            "--scene-id",
            scene_id,
            "--theme",
            clean_theme,
            "--hero-glb",
            str(glb_path),
            "--hero-zone",
            clean_zone,
            "--hero-scale",
            str(clean_scale),
            "--out-dir",
            str(out_dir),
            "--samples",
            str(clean_spp),
            "--res",
            str(clean_res),
        ]
        if pose_clip and str(pose_clip).strip():
            cmd.extend(["--hero-pose", str(pose_clip).strip()])

        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=self._ssd_env())
            stdout_txt = proc.stdout.strip()
            parsed = None
            idx_brace = stdout_txt.rfind("\n{")
            cand_json = stdout_txt[idx_brace + 1 :] if idx_brace >= 0 else stdout_txt
            try:
                parsed = json.loads(cand_json)
            except Exception:
                art_p = out_dir / f"{scene_id}_artifact.json"
                if art_p.is_file():
                    parsed = json.loads(art_p.read_text(encoding="utf-8"))
            if not parsed or parsed.get("status") != "ok":
                err = (parsed or {}).get("error") or (proc.stderr or stdout_txt).strip()[-320:] or "Hero room fusion failed"
                return {"ok": False, "error": err}

            ts = int(time.time() * 1000)
            s_glb = Path(parsed["scene_glb"]) if parsed.get("scene_glb") else None
            r_png = Path(parsed["render_png"]) if parsed.get("render_png") else None
            return {
                "ok": True,
                "scene_id": scene_id,
                "theme": parsed.get("theme", clean_theme),
                "provider_id": parsed.get("provider_id", "pocket3d_hero_room_fusion"),
                "scene_glb_url": f"./{s_glb.relative_to(WEB_DIR).as_posix()}?t={ts}" if (s_glb and s_glb.is_file()) else None,
                "render_url": f"./{r_png.relative_to(WEB_DIR).as_posix()}?t={ts}" if (r_png and r_png.is_file()) else None,
                "collision_free": bool(parsed.get("collision_free")),
                "orientation_verified": bool(parsed.get("orientation_verified")),
                "n_objects": len(parsed.get("objects") or []),
                "qa_metrics": parsed.get("qa_metrics") or {},
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def voice_dialogue_turn(
        self,
        *,
        session_id: str | None = None,
        audio_b64: str | None = None,
        audio_bytes: bytes | None = None,
        audio_path: str | None = None,
        text_prompt: str | None = None,
        filename: str = "recording.webm",
        language: str = "th",
        asr_provider: str | None = None,
        tts_provider: str | None = None,
        active_glb_url: str | None = None,
        rig_archetype: str = "auto",
        dry_run_3d: bool = True,
        speak_feedback: bool = True,
    ) -> dict[str, Any]:
        """POST /api/voice-dialogue — E26 Stateful Multi-Turn Voice-Edit Dialogue Session (Create/Recolor/Rig)."""
        clean_sid = re.sub(r"[^a-zA-Z0-9_-]", "_", (session_id or "").strip())[:36] or f"vdlg_{uuid.uuid4().hex[:8]}"
        sess_dir = LIVE_DIR / "voice_dialogue" / clean_sid
        sess_dir.mkdir(parents=True, exist_ok=True)
        state_file = sess_dir / "session_meta.json"

        raw_bytes: bytes | None = audio_bytes
        src_audio: Path | None = None
        if raw_bytes is None and audio_b64:
            try:
                raw_bytes = base64.b64decode(audio_b64.split(",", 1)[-1])
            except Exception as exc:
                return {"ok": False, "error": f"Invalid audio_b64: {exc}"}
        if raw_bytes is None and audio_path:
            cand = Path(audio_path)
            cand = (ROOT / cand).resolve() if not cand.is_absolute() else cand.resolve()
            try:
                cand.relative_to(ROOT.resolve())
            except ValueError:
                return {"ok": False, "error": "audio_path must reside inside the Pocket3D workspace"}
            if not cand.is_file():
                return {"ok": False, "error": f"audio_path not found: {audio_path}"}
            src_audio = cand

        cleanup_audio: Path | None = None
        if raw_bytes is not None:
            suffix = Path(filename or "recording.webm").suffix or ".webm"
            if len(suffix) > 8 or not re.fullmatch(r"\.[a-zA-Z0-9]+", suffix):
                suffix = ".webm"
            cleanup_audio = sess_dir / f"turn_in_{uuid.uuid4().hex[:8]}{suffix}"
            cleanup_audio.write_bytes(raw_bytes)
            src_audio = cleanup_audio

        clean_text = (text_prompt or "").strip() or None
        if src_audio is None and clean_text is None:
            return {"ok": False, "error": "Provide audio_b64/audio_bytes/audio_path or text_prompt."}

        active_glb_path = None
        if active_glb_url:
            p_res = self._resolve_web_asset_path(active_glb_url)
            if p_res is not None:
                active_glb_path = str(p_res)
        elif state_file.is_file():
            try:
                prev = json.loads(state_file.read_text(encoding="utf-8"))
                if prev.get("active_glb") and Path(prev["active_glb"]).is_file():
                    active_glb_path = prev["active_glb"]
            except Exception:
                pass

        py_exe = str(SPEECH_PYTHON) if (src_audio is not None and SPEECH_PYTHON.is_file()) else (str(MLX_PYTHON) if MLX_PYTHON.is_file() else sys.executable)
        runner = r"""
import json, sys
from pathlib import Path
ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
from contracts.mesh3d import Mesh3DArtifact
from speech.voice_dialogue_session import VoiceDialogueSession

payload = json.loads(sys.stdin.read())
sess_dir = Path(payload["sess_dir"])
state_p = sess_dir / "session_meta.json"
prev_turns = 0
if state_p.is_file():
    try:
        prev_turns = int(json.loads(state_p.read_text(encoding="utf-8")).get("turn_count", 0))
    except Exception:
        prev_turns = 0

sess = VoiceDialogueSession(
    out_dir=sess_dir,
    session_id=payload["session_id"],
    asr_provider_id=payload.get("asr_provider") or None,
    tts_provider_id=payload.get("tts_provider") or "macos_say",
    dry_run_3d=bool(payload.get("dry_run_3d", True)),
    enable_postprocess=True,
    speak_feedback=bool(payload.get("speak_feedback", True)),
)
if payload.get("active_glb_path"):
    gp = Path(payload["active_glb_path"])
    sess.active_mesh = Mesh3DArtifact(glb_path=str(gp), prompt=gp.stem, status="ok")
    sess.active_slug = gp.stem

# Offset history length so turn directories never collide across stateless HTTP turns
sess.history = [None] * prev_turns  # type: ignore[list-item]
rec = sess.handle_turn(
    audio_path=payload.get("audio_path"),
    text_prompt=payload.get("text_prompt"),
    language=payload.get("language", "th"),
    rig_archetype=payload.get("rig_archetype", "auto"),
)
out = rec.to_dict()
out["ok"] = rec.action_status == "ok"
out["session_id"] = payload["session_id"]
state_p.write_text(
    json.dumps(
        {
            "session_id": payload["session_id"],
            "turn_count": prev_turns + 1,
            "active_glb": rec.rigged_glb_after or rec.active_glb_after or payload.get("active_glb_path"),
            "last_intent": rec.intent,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print("__VOICE_DIALOGUE__" + json.dumps(out, ensure_ascii=False))
"""
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [py_exe, "-u", "-c", runner],
                input=json.dumps(
                    {
                        "sess_dir": str(sess_dir),
                        "session_id": clean_sid,
                        "audio_path": str(src_audio) if src_audio else None,
                        "text_prompt": clean_text,
                        "language": language if language in ("auto", "th", "en") else "th",
                        "asr_provider": asr_provider or None,
                        "tts_provider": tts_provider or "macos_say",
                        "active_glb_path": active_glb_path,
                        "rig_archetype": rig_archetype or "auto",
                        "dry_run_3d": bool(dry_run_3d),
                        "speak_feedback": bool(speak_feedback),
                    },
                    ensure_ascii=False,
                ),
                capture_output=True,
                text=True,
                timeout=240,
                env=self._ssd_env(),
            )
            parsed = None
            for ln in reversed(proc.stdout.splitlines()):
                if ln.startswith("__VOICE_DIALOGUE__"):
                    parsed = json.loads(ln[len("__VOICE_DIALOGUE__") :])
                    break
            if not parsed:
                return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-320:] or "Voice dialogue turn failed"}

            ts = int(time.time() * 1000)

            def _web_url(path_str: str | None) -> str | None:
                if not path_str:
                    return None
                p = Path(path_str)
                if not p.is_file():
                    return None
                try:
                    return f"./{p.resolve().relative_to(WEB_DIR.resolve()).as_posix()}?t={ts}"
                except ValueError:
                    # Copy generated artifact into session folder inside web/assets/live/ for browser playback
                    dst = sess_dir / p.name
                    if dst.resolve() != p.resolve():
                        shutil.copy2(p, dst)
                    return f"./{dst.relative_to(WEB_DIR).as_posix()}?t={ts}"

            parsed["active_glb_url"] = _web_url(parsed.get("active_glb_after"))
            parsed["rigged_glb_url"] = _web_url(parsed.get("rigged_glb_after"))
            parsed["tts_wav_url"] = _web_url(parsed.get("tts_wav_path"))
            parsed["elapsed_sec"] = round(time.monotonic() - t0, 2)
            return parsed
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if cleanup_audio is not None:
                cleanup_audio.unlink(missing_ok=True)

    # ------------------------------------------------------------------ Presets
    def get_presets(self) -> dict[str, Any]:
        presets: list[dict[str, Any]] = []

        # -2.9 Pocket3D v11.5 Colab Pro Cloud Frontier Showcase (E28 TRELLIS Hybrid PBR · E29 BPT 8K & UniRig Quadruped!)
        v115_dir = WEB_DIR / "assets" / "v115_public"
        v115_pub_items = [
            (
                "pub_e28_vespa_trellis_hybrid",
                "e28_vespa_trellis_hybrid_pbr.glb",
                None,
                "v11.5 Hybrid · TRELLIS 1.2B Vespa + Local E19 PBR (4p · 12 Maps!)",
                "v11.5 Hybrid · เวสป้า TRELLIS 1.2B + PBR บน M4 (4 เมช · 12 แผนที่!)",
                "Pocket3D v11.5 · E28 Cloud 360° Geometry + Local M4 SAM2 & E19 PBR",
                "E28 Best-of-Both-Worlds Hybrid (0.97 U for 8 Colab T4 assets + 0 U local PBR upgrade): true 360° TRELLIS-image-large geometry (taillight, license plate, hollow fork) upgraded locally on M4 into 4 semantic PBR meshes (glossy mint lacquer, chrome, satin leather, matte tires)!",
                "E28 ลูกผสม Cloud+Local ที่ดีที่สุด: โครง 360° จริงจาก TRELLIS-image-large บน Colab T4 (ไฟท้าย ป้ายทะเบียน ตะเกียบโปร่ง) อัปเกรดบน M4 เป็น 4 เมช PBR แท้ (ตัวถังเคลือบเงา โครเมียม เบาะหนัง ยางด้าน)!",
            ),
            (
                "pub_e28_pcb_trellis_hybrid",
                "e28_pcb_trellis_hybrid_pbr.glb",
                None,
                "v11.5 Hybrid · TRELLIS 1.2B Green PCB + Local SAM2/PBR (4p · 12 Maps)",
                "v11.5 Hybrid · แผงวงจร TRELLIS 1.2B + SAM2/PBR บน M4 (4 เมช · 12 แผนที่)",
                "Pocket3D v11.5 · E28 Cloud 360° Geometry + Local M4 SAM2 & E19 PBR",
                "E28 Hybrid Cloud-Geometry + Local-PBR PCB (3/3 strict --require-pbr PASS): crisp 3D capacitors, mounting holes & connectors from Colab TRELLIS 1.2B, lifted locally via E16 SAM 2.1 + E19 Marigold-IID PBR into 4 separate materials!",
                "E28 แผงวงจรลูกผสม Cloud+Local (ผ่าน --require-pbr 3/3): โครง 3 มิติพร้อมตัวเก็บประจุและรูยึดจาก TRELLIS 1.2B แยกเมชและสร้าง PBR 12 ภาพบน M4!",
            ),
            (
                "pub_e29_elephant_unirig",
                "e29_elephant_unirig_28j.glb",
                None,
                "v11.5 UniRig · Quadruped Elephant (28 Neural Bones · 0 NaN!)",
                "v11.5 UniRig · ลูกช้าง 4 ขาใส่กระดูก Neural 28 ชิ้น (0 NaN!)",
                "Pocket3D v11.5 · E29 Colab MIT UniRig Neural Skeleton + Local Hybrid Skin",
                "E29 Cloud Capability Win (SIGGRAPH'25 MIT UniRig + Local Blender hybrid skinning, --require-rig PASS, 0 NaN): unlocks 28-joint quadruped skeleton (4 legs + trunk + ears) that local humanoid templates cannot rig!",
                "E29 พลังเสริมจากคลาวด์ (MIT UniRig SIGGRAPH'25 + Local Skinning, ผ่าน --require-rig 0 NaN): ปลดล็อกโครงกระดูกสัตว์ 4 ขา 28 ข้อต่อ (ขา งวง หู) ที่แม่แบบมนุษย์ในเครื่องทำไม่ได้!",
            ),
            (
                "pub_e29_robot_bpt8k",
                "e29_robot_bpt8k_2422f.glb",
                None,
                "v11.5 BPT 8K · Artist-Topology Robot (2,422 Faces · 49 KB · −84.9%!)",
                "v11.5 BPT 8K · หุ่นยนต์โพลีกอนระดับศิลปิน (2,422 เฟซ · 49 KB · −84.9%!)",
                "Pocket3D v11.5 · E29 Colab MIT BPT 8K Autoregressive Artist Retopology",
                "E29 MIT BPT 8K Artist Retopology (16,000 → 2,422 artist faces, −84.86%, only 49.7 KB, 2.48× lighter than E24 6K!): toggle Wireframe above to inspect the crisp hand-modeled-style edge loops around visor, torso & boots!",
                "E29 ลดโพลีกอนระดับศิลปินด้วย MIT BPT 8K (16,000 → 2,422 เฟซ, ลด −84.86%, ไฟล์แค่ 49.7 KB เบากว่า E24 6K ถึง 2.48 เท่า!): กดโหมด Wireframe ด้านบนเพื่อดูเส้นลูปสุดคม!",
            ),
        ]
        for pid, sm_name, vx_name, name_en, name_th, fam, desc_en, desc_th in v115_pub_items:
            sm_p = v115_dir / sm_name
            if sm_p.is_file():
                presets.append(
                    {
                        "id": pid,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "pocket3d_v9",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": "",
                        "params": [],
                        "glb_url": f"./{sm_p.relative_to(WEB_DIR).as_posix()}",
                        "voxel_glb_url": None,
                    }
                )

        # -2.8 Pocket3D v11 Verified Frontier Showcase (E24 6K Retopo · E25 Hero Fusion · E27 Exploded & SLERP!)
        v11_dir = WEB_DIR / "assets" / "v11_public"
        v11_pub_items = [
            (
                "pub_e27_vespa_exploded",
                "e27_vespa_exploded.glb",
                None,
                "v11 Exploded · Vespa 5-Part PBR Assembly (Live 90f Explode↔Assemble!)",
                "v11 Exploded · เวสป้าแยกชิ้น 5 เมช PBR (กดเล่นแอนิเมชันแยก-ประกอบสด!)",
                "Pocket3D v11 · E27 Automatic Exploded-View PBR Assembly Reel",
                "E27 Automatic Technical Exploded-View Assembly (Blender 5.2.5 bpy, 0 overlaps, 1.68× CAD envelope, 15 PBR maps preserved): press play in the ANIM bar above to watch the 5 SAM2 PBR parts disassemble & reassemble live!",
                "E27 ระบบแยกชิ้นประกอบ 3 มิติอัตโนมัติ (0 ชนทับ, กรอบ CAD 1.68×, คงแผนที่ PBR 15 ภาพครบ): กดเล่นคลิป explode_assemble ด้านบนเพื่อดูชิ้นส่วนเวสป้าแยกและประกอบสด!",
            ),
            (
                "pub_e27_robot_locomotion_mix",
                "e27_robot_locomotion_mix.glb",
                None,
                "v11 Motion Pack · Robot SLERP Mix (5 Clips: idle→walk→run→wave!)",
                "v11 Motion Pack · หุ่นยนต์ SLERP 5 ท่าต่อเนื่อง (idle→walk→run→wave!)",
                "Pocket3D v11 · E27 Quaternion-SLERP Multi-Engine Bundle (2.03 MB)",
                "E27 Certified Engine Pack (godot_webgl.glb 2.03 MB · 21 bones · 5 clips: showcase_mix 180f/6.0s + idle/walk/run/wave, eval minZ=0.0000m across all 180 frames, 0 NaN) — switch clips live in the ANIM bar!",
                "E27 แพ็กเกจพร้อมเกมเอนจิน (2.03 MB · 21 กระดูก · 5 คลิป: showcase_mix 180 เฟรม + idle/walk/run/wave, เท้าแตะพื้น 0.0000m ทุกเฟรม 0 NaN) — สลับคลิปสดในแถบ ANIM ด้านบน!",
            ),
            (
                "pub_e25_garage_vespa_fusion",
                "e25_garage_vespa_fusion.glb",
                None,
                "v11 Room Fusion · Garage v2 + Track A AI Vespa PBR (0 Col · 9.3/10)",
                "v11 Room Fusion · โรงรถ v2 + เวสป้า AI PBR แท้ (ชน 0 · 9.3/10)",
                "Pocket3D v11 · E25 Track A ↔ Track B Hero AI Asset-in-Room Fusion",
                "E25 Cross-Track Hero Fusion (Cycles AgX 9.3/10, 0 collisions, 63mm wall clearance): Track A 5-part Delight PBR Vespa calibrated via Orient-Anything (+40.7° yaw, 0.993 conf) & parked cleanly inside E20 Garage v2!",
                "E25 ผสาน Track A ↔ Track B (Cycles AgX 9.3/10, ชน 0, ห่างผนัง 63mm): นำเวสป้า PBR 5 เมชจาก Track A ปรับทิศด้วย Orient-Anything (+40.7°) มาจอดในโรงรถ E20 อย่างสมจริง!",
            ),
            (
                "pub_e24_robot_retopo_6k",
                "e24_robot_retopo_6k.glb",
                None,
                "v11 6K Retopo · Game-Ready Baked Robot (−89.1% · 0.026% RMS · 0 Errs)",
                "v11 6K Retopo · หุ่นยนต์ Low-Poly 6K อบ Normal/PBR (−89.1% · 0 บั๊ก)",
                "Pocket3D v11 · E24 High→Low Cycles Normal-Baked Game-Ready Retopology",
                "E24 Zero-CUDA High→Low Cycles Normal & ORM Baker: reduces 54,998 dense faces → 6,000 game-ready faces (−89.09%, 0 wire/non-manifold defects vs 1,434 in Naive Decimate, 0.026% RMS deviation, full PBR upgraded)!",
                "E24 ระบบลดโพลีกอนระดับเกมพร้อมอบแผนที่ Normal/ORM ด้วย Cycles: ลด 54,998 → 6,000 เฟซ (−89.09%, 0 บั๊กเทียบกับ 1,434 ขอบขาดใน Naive Decimate, RMS 0.026%)!",
            ),
        ]
        for pid, sm_name, vx_name, name_en, name_th, fam, desc_en, desc_th in v11_pub_items:
            sm_p = v11_dir / sm_name
            if sm_p.is_file():
                presets.append(
                    {
                        "id": pid,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "pocket3d_v9",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": "",
                        "params": [],
                        "glb_url": f"./{sm_p.relative_to(WEB_DIR).as_posix()}",
                        "voxel_glb_url": None,
                    }
                )

        # -2.5 Pocket3D v10 Verified Multimodal Showcase (E19 Delight PBR · E20 Room v2 · E22 Live Animated Auto-Rig!)
        v10_dir = WEB_DIR / "assets" / "v10_public"
        v10_pub_items = [
            (
                "pub_e22_robot_rigged",
                "e22_robot_hero_rigged.glb",
                None,
                "v10 Auto-Rig · Robot Hero (21 Bones · Live Walk/Wave/Idle!)",
                "v10 Auto-Rig · หุ่นยนต์ฮีโร่ 21 กระดูก (ขยับ Walk/Wave/Idle สด!)",
                "Pocket3D v10 · E22 Zero-CUDA Humanoid Auto-Rig + gait-motion IK",
                "E22 Zero-CUDA Humanoid Auto-Rig (Blender 5.2.5 bpy, 2.76s, 0 Colab Units): 21-bone anatomical rig, 100% Bone Heat coverage, 0 NaN weights, eval_mesh_minZ=0.0000m across idle/wave/walk — use the Animation Clip bar above to play live!",
                "E22 ระบบใส่กระดูกและแอนิเมชันออฟไลน์ 0-CUDA (Blender 5.2.5 bpy · 2.76 วิ): โครงกระดูก 21 ชิ้น, Bone Heat 100%, น้ำหนัก 0 NaN, เท้าแตะพื้น 0.0000m ทุกเฟรม — กดสลับท่า idle/wave/walk ด้านบนได้เลย!",
            ),
            (
                "pub_e20_library_v2",
                "e20_library_v2.glb",
                None,
                "v10 Room v2 · Classic Library (18 Objs · 0 Col · 9.1/10)",
                "v10 Room v2 · ห้องสมุดคลาสสิก (18 ชิ้น · ชน 0 · 9.1/10)",
                "Pocket3D v10 · E20 Track B Room v2 (CC0 + Orient-Anything + SigLIP)",
                "E20 Track B Room v2 (Cycles AgX 9.1/10, 0 Colab Units): bespoke wainscoting shell, 2 freestanding double-sided bookcase aisles, 4-seat reading table cluster + 5 flat tabletop props, R_spatial=1.000, 0 collisions, 51mm wall clearance!",
                "E20 ระบบจัดฉากห้อง Isometric v2 (Cycles AgX 9.1/10): ผนังไม้คิ้วบัวเฉพาะธีม, ชั้นหนังสือ 2 ด้านเป็นทางเดิน, โต๊ะอ่านหนังสือ 4 ที่นั่ง + ของตั้งโต๊ะ 5 ชิ้น ไม่ชนกันเลย (R=1.000, ห่างผนัง 51mm)!",
            ),
            (
                "pub_e20_classroom_v2",
                "e20_classroom_v2.glb",
                None,
                "v10 Room v2 · Isometric Classroom (23 Objs · 2×3 Grid · 9.0/10)",
                "v10 Room v2 · ห้องเรียนไอโซเมตริก (23 ชิ้น · ตาราง 2×3 · 9.0/10)",
                "Pocket3D v10 · E20 Track B Room v2 (LayoutVLM 2×3 Grid · 0 Col)",
                "E20 Track B Room v2 Classroom (Cycles AgX 9.0/10): green chalkboard shell, 2×3 forward-facing student desks+chairs, teacher podium & 6 tabletop props — 0 collisions & SigLIP 5/5 adversarial trap proof!",
                "E20 ห้องเรียนไอโซเมตริก v2 (Cycles AgX 9.0/10): กระดานดำเขียว, โต๊ะนักเรียนหันหน้าเข้ากระดานแบบกริด 2×3 + โต๊ะครู + ของตั้งโต๊ะ 6 ชิ้น ชน=0 และผ่านด่าน SigLIP 5/5!",
            ),
            (
                "pub_e19_umbrella_delight",
                "e19_umbrella_candB.glb",
                None,
                "v10 E19 Delight · Umbrella Marigold-IID + E16 Clamped PBR",
                "v10 E19 Delight · ร่ม PBR ลบเงาแสงสะท้อน (Marigold-IID + E16)",
                "Pocket3D v10 · E19 Neural Intrinsic Delighting PBR (F19 Mitigated)",
                "E19 Controlled Delighting PBR (Marigold-IID FP16 + E16 dielectric clamp, 0 regressions): fixes raw IID OOD metallicity bias (F19: 0.599→0.000 on nylon canopy) while preserving matte fabric vs gunmetal shaft (ΔE=0.00)!",
                "E19 ระบบลบเงาสะท้อนด้วย Marigold-IID FP16 + ล็อกค่าไดอิเล็กทริกจาก E16 (แก้บั๊ก F19 0.599→0.000 บนผ้าร่มไนลอน) ไร้การเพี้ยนสี (ΔE=0.00)!",
            ),
        ]
        for pid, sm_name, vx_name, name_en, name_th, fam, desc_en, desc_th in v10_pub_items:
            sm_p = v10_dir / sm_name
            if sm_p.is_file():
                presets.append(
                    {
                        "id": pid,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "pocket3d_v9",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": "",
                        "params": [],
                        "glb_url": f"./{sm_p.relative_to(WEB_DIR).as_posix()}",
                        "voxel_glb_url": None,
                    }
                )

        # -2. Pocket3D v9.8 Verified Public Showcase (E16–E17 True glTF 2.0 PBR + E11–E14 Highlights!)
        pub_dir = WEB_DIR / "assets" / "v95_public"
        v98_pub_items = [
            (
                "pub_e17_vespa_pbr",
                "e17_vespa_pbr.glb",
                "vespa_voxel96.glb",
                "v9.8 PBR · Mint Vespa 5-Mesh (Cycles AgX 9.2/10 · +1.8)",
                "v9.8 PBR · เวสป้ามินต์ 5 เมช PBR แท้ (Cycles AgX 9.2/10 · +1.8)",
                "Pocket3D v9.8 · E16 SAM 2.1 + E17 True glTF 2.0 PBR",
                "Pocket3D v9.8 flagship (E16+E17, 0 Colab Units): glossy mint lacquer bodywork, metallic chrome fork/headlight, matte rubber tires & supple satin leather seat (r=0.60) — verified +1.8 pts under real Blender Cycles AgX (7.4→9.2/10)!",
                "ผลงานเรือธง Pocket3D v9.8 (E16+E17 · 0 Colab Units): ตัวถังสีมินต์เคลือบเงา ตะเกียบ/ไฟหน้าโครเมียมสะท้อนแสง ยางด้าน และเบาะหนังกึ่งด้าน (r=0.60) — ตรวจจริงใน Cycles AgX พุ่ง 7.4→9.2/10 (+1.8)!",
            ),
            (
                "pub_e17_pcb_pbr",
                "e17_pcb_pbr.glb",
                "e14_pcb_v2_voxel96.glb",
                "v9.8 PBR · Flagship 1.1B Green PCB (9.1/10 · SAM2 + Normal Relief)",
                "v9.8 PBR · แผงวงจรเขียว 1.1B PBR แท้ (9.1/10 · SAM2 + ลายทองแดงนูน)",
                "Pocket3D v9.8 · E18 1.1B Auto-Router + E16 SAM 2.1 + E17 PBR",
                "E18 Auto-Router selects 1.1B flagship for rigid electronics → E16 SAM 2.1 separates board vs raised 3D components (8.9/10) → E17 adds 3D copper-trace normal relief & metallic capacitor glints (9.1/10 under Cycles AgX, +1.5 vs flat)!",
                "E18 Auto-Router เลือก 1.1B ให้บอร์ดอิเล็กทรอนิกส์ → SAM 2.1 แยกแผ่นบอร์ดออกจากตัวเก็บประจุ (8.9/10) → E17 เติมแผนที่ Normal ลายทองแดงนูนและเงาตะกั่วโลหะ (9.1/10 ใน Cycles AgX, +1.5)!",
            ),
            (
                "pub_e16_umbrella_pbr",
                "e16_umbrella_pbr.glb",
                "e13_umbrella_voxel96.glb",
                "v9.8 PBR · Black Umbrella 3-Mesh (SAM2 9.7/10 · PBR 8.6/10)",
                "v9.8 PBR · ร่มสีดำแยก 3 เมช (SAM2 9.7/10 · PBR 8.6/10)",
                "Pocket3D v9.8 · E13 Rescue + E16 SAM 2.1 Monochrome Split + E17 PBR",
                "E13 rescued full 299mm handle → E16 SAM 2.1 + 3D neck detector split monochrome black into 3 razor-sharp meshes (canopy + metal shaft + J-handle, 9.7/10) → E17 gives matte nylon fabric vs dark anodized gunmetal shaft (8.6/10 Cycles AgX)!",
                "E13 กู้ก้านและด้ามตัว J เต็ม 299mm → E16 SAM 2.1 แยกวัตถุสีดำล้วนออกเป็น 3 เมชคมกริบ (ผ้าใบ + แกนโลหะ + ด้ามจับ ได้ 9.7/10) → E17 แยกผิวผ้าไนลอนด้านกับแกนโลหะรมดำ (8.6/10 ใน Cycles AgX)!",
            ),
            (
                "pub_e16_keyboard_pbr",
                "e16_keyboard_pbr.glb",
                "e13_keyboard_voxel96.glb",
                "v9.8 PBR · Mechanical Keyboard (~97% Keycaps 9.2 · PBT PBR 8.8)",
                "v9.8 PBR · คีย์บอร์ดกลไก (SAM2 แยกปุ่ม ~97% 9.2 · PBT PBR 8.8)",
                "Pocket3D v9.8 · E13 Auto-Level + E16 SAM 2.1 + E17 Dielectric PBT",
                "E16 SAM 2.1 calibrates exact 3D elevation lip to split ~97% of monochrome black keycaps from the chassis (9.2/10 vs 96% fused) → E17 enforces strict dielectric charcoal PBT keycaps (m=0.0, r=0.49) vs matte chassis (8.8/10 Cycles AgX)!",
                "E16 SAM 2.1 คาลิเบรตระดับความสูง 3 มิติ แยกปุ่มคีย์บอร์ดสีดำได้ ~97% จากตัวเคส (9.2/10 จากเดิมเชื่อมติด 96%) → E17 คุมวัสดุพลาสติก PBT แท้ (m=0.0, r=0.49) ไร้เงาฟอยล์ (8.8/10 ใน Cycles AgX)!",
            ),
            (
                "pub_e12_vespa_recolor",
                "e12_vespa_recolor_smooth.glb",
                "e12_vespa_recolor_voxel96.glb",
                "E12 · 5-Mesh Red Vespa (Solves F16 · 8.4/10)",
                "E12 · เวสป้าแดงเบาะดำ 5 เมช (แก้ F16 · 8.4/10)",
                "E12 · Auto Multi-Mesh Part-Exact Recolor (0.48s)",
                "Auto-segmented into 5 semantic 3D sub-meshes in 0.482s (0 Colab Units) and recolored per sub-mesh in 0.95s — solving F16 (4.8→5.8→8.4/10)!",
                "แยกเป็น Multi-Mesh 5 ชิ้นใน 0.482 วิ (0 Colab Units) แล้วเปลี่ยนสีรายชิ้นใน 0.95 วิ แก้ปัญหา F16 ขาดลอย (4.8→5.8→8.4/10)!",
            ),
            (
                "pub_e12_box_th",
                "e12_box_th_smooth.glb",
                "e12_box_th_voxel96.glb",
                "E12 · Thai Wooden Box (Text-Only Zero Img · 9.0/10)",
                "E12 · กล่องไม้ตัวล็อกโครเมียม (ไทยล้วนไร้รูป · 9.0/10)",
                "E12 · Router v9.6 + Multi-Mesh (2 Sub-Meshes)",
                "100% Local M4 AI from 1-word Thai prompt 'กล่อง' with ZERO reference image & ZERO glossary: oak wood grain, chrome toggle latch & symmetrical handles (9.0/10)!",
                "สร้างสด 100% บน M4 จากคำไทยคำเดียว 'กล่อง' แบบไร้รูปอ้างอิงและไร้ Glossary: ลายไม้โอ๊คจริง ตัวล็อกโครเมียมและหูหิ้ว 2 ข้างสมมาตร 9.0/10!",
            ),
            (
                "pub_e11_iron_th",
                "e11_iron_th_smooth.glb",
                "e11_iron_th_voxel96.glb",
                "E11 · Thai Steam Iron (Zero-Glossary WiSE25 · 8.7/10)",
                "E11 · เตารีดไอน้ำ (ไทยไร้ Glossary · WiSE25 · 8.7/10)",
                "E11 · WePM-4B WiSE-FT (Zero Glossary)",
                "100% Local M4 AI from single Thai word 'เตารีด' with ZERO hardcoded glossary via WePM-4B-v9-WiSE25-MLX (8.7/10 Cycles 4-view QA)!",
                "สร้างสด 100% บน M4 จากคำไทยคำเดียว 'เตารีด' โดยไม่ใช้ Glossary ด้วย WePM-4B-v9-WiSE25 (8.7/10 Cycles 4-view QA)!",
            ),
        ]
        for pid, sm_name, vx_name, name_en, name_th, fam, desc_en, desc_th in v98_pub_items:
            sm_p = pub_dir / sm_name
            vx_p = pub_dir / vx_name
            if sm_p.is_file():
                presets.append(
                    {
                        "id": pid,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "pocket3d_v9",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": "",
                        "params": [],
                        "glb_url": f"./{sm_p.relative_to(WEB_DIR).as_posix()}",
                        "voxel_glb_url": f"./{vx_p.relative_to(WEB_DIR).as_posix()}" if vx_p.is_file() else None,
                    }
                )

        # -1.9 Pocket3D v9.5 E10 Real M4 AI-Generated Showcase (Smooth 1024px UV + 0.27s Direct Voxel + Live Recolor!)
        v9_dir = LIVE_DIR / "v9_showcase"
        v9_items = [
            (
                "v9_robot_rig_th",
                "v9.5 AI · Robot Hero A-Pose (Rig-Ready .fbx/.glb · Pure Thai)",
                "v9.5 AI · หุ่นยนต์นักผจญภัย A-Pose (พร้อม Rig .fbx/.glb · ไทยล้วน)",
                "Pocket3D v9.5 · Rig-Ready Character",
                "Zero-click Auto A-Pose generated from Pure Thai prompt! 0.0% non-manifold, 16K clean faces, grounded Z=0, 1.70m tall — click 'Rig-Ready .fbx' below for instant UniRig / Mixamo / Blender Rigify handoff!",
                "สร้างจากพรอมป์ไทยล้วนพร้อมจัดท่า A-Pose อัตโนมัติ! 0.0% Non-Manifold, 16K faces, เท้าแตะพื้น Z=0 สูง 1.70m — กดปุ่ม 'Rig-Ready .fbx' ด้านล่างส่งเข้า UniRig / Mixamo / Blender Rigify ได้ทันที!",
            ),
            (
                "v9_tuktuk_th",
                "v9 AI · Thai Tuk-Tuk (Smooth + Voxel + Recolor)",
                "v9 AI · รถตุ๊กตุ๊กไทย (Smooth + Voxel + เปลี่ยนสีสด)",
                "Pocket3D v9 · Pure Thai AI",
                "100% locally generated on M4 from a Pure Thai prompt (WePM-4B Thai Architect → Z-Image-Turbo 4-bit → Hunyuan3D-2mini + UV v6.4, 7.16 GiB RAM, 0 hand-coded geometry). Toggle Smooth ↔ Voxel 64³/96³/128³ or recolor live!",
                "สร้างสด 100% บน M4 จากพรอมป์ภาษาไทยล้วน (WePM-4B → Z-Image-Turbo → Hunyuan3D + UV v6.4, 7.16 GiB RAM ไม่ได้เขียนโค้ดปั้นมือ) สลับ Smooth ↔ Voxel หรือเปลี่ยนสีสดได้ทันที!",
            ),
            (
                "v9_bookshelf_mv",
                "v9.5 AI · Wooden Bookshelf (360° Leak-Proof Multi-View)",
                "v9.5 AI · ชั้นหนังสือไม้ 360° (แก้สีขาวรั่ว + ลายไม้รอบด้าน)",
                "Pocket3D v9.5 · Multi-View UV",
                "Fixed with Pocket3D v9.5 Interior-Hole Background Stripper + Multi-View Back/Top Painting: 0% white background leak on shelves, real wood grain on top & back!",
                "อัปเกรดด้วย Pocket3D v9.5 ตัดฉากขาวในช่องโปร่ง + วาดลายไม้มุมบน/หลังจริง ไม่มีสีขาวรั่วบนแผ่นชั้นแล้ว!",
            ),
            (
                "v9_apple_mv",
                "v9.5 AI · Fresh Red Apple (360° Multi-View Back + Top)",
                "v9.5 AI · แอปเปิ้ลแดงหยดน้ำ 360° (วาดด้านหลัง/ด้านบนจริง)",
                "Pocket3D v9.5 · Multi-View UV",
                "Upgraded with Pocket3D v9.5 Depth-Jump Guard + Multi-View Back & Top Z-Image-Turbo painting: real glossy red skin & water droplets all around (no harmonic back smear)!",
                "อัปเกรดด้วย Pocket3D v9.5 กันสีใบไม้ซึม + วาดด้านหลัง/ด้านบนด้วย Z-Image-Turbo จริง (มีหยดน้ำรอบลูก ไม่ใช่ปาดสีเบลอ!)",
            ),
            (
                "v9_cactus_th",
                "v9 AI · Potted Cactus (Pure Thai · Smooth + Voxel)",
                "v9 AI · กระบองเพชรกระถางดินเผา (ไทยล้วน · Smooth + Voxel)",
                "Pocket3D v9 · Pure Thai AI",
                "100% locally generated on M4 from Pure Thai prompt (WePM-4B fixed Qwen2.5-Coder's banana-tree mistranslation!). Switch Smooth ↔ Voxel or recolor pot/cactus/flower live.",
                "สร้างสดจากพรอมป์ไทยล้วนด้วย WePM-4B + Pre-3D SigLIP Gate (แก้อาการแปลผิดเป็นต้นกล้วยได้ 100%) สลับ Smooth ↔ Voxel หรือเปลี่ยนสีสดได้ทันที!",
            ),
            (
                "v9_vespa",
                "v9 AI · Vintage Mint Vespa (Smooth + Voxel + Recolor)",
                "v9 AI · เวสป้าเขียวมิ้นต์ (Smooth + Voxel + เปลี่ยนสีสด)",
                "Pocket3D v9 · Hybrid AI",
                "100% locally generated Smooth UV Mesh + 0.27s Direct Voxel. Try typing 'เปลี่ยนสีตัวรถเวสป้าเป็นสีแดงเฟอร์รารี เบาะสีดำ' or click the color swatches below!",
                "สร้างสดบน M4 ทั้ง Smooth 3D Mesh และ Voxel 96³ ลองพิมพ์ 'เปลี่ยนสีตัวรถเวสป้าเป็นสีแดงเฟอร์รารี เบาะสีดำ' หรือจิ้มเปลี่ยนสีได้ทันที!",
            ),
            (
                "v9_biplane",
                "v9 AI · Vintage Red Biplane (Smooth + Voxel)",
                "v9 AI · เครื่องบินปีกสองชั้น (Smooth + Voxel)",
                "Pocket3D v9 · Hybrid AI",
                "100% locally generated on M4 (vs unrecognizable 1.5/10 blind 7B voxel code!). Try recoloring red body → cobalt blue in <0.5s!",
                "สร้างสดบน M4 คมกริบทุกปีก/ใบพัด/ล้อ (เทียบกับโมเดล 7B เดิมที่ดูไม่ออก) ลองเปลี่ยนสีแดงเป็นสีน้ำเงินโคบอลต์สดได้ใน <0.5 วิ!",
            ),
            (
                "v9_elephant",
                "v9 AI · Baby Elephant (Smooth + Voxel + Recolor)",
                "v9 AI · ลูกช้างหูชมพู (Smooth + Voxel + เปลี่ยนสีสด)",
                "Pocket3D v9 · Hybrid AI",
                "100% locally generated Baby Elephant. Try 'Recolor the gray body to pastel baby blue while keeping the pink ears'!",
                "สร้างสดบน M4 พร้อมแยกคลัสเตอร์สีเทา/ชมพู ลองเปลี่ยนสีตัวช้างเป็นฟ้าพาสเทลโดยคงหูชมพูไว้ได้ทันที!",
            ),
        ]
        for slug, name_en, name_th, fam, desc_en, desc_th in v9_items:
            sm_p = v9_dir / slug / f"{slug}_smooth.glb"
            vx_p = v9_dir / slug / f"{slug}_voxel96.glb"
            rf_p = v9_dir / slug / "shaded_ref.png"
            pl_p = v9_dir / slug / "palette.json"
            if sm_p.is_file():
                pal = []
                if pl_p.is_file():
                    try:
                        pal = json.loads(pl_p.read_text(encoding="utf-8"))
                    except Exception:
                        pal = []
                presets.append(
                    {
                        "id": slug,
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "pocket3d_v9",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": "",
                        "params": [],
                        "glb_url": f"./{sm_p.relative_to(WEB_DIR).as_posix()}",
                        "voxel_glb_url": f"./{vx_p.relative_to(WEB_DIR).as_posix()}" if vx_p.is_file() else None,
                        "ref_image_url": f"./{rf_p.relative_to(WEB_DIR).as_posix()}" if rf_p.is_file() else None,
                        "palette_clusters": pal,
                        "thumb_url": f"./{rf_p.relative_to(WEB_DIR).as_posix()}" if rf_p.is_file() else None,
                    }
                )

        # -1. PocketVoxel v7 Open-Vocabulary Stylized 3D Showcase Presets (32^3/64^3/128^3/256^3 Live Switch!)
        try:
            from voxel_3d.live_voxel_bridge import get_pocketvoxel_presets
            presets.extend(get_pocketvoxel_presets())
        except Exception:
            pass

        # 0. Real AI-Generated Track A v5 Multi-Part Showcase Presets (E07 — instant 56-103ms sliders & colors!)
        v5_e07_dir = ROOT / "results" / "phase10_track_a_v5_e07"
        v5_presets = [
            (
                "retro_camera_v5",
                "v5 AI · Retro Leica Camera (13m · C=1.00)",
                "v5 AI · กล้องฟิล์ม Leica (13 ชิ้น · C=1.00)",
                "Track A v5 · AI-Generated",
                "100% locally generated by fine-tuned Pocket3D-Coder-7B-v5 (Lossless BF16 MLX LoRA) from a Thai prompt — 13 connected meshes, 0.0mm gap, 22 live sliders & color pickers!",
                "สร้างสดออฟไลน์ด้วย Pocket3D-Coder-7B-v5 (Lossless BF16 MLX LoRA) จากคำสั่งภาษาไทย — แยก 13 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm ปรับขนาด/สี/วัสดุสดได้ 22 จุด!",
            ),
            (
                "ultraball_v5",
                "v5 AI · Ultra Ball H-Crown (9m · C=1.00)",
                "v5 AI · อัลตร้าบอลแถบ H (9 ชิ้น · C=1.00)",
                "Track A v5 · AI-Generated",
                "Generated locally from 2D Ultra Ball image by Architect-4B-v5 + Coder-7B-v5 — connected yellow H-crown, 0.0mm gap. Try swapping Top/Bot Color pickers live in ~57ms!",
                "สร้างสดจากภาพ 2D ด้วย Architect-4B-v5 + Coder-7B-v5 — แถบตัว H เชื่อมคราวน์บนครบ 0.0mm ลองสลับสี Top/Bot Color สดได้ใน 57ms!",
            ),
            (
                "pokeball_v5",
                "v5 AI · Multi-Part Pokéball (7m · C=1.00)",
                "v5 AI · โปเกบอล 7 ชิ้นส่วน (C=1.00)",
                "Track A v5 · AI-Generated",
                "Generated locally from a flat 2D icon by Track A v5 (from 0/6 untuned fail -> C=1.000) — 7 connected meshes, glossy red/white domes & multi-ring button!",
                "สร้างสดจากไอคอน 2D แบนด้วย Track A v5 (จากเดิมพัง 0/6 -> C=1.000) — 7 ชิ้นส่วนเชื่อมต่อสนิท 0.0mm!",
            ),
            (
                "desk_lamp_v5",
                "v5 AI · Architect Desk Lamp (8m · C=1.00)",
                "v5 AI · โคมไฟคอหงส์ทองเหลือง (8 ชิ้น · C=1.00)",
                "Track A v5 · AI-Generated",
                "Generated locally from a Thai prompt by Track A v5 (from 52.5mm floating untuned donut -> 0.0mm connected gooseneck lamp!)",
                "สร้างสดจากคำสั่งไทยด้วย Track A v5 (แก้จากเดิมโดนัทเขียวลอย 52.5mm เป็นโคมไฟคอหงส์เชื่อมต่อสนิท 0.0mm!)",
            ),
            (
                "ood_vintage_teapot",
                "v5 AI · Zero-Shot Teapot (OOD · C=0.94)",
                "v5 AI · กาน้ำชาวินเทจ (Zero-Shot OOD)",
                "Track A v5 · Unseen OOD",
                "Strictly unseen Zero-Shot OOD generation (NEVER in 31 training archetypes!) — 6 connected meshes with curved gold spout, handle & lid.",
                "สร้างแบบ Zero-Shot OOD (ไม่เคยอยู่ใน 31 แม่แบบตอนเทรน!) — 6 ชิ้นส่วนเชื่อมต่อสนิท พวยทอง หูจับ ฝาครบ!",
            ),
        ]
        for vid, name_en, name_th, fam, desc_en, desc_th in v5_presets:
            py_p = v5_e07_dir / vid / f"{vid}_best.py"
            if py_p.is_file():
                code = py_p.read_text(encoding="utf-8").strip()
                params = [p.to_public() for p in extract_parameters(code)]
                presets.append(
                    {
                        "id": f"v5-{vid}",
                        "name_en": name_en,
                        "name_th": name_th,
                        "family": fam,
                        "category": "v5_ai",
                        "desc_en": desc_en,
                        "desc_th": desc_th,
                        "code": code,
                        "params": params,
                        "thumb_url": f"./assets/renders/v5/{vid}_hero.png",
                    }
                )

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
        from voxel_3d.live_voxel_bridge import extract_voxel_ui_params, is_pocketvoxel_code
        if is_pocketvoxel_code(code):
            return {"ok": True, "error": None, "is_voxel": True, "params": extract_voxel_ui_params(code)}
        safe_ok, safe_err = check_sand3d_safety(code)
        params = [p.to_public() for p in extract_parameters(code)] if safe_ok else []
        return {"ok": safe_ok, "error": safe_err, "params": params}

    def rebuild(self, code: str, overrides: dict[str, Any] | None = None, voxel_res: int = 128) -> dict[str, Any]:
        stripped = (code or "").strip()
        if stripped.startswith("{") and '"room"' in stripped and '"items"' in stripped:
            return self.rebuild_room_layout(stripped)
        from voxel_3d.live_voxel_bridge import (
            apply_voxel_ui_overrides,
            compile_pocketvoxel_to_live_glb,
            extract_voxel_ui_params,
            is_pocketvoxel_code,
        )
        if is_pocketvoxel_code(stripped):
            patched = apply_voxel_ui_overrides(stripped, overrides)
            res = compile_pocketvoxel_to_live_glb(
                patched,
                cache_dir=LIVE_DIR / "_cache",
                web_dir=WEB_DIR,
                res=int(voxel_res),
            )
            res["code"] = patched
            res["params"] = extract_voxel_ui_params(patched)
            return res
        patched = apply_parameters(code, overrides) if overrides else code
        res = self.builder.compile_code(patched)
        params = [p.to_public() for p in extract_parameters(patched)] if res.get("ok") else [p.to_public() for p in extract_parameters(code)]
        res["code"] = patched
        res["params"] = params
        return res

    def rebuild_room_layout(self, layout_json_str: str) -> dict[str, Any]:
        """Recompile an edited Isometric Room Layout JSON directly to a live .glb (~0.3s)."""
        from scene_3d.generate_room import compile_layout_to_glb
        from scene_3d.spatial_verifier import resolve_semantic_layout, verify_room_layout

        try:
            raw = json.loads(layout_json_str)
        except Exception as exc:
            return {"ok": False, "error": f"Invalid Room JSON: {exc}"}
        # If any item lacks x_mm/y_mm, run semantic solver; otherwise keep user's exact coordinates
        items = raw.get("items") or []
        needs_solve = any(("x_mm" not in it or "y_mm" not in it) for it in items)
        layout = resolve_semantic_layout(raw) if needs_solve else raw
        ver = verify_room_layout(layout)
        digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode("utf-8")).hexdigest()[:14]
        lp = LIVE_DIR / f"live_room_{digest}.json"
        glb_name = f"live_room_{digest}.glb"
        glb_path = LIVE_DIR / glb_name
        formatted = json.dumps(layout, indent=2, ensure_ascii=False)
        lp.write_text(formatted, encoding="utf-8")
        t0 = time.perf_counter()
        b = compile_layout_to_glb(lp, glb_path)
        if not b.get("ok"):
            return {"ok": False, "error": b.get("error", "Room compile failed")}
        room_cfg = layout.get("room") or {}
        return {
            "ok": True,
            "glb_url": f"./assets/live/{glb_name}?t={int(time.time() * 1000)}",
            "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "mesh_count": int(b.get("mesh_count") or 0),
            "faces": int(b.get("faces") or 0),
            "extents_mm": [
                round(float(room_cfg.get("width_mm", 3600))),
                round(float(room_cfg.get("depth_mm", 3600))),
                round(float(room_cfg.get("height_mm", 2350))),
            ],
            "spatial_verify": ver.to_dict(),
            "code": formatted,
            "params": [],
        }

    # ------------------------------------------------------------------ RAG-Remix Search
    def _ensure_rag_thumb(self, render_rel_or_abs: str | None, thumb_root: str | None = None) -> str | None:
        if not render_rel_or_abs:
            return None
        src = Path(render_rel_or_abs)
        if not src.is_absolute():
            candidates = []
            if thumb_root == "rag_rich":
                candidates.extend([RAG_RICH_DIR / src, RAG5000_DIR / src, DATA_DIR / src])
            else:
                candidates.extend([RAG5000_DIR / src, RAG_RICH_DIR / src, DATA_DIR / src])
            src = next((c for c in candidates if c.is_file()), candidates[0])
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
        for th_word in sorted(THAI_TO_EN_LEXICON.keys(), key=len, reverse=True):
            if th_word in q:
                expanded.extend(THAI_TO_EN_LEXICON[th_word])
        for th_word, en_list in THAI_SYNONYMS.items():
            if th_word in q:
                expanded.extend(en_list)
        return list(dict.fromkeys(expanded))

    def rag_search(self, query: str, *, top_k: int = 8, mode: str = "fast") -> dict[str, Any]:
        q = (query or "").strip()
        if mode == "neural" and q and MLX_PYTHON.is_file():
            models = self.discover_models()
            # Prefer WePM-4B-MLX (91.2% R@5!) for neural Mode E retrieval (never a text-only Qwen coder!)
            rag_model = next(
                (m["id"] for m in models if "wepm-4b" in m["id"].lower() or "wepocketmodel1.0-4b" in m["id"].lower()),
                next((m["id"] for m in models if "wepm" in m["id"].lower() or "wepocket" in m["id"].lower()), None),
            )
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
            tags_str = " ".join(row.get("tags", [])) if isinstance(row.get("tags"), list) else ""
            hay = f"{rid} {fam} {src_tag} {row.get('name_en', '')} {row.get('name_th', '')} {tags_str}".lower().replace("_", " ").replace("-", " ")
            if not tokens:
                # Diverse default showcase: surface curated rich furniture + multi-part items first
                cur_bonus = 0.08 if src_tag == "curated_rich" else (0.04 if row.get("is_rich_long") else 0.0)
                parts_bonus = min(int(row.get("ast_parts", 1)), 5) * 0.02
                score = 0.85 + cur_bonus + parts_bonus - idx * 0.00005
            else:
                hits_cnt = sum(1 for tok in tokens if tok in hay)
                if hits_cnt == 0:
                    continue
                exact_bonus = 0.20 if any(tok in fam.lower() for tok in tokens) else 0.0
                cur_bonus = 0.12 if src_tag == "curated_rich" else (0.04 if row.get("is_rich_long") else 0.0)
                score = min(0.99, 0.55 + 0.30 * (hits_cnt / len(tokens)) + exact_bonus + cur_bonus)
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
                    "thumb_url": self._ensure_rag_thumb(thumb_ref, thumb_root=row.get("thumb_root")),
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

    # ------------------------------------------------------------------ Pocket3D v9: Instant Mesh Voxelizer & Live Recolor
    def _resolve_web_asset_path(self, asset_url: str) -> Path | None:
        raw = str(asset_url or "").split("?", 1)[0].strip()
        if not raw:
            return None
        clean = raw.lstrip("./").lstrip("/")
        cand = (WEB_DIR / clean).resolve()
        try:
            cand.relative_to(WEB_DIR.resolve())
        except ValueError:
            return None
        return cand if cand.is_file() else None

    def get_mesh_palette(self, glb_url: str) -> dict[str, Any]:
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "GLB file not found inside web assets"}
        try:
            from mesh_3d.mesh_color_editor import extract_dominant_uv_clusters
            clusters = extract_dominant_uv_clusters(glb_path)
            return {"ok": True, "clusters": clusters}
        except ImportError:
            proc = subprocess.run(
                [str(MLX_PYTHON), "-u", str(ROOT / "src" / "mesh_3d" / "mesh_color_editor.py"), "--in-glb", str(glb_path), "--out-glb", str(glb_path)],
                capture_output=True, text=True, timeout=45,
            )
            if proc.returncode == 0:
                try:
                    return {"ok": True, "clusters": json.loads(proc.stdout).get("clusters", [])}
                except Exception:
                    pass
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-240:]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def voxelize_mesh(self, glb_url: str, res: int = 96) -> dict[str, Any]:
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source smooth GLB not found"}
        clean_res = int(res) if int(res) in (48, 64, 96, 128) else 96
        base_stem = re.sub(r"_voxel\d+$", "", glb_path.stem)
        base_stem = re.sub(r"_(smooth|best)$", "", base_stem)
        out_vox = glb_path.parent / f"{base_stem}_voxel{clean_res}.glb"

        t0 = time.monotonic()
        try:
            from voxel_3d.mesh_to_voxel import glb_to_voxel_canvas
            canvas, vstats = glb_to_voxel_canvas(glb_path, res=clean_res, n_colors=48)
            vmesh, mstats = canvas.to_culled_greedy_trimesh(scale_m=0.35)
            vmesh.export(str(out_vox))
            stats = {**vstats, **mstats}
        except ImportError:
            proc = subprocess.run(
                [
                    str(MLX_PYTHON), "-u", str(ROOT / "src" / "voxel_3d" / "mesh_to_voxel.py"),
                    "--in-glb", str(glb_path), "--out-glb", str(out_vox), "--res", str(clean_res), "--n-colors", "48",
                ],
                capture_output=True, text=True, timeout=90,
            )
            stats = {}
            for ln in proc.stdout.splitlines():
                if ln.startswith("__MESH_TO_VOXEL__"):
                    stats = json.loads(ln[len("__MESH_TO_VOXEL__") :])
            if not out_vox.is_file():
                return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-240:]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        rel = out_vox.relative_to(WEB_DIR).as_posix()
        return {
            "ok": True,
            "res": clean_res,
            "voxel_glb_url": f"./{rel}?t={int(time.time() * 1000)}",
            "build_ms": round((time.monotonic() - t0) * 1000, 1),
            "faces": int(stats.get("triangles") or 0),
            "mesh_count": 1,
            "stats": stats,
        }

    def recolor_mesh(
        self,
        glb_url: str,
        *,
        instruction: str = "",
        edits: list[dict[str, str]] | None = None,
        ref_image_url: str | None = None,
        voxel_res: int = 96,
    ) -> dict[str, Any]:
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source GLB not found"}
        clean_res = int(voxel_res) if int(voxel_res) in (48, 64, 96, 128) else 96

        out_dir = LIVE_DIR / "recolor_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{re.sub(r'[^a-zA-Z0-9_-]', '_', glb_path.stem)[:32]}_{uuid.uuid4().hex[:6]}"
        out_smooth = out_dir / f"{tag}_smooth.glb"
        out_vox = out_dir / f"{tag}_voxel{clean_res}.glb"

        ref_path = self._resolve_web_asset_path(ref_image_url) if ref_image_url else None
        if ref_path is None:
            cand_ref = glb_path.parent / "shaded_ref.png"
            if not cand_ref.is_file():
                cand_ref = glb_path.parent.parent / "shaded_ref.png"
            if cand_ref.is_file():
                ref_path = cand_ref

        # Fast path (<0.5s): direct swatch edits without loading WePM-4B
        if edits and not instruction.strip():
            try:
                from mesh_3d.mesh_color_editor import apply_recolor_to_glb, extract_dominant_uv_clusters
                res = apply_recolor_to_glb(glb_path, out_smooth, edits, out_voxel_glb=out_vox, voxel_res=clean_res)
                new_clusters = extract_dominant_uv_clusters(out_smooth)
                ts = int(time.time() * 1000)
                return {
                    "ok": True,
                    "glb_url": f"./{out_smooth.relative_to(WEB_DIR).as_posix()}?t={ts}",
                    "voxel_glb_url": f"./{out_vox.relative_to(WEB_DIR).as_posix()}?t={ts}" if out_vox.is_file() else None,
                    "edits": edits,
                    "clusters": new_clusters,
                    "total_seconds": res.get("total_seconds", 0.0),
                    "build_ms": round(float(res.get("total_seconds", 0.0)) * 1000, 1),
                    "vlm_peak_gib": 0.0,
                }
            except ImportError:
                pass

        # Subprocess path (handles both WePM-4B natural-language Thai/EN planning + clean Metal RAM release!)
        cmd = [
            str(MLX_PYTHON), "-u", str(ROOT / "src" / "mesh_3d" / "mesh_color_editor.py"),
            "--in-glb", str(glb_path),
            "--out-glb", str(out_smooth),
            "--out-voxel-glb", str(out_vox),
            "--voxel-res", str(clean_res),
        ]
        if edits and not instruction.strip():
            cmd.extend(["--edits-json", json.dumps(edits, ensure_ascii=False)])
        else:
            cmd.extend(["--instruction", instruction.strip()])
            if ref_path is not None:
                cmd.extend(["--ref-image", str(ref_path)])

        env = dict(os.environ)
        env["HF_HOME"] = str(ROOT / "cache" / "hf")
        env["HF_HUB_OFFLINE"] = "1"
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        parsed = None
        for ln in proc.stdout.splitlines():
            if ln.startswith("__MESH_RECOLOR__"):
                parsed = json.loads(ln[len("__MESH_RECOLOR__") :])
        if not parsed or not parsed.get("ok") or not out_smooth.is_file():
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-300:] or "Recolor failed"}

        ts = int(time.time() * 1000)
        upd_pal = self.get_mesh_palette(f"./{out_smooth.relative_to(WEB_DIR).as_posix()}")
        return {
            "ok": True,
            "glb_url": f"./{out_smooth.relative_to(WEB_DIR).as_posix()}?t={ts}",
            "voxel_glb_url": f"./{out_vox.relative_to(WEB_DIR).as_posix()}?t={ts}" if out_vox.is_file() else None,
            "edits": parsed.get("edits") or [],
            "clusters": upd_pal.get("clusters") if upd_pal.get("ok") else (parsed.get("clusters") or []),
            "total_seconds": round(time.monotonic() - t0, 2),
            "build_ms": round(float(parsed.get("total_seconds") or 0.0) * 1000, 1),
            "vlm_peak_gib": float(parsed.get("vlm_peak_gib") or 0.0),
        }

    def export_rig_ready(self, glb_url: str, asset_type: str = "prop") -> dict[str, Any]:
        """Run Blender bpy Rig-Ready post-processor (~0.4s) to export clean 16K manifold GLB/FBX/OBJ."""
        glb_path = self._resolve_web_asset_path(glb_url)
        if glb_path is None:
            return {"ok": False, "error": "Source GLB not found"}
        clean_type = asset_type if asset_type in ("character", "creature", "vehicle", "furniture", "prop") else "prop"
        stem = re.sub(r"_(smooth|best|voxel\d+)$", "", glb_path.stem)
        out_dir = glb_path.parent / "rig_ready"
        out_fbx = out_dir / f"{stem}_rig_ready.fbx"
        out_glb = out_dir / f"{stem}_rig_ready.glb"
        out_obj = out_dir / f"{stem}_rig_ready.obj"
        meta_p = out_dir / f"{stem}_rig_meta.json"

        meta: dict[str, Any] = {}
        if not (out_fbx.is_file() and out_glb.is_file() and meta_p.is_file()):
            proc = subprocess.run(
                [
                    str(SAND3D_PYTHON), "-u", str(ROOT / "src" / "mesh_3d" / "rig_ready_prep.py"),
                    "--in-glb", str(glb_path),
                    "--out-dir", str(out_dir),
                    "--stem", stem,
                    "--asset-type", clean_type,
                    "--target-faces", "16000",
                ],
                capture_output=True, text=True, timeout=60,
            )
            for ln in proc.stdout.splitlines():
                if ln.startswith("__RIG_READY__"):
                    meta = json.loads(ln[len("__RIG_READY__") :])
            if not out_fbx.is_file():
                return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-240:] or "Rig-Ready export failed"}
        else:
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                meta = {"ok": True}

        ts = int(time.time() * 1000)
        return {
            "ok": True,
            "rig_fbx_url": f"./{out_fbx.relative_to(WEB_DIR).as_posix()}?t={ts}" if out_fbx.is_file() else None,
            "rig_glb_url": f"./{out_glb.relative_to(WEB_DIR).as_posix()}?t={ts}" if out_glb.is_file() else None,
            "rig_obj_url": f"./{out_obj.relative_to(WEB_DIR).as_posix()}?t={ts}" if out_obj.is_file() else None,
            "meta": meta,
        }

    # ------------------------------------------------------------------ Async Local AI Generation
    def start_generate_job(
        self,
        *,
        prompt: str,
        image_b64: str | None = None,
        model_id: str | None = None,
        max_iters: int = 3,
        route_mode: str = "auto",
        mesh_engine: str = "aligned_uv_auto",
        voxel_res: int = 128,
        delight_mode: str = "off",
    ) -> dict[str, Any]:
        if not MLX_PYTHON.is_file():
            return {"ok": False, "error": "Local MLX Python venv not found."}
        models = self.discover_models()
        if not models:
            return {"ok": False, "error": "No local MLX models found in models/."}

        clean_route = (
            route_mode
            if route_mode in ("auto", "text_to_mesh", "pocketvoxel_v7", "multipart_v5", "parametric_cad", "realistic_mesh")
            else "auto"
        )
        clean_mesh = (
            mesh_engine
            if mesh_engine in ("aligned_uv_auto", "aligned_uv", "aligned_uv_v2", "aligned_uv_mv", "hybrid_color", "triposr", "hunyuan3d")
            else "aligned_uv_auto"
        )
        clean_delight = delight_mode if delight_mode in ("off", "auto", "neural") else "off"
        clean_vres = int(voxel_res) if int(voxel_res) in (32, 64, 128, 256) else 128

        chosen = next((m["id"] for m in models if m["id"] == model_id), None)
        if clean_route in ("auto", "parametric_cad") and (chosen is None or "pocketvoxel" in (chosen or "").lower()):
            # Always use our E06 100% Pass@1 Retrieve-then-Edit CAD winner for Auto/CAD routes!
            chosen = next((m["id"] for m in models if m["id"] == "Qwen2.5-Coder-7B-Instruct-4bit"), models[0]["id"])
        if chosen is None:
            if clean_route == "pocketvoxel_v7":
                chosen = next(
                    (m["id"] for m in models if "pocketvoxel" in m["id"].lower() or m["id"] == "Qwen2.5-Coder-7B-Instruct-4bit"),
                    models[0]["id"],
                )
            elif clean_route == "multipart_v5":
                chosen = next((m["id"] for m in models if m["id"] == "Pocket3D-Coder-7B-v5-MLX-4bit"), models[0]["id"])
            elif image_b64:
                chosen = next((m["id"] for m in models if m["id"] == "WePM-4B-MLX-Pocket3D-SFT"), models[0]["id"])
            else:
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
            "stage_en": f"Starting Hybrid Local 3D Studio ({clean_route} · {chosen})...",
            "stage_th": f"กำลังเริ่ม Hybrid Local 3D Studio ({clean_route} · {chosen})...",
            "model": chosen,
            "route_mode": clean_route,
            "mesh_engine": clean_mesh,
            "delight_mode": clean_delight,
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
                "--route-mode",
                clean_route,
                "--mesh-engine",
                clean_mesh,
                "--delight-mode",
                clean_delight,
                "--voxel-res",
                str(clean_vres),
            ]
            if img_path is not None:
                cmd.extend(["--image", str(img_path)])
            try:
                job_timeout = 780 if clean_route in ("text_to_mesh", "multipart_v5", "auto") else 480
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=job_timeout)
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
                    if parsed.get("voxel_glb_path") and Path(parsed["voxel_glb_path"]).is_file():
                        rel_v = Path(parsed["voxel_glb_path"]).relative_to(WEB_DIR)
                        parsed["voxel_glb_url"] = f"./{rel_v.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("rig_fbx_path") and Path(parsed["rig_fbx_path"]).is_file():
                        rel_fbx = Path(parsed["rig_fbx_path"]).relative_to(WEB_DIR)
                        parsed["rig_fbx_url"] = f"./{rel_fbx.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("rig_glb_path") and Path(parsed["rig_glb_path"]).is_file():
                        rel_rglb = Path(parsed["rig_glb_path"]).relative_to(WEB_DIR)
                        parsed["rig_glb_url"] = f"./{rel_rglb.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("best_render_path") and Path(parsed["best_render_path"]).is_file():
                        rel_r = Path(parsed["best_render_path"]).relative_to(WEB_DIR)
                        parsed["render_url"] = f"./{rel_r.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("best_hero_path") and Path(parsed["best_hero_path"]).is_file():
                        rel_h = Path(parsed["best_hero_path"]).relative_to(WEB_DIR)
                        parsed["hero_url"] = f"./{rel_h.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("best_diff_path") and Path(parsed["best_diff_path"]).is_file():
                        rel_d = Path(parsed["best_diff_path"]).relative_to(WEB_DIR)
                        parsed["diff_url"] = f"./{rel_d.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("ref_image_path") and Path(parsed["ref_image_path"]).is_file():
                        rel_ref = Path(parsed["ref_image_path"]).relative_to(WEB_DIR)
                        parsed["input_image_url"] = f"./{rel_ref.as_posix()}?t={int(time.time() * 1000)}"
                    elif img_path is not None and img_path.is_file():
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

    def start_room_job(
        self,
        *,
        prompt: str,
        model_id: str | None = None,
        room_engine: str = "open_785k",
        theme: str = "auto",
        layout_strategy: str = "hybrid",
        use_orient_canonical: bool = True,
        max_iters: int = 2,
        samples: int = 24,
        res: int = 768,
        with_critic: bool = False,
    ) -> dict[str, Any]:
        if not MLX_PYTHON.is_file():
            return {"ok": False, "error": "Local MLX Python venv not found."}
        if not (prompt or "").strip():
            return {"ok": False, "error": "Please enter a room description in Thai or English."}
        models = self.discover_models()
        if not models:
            return {"ok": False, "error": "No local MLX models found in models/."}

        chosen = next((m["id"] for m in models if m["id"] == model_id), None)
        if chosen is None:
            chosen = next((m["id"] for m in models if m["id"] == "Qwen2.5-Coder-7B-Instruct-4bit"), models[0]["id"])
        clean_engine = room_engine if room_engine in ("room_v2", "open_785k", "parametric_14") else "open_785k"
        clean_theme = theme if theme in ("auto", "library", "classroom", "garage", "bedroom", "cafe", "studio", "default") else "auto"
        clean_strategy = layout_strategy if layout_strategy in ("hybrid", "template", "llm") else "hybrid"

        job_id = f"room_{uuid.uuid4().hex[:8]}"
        job_dir = LIVE_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        prog_file = job_dir / "progress.json"

        init_state = {
            "job_id": job_id,
            "prompt": prompt.strip(),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "queued",
            "route": "isometric_room",
            "room_engine": clean_engine,
            "theme": clean_theme,
            "step": 1,
            "total_steps": 4,
            "stage_en": f"Starting E20 Room v2 Composer ({clean_theme} · {clean_engine} · {chosen})...",
            "stage_th": f"กำลังเปิด E20 Room v2 ({clean_theme} · {clean_engine} · {chosen}) เพื่อออกแบบห้อง Isometric 3D...",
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
                "room",
                "--job-id",
                job_id,
                "--model-dir",
                str(MODELS_DIR / chosen),
                "--prompt",
                prompt.strip(),
                "--out-dir",
                str(job_dir),
                "--progress-file",
                str(prog_file),
                "--room-engine",
                clean_engine,
                "--theme",
                clean_theme,
                "--layout-strategy",
                clean_strategy,
                "--max-iters",
                str(max(1, min(3, int(max_iters)))),
                "--samples",
                str(max(12, min(48, int(samples)))),
                "--res",
                str(max(512, min(1024, int(res)))),
            ]
            if not use_orient_canonical:
                cmd.append("--no-orient")
            if with_critic:
                cmd.append("--with-critic")
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=480)
                parsed = None
                for line in proc.stdout.splitlines():
                    if line.startswith("__LIVE_JSON__"):
                        parsed = json.loads(line[len("__LIVE_JSON__") :])
                if parsed is None:
                    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
                    parsed = {
                        "status": "error",
                        "ok": False,
                        "route": "isometric_room",
                        "error": " | ".join(err_tail) or f"Exit code {proc.returncode}",
                    }
                else:
                    if parsed.get("best_glb_path") and Path(parsed["best_glb_path"]).is_file():
                        rel = Path(parsed["best_glb_path"]).relative_to(WEB_DIR)
                        parsed["glb_url"] = f"./{rel.as_posix()}?t={int(time.time() * 1000)}"
                    if parsed.get("best_render_path") and Path(parsed["best_render_path"]).is_file():
                        rel_r = Path(parsed["best_render_path"]).relative_to(WEB_DIR)
                        parsed["render_url"] = f"./{rel_r.as_posix()}?t={int(time.time() * 1000)}"
                    parsed.setdefault("prompt", init_state["prompt"])
                    parsed.setdefault("created_at", init_state["created_at"])
                parsed["job_id"] = job_id
                prog_file.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
                with self._jobs_lock:
                    self._jobs[job_id]["state"] = parsed
            except Exception as exc:
                err_state = {"job_id": job_id, "status": "error", "ok": False, "route": "isometric_room", "error": str(exc)}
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
            [p for p in LIVE_DIR.iterdir() if p.is_dir() and (p.name.startswith("gen_") or p.name.startswith("room_"))],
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
            voxel_glb_url = data.get("voxel_glb_url")
            if not voxel_glb_url:
                cand_vox = jdir / "glb" / f"{job_id}_voxel96.glb"
                if cand_vox.is_file():
                    voxel_glb_url = f"./{cand_vox.relative_to(WEB_DIR).as_posix()}"
            render_url = data.get("render_url")
            if not render_url:
                for cand_name in (f"{job_id}_iso.png", f"{job_id}_best_4view.png"):
                    best_ren = jdir / "renders" / cand_name
                    if best_ren.is_file():
                        render_url = f"./{best_ren.relative_to(WEB_DIR).as_posix()}"
                        break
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
                    "mesh_count": int((best_att or {}).get("mesh_count") or (data.get("mesh_stats") or {}).get("mesh_count") or 0),
                    "faces": int((best_att or {}).get("faces") or (data.get("mesh_stats") or {}).get("faces") or 0),
                    "total_seconds": float(data.get("total_seconds") or 0.0),
                    "peak_memory_gib": float(data.get("peak_memory_gib") or 0.0),
                    "glb_url": glb_url,
                    "voxel_glb_url": voxel_glb_url,
                    "palette_clusters": data.get("palette_clusters") or [],
                    "render_url": render_url,
                    "hero_url": data.get("hero_url"),
                    "input_image_url": input_image_url,
                    "connected_ok": data.get("connected_ok"),
                    "max_part_gap_mm": data.get("max_part_gap_mm"),
                    "code": data.get("code") or "",
                    "params": data.get("params") or [],
                    "attempts": atts,
                    "route": data.get("route") or "parametric_cad",
                    "engine_used": data.get("engine_used") or "closed_loop",
                    "router_decision": data.get("router_decision"),
                    "base_recipe_id": data.get("base_recipe_id"),
                    "critic": data.get("critic"),
                }
            )
        return {"ok": True, "items": items}

    def delete_history(self, job_id: str) -> dict[str, Any]:
        if not re.match(r"^(gen|room)_[a-f0-9]{6,16}$", job_id or ""):
            return {"ok": False, "error": "Invalid job_id"}
        target = (LIVE_DIR / job_id).resolve()
        if target.parent != LIVE_DIR.resolve() or not target.is_dir():
            return {"ok": False, "error": "History item not found"}
        shutil.rmtree(target)
        with self._jobs_lock:
            self._jobs.pop(job_id, None)
        return {"ok": True, "deleted": job_id}

    # ------------------------------------------------------------------ E32 Opt-In NVIDIA NIM 120B Render Critique
    def _resolve_critique_image_path(self, image_rel_path: str) -> tuple[Path | None, str | None, str | None]:
        """Strictly confine critique target images to repo `results/` or `web/assets/`."""
        raw = (image_rel_path or "").strip()
        if not raw or "\x00" in raw:
            return None, None, "image_rel_path is required"
        raw = raw.split("?", 1)[0].split("#", 1)[0]
        if raw.startswith("/") or raw.startswith("~") or "\\" in raw or re.match(r"^[A-Za-z]:", raw):
            return None, None, "Absolute or non-POSIX paths are forbidden"
        clean = raw[2:] if raw.startswith("./") else raw
        parts = Path(clean).parts
        if not parts or any(p in ("..", "") for p in parts):
            return None, None, "Path traversal ('..') is forbidden"

        allowed_roots = ((ROOT / "results").resolve(), (WEB_DIR / "assets").resolve())
        cand = (WEB_DIR / clean).resolve() if parts[0] == "assets" else (ROOT / clean).resolve()
        if not any(cand == base or base in cand.parents for base in allowed_roots):
            return None, None, "image_rel_path must stay inside results/ or web/assets/"
        if cand.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            return None, None, "image_rel_path must point to a .png, .jpg, .jpeg, or .webp image"
        if not cand.is_file():
            return None, None, f"Image file not found: {clean}"
        return cand, cand.relative_to(ROOT.resolve()).as_posix(), None

    @staticmethod
    def _lightweight_image_telemetry(image_path: Path) -> dict[str, Any]:
        """Fast local image stats for F26 fallback without importing torch/mlx/bpy."""
        info: dict[str, Any] = {"file_kb": round(image_path.stat().st_size / 1024.0, 1)}
        try:
            import numpy as np
            from PIL import Image

            with Image.open(image_path) as im:
                rgb = im.convert("RGB")
                info["width"], info["height"] = rgb.size
                if max(rgb.size) > 512:
                    rgb.thumbnail((512, 512))
                arr = np.asarray(rgb, dtype=np.float32)
            gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            cmax = arr.max(axis=-1)
            cmin = arr.min(axis=-1)
            sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
            # Foreground mask excludes uniform near-white/gray studio backdrop corners
            bg_ref = np.median(np.concatenate([arr[0, :, :], arr[-1, :, :]], axis=0), axis=0)
            fg = np.linalg.norm(arr - bg_ref, axis=-1) > 18.0
            if int(fg.sum()) < 64:
                fg = np.ones(gray.shape, dtype=bool)
            fg_g = gray[fg]
            gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
            gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
            grad = np.hypot(gx, gy)[fg]
            info.update(
                {
                    "fg_coverage_pct": round(float(fg.mean()) * 100.0, 2),
                    "fg_contrast_std": round(float(fg_g.std()), 2),
                    "fg_dynamic_range_p98_p02": round(float(np.percentile(fg_g, 98) - np.percentile(fg_g, 2)), 1),
                    "fg_mean_saturation": round(float(sat[fg].mean()), 3),
                    "fg_edge_sharpness_p90": round(float(np.percentile(grad, 90)), 1),
                    "fg_dark_crack_pct": round(float((fg_g < 18.0).mean()) * 100.0, 2),
                    "fg_specular_highlight_pct": round(float((fg_g > 242.0).mean()) * 100.0, 2),
                }
            )
        except Exception:
            pass
        return info

    def _run_local_3d_critic(self, resolved: Path, rel_norm: str) -> tuple[dict[str, Any], int]:
        """E36 100% offline Apple Silicon MLX critic via `.venvs/wepm-mlx` subprocess (zero eager GPU imports)."""
        from local_vlm.visual_3d_critic import DEFAULT_CRITIC_MLX_DIR, is_critic_model_available

        if not MLX_PYTHON.is_file() or not is_critic_model_available(DEFAULT_CRITIC_MLX_DIR):
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "mode": "local_wepm4b_3d_critic_mlx",
                    "error": "Local WePM-4B-3D-Critic-MLX weights not installed on External SSD",
                },
                503,
            )
        script = ROOT / "src" / "local_vlm" / "visual_3d_critic.py"
        pr = subprocess.run(
            [str(MLX_PYTHON), str(script), "--image", str(resolved), "--model-dir", str(DEFAULT_CRITIC_MLX_DIR)],
            capture_output=True,
            text=True,
            env=self._ssd_env(),
            timeout=90,
            check=False,
        )
        if pr.returncode != 0:
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "mode": "local_wepm4b_3d_critic_mlx",
                    "error": (pr.stderr or pr.stdout or "Local 3D critic failed")[-300:],
                },
                503,
            )
        lines = [ln.strip() for ln in pr.stdout.splitlines() if ln.strip().startswith("{")]
        data = json.loads(lines[-1]) if lines else {}
        parsed = data.get("parsed") if isinstance(data.get("parsed"), dict) else {}
        return (
            {
                "ok": bool(data.get("ok")),
                "offline_safe": True,
                "model": "WePM-4B-3D-Critic-MLX",
                "mode": "local_wepm4b_3d_critic_mlx",
                "image_rel_path": rel_norm,
                "scores": {
                    "geometry_silhouette": parsed.get("geometry_score"),
                    "material_pbr_realism": parsed.get("pbr_score"),
                    "artifact_cleanliness": parsed.get("cleanliness_score"),
                    "overall_quality": parsed.get("overall_score"),
                },
                "defect_class": parsed.get("defect_class"),
                "repair_action": parsed.get("repair_action"),
                "critique": parsed.get("verdict", ""),
                "closed_loop_repair": data.get("closed_loop_repair", {}),
                "latency_ms": data.get("latency_ms"),
                "peak_memory_gib": data.get("peak_memory_gib"),
            },
            200 if data.get("ok") else 503,
        )

    def vlm_critique(self, *, image_rel_path: str, prompt: str = "", mode: str = "nim") -> tuple[dict[str, Any], int]:
        """POST /api/vlm-critique — E32 Opt-In NVIDIA NIM 120B or E36 Offline Local WePM-4B-3D-Critic MLX."""
        resolved, rel_norm, path_err = self._resolve_critique_image_path(image_rel_path)
        if path_err or resolved is None or rel_norm is None:
            return {"ok": False, "error": path_err or "Invalid image_rel_path"}, 400

        req_mode = str(mode or "nim").strip().lower()
        if req_mode == "local":
            return self._run_local_3d_critic(resolved, rel_norm)

        from providers.nvidia_nim import (
            DEFAULT_VL_JUDGE_MODEL,
            NvidiaNIMClient,
            NvidiaNemotronVLJudge,
            extract_json,
            is_available,
        )

        if not is_available():
            if req_mode == "auto":
                return self._run_local_3d_critic(resolved, rel_norm)
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "error": "NVIDIA_API_KEY not configured (Pocket3D runs 100% offline-safe)",
                },
                503,
            )

        desc = (prompt or resolved.stem.replace("_", " ")).strip()[:300]
        client = NvidiaNIMClient(min_interval_sec=1.65, max_retries=1)
        judge = NvidiaNemotronVLJudge(client=client, model=DEFAULT_VL_JUDGE_MODEL)
        res = judge.score_single_render(resolved, object_description=desc)
        if res.get("ok") and isinstance(res.get("parsed"), dict):
            parsed_live = res["parsed"]
            live_scores = {}
            for k in (
                "geometry_silhouette",
                "material_pbr_realism",
                "artifact_cleanliness",
                "prompt_object_fidelity",
                "overall_quality",
            ):
                if k in parsed_live:
                    try:
                        live_scores[k] = round(max(0.0, min(10.0, float(parsed_live[k]))), 2)
                    except Exception:
                        pass
            live_flags = parsed_live.get("failure_flags") if isinstance(parsed_live.get("failure_flags"), list) else []
            return (
                {
                    "ok": True,
                    "model": res.get("model") or judge.model,
                    "mode": "live_nim_120b_vision",
                    "f26_fallback_used": False,
                    "image_rel_path": rel_norm,
                    "scores": live_scores,
                    "critique": str(parsed_live.get("critique") or "").strip(),
                    "failure_flags": [str(x) for x in live_flags[:6]],
                    "latency_ms": res.get("latency_ms"),
                },
                200,
            )

        err_msg = str(res.get("error") or "")
        is_f26 = res.get("http_status") == 503 or "503" in err_msg or "safety" in err_msg.lower()
        if not is_f26:
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "model": judge.model,
                    "error": err_msg or "NVIDIA NIM vision critique failed",
                },
                503,
            )

        # F26 automatic fallback: local pixel telemetry + live NIM 120B text rubric auditor
        telemetry = self._lightweight_image_telemetry(resolved)
        sys_msg = (
            "You are a strict 3D asset quality auditor. Given objective foreground pixel telemetry "
            "for a 3D render, score 5 axes (0.0-10.0) conservatively and return ONLY compact JSON: "
            '{"scores":{"geometry_silhouette":0.0,"material_pbr_realism":0.0,'
            '"artifact_cleanliness":0.0,"prompt_object_fidelity":0.0,"overall_quality":0.0},'
            '"critique":"1-2 concise sentences","failure_flags":[]}.'
        )
        usr_msg = json.dumps(
            {
                "asset_description": desc,
                "image_rel_path": rel_norm,
                "local_pixel_telemetry": telemetry,
                "note": "Hosted NIM image_url screening returned HTTP 503 (F26); audit strictly from telemetry.",
            },
            ensure_ascii=False,
        )
        fb = client.chat_completions(
            DEFAULT_VL_JUDGE_MODEL,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            temperature=0.1,
            max_tokens=1024,
            timeout=45.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if not fb.get("ok"):
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "f26_fallback_used": True,
                    "model": DEFAULT_VL_JUDGE_MODEL,
                    "error": str(fb.get("error") or err_msg),
                },
                503,
            )

        raw_fb_text = str(fb.get("content") or fb.get("reasoning_content") or "").strip()
        try:
            parsed = extract_json(raw_fb_text) if raw_fb_text else {}
        except Exception:
            parsed = {}
        if not isinstance(parsed, dict) or not parsed:
            return (
                {
                    "ok": False,
                    "offline_safe": True,
                    "f26_fallback_used": True,
                    "model": DEFAULT_VL_JUDGE_MODEL,
                    "error": "NIM 120B fallback returned unparseable JSON",
                },
                503,
            )
        raw_scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else parsed
        scores = {}
        for k in (
            "geometry_silhouette",
            "material_pbr_realism",
            "artifact_cleanliness",
            "prompt_object_fidelity",
            "overall_quality",
        ):
            if k in raw_scores:
                try:
                    scores[k] = round(max(0.0, min(10.0, float(raw_scores[k]))), 2)
                except Exception:
                    pass
        flags = parsed.get("failure_flags") if isinstance(parsed.get("failure_flags"), list) else []
        total_ms = round(float(res.get("latency_ms") or 0.0) + float(fb.get("latency_ms") or 0.0), 1)
        return (
            {
                "ok": True,
                "model": DEFAULT_VL_JUDGE_MODEL,
                "mode": "f26_local_telemetry_plus_nim120b_rubric",
                "f26_fallback_used": True,
                "f26_vision_error": err_msg,
                "image_rel_path": rel_norm,
                "telemetry": telemetry,
                "scores": scores,
                "critique": str(parsed.get("critique") or "").strip(),
                "failure_flags": [str(x) for x in flags[:6]],
                "latency_ms": total_ms,
            },
            200,
        )
