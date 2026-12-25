"""Pocket3D v10 — Unified 4-Track End-to-End Multimodal CLI (`E19` + `E20` + `E21` + `E22`).

Chains every hot-swappable ``src/contracts/`` registry cleanly across venvs:
    Audio (.wav) -> ASR_REGISTRY -> VoiceTo3DBridge / HybridRouter
      -> (Track A CORE3D_REGISTRY  OR  Track B SCENE_REGISTRY)
      -> Track 3 RIG_REGISTRY (for Track A assets)
      -> TTS_REGISTRY Thai/EN spoken status confirmation
      -> structured e2e_receipt.json

Honors all five plug-and-play environment overrides without changing a single line of code:
    POCKET3D_ASR_PROVIDER, POCKET3D_TTS_PROVIDER, POCKET3D_MESH3D_PROVIDER,
    POCKET3D_RIG_PROVIDER, POCKET3D_SCENE_PROVIDER
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

SPEECH_PYTHON = ROOT / ".venvs" / "speech-mlx" / "bin" / "python"
UNIRIG_PROVIDER_FILE = (
    ROOT / "Team_Starter_Kit" / "Update2" / "03_track3_plug_and_play_rigging" / "unirig_external_provider.py"
)

from contracts.mesh3d import (  # noqa: E402
    CORE3D_REGISTRY,
    CanonicalPose,
    Mesh3DArtifact,
    Mesh3DRequest,
    PBRMapSet,
)
from contracts.rigging import RIG_REGISTRY, RigArtifact, RigRequest  # noqa: E402
from contracts.scene import SCENE_REGISTRY, RoomSceneArtifact, RoomSceneRequest  # noqa: E402
from contracts.speech import (  # noqa: E402
    ASR_REGISTRY,
    TTS_REGISTRY,
    SpeechSynthesisResult,
    SpeechTranscriptionResult,
)


# Verified v10 E19/E22 cached assets for fast `--dry-run-3d` demos & CI pass-through
_CACHED_V10_ASSETS: list[tuple[tuple[str, ...], str, Path]] = [
    (
        ("ร่ม", "umbrella"),
        "umbrella",
        ROOT / "results" / "e19_delight_pbr" / "umbrella_candB_iid_fused.glb",
    ),
    (
        ("เวสป้า", "vespa", "scooter", "รถ"),
        "vespa",
        ROOT / "results" / "e19_delight_pbr" / "vespa_candB_iid_fused.glb",
    ),
    (
        ("แผงวงจร", "pcb", "circuit", "ชิป"),
        "pcb",
        ROOT / "results" / "e19_delight_pbr" / "pcb_candB_iid_fused.glb",
    ),
    (
        ("คีย์บอร์ด", "keyboard", "mechanical"),
        "keyboard",
        ROOT / "results" / "e19_delight_pbr" / "keyboard_candB_iid_fused.glb",
    ),
    (
        ("หุ่นยนต์", "robot", "อัศวิน", "knight", "samurai", "character", "a-pose", "ตัวละคร"),
        "v95_robot_hero_th",
        ROOT
        / "Team_Starter_Kit"
        / "Update2"
        / "02_sample_v10_multimesh_pbr_and_rigged"
        / "inputs_apose_character"
        / "v95_robot_hero_th_rig_ready.glb",
    ),
]


def _inspect_glb_quick(glb_path: Path) -> dict[str, Any]:
    """Pure-stdlib glTF 2.0 header stats (mesh count, byte size, materials)."""
    data = glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return {"glb_bytes": len(data), "mesh_count": 0}
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    if chunk_type != 0x4E4F534A:
        return {"glb_bytes": len(data), "mesh_count": 0}
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    return {
        "glb_bytes": len(data),
        "mesh_count": len(gltf.get("meshes", [])),
        "material_count": len(gltf.get("materials", [])),
        "texture_count": len(gltf.get("textures", [])),
    }


def _resolve_cached_v10_glb(prompt: str, explicit_glb: str | None = None) -> tuple[str, Path]:
    if explicit_glb:
        p = Path(explicit_glb)
        return p.stem, p
    low = (prompt or "").lower()
    for keys, slug, path in _CACHED_V10_ASSETS:
        if any(k in low for k in keys) and path.is_file():
            return slug, path
    # Default fallback to verified E19 umbrella or vespa
    for _, slug, path in _CACHED_V10_ASSETS:
        if path.is_file():
            return slug, path
    raise FileNotFoundError("No verified v10 cached GLB found on external SSD.")


class CachedV10Core3DProvider:
    """Fast deterministic ``Core3DProvider`` pass-through over verified v10 E19 Multi-Mesh PBR GLBs.

    Activated explicitly via ``--dry-run-3d`` or ``POCKET3D_MESH3D_PROVIDER=pocket3d_v10_cached``
    for fast CI/E2E demos without spending ~4 minutes regenerating Hunyuan3D+Marigold from scratch.
    """

    provider_id: str = "pocket3d_v10_cached"
    backbone_id: str = "hunyuan3d_v10_e19_cached_passthrough"

    def is_available(self) -> bool:
        return any(p.is_file() for _, _, p in _CACHED_V10_ASSETS)

    def generate(self, request: Mesh3DRequest) -> Mesh3DArtifact:
        errs = request.validate()
        if errs:
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                status="failed",
                error="; ".join(errs),
            )
        t0 = time.monotonic()
        try:
            slug, src_glb = _resolve_cached_v10_glb(
                request.prompt,
                explicit_glb=request.extra.get("cached_glb"),
            )
            if not src_glb.is_file():
                return Mesh3DArtifact(
                    item_id=request.item_id,
                    backbone_id=self.backbone_id,
                    prompt=request.prompt,
                    status="failed",
                    error=f"Cached GLB not found: {src_glb}",
                )
            out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "v10_multimodal_e2e" / request.item_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            dst_glb = out_dir / f"{slug}_v10_pbr.glb"
            shutil.copy2(src_glb, dst_glb)
            stats = _inspect_glb_quick(dst_glb)
            return Mesh3DArtifact(
                item_id=slug,
                backbone_id=self.backbone_id,
                glb_path=str(dst_glb),
                pbr_maps=PBRMapSet(delight_mode=request.delight_mode),
                canonical_pose=CanonicalPose(up_axis="+Y", front_axis="+Z", unit="meter", grounded=True),
                metrics={
                    **stats,
                    "passthrough_seconds": round(time.monotonic() - t0, 4),
                },
                prompt=request.prompt,
                engine=request.engine,
                status="ok",
                extra={
                    "mode": "dry_run_3d_cached_v10_passthrough",
                    "source_glb": str(src_glb),
                    "asset_slug": slug,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def bootstrap_all_registries() -> dict[str, list[str]]:
    """Register all 4 Pocket3D v10 subsystem registries safely without importing heavy ML runtimes."""
    # Track 1: Speech ASR + TTS
    import speech

    speech.register_default_providers()

    # Track A: Core 3D (live v10 local + fast cached pass-through)
    try:
        importlib.import_module("mesh_3d.text_to_3d_pipeline")
    except Exception:
        pass
    CORE3D_REGISTRY.register(
        "pocket3d_v10_cached",
        CachedV10Core3DProvider,
        priority=5,
        description="Verified v10 E19 Multi-Mesh PBR cached GLB pass-through (--dry-run-3d)",
        overwrite=True,
    )

    # Track B: Isometric Room Composer v2
    try:
        importlib.import_module("scene_3d.open_scene_composer")
    except Exception:
        pass

    # Track 3: Auto-Rigging (local bpy prop + humanoid + external UniRig drop-in bridge)
    for mod in ("mesh_3d.auto_rig_prop", "mesh_3d.auto_rig_humanoid"):
        try:
            importlib.import_module(mod)
        except Exception:
            pass
    if UNIRIG_PROVIDER_FILE.is_file() and "unirig_external" not in RIG_REGISTRY:
        try:
            spec = importlib.util.spec_from_file_location("unirig_external_provider", str(UNIRIG_PROVIDER_FILE))
            if spec and spec.loader:
                mod_ext = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod_ext)
                mod_ext.register_external_provider(default=False, priority=60)
        except Exception:
            pass

    return {
        "asr": ASR_REGISTRY.ids(),
        "tts": TTS_REGISTRY.ids(),
        "mesh3d": CORE3D_REGISTRY.ids(),
        "scene": SCENE_REGISTRY.ids(),
        "rig": RIG_REGISTRY.ids(),
    }


def _run_asr_cross_venv(
    audio_path: Path,
    *,
    provider_id: str | None,
    language: str,
) -> tuple[SpeechTranscriptionResult, str]:
    """Run ASR via ASR_REGISTRY, auto-dispatching to `.venvs/speech-mlx` if current venv lacks MLX/ONNX."""
    effective_pid = provider_id or os.environ.get(ASR_REGISTRY.env_var) or None
    try:
        prov = ASR_REGISTRY.get(provider_id, require_available=True, fallback=(provider_id is None))
        if effective_pid is None or prov.provider_id == effective_pid:
            return prov.transcribe(audio_path, language=language), prov.provider_id
    except Exception:
        pass

    # Fallback: dispatch to dedicated `.venvs/speech-mlx` when called from another venv (e.g. mesh3d/wepm-mlx)
    if SPEECH_PYTHON.is_file() and Path(sys.executable).resolve() != SPEECH_PYTHON.resolve():
        sub_code = (
            "import json, sys; sys.path.insert(0, '/Volumes/A/AI Workshop II/src'); "
            "import speech; from contracts.speech import ASR_REGISTRY; "
            "p = ASR_REGISTRY.get(sys.argv[2] or None); "
            "res = p.transcribe(sys.argv[1], language=sys.argv[3]); "
            "print('__E2E_ASR__' + json.dumps(res.to_dict(), ensure_ascii=False))"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        r = subprocess.run(
            [str(SPEECH_PYTHON), "-c", sub_code, str(audio_path), effective_pid or "", language],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("__E2E_ASR__"):
                res = SpeechTranscriptionResult.from_dict(json.loads(ln[len("__E2E_ASR__") :]))
                return res, res.provider_id
        raise RuntimeError(f"Cross-venv ASR failed (rc={r.returncode}): {(r.stderr or r.stdout)[-400:]}")

    # Final direct resolution (lets Registry apply its standard priority fallback)
    prov = ASR_REGISTRY.get(provider_id)
    return prov.transcribe(audio_path, language=language), prov.provider_id


def _build_spoken_confirmation(
    transcript: str,
    intent: str,
    route: str,
    *,
    rig_art: RigArtifact | None,
    scene_art: RoomSceneArtifact | None,
    lang: str,
) -> str:
    is_en = lang == "en"
    if intent == "scene_room" and scene_art is not None:
        n_obj = len(scene_art.objects_placed)
        if is_en:
            return f"Pocket3D composed your {scene_art.theme} isometric 3D room with {n_obj} verified collision-free objects."
        return f"พ็อกเก็ตสามดีจัดฉากห้องสามมิติธีม{scene_art.theme} พร้อมวัตถุ {n_obj} ชิ้นเรียบร้อยแล้วครับ"
    if rig_art is not None and rig_art.status == "ok":
        n_joints = len(rig_art.joints)
        n_clips = len(rig_art.animations)
        if is_en:
            return f"Pocket3D built your 3D asset and rigged {n_joints} joints with {n_clips} animations."
        return f"พ็อกเก็ตสามดีสร้างโมเดลสามมิติและใส่กระดูก {n_joints} ข้อ พร้อมแอนิเมชัน {n_clips} ท่าเรียบร้อยแล้วครับ"
    if is_en:
        return f"Pocket3D completed your 3D asset via {route}."
    return "พ็อกเก็ตสามดีสร้างโมเดลสามมิติเรียบร้อยแล้วครับ"


def _infer_skeleton_type(transcript: str, asset_type: str | None, slug: str) -> tuple[str, list[str]]:
    low = f"{transcript} {asset_type or ''} {slug}".lower()
    if asset_type == "character" or any(
        k in low for k in ("หุ่นยนต์", "robot", "character", "อัศวิน", "knight", "samurai", "a-pose", "a_pose", "hero")
    ):
        return "humanoid", ["idle", "wave", "walk"]
    return "prop", ["articulate_demo", "idle"]


def _slugify(text: str, fallback: str = "e2e_asset") -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return ascii_part[:36] if ascii_part else fallback


def run_multimodal_e2e(
    *,
    audio_path: str | Path | None = None,
    prompt: str | None = None,
    out_dir: str | Path,
    item_id: str | None = None,
    language: str = "auto",
    asr_provider: str | None = None,
    core3d_provider: str | None = None,
    scene_provider: str | None = None,
    rig_provider: str | None = None,
    tts_provider: str | None = None,
    dry_run_3d: bool = False,
    cached_glb: str | None = None,
    use_wepm: bool = True,
    skip_rig: bool = False,
    skip_tts: bool = False,
    scene_samples: int = 24,
    scene_res: int = 768,
) -> dict[str, Any]:
    """Execute the full 4-Track Multimodal Pocket3D v10 pipeline and write ``e2e_receipt.json``."""
    t_start = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    registries = bootstrap_all_registries()

    from speech.audio_utils import detect_script_language
    from speech.thai_3d_postprocessor import postprocess_3d_transcript
    from speech.voice_to_3d_bridge import _run_router_and_architect_local, classify_voice_intent

    env_overrides = {
        k: os.environ.get(k)
        for k in (
            "POCKET3D_ASR_PROVIDER",
            "POCKET3D_TTS_PROVIDER",
            "POCKET3D_MESH3D_PROVIDER",
            "POCKET3D_RIG_PROVIDER",
            "POCKET3D_SCENE_PROVIDER",
            "POCKET3D_ASR_PLUGIN_SPEC",
            "POCKET3D_ASR_PLUGIN_CMD",
            "POCKET3D_ASR_WEBHOOK_URL",
            "POCKET3D_EXTERNAL_RIG_DIR",
        )
        if os.environ.get(k)
    }

    # --- Stage 1: Track 1 ASR ---
    asr_res: SpeechTranscriptionResult | None = None
    asr_used: str | None = None
    if audio_path is not None:
        in_audio = Path(audio_path)
        asr_res, asr_used = _run_asr_cross_venv(in_audio, provider_id=asr_provider, language=language)
        if asr_res.status != "ok":
            receipt = {
                "ok": False,
                "stage_failed": "asr",
                "error": asr_res.error,
                "asr": asr_res.to_dict(),
                "env_overrides": env_overrides,
                "elapsed_seconds": round(time.monotonic() - t_start, 3),
            }
            (out_p / "e2e_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return receipt
        pp_res = postprocess_3d_transcript(asr_res.text)
        transcript = pp_res.corrected_text
        detected_lang = asr_res.language
    elif prompt and prompt.strip():
        transcript = prompt.strip()
        pp_res = None
        detected_lang = detect_script_language(transcript)
    else:
        raise ValueError("Provide either --audio <wav> or --prompt <text>.")

    # --- Stage 2: Voice Intent + HybridRouter + Optional WePM-4B Architect ---
    intent_info = classify_voice_intent(transcript)
    intent = intent_info["intent"]
    planning: dict[str, Any]
    if intent == "scene_room":
        route = "scene_room"
        asset_type = "scene"
        planning = {"prompt": transcript, "route": "scene_room", "reason": intent_info["reason"], "wepm_used": False}
    else:
        planning = _run_router_and_architect_local(transcript, use_wepm=use_wepm)
        route = str(planning["router"]["route"])
        arch_json = planning.get("architect_json") or {}
        asset_type = str(arch_json.get("asset_type") or "prop")

    run_item_id = item_id or _slugify(Path(audio_path).stem if audio_path else transcript)

    # --- Stage 3: Track A (CORE3D_REGISTRY) OR Track B (SCENE_REGISTRY) ---
    mesh_art: Mesh3DArtifact | None = None
    scene_art: RoomSceneArtifact | None = None
    rig_art: RigArtifact | None = None
    core3d_used: str | None = None
    scene_used: str | None = None
    rig_used: str | None = None

    if intent == "scene_room":
        scene_prov = SCENE_REGISTRY.get(scene_provider)
        scene_used = scene_prov.provider_id
        s_req = RoomSceneRequest(
            prompt=transcript,
            scene_id=run_item_id,
            out_dir=str(out_p / "scene"),
            theme="auto",
            samples=int(scene_samples),
            provider_id=scene_used,
            extra={"layout_strategy": "hybrid", "resolution": int(scene_res)},
        )
        scene_art = scene_prov.compose(s_req)
        scene_art.save_json(out_p / "scene_artifact.json")
    else:
        effective_core3d = core3d_provider or os.environ.get(CORE3D_REGISTRY.env_var) or (
            "pocket3d_v10_cached" if dry_run_3d else None
        )
        core_prov = CORE3D_REGISTRY.get(effective_core3d)
        core3d_used = core_prov.provider_id
        m_req = Mesh3DRequest(
            prompt=transcript,
            item_id=run_item_id,
            out_dir=str(out_p / "mesh3d"),
            delight_mode="auto",
            asset_type=asset_type,
            extra={"cached_glb": cached_glb} if cached_glb else {},
        )
        mesh_art = core_prov.generate(m_req)
        mesh_art.save_json(out_p / "mesh3d_artifact.json")

        # --- Stage 4: Track 3 Auto-Rigging (RIG_REGISTRY) ---
        if not skip_rig and mesh_art.status == "ok" and mesh_art.glb_path:
            rig_prov = RIG_REGISTRY.get(rig_provider)
            rig_used = rig_prov.provider_id
            slug = str(mesh_art.extra.get("asset_slug") or mesh_art.item_id or run_item_id)
            skel_type, anim_clips = _infer_skeleton_type(transcript, asset_type, slug)
            r_req = RigRequest(
                input_glb=mesh_art.glb_path,
                out_dir=str(out_p / "rigged"),
                item_id=slug,
                skeleton_type=skel_type,  # type: ignore[arg-type]
                animations=anim_clips,
                export_fbx=True,
                ground_feet=True,
                provider_id=rig_used,
            )
            rig_art = rig_prov.rig_and_animate(r_req)
            rig_art.save_json(out_p / "rig_artifact.json")

    # --- Stage 5: Track 1 Spoken Status Feedback (TTS_REGISTRY) ---
    tts_res: SpeechSynthesisResult | None = None
    tts_used: str | None = None
    if not skip_tts:
        tts_prov = TTS_REGISTRY.get(tts_provider)
        tts_used = tts_prov.provider_id
        fb_lang = "en" if detected_lang == "en" else "th"
        fb_text = _build_spoken_confirmation(
            transcript,
            intent,
            route,
            rig_art=rig_art,
            scene_art=scene_art,
            lang=fb_lang,
        )
        tts_res = tts_prov.synthesize(fb_text, out_p / "status_feedback.wav", language=fb_lang)

    # --- Stage 6: Contract Validation & Unified Receipt ---
    validations = {
        "asr_errors": asr_res.validate() if asr_res else [],
        "mesh3d_errors": mesh_art.validate() if mesh_art else [],
        "scene_errors": scene_art.validate() if scene_art else [],
        "rig_errors": rig_art.validate() if rig_art else [],
        "tts_errors": tts_res.validate() if tts_res else [],
    }
    missing = {
        "asr": asr_res.missing_files() if asr_res else [],
        "mesh3d": mesh_art.missing_files() if mesh_art else [],
        "scene": scene_art.missing_files() if scene_art else [],
        "rig": rig_art.missing_files() if rig_art else [],
        "tts": tts_res.missing_files() if tts_res else [],
    }
    stage_statuses = [
        x.status for x in (asr_res, mesh_art, scene_art, rig_art, tts_res) if x is not None
    ]
    all_ok = (
        all(st == "ok" for st in stage_statuses)
        and all(len(v) == 0 for v in validations.values())
        and all(len(v) == 0 for v in missing.values())
    )

    receipt = {
        "ok": all_ok,
        "item_id": run_item_id,
        "input_mode": "audio" if audio_path else "text",
        "audio_input": str(audio_path) if audio_path else None,
        "transcript": transcript,
        "detected_language": detected_lang,
        "intent": intent_info,
        "route": route,
        "providers_used": {
            "asr": asr_used,
            "core3d": core3d_used,
            "scene": scene_used,
            "rig": rig_used,
            "tts": tts_used,
        },
        "env_overrides": env_overrides,
        "registered_registries": registries,
        "contract_validations": validations,
        "missing_files": missing,
        "stages": {
            "asr": asr_res.to_dict() if asr_res else None,
            "planning": planning,
            "mesh3d": mesh_art.to_dict() if mesh_art else None,
            "scene": scene_art.to_dict() if scene_art else None,
            "rig": rig_art.to_dict() if rig_art else None,
            "tts": tts_res.to_dict() if tts_res else None,
        },
        "elapsed_seconds": round(time.monotonic() - t_start, 3),
    }
    (out_p / "e2e_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pocket3D v10 Unified 4-Track Multimodal E2E CLI (Speech -> Core3D/Room -> Rig -> TTS)"
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--audio", type=Path, help="Path to input .wav/.mp3/.m4a voice command")
    src_grp.add_argument("--prompt", type=str, help="Direct Thai/EN text prompt (skips ASR)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for artifacts & e2e_receipt.json")
    ap.add_argument("--item-id", type=str, default=None, help="Optional asset/scene identifier")
    ap.add_argument("--language", type=str, default="auto", help="ASR language hint: auto|th|en")
    ap.add_argument("--asr-provider", type=str, default=None, help="Override ASR_REGISTRY provider (or POCKET3D_ASR_PROVIDER)")
    ap.add_argument("--core3d-provider", type=str, default=None, help="Override CORE3D_REGISTRY provider (or POCKET3D_MESH3D_PROVIDER)")
    ap.add_argument("--scene-provider", type=str, default=None, help="Override SCENE_REGISTRY provider (or POCKET3D_SCENE_PROVIDER)")
    ap.add_argument("--rig-provider", type=str, default=None, help="Override RIG_REGISTRY provider (or POCKET3D_RIG_PROVIDER)")
    ap.add_argument("--tts-provider", type=str, default=None, help="Override TTS_REGISTRY provider (or POCKET3D_TTS_PROVIDER)")
    ap.add_argument("--dry-run-3d", action="store_true", help="Pass through verified v10 E19 Multi-Mesh PBR GLB via CORE3D_REGISTRY")
    ap.add_argument("--cached-glb", type=str, default=None, help="Optional explicit cached GLB path when using --dry-run-3d")
    ap.add_argument("--no-wepm", action="store_true", help="Skip WePM-4B Architect LLM (fast deterministic HybridRouter only)")
    ap.add_argument("--no-rig", action="store_true", help="Skip Track 3 auto-rigging stage")
    ap.add_argument("--no-tts", action="store_true", help="Skip Track 1 TTS spoken status confirmation")
    ap.add_argument("--scene-samples", type=int, default=24, help="Cycles AgX render samples for Track B room scenes")
    ap.add_argument("--scene-res", type=int, default=768, help="Cycles AgX render resolution (px) for Track B room scenes")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    receipt = run_multimodal_e2e(
        audio_path=args.audio,
        prompt=args.prompt,
        out_dir=args.out_dir,
        item_id=args.item_id,
        language=args.language,
        asr_provider=args.asr_provider,
        core3d_provider=args.core3d_provider,
        scene_provider=args.scene_provider,
        rig_provider=args.rig_provider,
        tts_provider=args.tts_provider,
        dry_run_3d=args.dry_run_3d,
        cached_glb=args.cached_glb,
        use_wepm=not args.no_wepm,
        skip_rig=args.no_rig,
        skip_tts=args.no_tts,
        scene_samples=args.scene_samples,
        scene_res=args.scene_res,
    )
    print(
        f"[Pocket3D v10 E2E] ok={receipt['ok']} | intent={receipt['intent']['intent']} | route={receipt['route']} | "
        f"providers={receipt['providers_used']} | elapsed={receipt['elapsed_seconds']}s | "
        f"receipt={Path(args.out_dir) / 'e2e_receipt.json'}"
    )
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
