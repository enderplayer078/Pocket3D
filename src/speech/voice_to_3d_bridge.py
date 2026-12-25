"""End-to-End Voice -> Pocket3D HybridRouter + WePM-4B-v9-WiSE25 Architect Bridge & Wave 2 HTTP helpers.

Provides:
  - ``classify_voice_intent(transcript)``: splits ``create_3d`` / ``recolor_edit`` / ``scene_room``
  - ``VoiceTo3DBridge``: ``.wav`` -> ``SpeechASRProvider`` -> ``HybridRouter`` + ``WePM-4B-v9-WiSE25-MLX``
    zero-glossary Architect JSON + optional offline TTS spoken status feedback
  - Wave 2 Live Studio FastAPI/HTTP-ready pure functions:
      ``transcribe_audio_bytes()``, ``synthesize_status_wav()``, ``list_speech_providers()``
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from contracts.speech import ASR_REGISTRY, TTS_REGISTRY, SpeechSynthesisResult, SpeechTranscriptionResult
from speech.audio_utils import ROOT, TMP_CACHE_DIR, detect_script_language, ensure_ssd_env, write_bytes_to_temp_audio
from speech.thai_3d_postprocessor import PostProcessResult, postprocess_3d_transcript

WEPM_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"
WEPM_WISE25_DIR = ROOT / "models" / "WePM-4B-v9-WiSE25-MLX"

_RECOLOR_INTENT_RE = re.compile(
    r"(เปลี่ยนสี|ทาสี|ทำสี|ลงสีใหม่|recolor|repaint|change\s+(?:the\s+)?color|paint\s+.+\s+(?:red|blue|green|black|white|gold))",
    flags=re.IGNORECASE,
)
_SCENE_ROOM_INTENT_RE = re.compile(
    r"(ห้องเรียน|ห้องทำงาน|ห้องนอน|ห้องนั่งเล่น|ห้องครัว|จัดห้อง|ฉากห้อง|แบบไอโซเมตริก|ไอโซเมตริก|"
    r"isometric\s+(?:room|study|classroom|bedroom|office|kitchen|living)|"
    r"\b(?:study|class|bed|living|dining)\s*room\b|interior\s+scene|room\s+scene)",
    flags=re.IGNORECASE,
)


def classify_voice_intent(transcript: str) -> dict[str, Any]:
    """Classify a transcribed bilingual 3D command into high-level Pocket3D studio intent."""
    text = (transcript or "").strip()
    if not text:
        return {"intent": "unknown", "reason": "Empty transcript"}
    if _RECOLOR_INTENT_RE.search(text):
        return {"intent": "recolor_edit", "reason": "Detected color modification verb/phrase"}
    if _SCENE_ROOM_INTENT_RE.search(text):
        return {"intent": "scene_room", "reason": "Detected multi-object isometric/interior room scene request"}
    return {"intent": "create_3d", "reason": "Single-object 3D asset generation request"}


def _run_wepm_architect_subproc(prompts: list[str], *, model_dir: Path = WEPM_WISE25_DIR) -> list[dict[str, Any]]:
    """Invoke WePM-4B-v9-WiSE25-MLX + HybridRouter inside `.venvs/wepm-mlx` in a single warm load."""
    ensure_ssd_env()
    script = r"""
import json, sys, time
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from e11_architect.prompts import build_task_a_prompt
from e11_architect.verifier import parse_json_object
from local_vlm.wepm_client import PocketVLM
from studio.hybrid_router import decide_hybrid_route

payload = json.loads(sys.stdin.read())
model_dir = Path(payload["model_dir"])
prompts = payload["prompts"]

results = []
with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
    load_s = vlm.load_seconds
    for prompt in prompts:
        t0 = time.monotonic()
        router_dec = decide_hybrid_route(vlm, prompt=prompt, requested_mode="auto")
        t_arch = time.monotonic()
        gen = vlm.generate(build_task_a_prompt(prompt), max_new_tokens=180, temperature=0.0)
        arch_s = round(time.monotonic() - t_arch, 3)
        parsed, clean_raw = parse_json_object(gen.get("text") or "")
        results.append({
            "prompt": prompt,
            "router": router_dec.to_dict(),
            "architect_raw": (gen.get("text") or "").strip(),
            "architect_json": parsed,
            "architect_json_valid": bool(
                parsed
                and parsed.get("route") in ("parametric_cad", "text_to_mesh")
                and parsed.get("asset_type") in ("character", "creature", "vehicle", "furniture", "prop")
                and parsed.get("rest_pose") in ("a_pose_front", "neutral_standing", "hero_3_4")
                and len(str(parsed.get("core_3d_desc") or "").split()) >= 8
            ),
            "architect_clean_raw_json": clean_raw,
            "architect_seconds": arch_s,
            "total_seconds": round(time.monotonic() - t0, 3),
            "wepm_load_seconds": load_s,
            "wepm_peak_metal_gib": vlm.peak_memory_gib(),
        })

print("__VOICE_BRIDGE_JSON__" + json.dumps(results, ensure_ascii=False))
"""
    env = dict(os.environ)
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["TMPDIR"] = str(TMP_CACHE_DIR)
    python_exe = str(WEPM_PYTHON) if WEPM_PYTHON.is_file() else sys.executable
    proc = subprocess.run(
        [python_exe, "-c", script],
        input=json.dumps({"model_dir": str(model_dir), "prompts": prompts}, ensure_ascii=False),
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    for ln in proc.stdout.splitlines():
        if ln.startswith("__VOICE_BRIDGE_JSON__"):
            return json.loads(ln[len("__VOICE_BRIDGE_JSON__") :])
    err = (proc.stderr or proc.stdout).strip()[-500:]
    raise RuntimeError(f"WePM-4B subprocess failed (exit {proc.returncode}): {err}")


def _run_router_and_architect_local(
    prompt: str,
    *,
    vlm: Any = None,
    use_wepm: bool = True,
    model_dir: Path = WEPM_WISE25_DIR,
) -> dict[str, Any]:
    """Run HybridRouter + optional WePM-4B-v9-WiSE25-MLX Architect JSON on a transcript."""
    src_str = str(ROOT / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    if not use_wepm:
        from studio.hybrid_router import decide_hybrid_route

        dec = decide_hybrid_route(None, prompt=prompt, requested_mode="auto")
        return {
            "prompt": prompt,
            "router": dec.to_dict(),
            "architect_raw": None,
            "architect_json": None,
            "architect_json_valid": None,
            "wepm_used": False,
        }

    if vlm is not None:
        from e11_architect.prompts import build_task_a_prompt
        from e11_architect.verifier import parse_json_object
        from studio.hybrid_router import decide_hybrid_route

        t0 = time.monotonic()
        dec = decide_hybrid_route(vlm, prompt=prompt, requested_mode="auto")
        t_arch = time.monotonic()
        gen = vlm.generate(build_task_a_prompt(prompt), max_new_tokens=180, temperature=0.0)
        arch_s = round(time.monotonic() - t_arch, 3)
        parsed, clean_raw = parse_json_object(gen.get("text") or "")
        return {
            "prompt": prompt,
            "router": dec.to_dict(),
            "architect_raw": (gen.get("text") or "").strip(),
            "architect_json": parsed,
            "architect_json_valid": bool(
                parsed
                and parsed.get("route") in ("parametric_cad", "text_to_mesh")
                and parsed.get("asset_type") in ("character", "creature", "vehicle", "furniture", "prop")
                and parsed.get("rest_pose") in ("a_pose_front", "neutral_standing", "hero_3_4")
                and len(str(parsed.get("core_3d_desc") or "").split()) >= 8
            ),
            "architect_clean_raw_json": clean_raw,
            "architect_seconds": arch_s,
            "total_seconds": round(time.monotonic() - t0, 3),
            "wepm_peak_metal_gib": vlm.peak_memory_gib(),
            "wepm_used": True,
        }

    out = _run_wepm_architect_subproc([prompt], model_dir=model_dir)[0]
    out["wepm_used"] = True
    return out


def format_status_feedback(transcript: str, intent: str, route: str, *, language: str = "th") -> str:
    """Create a concise spoken status summary in Thai or English for TTS feedback."""
    is_en = (language == "en") or (language == "auto" and detect_script_language(transcript) == "en")
    if is_en:
        route_label = {
            "parametric_cad": "Parametric CAD with live dimension sliders",
            "text_to_mesh": "Realistic 3D Mesh generation",
            "recolor_edit": "CIELAB semantic part recoloring",
            "scene_room": "Multi-object isometric room composer",
        }.get(route, route)
        return f"Pocket3D understood your request and routed it to {route_label}."
    route_label_th = {
        "parametric_cad": "สายพาราเมตริกแคดที่ปรับขนาดได้",
        "text_to_mesh": "สายสร้างเมชสามมิติเหมือนจริง",
        "recolor_edit": "สายเปลี่ยนสีเฉพาะชิ้นส่วน",
        "scene_room": "สายจัดฉากห้องสามมิติ",
    }.get(route, route)
    return f"พ็อกเก็ตสามดีรับคำสั่งแล้ว กำลังส่งต่อไปยัง{route_label_th}ครับ"


class VoiceTo3DBridge:
    """End-to-End Voice -> ASR -> Intent + HybridRouter + WePM-4B Architect JSON (+ Optional TTS)."""

    def __init__(
        self,
        *,
        asr_provider_id: str | None = None,
        tts_provider_id: str | None = None,
        model_dir: Path = WEPM_WISE25_DIR,
        enable_postprocess: bool = True,
    ) -> None:
        from speech import register_default_providers

        register_default_providers()
        self.asr_provider_id = asr_provider_id
        self.tts_provider_id = tts_provider_id
        self.model_dir = Path(model_dir)
        self.enable_postprocess = enable_postprocess

    def run_voice_to_blueprint(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        use_wepm: bool = True,
        vlm: Any = None,
        speak_feedback: bool = False,
        feedback_wav_path: str | Path | None = None,
        enable_postprocess: bool | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        asr = ASR_REGISTRY.get(self.asr_provider_id)
        asr_res: SpeechTranscriptionResult = asr.transcribe(audio_path, language=language)
        if asr_res.status != "ok":
            return {
                "status": "failed",
                "stage_failed": "asr",
                "error": asr_res.error,
                "asr": asr_res.to_dict(),
                "elapsed_seconds": round(time.monotonic() - t0, 3),
            }

        do_pp = self.enable_postprocess if enable_postprocess is None else bool(enable_postprocess)
        pp_res: PostProcessResult = (
            postprocess_3d_transcript(asr_res.text)
            if do_pp
            else PostProcessResult(raw_text=asr_res.text, corrected_text=asr_res.text, changed=False)
        )
        effective_text = pp_res.corrected_text

        intent_info = classify_voice_intent(effective_text)
        intent = intent_info["intent"]
        if intent == "create_3d":
            plan = _run_router_and_architect_local(
                effective_text,
                vlm=vlm,
                use_wepm=use_wepm,
                model_dir=self.model_dir,
            )
            final_route = plan["router"]["route"]
        else:
            plan = {
                "prompt": effective_text,
                "router": {
                    "route": intent,
                    "requested_mode": "auto",
                    "confidence": 0.95,
                    "reason_en": intent_info["reason"],
                },
                "architect_json": None,
                "architect_json_valid": None,
                "wepm_used": False,
            }
            final_route = intent

        tts_dict: dict[str, Any] | None = None
        if speak_feedback:
            fb_text = format_status_feedback(effective_text, intent, final_route, language=asr_res.language)
            tts = TTS_REGISTRY.get(self.tts_provider_id)
            out_wav = Path(feedback_wav_path) if feedback_wav_path else (TMP_CACHE_DIR / f"p3d_status_{int(time.time()*1000)}.wav")
            tts_res: SpeechSynthesisResult = tts.synthesize(fb_text, out_wav, language=asr_res.language)
            tts_dict = tts_res.to_dict()

        return {
            "status": "ok",
            "raw_transcript": asr_res.text,
            "transcript": effective_text,
            "postprocess": pp_res.to_dict(),
            "intent": intent_info,
            "route": final_route,
            "asr": asr_res.to_dict(),
            "planning": plan,
            "tts_feedback": tts_dict,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
        }


# ---------------------------------------------------------------------------
# Wave 2 Live Studio FastAPI / HTTP-ready helper functions
# ---------------------------------------------------------------------------


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    *,
    language: str = "auto",
    provider_id: str | None = None,
    include_intent: bool = True,
    enable_postprocess: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Transcribe raw uploaded audio bytes via the active/requested ``SpeechASRProvider``.

    Returns a JSON-serializable dict matching ``SpeechTranscriptionResult`` (plus optional ``intent``
    and ``postprocess``). Cleans up its temporary SSD file automatically.
    """
    from speech import register_default_providers

    register_default_providers()
    if not audio_bytes:
        out = SpeechTranscriptionResult(
            text="",
            language=language if language != "auto" else "th",
            provider_id=provider_id or "unknown",
            status="failed",
            error="Empty audio payload.",
        ).to_dict()
        out["ok"] = False
        return out

    tmp_path = write_bytes_to_temp_audio(audio_bytes, filename=filename)
    try:
        provider = ASR_REGISTRY.get(provider_id)
        res: SpeechTranscriptionResult = provider.transcribe(tmp_path, language=language, **kwargs)
        out = res.to_dict()
        out["ok"] = res.status == "ok"
        if res.status == "ok":
            raw_text = res.text
            if enable_postprocess:
                pp = postprocess_3d_transcript(raw_text)
                out["raw_text"] = raw_text
                out["text"] = pp.corrected_text
                out["postprocess"] = pp.to_dict()
            if include_intent:
                out["intent"] = classify_voice_intent(out["text"])
        return out
    except Exception as exc:  # noqa: BLE001
        out = SpeechTranscriptionResult(
            text="",
            language=language if language != "auto" else "th",
            provider_id=provider_id or "unknown",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        ).to_dict()
        out["ok"] = False
        return out
    finally:
        tmp_path.unlink(missing_ok=True)


def synthesize_status_wav(
    text: str,
    *,
    language: str = "th",
    voice: str | None = None,
    provider_id: str | None = None,
    output_path: str | Path | None = None,
    include_base64: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Synthesize spoken Pocket3D status audio via the active/requested ``SpeechTTSProvider``.

    Returns a JSON-serializable dict matching ``SpeechSynthesisResult`` plus optional ``audio_base64``
    for immediate HTTP/FastAPI delivery.
    """
    from speech import register_default_providers

    register_default_providers()
    cleanup_temp = False
    if output_path is not None:
        out_p = Path(output_path)
    else:
        TMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="p3d_tts_", suffix=".wav", dir=str(TMP_CACHE_DIR))
        os.close(fd)
        out_p = Path(tmp)
        cleanup_temp = True

    try:
        provider = TTS_REGISTRY.get(provider_id)
        res: SpeechSynthesisResult = provider.synthesize(text, out_p, language=language, voice=voice, **kwargs)
        out = res.to_dict()
        out["ok"] = res.status == "ok"
        if res.status == "ok" and include_base64 and out_p.is_file():
            out["audio_base64"] = base64.b64encode(out_p.read_bytes()).decode("ascii")
        if cleanup_temp:
            out_p.unlink(missing_ok=True)
            out["audio_path"] = None
        return out
    except Exception as exc:  # noqa: BLE001
        if cleanup_temp:
            out_p.unlink(missing_ok=True)
        out = SpeechSynthesisResult(
            audio_path=None,
            text=text,
            language=language,
            voice=voice or "default",
            provider_id=provider_id or "unknown",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        ).to_dict()
        out["ok"] = False
        return out


def list_speech_providers(*, check_availability: bool = True) -> dict[str, Any]:
    """Return JSON-safe discovery metadata for all registered ASR & TTS providers (Wave 2 UI/API)."""
    from speech import register_default_providers

    register_default_providers()
    asr_list = ASR_REGISTRY.describe()
    tts_list = TTS_REGISTRY.describe()
    if check_availability:
        avail_asr = set(ASR_REGISTRY.available())
        avail_tts = set(TTS_REGISTRY.available())
        for item in asr_list:
            item["available"] = item["provider_id"] in avail_asr
        for item in tts_list:
            item["available"] = item["provider_id"] in avail_tts

    return {
        "asr_env_var": ASR_REGISTRY.env_var,
        "tts_env_var": TTS_REGISTRY.env_var,
        "active_asr_env": os.environ.get(ASR_REGISTRY.env_var) or None,
        "active_tts_env": os.environ.get(TTS_REGISTRY.env_var) or None,
        "asr_providers": asr_list,
        "tts_providers": tts_list,
        "teammate_swap_guide": {
            "asr_webhook": "export POCKET3D_ASR_PROVIDER=http_webhook POCKET3D_ASR_WEBHOOK_URL=http://127.0.0.1:8001/transcribe",
            "asr_python_plugin": "export POCKET3D_ASR_PROVIDER=teammate_plugin POCKET3D_ASR_PLUGIN_SPEC=my_pkg.asr:CustomWhisperLoRA",
            "asr_cli_plugin": "export POCKET3D_ASR_PROVIDER=teammate_plugin POCKET3D_ASR_PLUGIN_CMD='/path/to/python infer.py {audio_path}'",
            "tts_webhook": "export POCKET3D_TTS_PROVIDER=http_webhook_tts POCKET3D_TTS_WEBHOOK_URL=http://127.0.0.1:8002/synthesize",
            "tts_python_plugin": "export POCKET3D_TTS_PROVIDER=teammate_plugin_tts POCKET3D_TTS_PLUGIN_SPEC=my_pkg.tts:CustomThaiTTS",
        },
    }
