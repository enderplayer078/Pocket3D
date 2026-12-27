#!/usr/bin/env python3
"""Local HTTP Server + Phase 8 Live Parametric 3D Studio API for Pocket3D (100% offline)."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import socketserver
import sys
from pathlib import Path
from urllib.parse import urlparse

WEB_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_DIR.parent
os.environ.setdefault("HF_HOME", str(ROOT_DIR / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT_DIR / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT_DIR / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT_DIR / "cache" / "tmp"))
os.environ.setdefault("U2NET_HOME", str(ROOT_DIR / "cache" / "u2net"))
os.environ.setdefault("HY3DGEN_MODELS", str(ROOT_DIR / "models"))
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from studio.live_backend import LiveStudioBackend  # noqa: E402


class Pocket3DHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".wav": "audio/wav",
    }

    def __init__(self, *args, backend: LiveStudioBackend, **kwargs) -> None:
        self.backend = backend
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 20 * 1024 * 1024:
            raise ValueError("Payload too large (max 20 MB)")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            self._send_json(self.backend.get_status())
            return
        if path == "/api/providers":
            self._send_json(self.backend.get_providers())
            return
        if path == "/api/speech/providers":
            self._send_json(self.backend.get_speech_providers())
            return
        if path == "/api/rig/providers":
            self._send_json(self.backend.get_rig_providers())
            return
        if path == "/api/presets":
            self._send_json(self.backend.get_presets())
            return
        if path == "/api/history":
            self._send_json(self.backend.list_history())
            return
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            self._send_json(self.backend.get_job(job_id))
            return

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        # Support raw binary audio uploads directly on /api/voice-to-3d and /api/voice-dialogue
        ctype = (self.headers.get("Content-Type") or "").lower()
        if path in ("/api/voice-to-3d", "/api/voice-dialogue") and (ctype.startswith("audio/") or ctype == "application/octet-stream"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 20 * 1024 * 1024:
                    raise ValueError("Audio payload must be 1 byte to 20 MB")
                raw_audio = self.rfile.read(length)
                fname = self.headers.get("X-Audio-Filename") or "recording.webm"
                lang = self.headers.get("X-Audio-Language") or "auto"
                prov = self.headers.get("X-ASR-Provider") or None
                if path == "/api/voice-dialogue":
                    sid = self.headers.get("X-Session-Id") or None
                    active_glb = self.headers.get("X-Active-Glb-Url") or None
                    res = self.backend.voice_dialogue_turn(
                        session_id=sid,
                        audio_bytes=raw_audio,
                        filename=fname,
                        language=lang if lang != "auto" else "th",
                        asr_provider=prov,
                        active_glb_url=active_glb,
                    )
                else:
                    res = self.backend.voice_to_3d(audio_bytes=raw_audio, filename=fname, language=lang, provider_id=prov)
                self._send_json(res, status=200 if res.get("ok") else 400)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, status=400)
            return

        try:
            if path == "/api/parse-params":
                self._send_json(self.backend.parse_params(body.get("code", "")))
                return
            if path == "/api/rebuild":
                res = self.backend.rebuild(
                    body.get("code", ""),
                    overrides=body.get("overrides"),
                    voxel_res=int(body.get("voxel_res", 128)),
                )
                self._send_json(res, status=200 if res.get("ok") else 422)
                return
            if path == "/api/rag-search":
                res = self.backend.rag_search(
                    body.get("query", ""),
                    top_k=int(body.get("top_k", 8)),
                    mode=str(body.get("mode", "fast")),
                )
                self._send_json(res)
                return
            if path == "/api/mesh-palette":
                res = self.backend.get_mesh_palette(str(body.get("glb_url", "")))
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/mesh-voxelize":
                res = self.backend.voxelize_mesh(
                    str(body.get("glb_url", "")),
                    res=int(body.get("res", 96)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/mesh-recolor":
                res = self.backend.recolor_mesh(
                    str(body.get("glb_url", "")),
                    instruction=str(body.get("instruction", "")),
                    edits=body.get("edits"),
                    ref_image_url=body.get("ref_image_url"),
                    voxel_res=int(body.get("voxel_res", 96)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/mesh-rig-export":
                res = self.backend.export_rig_ready(
                    str(body.get("glb_url", "")),
                    asset_type=str(body.get("asset_type", "prop")),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/voice-to-3d":
                res = self.backend.voice_to_3d(
                    audio_b64=body.get("audio_b64"),
                    audio_path=body.get("audio_path"),
                    filename=str(body.get("filename", "recording.webm")),
                    language=str(body.get("language", "auto")),
                    provider_id=body.get("provider_id"),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/tts-reply":
                res = self.backend.tts_reply(
                    text=str(body.get("text", "")),
                    language=str(body.get("language", "th")),
                    voice=body.get("voice"),
                    provider_id=body.get("provider_id"),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/auto-rig":
                res = self.backend.auto_rig_mesh(
                    str(body.get("glb_url", "")),
                    skeleton_type=str(body.get("skeleton_type", "auto")),
                    provider_id=body.get("provider_id"),
                    animations=body.get("animations"),
                    archetype=str(body.get("archetype", "auto")),
                    export_fbx=bool(body.get("export_fbx", True)),
                    ground_feet=bool(body.get("ground_feet", True)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/retopologize":
                res = self.backend.retopologize_mesh(
                    str(body.get("glb_url", "")),
                    target_faces=int(body.get("target_faces", 6000)),
                    tex_size=int(body.get("tex_size", 2048)),
                    mr_tex_size=int(body.get("mr_tex_size", 1024)),
                    bake_samples=int(body.get("bake_samples", 8)),
                    naive_only=bool(body.get("naive_only", False)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/explode-view":
                res = self.backend.explode_view_mesh(
                    str(body.get("glb_url", "")),
                    archetype=str(body.get("archetype", "auto")),
                    explode_scale=float(body.get("explode_scale", 1.0)),
                    fps=float(body.get("fps", 30.0)),
                    frames=int(body.get("frames", 90)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/hero-room-fusion":
                res = self.backend.hero_room_fusion(
                    str(body.get("glb_url", "")),
                    room_prompt=str(body.get("room_prompt", "")),
                    theme=str(body.get("theme", "auto")),
                    target_zone=str(body.get("target_zone", "floor_bay")),
                    scale_m=float(body.get("scale_m", 1.2)),
                    pose_clip=body.get("pose_clip"),
                    samples=int(body.get("samples", 24)),
                    res=int(body.get("res", 768)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/voice-dialogue":
                res = self.backend.voice_dialogue_turn(
                    session_id=body.get("session_id"),
                    audio_b64=body.get("audio_b64"),
                    audio_path=body.get("audio_path"),
                    text_prompt=body.get("text_prompt") or body.get("text"),
                    filename=str(body.get("filename", "recording.webm")),
                    language=str(body.get("language", "th")),
                    asr_provider=body.get("asr_provider"),
                    tts_provider=body.get("tts_provider"),
                    active_glb_url=body.get("active_glb_url"),
                    rig_archetype=str(body.get("rig_archetype", "auto")),
                    dry_run_3d=bool(body.get("dry_run_3d", True)),
                    speak_feedback=bool(body.get("speak_feedback", True)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/generate":
                res = self.backend.start_generate_job(
                    prompt=str(body.get("prompt", "")),
                    image_b64=body.get("image_b64"),
                    model_id=body.get("model_id"),
                    max_iters=int(body.get("max_iters", 3)),
                    route_mode=str(body.get("route_mode", "auto")),
                    mesh_engine=str(body.get("mesh_engine", "aligned_uv_auto")),
                    voxel_res=int(body.get("voxel_res", 128)),
                    delight_mode=str(body.get("delight_mode", "off")),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/generate-room":
                res = self.backend.start_room_job(
                    prompt=str(body.get("prompt", "")),
                    model_id=body.get("model_id"),
                    room_engine=str(body.get("room_engine", "open_785k")),
                    theme=str(body.get("theme", "auto")),
                    layout_strategy=str(body.get("layout_strategy", "hybrid")),
                    use_orient_canonical=bool(body.get("use_orient_canonical", True)),
                    max_iters=int(body.get("max_iters", 2)),
                    samples=int(body.get("samples", 24)),
                    res=int(body.get("res", 768)),
                    with_critic=bool(body.get("with_critic", False)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/history/delete":
                res = self.backend.delete_history(str(body.get("job_id", "")))
                self._send_json(res, status=200 if res.get("ok") else 404)
                return
            if path == "/api/vlm-critique":
                res, status = self.backend.vlm_critique(
                    image_rel_path=str(body.get("image_rel_path", "")),
                    prompt=str(body.get("prompt", "")),
                    mode=str(body.get("mode", "nim")),
                )
                self._send_json(res, status=status)
                return

            self._send_json({"ok": False, "error": f"Unknown API endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Pocket3D Interactive Showcase + Phase 8 Live Studio API")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    args = ap.parse_args()

    backend = LiveStudioBackend()
    handler = functools.partial(Pocket3DHandler, directory=str(WEB_DIR), backend=backend)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(
            f"Pocket3D Live Parametric 3D Studio running at http://{args.host}:{args.port}/ (serving {WEB_DIR})",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped Pocket3D Live Studio server.")


if __name__ == "__main__":
    main()
