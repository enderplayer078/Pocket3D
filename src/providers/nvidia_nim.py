"""Zero-external-dependency NVIDIA NIM (OpenAI-compatible) client & provider adapters for Pocket3D v12.

Security & Offline Safety:
  - Reads ``NVIDIA_API_KEY`` from process environment first, then from gitignored
    ``/Volumes/A/AI Workshop II/.env`` (mode 600).
  - NEVER prints, logs, serializes, or includes the API key in error messages or outputs.
  - ``is_available()`` returns ``False`` cleanly offline without raising.
  - Pure Python stdlib (``urllib.request``, ``json``, ``base64``, ``time``, ``re``, ``pathlib``);
    uses PIL only lazily inside image-resizing helpers with a raw PNG fallback if unavailable.
  - Relative/sibling imports ONLY (zero ``from src.`` imports) so ``/tmp python -I`` stays clean
    across ``.venvs/mesh3d`` (py3.11), ``.venvs/sand3d-bpy`` (py3.13), and ``.venvs/speech-mlx``.

Verified Live Models (NVIDIA Build Free Tier ~40 RPM, enforced >=1.6s spacing):
  - ``nvidia/nemotron-3.5-super-vl-120b-a12b`` (120B/12B active Multimodal VLM)
  - ``nvidia/nemotron-3.5-lightning-30b-a3b`` (30B/3B active Fast Reasoning/JSON MoE)
  - ``nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`` (30B/3B active Omni-Modal)
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
DEFAULT_ENV_PATH = ROOT / ".env"

NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_VL_JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_ARCHITECT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_OMNI_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"

_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def load_nvidia_api_key(env_path: Path | str | None = None) -> str | None:
    """Return ``NVIDIA_API_KEY`` from env or gitignored ``.env``; never raises or logs secrets."""
    val = os.environ.get("NVIDIA_API_KEY", "").strip()
    if val:
        return val
    p = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not p.is_file():
        return None
    try:
        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "NVIDIA_API_KEY":
                cleaned = v.strip().strip('"').strip("'").strip()
                return cleaned or None
    except Exception:
        return None
    return None


def is_available(env_path: Path | str | None = None) -> bool:
    """Return True strictly when a non-empty NVIDIA_API_KEY is configured."""
    key = load_nvidia_api_key(env_path=env_path)
    return bool(key and len(key) >= 8)


def extract_json(text: str | None) -> Any:
    """Safely extract the first JSON object/array from an LLM response.

    Strips ``<think>...</think>`` reasoning blocks and markdown code fences before parsing.
    Raises ``ValueError`` if no valid JSON payload can be decoded.
    """
    if not text or not isinstance(text, str):
        raise ValueError("Empty text payload")

    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    # Handle unclosed <think> tag if model hit max_tokens inside reasoning
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().rfind("<think>")
        after = cleaned[idx + 7 :]
        brace = after.find("{")
        if brace != -1:
            cleaned = after[brace:]

    # 1. Direct parse
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2. Markdown code fences (try last fence first, then earlier ones)
    fences = _FENCE_JSON_RE.findall(cleaned)
    for block in reversed(fences):
        try:
            return json.loads(block.strip())
        except Exception:
            continue

    # 3. Balanced top-level JSON object/array scan via JSONDecoder.raw_decode
    dec = json.JSONDecoder()
    for opener in ("{", "["):
        pos = 0
        while True:
            idx = cleaned.find(opener, pos)
            if idx == -1:
                break
            try:
                obj, _ = dec.raw_decode(cleaned, idx)
                return obj
            except Exception:
                pos = idx + 1

    raise ValueError(f"Could not extract valid JSON from response ({len(cleaned)} chars)")


def encode_image_data_uri(
    image_path: str | Path,
    *,
    max_side: int = 768,
    jpeg_quality: int = 88,
) -> str:
    """Encode an image as a compact ``data:image/jpeg;base64,...`` URI (raw PNG fallback if PIL absent)."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    try:
        from PIL import Image

        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                sc = float(max_side) / float(max(w, h))
                rgb = rgb.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        raw = p.read_bytes()
        ext = p.suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class NvidiaNIMClient:
    """OpenAI-compatible NVIDIA NIM client with mandatory rate pacing and safe retries."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        env_path: Path | str | None = None,
        base_url: str = NVIDIA_NIM_BASE_URL,
        min_interval_sec: float = 1.65,
        max_retries: int = 4,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_nvidia_api_key(env_path=env_path)
        self.base_url = base_url
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(1, int(max_retries))
        self._last_call_ts: float = 0.0
        self.call_count: int = 0

    def is_available(self) -> bool:
        return bool(self._api_key and len(self._api_key) >= 8)

    def _pace(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call_ts
        if self._last_call_ts > 0.0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_ts = time.monotonic()

    def chat_completions(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        timeout: float = 60.0,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``/v1/chat/completions`` with >=1.6s pacing, retry/backoff, and latency tracking.

        Returns a dict containing:
          ``ok``, ``model``, ``content``, ``reasoning_content``, ``latency_ms``, ``usage``,
          ``http_status``, ``attempts``, ``raw`` (or ``error`` on failure; never leaks API keys).
        """
        if not self.is_available():
            return {
                "ok": False,
                "model": model,
                "content": "",
                "reasoning_content": "",
                "latency_ms": 0.0,
                "usage": {},
                "http_status": 0,
                "attempts": 0,
                "error": "NVIDIA_API_KEY is not configured.",
            }

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Pocket3D-v12-NIM/1.0",
        }

        last_err = ""
        last_status = 0
        for attempt in range(1, self.max_retries + 1):
            self._pace()
            t0 = time.monotonic()
            req = urllib.request.Request(self.base_url, data=body_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                    raw_txt = resp.read().decode("utf-8", errors="replace")
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    self.call_count += 1
                    data = json.loads(raw_txt)
                    choices = data.get("choices") or []
                    msg = (choices[0].get("message") or {}) if choices else {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    return {
                        "ok": True,
                        "model": data.get("model") or model,
                        "content": content,
                        "reasoning_content": reasoning,
                        "latency_ms": latency_ms,
                        "usage": data.get("usage") or {},
                        "http_status": int(getattr(resp, "status", 200)),
                        "attempts": attempt,
                        "finish_reason": choices[0].get("finish_reason") if choices else None,
                    }
            except urllib.error.HTTPError as exc:
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                last_status = int(exc.code)
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    err_body = str(exc.reason)
                last_err = f"HTTP {last_status}: {err_body}"
                if last_status in _RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    retry_after = 0.0
                    try:
                        ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
                        if ra_hdr:
                            retry_after = float(ra_hdr)
                    except Exception:
                        retry_after = 0.0
                    sleep_s = max(retry_after, min(20.0, 2.0 * (2 ** (attempt - 1))))
                    time.sleep(sleep_s)
                    continue
                return {
                    "ok": False,
                    "model": model,
                    "content": "",
                    "reasoning_content": "",
                    "latency_ms": latency_ms,
                    "usage": {},
                    "http_status": last_status,
                    "attempts": attempt,
                    "error": last_err,
                }
            except Exception as exc:
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(12.0, 2.0 * attempt))
                    continue
                return {
                    "ok": False,
                    "model": model,
                    "content": "",
                    "reasoning_content": "",
                    "latency_ms": latency_ms,
                    "usage": {},
                    "http_status": last_status,
                    "attempts": attempt,
                    "error": last_err,
                }

        return {
            "ok": False,
            "model": model,
            "content": "",
            "reasoning_content": "",
            "latency_ms": 0.0,
            "usage": {},
            "http_status": last_status,
            "attempts": self.max_retries,
            "error": last_err or "Unknown request failure",
        }


class NvidiaNemotronVLJudge:
    """120B Multimodal VLM Blind Judge wrapping ``nvidia/nemotron-3.5-super-vl-120b-a12b``."""

    def __init__(
        self,
        client: NvidiaNIMClient | None = None,
        *,
        model: str = DEFAULT_VL_JUDGE_MODEL,
        max_side: int = 768,
        jpeg_quality: int = 88,
    ) -> None:
        self.client = client or NvidiaNIMClient()
        self.model = model
        self.max_side = int(max_side)
        self.jpeg_quality = int(jpeg_quality)

    def is_available(self) -> bool:
        return self.client.is_available()

    def score_single_render(
        self,
        image_path: str | Path,
        *,
        object_description: str,
        temperature: float = 0.05,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Score a single 3D render blindly on the 5-axis Pocket3D rubric (1.0–10.0)."""
        uri = encode_image_data_uri(image_path, max_side=self.max_side, jpeg_quality=self.jpeg_quality)
        sys_prompt = (
            "You are a strict, independent 3D computer-graphics QA judge evaluating a studio render of a 3D asset or 3D room scene. "
            "Be scientifically honest, critical of flaws (floating fragments, black shadows baked into textures, melted geometry, "
            "wrong roughness/metallicity, seam cracks, unnatural proportions), and calibrated across the full 1.0-10.0 scale "
            "(5.0=passable draft, 7.0=good game/indie asset, 8.5=strong studio quality, 9.5+=near-production hero). "
            "Respond with ONLY a single valid JSON object matching the exact keys requested."
        )
        user_text = (
            f"Target 3D object/scene description: {object_description}\n\n"
            "Evaluate the rendered 3D image strictly on these 5 numerical axes (float from 1.0 to 10.0, 1 decimal place):\n"
            "- geometry_silhouette: 3D shape accuracy, clean topology/silhouette, structural completeness\n"
            "- material_pbr_realism: physically plausible diffuse/specular/metallic/roughness response & surface detail\n"
            "- artifact_cleanliness: absence of floaters, cracks, holes, seams, harsh baked shadows, or distortion\n"
            "- prompt_object_fidelity: faithfulness to the target object/scene description\n"
            "- overall_quality: holistic visual quality score\n\n"
            'Return ONLY JSON: {"geometry_silhouette": float, "material_pbr_realism": float, '
            '"artifact_cleanliness": float, "prompt_object_fidelity": float, "overall_quality": float, '
            '"critique": "1-2 concise sentences highlighting strengths and specific visual flaws", '
            '"failure_flags": ["short_snake_case_flag_if_any"]}'
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            },
        ]
        resp = self.client.chat_completions(
            self.model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=90.0,
        )
        parsed = None
        parse_err = None
        if resp["ok"]:
            raw_text = resp["content"] or resp.get("reasoning_content", "")
            try:
                parsed = extract_json(raw_text)
            except Exception as exc:
                parse_err = str(exc)
        return {
            "ok": bool(resp["ok"] and isinstance(parsed, dict)),
            "model": resp.get("model", self.model),
            "latency_ms": resp.get("latency_ms", 0.0),
            "usage": resp.get("usage", {}),
            "parsed": parsed,
            "error": resp.get("error") or parse_err,
            "raw_content_len": len(resp.get("content") or ""),
        }

    def compare_ab_pair(
        self,
        image_a_path: str | Path,
        image_b_path: str | Path,
        *,
        object_description: str,
        evaluation_focus: str = "overall 3D geometry, PBR material realism, and visual cleanliness",
        temperature: float = 0.05,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Blindly compare two 3D renders (Option A vs Option B) and return structured winner + scores."""
        uri_a = encode_image_data_uri(image_a_path, max_side=self.max_side, jpeg_quality=self.jpeg_quality)
        uri_b = encode_image_data_uri(image_b_path, max_side=self.max_side, jpeg_quality=self.jpeg_quality)
        sys_prompt = (
            "You are a strict, impartial 3D graphics QA judge conducting a blind A/B preference evaluation. "
            "You do not know which pipeline produced Option A or Option B. Compare them strictly on visual evidence. "
            "Respond with ONLY a single valid JSON object."
        )
        user_text = (
            f"Target 3D object/scene: {object_description}\n"
            f"Comparison focus: {evaluation_focus}\n\n"
            "Image 1 is Option A. Image 2 is Option B.\n"
            "Score both Option A and Option B (1.0-10.0) and choose winner ('A', 'B', or 'tie' only if virtually indistinguishable).\n"
            'Return ONLY JSON: {"winner": "A"|"B"|"tie", "score_a": float, "score_b": float, '
            '"margin": float, "reason": "concise visual justification comparing A vs B"}'
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": uri_a}},
                    {"type": "image_url", "image_url": {"url": uri_b}},
                ],
            },
        ]
        resp = self.client.chat_completions(
            self.model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=90.0,
        )
        parsed = None
        parse_err = None
        if resp["ok"]:
            raw_text = resp["content"] or resp.get("reasoning_content", "")
            try:
                parsed = extract_json(raw_text)
            except Exception as exc:
                parse_err = str(exc)
        return {
            "ok": bool(resp["ok"] and isinstance(parsed, dict)),
            "model": resp.get("model", self.model),
            "latency_ms": resp.get("latency_ms", 0.0),
            "usage": resp.get("usage", {}),
            "parsed": parsed,
            "error": resp.get("error") or parse_err,
        }


class NvidiaNemotronArchitect:
    """Wrapper for E11-compatible Thai/EN 3D routing, CAD spec, and recolor JSON via Nemotron 30B/120B."""

    def __init__(
        self,
        client: NvidiaNIMClient | None = None,
        *,
        model: str = DEFAULT_ARCHITECT_MODEL,
    ) -> None:
        self.client = client or NvidiaNIMClient()
        self.model = model

    def is_available(self) -> bool:
        return self.client.is_available()

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        resp = self.client.chat_completions(
            self.model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        parsed = None
        parse_err = None
        if resp["ok"]:
            raw_text = resp["content"] or resp.get("reasoning_content", "")
            try:
                parsed = extract_json(raw_text)
            except Exception as exc:
                parse_err = str(exc)
        return {
            "ok": bool(resp["ok"] and parsed is not None),
            "model": resp.get("model", self.model),
            "latency_ms": resp.get("latency_ms", 0.0),
            "usage": resp.get("usage", {}),
            "parsed": parsed,
            "content": resp.get("content", ""),
            "error": resp.get("error") or parse_err,
        }


class NvidiaOmniSpeechProvider:
    """Plug-and-play ``SpeechASRProvider`` adapter for ``nvidia/nemotron-3-nano-omni-30b-a3b-reasoning``."""

    provider_id: str = "nvidia_omni_30b"

    def __init__(
        self,
        client: NvidiaNIMClient | None = None,
        *,
        model: str = DEFAULT_OMNI_MODEL,
    ) -> None:
        self.client = client or NvidiaNIMClient()
        self.model = model

    def is_available(self) -> bool:
        return self.client.is_available()

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        **kwargs: Any,
    ) -> Any:
        try:
            from ..contracts.speech import SpeechTranscriptionResult
        except ImportError:
            from contracts.speech import SpeechTranscriptionResult

        p = Path(audio_path)
        if not p.is_file():
            return SpeechTranscriptionResult(
                text="",
                language=language if language != "auto" else "th",
                provider_id=self.provider_id,
                audio_path=str(p),
                status="failed",
                error=f"Audio file not found: {p}",
            )
        if not self.is_available():
            return SpeechTranscriptionResult(
                text="",
                language=language if language != "auto" else "th",
                provider_id=self.provider_id,
                audio_path=str(p),
                status="failed",
                error="NVIDIA_API_KEY is not configured.",
            )

        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        fmt = p.suffix.lower().lstrip(".") or "wav"
        prompt = kwargs.get(
            "prompt",
            "Transcribe this spoken audio verbatim in its original language (Thai/English). Return ONLY the transcript text.",
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}},
                ],
            }
        ]
        resp = self.client.chat_completions(
            self.model,
            messages,
            temperature=0.0,
            max_tokens=int(kwargs.get("max_tokens", 512)),
            timeout=float(kwargs.get("timeout", 60.0)),
        )
        if not resp["ok"]:
            return SpeechTranscriptionResult(
                text="",
                language=language if language != "auto" else "th",
                provider_id=self.provider_id,
                latency_ms=float(resp.get("latency_ms", 0.0)),
                audio_path=str(p),
                status="failed",
                error=str(resp.get("error") or "NIM omni request failed"),
                extra={"http_status": resp.get("http_status", 0), "model": self.model},
            )
        txt = _THINK_BLOCK_RE.sub("", resp.get("content") or "").strip()
        return SpeechTranscriptionResult(
            text=txt,
            language=language if language != "auto" else "th",
            provider_id=self.provider_id,
            latency_ms=float(resp.get("latency_ms", 0.0)),
            audio_path=str(p),
            status="ok" if txt else "failed",
            error=None if txt else "Empty transcript returned by NIM omni model",
            extra={"model": resp.get("model", self.model), "usage": resp.get("usage", {})},
        )


def register_nvidia_providers() -> list[str]:
    """Lazily register NVIDIA NIM speech provider on ``ASR_REGISTRY`` (non-default priority)."""
    try:
        from ..contracts.speech import ASR_REGISTRY
    except ImportError:
        from contracts.speech import ASR_REGISTRY

    registered: list[str] = []
    pid = NvidiaOmniSpeechProvider.provider_id
    if pid not in ASR_REGISTRY:
        ASR_REGISTRY.register(
            pid,
            NvidiaOmniSpeechProvider,
            default=False,
            priority=2,
            description="E31 NVIDIA NIM: nemotron-3-nano-omni-30b-a3b-reasoning cloud audio probe provider",
        )
    registered.append(pid)
    return registered
