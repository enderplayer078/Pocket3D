"""Reproducible E21 Benchmark Harness — Offline Bilingual Thai/EN/Isan Speech-to-3D & TTS.

Usage (always wrap heavy GPU/MPS/MLX runs with `/Volumes/A/AI Workshop II/scripts/with_gpu_lock.sh`):
    PYTHONPATH=src POCKET3D_LOCK_OWNER=speech-track \
      "/Volumes/A/AI Workshop II/scripts/with_gpu_lock.sh" \
      "/Volumes/A/AI Workshop II/.venvs/speech-mlx/bin/python" -m speech.benchmark_e21 --all
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import socketserver
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from speech.audio_utils import SPEECH_MODELS_DIR, ensure_ssd_env, process_peak_rss_gib

RESULTS_DIR = ROOT / "results" / "e21_speech"
MANIFEST_PATH = RESULTS_DIR / "bench_manifest.json"
METRICS_OUT = RESULTS_DIR / "e21_metrics.json"
TTS_OUT_DIR = RESULTS_DIR / "tts_samples"

_PUNCT_RE = re.compile(r"[^\w\u0e00-\u0e7f\s]", flags=re.UNICODE)


def normalize_for_cer(text: str, *, strip_spaces: bool = True) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _PUNCT_RE.sub("", s)
    s = re.sub(r"\s+", "" if strip_spaces else " ", s).strip()
    return s


def tokenize_for_wer(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _PUNCT_RE.sub(" ", s)
    has_thai = any("\u0e00" <= ch <= "\u0e7f" for ch in s)
    if has_thai:
        try:
            from pythainlp.tokenize import word_tokenize  # type: ignore

            toks = [t.strip() for t in word_tokenize(s, engine="newmm", keep_whitespace=False) if t.strip()]
            return toks
        except ImportError:
            pass
    return [t for t in s.split() if t]


def compute_cer_wer(ref: str, hyp: str) -> dict[str, float]:
    import jiwer

    r_ns = normalize_for_cer(ref, strip_spaces=True)
    h_ns = normalize_for_cer(hyp, strip_spaces=True)
    cer_ns = float(jiwer.cer(r_ns, h_ns)) if r_ns else (0.0 if not h_ns else 1.0)

    r_sp = normalize_for_cer(ref, strip_spaces=False)
    h_sp = normalize_for_cer(hyp, strip_spaces=False)
    cer_sp = float(jiwer.cer(r_sp, h_sp)) if r_sp else (0.0 if not h_sp else 1.0)

    r_tok = " ".join(tokenize_for_wer(ref))
    h_tok = " ".join(tokenize_for_wer(hyp))
    wer = float(jiwer.wer(r_tok, h_tok)) if r_tok else (0.0 if not h_tok else 1.0)
    return {
        "cer_nospace": round(cer_ns, 4),
        "cer_with_space": round(cer_sp, 4),
        "wer": round(wer, 4),
    }


def _keyword_matches(hyp: str, keywords: list[str]) -> tuple[int, int, int]:
    """Return (strict_hits, num_aware_hits, total_keywords)."""
    h_norm = normalize_for_cer(hyp, strip_spaces=True)
    h_sp = normalize_for_cer(hyp, strip_spaces=False)
    strict_hits = 0
    aware_hits = 0
    num_to_th = None
    try:
        from pythainlp.util import num_to_thaiword  # type: ignore

        num_to_th = num_to_thaiword
    except ImportError:
        pass

    for kw in keywords:
        k_ns = normalize_for_cer(kw, strip_spaces=True)
        hit = (k_ns in h_norm) or (kw.lower() in h_sp)
        if hit:
            strict_hits += 1
            aware_hits += 1
        elif kw.isdigit() and num_to_th is not None:
            th_word = normalize_for_cer(num_to_th(int(kw)), strip_spaces=True)
            if th_word and th_word in h_norm:
                aware_hits += 1
    return strict_hits, aware_hits, len(keywords)


def benchmark_single_asr_inprocess(provider_id: str, *, num_beams: int | None = None, lang_mode: str = "auto") -> dict[str, Any]:
    """Run one ASR provider across all 20 benchmark clips inside the current clean process."""
    ensure_ssd_env()
    from speech import ASR_REGISTRY, register_default_providers

    register_default_providers()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    utts = manifest["utterances"]

    provider = ASR_REGISTRY.get(provider_id, require_available=False)
    if not provider.is_available():
        return {"provider_id": provider_id, "available": False, "error": "Provider not available on disk/env"}

    extra_kw: dict[str, Any] = {}
    if num_beams is not None:
        extra_kw["num_beams"] = num_beams

    # Cold load + 1 warmup clip (u01) so per-clip latency reflects warm steady-state
    first_wav = ROOT / utts[0]["audio_file"]
    t_cold = time.monotonic()
    warm_res = provider.transcribe(first_wav, language=lang_mode, **extra_kw)
    cold_first_s = round(time.monotonic() - t_cold, 3)

    per_item: list[dict[str, Any]] = []
    by_lang: dict[str, list[dict[str, Any]]] = {}
    total_audio_s = 0.0
    total_infer_s = 0.0
    strict_kw_hits = 0
    aware_kw_hits = 0
    total_kws = 0
    peak_metal = 0.0

    for item in utts:
        wav_path = ROOT / item["audio_file"]
        # Use explicit language only if requested; default "auto" tests real bilingual detection
        req_lang = lang_mode if lang_mode != "per_clip" else ("en" if item["lang"] == "en" else "th")
        res = provider.transcribe(wav_path, language=req_lang, **extra_kw)
        hyp = res.text if res.status == "ok" else ""
        scores = compute_cer_wer(item["text"], hyp)
        s_hits, a_hits, n_kw = _keyword_matches(hyp, item["domain_keywords"])
        strict_kw_hits += s_hits
        aware_kw_hits += a_hits
        total_kws += n_kw

        dur_s = float(item["duration_s"])
        inf_s = round(res.latency_ms / 1000.0, 4)
        total_audio_s += dur_s
        total_infer_s += inf_s
        pm = float(res.extra.get("peak_metal_gib") or 0.0)
        if pm > peak_metal:
            peak_metal = pm

        row = {
            "id": item["id"],
            "lang": item["lang"],
            "ref": item["text"],
            "hyp": hyp,
            "status": res.status,
            "error": res.error,
            "detected_lang": res.language,
            "duration_s": dur_s,
            "latency_s": inf_s,
            "rtf": round(inf_s / max(dur_s, 1e-6), 4),
            "cer_nospace": scores["cer_nospace"],
            "cer_with_space": scores["cer_with_space"],
            "wer": scores["wer"],
            "kw_strict": f"{s_hits}/{n_kw}",
            "kw_num_aware": f"{a_hits}/{n_kw}",
        }
        per_item.append(row)
        by_lang.setdefault(item["lang"], []).append(row)

    # Measure PyTorch MPS peak if applicable
    mps_alloc_gib = 0.0
    try:
        import torch

        if torch.backends.mps.is_available():
            mps_alloc_gib = round(torch.mps.driver_allocated_memory() / float(1024**3), 4)
    except Exception:
        pass

    lang_summary = {}
    for lg, rows in sorted(by_lang.items()):
        lang_summary[lg] = {
            "n": len(rows),
            "mean_cer_nospace": round(statistics.mean(r["cer_nospace"] for r in rows), 4),
            "mean_wer": round(statistics.mean(r["wer"] for r in rows), 4),
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 4),
        }

    latencies = [r["latency_s"] for r in per_item]
    return {
        "provider_id": provider_id,
        "run_label": f"{provider_id}" + (f"_beam{num_beams}" if num_beams else "") + (f"_{lang_mode}" if lang_mode != "auto" else ""),
        "available": True,
        "num_beams": num_beams,
        "lang_mode": lang_mode,
        "cold_first_call_s": cold_first_s,
        "load_ms": warm_res.extra.get("load_ms"),
        "ok_count": sum(1 for r in per_item if r["status"] == "ok"),
        "total_clips": len(per_item),
        "total_audio_s": round(total_audio_s, 3),
        "total_infer_s": round(total_infer_s, 3),
        "mean_latency_s": round(statistics.mean(latencies), 4),
        "median_latency_s": round(statistics.median(latencies), 4),
        "rtf": round(total_infer_s / max(total_audio_s, 1e-6), 4),
        "x_realtime": round(total_audio_s / max(total_infer_s, 1e-6), 2),
        "mean_cer_nospace": round(statistics.mean(r["cer_nospace"] for r in per_item), 4),
        "mean_cer_with_space": round(statistics.mean(r["cer_with_space"] for r in per_item), 4),
        "mean_wer": round(statistics.mean(r["wer"] for r in per_item), 4),
        "keyword_exact_match_pct": round(100.0 * strict_kw_hits / max(total_kws, 1), 2),
        "keyword_num_aware_pct": round(100.0 * aware_kw_hits / max(total_kws, 1), 2),
        "keyword_hits_strict": f"{strict_kw_hits}/{total_kws}",
        "keyword_hits_num_aware": f"{aware_kw_hits}/{total_kws}",
        "peak_rss_gib": process_peak_rss_gib(),
        "peak_metal_gib": round(peak_metal, 4) if peak_metal else None,
        "mps_driver_alloc_gib": round(mps_alloc_gib, 4) if mps_alloc_gib else None,
        "by_lang": lang_summary,
        "utterances": per_item,
    }


def run_asr_isolated(provider_id: str, *, num_beams: int | None = None, lang_mode: str = "auto") -> dict[str, Any]:
    """Run ``benchmark_single_asr_inprocess`` in an isolated subprocess for accurate Peak RAM."""
    cmd = [
        sys.executable,
        "-m",
        "speech.benchmark_e21",
        "--single-asr",
        provider_id,
        "--lang-mode",
        lang_mode,
    ]
    if num_beams is not None:
        cmd.extend(["--num-beams", str(num_beams)])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["TMPDIR"] = str(ROOT / "cache" / "tmp")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    for ln in r.stdout.splitlines():
        if ln.startswith("__SINGLE_ASR_JSON__"):
            return json.loads(ln[len("__SINGLE_ASR_JSON__") :])
    return {
        "provider_id": provider_id,
        "available": False,
        "error": f"Subprocess failed (exit {r.returncode}): {(r.stderr or r.stdout)[-400:]}",
    }


def benchmark_tts_inprocess(asr_check_provider_id: str = "openthaiv21_mlx") -> dict[str, Any]:
    """Benchmark offline Thai/EN TTS engines (mms_tts_tha, macos_say) + round-trip ASR check."""
    ensure_ssd_env()
    from speech import ASR_REGISTRY, TTS_REGISTRY, register_default_providers

    register_default_providers()
    TTS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    prompts = [
        {"id": "tts_01_status_th", "lang": "th", "text": "พ็อกเก็ตสามดีรับคำสั่งแล้ว กำลังสร้างรถเวสป้าสีเขียวมิ้นต์ครับ"},
        {"id": "tts_02_cad_th", "lang": "th", "text": "ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร พร้อมปรับสไลเดอร์เรียบร้อยแล้วครับ"},
        {"id": "tts_03_rig_mixed", "lang": "th", "text": "สร้างหุ่นยนต์ฮีโร่ท่า A-Pose สำหรับใส่กระดูกเสร็จเรียบร้อยครับ"},
        {"id": "tts_04_status_en", "lang": "en", "text": "Pocket3D has generated your vintage Vespa scooter mesh with PBR textures."},
    ]

    asr = None
    try:
        asr = ASR_REGISTRY.get(asr_check_provider_id)
    except Exception:
        pass

    results: dict[str, Any] = {}
    for pid in ("macos_say", "mms_tts_tha", "f5_tts_thai"):
        prov = TTS_REGISTRY.get(pid, require_available=False)
        if not prov.is_available():
            sample_res = prov.synthesize(prompts[0]["text"], TTS_OUT_DIR / f"{pid}_check.wav", language="th")
            results[pid] = {
                "provider_id": pid,
                "available": False,
                "note": sample_res.error,
            }
            continue

        clips = []
        for item in prompts:
            if pid == "mms_tts_tha" and item["lang"] == "en":
                # MMS-TTS-Tha is Thai-script VITS only; log honestly instead of feeding pure English
                clips.append({
                    "id": item["id"],
                    "lang": item["lang"],
                    "status": "skipped",
                    "note": "facebook/mms-tts-tha supports Thai script only; use macos_say Samantha for EN.",
                })
                continue
            out_wav = TTS_OUT_DIR / f"{pid}_{item['id']}.wav"
            res = prov.synthesize(item["text"], out_wav, language=item["lang"])
            rt_hyp = None
            rt_cer = None
            if res.status == "ok" and asr is not None and out_wav.is_file():
                asr_out = asr.transcribe(out_wav, language="en" if item["lang"] == "en" else "th")
                if asr_out.status == "ok":
                    rt_hyp = asr_out.text
                    rt_cer = compute_cer_wer(item["text"], rt_hyp)["cer_nospace"]
            clips.append({
                "id": item["id"],
                "lang": item["lang"],
                "text": item["text"],
                "status": res.status,
                "error": res.error,
                "voice": res.voice,
                "audio_file": str(out_wav.relative_to(ROOT)) if out_wav.is_file() else None,
                "file_kb": round(out_wav.stat().st_size / 1024.0, 1) if out_wav.is_file() else 0.0,
                "duration_sec": res.duration_sec,
                "sample_rate": res.sample_rate,
                "latency_ms": res.latency_ms,
                "rtf": res.extra.get("rtf"),
                "roundtrip_asr_hyp": rt_hyp,
                "roundtrip_cer_nospace": rt_cer,
            })

        ok_clips = [c for c in clips if c["status"] == "ok"]
        cer_vals = [c["roundtrip_cer_nospace"] for c in ok_clips if c["roundtrip_cer_nospace"] is not None]
        results[pid] = {
            "provider_id": pid,
            "available": True,
            "ok_count": len(ok_clips),
            "mean_latency_ms": round(statistics.mean(c["latency_ms"] for c in ok_clips), 2) if ok_clips else None,
            "mean_rtf": round(statistics.mean(c["rtf"] for c in ok_clips if c["rtf"] is not None), 4) if ok_clips else None,
            "mean_roundtrip_cer": round(statistics.mean(cer_vals), 4) if cer_vals else None,
            "peak_rss_gib": process_peak_rss_gib(),
            "clips": clips,
        }
    return results


def benchmark_voice_to_3d_bridge(asr_results: dict[str, Any], best_asr_key: str) -> dict[str, Any]:
    """Prove end-to-end .wav -> ASR transcript -> HybridRouter + WePM-4B-v9-WiSE25 Architect JSON (10 commands)."""
    from speech.voice_to_3d_bridge import _run_wepm_architect_subproc, classify_voice_intent

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    utts = manifest["utterances"]
    utt_map = {u["id"]: u for u in utts}
    asr_utts = {u["id"]: u for u in asr_results[best_asr_key]["utterances"]}

    # 1. Intent classification across ALL 20 real ASR transcripts
    intent_rows = []
    intent_ok = 0
    for u in utts:
        hyp = asr_utts[u["id"]]["hyp"]
        pred = classify_voice_intent(hyp)
        ok = pred["intent"] == u["expected_intent"]
        intent_ok += int(ok)
        intent_rows.append({
            "id": u["id"],
            "lang": u["lang"],
            "asr_transcript": hyp,
            "expected_intent": u["expected_intent"],
            "pred_intent": pred["intent"],
            "intent_ok": ok,
        })

    # 2. 10-command Voice -> HybridRouter + WePM-4B-v9-WiSE25 Zero-Glossary Architect JSON
    bridge_items = [u for u in utts if u.get("bridge_subset")]
    bridge_transcripts = [asr_utts[u["id"]]["hyp"] for u in bridge_items]
    wepm_outs = _run_wepm_architect_subproc(bridge_transcripts)

    bridge_rows = []
    route_ok_n = 0
    asset_ok_n = 0
    pose_ok_n = 0
    json_ok_n = 0
    wepm_peak_gib = 0.0
    wepm_load_s = 0.0

    for u, w in zip(bridge_items, wepm_outs):
        arch = w.get("architect_json") or {}
        r_pred = w["router"]["route"]
        a_pred = arch.get("asset_type")
        p_pred = arch.get("rest_pose")
        j_ok = bool(w.get("architect_json_valid"))
        r_ok = r_pred == u["expected_route"]
        a_ok = a_pred == u["expected_asset_type"]
        p_ok = p_pred == u["expected_rest_pose"]
        route_ok_n += int(r_ok)
        asset_ok_n += int(a_ok)
        pose_ok_n += int(p_ok)
        json_ok_n += int(j_ok)
        wepm_peak_gib = max(wepm_peak_gib, float(w.get("wepm_peak_metal_gib") or 0.0))
        wepm_load_s = float(w.get("wepm_load_seconds") or 0.0)

        bridge_rows.append({
            "id": u["id"],
            "lang": u["lang"],
            "ref_text": u["text"],
            "asr_transcript": asr_utts[u["id"]]["hyp"],
            "asr_latency_s": asr_utts[u["id"]]["latency_s"],
            "expected_route": u["expected_route"],
            "router_route": r_pred,
            "route_ok": r_ok,
            "expected_asset_type": u["expected_asset_type"],
            "architect_asset_type": a_pred,
            "asset_type_ok": a_ok,
            "expected_rest_pose": u["expected_rest_pose"],
            "architect_rest_pose": p_pred,
            "rest_pose_ok": p_ok,
            "architect_json_valid": j_ok,
            "core_3d_desc": arch.get("core_3d_desc"),
            "architect_seconds": w.get("architect_seconds"),
            "end_to_end_voice_to_plan_s": round(asr_utts[u["id"]]["latency_s"] + float(w.get("total_seconds") or 0.0), 3),
        })

    n = len(bridge_rows)
    return {
        "asr_provider_used": best_asr_key,
        "architect_model": "models/WePM-4B-v9-WiSE25-MLX (4-bit MLX, zero-glossary)",
        "wepm_load_seconds": wepm_load_s,
        "wepm_peak_metal_gib": round(wepm_peak_gib, 4),
        "all20_intent_accuracy_pct": round(100.0 * intent_ok / max(len(utts), 1), 2),
        "all20_intent_hits": f"{intent_ok}/{len(utts)}",
        "bridge10_route_accuracy_pct": round(100.0 * route_ok_n / max(n, 1), 2),
        "bridge10_asset_type_accuracy_pct": round(100.0 * asset_ok_n / max(n, 1), 2),
        "bridge10_rest_pose_accuracy_pct": round(100.0 * pose_ok_n / max(n, 1), 2),
        "bridge10_json_valid_pct": round(100.0 * json_ok_n / max(n, 1), 2),
        "bridge10_mean_e2e_s": round(statistics.mean(r["end_to_end_voice_to_plan_s"] for r in bridge_rows), 3),
        "bridge_cases": bridge_rows,
        "intent_cases": intent_rows,
    }


def verify_teammate_hotswap() -> dict[str, Any]:
    """Live proof that `http_webhook` and `teammate_plugin` swap in via 1 env var with zero code edits."""
    from contracts.speech import ASR_REGISTRY
    from speech.asr_providers import HTTPWebhookASRProvider, TeammatePluginASRProvider
    from speech.voice_to_3d_bridge import transcribe_audio_bytes

    sample_wav = ROOT / "results" / "e21_speech" / "bench_audio" / "u01_vespa_th.wav"
    wav_bytes = sample_wav.read_bytes()

    # 1. Local mock webhook HTTP server
    class _MockASRHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = json.dumps({
                "text": "สร้างรถเวสป้าสีเขียวมิ้นต์",
                "language": "th",
                "provider_id": "teammate_custom_whisper_lora_http",
                "confidence": 0.99,
                "extra": {"received_filename": body.get("filename")},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockASRHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    prev_prov = os.environ.get("POCKET3D_ASR_PROVIDER")
    prev_url = os.environ.get("POCKET3D_ASR_WEBHOOK_URL")
    try:
        os.environ["POCKET3D_ASR_PROVIDER"] = "http_webhook"
        os.environ["POCKET3D_ASR_WEBHOOK_URL"] = f"http://127.0.0.1:{port}/transcribe"
        # Reset cached lazy instance so env var is picked up cleanly
        ASR_REGISTRY.register("http_webhook", HTTPWebhookASRProvider, priority=40, overwrite=True)
        wh_out = transcribe_audio_bytes(wav_bytes, filename="u01_vespa_th.wav", language="th")
    finally:
        httpd.shutdown()
        httpd.server_close()
        if prev_prov is None:
            os.environ.pop("POCKET3D_ASR_PROVIDER", None)
        else:
            os.environ["POCKET3D_ASR_PROVIDER"] = prev_prov
        if prev_url is None:
            os.environ.pop("POCKET3D_ASR_WEBHOOK_URL", None)
        else:
            os.environ["POCKET3D_ASR_WEBHOOK_URL"] = prev_url
        ASR_REGISTRY.register("http_webhook", "speech.asr_providers:HTTPWebhookASRProvider", priority=40, overwrite=True)

    # 2. Teammate CLI plugin proof
    import shlex

    plug = TeammatePluginASRProvider(
        plugin_cmd=f'{shlex.quote(sys.executable)} -c \'import json; print(json.dumps({{"text": "ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร", "language": "th", "provider_id": "teammate_cli_lora"}}))\''
    )
    cli_res = plug.transcribe(sample_wav, language="th")

    return {
        "http_webhook_swap_ok": wh_out.get("status") == "ok" and wh_out.get("provider_id") == "teammate_custom_whisper_lora_http",
        "http_webhook_result": wh_out,
        "teammate_cli_plugin_ok": cli_res.status == "ok" and cli_res.is_valid(),
        "teammate_cli_result": cli_res.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E21 Bilingual Thai/EN/Isan Speech-to-3D Benchmark")
    parser.add_argument("--single-asr", type=str, default=None, help="Run a single ASR provider in-process and emit JSON")
    parser.add_argument("--num-beams", type=int, default=None)
    parser.add_argument("--lang-mode", type=str, default="auto")
    parser.add_argument("--all", action="store_true", help="Run full E21 ASR + TTS + Voice-to-3D Bridge + Hot-Swap suite")
    args = parser.parse_args()

    if args.single_asr:
        out = benchmark_single_asr_inprocess(args.single_asr, num_beams=args.num_beams, lang_mode=args.lang_mode)
        print("__SINGLE_ASR_JSON__" + json.dumps(out, ensure_ascii=False))
        return

    if not args.all:
        parser.print_help()
        return

    ensure_ssd_env()
    t0 = time.monotonic()
    asr_runs_spec = [
        ("openthaiv21_mlx", None, "auto"),
        ("openthaiv21_offline", 1, "auto"),
        ("openthaiv21_offline", 5, "auto"),
        ("poopey_asr", None, "auto"),
        ("mlx_whisper_turbo", None, "auto"),
        ("thonburian_whisper", 1, "auto"),
    ]
    asr_results: dict[str, Any] = {}
    for pid, beams, lmode in asr_runs_spec:
        label = f"{pid}" + (f"_beam{beams}" if beams else "")
        print(f"[E21 ASR] Running isolated benchmark: {label} ...", flush=True)
        res = run_asr_isolated(pid, num_beams=beams, lang_mode=lmode)
        asr_results[label] = res
        if res.get("available"):
            print(
                f"  -> {label}: CER={res['mean_cer_nospace']*100:.2f}% | WER={res['mean_wer']*100:.2f}% | "
                f"KW={res['keyword_exact_match_pct']:.1f}% | Lat={res['mean_latency_s']:.3f}s (RTF={res['rtf']:.3f}, {res['x_realtime']}x RT) | "
                f"PeakRSS={res['peak_rss_gib']:.2f} GiB | Metal={res.get('peak_metal_gib')}",
                flush=True,
            )
        else:
            print(f"  -> {label}: SKIPPED ({res.get('error')})", flush=True)

    # Pick lowest-CER available ASR engine for End-to-End Voice->3D Bridge
    avail_keys = [k for k, v in asr_results.items() if v.get("available") and v.get("ok_count", 0) == v.get("total_clips", 20)]
    best_key = min(avail_keys, key=lambda k: (asr_results[k]["mean_cer_nospace"], asr_results[k]["mean_latency_s"]))
    print(f"\n[E21 TTS] Benchmarking offline TTS + round-trip check using {best_key} ...", flush=True)
    tts_results = benchmark_tts_inprocess(asr_check_provider_id=asr_results[best_key]["provider_id"])

    print(f"\n[E21 Bridge] Running 10-command Voice -> HybridRouter + WePM-4B-v9-WiSE25 using {best_key} ...", flush=True)
    bridge_results = benchmark_voice_to_3d_bridge(asr_results, best_key)

    print("\n[E21 Plug-and-Play] Verifying HTTP webhook & CLI plugin hot-swap ...", flush=True)
    swap_results = verify_teammate_hotswap()

    from speech.voice_to_3d_bridge import list_speech_providers

    summary = {
        "experiment": "E21_thai_en_speech_to_3d",
        "benchmark_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "hardware": "MacBook Air M4 16 GB Unified Memory (External SSD /Volumes/A)",
        "colab_units_used": 0,
        "best_local_asr": best_key,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "asr_benchmark": asr_results,
        "tts_benchmark": tts_results,
        "voice_to_3d_bridge": bridge_results,
        "teammate_hotswap_verification": swap_results,
        "registered_providers": list_speech_providers(check_availability=True),
    }
    METRICS_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full E21 benchmark results to {METRICS_OUT} ({summary['elapsed_total_s']}s)")


if __name__ == "__main__":
    main()
