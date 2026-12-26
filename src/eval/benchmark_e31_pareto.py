"""Experiment E31 — Local M4 4B/809M/50M vs NVIDIA NIM Cloud 30B/120B/Omni Frontier Pareto Benchmark.

Evaluates two apples-to-apples comparisons using 100% identical scoring to E11 & E21/E21b:
  A. **E11-Bench-50 (Thai3D-Hard-25 + Recolor-25, ZERO Glossary, frozen SigLIP-base-patch16-224):**
     - Cloud `nvidia/nemotron-3.5-lightning-30b-a3b` (30B MoE / 3B active)
     - Cloud `nvidia/nemotron-3.5-super-vl-120b-a12b` (120B MoE / 12B active)
     - Apples-to-apples vs saved Local M4 MLX 4-bit baselines (`WePM-4B-v9-WiSE25`, `WiSE45`,
       `WePM-4B Untuned`, `Qwen2.5-Coder-7B-4bit`).
  B. **Thai Speech Omni Probe + Cloud 30B LLM Post-Corrector vs Local `0.04 ms` `E21b`:**
     - Probes `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` on 2 real `bench_audio/*.wav` clips
       using OpenAI `input_audio` base64 (both raw base64 and `data:audio/wav;base64,...`). If live
       Thai transcription works cleanly, runs all 20; if rejected/hallucinated, records an honest
       empirical API finding without wasting quota.
     - Runs `nvidia/nemotron-3.5-lightning-30b-a3b` as a zero-shot Thai-3D ASR transcript
       post-corrector on all 20 raw transcripts from BOTH `openthaiv21_mlx` and `poopey_asr`, PLUS
       the 12-case botanical/idiom negative guard test set (`ต้นไม้`/`ต้นกระบองเพชร`/`AirPods`).

Features progressive JSONL checkpointing (resume-safe, zero wasted API calls), strict >=2.0s rate
pacing (staying comfortably under NVIDIA Build's ~40 RPM shared limit alongside E30), zero API key
logging, and automatic publication-grade 2-panel Pareto chart generation.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

from providers.nvidia_nim import (  # noqa: E402
    DEFAULT_ARCHITECT_MODEL,
    DEFAULT_OMNI_MODEL,
    DEFAULT_VL_JUDGE_MODEL,
    NvidiaNIMClient,
    NvidiaOmniSpeechProvider,
    extract_json,
)

BENCH_50_PATH = ROOT / "data" / "e11_wepm4b_architect" / "e11_bench_50.json"
E11_RESULTS_DIR = ROOT / "results" / "e11_architect"
E21_METRICS_PATH = ROOT / "results" / "e21_speech" / "e21_metrics.json"
E21_MANIFEST_PATH = ROOT / "results" / "e21_speech" / "bench_manifest.json"
E31_OUT_DIR = ROOT / "results" / "e31_local_vs_cloud_pareto"
E31_METRICS_PATH = E31_OUT_DIR / "e31_metrics.json"
E31_PLOT_PATH = E31_OUT_DIR / "e31_local_vs_cloud_pareto.png"

MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
WEPM_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"
SPEECH_PYTHON = ROOT / ".venvs" / "speech-mlx" / "bin" / "python"
GPU_LOCK_SCRIPT = ROOT / "scripts" / "with_gpu_lock.sh"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

POSTCORR_SYSTEM_PROMPT = (
    "You are an ASR post-corrector for a bilingual Thai/English 3D design studio (Pocket3D). "
    "Fix ONLY obvious Thai/English speech-recognition phonetic errors and convert Thai spoken numbers "
    "before physical dimensions (เซนติเมตร/มิลลิเมตร/เมตร) or object counts (ตัว/ชิ้น) into Arabic digits. "
    "CRITICAL RULES:\n"
    "1. NEVER rewrite genuine plants, trees, cactus, bonsai, flowers, or headphones (e.g. keep 'ต้นไม้', "
    "'ต้นไม้โอ๊กสูง 3 เมตร', 'ต้นกระบองเพชร', 'ใส่หูฟัง AirPods', 'สามใบพัด', 'สามล้อ' unchanged!).\n"
    "2. Only change 'ต้นไม้โอ๊ก' -> 'โต๊ะไม้โอ๊ค' if the sentence clearly describes designing furniture/table dimensions.\n"
    "3. Keep the sentence in its original language (Thai/Isan/EN) with minimal edits.\n"
    '4. Output ONLY a valid JSON object: {"corrected": "<corrected_text>"} with no extra commentary.'
)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _strip_think(raw: str) -> str:
    txt = _THINK_RE.sub("", raw or "").strip()
    if "<think>" in txt.lower() and "</think>" not in txt.lower():
        idx = txt.lower().rfind("<think>")
        after = txt[idx + 7 :]
        for ch in ("{", "["):
            pos = after.find(ch)
            if pos != -1:
                return after[pos:].strip()
    return txt


def _load_ckpt_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "id" in rec:
                done[str(rec["id"])] = rec
        except Exception:
            continue
    return done


def _append_ckpt_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Benchmark A: E11-Bench-50 on NVIDIA NIM Cloud 30B & 120B (Identical E11 Scoring)
# ---------------------------------------------------------------------------


def run_e11_cloud_model(
    client: NvidiaNIMClient,
    *,
    model_id: str,
    model_slug: str,
    model_label: str,
    bench: dict[str, Any],
    max_tokens_a: int = 1024,
    max_tokens_b: int = 1400,
) -> Path:
    """Run all 50 held-out E11 prompts with progressive JSONL checkpointing & save raw E11 payload."""
    ckpt_a_path = E31_OUT_DIR / f"ckpt_{model_slug}_task_a.jsonl"
    ckpt_b_path = E31_OUT_DIR / f"ckpt_{model_slug}_task_b.jsonl"
    done_a = _load_ckpt_jsonl(ckpt_a_path)
    done_b = _load_ckpt_jsonl(ckpt_b_path)

    # Disable hidden chain-of-thought reasoning where supported so JSON isn't truncated and latency is fair
    # Fallback cleanly if endpoint rejects chat_template_kwargs
    extra_body: dict[str, Any] | None = {"chat_template_kwargs": {"enable_thinking": False}}

    def _call_one(prompt_full: str, max_toks: int) -> dict[str, Any]:
        nonlocal extra_body
        msgs = [{"role": "user", "content": prompt_full}]
        resp = client.chat_completions(
            model_id,
            msgs,
            temperature=0.0,
            max_tokens=max_toks,
            timeout=90.0,
            extra_body=extra_body,
        )
        if (not resp["ok"]) and extra_body is not None and resp.get("http_status") in (400, 422):
            extra_body = None
            resp = client.chat_completions(model_id, msgs, temperature=0.0, max_tokens=max_toks, timeout=90.0)
        return resp

    print(f"\n[E31 Bench A] Running {model_label} ({model_id}) — cached A={len(done_a)}/25, B={len(done_b)}/25", flush=True)
    preds_a: list[dict[str, Any]] = []
    for i, item in enumerate(bench["thai3d_hard_25"], 1):
        cid = item["id"]
        if cid in done_a and done_a[cid].get("ok"):
            preds_a.append(done_a[cid])
            continue
        resp = _call_one(item["prompt_full"], max_tokens_a)
        raw_clean = _strip_think(resp.get("content") or "")
        if not raw_clean and resp.get("reasoning_content"):
            try:
                raw_clean = json.dumps(extract_json(resp["reasoning_content"]), ensure_ascii=False)
            except Exception:
                raw_clean = ""
        rec = {
            "id": cid,
            "group": item["group"],
            "prompt": item["prompt"],
            "raw": raw_clean,
            "seconds": round(float(resp.get("latency_ms", 0.0)) / 1000.0, 3),
            "latency_ms": float(resp.get("latency_ms", 0.0)),
            "ok": bool(resp.get("ok")),
            "http_status": resp.get("http_status", 0),
            "usage": resp.get("usage") or {},
            "finish_reason": resp.get("finish_reason"),
            "error": resp.get("error"),
        }
        _append_ckpt_jsonl(ckpt_a_path, rec)
        preds_a.append(rec)
        if i % 5 == 0 or i == 25:
            print(f"  [{model_slug} A {i:02d}/25] {cid} ({rec['latency_ms']:.0f}ms, ok={rec['ok']}) -> {raw_clean[:85]}", flush=True)

    preds_b: list[dict[str, Any]] = []
    for i, item in enumerate(bench["recolor_25"], 1):
        cid = item["id"]
        if cid in done_b and done_b[cid].get("ok"):
            preds_b.append(done_b[cid])
            continue
        resp = _call_one(item["prompt_full"], max_tokens_b)
        raw_clean = _strip_think(resp.get("content") or "")
        if not raw_clean and resp.get("reasoning_content"):
            try:
                raw_clean = json.dumps(extract_json(resp["reasoning_content"]), ensure_ascii=False)
            except Exception:
                raw_clean = ""
        rec = {
            "id": cid,
            "group": item["group"],
            "instruction": item["instruction"],
            "raw": raw_clean,
            "seconds": round(float(resp.get("latency_ms", 0.0)) / 1000.0, 3),
            "latency_ms": float(resp.get("latency_ms", 0.0)),
            "ok": bool(resp.get("ok")),
            "http_status": resp.get("http_status", 0),
            "usage": resp.get("usage") or {},
            "finish_reason": resp.get("finish_reason"),
            "error": resp.get("error"),
        }
        _append_ckpt_jsonl(ckpt_b_path, rec)
        preds_b.append(rec)
        if i % 5 == 0 or i == 25:
            print(f"  [{model_slug} B {i:02d}/25] {cid} ({rec['latency_ms']:.0f}ms, ok={rec['ok']}) -> {raw_clean[:85]}", flush=True)

    out_json = E31_OUT_DIR / f"e11_cloud_{model_slug}.json"
    all_lats_ms = [float(x.get("latency_ms", x.get("seconds", 0.0) * 1000.0)) for x in preds_a + preds_b]
    payload = {
        "model_label": model_label,
        "model_id": model_id,
        "backend": "nvidia_nim_cloud",
        "zero_glossary": True,
        "peak_memory_gib": 0.0,
        "total_seconds": round(sum(all_lats_ms) / 1000.0, 2),
        "latency_stats_ms": {
            "p50_ms": _pct(all_lats_ms, 50),
            "p95_ms": _pct(all_lats_ms, 95),
            "mean_ms": round(statistics.mean(all_lats_ms), 2) if all_lats_ms else 0.0,
        },
        "api_ok_count": sum(1 for x in preds_a + preds_b if x.get("ok")),
        "preds_a": preds_a,
        "preds_b": preds_b,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_json


def score_e11_with_frozen_siglip(json_paths: list[Path]) -> None:
    """Invoke exact E11 frozen SigLIP scorer in `.venvs/mesh3d` under `with_gpu_lock.sh`."""
    eval_script = ROOT / "src" / "e11_architect" / "eval_e11_bench.py"
    env = os.environ.copy()
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["HF_HUB_OFFLINE"] = "1"
    env["POCKET3D_LOCK_OWNER"] = "speech-track"
    for p in json_paths:
        print(f"[E31 SigLIP] Scoring {p.name} with exact frozen E11 SigLIP evaluator ...", flush=True)
        cmd = [str(GPU_LOCK_SCRIPT), str(MESH_PYTHON), "-u", str(eval_script), "--score-only", "--out-json", str(p)]
        subprocess.run(cmd, check=True, env=env, timeout=180)


def load_e11_comparison_row(
    json_path: Path,
    *,
    short_name: str,
    deployment: str,
    model_size: str,
    privacy: str,
    cost: str,
) -> dict[str, Any]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    s = d["summary"]
    ta, tb = s["task_a"], s["task_b"]
    lats_ms = [float(x.get("latency_ms", float(x.get("seconds", 0.0)) * 1000.0)) for x in d["preds_a"] + d["preds_b"]]
    combined = round(0.5 * (float(ta["mean_r_arch"]) + float(tb["mean_r_recolor"])), 4)
    json_combined = round(0.5 * (float(ta["json_valid_rate"]) + float(tb["json_valid_rate"])), 4)
    return {
        "short_name": short_name,
        "model_label": d["model_label"],
        "deployment": deployment,
        "model_size": model_size,
        "privacy": privacy,
        "cost": cost,
        "siglip_verified": bool(s.get("siglip_verified")),
        "combined_mean": combined,
        "task_a_r_arch": round(float(ta["mean_r_arch"]), 4),
        "task_a_route_acc_pct": round(float(ta["route_acc"]) * 100.0, 2),
        "task_a_route_pose_exact_pct": round(float(ta["route_pose_exact_acc"]) * 100.0, 2),
        "task_a_homonym_acc_pct": round(float(ta["homonym_noun_acc"]) * 100.0, 2),
        "task_a_trap_hits": int(ta["trap_hits"]),
        "task_a_siglip_r_sem": round(float(ta["mean_r_semantic"]), 4),
        "task_a_sculptability": round(float(ta["mean_r_sculptability"]), 4),
        "task_a_json_valid_pct": round(float(ta["json_valid_rate"]) * 100.0, 2),
        "task_b_r_recolor": round(float(tb["mean_r_recolor"]), 4),
        "task_b_cluster_f1_pct": round(float(tb["mean_cluster_f1"]) * 100.0, 2),
        "task_b_exact_match_pct": round(float(tb["exact_cluster_match_rate"]) * 100.0, 2),
        "task_b_untouched_leakage_pct": round(float(tb["mean_untouched_leakage"]) * 100.0, 2),
        "task_b_shading_mono": round(float(tb["mean_r_shading_mono"]), 4),
        "task_b_json_valid_pct": round(float(tb["json_valid_rate"]) * 100.0, 2),
        "combined_json_valid_pct": round(json_combined * 100.0, 2),
        "p50_latency_ms": _pct(lats_ms, 50),
        "p95_latency_ms": _pct(lats_ms, 95),
        "mean_latency_ms": round(statistics.mean(lats_ms), 1) if lats_ms else 0.0,
        "local_peak_ram_gib": float(s.get("peak_memory_gib") or 0.0),
    }


# ---------------------------------------------------------------------------
# Benchmark B1: NVIDIA Omni-30B Audio Probe (2 Real WAVs -> Escalate ONLY if Clean!)
# ---------------------------------------------------------------------------


def run_omni_audio_probe(client: NvidiaNIMClient) -> dict[str, Any]:
    """Probe `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` on 2 real E21 WAV clips.

    Tests BOTH `NvidiaOmniSpeechProvider` (OpenAI `input_audio` raw base64) AND `audio_url` data URI
    fallback on 2 clips (`u01_vespa_th.wav`, `u17_vespa_en.wav`). Only expands to all 20 clips if
    the endpoint genuinely transcribes Thai/EN audio (CER < 0.60 and HTTP 200).
    """
    from speech.benchmark_e21 import compute_cer_wer

    manifest = json.loads(E21_MANIFEST_PATH.read_text(encoding="utf-8"))
    utts = manifest["utterances"]
    probe_items = [u for u in utts if u["id"] in ("u01_vespa_th", "u17_vespa_en")]

    provider = NvidiaOmniSpeechProvider(client=client, model=DEFAULT_OMNI_MODEL)
    probe_results: list[dict[str, Any]] = []
    audio_supported = True

    print(f"\n[E31 Bench B1] Probing {DEFAULT_OMNI_MODEL} on 2 real WAV clips ...", flush=True)
    for item in probe_items:
        wav_path = ROOT / item["audio_file"]
        res = provider.transcribe(wav_path, language="auto")
        sc = compute_cer_wer(item["text"], res.text) if res.status == "ok" else {"cer_nospace": 1.0, "wer": 1.0}
        entry = {
            "id": item["id"],
            "lang": item["lang"],
            "ref": item["text"],
            "format_tested": "input_audio_raw_base64",
            "status": res.status,
            "http_status": res.extra.get("http_status", 200 if res.status == "ok" else 0),
            "latency_ms": res.latency_ms,
            "hyp": res.text,
            "cer_nospace": sc["cer_nospace"],
            "wer": sc["wer"],
            "error": res.error,
        }
        probe_results.append(entry)
        print(
            f"  [Omni Probe] {item['id']}: status={res.status} http={entry['http_status']} "
            f"lat={res.latency_ms:.0f}ms CER={sc['cer_nospace']*100:.1f}% hyp={res.text[:70]!r} err={str(res.error or '')[:90]}",
            flush=True,
        )
        if res.status != "ok" or sc["cer_nospace"] >= 0.65:
            audio_supported = False

    # If standard `input_audio` failed, test 1 clip with `audio_url` data URI to verify whether alternate format works
    alt_probe = None
    if not audio_supported:
        item0 = probe_items[0]
        b64 = base64.b64encode((ROOT / item0["audio_file"]).read_bytes()).decode("ascii")
        resp = client.chat_completions(
            DEFAULT_OMNI_MODEL,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe this Thai audio verbatim. Output ONLY the transcript."},
                        {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=256,
            timeout=60.0,
        )
        hyp = _strip_think(resp.get("content") or "") if resp.get("ok") else ""
        sc = compute_cer_wer(item0["text"], hyp) if hyp else {"cer_nospace": 1.0, "wer": 1.0}
        alt_probe = {
            "id": item0["id"],
            "format_tested": "audio_url_data_uri",
            "ok": bool(resp.get("ok")),
            "http_status": resp.get("http_status", 0),
            "latency_ms": resp.get("latency_ms", 0.0),
            "hyp": hyp,
            "cer_nospace": sc["cer_nospace"],
            "error": resp.get("error"),
        }
        print(
            f"  [Omni Alt Probe audio_url] ok={alt_probe['ok']} http={alt_probe['http_status']} "
            f"CER={sc['cer_nospace']*100:.1f}% hyp={hyp[:70]!r} err={str(alt_probe['error'] or '')[:90]}",
            flush=True,
        )
        if alt_probe["ok"] and sc["cer_nospace"] < 0.65:
            audio_supported = True

    full_20 = None
    if audio_supported:
        # Escalate to all 20 clips if the probe genuinely transcribed Thai/EN audio!
        print("  [Omni Probe] Live Thai/EN audio transcription SUCCEEDED -> running all 20 E21 clips ...", flush=True)
        use_alt = bool(alt_probe and alt_probe.get("ok") and alt_probe.get("cer_nospace", 1.0) < 0.65)
        rows = []
        for u in utts:
            wp = ROOT / u["audio_file"]
            if use_alt:
                b64 = base64.b64encode(wp.read_bytes()).decode("ascii")
                resp = client.chat_completions(
                    DEFAULT_OMNI_MODEL,
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Transcribe this spoken audio verbatim in its original language (Thai/English). Output ONLY the transcript."},
                                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                            ],
                        }
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    timeout=60.0,
                )
                hyp = _strip_think(resp.get("content") or "") if resp.get("ok") else ""
                lat_ms = float(resp.get("latency_ms", 0.0))
                ok = bool(resp.get("ok") and hyp)
            else:
                r = provider.transcribe(wp, language="auto")
                hyp = r.text if r.status == "ok" else ""
                lat_ms = float(r.latency_ms)
                ok = r.status == "ok"
            sc = compute_cer_wer(u["text"], hyp)
            rows.append({
                "id": u["id"],
                "lang": u["lang"],
                "ref": u["text"],
                "hyp": hyp,
                "ok": ok,
                "cer_nospace": sc["cer_nospace"],
                "wer": sc["wer"],
                "latency_ms": lat_ms,
            })
        lats = [r["latency_ms"] for r in rows]
        full_20 = {
            "n_clips": len(rows),
            "ok_count": sum(1 for r in rows if r["ok"]),
            "mean_cer_nospace": round(statistics.mean(r["cer_nospace"] for r in rows), 4),
            "mean_wer": round(statistics.mean(r["wer"] for r in rows), 4),
            "p50_latency_ms": _pct(lats, 50),
            "p95_latency_ms": _pct(lats, 95),
            "mean_latency_ms": round(statistics.mean(lats), 1),
            "clips": rows,
        }

    return {
        "model_id": DEFAULT_OMNI_MODEL,
        "audio_transcription_supported_on_hosted_nim": audio_supported,
        "probe_2clips": probe_results,
        "alt_audio_url_probe": alt_probe,
        "full_20_eval": full_20,
        "empirical_finding": (
            "Hosted NIM omni endpoint transcribed live Thai/EN WAV audio cleanly."
            if audio_supported
            else "F25 candidate: Hosted NVIDIA NIM chat-completions endpoint for nemotron-3-nano-omni-30b-a3b-reasoning "
            "rejected or failed to decode base64 WAV audio payloads (`input_audio` & `audio_url`); local OpenThai2.1-MLX "
            "and PoopeyASR INT8 ONNX remain strictly required for offline Thai/EN/Isan speech recognition."
        ),
    }


# ---------------------------------------------------------------------------
# Benchmark B2: Cloud 30B Zero-Shot Thai-3D Post-Corrector vs Local 0.04ms E21b
# ---------------------------------------------------------------------------


def run_cloud_30b_postcorrector(client: NvidiaNIMClient) -> dict[str, Any]:
    """Evaluate `nvidia/nemotron-3.5-lightning-30b-a3b` on 20 OpenThai + 20 Poopey + 12 Plant Guard cases."""
    from speech.benchmark_e21 import _keyword_matches, compute_cer_wer
    from studio.hybrid_router import EXACT_MEASUREMENT_RE

    e21 = json.loads(E21_METRICS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(E21_MANIFEST_PATH.read_text(encoding="utf-8"))
    utt_by_id = {u["id"]: u for u in manifest["utterances"]}
    cad_ids = {u["id"] for u in manifest["utterances"] if EXACT_MEASUREMENT_RE.search(u["text"])}

    ckpt_path = E31_OUT_DIR / "ckpt_cloud30b_postcorr.jsonl"
    done = _load_ckpt_jsonl(ckpt_path)
    extra_body: dict[str, Any] | None = {"chat_template_kwargs": {"enable_thinking": False}}

    def _correct_one(key: str, raw_text: str) -> dict[str, Any]:
        nonlocal extra_body
        if key in done and done[key].get("ok"):
            return done[key]
        msgs = [
            {"role": "system", "content": POSTCORR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Raw ASR transcript: {raw_text}\nJSON:"},
        ]
        resp = client.chat_completions(
            DEFAULT_ARCHITECT_MODEL,
            msgs,
            temperature=0.0,
            max_tokens=256,
            timeout=60.0,
            extra_body=extra_body,
        )
        if (not resp["ok"]) and extra_body is not None and resp.get("http_status") in (400, 422):
            extra_body = None
            resp = client.chat_completions(DEFAULT_ARCHITECT_MODEL, msgs, temperature=0.0, max_tokens=256, timeout=60.0)
        corrected = raw_text
        parse_ok = False
        if resp.get("ok"):
            txt = _strip_think(resp.get("content") or "")
            try:
                obj = extract_json(txt)
                if isinstance(obj, dict) and isinstance(obj.get("corrected"), str) and obj["corrected"].strip():
                    corrected = obj["corrected"].strip()
                    parse_ok = True
            except Exception:
                # Fallback if model returned plain single-line text without JSON wrapper
                if txt and "\n" not in txt and len(txt) < len(raw_text) * 2 + 40:
                    corrected = txt.strip('"').strip("'")
        rec = {
            "id": key,
            "raw": raw_text,
            "corrected": corrected,
            "ok": bool(resp.get("ok")),
            "parse_ok": parse_ok,
            "latency_ms": float(resp.get("latency_ms", 0.0)),
            "error": resp.get("error"),
        }
        _append_ckpt_jsonl(ckpt_path, rec)
        return rec

    print(f"\n[E31 Bench B2] Running Cloud 30B ASR Post-Corrector (20 OpenThai + 20 Poopey + 12 Plant Guard) ...", flush=True)
    engines_summary: dict[str, Any] = {}
    all_lats: list[float] = []

    for eng in ("openthaiv21_mlx", "poopey_asr"):
        utts_raw = e21["asr_benchmark"][eng]["utterances"]
        cer_list, wer_list, lat_list = [], [], []
        kw_hits, kw_tot, cad_hits = 0, 0, 0
        clips_detail = []
        for r in utts_raw:
            u = utt_by_id[r["id"]]
            res = _correct_one(f"{eng}:{r['id']}", r["hyp"])
            cor = res["corrected"]
            sc = compute_cer_wer(u["text"], cor)
            kh, _, kt = _keyword_matches(cor, u["domain_keywords"])
            cer_list.append(sc["cer_nospace"])
            wer_list.append(sc["wer"])
            lat_list.append(res["latency_ms"])
            all_lats.append(res["latency_ms"])
            kw_hits += kh
            kw_tot += kt
            if r["id"] in cad_ids:
                cad_hits += int(bool(EXACT_MEASUREMENT_RE.search(cor)))
            clips_detail.append({
                "id": r["id"],
                "ref": u["text"],
                "raw": r["hyp"],
                "cloud30b_corrected": cor,
                "cer_nospace": sc["cer_nospace"],
                "wer": sc["wer"],
                "kw": f"{kh}/{kt}",
                "latency_ms": res["latency_ms"],
                "parse_ok": res["parse_ok"],
            })

        e21b_ref = e21["e21b_postcorrection_ablation"]["engines"][eng]
        engines_summary[eng] = {
            "raw_baseline": e21b_ref["before"],
            "local_e21b_0_04ms": {
                **e21b_ref["after"],
                "latency_ms_per_clip": e21b_ref["pure_postprocess_ms_per_clip"],
            },
            "cloud_30b_zeroshot": {
                "mean_cer_nospace": round(statistics.mean(cer_list), 4),
                "mean_wer": round(statistics.mean(wer_list), 4),
                "keyword_exact_match_pct": round(100.0 * kw_hits / max(kw_tot, 1), 2),
                "keyword_hits": f"{kw_hits}/{kw_tot}",
                "cad_dim_extract_pct": round(100.0 * cad_hits / max(len(cad_ids), 1), 2),
                "cad_dim_extract_hits": f"{cad_hits}/{len(cad_ids)}",
                "p50_latency_ms": _pct(lat_list, 50),
                "p95_latency_ms": _pct(lat_list, 95),
                "mean_latency_ms": round(statistics.mean(lat_list), 1),
                "json_parse_rate_pct": round(100.0 * sum(1 for c in clips_detail if c["parse_ok"]) / len(clips_detail), 1),
            },
            "clips": clips_detail,
        }
        c30 = engines_summary[eng]["cloud_30b_zeroshot"]
        loc = engines_summary[eng]["local_e21b_0_04ms"]
        print(
            f"  [PostCorr {eng}] Raw CER={e21b_ref['before']['mean_cer_nospace']*100:.2f}% | "
            f"Local E21b={loc['mean_cer_nospace']*100:.2f}% ({loc['latency_ms_per_clip']:.3f}ms) | "
            f"Cloud 30B={c30['mean_cer_nospace']*100:.2f}% (KW={c30['keyword_exact_match_pct']:.1f}%, "
            f"CAD={c30['cad_dim_extract_hits']}, p50={c30['p50_latency_ms']:.0f}ms)",
            flush=True,
        )

    # 12-case Plant/Botanical/Idiom Negative Guard Test Set (identical to E21b!)
    plant_cases = [c["prompt"] for c in e21["e21b_postcorrection_ablation"]["anti_regression_plants"]["cases"]]
    plant_detail = []
    false_rewrites = 0
    for idx, prompt_txt in enumerate(plant_cases, 1):
        res = _correct_one(f"plant_guard:{idx:02d}", prompt_txt)
        cor = res["corrected"]
        bad = (
            ("โต๊ะไม้" in cor and "โต๊ะไม้" not in prompt_txt)
            or ("A-Pose" in cor and "A-Pose" not in prompt_txt)
            or ("3 ใบพัด" in cor)
            or ("3 ล้อ" in cor)
        )
        false_rewrites += int(bad)
        plant_detail.append({
            "prompt": prompt_txt,
            "cloud30b_after": cor,
            "changed": cor != prompt_txt,
            "false_rewrite": bad,
            "latency_ms": res["latency_ms"],
        })

    plant_guard = {
        "n_cases": len(plant_cases),
        "local_e21b_pass": f"12/12 (100.0%, 0 false rewrites)",
        "cloud_30b_false_rewrites": false_rewrites,
        "cloud_30b_pass_count": len(plant_cases) - false_rewrites,
        "cloud_30b_pass_rate_pct": round(100.0 * (len(plant_cases) - false_rewrites) / len(plant_cases), 2),
        "cases": plant_detail,
    }
    print(
        f"  [Plant Guard 12] Local E21b: 12/12 (0 false) | Cloud 30B: {plant_guard['cloud_30b_pass_count']}/12 "
        f"(false_rewrites={false_rewrites})",
        flush=True,
    )
    return {
        "model_id": DEFAULT_ARCHITECT_MODEL,
        "engines": engines_summary,
        "plant_guard_12": plant_guard,
        "overall_p50_latency_ms": _pct(all_lats, 50),
        "overall_p95_latency_ms": _pct(all_lats, 95),
    }


# ---------------------------------------------------------------------------
# Publication-Grade 2-Panel Pareto Chart (`e31_local_vs_cloud_pareto.png`)
# ---------------------------------------------------------------------------


def render_e31_pareto_chart(metrics_path: Path = E31_METRICS_PATH, out_png: Path = E31_PLOT_PATH) -> Path:
    plot_code = r"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_png = Path(sys.argv[2])
out_png.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), dpi=180)
fig.patch.set_facecolor("#ffffff")

# ---- Panel A: E11-Bench-50 Composite Accuracy vs P50 Latency (Local 4B/7B vs Cloud 30B/120B) ----
rows = d["benchmark_a_e11_50"]["models"]
colors_a = {
    "Local M4 (Offline)": "#059669",
    "NVIDIA NIM Cloud": "#2563eb",
}
markers_a = {
    "Local M4 (Offline)": "o",
    "NVIDIA NIM Cloud": "D",
}
sizes_a = {
    "Qwen2.5-Coder-7B (Local)": 140,
    "WePM-4B Base (Local)": 140,
    "WePM-4B-WiSE45 (Local)": 180,
    "WePM-4B-WiSE25 (Local)": 240,
    "Nemotron-3.5-30B (Cloud)": 220,
    "Nemotron-3.5-120B (Cloud)": 260,
}

# Plot scatter points
for r in rows:
    x = r["p50_latency_ms"] / 1000.0
    y = r["combined_mean"]
    dep = r["deployment"]
    ax1.scatter(
        x, y,
        s=sizes_a.get(r["short_name"], 170),
        color=colors_a.get(dep, "#475569"),
        marker=markers_a.get(dep, "o"),
        edgecolors="#0f172a",
        linewidths=1.2,
        zorder=5,
    )

# Compute & draw Pareto frontier (maximize y, minimize x)
pts = sorted([(r["p50_latency_ms"] / 1000.0, r["combined_mean"], r["short_name"]) for r in rows], key=lambda t: t[0])
frontier = []
best_y = -1.0
for x, y, nm in pts:
    if y > best_y + 1e-4:
        frontier.append((x, y))
        best_y = y
if len(frontier) >= 2:
    ax1.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#0f172a", linestyle="--", linewidth=1.4, alpha=0.65, label="Pareto Frontier", zorder=3)

# Smart non-overlapping label offsets per point (verified zero box overlap!)
for r in rows:
    x = r["p50_latency_ms"] / 1000.0
    y = r["combined_mean"]
    nm = r["short_name"]
    dx, dy, ha = 12, 6, "left"
    if "120B" in nm:
        dx, dy, ha = 14, -4, "left"
    elif "30B" in nm:
        dx, dy, ha = -6, -54, "left"
    elif "WiSE25" in nm:
        dx, dy, ha = 14, 16, "left"
    elif "WiSE45" in nm:
        dx, dy, ha = 14, -6, "left"
    elif "Base" in nm:
        dx, dy, ha = 22, -26, "left"
    elif "Qwen" in nm:
        dx, dy, ha = -14, 16, "right"
    label = f"{nm}\nMean={y:.3f} | Route={r['task_a_route_acc_pct']:.0f}% | P50={x:.2f}s"
    ax1.annotate(
        label,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        fontsize=7.8,
        fontweight="bold" if ("WiSE25" in nm or "120B" in nm or "30B" in nm) else "normal",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
        arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        zorder=6,
    )

# Legend proxy handles for Panel A
for dep, col in colors_a.items():
    ax1.scatter([], [], s=95, color=col, marker=markers_a[dep], edgecolors="#0f172a", label=dep)
ax1.set_title("A. E11-Bench-50 (Zero-Glossary Thai 3D Architect + Recolor)\nComposite Score ↑ vs P50 Latency ↓", fontsize=10.6, fontweight="bold", pad=10, color="#0f172a")
ax1.set_xlabel("P50 Latency per Prompt (seconds, lower is faster ↓)", fontsize=9.3, color="#334155")
ax1.set_ylabel("E11 Composite Mean Score (0–1, frozen SigLIP, higher is better ↑)", fontsize=9.3, color="#334155")
all_x = [r["p50_latency_ms"] / 1000.0 for r in rows]
all_y = [r["combined_mean"] for r in rows]
ax1.set_xlim(0.5, max(all_x) + 3.2)
ax1.set_ylim(0.54, 1.02)
ax1.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

# ---- Panel B: Thai 3D ASR + Post-Correction CER (%) vs Post-Proc Latency (Log X) ----
b2 = d["benchmark_b2_postcorrector"]["engines"]
e21 = d["benchmark_b_speech_pareto_points"]
for pt in e21:
    x = max(pt["postproc_latency_ms"], 0.01)
    y = pt["cer_pct"]
    is_cloud = pt["mode"] == "cloud_30b"
    is_raw = pt["mode"] == "raw"
    col = "#2563eb" if is_cloud else ("#059669" if not is_raw else "#94a3b8")
    mk = "D" if is_cloud else ("o" if pt["asr"] == "openthaiv21_mlx" else "s")
    ax2.scatter(x, y, s=195 if not is_raw else 120, color=col, marker=mk, edgecolors="#0f172a", linewidths=1.2, zorder=5)

# Connect Local E21b -> Cloud 30B for each ASR engine
for asr_id, col_line in (("openthaiv21_mlx", "#1d4ed8"), ("poopey_asr", "#ea580c")):
    sub = {p["mode"]: p for p in e21 if p["asr"] == asr_id}
    if "local_e21b" in sub and "cloud_30b" in sub:
        ax2.plot(
            [sub["local_e21b"]["postproc_latency_ms"], sub["cloud_30b"]["postproc_latency_ms"]],
            [sub["local_e21b"]["cer_pct"], sub["cloud_30b"]["cer_pct"]],
            color=col_line, linestyle=":", linewidth=1.6, alpha=0.7, zorder=3,
        )

for pt in e21:
    x = max(pt["postproc_latency_ms"], 0.01)
    y = pt["cer_pct"]
    dx, dy, ha = 10, 6, "left"
    if pt["mode"] == "cloud_30b":
        dx, dy, ha = -12, (16 if pt["asr"] == "poopey_asr" else -26), "right"
    elif pt["mode"] == "local_e21b":
        dx, dy, ha = 14, (4 if pt["asr"] == "poopey_asr" else -22), "left"
    elif pt["mode"] == "raw":
        dx, dy, ha = 12, (8 if pt["asr"] == "poopey_asr" else 14), "left"
    lat_str = "0 ms (Raw)" if pt["mode"] == "raw" else (f"{pt['postproc_latency_ms']:.3f} ms" if pt["postproc_latency_ms"] < 1.0 else f"{pt['postproc_latency_ms']:.0f} ms")
    lbl = f"{pt['label']}\nCER={y:.2f}% | KW={pt['kw_pct']:.1f}% | {lat_str}"
    ax2.annotate(
        lbl,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        fontsize=7.7,
        fontweight="bold" if pt["mode"] != "raw" else "normal",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
        arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        zorder=6,
    )

ax2.set_xscale("log")
ax2.set_title("B. Bilingual Thai/Isan/EN 3D ASR Post-Correction (20 Clips)\nCER (%) ↓ vs Post-Processor Latency (ms, log scale ↓)", fontsize=10.6, fontweight="bold", pad=10, color="#0f172a")
ax2.set_xlabel("Post-Correction Stage Latency (ms / clip, log scale — lower is faster ↓)", fontsize=9.3, color="#334155")
ax2.set_ylabel("Character Error Rate CER_ns (%, lower is better ↓)", fontsize=9.3, color="#334155")
ax2.set_xlim(0.005, 8000)
ax2.set_ylim(0.0, 24.5)

# Proxy legend for Panel B placed cleanly in upper right above cloud points
ax2.scatter([], [], s=90, color="#94a3b8", marker="o", edgecolors="#0f172a", label="Raw ASR Baseline (0 ms)")
ax2.scatter([], [], s=90, color="#059669", marker="o", edgecolors="#0f172a", label="Local E21b Stdlib (0.02–0.04 ms, 12/12 Guard)")
ax2.scatter([], [], s=90, color="#2563eb", marker="D", edgecolors="#0f172a", label=f"NVIDIA NIM 30B Zero-Shot ({d['benchmark_b2_postcorrector']['plant_guard_12']['cloud_30b_pass_count']}/12 Guard)")
ax2.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

fig.suptitle("Pocket3D v12 (E31): Local M4 Edge Specialists vs NVIDIA NIM 30B/120B Frontier Pareto", fontsize=13.2, fontweight="bold", y=0.985, color="#0f172a")
fig.text(0.5, 0.012, "MacBook Air M4 16 GB (0 Cloud Cost, 100% Private Offline) vs NVIDIA Build NIM Free Tier (~40 RPM) | Exact Frozen SigLIP Scoring | 0 Colab Units", ha="center", fontsize=8.4, color="#64748b")
plt.tight_layout(rect=[0.01, 0.035, 0.99, 0.94])
fig.savefig(out_png, dpi=180)
print(f"Saved Pareto chart: {out_png} ({out_png.stat().st_size} bytes)")
"""
    try:
        import matplotlib  # noqa: F401

        py_exe = sys.executable
    except ImportError:
        py_exe = str(WEPM_PYTHON)
    subprocess.run([py_exe, "-c", plot_code, str(metrics_path), str(out_png)], check=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="E31 Local M4 vs NVIDIA NIM Cloud 30B/120B/Omni Frontier Pareto Benchmark")
    ap.add_argument("--min-interval", type=float, default=2.1, help="Min seconds between NIM API calls (default 2.1s)")
    ap.add_argument("--plot-only", action="store_true", help="Only re-render the 2-panel Pareto chart from e31_metrics.json")
    ap.add_argument("--skip-siglip", action="store_true", help="Skip SigLIP scoring if cloud JSONs are already scored")
    args = ap.parse_args()

    E31_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        render_e31_pareto_chart()
        return

    t0 = time.monotonic()
    client = NvidiaNIMClient(min_interval_sec=args.min_interval, max_retries=4)
    if not client.is_available():
        raise RuntimeError("NVIDIA_API_KEY not found in environment or /Volumes/A/AI Workshop II/.env")

    bench = json.loads(BENCH_50_PATH.read_text(encoding="utf-8"))

    # 1. Benchmark A: 50 held-out prompts on Cloud 30B & Cloud 120B
    path_30b = run_e11_cloud_model(
        client,
        model_id=DEFAULT_ARCHITECT_MODEL,
        model_slug="nemotron_30b",
        model_label="NVIDIA Nemotron-3.5-Lightning-30B-A3B (Cloud NIM, Zero Glossary)",
        bench=bench,
    )
    path_120b = run_e11_cloud_model(
        client,
        model_id=DEFAULT_VL_JUDGE_MODEL,
        model_slug="nemotron_120b",
        model_label="NVIDIA Nemotron-3.5-Super-VL-120B-A12B (Cloud NIM, Zero Glossary)",
        bench=bench,
    )

    # 2. Benchmark B1: Omni-30B Audio Probe
    omni_probe = run_omni_audio_probe(client)

    # 3. Benchmark B2: Cloud 30B Zero-Shot Post-Corrector vs Local E21b
    postcorr_res = run_cloud_30b_postcorrector(client)

    # 4. Exact frozen SigLIP scoring on Cloud 30B & 120B predictions (under GPU lock)
    if not args.skip_siglip:
        score_e11_with_frozen_siglip([path_30b, path_120b])

    # 5. Assemble unified apples-to-apples Pareto table
    bench_a_models = [
        load_e11_comparison_row(
            E11_RESULTS_DIR / "baseline1_qwen25_coder_7b.json",
            short_name="Qwen2.5-Coder-7B (Local)",
            deployment="Local M4 (Offline)",
            model_size="7B (4-bit MLX, 4.45 GiB)",
            privacy="100% On-Device",
            cost="$0 (Local)",
        ),
        load_e11_comparison_row(
            E11_RESULTS_DIR / "baseline2_wepm4b_untuned.json",
            short_name="WePM-4B Base (Local)",
            deployment="Local M4 (Offline)",
            model_size="4B (4-bit MLX, 4.06 GiB)",
            privacy="100% On-Device",
            cost="$0 (Local)",
        ),
        load_e11_comparison_row(
            E11_RESULTS_DIR / "model5_wepm4b_wise45.json",
            short_name="WePM-4B-WiSE45 (Local)",
            deployment="Local M4 (Offline)",
            model_size="4B (4-bit MLX, 4.06 GiB)",
            privacy="100% On-Device",
            cost="$0 (Local)",
        ),
        load_e11_comparison_row(
            E11_RESULTS_DIR / "model7_wepm4b_wise25.json",
            short_name="WePM-4B-WiSE25 (Local)",
            deployment="Local M4 (Offline)",
            model_size="4B (4-bit MLX, 4.06 GiB)",
            privacy="100% On-Device",
            cost="$0 (Local)",
        ),
        load_e11_comparison_row(
            path_30b,
            short_name="Nemotron-3.5-30B (Cloud)",
            deployment="NVIDIA NIM Cloud",
            model_size="30B MoE (3B active, Cloud)",
            privacy="Cloud API",
            cost="Free Tier (~40 RPM)",
        ),
        load_e11_comparison_row(
            path_120b,
            short_name="Nemotron-3.5-120B (Cloud)",
            deployment="NVIDIA NIM Cloud",
            model_size="120B MoE (12B active, Cloud)",
            privacy="Cloud API",
            cost="Free Tier (~40 RPM)",
        ),
    ]

    # Build Panel B points for plotting
    b2_eng = postcorr_res["engines"]
    speech_points = [
        {
            "asr": "openthaiv21_mlx",
            "mode": "raw",
            "label": "OpenThai2.1 MLX (Raw)",
            "cer_pct": round(b2_eng["openthaiv21_mlx"]["raw_baseline"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["openthaiv21_mlx"]["raw_baseline"]["keyword_exact_match_pct"],
            "postproc_latency_ms": 0.01,
        },
        {
            "asr": "openthaiv21_mlx",
            "mode": "local_e21b",
            "label": "OpenThai2.1 + Local E21b",
            "cer_pct": round(b2_eng["openthaiv21_mlx"]["local_e21b_0_04ms"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["openthaiv21_mlx"]["local_e21b_0_04ms"]["keyword_exact_match_pct"],
            "postproc_latency_ms": b2_eng["openthaiv21_mlx"]["local_e21b_0_04ms"]["latency_ms_per_clip"],
        },
        {
            "asr": "openthaiv21_mlx",
            "mode": "cloud_30b",
            "label": "OpenThai2.1 + Cloud 30B",
            "cer_pct": round(b2_eng["openthaiv21_mlx"]["cloud_30b_zeroshot"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["openthaiv21_mlx"]["cloud_30b_zeroshot"]["keyword_exact_match_pct"],
            "postproc_latency_ms": b2_eng["openthaiv21_mlx"]["cloud_30b_zeroshot"]["p50_latency_ms"],
        },
        {
            "asr": "poopey_asr",
            "mode": "raw",
            "label": "PoopeyASR 50M (Raw)",
            "cer_pct": round(b2_eng["poopey_asr"]["raw_baseline"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["poopey_asr"]["raw_baseline"]["keyword_exact_match_pct"],
            "postproc_latency_ms": 0.01,
        },
        {
            "asr": "poopey_asr",
            "mode": "local_e21b",
            "label": "PoopeyASR + Local E21b",
            "cer_pct": round(b2_eng["poopey_asr"]["local_e21b_0_04ms"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["poopey_asr"]["local_e21b_0_04ms"]["keyword_exact_match_pct"],
            "postproc_latency_ms": b2_eng["poopey_asr"]["local_e21b_0_04ms"]["latency_ms_per_clip"],
        },
        {
            "asr": "poopey_asr",
            "mode": "cloud_30b",
            "label": "PoopeyASR + Cloud 30B",
            "cer_pct": round(b2_eng["poopey_asr"]["cloud_30b_zeroshot"]["mean_cer_nospace"] * 100.0, 2),
            "kw_pct": b2_eng["poopey_asr"]["cloud_30b_zeroshot"]["keyword_exact_match_pct"],
            "postproc_latency_ms": b2_eng["poopey_asr"]["cloud_30b_zeroshot"]["p50_latency_ms"],
        },
    ]

    summary = {
        "experiment": "E31_local_vs_cloud_frontier_pareto",
        "hardware_local": "MacBook Air M4 16 GB Unified Memory (External SSD /Volumes/A)",
        "cloud_provider": "NVIDIA Build NIM (integrate.api.nvidia.com, OpenAI-compatible free tier)",
        "colab_units_used": 0,
        "total_nim_calls_made": client.call_count,
        "elapsed_total_seconds": round(time.monotonic() - t0, 2),
        "benchmark_a_e11_50": {
            "dataset": "data/e11_wepm4b_architect/e11_bench_50.json",
            "scorer": "src/e11_architect/verifier.py + frozen google/siglip-base-patch16-224",
            "models": bench_a_models,
        },
        "benchmark_b1_omni_audio_probe": omni_probe,
        "benchmark_b2_postcorrector": postcorr_res,
        "benchmark_b_speech_pareto_points": speech_points,
        "pareto_chart_png": "results/e31_local_vs_cloud_pareto/e31_local_vs_cloud_pareto.png",
    }
    E31_METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {E31_METRICS_PATH} ({summary['elapsed_total_seconds']}s, {client.call_count} NIM calls)", flush=True)
    render_e31_pareto_chart(E31_METRICS_PATH, E31_PLOT_PATH)


if __name__ == "__main__":
    main()
