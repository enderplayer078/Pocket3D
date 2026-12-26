"""Offline-safe regression tests for Pocket3D v12 NVIDIA NIM Frontier Eval (E30-E32).

STRICT OFFLINE CONTRACT:
  - ZERO live network calls during `unittest` execution.
  - All NVIDIA NIM client tests run against temporary/nonexistent `.env` paths or
    `unittest.mock` stubs so CI & M4 CPU verification stay 100% deterministic (< 1s).
  - Never includes forbidden secret prefixes literally (assembled dynamically where needed).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._common import RESULTS, ROOT

_FAKE_NV_PREFIX = "nv" + "api-"


class TestNvidiaNIMClientOffline(unittest.TestCase):
    """Verify `src/providers/nvidia_nim.py` offline safety, JSON extraction & registry."""

    def test_missing_key_is_offline_safe_and_never_raises(self) -> None:
        import providers.nvidia_nim as nim

        with tempfile.TemporaryDirectory() as td:
            missing_env = Path(td) / "does_not_exist.env"
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": ""}, clear=False):
                self.assertIsNone(nim.load_nvidia_api_key(env_path=missing_env))
                self.assertFalse(nim.is_available(env_path=missing_env))

            # Explicit dummy .env loads cleanly and reports available
            dummy_env = Path(td) / "dummy.env"
            dummy_key = _FAKE_NV_PREFIX + "TEST_UNIT_KEY_1234567890"
            dummy_env.write_text(f'# comment\nexport NVIDIA_API_KEY="{dummy_key}"\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": ""}, clear=False):
                self.assertEqual(nim.load_nvidia_api_key(env_path=dummy_env), dummy_key)
                self.assertTrue(nim.is_available(env_path=dummy_env))

    def test_extract_json_strips_think_blocks_and_markdown_fences(self) -> None:
        from providers.nvidia_nim import extract_json

        raw1 = '<think>Let me analyze the 3D mesh carefully...\n{"ignore": 1}</think>\n```json\n{"overall_quality": 8.4, "flags": []}\n```'
        self.assertEqual(extract_json(raw1), {"overall_quality": 8.4, "flags": []})

        raw2 = 'Here is the rubric:\n```\n{"route": "parametric_cad", "ok": true}\n```\nThanks!'
        self.assertEqual(extract_json(raw2), {"route": "parametric_cad", "ok": True})

        raw3 = '<think>truncated reasoning without close {"overall_quality": 7.2}'
        self.assertEqual(extract_json(raw3), {"overall_quality": 7.2})

        with self.assertRaises(ValueError):
            extract_json("not json at all")
        with self.assertRaises(ValueError):
            extract_json("")

    def test_register_nvidia_providers_lazy_and_zero_eager_gpu_imports(self) -> None:
        import subprocess

        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
            "from providers.nvidia_nim import register_nvidia_providers; "
            "from contracts.speech import ASR_REGISTRY, SpeechASRProvider; "
            "ids = register_nvidia_providers(); "
            "assert 'nvidia_omni_30b' in ids and 'nvidia_omni_30b' in ASR_REGISTRY; "
            "prov = ASR_REGISTRY.get('nvidia_omni_30b', require_available=False); "
            "assert isinstance(prov, SpeechASRProvider); "
            "bad = [m for m in ('torch', 'mlx', 'bpy') if m in sys.modules]; "
            "assert not bad, f'Eager heavy imports: {bad}'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Isolated check failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("OK", proc.stdout)

    def test_mock_client_error_and_json_paths_never_leak_secret(self) -> None:
        import providers.nvidia_nim as nim

        secret = _FAKE_NV_PREFIX + "SUPER_SECRET_DO_NOT_LEAK_999999"
        client = nim.NvidiaNIMClient(api_key=secret, min_interval_sec=0.0, max_retries=0)

        # 1. Mock successful response with <think> + JSON
        fake_payload = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '<think>reasoning</think>```json\n{"overall_quality": 8.1}\n```',
                        },
                    }
                ],
                "usage": {"total_tokens": 42},
            }
        ).encode("utf-8")

        class _FakeResp:
            status = 200

            def read(self) -> bytes:
                return fake_payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            res = client.chat_completions(nim.DEFAULT_ARCHITECT_MODEL, [{"role": "user", "content": "hi"}])
            self.assertTrue(res["ok"])
            self.assertEqual(nim.extract_json(res["content"]), {"overall_quality": 8.1})
            self.assertNotIn(secret, json.dumps(res))
            self.assertNotIn(_FAKE_NV_PREFIX, json.dumps(res))

        # 2. Mock network failure -> error payload must never contain the API key
        with mock.patch("urllib.request.urlopen", side_effect=OSError("network offline")):
            err = client.chat_completions(nim.DEFAULT_ARCHITECT_MODEL, [{"role": "user", "content": "hi"}])
            self.assertFalse(err["ok"])
            self.assertNotIn(secret, json.dumps(err))
            self.assertNotIn(_FAKE_NV_PREFIX, json.dumps(err))

        # 3. Missing key fails cleanly offline without calling urlopen
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": ""}, clear=False):
                c_none = nim.NvidiaNIMClient(env_path=Path(td) / "missing.env", min_interval_sec=0.0)
                with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network")):
                    res_none = c_none.chat_completions(nim.DEFAULT_ARCHITECT_MODEL, [{"role": "user", "content": "hi"}])
                self.assertFalse(res_none["ok"])


class TestV12PrePublishSecurityAndLiveBackend(unittest.TestCase):
    """Verify v12 secret-leak blocker and Live Studio offline-safe NIM routes."""

    def test_pre_publish_audit_blocks_nvidia_key_and_dotenv(self) -> None:
        import eval.pre_publish_audit as ppa

        self.assertIn(_FAKE_NV_PREFIX, ppa.FORBIDDEN_STRINGS)
        self.assertTrue(
            any(pat.search(".env") for pat in ppa.FORBIDDEN_FILE_PATTERNS),
            "FORBIDDEN_FILE_PATTERNS must block .env",
        )
        self.assertTrue(
            any(pat.search("subdir/.env.local") for pat in ppa.FORBIDDEN_FILE_PATTERNS),
            "FORBIDDEN_FILE_PATTERNS must block .env.*",
        )

    def test_live_backend_v12_status_providers_and_vlm_critique_guards(self) -> None:
        from studio.live_backend import LiveStudioBackend

        backend = LiveStudioBackend()

        # 1. Status reports v12+ / E01-E32+ with zero secret chars
        st = backend.get_status()
        ver_num = float(str(st.get("version", "v0")).lstrip("v"))
        ms_end = int(str(st.get("milestones", "E01-E00")).split("-E")[-1])
        self.assertGreaterEqual(ver_num, 12.0)
        self.assertGreaterEqual(ms_end, 32)
        self.assertNotIn(_FAKE_NV_PREFIX, json.dumps(st))

        # 2. Providers expose nvidia_omni_30b and nvidia_nim capability dict with zero secret chars
        pr = backend.get_providers()
        asr_ids = [p["provider_id"] for p in pr["registries"]["ASR"]["providers"]]
        self.assertIn("nvidia_omni_30b", asr_ids)
        nim_meta = pr.get("nvidia_nim")
        self.assertIsInstance(nim_meta, dict)
        self.assertIn("available", nim_meta)
        self.assertNotIn(_FAKE_NV_PREFIX, json.dumps(pr))

        # 3. Path traversal & absolute paths strictly rejected with HTTP 400
        for bad_path in ("../.env", "/etc/passwd", "results/../../.env", "src/providers/nvidia_nim.py"):
            with self.subTest(bad_path=bad_path):
                payload, code = backend.vlm_critique(image_rel_path=bad_path)
                self.assertEqual(code, 400)
                self.assertFalse(payload.get("ok"))
                self.assertNotIn(_FAKE_NV_PREFIX, json.dumps(payload))

        # 4. Valid path returns offline-safe HTTP 503 when NVIDIA_API_KEY is absent (zero network!)
        sample_img = "web/assets/figures/e30_e32_v12_nvidia_nim_suite.png"
        if (ROOT / sample_img).is_file():
            with mock.patch("providers.nvidia_nim.is_available", return_value=False):
                with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network")):
                    payload, code = backend.vlm_critique(image_rel_path=sample_img, prompt="test")
            self.assertEqual(code, 503)
            self.assertFalse(payload.get("ok"))
            self.assertTrue(payload.get("offline_safe"))


class TestV12MetricsParityE30ToE32(unittest.TestCase):
    """Verify `results/metrics.json` matches verbatim E30, E31, and E32 findings."""

    def test_metrics_json_matches_e30_e31_and_e32(self) -> None:
        metrics_p = RESULTS / "metrics.json"
        if not metrics_p.is_file():
            self.skipTest("results/metrics.json missing")
        m = json.loads(metrics_p.read_text(encoding="utf-8"))

        # E30: 8/8 blind A/B, SigLIP rho=0.7724, F26 logged, 0 Colab Units
        e30 = m["E30_120b_vlm_blind_judge"]
        self.assertEqual(e30["colab_units_used"], 0.0)
        self.assertEqual(e30["ab_summary"]["prior_alignment_count"], 8)
        self.assertEqual(e30["ab_summary"]["total_pairs"], 8)
        self.assertAlmostEqual(e30["correlation_vs_recorded_qa"]["siglip_quality_margin_vs_recorded"]["spearman_rho"], 0.7724, places=4)
        self.assertEqual(e30["nim_vision_endpoint_audit_f26"]["finding_id"], "F26")
        self.assertEqual(e30["nim_vision_endpoint_audit_f26"]["image_url_http_status"], 503)

        # Cross-check verbatim parity with E30 source file
        e30_src = json.loads((RESULTS / "e30_vlm_blind_judge" / "e30_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(
            e30["correlation_vs_recorded_qa"]["nim120b_auditor"]["mean_bias_judge_minus_recorded"],
            e30_src["correlation_vs_recorded_qa"]["nim120b_auditor"]["mean_bias_judge_minus_recorded"],
        )

        # E31: Local WePM-4B-WiSE25 beats 7.5x Cloud 30B; WiSE45 beats 30x Cloud 120B on Recolor; E21b & F25
        e31 = m["E31_local_vs_cloud_frontier_pareto"]
        self.assertEqual(e31["colab_units_used"], 0)
        by_name = {row["short_name"]: row for row in e31["benchmark_a_e11_50"]["models"]}
        self.assertAlmostEqual(by_name["WePM-4B-WiSE25 (Local)"]["combined_mean"], 0.8757, places=4)
        self.assertAlmostEqual(by_name["Nemotron-3.5-30B (Cloud)"]["combined_mean"], 0.8364, places=4)
        self.assertGreater(
            by_name["WePM-4B-WiSE25 (Local)"]["combined_mean"],
            by_name["Nemotron-3.5-30B (Cloud)"]["combined_mean"],
        )
        self.assertAlmostEqual(by_name["WePM-4B-WiSE45 (Local)"]["task_b_r_recolor"], 0.9542, places=4)
        self.assertAlmostEqual(by_name["Nemotron-3.5-120B (Cloud)"]["task_b_r_recolor"], 0.9299, places=4)
        self.assertGreater(
            by_name["WePM-4B-WiSE45 (Local)"]["task_b_r_recolor"],
            by_name["Nemotron-3.5-120B (Cloud)"]["task_b_r_recolor"],
        )

        # Benchmark B1 (F25) + B2 (E21b 4.17% / 7.04%)
        b1 = e31["benchmark_b1_omni_audio_probe"]
        self.assertFalse(b1["audio_transcription_supported_on_hosted_nim"])
        self.assertEqual(b1["english_u17_cer"], 0.0)
        self.assertEqual(b1["thai_u01_cer"], 1.0)
        b2 = e31["benchmark_b2_postcorrector"]
        self.assertAlmostEqual(b2["openthaiv21_mlx"]["local_e21b_0_04ms"]["mean_cer_nospace"], 0.0417, places=4)
        self.assertAlmostEqual(b2["poopey_asr"]["local_e21b_0_04ms"]["mean_cer_nospace"], 0.0704, places=4)

        # E32: Opt-in NIM studio metadata + zero Colab units
        e32 = m["E32_optin_nvidia_nim_studio"]
        self.assertEqual(e32["colab_units_used"], 0.0)
        self.assertEqual(e32["active_colab_assignments"], 0)
        self.assertEqual(e32["registered_asr_provider"], "nvidia_omni_30b")


if __name__ == "__main__":
    unittest.main()
