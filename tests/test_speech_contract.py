"""Contract, hot-swap, offline error-handling & E21 artifact tests (`src/speech/`)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest import mock

from tests._common import RESULTS, module_delivered


@unittest.skipUnless(
    module_delivered("src/speech/__init__.py"),
    "Awaiting @speech-track delivery of src/speech/",
)
class TestSpeechContractsAndPipeline(unittest.TestCase):
    """Verify SpeechASRProvider/SpeechTTSProvider hot-swap, audio->router bridge, and offline error handling."""

    def test_speech_package_registers_expected_providers_without_gpu(self) -> None:
        import speech
        from contracts.speech import ASR_REGISTRY, TTS_REGISTRY

        self.assertIsNotNone(speech)
        for pid in ("openthaiv21_mlx", "openthaiv21_offline", "poopey_asr", "mlx_whisper_turbo", "thonburian_whisper", "http_webhook", "teammate_plugin"):
            self.assertIn(pid, ASR_REGISTRY)
        for pid in ("macos_say", "mms_tts_tha", "f5_tts_thai", "http_webhook_tts", "teammate_plugin_tts"):
            self.assertIn(pid, TTS_REGISTRY)

        meta = speech.list_speech_providers(check_availability=False)
        self.assertEqual(meta["asr_env_var"], "POCKET3D_ASR_PROVIDER")
        self.assertEqual(meta["tts_env_var"], "POCKET3D_TTS_PROVIDER")
        self.assertGreaterEqual(len(meta["asr_providers"]), 7)
        self.assertGreaterEqual(len(meta["tts_providers"]), 5)

    def test_voice_intent_classifier_and_status_feedback(self) -> None:
        from speech.voice_to_3d_bridge import classify_voice_intent, format_status_feedback

        self.assertEqual(classify_voice_intent("สร้างรถเวสป้าสีเขียวมิ้นต์")["intent"], "create_3d")
        self.assertEqual(classify_voice_intent("เปลี่ยนสีตัวรถเป็นสีแดงเฟอร์รารี")["intent"], "recolor_edit")
        self.assertEqual(classify_voice_intent("ห้องเรียนแบบไอโซเมตริกมีกระดานดำ")["intent"], "scene_room")
        self.assertEqual(classify_voice_intent("Build a cozy isometric study room")["intent"], "scene_room")
        self.assertEqual(classify_voice_intent("   ")["intent"], "unknown")

        fb_th = format_status_feedback("สร้างรถเวสป้า", "create_3d", "text_to_mesh", language="th")
        fb_en = format_status_feedback("create a vespa", "create_3d", "text_to_mesh", language="en")
        self.assertIn("พ็อกเก็ตสามดี", fb_th)
        self.assertIn("Pocket3D", fb_en)

    def test_mock_asr_and_tts_hotswap_through_voice_to_3d_bridge(self) -> None:
        from contracts.speech import (
            ASR_REGISTRY,
            TTS_REGISTRY,
            SpeechSynthesisResult,
            SpeechTranscriptionResult,
        )
        from speech.voice_to_3d_bridge import VoiceTo3DBridge, synthesize_status_wav, transcribe_audio_bytes

        class _MockTeammateASR:
            provider_id = "unit_test_mock_asr"

            def is_available(self) -> bool:
                return True

            def transcribe(self, audio_path: str | Path, *, language: str = "auto", **kwargs: Any) -> SpeechTranscriptionResult:
                name = Path(audio_path).name
                txt = "ออกแบบโต๊ะไม้โอ๊คยาว 150 เซนติเมตร" if "desk" in name else "สร้างรถเวสป้าสีเขียวมิ้นต์"
                return SpeechTranscriptionResult(text=txt, language="th", provider_id=self.provider_id, duration_sec=2.0)

        class _MockTeammateTTS:
            provider_id = "unit_test_mock_tts"

            def is_available(self) -> bool:
                return True

            def synthesize(
                self, text: str, output_path: str | Path, *, language: str = "th", voice: str | None = None, **kwargs: Any
            ) -> SpeechSynthesisResult:
                out = Path(output_path)
                with wave.open(str(out), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b"\x00\x10" * 160)
                return SpeechSynthesisResult(
                    audio_path=str(out), text=text, language=language, provider_id=self.provider_id, sample_rate=16000, duration_sec=0.01
                )

        ASR_REGISTRY.register("unit_test_mock_asr", _MockTeammateASR, priority=1)
        TTS_REGISTRY.register("unit_test_mock_tts", _MockTeammateTTS, priority=1)
        try:
            with mock.patch.dict(
                os.environ,
                {"POCKET3D_ASR_PROVIDER": "unit_test_mock_asr", "POCKET3D_TTS_PROVIDER": "unit_test_mock_tts"},
            ):
                with tempfile.TemporaryDirectory() as td:
                    vespa_wav = Path(td) / "vespa.wav"
                    desk_wav = Path(td) / "desk.wav"
                    vespa_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
                    desk_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

                    bridge = VoiceTo3DBridge()
                    r_vespa = bridge.run_voice_to_blueprint(vespa_wav, use_wepm=False, speak_feedback=True, feedback_wav_path=Path(td) / "fb.wav")
                    self.assertEqual(r_vespa["status"], "ok")
                    self.assertEqual(r_vespa["route"], "text_to_mesh")
                    self.assertEqual(r_vespa["tts_feedback"]["status"], "ok")

                    r_desk = bridge.run_voice_to_blueprint(desk_wav, use_wepm=False, speak_feedback=False)
                    self.assertEqual(r_desk["status"], "ok")
                    self.assertEqual(r_desk["route"], "parametric_cad")

                # Wave 2 FastAPI helpers work cleanly with env-swapped providers
                tr = transcribe_audio_bytes(b"RIFF\x24\x00\x00\x00WAVE", filename="vespa.wav")
                self.assertTrue(tr["ok"])
                self.assertEqual(tr["provider_id"], "unit_test_mock_asr")
                self.assertEqual(tr["intent"]["intent"], "create_3d")

                tts = synthesize_status_wav("สร้างเสร็จแล้วครับ", language="th", include_base64=True)
                self.assertTrue(tts["ok"])
                self.assertTrue(len(tts.get("audio_base64") or "") > 16)
        finally:
            ASR_REGISTRY.unregister("unit_test_mock_asr")
            TTS_REGISTRY.unregister("unit_test_mock_tts")

    def test_offline_empty_and_missing_audio_handled_cleanly(self) -> None:
        from speech.asr_providers import PoopeyASRProvider
        from speech.voice_to_3d_bridge import transcribe_audio_bytes

        res_empty = transcribe_audio_bytes(b"")
        self.assertFalse(res_empty["ok"])
        self.assertEqual(res_empty["status"], "failed")
        self.assertTrue(res_empty.get("error"))

        res_missing = PoopeyASRProvider().transcribe("/tmp/definitely_missing_pocket3d_audio.wav")
        self.assertEqual(res_missing.status, "failed")
        self.assertTrue(res_missing.is_valid(), f"Failed contract should still pass schema validation: {res_missing.validate()}")

    def test_e21_benchmark_artifacts_and_metrics_present(self) -> None:
        m_path = RESULTS / "e21_speech" / "e21_metrics.json"
        if not m_path.is_file():
            self.skipTest("results/e21_speech/e21_metrics.json not yet generated")
        data = json.loads(m_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("colab_units_used"), 0)
        self.assertTrue(data["teammate_hotswap_verification"]["http_webhook_swap_ok"])
        self.assertTrue(data["teammate_hotswap_verification"]["teammate_cli_plugin_ok"])
        self.assertEqual(data["voice_to_3d_bridge"]["all20_intent_hits"], "20/20")
        self.assertEqual(data["voice_to_3d_bridge"]["bridge10_route_accuracy_pct"], 100.0)
        self.assertEqual(len(list((RESULTS / "e21_speech" / "bench_audio").glob("*.wav"))), 20)

    def test_multimodal_e2e_cli_and_three_verified_traces(self) -> None:
        if not module_delivered("src/studio/multimodal_e2e_cli.py"):
            self.skipTest("multimodal_e2e_cli.py not yet delivered")
        import studio.multimodal_e2e_cli as cli

        self.assertTrue(callable(getattr(cli, "run_multimodal_e2e", None)))
        summary_p = RESULTS / "v10_multimodal_e2e" / "v10_e2e_summary.json"
        if not summary_p.is_file():
            self.skipTest("v10_e2e_summary.json not yet generated")
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        self.assertTrue(summary.get("all_3_passed"))
        self.assertEqual(len(summary.get("traces", {})), 3)
        for name, tr in summary["traces"].items():
            with self.subTest(trace=name):
                self.assertTrue(tr["ok"])
                self.assertTrue(tr["validations_clean"])
                self.assertTrue(tr["missing_files_clean"])

    def test_e21b_thai_3d_postprocessor_and_botanical_anti_regression(self) -> None:
        if not module_delivered("src/speech/thai_3d_postprocessor.py"):
            self.skipTest("src/speech/thai_3d_postprocessor.py not yet delivered")
        from speech.thai_3d_postprocessor import postprocess_3d_transcript

        # 1. Thai spoken numbers + F21 minimal pair disambiguation
        res = postprocess_3d_transcript("ออกแบบต้นไม้โอ๊กยาวหนึ่งร้อยห้าสิบเซนติเมตร")
        self.assertTrue(res.changed)
        self.assertIn("150", res.corrected_text)
        self.assertIn("โต๊ะไม้โอ๊ค", res.corrected_text)

        # 2. Botanical & idiom anti-regression guard (0 false rewrites)
        for prompt in (
            "สร้างต้นไม้โอ๊กใหญ่ใบเขียวชอุ่มในกระถาง",
            "ต้นกระบองเพชรในกระถางดินเผาสูง 30 เซนติเมตร",
            "สร้างต้นไม้ใหญ่สูง 2 เมตรสำหรับฉากสวน",
            "สร้างหูฟัง AirPods สีขาวพร้อมเคสชาร์จ",
            "สร้างพัดลมตั้งโต๊ะสีขาวแบบสามใบพัด",
            "สร้างรถตุ๊กตุ๊กสามล้อไทยสีน้ำเงิน",
            "ต้นไม้ปลอมสีเขียวสูง 150 เซนติเมตรในกระถาง",
        ):
            with self.subTest(prompt=prompt):
                out = postprocess_3d_transcript(prompt)
                self.assertEqual(out.corrected_text, prompt, f"False rewrite: {out.edits}")

    def test_e26_robustness_bench_and_3turn_voice_dialogue_session(self) -> None:
        if not module_delivered("src/speech/voice_dialogue_session.py"):
            self.skipTest("src/speech/voice_dialogue_session.py not yet delivered")
        import speech.robustness_bench as rb
        import speech.voice_dialogue_session as vds

        self.assertIsNotNone(rb)
        self.assertTrue(hasattr(vds, "VoiceDialogueSession"))

        e26_dir = RESULTS / "e26_speech_robustness"
        rec_p = e26_dir / "voice_dialogue_vespa" / "dialogue_session_receipt.json"
        if not rec_p.is_file():
            self.skipTest("E26 dialogue_session_receipt.json not yet generated")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertTrue(rec.get("all_turns_ok"))
        self.assertEqual(rec.get("turn_count"), 3)

        m_p = e26_dir / "e26_metrics.json"
        if m_p.is_file():
            m = json.loads(m_p.read_text(encoding="utf-8"))
            self.assertEqual(m.get("colab_units_used"), 0)

    def test_e21d_field_mic_bench_preflight_and_replay_report(self) -> None:
        if not module_delivered("src/speech/field_mic_bench.py"):
            self.skipTest("src/speech/field_mic_bench.py not yet delivered")
        import math
        import struct
        import tempfile
        import wave

        import speech.field_mic_bench as fmb

        self.assertEqual(len(fmb.FIELD_PROMPTS_12), 12)
        langs = {p["lang"] for p in fmb.FIELD_PROMPTS_12}
        self.assertTrue({"th", "isan", "mixed", "en"}.issubset(langs))

        def _mkwav(path: Path, samples: list[int], sr: int = 16000) -> None:
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_short = d / "short.wav"
            _mkwav(p_short, [int(8000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(3200)])
            r_short = fmb.audio_preflight_check(p_short)
            self.assertFalse(r_short.passed)
            self.assertIn("TOO_SHORT", r_short.flags)

            p_quiet = d / "quiet.wav"
            _mkwav(p_quiet, [10 if i % 2 else -10 for i in range(32000)])
            r_quiet = fmb.audio_preflight_check(p_quiet)
            self.assertFalse(r_quiet.passed)
            self.assertIn("TOO_QUIET", r_quiet.flags)

            p_clip = d / "clip.wav"
            _mkwav(p_clip, [32767 if (i // 20) % 2 else -32768 for i in range(32000)])
            r_clip = fmb.audio_preflight_check(p_clip)
            self.assertFalse(r_clip.passed)
            self.assertIn("CLIPPED", r_clip.flags)

            p_clean = d / "clean.wav"
            amps = [5 if i % 2 else -5 for i in range(8000)]
            amps += [int(6000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(24000)]
            amps += [5 if i % 2 else -5 for i in range(8000)]
            _mkwav(p_clean, amps)
            r_clean = fmb.audio_preflight_check(p_clean)
            self.assertTrue(r_clean.passed)
            self.assertEqual(r_clean.flags, [])

        rep_p = RESULTS / "v11_field_mic_bench" / "field_bench_report.json"
        if rep_p.is_file():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["preflight_summary"]["passed"], 12)
            poopey = rep["engines"]["poopey_asr"]
            self.assertLess(poopey["postprocessed"]["mean_cer_nospace"], poopey["raw"]["mean_cer_nospace"])
            self.assertEqual(poopey["postprocessed"]["route_accuracy_pct"], 100.0)
            self.assertTrue((RESULTS / "v11_field_mic_bench" / "field_bench_summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
