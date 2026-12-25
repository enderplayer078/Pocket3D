"""Comprehensive contract, schema, serialization, and hot-swap provider registry tests (`src/contracts/`)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from tests._common import module_delivered


@unittest.skipUnless(
    module_delivered("src/contracts/__init__.py"),
    "Awaiting @track-a-3d delivery of src/contracts/",
)
class TestContractsAndProviderRegistry(unittest.TestCase):
    """Verify stdlib-only contracts, JSON schemas, semantic validation, and ProviderRegistry hot-swap."""

    def test_top_level_exports_and_schemas(self) -> None:
        import contracts

        self.assertEqual(contracts.CONTRACT_VERSION, "1.0")
        self.assertEqual(set(contracts.REGISTRIES.keys()), {"asr", "tts", "mesh3d", "rig", "scene"})
        for schema_name, schema in contracts.ALL_SCHEMAS.items():
            with self.subTest(schema=schema_name):
                self.assertEqual(schema.get("$schema"), "https://json-schema.org/draft/2020-12/schema")
                self.assertEqual(schema.get("type"), "object")
                self.assertIn("properties", schema)
                self.assertIn("required", schema)

    def test_speech_contracts_roundtrip_and_validation(self) -> None:
        from contracts.speech import SpeechSegment, SpeechSynthesisResult, SpeechTranscriptionResult

        tr = SpeechTranscriptionResult(
            text="สร้างรถเวสป้าสีเขียวมิ้นต์",
            language="th",
            provider_id="mock_asr",
            confidence=0.94,
            duration_sec=2.4,
            latency_ms=180.5,
            segments=[SpeechSegment(start_sec=0.0, end_sec=2.4, text="สร้างรถเวสป้าสีเขียวมิ้นต์", confidence=0.94)],
            extra={"source": "unit_test"},
        )
        self.assertTrue(tr.is_valid(), f"Unexpected validation errors: {tr.validate()}")

        # Unknown future v11 keys must round-trip into .extra without breaking v10 consumers
        raw = tr.to_dict()
        raw["v11_speaker_diarization"] = "spk_0"
        rebuilt = SpeechTranscriptionResult.from_dict(raw)
        self.assertEqual(rebuilt.text, tr.text)
        self.assertEqual(len(rebuilt.segments), 1)
        self.assertIsInstance(rebuilt.segments[0], SpeechSegment)
        self.assertEqual(rebuilt.extra.get("v11_speaker_diarization"), "spk_0")

        with self.assertRaises(ValueError):
            SpeechTranscriptionResult.from_dict(raw, strict=True)

        # Semantic errors caught
        bad_tr = SpeechTranscriptionResult(text="   ", status="ok", confidence=1.5, duration_sec=-1.0)
        errs = bad_tr.validate()
        self.assertTrue(any("non-empty transcript" in e for e in errs))
        self.assertTrue(any("confidence" in e for e in errs))
        self.assertTrue(any("duration_sec" in e for e in errs))

        bad_tts = SpeechSynthesisResult(audio_path=None, text="สวัสดี", status="failed", error=None, sample_rate=0)
        tts_errs = bad_tts.validate()
        self.assertTrue(any("status=failed" in e for e in tts_errs))
        self.assertTrue(any("sample_rate" in e for e in tts_errs))

    def test_mesh3d_contract_save_load_and_numpy_coercion(self) -> None:
        from contracts.mesh3d import CanonicalPose, Mesh3DArtifact, Mesh3DRequest, PBRMapSet, PartManifestEntry

        req = Mesh3DRequest(prompt="แผงวงจร PCB สีเขียว", delight_mode="auto")
        self.assertTrue(req.is_valid(), req.validate())

        bad_req = Mesh3DRequest(prompt="   ", img_size=0, steps=-1)
        self.assertFalse(bad_req.is_valid())

        with tempfile.TemporaryDirectory() as td:
            glb_p = Path(td) / "pcb.glb"
            glb_p.write_bytes(b"glTF")
            json_p = Path(td) / "artifact.json"

            art = Mesh3DArtifact(
                item_id="pcb_01",
                backbone_id="hunyuan3d-2.0-turbo",
                glb_path=glb_p,  # Path -> str coercion in __post_init__
                parts_manifest=[
                    PartManifestEntry(part_id="p0", label="board", face_count=12000, mean_metallic=0.12),
                ],
                pbr_maps=PBRMapSet(delight_mode="neural", mean_metallic=0.18, mean_roughness=0.41),
                canonical_pose=CanonicalPose(bbox_min=[-0.2, 0.0, -0.15], bbox_max=[0.2, 0.05, 0.15]),
                metrics={"score": np.float32(9.1), "faces": np.int64(12000)},
            )
            self.assertIsInstance(art.glb_path, str)
            self.assertTrue(art.is_valid(), art.validate())
            self.assertEqual(art.missing_files(), [])

            art.save_json(json_p)
            loaded = Mesh3DArtifact.load_json(json_p)
            self.assertEqual(loaded.item_id, "pcb_01")
            self.assertEqual(loaded.pbr_maps.delight_mode, "neural")
            self.assertEqual(len(loaded.parts_manifest), 1)
            self.assertAlmostEqual(loaded.metrics["score"], 9.1, places=2)

            # Invalid bbox_min > bbox_max caught
            bad_pose = CanonicalPose(bbox_min=[1.0, 0.0, 0.0], bbox_max=[0.0, 1.0, 1.0])
            self.assertFalse(bad_pose.is_valid())

    def test_rigging_and_scene_semantic_guards(self) -> None:
        from contracts.rigging import RigAnimationClip, RigArtifact, RigJoint, RigRequest
        from contracts.scene import PlacedSceneObject, RoomSceneArtifact, RoomSceneRequest

        req = RigRequest(input_glb="/tmp/hero.glb", skeleton_type="humanoid", animations=["idle", "walk"])
        self.assertTrue(req.is_valid(), req.validate())

        valid_rig = RigArtifact(
            input_glb="/tmp/hero.glb",
            rigged_glb="/tmp/hero_rig.glb",
            skeleton_type="humanoid",
            joints=[
                RigJoint(name="hips", parent=None, head=[0.0, 0.9, 0.0], tail=[0.0, 1.0, 0.0]),
                RigJoint(name="spine", parent="hips", head=[0.0, 1.0, 0.0], tail=[0.0, 1.25, 0.0]),
            ],
            animations=[RigAnimationClip(name="walk", duration_sec=1.2, fps=30.0, frame_count=36)],
            provider_id="local_bpy_humanoid",
        )
        self.assertTrue(valid_rig.is_valid(), valid_rig.validate())

        # Unknown parent joint + zero duration animation must fail validation
        bad_rig = RigArtifact(
            input_glb="/tmp/hero.glb",
            rigged_glb="/tmp/hero_rig.glb",
            skeleton_type="humanoid",
            joints=[RigJoint(name="spine", parent="missing_hips")],
            animations=[RigAnimationClip(name="static", duration_sec=0.0, fps=30.0)],
            provider_id="bad_rig",
        )
        rig_errs = bad_rig.validate()
        self.assertTrue(any("unknown parent" in e for e in rig_errs))
        self.assertTrue(any("duration_sec" in e for e in rig_errs))

        # Scene claims collision_free=True while an object has collision_free=False -> caught!
        scene_req = RoomSceneRequest(prompt="cozy classroom", theme="classroom", samples=32)
        self.assertTrue(scene_req.is_valid(), scene_req.validate())

        inconsistent_scene = RoomSceneArtifact(
            scene_glb="/tmp/room.glb",
            objects_placed=[PlacedSceneObject(object_id="d1", name="desk", collision_free=False)],
            collision_free=True,
            orientation_verified=True,
            provider_id="room_v2",
        )
        sc_errs = inconsistent_scene.validate()
        self.assertTrue(any("collision_free=True" in e for e in sc_errs))

    def test_provider_registry_hotswap_env_priority_and_fallback(self) -> None:
        from contracts.registry import ProviderNotFoundError, ProviderRegistry
        from contracts.speech import SpeechASRProvider, SpeechTranscriptionResult

        class _PrimaryASR:
            provider_id = "openthaiv2"

            def is_available(self) -> bool:
                return True

            def transcribe(self, audio_path, *, language="auto", **kwargs):
                return SpeechTranscriptionResult(text="primary", language=language, provider_id=self.provider_id)

        class _TeammateASR:
            provider_id = "teammate_lora"

            def is_available(self) -> bool:
                return True

            def transcribe(self, audio_path, *, language="auto", **kwargs):
                return SpeechTranscriptionResult(text="teammate", language=language, provider_id=self.provider_id)

        class _OfflineUnavailableASR:
            provider_id = "gated_asr"

            def is_available(self) -> bool:
                return False

            def transcribe(self, audio_path, *, language="auto", **kwargs):
                raise RuntimeError("weights missing")

        class _BrokenProtocolProvider:
            provider_id = "not_an_asr"

        reg = ProviderRegistry("asr_test", SpeechASRProvider)
        reg.register("primary", _PrimaryASR, default=True, priority=10, description="Local default")
        reg.register("teammate", _TeammateASR, priority=5, description="Teammate drop-in")
        reg.register("gated", _OfflineUnavailableASR, priority=99, description="Gated model")
        reg.register("broken", _BrokenProtocolProvider, priority=1)

        # 1. Default wins when no arg/env set
        got = reg.get()
        self.assertEqual(got.provider_id, "openthaiv2")
        self.assertIsInstance(got, SpeechASRProvider)

        # 2. Env var hot-swaps teammate provider cleanly with ZERO code change!
        with mock.patch.dict(os.environ, {reg.env_var: "teammate"}):
            swapped = reg.get()
            self.assertEqual(swapped.provider_id, "teammate_lora")
            self.assertEqual(swapped.transcribe("a.wav").text, "teammate")

        # 3. Explicit arg overrides env var
        with mock.patch.dict(os.environ, {reg.env_var: "teammate"}):
            explicit = reg.get("primary")
            self.assertEqual(explicit.provider_id, "openthaiv2")

        # 4. Unavailable provider falls back gracefully when fallback=True, raises when fallback=False
        fb = reg.get("gated", fallback=True)
        self.assertEqual(fb.provider_id, "openthaiv2")
        with self.assertRaises(ProviderNotFoundError):
            reg.get("gated", fallback=False)

        # 5. Non-conforming provider fails protocol check and logs load_error
        with self.assertRaises(ProviderNotFoundError):
            reg.get("broken", fallback=False)
        desc_by_id = {d["provider_id"]: d for d in reg.describe()}
        self.assertIn("TypeError", desc_by_id["broken"]["load_error"] or "")

        # 6. Available listing excludes unavailable & broken providers
        self.assertEqual(set(reg.available()), {"primary", "teammate"})

        # 7. JSON-safe describe()
        self.assertTrue(json.dumps(reg.describe()))


if __name__ == "__main__":
    unittest.main()
