"""Offline unit tests for Pocket3D v13.5 (E35 Cloud 3D Frontier + E36 WePM-4B-3D-Critic).

100% offline, zero network calls, zero eager MLX/PyTorch/Blender loads.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path("/Volumes/A/AI Workshop II")
SRC = ROOT / "src"
RESULTS = ROOT / "results"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TestV135Visual3DCriticOffline(unittest.TestCase):
    """Verify E36 `local_vlm.visual_3d_critic` schema, parsing, closed-loop repair, and zero-eager imports."""

    def test_zero_eager_gpu_imports_in_visual_3d_critic(self) -> None:
        before_mlx = "mlx" in sys.modules
        before_torch = "torch" in sys.modules
        import importlib
        import local_vlm.visual_3d_critic as vc

        importlib.reload(vc)
        if not before_mlx:
            self.assertNotIn("mlx", sys.modules, "visual_3d_critic must not eagerly import mlx")
        if not before_torch:
            self.assertNotIn("torch", sys.modules, "visual_3d_critic must not eagerly import torch")

    def test_parse_validate_and_closed_loop_patch_all_6_classes(self) -> None:
        from local_vlm.visual_3d_critic import (
            VALID_DEFECT_CLASSES,
            VALID_REPAIR_ACTIONS,
            parse_critic_json,
            recommend_closed_loop_patch,
            validate_critic_payload,
        )

        # Strip <think> blocks and markdown fences cleanly
        raw = (
            "<think>inspecting speculars</think>\n```json\n"
            '{"overall_score": 11.5, "geometry_score": 8.2, "pbr_score": 8.8, "cleanliness_score": 0.2, '
            '"defect_class": "clean_pbr_hero", "repair_action": "accept", "verdict": "Crisp PBR hero."}\n```'
        )
        parsed = parse_critic_json(raw)
        ok, norm = validate_critic_payload(parsed)
        self.assertTrue(ok)
        self.assertEqual(norm["overall_score"], 10.0)
        self.assertEqual(norm["cleanliness_score"], 1.0)
        self.assertEqual(norm["defect_class"], "clean_pbr_hero")

        # Reject invalid defect class or missing score
        ok_bad, _ = validate_critic_payload({"overall_score": 7.0, "defect_class": "made_up", "repair_action": "accept"})
        self.assertFalse(ok_bad)
        self.assertEqual(parse_critic_json("no braces here"), {})

        # Verify all 6 defect classes & repair actions map to concrete closed-loop repair patches
        self.assertEqual(len(VALID_DEFECT_CLASSES), 6)
        self.assertEqual(len(VALID_REPAIR_ACTIONS), 6)
        for act in VALID_REPAIR_ACTIONS:
            patch = recommend_closed_loop_patch({"repair_action": act})
            self.assertIn("needs_repair", patch)
            self.assertIn("pipeline_patch", patch)
            if act == "accept":
                self.assertFalse(patch["needs_repair"])
                self.assertEqual(patch["pipeline_patch"], {})
            else:
                self.assertTrue(patch["needs_repair"])
                self.assertTrue(len(patch["pipeline_patch"]) >= 1)

    def test_e36_dataset_zero_object_leakage(self) -> None:
        man_p = RESULTS / "e36_wepm_3d_critic" / "bundle_stage" / "data" / "manifest.json"
        if not man_p.is_file():
            self.skipTest("E36 local bundle manifest not present on disk")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        tr = set(man.get("train_objects") or [])
        ev = set(man.get("eval_objects") or [])
        self.assertTrue(man.get("zero_leakage_verified"))
        self.assertGreaterEqual(len(tr), 20)
        self.assertGreaterEqual(len(ev), 5)
        self.assertEqual(tr & ev, set(), f"Data leakage detected between train and eval objects: {tr & ev}")


class TestV135LiveStudioAndMetricsParity(unittest.TestCase):
    """Verify Live Studio v13.5 local critic integration and verbatim E35/E36 metrics parity."""

    def test_live_backend_v135_status_providers_and_local_critic_mode(self) -> None:
        from studio.live_backend import LiveStudioBackend

        backend = LiveStudioBackend()
        st = backend.get_status()
        self.assertEqual(st.get("version"), "v13.5")
        self.assertEqual(st.get("milestones"), "E01-E36")
        self.assertIsInstance(st.get("local_3d_critic_available"), bool)

        pr = backend.get_providers()
        self.assertEqual(pr.get("version"), "v13.5")
        self.assertEqual(pr.get("milestones"), "E01-E36")
        self.assertIsInstance(pr.get("local_3d_critic_available"), bool)

        # Offline mock test of mode="local" without launching MLX subprocess
        sample_img = "web/assets/figures/e36_critic_ablation_suite.png"
        if (ROOT / sample_img).is_file():
            fake_json = json.dumps(
                {
                    "ok": True,
                    "latency_ms": 9633.5,
                    "peak_memory_gib": 3.907,
                    "parsed": {
                        "overall_score": 8.8,
                        "geometry_score": 8.9,
                        "pbr_score": 8.7,
                        "cleanliness_score": 8.8,
                        "defect_class": "clean_pbr_hero",
                        "repair_action": "accept",
                        "verdict": "Clean hero PBR asset.",
                    },
                    "closed_loop_repair": {"needs_repair": False, "pipeline_patch": {}, "note": "OK"},
                }
            )
            fake_proc = mock.MagicMock(returncode=0, stdout=fake_json, stderr="")
            with (
                mock.patch("local_vlm.visual_3d_critic.is_critic_model_available", return_value=True),
                mock.patch("subprocess.run", return_value=fake_proc),
            ):
                payload, code = backend.vlm_critique(image_rel_path=sample_img, mode="local")
            self.assertEqual(code, 200)
            self.assertTrue(payload.get("ok"))
            self.assertEqual(payload.get("mode"), "local_wepm4b_3d_critic_mlx")
            self.assertEqual(payload.get("defect_class"), "clean_pbr_hero")

            # Missing weights returns clean offline-safe HTTP 503
            with mock.patch("local_vlm.visual_3d_critic.is_critic_model_available", return_value=False):
                payload_503, code_503 = backend.vlm_critique(image_rel_path=sample_img, mode="local")
            self.assertEqual(code_503, 503)
            self.assertFalse(payload_503.get("ok"))
            self.assertTrue(payload_503.get("offline_safe"))

    def test_metrics_json_matches_e35_and_e36(self) -> None:
        metrics_p = RESULTS / "metrics.json"
        m = json.loads(metrics_p.read_text(encoding="utf-8"))

        e35 = m["E35_colab_frontier_hi3dgen_and_partcrafter1024"]
        self.assertEqual(e35["hi3dgen_gate_pass"], "4/4")
        self.assertEqual(e35["partcrafter1024_gate_pass"], "3/3")
        self.assertTrue(e35["partcrafter1024_objects"]["vespa"]["f22_resolved"])
        self.assertFalse(e35["partcrafter1024_objects"]["robot"]["f22_resolved"])
        self.assertFalse(e35["partcrafter1024_objects"]["pcb"]["f22_resolved"])
        self.assertTrue((ROOT / e35["figure_rel_path"]).is_file())

        e36 = m["E36_wepm4b_3d_visual_critic_lora"]
        self.assertEqual(e36["n_heldout_eval"], 40)
        self.assertEqual(e36["zero_object_leakage_overlap"], 0)
        self.assertEqual(e36["best_model_tag"], "critic_wise75")
        self.assertAlmostEqual(e36["best_spearman_rho"], 0.5006, places=4)
        self.assertAlmostEqual(e36["best_pearson_r"], 0.7250, places=4)
        self.assertEqual(e36["best_defect_recall"], "19/19 (100.0%)")
        self.assertEqual(e36["finding_id"], "F29")
        self.assertTrue((ROOT / e36["figure_rel_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
