"""Offline-safe unit tests for Pocket3D v13.0 Local 3D Quality Frontier (E33 + E34).

Zero live network calls, zero GPU/MPS model loads, zero Colab invocations.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class TestPocket3DV13QualityFrontier(unittest.TestCase):
    def test_zero_eager_gpu_imports(self) -> None:
        """Importing E33/E34 modules in an isolated interpreter must NOT load torch/mlx/bpy."""
        code = (
            "import sys; sys.path.insert(0, '/Volumes/A/AI Workshop II/src'); "
            "import mesh_3d.pbr_v2_bake_engine, mesh_3d.best_of_n_judge, mesh_3d.mv_repaint_360; "
            "bad = [m for m in ('torch', 'mlx', 'bpy', 'diffusers') if m in sys.modules]; "
            "assert not bad, f'Eager heavy imports: {bad}'; print('OK')"
        )
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, f"Isolated import failed: {p.stderr}")
        self.assertIn("OK", p.stdout)

    def test_rnm_blend_normals_identity_and_unit_bounds(self) -> None:
        from mesh_3d.pbr_v2_bake_engine import rnm_blend_normals

        flat = np.zeros((16, 16, 3), dtype=np.uint8)
        flat[:, :, 0] = 128
        flat[:, :, 1] = 128
        flat[:, :, 2] = 255
        out = rnm_blend_normals(flat, flat, detail_strength=0.6)
        self.assertEqual(out.shape, (16, 16, 3))
        self.assertEqual(out.dtype, np.uint8)
        # Blending two flat normals preserves flat +Z normal
        self.assertTrue(np.all(np.abs(out[:, :, 0].astype(int) - 128) <= 2))
        self.assertTrue(np.all(np.abs(out[:, :, 1].astype(int) - 128) <= 2))
        self.assertTrue(np.all(out[:, :, 2] >= 253))

    def test_2d_framing_crop_guard_penalizes_edge_cropped_subject(self) -> None:
        from mesh_3d.best_of_n_judge import _compute_2d_framing_and_sharpness

        with tempfile.TemporaryDirectory() as td:
            # Clean centered subject on light gray background
            clean = np.full((128, 128, 3), 235, dtype=np.uint8)
            clean[32:96, 32:96] = (40, 140, 90)
            p_clean = Path(td) / "clean.png"
            Image.fromarray(clean).save(str(p_clean))

            # Cropped subject overflowing top & left edges while background stays studio gray
            cropped = np.full((128, 128, 3), 235, dtype=np.uint8)
            cropped[0:86, 0:86] = (40, 140, 90)
            p_crop = Path(td) / "crop.png"
            Image.fromarray(cropped).save(str(p_crop))

            m_clean = _compute_2d_framing_and_sharpness(p_clean)
            m_crop = _compute_2d_framing_and_sharpness(p_crop)
            self.assertGreater(m_clean["crop_safety"], 0.95)
            self.assertEqual(m_clean["framing_score"], 1.0)
            self.assertLess(m_crop["crop_safety"], 0.5)

    def test_cielab_anchor_preserves_background_and_palette(self) -> None:
        from mesh_3d.mv_repaint_360 import _anchor_cielab_to_reference

        orig = np.full((64, 64, 3), 240, dtype=np.uint8)
        fg = np.zeros((64, 64), dtype=bool)
        fg[16:48, 16:48] = True
        orig[fg] = (120, 200, 170)  # Mint green

        # Drastically hue-shifted repaint
        shifted = np.full((64, 64, 3), 30, dtype=np.uint8)
        shifted[fg] = (210, 80, 90)  # Reddish drift
        anchored = _anchor_cielab_to_reference(shifted, orig, fg, alpha_anchor=0.8)

        # Background outside mask must remain 100% identical to orig
        self.assertTrue(np.array_equal(anchored[~fg], orig[~fg]))
        # Foreground green channel must recover above red channel (mint restored!)
        self.assertGreater(float(anchored[fg, 1].mean()), float(anchored[fg, 0].mean()))

    def test_asset_quality_gate_reports_occlusion_texture_count(self) -> None:
        from eval.asset_quality_gate import audit_glb

        e33_vespa = ROOT / "results" / "e33_pbr_v2_ao_quad" / "vespa_e33_pbr_v2.glb"
        if e33_vespa.is_file():
            rep = audit_glb(e33_vespa, require_pbr=True)
            self.assertTrue(rep["passed"], f"E33 vespa gate failed: {rep['failures']}")
            self.assertGreater(rep["materials"]["occlusionTexture_count"], 0)

    def test_metrics_json_contains_verbatim_e33_and_e34(self) -> None:
        mpath = ROOT / "results" / "metrics.json"
        data = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertIn("E33_pbr_v2_ao_curvature_neural_normals_quad", data)
        self.assertIn("E34_best_of_n_auto_judge_and_360_repaint", data)
        e33 = data["E33_pbr_v2_ao_curvature_neural_normals_quad"]
        e34 = data["E34_best_of_n_auto_judge_and_360_repaint"]
        self.assertEqual(e33["summary"]["e33_occlusion_pass"], 4)
        self.assertEqual(e33["summary"]["gate_pass_count"], 4)
        self.assertEqual(e33["summary"]["nim120b_e33_wins"], 4)
        self.assertEqual(e34["summary"]["backbone_selections"]["vespa"], "TRELLIS-1.2B_HybridPBR_E28")
        self.assertEqual(e34["summary"]["backbone_selections"]["pcb"], "TripoSG-1.5B_E24PBR")
        self.assertEqual(e34["summary"]["backbone_selections"]["robot"], "TripoSG-1.5B_E24PBR")
        self.assertEqual(e34["summary"]["repaint360_gate_pass"], 3)


if __name__ == "__main__":
    unittest.main()
