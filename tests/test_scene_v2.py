"""Regression & v2 contract tests for Track B Isometric 3D Room / Scene Composer (`E20`).

Covers:
  - Baseline `spatial_verifier.py` (`resolve_semantic_layout`, `verify_room_layout`) & `open_scene_composer.py`
  - E20 v2 theme shells & 36 canonical assets (`room_modules.py`)
  - E20 v2 semantic reranker eliminating `"whiteboard" -> basketball backboard` & `"oil barrel" -> drum`
  - E20 v2 canonical orientation (`orient_canonical.py`), CC0 catalog (`60` assets), `SCENE_REGISTRY`
  - E20 v2 `e20_metrics.json`, `RoomSceneArtifact.validate() == []`, zero tabletop/floor collisions, wall margin >= 0, GLB integrity
"""
from __future__ import annotations

import json
import unittest

from tests._common import RESULTS, ROOT, module_delivered, read_glb


class TestSceneBaselineSpatialVerifier(unittest.TestCase):
    """Baseline deterministic layout verification & constraint solver (`src/scene_3d/spatial_verifier.py`)."""

    def test_resolve_semantic_layout_zero_collisions_and_zero_oob(self) -> None:
        from scene_3d.spatial_verifier import resolve_semantic_layout, verify_room_layout

        raw_layout = {
            "room": {"width_mm": 3600, "depth_mm": 3600, "theme": "bedroom"},
            "items": [
                {"name": "main_bed", "type": "bed", "zone": "back_left"},
                {"name": "study_desk", "type": "desk", "zone": "back_right"},
                {"name": "desk_chair", "type": "chair", "zone": "in_front_of:study_desk"},
                {"name": "bookcase", "type": "bookshelf", "zone": "left_front"},
                {"name": "plant_1", "type": "potted_plant", "zone": "front_right"},
                {"name": "center_rug", "type": "rug", "zone": "center"},
            ],
        }
        resolved = resolve_semantic_layout(raw_layout)
        res = verify_room_layout(resolved)
        self.assertTrue(res.valid_ok, f"Resolved layout failed verification: {res.errors}")
        self.assertEqual(res.collision_count, 0)
        self.assertEqual(res.out_of_bounds_count, 0)
        self.assertGreaterEqual(res.wall_aligned_ratio, 0.9)
        self.assertGreaterEqual(res.reward, 0.95)

    def test_verify_room_layout_catches_collision_oob_and_unknown_type(self) -> None:
        from scene_3d.spatial_verifier import verify_room_layout

        bad_layout = {
            "room": {"width_mm": 3000, "depth_mm": 3000},
            "items": [
                {"name": "bed_a", "type": "bed", "x_mm": 0, "y_mm": 0, "yaw_deg": 0},
                {"name": "sofa_a", "type": "sofa", "x_mm": 100, "y_mm": 50, "yaw_deg": 0},
                {"name": "oob_desk", "type": "desk", "x_mm": 1600, "y_mm": 0, "yaw_deg": 0},
                {"name": "mystery", "type": "spaceship_pod", "x_mm": -500, "y_mm": -500, "yaw_deg": 0},
            ],
        }
        res = verify_room_layout(bad_layout)
        self.assertFalse(res.valid_ok)
        self.assertGreaterEqual(res.collision_count, 1)
        self.assertGreaterEqual(res.out_of_bounds_count, 1)
        self.assertTrue(any("unknown asset" in e for e in res.errors))

    def test_open_scene_json_extractor_and_tabletop_hierarchy(self) -> None:
        from scene_3d.open_scene_composer import _enforce_hierarchy_and_room_defaults, extract_json_block

        fenced = 'Here is the plan:\n```json\n{"room": {"width_mm": 3600}, "items": []}\n```\n'
        parsed = extract_json_block(fenced)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["room"]["width_mm"], 3600)

        raw = {
            "room": {"width_mm": 3600, "depth_mm": 3600, "neon_strip": True},
            "items": [
                {"name": "main_desk", "search_query": "wooden desk", "placement": "floor", "w_mm": 1400, "d_mm": 700, "h_mm": 750},
                {"name": "laptop_1", "search_query": "laptop computer", "placement": "floor", "w_mm": 900, "d_mm": 900, "h_mm": 900},
                {"name": "big_sofa", "search_query": "armchair", "placement": "on_top_of:main_desk", "w_mm": 800, "d_mm": 800, "h_mm": 800},
            ],
        }
        cleaned = _enforce_hierarchy_and_room_defaults(raw, "cozy wooden library")
        self.assertFalse(cleaned["room"]["neon_strip"], "Library prompt must not get neon_strip")
        by_name = {it["name"]: it for it in cleaned["items"]}
        self.assertEqual(by_name["laptop_1"]["placement"], "on_top_of:main_desk")
        self.assertLessEqual(by_name["laptop_1"]["w_mm"], 360.0)
        self.assertEqual(by_name["big_sofa"]["placement"], "floor")


@unittest.skipUnless(
    module_delivered("src/scene_3d/semantic_reranker.py"),
    "Awaiting @track-b-room delivery of src/scene_3d/semantic_reranker.py",
)
class TestSceneV2SemanticReranker(unittest.TestCase):
    """Verify semantic reranker eliminates FTS5 mismatches like `'whiteboard' -> basketball backboard`."""

    def test_adversarial_disambiguation_whiteboard_and_oil_barrel(self) -> None:
        from scene_3d import semantic_reranker

        fn = (
            getattr(semantic_reranker, "rerank_candidates", None)
            or getattr(semantic_reranker, "rerank_hits", None)
            or getattr(semantic_reranker, "rerank_objaverse_hits", None)
        )
        self.assertIsNotNone(fn, "semantic_reranker must expose a rerank function")

        wb_candidates = [
            {"uid": "bad_bball", "name": "Basketball Backboard Hoop", "tags": "basketball backboard sport hoop", "lvis": "backboard"},
            {"uid": "good_wb", "name": "Classroom Whiteboard Dry Erase", "tags": "whiteboard classroom board marker", "lvis": "whiteboard"},
        ]
        ranked_wb = fn("classroom whiteboard", wb_candidates, backend="lexical")
        self.assertTrue(len(ranked_wb) >= 1)
        self.assertNotIn("basketball", json.dumps(ranked_wb[0], default=str).lower())

        barrel_candidates = [
            {"uid": "bad_drum", "name": "Snare Drum Musical Instrument", "tags": "drum music percussion band", "lvis": "drum_(musical_instrument)"},
            {"uid": "good_barrel", "name": "Industrial Metal Oil Barrel", "tags": "oil barrel steel workshop container", "lvis": "barrel"},
        ]
        ranked_barrel = fn("metal oil barrel", barrel_candidates, backend="lexical")
        self.assertTrue(len(ranked_barrel) >= 1)
        self.assertNotIn("musical", json.dumps(ranked_barrel[0], default=str).lower())


@unittest.skipUnless(
    module_delivered("src/scene_3d/orient_canonical.py") and module_delivered("src/scene_3d/cc0_catalog.py"),
    "Awaiting @track-b-room delivery of orient_canonical.py & cc0_catalog.py",
)
class TestSceneV2OrientationCatalogAndMetrics(unittest.TestCase):
    """Verify theme shells, canonical orientation, CC0 catalog, SCENE_REGISTRY, and E20 outputs."""

    def test_scene_provider_registry_and_36_canonical_assets(self) -> None:
        from contracts.scene import SCENE_REGISTRY, SceneComposerProvider
        from scene_3d import cc0_catalog, open_scene_composer, orient_canonical, room_modules

        self.assertIsNotNone(orient_canonical)
        self.assertIsNotNone(cc0_catalog)
        self.assertIsNotNone(open_scene_composer)
        self.assertGreaterEqual(len(room_modules.ASSET_CATALOG), 36)
        self.assertIn("pocket3d_scene_v2", SCENE_REGISTRY)
        prov = SCENE_REGISTRY.get("pocket3d_scene_v2", require_available=False)
        self.assertIsInstance(prov, SceneComposerProvider)

        # Verify CC0 catalog on external SSD has 60 assets + CC0 license file
        cc0_dir = ROOT / "data" / "cc0_assets"
        if cc0_dir.is_dir():
            self.assertTrue((cc0_dir / "LICENSE_CC0.txt").is_file())
            self.assertTrue((cc0_dir / "catalog.json").is_file())
            self.assertGreaterEqual(len(list(cc0_dir.rglob("*.glb"))), 60)

    def test_e20_metrics_artifacts_and_glbs_zero_collision_and_wall_margin(self) -> None:
        from contracts.scene import RoomSceneArtifact

        e20_dir = RESULTS / "e20_room_v2"
        m_path = e20_dir / "e20_metrics.json"
        if not m_path.is_file():
            self.skipTest("results/e20_room_v2/e20_metrics.json not yet generated")
        data = json.loads(m_path.read_text(encoding="utf-8"))
        self.assertEqual(data["semantic_reranker"]["adversarial_disambiguation_pass"], 5)
        self.assertEqual(data["orient_anything_calibration"]["exact_match_count"], 4)

        scenes = data.get("scenes", {})
        self.assertEqual(set(scenes.keys()), {"library_v2", "classroom_v2", "garage_v2"})
        for name, sc in scenes.items():
            with self.subTest(scene=name):
                self.assertTrue(sc["contract_valid"])
                self.assertTrue(sc["collision_free"])
                self.assertTrue(sc["orientation_verified"])
                sv = sc["qa_metrics"]["spatial_verify"]
                wc = sc["qa_metrics"]["world_clearance"]
                self.assertEqual(sv["collision_count"], 0)
                self.assertEqual(sv["tabletop_collision_count"], 0)
                self.assertEqual(sv["tabletop_overhang_count"], 0)
                self.assertEqual(sv["out_of_bounds_count"], 0)
                self.assertTrue(wc["passed"])
                self.assertGreaterEqual(float(wc["min_wall_margin_mm"]), 0.0)
                self.assertEqual(wc["floor_collisions"], [])
                self.assertEqual(wc["tabletop_collisions"], [])

                art_p = e20_dir / f"{name}_artifact.json"
                if art_p.is_file():
                    art = RoomSceneArtifact.load_json(art_p)
                    self.assertTrue(art.is_valid(), f"{name} artifact invalid: {art.validate()}")

                glb_p = e20_dir / "glb" / f"{name}_best.glb"
                if glb_p.is_file():
                    gltf, _ = read_glb(glb_p)
                    self.assertGreater(len(gltf.get("meshes", [])), 50)

    def test_e20_wave3_bilingual_7_theme_routing_and_extended_scenes(self) -> None:
        from contracts.scene import RoomSceneArtifact
        from scene_3d.room_modules import infer_room_theme

        for prompt, want in (
            ("ห้องนอนมินิมอลอบอุ่น", "bedroom"),
            ("ร้านกาแฟอบอุ่นมีโต๊ะกลมและชั้นหนังสือ", "cafe"),
            ("สตูดิโอครีเอทีฟไฟนีออน", "studio"),
            ("ห้องเรียนมีกระดานดำ", "classroom"),
            ("โรงรถอู่ซ่อมมอเตอร์ไซค์", "garage"),
            ("ห้องสมุดไม้สัก", "library"),
            ("ห้องนั่งเล่นอบอุ่น", "default"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(infer_room_theme(prompt), want)

        e20_dir = RESULTS / "e20_room_v2"
        for name in ("bedroom_v2", "cafe_v2", "studio_v2"):
            art_p = e20_dir / f"{name}_artifact.json"
            if art_p.is_file():
                art = RoomSceneArtifact.load_json(art_p)
                self.assertTrue(art.is_valid(), f"{name} invalid: {art.validate()}")
                self.assertTrue(art.collision_free)
                self.assertTrue(art.orientation_verified)

    def test_e25_hero_room_fusion_provider_and_three_scenes(self) -> None:
        if not module_delivered("src/scene_3d/hero_room_fusion.py"):
            self.skipTest("src/scene_3d/hero_room_fusion.py not yet delivered")
        import scene_3d.hero_room_fusion as hrf
        from contracts.scene import SCENE_REGISTRY, RoomSceneArtifact, SceneComposerProvider

        self.assertTrue(callable(hrf.compose_hero_room_fusion))
        self.assertIn("pocket3d_hero_room_fusion", SCENE_REGISTRY)
        prov = SCENE_REGISTRY.get("pocket3d_hero_room_fusion", require_available=False)
        self.assertIsInstance(prov, SceneComposerProvider)

        e25_dir = RESULTS / "e25_hero_room_fusion"
        if not (e25_dir / "e25_metrics.json").is_file():
            self.skipTest("results/e25_hero_room_fusion/e25_metrics.json not yet generated")
        for name in ("garage_vespa_pbr", "studio_keyboard_pcb_pbr", "bedroom_rigged_robot_hero"):
            with self.subTest(scene=name):
                art = RoomSceneArtifact.load_json(e25_dir / f"{name}_artifact.json")
                self.assertTrue(art.is_valid(), f"{name} invalid: {art.validate()}")
                self.assertEqual(art.missing_files(), [])
                self.assertTrue(art.collision_free)
                self.assertTrue(art.orientation_verified)

    def test_v11_1_godot4_and_blender_engine_project_exporter(self) -> None:
        if not module_delivered("src/scene_3d/engine_project_exporter.py"):
            self.skipTest("src/scene_3d/engine_project_exporter.py not yet delivered")
        import shutil
        import tempfile
        from pathlib import Path
        import scene_3d.engine_project_exporter as epe

        for fn in ("export_godot4_project", "validate_godot4_project", "export_editable_blend"):
            self.assertTrue(callable(getattr(epe, fn, None)), f"Missing {fn}")

        base = RESULTS / "v11_engine_exports"
        rep_p = base / "export_verification_report.json"
        if not rep_p.is_file():
            self.skipTest("results/v11_engine_exports/export_verification_report.json not yet generated")
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertEqual(rep.get("exports_passed"), 2)
        self.assertEqual(rep.get("exports_total"), 2)
        self.assertTrue((base / "v11_engine_exports_preview.png").is_file())

        for name in ("garage_vespa_fusion", "robot_locomotion_mix"):
            gdir = base / name / "godot4_project"
            blend = base / name / "blender_studio" / f"{name}.blend"
            with self.subTest(export=name):
                self.assertTrue(blend.is_file() and blend.stat().st_size > 100_000)
                vres = epe.validate_godot4_project(gdir)
                self.assertTrue(vres.get("passed"), f"Godot4 validation failed: {vres}")
                self.assertEqual(vres.get("errors"), [])
                # Negative check: corrupt ExtResource must be rejected
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td) / "proj"
                    shutil.copytree(gdir, tdir)
                    tscn = tdir / "scenes" / "main_showcase.tscn"
                    tscn.write_text(
                        tscn.read_text(encoding="utf-8")
                        + '\n[node name="Broken" parent="." instance=ExtResource("999_bogus")]\n',
                        encoding="utf-8",
                    )
                    bad = epe.validate_godot4_project(tdir)
                    self.assertFalse(bad.get("passed"))
                    self.assertTrue(bad.get("errors"))


if __name__ == "__main__":
    unittest.main()
