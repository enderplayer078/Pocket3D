"""Regression tests for Pocket3D core 3D engine, routers, UV cache, and True glTF 2.0 PBR.

Covers:
  - E18 `select_optimal_mesh_backbone` (`aligned_uv_auto`) 8/8 benchmark cases
  - `detect_asset_type_and_pose` (EN + TH)
  - `decide_hybrid_route` (`src/studio/hybrid_router.py`) overrides, heuristics, and VLM mocks
  - E18 Pass-1 UV reuse cache (`uv_pass1_cache.npz` schema, NaN check, bit-identical GLB parity)
  - E17 True glTF 2.0 PBR synthesizer (`pbr_materials.py`) & real exported `.glb` binary audit
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from tests._common import RESULTS, ROOT, has_module, read_glb


class TestAlignedUVAutoRouter(unittest.TestCase):
    """Verify E18 `select_optimal_mesh_backbone` 8/8 routing contract."""

    def test_aligned_uv_auto_eight_cases(self) -> None:
        from mesh_3d.text_to_3d_pipeline import select_optimal_mesh_backbone

        has_v2 = (
            ROOT / "models" / "Hunyuan3D-2" / "hunyuan3d-dit-v2-0-turbo" / "model.fp16.safetensors"
        ).is_file()
        expected_elec = "hunyuan3d_v2" if has_v2 else "hunyuan3d"

        cases = [
            # 4 rigid flat multi-component electronics -> 1.1B (hunyuan3d_v2)
            ("แผงวงจรอิเล็กทรอนิกส์สีเขียว", "green PCB circuit board", "prop", expected_elec),
            ("Arduino Uno microcontroller board", "blue arduino pcb", "prop", expected_elec),
            ("gaming motherboard with PCIe slots", "ATX motherboard", "prop", expected_elec),
            ("Raspberry Pi 5 single-board computer", "compact raspberry pi", "prop", expected_elec),
            # 4 curved / organic / fabric / keycap / character / vehicle -> 2mini+E13 (hunyuan3d)
            ("เวสป้าคลาสสิกสีเขียวพาสเทล", "vintage pastel green Vespa scooter", "vehicle", "hunyuan3d"),
            ("ร่มพับสีน้ำเงินด้ามไม้", "open blue folding umbrella", "prop", "hunyuan3d"),
            ("คีย์บอร์ด mechanical สีดำเทา", "mechanical keyboard with keycaps", "prop", "hunyuan3d"),
            ("อัศวินเกราะเหล็กถือดาบ", "armored medieval knight character", "character", "hunyuan3d"),
        ]
        self.assertEqual(len(cases), 8)
        for prompt, core_desc, asset_type, want in cases:
            with self.subTest(prompt=prompt):
                engine, reason = select_optimal_mesh_backbone(prompt, core_desc, asset_type)
                self.assertEqual(engine, want, f"Wrong backbone for {prompt!r}: {reason}")
                self.assertTrue(reason.startswith("E18 Auto-Backbone:"))

    def test_detect_asset_type_and_pose(self) -> None:
        from mesh_3d.text_to_3d_pipeline import detect_asset_type_and_pose

        self.assertEqual(detect_asset_type_and_pose("อัศวินเกราะทอง"), ("character", "a_pose_front"))
        self.assertEqual(detect_asset_type_and_pose("cute fox mascot"), ("character", "a_pose_front"))
        self.assertEqual(detect_asset_type_and_pose("ช้างศึกไทย"), ("creature", "neutral_standing"))
        self.assertEqual(detect_asset_type_and_pose("retro Vespa scooter"), ("vehicle", "hero_3_4"))
        self.assertEqual(detect_asset_type_and_pose("wooden bookshelf"), ("furniture", "hero_3_4"))
        self.assertEqual(detect_asset_type_and_pose("vintage umbrella"), ("prop", "hero_3_4"))


class TestHybridRouter(unittest.TestCase):
    """Verify `src/studio/hybrid_router.py` routing rules without loading MLX weights."""

    def test_manual_overrides_and_text_only_fallback(self) -> None:
        from studio.hybrid_router import decide_hybrid_route

        d_cad = decide_hybrid_route(None, prompt="table", requested_mode="parametric_cad")
        self.assertEqual(d_cad.route, "parametric_cad")
        self.assertEqual(d_cad.p_parametric_cad, 1.0)
        self.assertFalse(d_cad.overridden_by_text_only)

        # Requesting realistic_mesh without an image must auto-switch to text_to_mesh
        d_fallback = decide_hybrid_route(None, prompt="เวสป้า", requested_mode="realistic_mesh")
        self.assertEqual(d_fallback.route, "text_to_mesh")
        self.assertTrue(d_fallback.overridden_by_text_only)
        self.assertEqual(d_fallback.p_realistic_mesh, 1.0)

        d_dict = d_fallback.to_dict()
        self.assertIn("reason_en", d_dict)
        self.assertIn("reason_th", d_dict)

    def test_auto_deterministic_routes(self) -> None:
        from studio.hybrid_router import decide_hybrid_route

        # Exact mm/cm measurements -> parametric_cad
        d_mm = decide_hybrid_route(None, prompt="wooden desk 1200mm x 600mm", requested_mode="auto")
        self.assertEqual(d_mm.route, "parametric_cad")
        self.assertGreaterEqual(d_mm.p_parametric_cad, 0.9)

        # Structured furniture -> parametric_cad
        d_furn = decide_hybrid_route(None, prompt="ชั้นหนังสือไม้โอ๊ค", requested_mode="auto")
        self.assertEqual(d_furn.route, "parametric_cad")

        # Organic / vehicle / appliance -> text_to_mesh
        for p in ("เวสป้าสีเขียวมิ้นท์", "electric cooling fan พัดลม", "medieval knight robot"):
            with self.subTest(prompt=p):
                d = decide_hybrid_route(None, prompt=p, requested_mode="auto")
                self.assertEqual(d.route, "text_to_mesh")
                self.assertGreaterEqual(d.p_realistic_mesh, 0.85)

    def test_auto_vlm_mode_j_mock(self) -> None:
        from studio.hybrid_router import decide_hybrid_route

        class _MockVLM:
            model_dir = "mock-base"

            def decide(self, req, images=None):
                return {"answers": {"q": {"probabilities": {"parametric_cad": 0.15, "realistic_mesh": 0.85}}}}

        d = decide_hybrid_route(_MockVLM(), prompt="decorative origami vase", requested_mode="auto")
        self.assertEqual(d.route, "text_to_mesh")
        self.assertAlmostEqual(d.p_realistic_mesh, 0.85, places=3)
        self.assertAlmostEqual(d.confidence, 0.85, places=3)


class TestUVCacheAndE18Parity(unittest.TestCase):
    """Verify E18 UV Pass-1 cache schema, numerical health, and bit-identical output parity."""

    CACHE_KEYS = (
        "raw_faces",
        "v_welded",
        "vn_welded",
        "faces_welded",
        "v_center",
        "R_cam",
        "verts_cam_w",
        "normals_cam_w",
        "zbuf_max",
        "cam_bbox",
        "z_params",
        "z_tol",
        "bbox_diag",
        "harmonic_welded_rgb",
        "vmapping",
        "faces_uv",
        "uvs_f",
        "pose_json",
    )

    def test_e18_uv_cache_artifact_and_parity(self) -> None:
        e18_dir = RESULTS / "e18_speed_and_router"
        bench_path = e18_dir / "e18_speed_benchmark.json"
        if not bench_path.is_file():
            self.skipTest("E18 speed benchmark artifact not present on disk")

        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertTrue(bench.get("used_uv_cache"))
        self.assertGreater(float(bench["uv_cache_speedup_x"]), 1.5)
        self.assertLess(float(bench["uv_pass2_cached_s"]), float(bench["uv_pass2_uncached_s"]))

        p2_cached = e18_dir / "p2_cached.glb"
        p2_uncached = e18_dir / "p2_uncached.glb"
        if p2_cached.is_file() and p2_uncached.is_file():
            h1 = hashlib.sha256(p2_cached.read_bytes()).hexdigest()
            h2 = hashlib.sha256(p2_uncached.read_bytes()).hexdigest()
            self.assertEqual(h1, h2, "Pass-2 cached GLB diverged from uncached GLB!")

        npz_path = e18_dir / "uv_pass1_cache.npz"
        if npz_path.is_file():
            with np.load(str(npz_path), allow_pickle=False) as data:
                for key in self.CACHE_KEYS:
                    self.assertIn(key, data.files, f"Missing UV cache key: {key}")
                for key in ("v_welded", "vn_welded", "verts_cam_w", "normals_cam_w", "uvs_f", "harmonic_welded_rgb"):
                    arr = data[key]
                    self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite values in UV cache key {key}")
                pose = json.loads(str(data["pose_json"]))
                self.assertIn("yaw_deg", pose)


class TestPBRMaterialIntegrity(unittest.TestCase):
    """Verify E17 True glTF 2.0 PBR material map synthesis and real GLB bindings."""

    @unittest.skipUnless(has_module("cv2") and has_module("PIL"), "requires cv2 + PIL (run in .venvs/mesh3d)")
    def test_pbr_classification_and_map_synthesis(self) -> None:
        from PIL import Image
        from mesh_3d.pbr_materials import classify_part_pbr_profile, synthesize_pbr_maps

        # Keycaps must stay strictly dielectric (no metallic foil glare)
        k_prof = classify_part_pbr_profile([25.0, 0.0, 0.0], prompt_hint="mechanical keyboard", part_name="keycaps")
        self.assertEqual(k_prof["metallic"], 0.0)
        self.assertGreaterEqual(k_prof["roughness"], 0.40)

        # Leather seat must stay dielectric satin-matte
        s_prof = classify_part_pbr_profile([38.0, 14.0, 22.0], prompt_hint="vespa scooter", part_name="brown_leather_seat")
        self.assertEqual(s_prof["metallic"], 0.0)
        self.assertGreaterEqual(s_prof["roughness"], 0.55)

        # Bare metal rod/shaft must be strongly metallic & smooth
        m_prof = classify_part_pbr_profile([70.0, 0.0, 0.0], prompt_hint="umbrella", part_name="metal_shaft")
        self.assertGreaterEqual(m_prof["metallic"], 0.85)
        self.assertLessEqual(m_prof["roughness"], 0.25)

        # Fabric canopy must be matte dielectric
        f_prof = classify_part_pbr_profile([45.0, -5.0, -25.0], prompt_hint="umbrella", part_name="fabric_canopy")
        self.assertEqual(f_prof["metallic"], 0.0)
        self.assertGreaterEqual(f_prof["roughness"], 0.80)

        # Synthesize maps on synthetic textured albedo (fast 256x256 on CPU)
        y, x = np.mgrid[0:256, 0:256]
        checker = (((x // 16) + (y // 16)) % 2).astype(np.uint8)
        rgb = np.stack([80 + checker * 60, 120 + checker * 40, 90 + checker * 30], axis=-1)
        albedo = Image.fromarray(rgb, mode="RGB")

        mr_pil, norm_pil, meta = synthesize_pbr_maps(
            albedo, prompt_hint="umbrella", part_name="fabric_canopy", map_size=256
        )
        self.assertEqual(mr_pil.size, (256, 256))
        self.assertEqual(norm_pil.size, (256, 256))
        self.assertEqual(mr_pil.mode, "RGB")
        self.assertEqual(norm_pil.mode, "RGB")

        mr_arr = np.asarray(mr_pil, dtype=np.uint8)
        norm_arr = np.asarray(norm_pil, dtype=np.uint8)
        # Normal Z channel must be in +Z tangent hemisphere (>= 128)
        self.assertGreaterEqual(int(norm_arr[:, :, 2].min()), 128)
        # Micro-AO (R channel) stays bounded and non-crushed
        self.assertGreaterEqual(int(mr_arr[:, :, 0].min()), 190)
        # Dielectric fabric canopy has 0 metallic channel
        self.assertEqual(int(mr_arr[:, :, 2].max()), 0)
        self.assertEqual(meta["mean_metallic"], 0.0)

        # Bare metal shaft produces strong metallic map
        mr_m, _, meta_m = synthesize_pbr_maps(
            albedo, prompt_hint="umbrella", part_name="metal_shaft", map_size=256
        )
        self.assertGreater(meta_m["mean_metallic"], 0.8)
        self.assertGreater(int(np.asarray(mr_m)[:, :, 2].mean()), 200)

    @unittest.skipUnless(
        has_module("cv2") and has_module("PIL") and has_module("trimesh"),
        "requires cv2 + PIL + trimesh (run in .venvs/mesh3d)",
    )
    def test_build_pbr_material_modes(self) -> None:
        from PIL import Image
        from mesh_3d.pbr_materials import build_pbr_material

        albedo = Image.new("RGB", (128, 128), (110, 145, 115))
        mat_pbr, meta_pbr = build_pbr_material(
            "pcb_part",
            albedo,
            part_lab=[55.0, -30.0, 20.0],
            prompt_hint="green PCB circuit board",
            map_size=128,
            enable_pbr_maps=True,
        )
        self.assertIsNotNone(mat_pbr.metallicRoughnessTexture)
        self.assertIsNotNone(mat_pbr.normalTexture)
        self.assertEqual(mat_pbr.metallicFactor, 1.0)
        self.assertEqual(mat_pbr.roughnessFactor, 1.0)
        self.assertEqual(meta_pbr["material_class"], "pcb_satin_mask")

        mat_flat, meta_flat = build_pbr_material(
            "legacy_part", albedo, prompt_hint="green PCB", map_size=128, enable_pbr_maps=False
        )
        self.assertIsNone(mat_flat.metallicRoughnessTexture)
        self.assertEqual(meta_flat["material_class"], "flat_legacy")

    def test_exported_e17_glbs_contain_real_pbr_textures(self) -> None:
        e17_dir = RESULTS / "e16_e17_sam2_pbr"
        glbs = sorted(e17_dir.glob("*_e17v3_pbr.glb"))
        if not glbs:
            self.skipTest("E17 GLB artifacts not present on disk")

        for glb_path in glbs:
            with self.subTest(glb=glb_path.name):
                gltf, _ = read_glb(glb_path)
                mats = gltf.get("materials", [])
                self.assertGreaterEqual(len(mats), 2, f"{glb_path.name}: expected multi-mesh PBR materials")
                for m in mats:
                    pbr = m.get("pbrMetallicRoughness", {})
                    self.assertIn("baseColorTexture", pbr)
                    self.assertIn("metallicRoughnessTexture", pbr)
                    self.assertIn("normalTexture", m)


class TestE19DelightPBRAndProvider(unittest.TestCase):
    """Verify E19 delight_pbr.py guardrails, --delight-mode imports, and CORE3D_REGISTRY."""

    @unittest.skipUnless(
        has_module("cv2") and has_module("PIL") and has_module("trimesh"),
        "requires cv2 + PIL + trimesh (run in .venvs/mesh3d)",
    )
    def test_delight_analytical_anchor_and_f19_dielectric_clamp(self) -> None:
        from PIL import Image
        from mesh_3d.delight_pbr import (
            anchor_neural_albedo,
            delight_albedo_analytical,
            fuse_intrinsic_pbr_maps,
        )

        # 1. Analytical delighter reduces bright desaturated specular hotspot on colored surface
        rgb = np.full((128, 128, 3), [70, 155, 115], dtype=np.uint8)
        rgb[56:72, 56:72] = [245, 245, 245]  # synthetic baked glare spot
        out_u8, meta = delight_albedo_analytical(rgb, strength=0.8)
        self.assertEqual(out_u8.shape, rgb.shape)
        self.assertLess(float(out_u8[64, 64].mean()), float(rgb[64, 64].mean()))
        self.assertIn("specular_px_frac", meta)

        # 2. Neural albedo anchoring pulls washed-out dark InteriorVerse prediction back to deep black
        dark_raw = np.full((64, 64, 3), 24, dtype=np.uint8)
        washed_neu = np.full((64, 64, 3), 0.35, dtype=np.float32)  # ~90/255 washed gray
        anchored, a_meta = anchor_neural_albedo(dark_raw, washed_neu)
        self.assertLess(float(anchored.mean()), 45.0, f"Dark object drifted too bright: {a_meta}")

        # 3. F19 dielectric clamping neutralizes 0.85 OOD Marigold metallic hallucination
        albedo = Image.new("RGB", (128, 128), (35, 35, 38))
        ood_metal = np.full((128, 128), 0.85, dtype=np.float32)
        ood_rough = np.full((128, 128), 0.45, dtype=np.float32)

        mr_k, norm_k, meta_k = fuse_intrinsic_pbr_maps(
            albedo,
            iid_roughness=ood_rough,
            iid_metallic=ood_metal,
            part_lab=[22.0, 0.0, 0.0],
            prompt_hint="mechanical keyboard",
            part_name="part_1_black_keycaps",
            map_size=128,
        )
        self.assertLessEqual(meta_k["mean_metallic"], 0.04, "Keycaps must stay strictly dielectric")
        self.assertGreaterEqual(int(np.asarray(norm_k)[:, :, 2].min()), 128)
        self.assertEqual(mr_k.size, (128, 128))

        # Bare metal shaft stays metallic
        _, _, meta_m = fuse_intrinsic_pbr_maps(
            albedo,
            iid_roughness=ood_rough,
            iid_metallic=ood_metal,
            part_lab=[50.0, 0.0, 0.0],
            prompt_hint="umbrella",
            part_name="part_2_black_shaft",
            map_size=128,
        )
        self.assertGreaterEqual(meta_m["mean_metallic"], 0.72)

    @unittest.skipUnless(
        has_module("cv2") and has_module("PIL") and has_module("trimesh"),
        "requires cv2 + PIL + trimesh (run in .venvs/mesh3d)",
    )
    def test_pbr_delight_auto_imports_cleanly_from_src_pythonpath(self) -> None:
        import subprocess
        import sys

        # Simulate calling pbr_materials.py with PYTHONPATH=src from outside repo root
        cmd = [
            sys.executable,
            "-I",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
                "from PIL import Image; "
                "from mesh_3d.pbr_materials import build_pbr_material; "
                "mat, meta = build_pbr_material('t', Image.new('RGB',(64,64),(80,120,90)), "
                "delight_mode='auto', map_size=64); "
                "assert mat.metallicRoughnessTexture is not None"
            ),
        ]
        p = subprocess.run(cmd, cwd="/tmp", capture_output=True, text=True, timeout=15)
        self.assertEqual(p.returncode, 0, f"delight_mode='auto' failed under PYTHONPATH=src:\n{p.stderr}")

    def test_pocket3d_core_provider_registered(self) -> None:
        import mesh_3d.text_to_3d_pipeline  # noqa: F401
        from contracts.mesh3d import CORE3D_REGISTRY, Core3DProvider

        self.assertIn("pocket3d_v10_local", CORE3D_REGISTRY)
        prov = CORE3D_REGISTRY.get("pocket3d_v10_local", require_available=False)
        self.assertIsInstance(prov, Core3DProvider)

    def test_e19_exported_glbs_have_valid_pbr_textures(self) -> None:
        e19_dir = RESULTS / "e19_delight_pbr"
        glbs = sorted(e19_dir.glob("*_cand*.glb"))
        if not glbs:
            self.skipTest("E19 GLB artifacts not present on disk")
        self.assertGreaterEqual(len(glbs), 8)
        for glb_path in glbs:
            with self.subTest(glb=glb_path.name):
                gltf, _ = read_glb(glb_path)
                mats = gltf.get("materials", [])
                self.assertGreaterEqual(len(mats), 3)
                for m in mats:
                    pbr = m.get("pbrMetallicRoughness", {})
                    self.assertIn("baseColorTexture", pbr)
                    self.assertIn("metallicRoughnessTexture", pbr)
                    self.assertIn("normalTexture", m)


class TestE23NextGenBackbones(unittest.TestCase):
    """Verify E23 nextgen_backbones.py registration, CUDA gate, and 6/6 Mesh3DArtifact contracts."""

    def test_nextgen_providers_registered_and_hi3dgen_gated_on_macos(self) -> None:
        if not (ROOT / "src" / "mesh_3d" / "nextgen_backbones.py").is_file():
            self.skipTest("src/mesh_3d/nextgen_backbones.py not yet delivered")
        import mesh_3d.nextgen_backbones  # noqa: F401
        from contracts.mesh3d import CORE3D_REGISTRY, Core3DProvider

        for pid in ("partcrafter_mps_local", "triposg_mps_local", "hi3dgen_colab_remote"):
            self.assertIn(pid, CORE3D_REGISTRY)
            prov = CORE3D_REGISTRY.get(pid, require_available=False)
            self.assertIsInstance(prov, Core3DProvider)

        # Hi3DGen requires CUDA spconv/xformers -> must cleanly report unavailable on macOS unless remote endpoint set
        hi = CORE3D_REGISTRY.get("hi3dgen_colab_remote", require_available=False)
        if not __import__("os").environ.get("POCKET3D_HI3DGEN_ENDPOINT"):
            self.assertFalse(hi.is_available())

    def test_e23_metrics_and_six_artifacts_valid(self) -> None:
        m_path = RESULTS / "e23_nextgen_3d" / "e23_metrics.json"
        if not m_path.is_file():
            self.skipTest("results/e23_nextgen_3d/e23_metrics.json not yet generated")
        from contracts.mesh3d import Mesh3DArtifact

        data = json.loads(m_path.read_text(encoding="utf-8"))
        self.assertFalse(data.get("hi3dgen_macos_available", True))
        for obj in ("vespa", "robot", "pcb"):
            for k in ("partcrafter", "triposg"):
                with self.subTest(obj=obj, backbone=k):
                    art = Mesh3DArtifact.from_dict(data["objects"][obj][k])
                    self.assertTrue(art.is_valid(), f"{obj}.{k} invalid: {art.validate()}")
                    self.assertEqual(art.missing_files(), [])


class TestE24RetopoAndTripoSGPBR(unittest.TestCase):
    """v11 E24: Blender High->Low baked retopology (~6K) + TripoSG multi-mesh PBR."""

    E24 = RESULTS / "e24_retopo_triposg_pbr"
    RETOPO = ("vespa", "pcb", "robot")

    def test_retopology_engine_public_api(self) -> None:
        import ast

        src = (ROOT / "src" / "mesh_3d" / "retopology_engine.py").read_text(encoding="utf-8")
        names = {n.name for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for sym in ("retopologize_glb", "probe_treemeshgpt_feasibility", "main"):
            self.assertIn(sym, names)

    def test_e24_metrics_baked_beats_naive(self) -> None:
        m_path = self.E24 / "e24_metrics.json"
        if not m_path.is_file():
            self.skipTest("results/e24_retopo_triposg_pbr/e24_metrics.json not yet generated")
        data = json.loads(m_path.read_text(encoding="utf-8"))
        probe = data["part_a1_treemeshgpt_probe"]["mps_microbench"]
        self.assertTrue(probe["ok"])
        self.assertEqual(probe["total_params"], 420504514)
        for obj in self.RETOPO:
            with self.subTest(obj=obj):
                r = data["part_a2_retopology"][obj]
                naive, baked = r["naive_result"], r["baked_result"]
                self.assertLessEqual(baked["low_faces"], 6000)
                self.assertEqual(baked["topology_summary"]["wire_edges"], 0)
                self.assertEqual(baked["topology_summary"]["degenerate_faces"], 0)
                self.assertGreater(naive["topology_summary"]["wire_edges"], 0)
                self.assertLess(
                    baked["surface_deviation_summary"]["weighted_rms_pct_diag"],
                    naive["surface_deviation_summary"]["weighted_rms_pct_diag"],
                )
                self.assertEqual(r["qa_baked"]["geometry"]["min_y_m"], 0.0)

    def test_e24_six_primary_glbs_have_full_pbr(self) -> None:
        glbs = [self.E24 / "retopo" / f"{o}_retopo_baked_6k.glb" for o in self.RETOPO] + [
            self.E24 / "triposg_pbr" / n
            for n in (
                "pcb_triposg_multimesh_pbr.glb",
                "pcb_triposg_multimesh_pbr_retopo_6k.glb",
                "robot_triposg_multimesh_pbr.glb",
            )
        ]
        if not all(p.is_file() for p in glbs):
            self.skipTest("E24 primary GLBs not yet generated")
        for p in glbs:
            with self.subTest(glb=p.name):
                gltf, _ = read_glb(p)
                self.assertGreater(len(gltf.get("images", [])), 0)
                mats = gltf.get("materials", [])
                self.assertGreater(len(mats), 0)
                for mat in mats:
                    pbr = mat.get("pbrMetallicRoughness", {})
                    self.assertIn("baseColorTexture", pbr)
                    self.assertIn("metallicRoughnessTexture", pbr)
                    self.assertIn("normalTexture", mat)
                faces = 0
                for mesh in gltf["meshes"]:
                    for prim in mesh["primitives"]:
                        faces += gltf["accessors"][prim["indices"]]["count"] // 3
                if "retopo" in p.name:
                    self.assertLessEqual(faces, 6000, p.name)


class TestE28ColabTrellisAndHybridPBR(unittest.TestCase):
    """v11.5 E28: Colab Pro TRELLIS-image-large (1.2B SLAT) + Cloud-Geom/Local-PBR hybrid."""

    E28 = RESULTS / "e28_colab_trellis2"
    ASSETS = ("vespa", "pcb", "robot", "tuktuk", "fan", "box", "iron", "cactus")

    def test_trellis2_external_provider_registered_and_valid(self) -> None:
        if not (ROOT / "src" / "mesh_3d" / "cloud_trellis2_provider.py").is_file():
            self.skipTest("src/mesh_3d/cloud_trellis2_provider.py not yet delivered")
        import mesh_3d.cloud_trellis2_provider  # noqa: F401
        from contracts.mesh3d import CORE3D_REGISTRY, Core3DProvider

        self.assertIn("trellis2_4b_external", CORE3D_REGISTRY)
        prov = CORE3D_REGISTRY.get("trellis2_4b_external", require_available=False)
        self.assertIsInstance(prov, Core3DProvider)
        if (self.E28 / "outputs").is_dir():
            self.assertTrue(prov.is_available())

    def test_e28_metrics_eight_cloud_and_three_hybrid_pbr_glbs(self) -> None:
        m_p = self.E28 / "e28_metrics.json"
        if not m_p.is_file():
            self.skipTest("results/e28_colab_trellis2/e28_metrics.json not yet generated")
        data = json.loads(m_p.read_text(encoding="utf-8"))
        ledger = data["colab_ledger"]
        self.assertEqual(ledger["active_assignments_after"], 0)
        self.assertLessEqual(ledger["spent_units"], 10.0)

        for name in self.ASSETS:
            p = self.E28 / "outputs" / f"{name}_trellis_slat_2k.glb"
            with self.subTest(raw=p.name):
                self.assertTrue(p.is_file(), f"Missing {p}")
                gltf, _ = read_glb(p)
                self.assertGreaterEqual(len(gltf.get("meshes", [])), 1)
                self.assertGreaterEqual(len(gltf.get("images", [])), 1)

        for name, min_parts in (("vespa", 4), ("pcb", 4), ("box", 2)):
            p = self.E28 / "outputs_pbr" / f"{name}_trellis_multimesh_pbr.glb"
            with self.subTest(hybrid_pbr=p.name):
                self.assertTrue(p.is_file(), f"Missing {p}")
                gltf, _ = read_glb(p)
                self.assertGreaterEqual(len(gltf.get("meshes", [])), min_parts)
                for mat in gltf.get("materials", []):
                    pbr = mat.get("pbrMetallicRoughness", {})
                    self.assertIn("baseColorTexture", pbr)
                    self.assertIn("metallicRoughnessTexture", pbr)
                    self.assertIn("normalTexture", mat)


if __name__ == "__main__":
    unittest.main()
