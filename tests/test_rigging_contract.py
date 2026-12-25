"""Contract, gait-motion stdlib & independent glTF 2.0 binary rigging audit tests (`E22`, Track 3 Auto-Rigging).

Uses a zero-dependency glTF 2.0 binary reader (`tests._common.read_glb` / `read_accessor`)
independent of Blender/trimesh exporters to verify:
  - Real `skins` and `animations` exist in exported rigged `.glb` files
  - Valid joint node indices and finite `inverseBindMatrices`
  - `JOINTS_0` and `WEIGHTS_0` attributes present on skinned primitives with 0 NaN/Inf and normalized weights
  - Non-empty animation keyframes with 0 NaN/Inf and positive duration
  - Foot-grounding check (`min_y` near ground plane `y = 0` in glTF Y-up space)
  - `gait_motion_bridge.py` pure-stdlib knee IK, grounding check, and BVH generation
  - `RigAnimProvider` conformance & hot-swap via `RIG_REGISTRY` (including `UniRigExternalProvider`)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from tests._common import RESULTS, ROOT, module_delivered, read_accessor, read_glb


def audit_rigged_glb(glb_path: Path, *, max_ground_drift_m: float = 0.08) -> dict[str, Any]:
    """Independently validate a rigged/animated glTF 2.0 binary (.glb)."""
    gltf, binchunk = read_glb(glb_path)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    anims = gltf.get("animations", [])
    meshes = gltf.get("meshes", [])

    if not skins:
        raise AssertionError(f"{glb_path.name}: missing glTF `skins` array (not actually rigged!)")
    if not anims:
        raise AssertionError(f"{glb_path.name}: missing glTF `animations` array (no animation exported!)")

    total_joints = 0
    for si, sk in enumerate(skins):
        joints = sk.get("joints", [])
        if not joints:
            raise AssertionError(f"{glb_path.name}: skin[{si}] has 0 joints")
        for j in joints:
            if not (0 <= j < len(nodes)):
                raise AssertionError(f"{glb_path.name}: skin[{si}] joint index {j} out of range [0, {len(nodes)})")
        if "inverseBindMatrices" in sk:
            ibm = read_accessor(gltf, binchunk, sk["inverseBindMatrices"])
            if not np.all(np.isfinite(ibm)):
                raise AssertionError(f"{glb_path.name}: skin[{si}] inverseBindMatrices contains NaN/Inf")
        total_joints += len(joints)

    # Verify skinned primitives have valid JOINTS_0 & WEIGHTS_0 with 0 NaNs and normalized weights
    skinned_prims = 0
    min_y_vals: list[float] = []
    for mi, m in enumerate(meshes):
        for pi, prim in enumerate(m.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                pos = read_accessor(gltf, binchunk, attrs["POSITION"])
                if not np.all(np.isfinite(pos)):
                    raise AssertionError(f"{glb_path.name}: mesh[{mi}].prim[{pi}] POSITION has NaN/Inf")
                min_y_vals.append(float(pos[:, 1].min()))
            if "WEIGHTS_0" in attrs:
                skinned_prims += 1
                if "JOINTS_0" not in attrs:
                    raise AssertionError(f"{glb_path.name}: mesh[{mi}].prim[{pi}] has WEIGHTS_0 without JOINTS_0")
                w = read_accessor(gltf, binchunk, attrs["WEIGHTS_0"]).astype(np.float64)
                if not np.all(np.isfinite(w)):
                    raise AssertionError(f"{glb_path.name}: mesh[{mi}].prim[{pi}] WEIGHTS_0 has NaN/Inf")
                if float(w.min()) < -1e-4:
                    raise AssertionError(f"{glb_path.name}: negative skinning weight {w.min():.4f}")
                row_sums = w.sum(axis=1)
                bad_rows = int(np.sum((row_sums < 0.90) | (row_sums > 1.10)))
                if bad_rows > 0:
                    raise AssertionError(
                        f"{glb_path.name}: mesh[{mi}].prim[{pi}] has {bad_rows}/{len(row_sums)} unnormalized vertex weights "
                        f"(min_sum={row_sums.min():.4f}, max_sum={row_sums.max():.4f})"
                    )
    if skinned_prims == 0:
        raise AssertionError(f"{glb_path.name}: no mesh primitive contains WEIGHTS_0 skinning weights")

    # Verify animation samplers have finite timestamps & values with positive duration
    max_duration = 0.0
    for ai, anim in enumerate(anims):
        samplers = anim.get("samplers", [])
        channels = anim.get("channels", [])
        if not samplers or not channels:
            raise AssertionError(f"{glb_path.name}: animation[{ai}] has empty samplers or channels")
        for si, samp in enumerate(samplers):
            t_arr = read_accessor(gltf, binchunk, samp["input"])
            v_arr = read_accessor(gltf, binchunk, samp["output"])
            if not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(v_arr)):
                raise AssertionError(f"{glb_path.name}: animation[{ai}].sampler[{si}] contains NaN/Inf")
            dur = float(t_arr.max() - t_arr.min()) if len(t_arr) else 0.0
            max_duration = max(max_duration, dur)
    if max_duration <= 0.0:
        raise AssertionError(f"{glb_path.name}: animation duration is 0.0s (static keyframes)")

    min_y = min(min_y_vals) if min_y_vals else 0.0
    return {
        "n_skins": len(skins),
        "n_joints": total_joints,
        "n_animations": len(anims),
        "skinned_primitives": skinned_prims,
        "max_duration_s": round(max_duration, 3),
        "min_y_m": round(min_y, 4),
        "grounded_ok": abs(min_y) <= max_ground_drift_m,
    }


@unittest.skipUnless(
    module_delivered("src/mesh_3d/auto_rig_prop.py") or module_delivered("src/mesh_3d/auto_rig_humanoid.py"),
    "Awaiting @rig-track delivery of auto_rig_prop.py / auto_rig_humanoid.py",
)
class TestRiggingContractsAndGlbIntegrity(unittest.TestCase):
    """Verify E22 auto-rig modules, gait-motion bridge, RIG_REGISTRY, and exported rigged `.glb`s."""

    def test_rig_modules_present_and_registered(self) -> None:
        self.assertTrue(module_delivered("src/mesh_3d/auto_rig_prop.py"), "Missing auto_rig_prop.py")
        self.assertTrue(module_delivered("src/mesh_3d/auto_rig_humanoid.py"), "Missing auto_rig_humanoid.py")
        self.assertTrue(module_delivered("src/mesh_3d/gait_motion_bridge.py"), "Missing gait_motion_bridge.py")

        import mesh_3d.auto_rig_humanoid  # noqa: F401
        import mesh_3d.auto_rig_prop  # noqa: F401
        from contracts.rigging import RIG_REGISTRY, RigAnimProvider

        for pid in ("local_auto_rigger", "local_humanoid_autorig", "local_prop_articulator"):
            self.assertIn(pid, RIG_REGISTRY)
            inst = RIG_REGISTRY.get(pid, require_available=False)
            self.assertIsInstance(inst, RigAnimProvider)

        # Verify Teammate Track 3 external provider stub conforms to RigAnimProvider
        ext_dir = ROOT / "Team_Starter_Kit" / "Update2" / "03_track3_plug_and_play_rigging"
        if (ext_dir / "unirig_external_provider.py").is_file():
            sys.path.insert(0, str(ext_dir))
            try:
                import unirig_external_provider as uep

                prov = uep.UniRigExternalProvider()
                self.assertIsInstance(prov, RigAnimProvider)
            finally:
                if str(ext_dir) in sys.path:
                    sys.path.remove(str(ext_dir))

    def test_gait_motion_bridge_ik_grounding_and_bvh(self) -> None:
        import mesh_3d.gait_motion_bridge as gm

        self.assertIn("na-bey/gait-motion", gm.__doc__ or "")
        prop = gm.GaitProportion()
        walk_clip = gm.generate_clip("walk", prop)
        self.assertTrue(walk_clip.qa_metrics.get("grounding_ok"), f"Walk clip grounding failed: {walk_clip.qa_metrics}")
        self.assertGreater(len(walk_clip.frames), 10)

        with tempfile.TemporaryDirectory() as td:
            bvh_p = Path(td) / "test_walk.bvh"
            gm.export_bvh(walk_clip, prop, bvh_p)
            txt = bvh_p.read_text(encoding="utf-8")
            self.assertIn("HIERARCHY", txt)
            self.assertIn("MOTION", txt)

    def test_exported_rigged_glbs_fbx_and_metrics_pass_audit(self) -> None:
        e22_dir = RESULTS / "e22_rigging"
        glbs = sorted(p for p in e22_dir.rglob("*.glb") if "rigged" in p.name.lower())
        if not glbs:
            self.skipTest("No rigged .glb outputs in results/e22_rigging/ yet")

        self.assertGreaterEqual(len(glbs), 6)
        for glb_path in glbs:
            with self.subTest(glb=glb_path.name):
                report = audit_rigged_glb(glb_path)
                self.assertGreaterEqual(report["n_skins"], 1)
                self.assertGreaterEqual(report["n_animations"], 1)
                self.assertTrue(
                    report["grounded_ok"],
                    f"{glb_path.name}: mesh not grounded at y=0 (min_y={report['min_y_m']}m)",
                )
                fbx_path = glb_path.with_suffix(".fbx")
                self.assertTrue(fbx_path.is_file(), f"Missing companion FBX: {fbx_path.name}")
                self.assertIn(b"Kaydara FBX Binary", fbx_path.read_bytes()[:24])

        m_path = e22_dir / "e22_metrics.json"
        if m_path.is_file():
            data = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["total_assets_rigged"], 6)
            self.assertTrue(data["summary"]["zero_nan_weights_all"])
            self.assertTrue(data["summary"]["all_glb_have_skins_and_animations"])

    def test_asset_quality_gate_cli_and_partcrafter_bridge(self) -> None:
        import subprocess

        gate = ROOT / "src" / "eval" / "asset_quality_gate.py"
        if not gate.is_file():
            self.skipTest("src/eval/asset_quality_gate.py not yet delivered")

        # 1. Pure stdlib CLI passes on rigged GLB and rejects unrigged GLB with --require-rig
        rigged_sample = ROOT / "web" / "assets" / "v10_public" / "e22_robot_hero_rigged.glb"
        unrigged_pbr = ROOT / "web" / "assets" / "v10_public" / "e19_umbrella_candB.glb"
        if rigged_sample.is_file() and unrigged_pbr.is_file():
            p_ok = subprocess.run(
                [sys.executable, "-I", str(gate), str(rigged_sample), "--require-rig", "--require-animation", "--grounding-tol", "0.01"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_ok.returncode, 0, f"asset_quality_gate failed on valid rigged GLB:\n{p_ok.stderr}")
            p_pbr = subprocess.run(
                [sys.executable, "-I", str(gate), str(unrigged_pbr), "--require-pbr", "--grounding-tol", "0.01"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_pbr.returncode, 0, f"asset_quality_gate failed on valid PBR GLB:\n{p_pbr.stderr}")
            p_neg = subprocess.run(
                [sys.executable, "-I", str(gate), str(unrigged_pbr), "--require-rig"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_neg.returncode, 1, "asset_quality_gate must exit 1 when --require-rig fails")

        # 2. Verify E23 PartCrafter -> E22 Rig zero-code bridge outputs
        bridge_dir = RESULTS / "e22_rigging" / "partcrafter_bridge"
        if bridge_dir.is_dir():
            bridge_glbs = sorted(bridge_dir.rglob("*rigged*.glb"))
            self.assertGreaterEqual(len(bridge_glbs), 2)
            for glb_p in bridge_glbs:
                rep = audit_rigged_glb(glb_p)
                self.assertEqual(rep["n_skins"], 1)
                self.assertEqual(rep["n_joints"], 5)
                self.assertTrue(rep["grounded_ok"])

    def test_e27_exploded_view_and_locomotion_engine_pack(self) -> None:
        if not module_delivered("src/mesh_3d/exploded_view_reel.py"):
            self.skipTest("src/mesh_3d/exploded_view_reel.py not yet delivered")
        import mesh_3d.animation_blender_pack as ab
        import mesh_3d.exploded_view_reel as ev

        self.assertTrue(callable(ev.compute_exploded_offsets))
        self.assertTrue(callable(ab.quat_slerp))

        e27_dir = RESULTS / "e27_exploded_and_motion_pack"
        if not (e27_dir / "e27_metrics.json").is_file():
            self.skipTest("results/e27_exploded_and_motion_pack/e27_metrics.json not yet generated")
        data = json.loads((e27_dir / "e27_metrics.json").read_text(encoding="utf-8"))
        s = data["summary"]
        self.assertEqual(s["exploded_assets_generated"], 5)
        self.assertTrue(s["exploded_zero_overlaps_all"])
        self.assertTrue(s["engine_pack_certified"])
        self.assertEqual(s["showcase_mix_frames"], 180)

        loco = e27_dir / "locomotion_pack" / "v95_robot_hero_th"
        rep = audit_rigged_glb(loco / "godot_webgl.glb")
        self.assertEqual(rep["n_joints"], 21)
        self.assertEqual(rep["n_animations"], 5)
        self.assertGreaterEqual(rep["max_duration_s"], 5.9)
        self.assertTrue(rep["grounded_ok"])
        self.assertIn(b"Kaydara FBX Binary", (loco / "unity_unreal_blender.fbx").read_bytes()[:24])
        self.assertIn("Frames: 180", (loco / "mixamo_motion.bvh").read_text(encoding="utf-8"))

    def test_v11_1_demo_reel_engine_and_manifest(self) -> None:
        reel_script = ROOT / "src" / "eval" / "render_demo_reel.py"
        if not reel_script.is_file():
            self.skipTest("src/eval/render_demo_reel.py not yet delivered")
        import subprocess

        # 1. Verify --dry-run CLI succeeds cleanly with all 4 input GLBs present
        proc = subprocess.run(
            [sys.executable, str(reel_script), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"render_demo_reel --dry-run failed:\n{proc.stderr}")
        self.assertIn('"all_inputs_exist": true', proc.stdout)

        # 2. Verify rendered MP4, 8-frame storyboard, and manifest metadata
        reel_dir = RESULTS / "v11_demo_reel"
        man_p = reel_dir / "reel_manifest.json"
        if not man_p.is_file():
            self.skipTest("results/v11_demo_reel/reel_manifest.json not yet generated")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        fp = man["ffprobe"]
        self.assertTrue(fp["ok"])
        self.assertEqual(fp["video_codec"], "h264")
        self.assertEqual(fp["pix_fmt"], "yuv420p")
        self.assertEqual((fp["width"], fp["height"]), (1280, 720))
        self.assertEqual(fp["fps"], 24.0)
        self.assertAlmostEqual(fp["duration_sec"], 18.0, places=1)
        self.assertTrue(fp["has_audio"] and fp["audio_codec"] == "aac")
        self.assertLessEqual(fp["file_mb"], 12.0)

        mp4_p = reel_dir / "pocket3d_v11_demo_reel.mp4"
        sb_p = reel_dir / "reel_storyboard_qa.png"
        self.assertTrue(mp4_p.is_file() and mp4_p.stat().st_size == fp["file_bytes"])
        self.assertTrue(sb_p.is_file() and sb_p.stat().st_size > 100_000)

    def test_e29_bpt8k_unirig_providers_artifacts_and_hotswap(self) -> None:
        if not module_delivered("src/mesh_3d/cloud_rig_retopo_providers.py"):
            self.skipTest("src/mesh_3d/cloud_rig_retopo_providers.py not yet delivered")
        import mesh_3d.cloud_rig_retopo_providers  # noqa: F401
        from contracts.mesh3d import CORE3D_REGISTRY, Core3DProvider
        from contracts.rigging import RIG_REGISTRY, RigAnimProvider

        self.assertIn("bpt_8k_external", CORE3D_REGISTRY)
        self.assertIn("unirig_external", RIG_REGISTRY)
        bp = CORE3D_REGISTRY.get("bpt_8k_external", require_available=False)
        up = RIG_REGISTRY.get("unirig_external", require_available=False)
        self.assertIsInstance(bp, Core3DProvider)
        self.assertIsInstance(up, RigAnimProvider)

        e29 = RESULTS / "e29_colab_bpt_unirig"
        if not (e29 / "e29_metrics.json").is_file():
            self.skipTest("results/e29_colab_bpt_unirig/e29_metrics.json not yet generated")

        self.assertTrue(bp.is_available())
        self.assertTrue(up.is_available())

        for name, expected_faces in (("robot", 2422), ("box", 708), ("umbrella", 656)):
            p = e29 / "bpt_outputs" / f"{name}_bpt8k.glb"
            with self.subTest(bpt=p.name):
                self.assertTrue(p.is_file())
                gltf, _ = read_glb(p)
                faces = sum(
                    gltf["accessors"][prim["indices"]]["count"] // 3
                    for m in gltf["meshes"]
                    for prim in m["primitives"]
                )
                self.assertEqual(faces, expected_faces)

        for name, expected_joints in (("robot", 28), ("elephant", 28), ("vespa", 21), ("umbrella", 51)):
            p = e29 / "unirig_outputs" / f"{name}_unirig.glb"
            fbx = e29 / "unirig_outputs" / f"{name}_skeleton.fbx"
            with self.subTest(unirig=p.name):
                self.assertTrue(p.is_file() and fbx.is_file())
                self.assertIn(b"Kaydara FBX Binary", fbx.read_bytes()[:24])
                rep = audit_rigged_glb(p)
                self.assertEqual(rep["n_joints"], expected_joints)
                self.assertGreaterEqual(rep["n_skins"], 1)
                self.assertTrue(rep["grounded_ok"])

        rec_p = e29 / "hotswap_e2e_unirig" / "e2e_receipt.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertTrue(rec.get("ok"))
        self.assertEqual(rec["providers_used"]["rig"], "unirig_external")
        self.assertEqual(rec["contract_validations"]["rig_errors"], [])


if __name__ == "__main__":
    unittest.main()
