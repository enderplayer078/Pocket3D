# E25: Track A ↔ Track B Hero AI Asset-in-Room Fusion Composer

> **Status:** Complete & Visually Verified in Real Blender Cycles AgX (`2026-12-25`)
> **Hardware:** Apple MacBook Air M4 (16 GB Unified RAM) — **0.00 Colab Units**
> **Renderer:** Blender 5.2.5 LTS **Cycles AgX** (`48` samples, `960×960`, adaptive denoising, Camera-Ray world separation — never Workbench)
> **External SSD Storage:** All weights, CC0 assets, and outputs (`results/e25_hero_room_fusion/`) live strictly on `/Volumes/A/AI Workshop II/`; internal `~/.cache/huggingface` = `36 KiB`.

---

## 1. Executive Summary

`E25` bridges **Track A** (Multi-Mesh PBR `Mesh3DArtifact` assets from `E16/E17/E19`) and **Track 3** (Auto-Rigged Animated `RigArtifact` characters from `E22`) directly into **Track B** (`E20` Theme-Adaptive Isometric 3D Rooms v2). Implemented in [`src/scene_3d/hero_room_fusion.py`](../../src/scene_3d/hero_room_fusion.py) — and exposed both as a standalone `SceneComposerProvider` (`pocket3d_hero_room_fusion` on `SCENE_REGISTRY`) and via a seamless hook in [`src/scene_3d/open_scene_composer.py`](../../src/scene_3d/open_scene_composer.py) (`request.extra["hero_assets"]`) — the composer fuses arbitrary user-generated Track A/Rig `.glb` files into cohesive room interiors with **zero clipping, zero collision, zero wall penetration, exact `Z = 0` grounding, and 100% preserved embedded PBR textures**.

### Core Engineering Capabilities

1. **Structured `HeroPlacementSpec` API:** Accepts a bilingual Thai/English `room_prompt` + `hero_assets: list[HeroPlacementSpec]` specifying `glb_path`, `target_zone` (`floor_bay | desk_top | rug_center | display_pedestal`), physical `scale_m` (`auto | height | length | max`), optional explicit `yaw_deg`, and optional `pose_clip` + `pose_frame` for rigged `.glb` characters.
2. **Continuous `Orient-Anything` Canonical Alignment:** Rather than snapping Track A diagonal generations (such as `vespa_candB_iid_fused.glb`, which sits at `-40.7°` yaw in its raw glTF frame) to coarse `90°` increments, `_continuous_orient_yaw_from_views()` computes confidence-weighted circular consensus over 4 orthographic renders (`conf = 0.993` on Vespa → `+40.7°` correction; `conf = 0.992` on Robot Hero → `0.0°`), while flat rectangular electronics (`keyboard`, `pcb`) align cleanly via aspect-ratio canonicalization (`flat_aspect_canonical`).
3. **Pre-Solve Spatial Injection & Collision Displacement:** Hero bounding footprints are injected into the room layout **before** settling surrounding furniture (`_inject_heroes_into_layout`), displacing conflicting stock items (replacing the generic Objaverse motorcycle in `garage_v2` with the Track A Vespa PBR; clearing the bedroom coffee table from the rug center for the Rigged Robot Hero; placing AI Keyboard + PCB side-by-side on the studio desk via `solve_tabletop_layout()` with `0` overlap and `0` overhang).
4. **Evaluated Rigged-Pose Baking & Helper Cleanup:** For rigged `RigArtifact` `.glb`s (`v95_robot_hero_th_humanoid_rigged.glb`), `_blender_fuse_and_render()` strips Blender's hidden `glTF_not_exported` bone-shape helpers (e.g., `Icosphere`), activates the requested animation action (`wave` at frame `24`), bakes the evaluated deformed mesh vertices cleanly while preserving all UVs/textures, and grounds the deformed soles strictly to `Z = 0.0000 m`.
5. **100% Embedded PBR Preservation:** Packs and re-exports every imported `baseColor`, `metallicRoughness`, and `normal` map into the unified fused `.glb`, verified independently by [`src/eval/asset_quality_gate.py`](../../src/eval/asset_quality_gate.py).

---

## 2. Real Blender Cycles AgX Visual Verification (`48` samples, `960×960`)

![E25 Track A to Track B Hero AI Asset-in-Room Fusion Cycles AgX Contact Sheet](../../results/e25_hero_room_fusion/e25_hero_room_fusion_cycles_agx.png)

*Individual `960×960` Cycles AgX renders & fused `.glb` scenes:*
- **Scene 1 — Garage v2 + Track A AI Vespa PBR:** [`garage_vespa_pbr_cycles_agx.png`](../../results/e25_hero_room_fusion/renders/garage_vespa_pbr_cycles_agx.png) | GLB: [`garage_vespa_pbr_fused.glb`](../../results/e25_hero_room_fusion/glb/garage_vespa_pbr_fused.glb)
- **Scene 2 — Studio v2 + Track A AI Keyboard PBR & PCB PBR:** [`studio_keyboard_pcb_pbr_cycles_agx.png`](../../results/e25_hero_room_fusion/renders/studio_keyboard_pcb_pbr_cycles_agx.png) | GLB: [`studio_keyboard_pcb_pbr_fused.glb`](../../results/e25_hero_room_fusion/glb/studio_keyboard_pcb_pbr_fused.glb)
- **Scene 3 — Bedroom v2 + E22 Rigged Robot Hero (`wave@24`):** [`bedroom_rigged_robot_hero_cycles_agx.png`](../../results/e25_hero_room_fusion/renders/bedroom_rigged_robot_hero_cycles_agx.png) | GLB: [`bedroom_rigged_robot_hero_fused.glb`](../../results/e25_hero_room_fusion/glb/bedroom_rigged_robot_hero_fused.glb)

### Iterative Engineering & Visual QA Notes

1. **Rigged-Armature Baking Bug (caught & fixed):** Deleting the temporary armature inside `bake_armature_pose()` invalidated an already-captured Python list reference (`ReferenceError: StructRNA of type Object has been removed`) on the first Bedroom+Robot pass; filtering the armature out of `added` prior to `bpy.data.objects.remove()` resolved it cleanly.
2. **Contract Status Literal Alignment (caught & fixed):** Replaced non-schema `status="error"` error returns in `hero_room_fusion.py` with schema-valid `status="failed"` matching `contracts._base.Status`.
3. **Studio Desk Scale & Readability Polish (v1 → v2):** Slightly enlarged the studio desk showcase scale (`keyboard` `0.46 m → 0.50 m`, `pcb` `0.38 m → 0.40 m`) and added a `2.4×` desk zoom inset on the contact sheet so the emerald PCB capacitors and dark mechanical keycap PBR highlights remain immediately verifiable alongside full-room context.

---

## 3. Quantitative Metrics & Quality Gate Audit (`results/e25_hero_room_fusion/e25_metrics.json`)

### 3.1 Cross-Track Fusion Scene Matrix

| Scene (`scene_id`) | Thai Input Prompt (`theme="auto"`) | Resolved Theme | Injected Hero Asset(s) | Target Zone | Orientation Method (Yaw Correction / Conf) | Hero Grounding Error | Floor / Tabletop Col | Post-Import Min Wall Margin | World Clearance | Contract `validate()` | Cycles Render Time | Honest Visual Score |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`garage_vespa_pbr`** | `"โรงรถปูนเปลือยพร้อมโต๊ะช่าง ตู้เครื่องมือสีแดง และรถสกู๊ตเตอร์เวสป้า"` | `garage` | `vespa_candB_iid_fused.glb` (`5` meshes, `54,998` faces, `15` PBR imgs) | `floor_bay` | `orient_anything_4view_continuous` (`+40.7°`, `conf=0.993`) | **`0.0000 m`** | `0` / `0` | **`63.0 mm`** | **PASS** | `[]` (**VALID**) | `24.20 s` | **9.3 / 10** |
| **`studio_keyboard_pcb_pbr`** | `"สตูดิโอครีเอทีฟไฟนีออนและห้องทำงานอิเล็กทรอนิกส์"` | `studio` | `keyboard_candB_iid_fused.glb` (`3` meshes, `9` PBR imgs) + `pcb_candB_iid_fused.glb` (`3` meshes, `9` PBR imgs) | `desk_top` (`studio_side_desk_1`) | `flat_aspect_canonical` (`90.0°` / `0.0°`, `conf=0.960`) | **`+0.0010 m`** (desk top) | `0` / `0` | **`61.0 mm`** | **PASS** | `[]` (**VALID**) | `24.21 s` | **9.2 / 10** |
| **`bedroom_rigged_robot_hero`** | `"ห้องนอนมินิมอลอบอุ่นพร้อมหุ่นยนต์ฮีโร่ยืนโบกมือบนพรมกลางห้อง"` | `bedroom` | `v95_robot_hero_th_humanoid_rigged.glb` (`1` mesh, `16,000` faces, `wave` @ frame `24`) | `rug_center` | `orient_anything_4view_continuous` (`0.0°`, `conf=0.992`) | **`0.0000 m`** | `0` / `0` | **`45.6 mm`** | **PASS** | `[]` (**VALID**) | `26.07 s` | **9.2 / 10** |

### 3.2 Embedded PBR & `asset_quality_gate.py` Verification

| Fused Scene `.glb` | Total Meshes | Total Faces | Embedded Images | Hero PBR Material Links (`BC / MR / Norm`) | `asset_quality_gate.py` (`--no-grounding-check`) | Strict `--require-pbr` Gate | File Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `garage_vespa_pbr_fused.glb` | `136` | `77,695` | `15` | `5 / 5 / 5` | **PASS** (`0` NaN) | **PASS** (`EXIT=0`) | `12.21 MB` |
| `studio_keyboard_pcb_pbr_fused.glb` | `188` | `167,153` | `18` | `6 / 6 / 6` (`3+3`) | **PASS** (`0` NaN) | **PASS** (`EXIT=0`) | `29.48 MB` |
| `bedroom_rigged_robot_hero_fused.glb` | `159` | `65,152` | `1` *(albedo-only source)* | `1 / 0 / 0` | **PASS** (`0` NaN) | *N/A* (E22 chibi robot source uses baked vertex/albedo UV only) | `2.33 MB` |

*(Note: `--no-grounding-check` is passed to `asset_quality_gate.py` for cutaway diorama room `.glb`s because the structural wooden/concrete diorama floor plinth intentionally extends below the room floor plane `Z = 0.0` down to `minY = -0.2212 m`; per-hero floor grounding is verified directly in `hero_runtime_qa.grounding_z_m == 0.0000 m`.)*

---

## 4. Usage & Contract Integration

```python
from contracts.scene import SCENE_REGISTRY, RoomSceneRequest
import scene_3d.open_scene_composer  # auto-registers pocket3d_scene_v2
import scene_3d.hero_room_fusion     # auto-registers pocket3d_hero_room_fusion

provider = SCENE_REGISTRY.get("pocket3d_hero_room_fusion")
artifact = provider.compose(
    RoomSceneRequest(
        prompt="โรงรถปูนเปลือยพร้อมโต๊ะช่าง ตู้เครื่องมือสีแดง และรถสกู๊ตเตอร์เวสป้า",
        scene_id="my_garage_vespa",
        out_dir="/Volumes/A/AI Workshop II/results/e25_hero_room_fusion",
        extra={
            "hero_assets": [
                {
                    "glb_path": "/Volumes/A/AI Workshop II/results/e19_delight_pbr/vespa_candB_iid_fused.glb",
                    "name": "hero_vespa_pbr",
                    "category": "vespa",
                    "target_zone": "floor_bay",
                    "scale_m": 1.82,
                    "yaw_deg": 18.0,
                }
            ]
        },
    )
)
assert artifact.is_valid() and artifact.collision_free and artifact.orientation_verified
```
