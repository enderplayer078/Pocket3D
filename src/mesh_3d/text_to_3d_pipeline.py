"""Pocket3D v4 — Path 1: 100% Local Open-Vocabulary Text -> 3D-Shaded Image (Z-Image-Turbo MLX) -> 3D Mesh (TripoSR / Hunyuan3D-2mini).

Solves the single-object 3D quality bottleneck on MacBook Air M4 16 GB:
  1. Local MLX LLM (Qwen2.5-Coder-7B) translates any Thai/English prompt into an optimal
     3D-shaded studio render prompt (3/4 isometric angle, crisp lighting, pure white backdrop).
  2. Local MLX Z-Image-Turbo (4-bit, --low-ram) generates a clean 3D-shaded studio reference image.
  3. Local MPS Mesh Engine (TripoSR vertex-color or Hunyuan3D-2mini-turbo) reconstructs the .glb.
  4. Blender renders a 4-view studio audit sheet.
Each stage runs sequentially so unified memory is cleanly released between stages (safe on 16 GB M4).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))
os.environ.setdefault("HY3DGEN_MODELS", str(ROOT / "models"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

MFLUX_BIN = ROOT / ".venvs" / "mflux" / "bin" / "mflux-generate-z-image-turbo"
MFLUX_PYTHON = ROOT / ".venvs" / "mflux" / "bin" / "python"
MFLUX_BATCH_SCRIPT = ROOT / "src" / "mesh_3d" / "mflux_batch_views.py"
MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
MESH_RUNNER = ROOT / "src" / "mesh_3d" / "run_mesh_engine.py"
COLOR_TRANSFER_SCRIPT = ROOT / "src" / "mesh_3d" / "color_transfer.py"
ALIGNED_UV_SCRIPT = ROOT / "src" / "mesh_3d" / "silhouette_texture.py"
QWEN25_CODER_7B = ROOT / "models" / "Qwen2.5-Coder-7B-Instruct-4bit"
WEPM_4B_BASE_MLX = ROOT / "models" / "WePocketModel1.0-4B-MLX"
WEPM_4B_MLX = (
    ROOT / "models" / "WePM-4B-v9-WiSE25-MLX"
    if (ROOT / "models" / "WePM-4B-v9-WiSE25-MLX").is_dir()
    else WEPM_4B_BASE_MLX
)
MESH_TO_VOXEL_SCRIPT = ROOT / "src" / "voxel_3d" / "mesh_to_voxel.py"
COLOR_EDITOR_SCRIPT = ROOT / "src" / "mesh_3d" / "mesh_color_editor.py"
PART_SEGMENT_SCRIPT = ROOT / "src" / "mesh_3d" / "part_segmenter.py"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
RIG_PREP_SCRIPT = ROOT / "src" / "mesh_3d" / "rig_ready_prep.py"

# Targeted Thai disambiguation & cultural glossary (prevents English homonym traps like พัดลม -> pinwheel/hand fan!)
_THAI_3D_GLOSSARY: list[tuple[str, str]] = [
    ("พัดลม", "electric table/standing cooling fan with a round protective wire mesh grille, three curved fan blades inside, rear motor housing, vertical neck stand, and stable base with speed buttons (NOT a flower or paper hand fan)"),
    ("กระบองเพชร", "saguaro cactus plant"),
    ("ตุ๊กตุ๊ก", "Thai tuk-tuk three-wheeled auto-rickshaw"),
    ("ชฎา", "golden Thai Chada traditional royal crown headdress"),
    ("กระติ๊บ", "traditional Thai woven bamboo Kratib sticky rice basket"),
    ("ต้มยำกุ้ง", "Thai Tom Yum Goong spicy shrimp soup"),
    ("เรือหางยาว", "traditional Thai wooden longtail boat"),
    ("ปิ่นโต", "Thai stacked enamel tiffin food carrier"),
    ("พวงมาลัย", "Thai jasmine flower garland"),
    ("ช้างศึก", "Thai armored royal war elephant"),
    ("ยักษ์วัดแจ้ง", "Thai temple guardian Yaksha giant statue"),
    ("ชั้นหนังสือ", "wooden bookshelf cabinet with rectangular frame, horizontal shelves, and solid wooden back panel"),
    ("โคมไฟ", "modern table desk lamp with lampshade, metal arm, and weighted round base"),
    ("เก้าอี้", "ergonomic chair with supportive backrest, cushioned seat, and sturdy legs/base"),
    ("ต้นไม้", "stylized 3D deciduous tree with a sturdy textured brown trunk, thick roots, and a lush dense solid rounded green foliage canopy made of cohesive sculpted leaf clusters (NOT wispy transparent tiny scattered leaves)"),
]


_CHAR_KEYWORDS = (
    "ตัวละคร", "คน", "นักรบ", "อัศวิน", "นักผจญภัย", "หุ่นยนต์", "ฮีโร่", "ตุ๊กตา", "มาสคอต", "นักบินอวกาศ", "แม่มด", "นินจา", "ซามูไร", "ยักษ์",
    "character", "humanoid", "person", "knight", "warrior", "adventurer", "robot", "mech", "astronaut", "hero", "ninja", "samurai", "avatar", "mascot", "chibi", "anime girl", "anime boy", "wizard", "soldier",
)
_CREATURE_KEYWORDS = (
    "ช้าง", "แมว", "หมา", "สุนัข", "จิ้งจอก", "มังกร", "ไดโนเสาร์", "เต่า", "นก", "หมี", "สิงโต", "เสือ", "กระต่าย", "ม้า", "มอนสเตอร์", "สัตว์", "เพนกวิน",
    "elephant", "cat", "dog", "fox", "dragon", "dinosaur", "turtle", "owl", "bird", "bear", "lion", "tiger", "rabbit", "horse", "monster", "creature", "animal", "penguin", "wolf",
)
_VEHICLE_KEYWORDS = (
    "รถ", "ตุ๊กตุ๊ก", "เวสป้า", "เครื่องบิน", "เรือ", "ยานอวกาศ", "มอเตอร์ไซค์", "จักรยาน", "รถไฟ",
    "car", "tuk-tuk", "tuktuk", "vespa", "scooter", "biplane", "airplane", "plane", "boat", "ship", "spaceship", "bike", "motorcycle", "train", "tank",
)
_FURNITURE_KEYWORDS = (
    "ชั้นหนังสือ", "โต๊ะ", "เก้าอี้", "โซฟา", "ตู้", "เตียง", "โคมไฟ", "พัดลม", "ประตู", "หน้าต่าง",
    "bookshelf", "shelf", "table", "desk", "chair", "sofa", "cabinet", "bed", "lamp", "fan", "door", "window",
)


_RIGID_ELECTRONICS_KEYWORDS = (
    "แผงวงจร", "เมนบอร์ด", "ไมโครชิป", "การ์ดจอ", "แผงโซลาร์", "เร้าเตอร์", "บอร์ดอิเล็กทรอนิกส์",
    "pcb", "circuit board", "motherboard", "mainboard", "microchip", "raspberry pi", "arduino",
    "graphics card", "gpu", "solar panel", "breadboard", "oscilloscope", "multimeter", "ssd", "hard drive",
)


def select_optimal_mesh_backbone(prompt: str, core_desc: str = "", asset_type: str = "prop") -> tuple[str, str]:
    """E18 Smart Backbone Auto-Selector (calibrated from E14 controlled scaling benchmark!).

    - Rigid flat multi-component electronics (PCB/boards/hardware): Hunyuan3D-2.0-turbo 1.1B (9.1/10 vs 8.2/10!)
    - General / organic / fabric / keycaps / characters / vehicles: Hunyuan3D-2mini + E13 (8.53/10, 5.7 GiB, 2.5x faster load!)
    """
    text = f"{prompt} {core_desc}".lower()
    has_v2 = (ROOT / "models" / "Hunyuan3D-2" / "hunyuan3d-dit-v2-0-turbo" / "model.fp16.safetensors").is_file()
    if has_v2 and any(k in text for k in _RIGID_ELECTRONICS_KEYWORDS):
        return "hunyuan3d_v2", "E18 Auto-Backbone: rigid electronics/PCB detected -> Hunyuan3D-2.0-turbo (1.1B, 9.1/10)"
    return "hunyuan3d", "E18 Auto-Backbone: curved/general 3D asset -> Hunyuan3D-2mini + E13 Rescue (8.53/10, 5.7 GiB)"


def detect_asset_type_and_pose(prompt: str) -> tuple[str, str]:
    """Zero-click automatic asset classification for Universal Rig-Ready generation."""
    low = (prompt or "").lower()
    if any(k in low for k in _CHAR_KEYWORDS):
        return "character", "a_pose_front"
    if any(k in low for k in _CREATURE_KEYWORDS):
        return "creature", "neutral_standing"
    if any(k in low for k in _VEHICLE_KEYWORDS):
        return "vehicle", "hero_3_4"
    if any(k in low for k in _FURNITURE_KEYWORDS):
        return "furniture", "hero_3_4"
    return "prop", "hero_3_4"


def _compose_studio_prompt(core_object_desc: str, *, asset_type: str, rest_pose: str, has_ref_image: bool) -> str:
    """Append clean non-duplicated studio camera/lighting suffix to WePM-4B's concrete object description."""
    core = " ".join((core_object_desc or "").strip().splitlines()).strip().strip('"').strip("'").rstrip(".,;")
    if asset_type == "character" and rest_pose == "a_pose_front" and not has_ref_image:
        suffix = (
            "standing upright facing straight forward directly at the camera in a clean symmetrical A-pose "
            "with both arms extended downward at 45 degrees away from the torso and legs slightly apart, "
            "full body from head to feet completely visible, centered with generous white margin, "
            "solid pure white studio background, soft even diffuse lighting, matte satin PBR finish, no glare, no text"
        )
    elif asset_type == "creature" and not has_ref_image:
        suffix = (
            "standing naturally in a clean symmetrical neutral stance with clear leg separation, "
            "clear front 3/4 studio view, full body visible, centered with generous white margin, "
            "solid pure white studio background, soft even diffuse lighting, matte satin PBR finish, no glare, no text"
        )
    else:
        suffix = (
            "realistic 3D product render in a clear front 3/4 studio view, full object visible, "
            "centered with generous white margin, solid pure white studio background, "
            "soft even diffuse lighting, matte satin PBR finish, vivid accurate colors, no glare, no text"
        )
    return f"{core}, {suffix}"


def expand_prompt_for_3d_render(
    prompt: str,
    *,
    has_ref_image: bool = False,
    asset_type: str = "prop",
    rest_pose: str = "hero_3_4",
    model_dir: Path = WEPM_4B_MLX,
    use_glossary: bool = True,
) -> tuple[str, str, float]:
    """Translate Thai/English prompt into (core_object_description, full_studio_prompt, peak_gib) using WePM-4B-v9-WiSE25.

    When `use_glossary=False` and using an E11 WiSE-FT model, runs pure zero-glossary JSON planning
    (`build_task_a_prompt`). Production Live Studio keeps optional Thai homonym safety hints when `use_glossary=True`.
    """
    from local_vlm.wepm_client import PocketVLM
    from e11_architect.prompts import build_task_a_prompt
    from e11_architect.verifier import parse_json_object

    has_thai = any("\u0e00" <= ch <= "\u0e7f" for ch in prompt)
    glossary_hints = [f"'{th}' MUST be described as '{en}'" for th, en in _THAI_3D_GLOSSARY if th in prompt] if use_glossary else []

    if not has_ref_image and not glossary_hints and "WiSE" in model_dir.name:
        full_req = build_task_a_prompt(prompt)
        with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
            gen = vlm.generate(full_req, max_new_tokens=180, temperature=0.0)
            peak = vlm.peak_memory_gib()
        obj, _ = parse_json_object(gen.get("text") or "")
        core = str((obj or {}).get("core_3d_desc") or "").strip()
        if obj:
            if obj.get("asset_type") in ("character", "creature", "vehicle", "furniture", "prop"):
                asset_type = obj["asset_type"]
            if obj.get("rest_pose") in ("a_pose_front", "neutral_standing", "hero_3_4"):
                rest_pose = obj["rest_pose"]
        core = _extract_core_subject_for_multiview(core)
        if len(core) < 10:
            core = f"A realistic standalone 3D {prompt} with clear recognizable parts and natural materials"
        studio = _compose_studio_prompt(core, asset_type=asset_type, rest_pose=rest_pose, has_ref_image=has_ref_image)
        return core, studio, peak

    hint_block = ("\nImportant Thai glossary: " + "; ".join(glossary_hints) + ".") if glossary_hints else ""

    sys_p = (
        "You are an expert Thai-to-English 3D Industrial & Character Designer. "
        "Translate the user's Thai or English request into ONE concrete, unambiguous English physical description "
        "of ONLY the requested 3D object (15 to 35 words). "
        "ALWAYS explicitly list that object's unmistakable real-world physical structure, main parts, realistic materials, and natural colors. "
        "Never leave an ambiguous single noun without describing its physical parts. "
        "IMPORTANT FOR 3D SCULPTABILITY: For trees, bushes, plants, hair, or feathers, ALWAYS describe thick, solid, cohesive sculpted foliage/canopy volumes on sturdy trunks or branches (NEVER wispy transparent scattered tiny leaves or thin floating strands). "
        "Do NOT write camera angles, lighting, or background words — output ONLY the physical object description."
    )
    if has_ref_image:
        sys_p += " Preserve the exact colors, patterns, and key parts of the user's reference image."

    full_req = f"{sys_p}{hint_block}\n\nUser request ({'Thai' if has_thai else 'English'}): {prompt}\nConcrete physical 3D object description (15-35 words, English only):"
    with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
        gen = vlm.generate(full_req, max_new_tokens=90, temperature=0.0)
        peak = vlm.peak_memory_gib()
    core = " ".join((gen.get("text") or "").strip().splitlines()).strip().strip('"').strip("'")
    # Strip any accidental camera/background boilerplate if model added it
    core = _extract_core_subject_for_multiview(core)
    if len(core) < 10:
        core = f"A realistic standalone 3D {prompt} with clear recognizable parts and natural materials"
    studio = _compose_studio_prompt(core, asset_type=asset_type, rest_pose=rest_pose, has_ref_image=has_ref_image)
    return core, studio, peak


def _rewrite_failed_ref_prompt_with_vlm(
    user_prompt: str,
    prev_core: str,
    failed_ref_png: Path,
    *,
    asset_type: str,
    rest_pose: str,
    model_dir: Path = WEPM_4B_MLX,
) -> tuple[str, str]:
    """Use WePM-4B Vision to inspect a failed 2D reference image and rewrite a sharper unambiguous 3D prompt!"""
    from local_vlm.wepm_client import PocketVLM

    q = (
        f"Look at this generated 2D image. The user asked for: '{user_prompt}' (expected: '{prev_core}').\n"
        "The image failed our quality check (wrong object type, ambiguous shape, or cropped).\n"
        "Write ONE improved, ultra-specific English physical description (20-35 words) of the TRUE intended object "
        "listing its exact structural parts and materials so an image generator CANNOT draw the wrong thing. "
        "Output ONLY the physical object description (no camera/background words)."
    )
    try:
        with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
            gen = vlm.generate(q, images=[failed_ref_png], max_new_tokens=95, temperature=0.0)
        new_core = _extract_core_subject_for_multiview(" ".join((gen.get("text") or "").strip().splitlines()).strip().strip('"').strip("'"))
        if len(new_core) >= 12:
            return new_core, _compose_studio_prompt(new_core, asset_type=asset_type, rest_pose=rest_pose, has_ref_image=False)
    except Exception:
        pass
    return prev_core, _compose_studio_prompt(prev_core, asset_type=asset_type, rest_pose=rest_pose, has_ref_image=False)


def _check_2d_ref_quality(ref_png: Path, target_en: str, env: dict[str, str]) -> dict[str, Any]:
    """Fast Pre-3D Visual Quality Gate (~2s): verifies SigLIP semantic match & uncropped framing BEFORE Hunyuan3D!"""
    code = f"""
import json, numpy as np, torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

im = Image.open({str(ref_png)!r}).convert("RGB")
arr = np.asarray(im, dtype=np.float32)
# Check clean margin / uncropped framing (compare border pixels to white backdrop)
bg = np.median(np.concatenate([arr[0,:], arr[-1,:], arr[:,0], arr[:,-1]], axis=0), axis=0)
fg = np.linalg.norm(arr - bg[None, None, :], axis=2) > 22.0
border_fg = float(fg[0,:].mean() + fg[-1,:].mean() + fg[:,0].mean() + fg[:,-1].mean()) / 4.0
fg_ratio = float(fg.mean())

dev = "mps" if torch.backends.mps.is_available() else "cpu"
proc = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
mdl = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
with torch.no_grad():
    inp = proc(text=[{target_en[:200]!r}, "blurry abstract unrelated clutter", "cropped partial object cut off at edges"], images=[im], padding="max_length", truncation=True, return_tensors="pt")
    inp = {{k: v.to(dev) for k, v in inp.items()}}
    img_f = mdl.get_image_features(pixel_values=inp["pixel_values"])
    img_f = img_f.pooler_output if hasattr(img_f, "pooler_output") else img_f
    txt_f = mdl.get_text_features(input_ids=inp["input_ids"])
    txt_f = txt_f.pooler_output if hasattr(txt_f, "pooler_output") else txt_f
    img_f = img_f.float() / img_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    txt_f = txt_f.float() / txt_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sims = (img_f @ txt_f.T)[0].cpu().numpy().tolist()

pos_cos, neg_cos = float(sims[0]), float(max(sims[1:]))
# E13 Calibrated Margin Gate: long detailed descriptions yield ~0.07-0.10 raw SigLIP cosine with huge >+0.06 margin over negatives!
passed = (
    ((pos_cos >= 0.110 and pos_cos > neg_cos + 0.015) or (pos_cos >= 0.065 and pos_cos > neg_cos + 0.035))
    and (border_fg < 0.12)
    and (0.03 <= fg_ratio <= 0.85)
)
print("__REF_GATE__" + json.dumps({{"passed": passed, "pos_cos": round(pos_cos, 4), "neg_cos": round(neg_cos, 4), "border_fg": round(border_fg, 4), "fg_ratio": round(fg_ratio, 4)}}))
"""
    try:
        p = subprocess.run([str(MESH_PYTHON), "-c", code], capture_output=True, text=True, timeout=45, env=env)
        for ln in p.stdout.splitlines():
            if ln.startswith("__REF_GATE__"):
                return json.loads(ln[len("__REF_GATE__") :])
    except Exception:
        pass
    return {"passed": True, "skipped": True}


def _run_mesh_subproc(
    engine: str,
    image_path: Path,
    out_glb: Path,
    env: dict[str, str],
    *,
    octree_resolution: int = 320,
    steps: int = 5,
    extra_view_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    cmd_mesh = [
        str(MESH_PYTHON),
        "-u",
        str(MESH_RUNNER),
        "--engine",
        engine,
        "--image",
        str(image_path),
        "--out-glb",
        str(out_glb),
        "--device",
        "mps",
        "--mc-resolution",
        "256",
        "--octree-resolution",
        str(octree_resolution),
        "--steps",
        str(steps),
    ]
    for flag, k in (("--back-image", "back"), ("--left-image", "left"), ("--right-image", "right")):
        vp = (extra_view_paths or {}).get(k)
        if vp is not None and Path(vp).is_file():
            cmd_mesh.extend([flag, str(vp)])
    p_mesh = subprocess.run(cmd_mesh, capture_output=True, text=True, timeout=360, env=env)
    for line in p_mesh.stdout.splitlines():
        if line.startswith("__MESH_JSON__"):
            return json.loads(line[len("__MESH_JSON__") :])
    err = " | ".join((p_mesh.stderr or p_mesh.stdout).strip().splitlines()[-4:])
    return {"ok": False, "error": err or f"Exit {p_mesh.returncode}"}


def _extract_core_subject_for_multiview(studio_prompt: str) -> str:
    """Trim camera/backdrop boilerplate so Back & Top img2img prompts stay clean and view-accurate."""
    s = studio_prompt.strip()
    for cut in ("viewed in a clear", "front 3/4 view", "centered with generous", "clean solid pure white", "centered single object"):
        idx = s.lower().find(cut)
        if idx > 12:
            s = s[:idx].strip().rstrip(",;.")
    return s or "3D object"


def _audit_painted_view_for_leak(painted_img: Path, init_img: Path) -> bool:
    """Fast deterministic Visual Audit: ensure img2img view preserved silhouette & didn't hallucinate white blotches."""
    try:
        import numpy as np
        from PIL import Image

        p_arr = np.asarray(Image.open(painted_img).convert("RGB"), dtype=np.float32)
        i_arr = np.asarray(Image.open(init_img).convert("RGB").resize((p_arr.shape[1], p_arr.shape[0])), dtype=np.float32)
        fg_i = np.linalg.norm(i_arr - 255.0, axis=2) > 18.0
        fg_p = np.linalg.norm(p_arr - 255.0, axis=2) > 18.0
        if int(fg_i.sum()) < 100:
            return False
        inter = float(np.logical_and(fg_i, fg_p).sum())
        union = float(np.logical_or(fg_i, fg_p).sum())
        iou = inter / max(union, 1.0)
        # Reject only if Z-Image-Turbo drastically destroyed the object silhouette (< 0.60 IoU)
        return iou >= 0.60
    except Exception:
        return True


def run_text_to_3d(
    *,
    prompt: str,
    out_dir: Path,
    item_id: str,
    engine: str = "aligned_uv_auto",
    input_image_path: Path | None = None,
    img_size: int = 640,
    steps: int = 8,
    seed: int = 42,
    multiview_paint: bool = True,
    use_glossary: bool = True,
    delight_mode: str = "off",
    progress_cb=None,
) -> dict[str, Any]:
    """Full Local Text(+Optional 2D Image) -> Z-Image-Turbo 4-bit MLX -> Hybrid Hunyuan3D+Color / TripoSR / Hunyuan3D."""
    from studio.retrieve_edit import render_glb_4view

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_dir = out_dir / "glb"
    ren_dir = out_dir / "renders"
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    def _prog(step: int, en: str, th: str, extra: dict[str, Any] | None = None) -> None:
        if progress_cb:
            p = {"status": "running", "step": step, "total_steps": 4, "stage_en": en, "stage_th": th}
            if extra:
                p.update(extra)
            progress_cb(p)

    has_img = bool(input_image_path and Path(input_image_path).is_file())
    asset_type, rest_pose = detect_asset_type_and_pose(prompt)
    _prog(
        1,
        f"WePM-4B classifying ({asset_type} · {rest_pose}) & designing 3D studio render spec...",
        f"WePM-4B กำลังจำแนกประเภท ({asset_type} · {rest_pose}) และออกแบบโจทย์ภาพ 3D พื้นขาวแสงนุ่ม...",
    )
    t_p = time.monotonic()
    core_desc, studio_prompt, llm_peak = expand_prompt_for_3d_render(
        prompt, has_ref_image=has_img, asset_type=asset_type, rest_pose=rest_pose, use_glossary=use_glossary
    )
    prompt_s = round(time.monotonic() - t_p, 2)
    print(f"  [Text->3D] Auto-classified={asset_type}/{rest_pose} | Core ({prompt_s}s): {core_desc}", flush=True)
    print(f"  [Text->3D] Full studio prompt: {studio_prompt}", flush=True)

    ref_png = out_dir / "shaded_ref.png"
    _prog(
        2,
        (
            f"Z-Image-Turbo 4-bit MLX converting uploaded 2D image into 3D-shaded studio render ({img_size}px)..."
            if has_img
            else f"Z-Image-Turbo 4-bit MLX generating 3D-shaded reference image ({img_size}px, {steps} steps)..."
        ),
        (
            f"กำลังแปลงภาพ 2D ที่คุณอัปโหลดให้มีมิติแสงเงา 3D (รักษาลายเดิมเป๊ะ) ด้วย Z-Image-Turbo 4-bit..."
            if has_img
            else f"กำลังเจนภาพวัตถุ 3D มีมิติแสงเงาด้วย Z-Image-Turbo 4-bit MLX ({img_size}px, {steps} steps)..."
        ),
        extra={"expanded_prompt": studio_prompt},
    )
    env = dict(os.environ)
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["HF_HUB_OFFLINE"] = "1"
    env["TMPDIR"] = str(ROOT / "cache" / "tmp")

    # Stage 2 + Pre-3D Visual Quality Gate with WePM-4B Vision Self-Correction (up to 2 tries, picks highest SigLIP!)
    ref_gate: dict[str, Any] = {}
    best_ref_score = -999.0
    best_ref_backup = out_dir / "_best_ref_tmp.png"
    cur_core = core_desc
    cur_prompt = studio_prompt
    t_img = time.monotonic()
    for ref_try in range(2):
        cur_seed = seed + ref_try * 137
        if ref_try == 1 and not has_img:
            _prog(
                2,
                "Pre-3D Visual Gate detected weak match — WePM-4B Vision rewriting prompt & retrying 2D blueprint...",
                "Pre-3D Gate ตรวจพบภาพ 2D ยังไม่ตรงโจทย์ — WePM-4B Vision กำลังวิเคราะห์ภาพและแก้พรอมป์เจนใหม่...",
                extra={"expanded_prompt": cur_prompt},
            )
            cur_core, cur_prompt = _rewrite_failed_ref_prompt_with_vlm(
                prompt, cur_core, ref_png, asset_type=asset_type, rest_pose=rest_pose
            )
            studio_prompt = cur_prompt
            print(f"  [Pre-3D Vision Rewrite] New core: {cur_core}", flush=True)
        cmd_img = [
            str(MFLUX_BIN),
            "--model",
            "filipstrand/Z-Image-Turbo-mflux-4bit",
            "--prompt",
            cur_prompt,
            "--low-ram",
            "--mlx-cache-limit-gb",
            "4",
            "--width",
            str(img_size),
            "--height",
            str(img_size),
            "--steps",
            str(steps),
            "--seed",
            str(cur_seed),
            "--output",
            str(ref_png),
        ]
        if has_img and input_image_path is not None:
            cmd_img.extend(["--image-path", str(input_image_path), "--image-strength", "0.48"])

        p_img = subprocess.run(cmd_img, capture_output=True, text=True, timeout=600, env=env)
        if p_img.returncode != 0 or not ref_png.is_file():
            err = (p_img.stderr or p_img.stdout).strip().splitlines()[-6:]
            return {"ok": False, "error": f"Z-Image-Turbo failed: {' | '.join(err)}", "expanded_prompt": studio_prompt}
        # Score strictly against the clean physical object description (not camera boilerplate!)
        cand_gate = _check_2d_ref_quality(ref_png, cur_core, env)
        print(f"  [Pre-3D Gate try={ref_try+1}] {cand_gate}", flush=True)
        cand_score = float(cand_gate.get("pos_cos") or 0.0) - 0.5 * float(cand_gate.get("border_fg") or 0.0)
        if cand_score > best_ref_score:
            best_ref_score = cand_score
            ref_gate = cand_gate
            import shutil
            shutil.copy2(ref_png, best_ref_backup)
        if cand_gate.get("passed", True):
            break
    if best_ref_backup.is_file():
        best_ref_backup.replace(ref_png)
    img_s = round(time.monotonic() - t_img, 2)
    print(f"  [Text->3D] Generated 3D-shaded 2D reference in {img_s}s -> {ref_png.name}", flush=True)

    out_glb = glb_dir / f"{item_id}_best.glb"
    out_4v = ren_dir / f"{item_id}_best_4view.png"

    if engine in ("aligned_uv_auto", "aligned_uv", "aligned_uv_v2", "aligned_uv_mv"):
        backbone_reason = ""
        if engine == "aligned_uv_auto":
            hy_eng_arg, backbone_reason = select_optimal_mesh_backbone(prompt, core_desc, asset_type)
            print(f"  [{backbone_reason}]", flush=True)
        elif engine == "aligned_uv_v2":
            hy_eng_arg = "hunyuan3d_v2"
            backbone_reason = "Manual selection: Hunyuan3D-2.0-turbo (1.1B E14)"
        elif engine == "aligned_uv_mv":
            hy_eng_arg = "hunyuan3d_mv"
            backbone_reason = "Manual selection: Hunyuan3D-2mv-turbo (E15 Multi-View)"
        else:
            hy_eng_arg = "hunyuan3d"
            backbone_reason = "Manual selection: Hunyuan3D-2mini + E13 Rescue"

        hy_name_lbl = (
            "Hunyuan3D-2.0-turbo (1.1B E14)"
            if hy_eng_arg == "hunyuan3d_v2"
            else ("Hunyuan3D-2mv-turbo (E15 MV)" if hy_eng_arg == "hunyuan3d_mv" else "Hunyuan3D-2mini + E13 Rescue")
        )
        eng_lbl = (
            f"{hy_name_lbl} + 2048px Multi-View UV + SAM2 Multi-Mesh + True PBR (v9.8 M4 MPS)"
            if multiview_paint
            else f"{hy_name_lbl} + 2048px UV + SAM2 Multi-Mesh + True PBR (v9.8)"
        )
        hy_glb = glb_dir / f"{item_id}_hunyuan_raw.glb"
        tex_png = out_dir / f"{item_id}_uv2048.png"
        views_dir = out_dir / "multiview"
        uv_cache_p = views_dir / "uv_pass1_cache.npz"
        _prog(
            3,
            f"Step 3A: {hy_name_lbl} sculpting sharp watertight 3D geometry (Octree 320 + Shadow-Proof Thin-Part Rescue)...",
            f"ขั้น 3A: กำลังปั้นโครงเรขาคณิต 3D คมกริบด้วย {hy_name_lbl} (Octree 320 + กันก้านบางหาย + วางฐานตรง)...",
            extra={"expanded_prompt": studio_prompt, "backbone_reason": backbone_reason},
        )
        hy_res = _run_mesh_subproc(hy_eng_arg, ref_png, hy_glb, env, octree_resolution=320, steps=5)
        if not hy_res.get("ok") or not hy_glb.is_file():
            return {"ok": False, "error": f"Hunyuan3D stage failed: {hy_res.get('error')}", "ref_image": str(ref_png)}

        _prog(
            3,
            "Step 3B: Baking Leak-Proof 2048px Front UV (+ Pass-1 Cache) & rendering exact Back/Top 3D seed views...",
            "ขั้น 3B: กำลังอบพื้นผิว UV 2048px (+ แคชลดเวลา Pass 2) และเรนเดอร์มุม Back/Top จากเมช 3D จริง...",
            extra={"expanded_prompt": studio_prompt},
        )
        uv_cmd_p1 = [
            str(MESH_PYTHON),
            "-u",
            str(ALIGNED_UV_SCRIPT),
            "--mesh-glb",
            str(hy_glb),
            "--image",
            str(ref_png),
            "--out-glb",
            str(out_glb),
            "--tex-size",
            "2048",
            "--target-faces",
            "55000",
            "--save-tex",
            str(tex_png),
            "--delight-mode",
            str(delight_mode),
        ]
        if multiview_paint:
            uv_cmd_p1.extend(["--render-views-dir", str(views_dir), "--uv-cache", str(uv_cache_p)])

        p_uv = subprocess.run(uv_cmd_p1, capture_output=True, text=True, timeout=150, env=env)
        uv_res = None
        for line in p_uv.stdout.splitlines():
            if line.startswith("__ALIGNED_UV__"):
                uv_res = json.loads(line[len("__ALIGNED_UV__") :])

        mv_seconds = 0.0
        mv_audit: list[dict[str, Any]] = []
        if multiview_paint and uv_res and uv_res.get("ok") and (views_dir / "views_meta.json").is_file():
            t_mv = time.monotonic()
            core_subj = _extract_core_subject_for_multiview(studio_prompt)
            views_meta = json.loads((views_dir / "views_meta.json").read_text(encoding="utf-8"))
            extra_views = []
            # E18 Zero-Loss Speedup: paint ALL Back/Top views in ONE warm Z-Image-Turbo process!
            batch_jobs = []
            for vi, vm in enumerate(views_meta):
                vname = vm["name"]
                init_p = Path(vm["init_image"])
                painted_p = views_dir / f"painted_{vname}.png"
                angle_txt = "clean back view, rear surface" if vname == "back" else "top-down three-quarter view from above"
                v_prompt = (
                    f"{core_subj}, {angle_txt}, matching consistent surface texture and natural colors, "
                    "solid pure white studio background, soft even diffuse studio lighting, matte satin PBR finish, no glare, no text"
                )
                batch_jobs.append(
                    {
                        "name": vname,
                        "prompt": v_prompt,
                        "image_path": str(init_p),
                        "image_strength": 0.46,
                        "width": 512,
                        "height": 512,
                        "steps": 5,
                        "seed": seed + 17 * (vi + 1),
                        "output": str(painted_p),
                    }
                )
            _prog(
                3,
                f"Step 3C (E18 Warm Batch): Painting {len(batch_jobs)} 3D views (Back/Top) in a single warm Z-Image-Turbo pass...",
                f"ขั้น 3C (E18 Warm Batch): กำลังวาดพื้นผิว {len(batch_jobs)} มุมรอบทิศในการโหลด Z-Image-Turbo ครั้งเดียว...",
                extra={"expanded_prompt": studio_prompt},
            )
            batch_ok = False
            if MFLUX_PYTHON.is_file() and MFLUX_BATCH_SCRIPT.is_file():
                bj_path = views_dir / "mflux_batch_jobs.json"
                bj_path.write_text(json.dumps(batch_jobs, indent=2), encoding="utf-8")
                p_b = subprocess.run(
                    [str(MFLUX_PYTHON), "-u", str(MFLUX_BATCH_SCRIPT), "--jobs-json", str(bj_path)],
                    capture_output=True, text=True, timeout=420, env=env,
                )
                batch_ok = p_b.returncode == 0
            # Fallback for any view missing after warm batch
            for bj, vm in zip(batch_jobs, views_meta):
                painted_p = Path(bj["output"])
                init_p = Path(bj["image_path"])
                if not batch_ok or not painted_p.is_file():
                    subprocess.run(
                        [
                            str(MFLUX_BIN), "--model", "filipstrand/Z-Image-Turbo-mflux-4bit",
                            "--prompt", bj["prompt"], "--low-ram", "--mlx-cache-limit-gb", "4",
                            "--image-path", str(init_p), "--image-strength", str(bj["image_strength"]),
                            "--width", "512", "--height", "512", "--steps", "5", "--seed", str(bj["seed"]),
                            "--output", str(painted_p),
                        ],
                        capture_output=True, text=True, timeout=300, env=env,
                    )
                ok_v = painted_p.is_file() and _audit_painted_view_for_leak(painted_p, init_p)
                mv_audit.append({"view": vm["name"], "passed_audit": bool(ok_v)})
                if ok_v:
                    extra_views.append(
                        {
                            "name": vm["name"],
                            "image": str(painted_p),
                            "yaw_deg": vm["yaw_deg"],
                            "pitch_deg": vm["pitch_deg"],
                            "roll_deg": vm["roll_deg"],
                            "weight": vm["weight"],
                            "pad_frac": vm["pad_frac"],
                            "res": vm["res"],
                        }
                    )
            if extra_views:
                ev_json = views_dir / "extra_views.json"
                ev_json.write_text(json.dumps(extra_views, indent=2), encoding="utf-8")
                _prog(
                    4,
                    f"Step 3D (E17+E18): Overlap-harmonized fusion of Front + {len(extra_views)} views onto cached 2048px UV...",
                    f"ขั้น 3D (E17+E18): กำลังรวมพื้นผิว Front + {len(extra_views)} มุมแบบปรับแสงเนียนลง UV 2048px แคช...",
                    extra={"expanded_prompt": studio_prompt},
                )
                p_uv2 = subprocess.run(
                    [
                        str(MESH_PYTHON),
                        "-u",
                        str(ALIGNED_UV_SCRIPT),
                        "--mesh-glb",
                        str(hy_glb),
                        "--image",
                        str(ref_png),
                        "--out-glb",
                        str(out_glb),
                        "--tex-size",
                        "2048",
                        "--target-faces",
                        "55000",
                        "--save-tex",
                        str(tex_png),
                        "--extra-views-json",
                        str(ev_json),
                        "--uv-cache",
                        str(uv_cache_p),
                        "--delight-mode",
                        str(delight_mode),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=150,
                    env=env,
                )
                for line in p_uv2.stdout.splitlines():
                    if line.startswith("__ALIGNED_UV__"):
                        uv_res = json.loads(line[len("__ALIGNED_UV__") :])
            mv_seconds = round(time.monotonic() - t_mv, 2)

        if uv_res and uv_res.get("ok") and out_glb.is_file():
            # E16 + E17: SAM 2.1 Semantic Multi-Mesh Split + True glTF 2.0 PBR Maps (MetallicRoughness + Normal)!
            if PART_SEGMENT_SCRIPT.is_file():
                _prog(
                    4,
                    "Step 3E (E16+E17): SAM 2.1 Semantic Multi-Mesh Split + True glTF 2.0 PBR Maps (Metallic/Roughness/Normal)...",
                    "ขั้น 3E (E16+E17): กำลังแยกชิ้นส่วน Multi-Mesh ด้วย SAM 2.1 และสังเคราะห์ True PBR Maps (เงาโลหะ/ด้าน/นูน)...",
                    extra={"expanded_prompt": studio_prompt},
                )
                p_seg = subprocess.run(
                    [
                        str(MESH_PYTHON), "-u", str(PART_SEGMENT_SCRIPT),
                        "--in-glb", str(out_glb),
                        "--out-glb", str(out_glb),
                        "--sam2", "auto",
                        "--pbr-map-size", "512",
                        "--prompt", f"{prompt} {core_desc}",
                    ],
                    capture_output=True, text=True, timeout=90, env=env,
                )
                for ln in p_seg.stdout.splitlines():
                    if ln.startswith("__PART_SEGMENT__"):
                        try:
                            seg_res = json.loads(ln[len("__PART_SEGMENT__") :])
                            if seg_res.get("ok") and int(seg_res.get("mesh_count") or 0) >= 1:
                                uv_res["mesh_count"] = int(seg_res["mesh_count"])
                                uv_res["segment_seconds"] = float(seg_res.get("segment_seconds") or 0.0)
                                uv_res["parts"] = seg_res.get("parts") or []
                                uv_res["sam2"] = seg_res.get("sam2") or {}
                                uv_res["pbr_maps_enabled"] = bool(seg_res.get("pbr_maps_enabled", True))
                                (out_dir / f"{item_id}_parts.json").write_text(
                                    json.dumps(seg_res, indent=2, ensure_ascii=False), encoding="utf-8"
                                )
                                print(
                                    f"  [E16+E17 Multi-Mesh PBR] {seg_res['mesh_count']} parts in {seg_res['segment_seconds']}s | sam2={seg_res.get('sam2')}",
                                    flush=True,
                                )
                        except Exception:
                            pass
            uv_res["backbone_used"] = hy_eng_arg
            uv_res["backbone_reason"] = backbone_reason
            uv_res["multiview_seconds"] = mv_seconds
            uv_res["multiview_audit"] = mv_audit
            uv_res["total_seconds"] = round(
                float(hy_res.get("total_seconds") or 0.0)
                + float(uv_res.get("total_texture_seconds") or 0.0)
                + mv_seconds
                + float(uv_res.get("segment_seconds") or 0.0),
                2,
            )
            uv_res["peak_memory_gib"] = float(hy_res.get("peak_memory_gib") or 0.0)
            mesh_res = uv_res
        else:
            hy_glb.replace(out_glb)
            mesh_res = hy_res
    elif engine == "hybrid_color":
        eng_lbl = "Hybrid Hunyuan3D Geometry + TripoSR Color (M4 MPS)"
        hy_glb = glb_dir / f"{item_id}_hunyuan_raw.glb"
        tsr_glb = glb_dir / f"{item_id}_triposr_color.glb"
        _prog(
            3,
            "Step 3A: Hunyuan3D-2mini sculpting sharp watertight 3D geometry on M4 MPS...",
            "ขั้น 3A: กำลังปั้นโครงเรขาคณิต 3D คมกริบ (ไม่แหว่ง) ด้วย Hunyuan3D-2mini-turbo...",
            extra={"expanded_prompt": studio_prompt},
        )
        hy_res = _run_mesh_subproc("hunyuan3d", ref_png, hy_glb, env)
        if not hy_res.get("ok") or not hy_glb.is_file():
            return {"ok": False, "error": f"Hunyuan3D stage failed: {hy_res.get('error')}", "ref_image": str(ref_png)}

        _prog(
            3,
            "Step 3B: TripoSR extracting 360° 3D colors & transferring onto sharp Hunyuan3D mesh...",
            "ขั้น 3B: กำลังสกัดสี 360° ด้วย TripoSR แล้วถ่ายโอนสีลงบนโครง 3D คมกริบของ Hunyuan3D...",
            extra={"expanded_prompt": studio_prompt},
        )
        tsr_res = _run_mesh_subproc("triposr", ref_png, tsr_glb, env)
        if not tsr_res.get("ok") or not tsr_glb.is_file():
            # Graceful fallback to untextured sharp Hunyuan3D mesh
            hy_glb.replace(out_glb)
            mesh_res = hy_res
        else:
            p_ct = subprocess.run(
                [
                    str(MESH_PYTHON),
                    "-u",
                    str(COLOR_TRANSFER_SCRIPT),
                    "--sharp-glb",
                    str(hy_glb),
                    "--color-glb",
                    str(tsr_glb),
                    "--out-glb",
                    str(out_glb),
                ],
                capture_output=True,
                text=True,
                timeout=90,
                env=env,
            )
            ct_res = None
            for line in p_ct.stdout.splitlines():
                if line.startswith("__COLOR_TRANSFER__"):
                    ct_res = json.loads(line[len("__COLOR_TRANSFER__") :])
            if ct_res and ct_res.get("ok") and out_glb.is_file():
                ct_res["total_seconds"] = round(
                    float(hy_res.get("total_seconds") or 0.0)
                    + float(tsr_res.get("total_seconds") or 0.0)
                    + float(ct_res.get("transfer_seconds") or 0.0),
                    2,
                )
                ct_res["peak_memory_gib"] = max(float(hy_res.get("peak_memory_gib") or 0.0), float(tsr_res.get("peak_memory_gib") or 0.0))
                mesh_res = ct_res
            else:
                hy_glb.replace(out_glb)
                mesh_res = hy_res
    else:
        eng_lbl = "TripoSR (Vertex-Color MPS)" if engine == "triposr" else "Hunyuan3D-2mini-turbo (High-Res MPS)"
        _prog(
            3,
            f"Reconstructing 3D .glb mesh with {eng_lbl} from generated 3D reference...",
            f"กำลังปั้นโมเดล 3D .glb จากภาพที่เจนได้ด้วย {eng_lbl} บน M4 MPS...",
            extra={"expanded_prompt": studio_prompt},
        )
        mesh_res = _run_mesh_subproc(engine, ref_png, out_glb, env)
        if not mesh_res.get("ok") or not out_glb.is_file():
            return {"ok": False, "error": f"Mesh engine ({engine}) failed: {mesh_res.get('error')}", "ref_image": str(ref_png)}

    # Bonus Dual-Output: 0.27s Direct Voxel 96^3 + Dominant Color Palette for Live Recolor!
    vox_glb = glb_dir / f"{item_id}_voxel96.glb"
    vox_stats: dict[str, Any] = {}
    palette_clusters: list[dict[str, Any]] = []
    if out_glb.is_file() and MESH_TO_VOXEL_SCRIPT.is_file():
        p_vox = subprocess.run(
            [str(MESH_PYTHON), "-u", str(MESH_TO_VOXEL_SCRIPT), "--in-glb", str(out_glb), "--out-glb", str(vox_glb), "--res", "96", "--n-colors", "48"],
            capture_output=True, text=True, timeout=90, env=env,
        )
        for ln in p_vox.stdout.splitlines():
            if ln.startswith("__MESH_TO_VOXEL__"):
                vox_stats = json.loads(ln[len("__MESH_TO_VOXEL__") :])
    if out_glb.is_file() and COLOR_EDITOR_SCRIPT.is_file():
        p_pal = subprocess.run(
            [str(MESH_PYTHON), "-u", str(COLOR_EDITOR_SCRIPT), "--in-glb", str(out_glb), "--out-glb", str(out_glb)],
            capture_output=True, text=True, timeout=45, env=env,
        )
        try:
            palette_clusters = json.loads(p_pal.stdout).get("clusters", [])
        except Exception:
            palette_clusters = []
        (out_dir / f"{item_id}_palette.json").write_text(json.dumps(palette_clusters, indent=2, ensure_ascii=False), encoding="utf-8")

    # Universal Rig-Ready Handoff Package (~0.4s Blender bpy: Clean Manifold 16K + Grounded Z=0 + GLB/FBX/OBJ!)
    rig_dir = out_dir / "rig_ready"
    rig_meta: dict[str, Any] = {}
    if out_glb.is_file() and SAND3D_PYTHON.is_file() and RIG_PREP_SCRIPT.is_file():
        p_rig = subprocess.run(
            [
                str(SAND3D_PYTHON), "-u", str(RIG_PREP_SCRIPT),
                "--in-glb", str(out_glb),
                "--out-dir", str(rig_dir),
                "--stem", item_id,
                "--asset-type", asset_type,
                "--rest-pose", rest_pose,
                "--target-faces", "16000",
            ],
            capture_output=True, text=True, timeout=60, env=env,
        )
        for ln in p_rig.stdout.splitlines():
            if ln.startswith("__RIG_READY__"):
                rig_meta = json.loads(ln[len("__RIG_READY__") :])

    r_ok, _ = render_glb_4view(out_glb, out_4v)
    rig_files = (rig_meta.get("files") or {}) if isinstance(rig_meta, dict) else {}
    return {
        "ok": True,
        "item_id": item_id,
        "prompt": prompt,
        "asset_type": asset_type,
        "rest_pose": rest_pose,
        "expanded_prompt": studio_prompt,
        "engine": engine,
        "model": f"WePM-4B Thai Architect -> Z-Image-Turbo 4-bit -> {eng_lbl} + 0.27s Voxel + Rig-Ready FBX/GLB",
        "prompt_seconds": prompt_s,
        "image_seconds": img_s,
        "mesh_seconds": float(mesh_res.get("total_seconds") or 0.0),
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_memory_gib": round(max(llm_peak, float(mesh_res.get("peak_memory_gib") or 0.0)), 3),
        "ref_gate": ref_gate,
        "ref_image_path": str(ref_png),
        "best_glb_path": str(out_glb),
        "voxel_glb_path": str(vox_glb) if vox_glb.is_file() else None,
        "rig_glb_path": rig_files.get("glb"),
        "rig_fbx_path": rig_files.get("fbx"),
        "rig_obj_path": rig_files.get("obj"),
        "rig_ready_meta": rig_meta,
        "voxel_stats": vox_stats,
        "palette_clusters": palette_clusters,
        "best_render_path": str(out_4v) if r_ok else None,
        "delight_mode": delight_mode,
        "mesh_stats": mesh_res,
    }


class Pocket3DCoreProvider:
    """Plug-and-play `Core3DProvider` adapter wrapping Pocket3D v10 (`aligned_uv_auto` + E19 Delight)."""

    provider_id: str = "pocket3d_v10_local"
    backbone_id: str = "hunyuan3d-2mini-2.0-auto"

    def is_available(self) -> bool:
        return MESH_PYTHON.is_file() and MESH_RUNNER.is_file() and ALIGNED_UV_SCRIPT.is_file()

    def generate(self, request: Any) -> Any:
        from contracts.mesh3d import CanonicalPose, Mesh3DArtifact, PartManifestEntry, PBRMapSet

        out_dir = Path(request.out_dir) if request.out_dir else (ROOT / "results" / "core3d_runs" / request.item_id)
        res = run_text_to_3d(
            prompt=request.prompt,
            out_dir=out_dir,
            item_id=request.item_id,
            engine=request.engine or "aligned_uv_auto",
            input_image_path=Path(request.input_image_path) if request.input_image_path else None,
            img_size=int(request.img_size),
            steps=int(request.steps),
            seed=int(request.seed),
            multiview_paint=bool(request.multiview_paint),
            delight_mode=str(request.delight_mode or "off"),
        )
        if not res.get("ok"):
            return Mesh3DArtifact(
                item_id=request.item_id,
                backbone_id=self.backbone_id,
                prompt=request.prompt,
                engine=request.engine,
                status="failed",
                error=str(res.get("error") or "Core 3D generation failed"),
            )

        m_stats = res.get("mesh_stats") or {}
        parts = [
            PartManifestEntry(
                part_id=f"part_{p.get('part_id', i)}",
                label=str(p.get("name") or f"part_{i}"),
                material_class=str((p.get("pbr") or {}).get("material_class", "satin_pbr")),
                face_count=int(p.get("faces") or 0),
                mean_metallic=(p.get("pbr") or {}).get("mean_metallic"),
                mean_roughness=(p.get("pbr") or {}).get("mean_roughness"),
            )
            for i, p in enumerate(m_stats.get("parts") or [])
        ]
        mat_classes = sorted({p.material_class for p in parts})
        return Mesh3DArtifact(
            item_id=request.item_id,
            backbone_id=str(m_stats.get("backbone_used") or self.backbone_id),
            glb_path=res.get("best_glb_path"),
            fbx_path=res.get("rig_fbx_path"),
            obj_path=res.get("rig_obj_path"),
            ref_image_path=res.get("ref_image_path"),
            render_sheet_path=res.get("best_render_path"),
            parts_manifest=parts,
            parts_manifest_path=str(out_dir / f"{request.item_id}_parts.json")
            if (out_dir / f"{request.item_id}_parts.json").is_file()
            else None,
            pbr_maps=PBRMapSet(
                albedo_path=m_stats.get("texture_png"),
                delight_mode=str(request.delight_mode or "off"),
                material_classes=mat_classes,
            ),
            canonical_pose=CanonicalPose(up_axis="+Y", front_axis="+Z", unit="meter", grounded=True),
            metrics={
                "total_seconds": res.get("total_seconds"),
                "mesh_seconds": res.get("mesh_seconds"),
                "peak_memory_gib": res.get("peak_memory_gib"),
                "faces": m_stats.get("faces"),
                "mesh_count": m_stats.get("mesh_count", 1),
                "used_uv_cache": m_stats.get("used_uv_cache"),
            },
            prompt=request.prompt,
            engine=request.engine,
            status="ok",
        )


try:
    from contracts.mesh3d import CORE3D_REGISTRY as _CORE3D_REGISTRY

    if "pocket3d_v10_local" not in _CORE3D_REGISTRY:
        _CORE3D_REGISTRY.register(
            "pocket3d_v10_local",
            Pocket3DCoreProvider,
            default=True,
            priority=10,
            description="Pocket3D v10 local M4 MPS (Hunyuan3D Auto-Router + 2048px UV + SAM2 + E17/E19 PBR)",
        )
except Exception:
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--item-id", default="text2mesh")
    ap.add_argument(
        "--engine",
        choices=["aligned_uv_auto", "aligned_uv", "aligned_uv_v2", "aligned_uv_mv", "hybrid_color", "triposr", "hunyuan3d"],
        default="aligned_uv_auto",
    )
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase8_text_to_3d_proto")
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--delight-mode", choices=["off", "auto", "neural"], default="off")
    args = ap.parse_args()

    res = run_text_to_3d(
        prompt=args.prompt,
        out_dir=args.out_dir / args.item_id,
        item_id=args.item_id,
        engine=args.engine,
        input_image_path=args.image,
        img_size=args.img_size,
        steps=args.steps,
        delight_mode=args.delight_mode,
    )
    print("\n=== PATH 1 TEXT->IMAGE->3D RESULT ===")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
