"""Phase 10 / E07 Official Track A v5 Benchmark:
Fine-Tuned Dual-Model Local Pipeline (`Pocket3D-Architect-4B-v5-MLX` + `Pocket3D-Coder-7B-v5-MLX-4bit`)
vs Untuned Baseline (`WePM-4B` + `Qwen2.5-Coder-7B-Instruct-4bit`).

Evaluates 10 objects 100% locally on MacBook Air M4 16 GB:
  - Suite 1 (5 Matched Track A Diagnostic Objects): Ultra Ball (2D->3D), Pokéball (2D->3D),
    Retro Leica Camera, Over-Ear Headphones, Architect Desk Lamp
  - Suite 2 (5 Strictly Held-Out Zero-Shot OOD Objects NEVER in Training):
    Vintage Teapot, Studio Condenser Mic, Championship Trophy Cup, Space Rocket Ship,
    SimReady-10 Held-Out Hammer (`simready-tool_hammer_a03`)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

sys.path.insert(0, str(ROOT / "src"))
from studio.multipart_architect import run_multipart_architect  # noqa: E402

MODELS_DIR = ROOT / "models"
DEFAULT_ARCH_V5 = MODELS_DIR / "Pocket3D-Architect-4B-v5-MLX"
DEFAULT_CODER_V5 = MODELS_DIR / "Pocket3D-Coder-7B-v5-MLX-4bit"

SUITE1_MATCHED = [
    {
        "item_id": "ultraball_v5",
        "suite": "matched_5",
        "prompt": "Ultra Ball จาก Pokemon ทรงกลม 3D แยกชิ้นส่วนจริง ฝาบนสีดำเข้มมีลายตัว H สีเหลืองโค้งแนบผิวเชื่อมคานด้านบนครบ ฝาล่างสีขาว แถบคาดกลางสีดำ และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        "image": ROOT / "web/assets/live/gen_52743eb9/input_image.png",
    },
    {
        "item_id": "pokeball_v5",
        "suite": "matched_5",
        "prompt": "Pokeball ทรงกลม 3D แยกชิ้นส่วนจริง ฝาบนสีแดงเงา ฝาล่างสีขาวเงา แถบคาดกลางสีดำด้าน และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        "image": ROOT / "web/assets/live/gen_584b95bb/input_image.png",
    },
    {
        "item_id": "retro_camera_v5",
        "suite": "matched_5",
        "prompt": "กล้องถ่ายรูปฟิล์มเรโทรสไตล์ไลก้า ตัวบอดี้สี่เหลี่ยมหุ้มหนังสีดำด้าน แผ่นบนและล่างเป็นโลหะเงินสี่เหลี่ยมขัดเงา เลนส์ทรงกระบอกสัดส่วนสมจริงยื่นออกมาด้านหน้า (-Y) พร้อมกระจกเลนส์และวงแหวนปรับโฟกัส ช่องมองภาพ แป้นหมุนตั้งค่า และปุ่มชัตเตอร์ทองเหลืองด้านบน (+Z)",
        "image": None,
    },
    {
        "item_id": "headphones_v5",
        "suite": "matched_5",
        "prompt": "หูฟังครอบหู Over-Ear หรูหราสีดำด้านตกแต่งวงแหวนทองเหลือง มีแถบคาดหัวโค้งหุ้มหนังเชื่อมต่อก้านโลหะซ้ายขวา ถ้วยหูฟังซ้ายขวาหันเข้าหากัน และฟองน้ำหูฟังวงกลมหนานุ่ม",
        "image": None,
    },
    {
        "item_id": "desk_lamp_v5",
        "suite": "matched_5",
        "prompt": "โคมไฟตั้งโต๊ะสถาปนิกสไตล์มินิมอล ฐานกลมเซรามิกสีเทาเข้ม ก้านโลหะทองเหลืองโค้งยาวเชื่อมต่อโป๊ะโคมทรงกรวยสีเขียวเข้มด้านในสว่างอุ่น และสวิตช์ปุ่มกดทองเหลืองบนฐาน",
        "image": None,
    },
]

SUITE2_UNSEEN_OOD = [
    {
        "item_id": "ood_vintage_teapot",
        "suite": "unseen_ood_5",
        "prompt": "กาน้ำชาเซรามิกวินเทจสีเขียวเข้ม ตัวกาทรงกลมป่อง ฝาปิดด้านบนพร้อมลูกบิดทองเหลือง พวยกาโค้งยื่นด้านหน้า (-Y) และหูจับโค้งด้านหลัง (+Y)",
        "image": None,
    },
    {
        "item_id": "ood_studio_mic",
        "suite": "unseen_ood_5",
        "prompt": "ไมโครโฟนคอนเดนเซอร์สตูดิโอตั้งโต๊ะ ฐานกลมโลหะสีดำด้าน ก้านตั้งและขายึดรูปตัว U ตัวไมค์ทรงกระบอกสีดำมีหัวตะแกรงโลหะสีเงินด้านบนและปุ่มหมุนปรับเกนทองเหลืองด้านหน้า",
        "image": None,
    },
    {
        "item_id": "ood_trophy_cup",
        "suite": "unseen_ood_5",
        "prompt": "ถ้วยรางวัลแชมป์สีทองเหลืองเงา ฐานสี่เหลี่ยมหินอ่อนสีดำ ก้านถ้วยกลึงทรงสวย ตัวถ้วยปากบานด้านบน และหูจับโค้ง 2 ข้างซ้ายขวา",
        "image": None,
    },
    {
        "item_id": "ood_space_rocket",
        "suite": "unseen_ood_5",
        "prompt": "จรวดอวกาศ 3D ทรงกระบอกสีขาว หัวจรวดกรวยแหลมสีแดง มีช่องหน้าต่างกลมขอบโลหะพร้อมกระจกสีฟ้าด้านหน้า (-Y) ฐานท่อไอพ่นสีเทา และครีบหางสีแดง 3 แฉกที่ฐาน",
        "image": None,
    },
    {
        "item_id": "ood_simready_hammer",
        "suite": "unseen_ood_5",
        "prompt": "Claw hammer hand tool from reference image with long straight cylindrical handle and forged metal dual-claw hammer head.",
        "image": ROOT / "data/sand3d_simready/renders/simready-tool_hammer_a03.png",
    },
]


def _make_grid(items: list[dict], out_path: Path, cols: int = 5, tile: int = 360) -> None:
    rows = max(1, (len(items) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile, rows * (tile + 36)), (242, 243, 245))
    draw = ImageDraw.Draw(canvas)
    for i, it in enumerate(items):
        r, c = i // cols, i % cols
        x0, y0 = c * tile, r * (tile + 36)
        hp = it.get("hero") or it.get("render_4view")
        if hp and Path(hp).is_file():
            im = Image.open(hp).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        else:
            draw.rectangle([(x0 + 8, y0 + 8), (x0 + tile - 8, y0 + tile - 8)], fill=(220, 210, 210))
            draw.text((x0 + 24, y0 + tile // 2), "BUILD FAILED", fill=(160, 30, 30))
        lbl = f"{it['item_id']} | m={it['meshes']} | conn={it['connected_ok']} | C={it['composite']:.2f}"
        draw.rectangle([(x0, y0 + tile), (x0 + tile, y0 + tile + 36)], fill=(24, 28, 36))
        draw.text((x0 + 10, y0 + tile + 10), lbl, fill=(240, 242, 246))
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["all", "matched", "ood"], default="all")
    ap.add_argument("--arch-dir", type=Path, default=DEFAULT_ARCH_V5)
    ap.add_argument("--coder-dir", type=Path, default=DEFAULT_CODER_V5)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase10_track_a_v5_e07")
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    if args.suite in ("all", "matched"):
        cases.extend(SUITE1_MATCHED)
    if args.suite in ("all", "ood"):
        cases.extend(SUITE2_UNSEEN_OOD)

    t_all = time.monotonic()
    summary: list[dict] = []
    for c in cases:
        iid = c["item_id"]
        print(f"\n==================== [{c['suite']}] {iid} ====================", flush=True)
        res = run_multipart_architect(
            prompt=c["prompt"],
            out_dir=out_dir / iid,
            item_id=iid,
            image_path=c["image"],
            coder_dir=args.coder_dir,
            vlm_dir=args.arch_dir,
            max_visual_rounds=args.rounds,
            max_code_retries=3,
            cycles_samples=16,
        )
        row = {
            "item_id": iid,
            "suite": c["suite"],
            "ok": res["ok"],
            "connected_ok": res["connected_ok"],
            "component_count": res["component_count"],
            "max_part_gap_mm": res["max_part_gap_mm"],
            "blueprint_valid_json": bool(res.get("blueprint")),
            "meshes": res["mesh_count"],
            "faces": res["faces"],
            "params_count": res["params_count"],
            "best_round": res["best_round"],
            "reward": res["best_reward"],
            "composite": res["best_composite"],
            "peak_gib": res["peak_memory_gib"],
            "seconds": res["total_seconds"],
            "hero": res["best_hero_path"],
            "render_4view": res["best_render_path"],
            "render_diff": res["best_diff_path"],
        }
        summary.append(row)
        print("E07 ROW:", json.dumps(row, ensure_ascii=False), flush=True)
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "arch_model": args.arch_dir.name,
                    "coder_model": args.coder_dir.name,
                    "elapsed_s": round(time.monotonic() - t_all, 1),
                    "items": summary,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    matched_rows = [r for r in summary if r["suite"] == "matched_5"]
    ood_rows = [r for r in summary if r["suite"] == "unseen_ood_5"]
    if matched_rows:
        _make_grid(matched_rows, out_dir / "e07_matched5_grid.png", cols=5)
    if ood_rows:
        _make_grid(ood_rows, out_dir / "e07_unseen_ood5_grid.png", cols=5)
    print("\n=== E07 TRACK A v5 BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
