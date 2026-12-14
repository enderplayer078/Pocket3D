"""Track A (Pocket3D v5) Local M4 PoC Benchmark Runner (0 Colab Units)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

sys.path.insert(0, str(ROOT / "src"))
from studio.multipart_architect import run_multipart_architect  # noqa: E402


CASES = [
    {
        "item_id": "ultraball_v5",
        "prompt": "Ultra Ball จาก Pokemon ทรงกลม 3D แยกชิ้นส่วนจริง ฝาบนสีดำเข้มมีลายตัว H สีเหลืองโค้งแนบผิว ฝาล่างสีขาว แถบคาดกลางสีดำ และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        "image": ROOT / "web/assets/live/gen_52743eb9/input_image.png",
    },
    {
        "item_id": "pokeball_v5",
        "prompt": "Pokeball ทรงกลม 3D แยกชิ้นส่วนจริง ฝาบนสีแดงเงา ฝาล่างสีขาวเงา แถบคาดกลางสีดำด้าน และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        "image": ROOT / "web/assets/live/gen_584b95bb/input_image.png",
    },
    {
        "item_id": "retro_camera_v5",
        "prompt": "กล้องถ่ายรูปฟิล์มเรโทรสไตล์ไลก้า ตัวบอดี้สี่เหลี่ยมหุ้มหนังสีดำด้าน แผ่นบนและล่างเป็นโลหะเงินขัดเงา มีเลนส์ทรงกระบอกยื่นออกมาด้านหน้า (-Y) พร้อมกระจกเลนส์และวงแหวนปรับโฟกัส ช่องมองภาพ แป้นหมุนตั้งค่า และปุ่มชัตเตอร์ทองเหลืองด้านบน (+Z)",
        "image": None,
    },
    {
        "item_id": "headphones_v5",
        "prompt": "หูฟังครอบหู Over-Ear หรูหราสีดำด้านตกแต่งวงแหวนทองเหลือง มีแถบคาดหัวโค้งหุ้มหนังเชื่อมต่อก้านโลหะซ้ายขวา ถ้วยหูฟังซ้ายขวาหันเข้าหากัน และฟองน้ำหูฟังวงกลมหนานุ่ม",
        "image": None,
    },
    {
        "item_id": "desk_lamp_v5",
        "prompt": "โคมไฟตั้งโต๊ะสถาปนิกสไตล์มินิมอล ฐานกลมเซรามิกสีเทาเข้ม ก้านโลหะทองเหลืองโค้งยาว โป๊ะโคมทรงกรวยสีเขียวเข้มด้านในสว่างอุ่น และสวิตช์ปุ่มกดทองเหลืองบนฐาน",
        "image": None,
    },
]


def main() -> None:
    out_dir = ROOT / "results" / "phase9_track_a_poc_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    summary: list[dict] = []

    for c in CASES:
        item_id = c["item_id"]
        print(f"\n==================== {item_id} ====================", flush=True)
        res = run_multipart_architect(
            prompt=c["prompt"],
            out_dir=out_dir / item_id,
            item_id=item_id,
            image_path=c["image"],
            max_visual_rounds=2,
            max_code_retries=3,
            cycles_samples=16,
        )
        row = {
            "item_id": item_id,
            "ok": res["ok"],
            "connected_ok": res["connected_ok"],
            "component_count": res["component_count"],
            "max_part_gap_mm": res["max_part_gap_mm"],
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
        print("SUMMARY ROW:", json.dumps(row, ensure_ascii=False), flush=True)
        (out_dir / "summary.json").write_text(
            json.dumps({"elapsed_s": round(time.monotonic() - t_all, 1), "items": summary}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print("\n=== ALL 5 TRACK A v2 PoC OBJECTS COMPLETE ===", flush=True)
    print(json.dumps({"elapsed_s": round(time.monotonic() - t_all, 1), "items": summary}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
