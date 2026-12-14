"""Package PocketVoxel v7 Stage 2 Training Bundle (`pocketvoxel_v7_bundle.zip`) for Colab Pro A100.

Bundles strictly verified `PocketVoxel-5K` JSONLs + pure-NumPy verifier (`pocket_voxel.py`, `verifier.py`)
+ `train_pocketvoxel_v7.py` + `REFERENCES_AND_CREDITS.md` into a compact zip (~2-4 MB) on `/Volumes/A`!
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
DATA_DIR = ROOT / "data" / "pocketvoxel_v7"
COLAB_DIR = ROOT / "colab" / "06_pocketvoxel_v7_sft_grpo"
OUT_ZIP = COLAB_DIR / "pocketvoxel_v7_bundle.zip"

FILES_TO_PACK = [
    (COLAB_DIR / "train_pocketvoxel_v7.py", "train_pocketvoxel_v7.py"),
    (ROOT / "src" / "voxel_3d" / "__init__.py", "src/voxel_3d/__init__.py"),
    (ROOT / "src" / "voxel_3d" / "pocket_voxel.py", "src/voxel_3d/pocket_voxel.py"),
    (ROOT / "src" / "voxel_3d" / "verifier.py", "src/voxel_3d/verifier.py"),
    (ROOT / "src" / "voxel_3d" / "pocketvoxel_generator.py", "src/voxel_3d/pocketvoxel_generator.py"),
    (ROOT / "docs" / "REFERENCES_AND_CREDITS.md", "docs/REFERENCES_AND_CREDITS.md"),
    (DATA_DIR / "train.jsonl", "data/train.jsonl"),
    (DATA_DIR / "val.jsonl", "data/val.jsonl"),
    (DATA_DIR / "grpo_prompts.jsonl", "data/grpo_prompts.jsonl"),
    (DATA_DIR / "dataset_manifest.json", "data/dataset_manifest.json"),
    (DATA_DIR / "eval_20_open_vocab.json", "data/eval_20_open_vocab.json"),
]


def main() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Ensure src/__init__.py exists in archive
        zf.writestr("src/__init__.py", "")
        for src_p, arc_name in FILES_TO_PACK:
            if src_p.is_file():
                zf.write(src_p, arc_name)
                print(f"  + {arc_name:42s} ({src_p.stat().st_size/1024:7.1f} KB)")
            else:
                if arc_name.endswith("__init__.py"):
                    zf.writestr(arc_name, "")
                else:
                    raise FileNotFoundError(f"Missing required bundle file: {src_p}")
    print(f"\nPACKAGED: {OUT_ZIP} ({OUT_ZIP.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
