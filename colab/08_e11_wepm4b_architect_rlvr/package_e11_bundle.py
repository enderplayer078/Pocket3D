"""Pack E11 dataset + shared verifier into a clean ~1.2 MB zip ready for Colab Pro L4."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
OUT_ZIP = ROOT / "colab" / "08_e11_wepm4b_architect_rlvr" / "e11_wepm4b_bundle.zip"


def main() -> None:
    files = [
        (ROOT / "src/e11_architect/__init__.py", "src/e11_architect/__init__.py"),
        (ROOT / "src/e11_architect/prompts.py", "src/e11_architect/prompts.py"),
        (ROOT / "src/e11_architect/verifier.py", "src/e11_architect/verifier.py"),
        (ROOT / "src/e11_architect/siglip_scorer.py", "src/e11_architect/siglip_scorer.py"),
        (ROOT / "data/e11_wepm4b_architect/e11_bench_50.json", "data/e11_bench_50.json"),
        (ROOT / "data/e11_wepm4b_architect/sft_train.jsonl", "data/sft_train.jsonl"),
        (ROOT / "data/e11_wepm4b_architect/sft_val.jsonl", "data/sft_val.jsonl"),
        (ROOT / "data/e11_wepm4b_architect/grpo_prompts.jsonl", "data/grpo_prompts.jsonl"),
        (ROOT / "data/e11_wepm4b_architect/dataset_audit.json", "data/dataset_audit.json"),
    ]
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("src/__init__.py", "")
        for src, arc in files:
            assert src.is_file(), f"Missing {src}"
            zf.write(src, arc)
    print(f"Packed {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
