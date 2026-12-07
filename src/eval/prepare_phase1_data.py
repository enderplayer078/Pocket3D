"""Download WePocketModel1.0-2B-MLX and a curated Sandflow/sand3d-simready subset to /Volumes/A."""
import json
import os
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ["HF_HOME"] = str(ROOT / "cache" / "hf")

from datasets import load_dataset
from huggingface_hub import snapshot_download


def download_wepm_2b():
    target = ROOT / "models" / "WePocketModel1.0-2B-MLX"
    print(f"[1/2] Downloading tencent/WePocketModel1.0-2B-MLX -> {target}")
    snapshot_download(
        repo_id="tencent/WePocketModel1.0-2B-MLX",
        local_dir=str(target),
    )
    print(f"[1/2] Done! Files: {len(list(target.rglob('*')))}")


def download_sand3d_simready(n_train: int = 200, n_val: int = 140):
    out_dir = ROOT / "data" / "sand3d_simready"
    img_dir = out_dir / "renders"
    code_dir = out_dir / "programs"
    img_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)

    for split, limit in [("validation", n_val), ("train", n_train)]:
        print(f"[2/2] Streaming Sandflow/sand3d-simready split={split} (limit={limit})...")
        ds = load_dataset("Sandflow/sand3d-simready", split=split, streaming=True)
        manifest_path = out_dir / f"{split}.jsonl"
        count = 0
        with manifest_path.open("w", encoding="utf-8") as mf:
            for row in ds:
                if count >= limit:
                    break
                item_id = row["id"]
                safe_id = item_id.replace("/", "_")
                render_img = row.get("render")
                render_rel = None
                if render_img is not None:
                    render_path = img_dir / f"{safe_id}.png"
                    render_img.save(render_path)
                    render_rel = str(render_path.relative_to(out_dir))
                prog_path = code_dir / f"{safe_id}.py"
                prog_text = row.get("program") or ""
                prog_path.write_text(prog_text, encoding="utf-8")
                rec = {
                    "id": item_id,
                    "safe_id": safe_id,
                    "split": split,
                    "family": row.get("family", ""),
                    "entry": row.get("entry", ""),
                    "n_joints": row.get("n_joints", 0),
                    "f_score": row.get("f_score"),
                    "sand3d_version": row.get("sand3d_version", ""),
                    "render": render_rel,
                    "program_path": str(prog_path.relative_to(out_dir)),
                    "program_lines": len(prog_text.splitlines()),
                    "program_chars": len(prog_text),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        print(f"[2/2] Saved {count} items -> {manifest_path}")


if __name__ == "__main__":
    download_sand3d_simready()
    download_wepm_2b()
