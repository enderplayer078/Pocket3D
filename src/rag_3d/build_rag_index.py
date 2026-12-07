"""Build Local Multimodal 3D Asset RAG Index using WePM-1.0-2B MRL embeddings (256-d & 2048-d)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from wepm_client import PocketVLM

DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def l2_norm(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def main(n_index: int = 120, n_eval: int = 40) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [r for r in load_jsonl(DATA_DIR / "train.jsonl") if r.get("render")][:n_index]
    val_rows = [r for r in load_jsonl(DATA_DIR / "validation.jsonl") if r.get("render")][:n_eval]

    print(f"Building 3D Asset RAG: index={len(train_rows)} train renders, eval={len(val_rows)} val queries")

    t_start = time.monotonic()
    with PocketVLM(quantize_bits=4) as vlm:
        train_emb_256, train_emb_2048 = [], []
        for i, r in enumerate(train_rows):
            out = vlm.embed(images=[DATA_DIR / r["render"]], dims=[256, 2048])
            train_emb_256.append(out["embeddings"]["256"])
            train_emb_2048.append(out["embeddings"]["2048"])
            if (i + 1) % 20 == 0 or i + 1 == len(train_rows):
                print(f"  indexed {i + 1}/{len(train_rows)} ({time.monotonic() - t_start:.1f}s)")

        mat_256 = l2_norm(np.asarray(train_emb_256, dtype=np.float32))
        mat_2048 = l2_norm(np.asarray(train_emb_2048, dtype=np.float32))

        np.savez_compressed(
            INDEX_DIR / "simready_wepm2b.npz",
            emb_256=mat_256,
            emb_2048=mat_2048,
        )
        (INDEX_DIR / "simready_meta.json").write_text(
            json.dumps(train_rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Evaluate cross-modal (text -> 3D render) and visual (val render -> train 3D render) family retrieval
        train_families = [r["family"] for r in train_rows]
        val_in_train_fam = [r for r in val_rows if r["family"] in set(train_families)]
        print(f"Evaluating retrieval on {len(val_in_train_fam)}/{len(val_rows)} val items whose family exists in index...")

        img_hits_1_256 = img_hits_5_256 = img_hits_1_2048 = img_hits_5_2048 = 0
        txt_hits_1_256 = txt_hits_5_256 = 0
        nearest_map: dict[str, list[dict]] = {}

        for i, r in enumerate(val_rows):
            e_img = vlm.embed(images=[DATA_DIR / r["render"]], dims=[256, 2048])
            q256 = np.asarray(e_img["embeddings"]["256"], dtype=np.float32)
            q256 /= np.linalg.norm(q256) + 1e-12
            q2048 = np.asarray(e_img["embeddings"]["2048"], dtype=np.float32)
            q2048 /= np.linalg.norm(q2048) + 1e-12

            sims_256 = mat_256 @ q256
            sims_2048 = mat_2048 @ q2048
            top5_256 = np.argsort(-sims_256)[:5].tolist()
            top5_2048 = np.argsort(-sims_2048)[:5].tolist()

            nearest_map[r["id"]] = [
                {
                    "id": train_rows[idx]["id"],
                    "family": train_rows[idx]["family"],
                    "program_path": train_rows[idx]["program_path"],
                    "sim_256": round(float(sims_256[idx]), 4),
                    "sim_2048": round(float(sims_2048[idx]), 4),
                }
                for idx in top5_2048[:3]
            ]

            if r["family"] in set(train_families):
                fam = r["family"]
                if train_families[top5_256[0]] == fam:
                    img_hits_1_256 += 1
                if any(train_families[k] == fam for k in top5_256):
                    img_hits_5_256 += 1
                if train_families[top5_2048[0]] == fam:
                    img_hits_1_2048 += 1
                if any(train_families[k] == fam for k in top5_2048):
                    img_hits_5_2048 += 1

                # Text -> 3D retrieval using object family + clean slug
                slug = r["id"].replace("simready-", "").replace("_", " ")
                e_txt = vlm.embed(text=f"3D CAD model of {fam}: {slug}", dims=[256])
                qt = np.asarray(e_txt["embeddings"]["256"], dtype=np.float32)
                qt /= np.linalg.norm(qt) + 1e-12
                top5_t = np.argsort(-(mat_256 @ qt))[:5].tolist()
                if train_families[top5_t[0]] == fam:
                    txt_hits_1_256 += 1
                if any(train_families[k] == fam for k in top5_t):
                    txt_hits_5_256 += 1

        peak = vlm.peak_memory_gib()

    n_f = max(len(val_in_train_fam), 1)
    report = {
        "index_size": len(train_rows),
        "val_queries": len(val_rows),
        "val_queries_in_vocab_family": len(val_in_train_fam),
        "unique_families_indexed": len(set(train_families)),
        "image_to_3d_family_recall_at_1_256d": round(img_hits_1_256 / n_f, 4),
        "image_to_3d_family_recall_at_5_256d": round(img_hits_5_256 / n_f, 4),
        "image_to_3d_family_recall_at_1_2048d": round(img_hits_1_2048 / n_f, 4),
        "image_to_3d_family_recall_at_5_2048d": round(img_hits_5_2048 / n_f, 4),
        "text_to_3d_family_recall_at_1_256d": round(txt_hits_1_256 / n_f, 4),
        "text_to_3d_family_recall_at_5_256d": round(txt_hits_5_256 / n_f, 4),
        "total_seconds": round(time.monotonic() - t_start, 2),
        "peak_memory_gib": peak,
    }
    (INDEX_DIR / "val_nearest_neighbors.json").write_text(
        json.dumps(nearest_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ROOT / "results" / "rag_3d_benchmark.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== 3D ASSET RAG BENCHMARK ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
