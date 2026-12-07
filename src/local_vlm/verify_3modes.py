"""Verify WePocketModel1.0-2B-MLX (4-bit) across Generation, Embedding, and Decision on 3D renders."""
import json
from pathlib import Path

import numpy as np

from wepm_client import PocketVLM, ROOT

DATA_DIR = ROOT / "data" / "sand3d_simready"


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))


def main() -> None:
    rows = [json.loads(line) for line in (DATA_DIR / "validation.jsonl").read_text().splitlines()[:5]]
    sample_a, sample_b = rows[0], rows[1]
    img_a = DATA_DIR / sample_a["render"]
    img_b = DATA_DIR / sample_b["render"]

    with PocketVLM(quantize_bits=4) as vlm:
        print(f"Loaded WePM-1.0-2B (4-bit MLX) in {vlm.load_seconds}s | peak={vlm.peak_memory_gib()} GiB")

        # 1. Generation
        gen = vlm.generate(
            prompt="Identify the 3D object in this render and describe its main geometric parts in 2 short sentences.",
            images=[img_a],
            max_new_tokens=96,
        )
        print(f"\n[1/3 GENERATION] ({gen['elapsed_seconds']}s) sample={sample_a['id']} ({sample_a['family']}):")
        print(" ", gen.get("text", "").strip())

        # 2. Multimodal Embedding (Image vs Text cross-modal similarity)
        emb_img_a = vlm.embed(images=[img_a], dims=[256, 2048])
        emb_img_b = vlm.embed(images=[img_b], dims=[256, 2048])
        emb_txt_a = vlm.embed(text=f"A 3D CAD render of a {sample_a['family']} ({sample_a['id']})", dims=[256, 2048])
        emb_txt_b = vlm.embed(text=f"A 3D CAD render of a {sample_b['family']} ({sample_b['id']})", dims=[256, 2048])
        sim_aa = cosine(emb_img_a["embeddings"]["256"], emb_txt_a["embeddings"]["256"])
        sim_ab = cosine(emb_img_a["embeddings"]["256"], emb_txt_b["embeddings"]["256"])
        sim_bb = cosine(emb_img_b["embeddings"]["256"], emb_txt_b["embeddings"]["256"])
        sim_ba = cosine(emb_img_b["embeddings"]["256"], emb_txt_a["embeddings"]["256"])
        print(f"\n[2/3 EMBEDDING] (256-d MRL, {emb_img_a['elapsed_seconds']}s/img):")
        print(f"  sim(imgA, txtA)={sim_aa:.4f} vs sim(imgA, txtB)={sim_ab:.4f}")
        print(f"  sim(imgB, txtB)={sim_bb:.4f} vs sim(imgB, txtA)={sim_ba:.4f}")

        # 3. Structured Decision (JEV) - 3D Visual QA Critic
        decision_req = {
            "state": f"Rendered 3D CAD model preview. Target category: {sample_a['family']}.",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Evaluate the geometric quality of the 3D object shown in the image.",
                    "criteria": {
                        "pass_clean": "The 3D object looks coherent, intact, and matches the target category.",
                        "minor_flaw": "The object is recognizable but has minor proportion or alignment issues.",
                        "broken": "The object is broken, empty, or unrecognizable."
                    }
                }
            }
        }
        dec = vlm.decide(decision_req, images=[img_a])
        print(f"\n[3/3 DECISION / JEV] ({dec['elapsed_seconds']}s):")
        print(" ", json.dumps(dec.get("answers"), ensure_ascii=False))

        peak = vlm.peak_memory_gib()
        print(f"\nALL 3 MODES OK | Peak Metal RAM: {peak} GiB")

        summary = {
            "model": "WePocketModel1.0-2B-MLX",
            "quantize_bits": 4,
            "load_seconds": vlm.load_seconds,
            "peak_memory_gib": peak,
            "gen_seconds": gen["elapsed_seconds"],
            "gen_sample_id": sample_a["id"],
            "gen_text": gen.get("text", "").strip(),
            "embed_seconds_per_img": emb_img_a["elapsed_seconds"],
            "embed_sim_matrix_256d": {"aa": round(sim_aa, 4), "ab": round(sim_ab, 4), "bb": round(sim_bb, 4), "ba": round(sim_ba, 4)},
            "decision_seconds": dec["elapsed_seconds"],
            "decision_answers": dec.get("answers"),
        }
        out_path = ROOT / "results" / "wepm_2b_3mode_check.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Saved:", out_path)


if __name__ == "__main__":
    main()
