"""Phase 1 Baseline Eval: Zero-Shot vs 1-Shot Multimodal 3D RAG on WePM-1.0-2B (MLX 4-bit)."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))
sys.path.insert(0, str(ROOT / "src" / "verifier"))

from verify_sand3d import verify_code
from wepm_client import PocketVLM

DATA_DIR = ROOT / "data" / "sand3d_simready"
INDEX_DIR = ROOT / "data" / "rag_index"
FIG_DIR = ROOT / "results" / "figures"
ASSET_DIR = ROOT / "results" / "showcase_assets" / "phase1_baseline"

SAND3D_CHEAT_SHEET = """You are an expert 3D CAD programmer using `sand3d` (`import sand3d as s3d`, units in mm).
EXACT `sand3d 1.7.0` API signatures (use ONLY these exact names & arguments):
- `s3d.box(name, w, d, h)` -> box of width w, depth d, height h
- `s3d.cylinder(name, d, h)` -> cylinder of DIAMETER d and height h (NOT `cyl`, NOT radius)
- `s3d.sphere(name, d)` -> sphere of DIAMETER d
- `s3d.cone(name, d, h, d2=0)` -> cone/frustum bottom diameter d, height h, top diameter d2
- `s3d.poly(pts, fillet=0)` -> 2D polygon from list of `(x, y)` tuples
- `s3d.revolve(name, profile, angle=360)` -> revolve 2D profile `[(r, z), ...]` around Z
- `s3d.extrude(name, profile, h=10)` -> extrude 2D profile by height h
- `s3d.at(ob, x=0, y=0, z=0, rx=0, ry=0, rz=0)` -> move/rotate object `ob` (degrees)
- `s3d.cut(ob, tool)` / `s3d.join(a, b)` -> boolean difference / union
- `s3d.material(ob, "metal", color="#888888")` -> set material (kinds: "metal", "plastic", "wood", "glass", "ceramic", "brass")
- `s3d.group(name, child1, child2, ...)` / `s3d.assembly(name, child1, child2, ...)`

Minimal valid example:
```python
import sand3d as s3d

def build():
    base = s3d.cylinder("base", d=60, h=10)
    s3d.material(base, "metal", color="#444444")
    stem = s3d.at(s3d.cylinder("stem", d=12, h=80), z=10)
    s3d.material(stem, "metal", color="#888888")
    return s3d.assembly("lamp", base, stem)
```

Rules:
1. Output ONLY a single ```python ... ``` code block (no prose).
2. Start with `import sand3d as s3d` and define `def build():` returning `s3d.assembly(...)`.
3. Keep code concise (< 30 lines) so it never gets truncated."""


def classify_error(err: str | None) -> str:
    if not err:
        return "pass"
    e = err.lower()
    if "syntaxerror" in e or "empty code" in e or "missing 'import sand3d'" in e or "no function definition" in e:
        return "syntax_or_format"
    if "attributeerror" in e:
        return "hallucinated_s3d_api"
    if "typeerror" in e:
        return "wrong_api_args"
    if "nameerror" in e:
        return "undefined_name"
    if "timeout" in e:
        return "timeout"
    return "other_runtime"


def select_eval_samples(n_samples: int = 10) -> list[dict]:
    """Pick diverse validation items whose ground-truth programs build cleanly."""
    val_rows = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text().splitlines() if l.strip()]
    neighbors = json.loads((INDEX_DIR / "val_nearest_neighbors.json").read_text())
    selected: list[dict] = []
    seen_families: dict[str, int] = {}

    for row in val_rows:
        if len(selected) >= n_samples:
            break
        if row["id"] not in neighbors or not row.get("render"):
            continue
        # Prefer compact programs (< 4000 chars) and diverse families (max 2 per family)
        fam = row.get("family", "unknown")
        if seen_families.get(fam, 0) >= 2:
            continue
        if row.get("program_chars", 99999) > 4500:
            continue
        gt_code = (DATA_DIR / row["program_path"]).read_text(encoding="utf-8")
        gt_ver = verify_code(gt_code, entry_hint=row.get("entry"), timeout=15)
        if not gt_ver.build_ok:
            continue
        seen_families[fam] = seen_families.get(fam, 0) + 1
        row["gt_extents"] = gt_ver.extents
        row["gt_faces"] = gt_ver.faces
        row["rag_top1"] = neighbors[row["id"]][0]
        selected.append(row)
        print(f"  [eval-set {len(selected):02d}/{n_samples}] {row['id']} ({fam}) | gt_faces={gt_ver.faces}")
    return selected


def build_prompt(row: dict, use_rag: bool) -> str:
    fam = row.get("family", "3D object")
    if not use_rag:
        return (
            f"{SAND3D_CHEAT_SHEET}\n\n"
            f"Write a concise `sand3d` Python program to model the {fam} shown in the image."
        )
    ref = row["rag_top1"]
    ref_code = (DATA_DIR / ref["program_path"]).read_text(encoding="utf-8")
    # Pass a short clean excerpt (first 25 lines) so 2B model doesn't truncate
    ref_lines = ref_code.splitlines()[:25]
    ref_snippet = "\n".join(ref_lines)
    return (
        f"{SAND3D_CHEAT_SHEET}\n\n"
        f"Retrieved similar 3D reference ({ref['family']}, sim={ref['sim_2048']:.2f}):\n"
        f"```python\n{ref_snippet}\n```\n\n"
        f"Now write a concise (< 30 lines) `sand3d` Python program (`def build():`) to model the {fam} shown in the image."
    )


def evaluate_condition(vlm: PocketVLM, samples: list[dict], condition: str, use_rag: bool) -> dict:
    print(f"\n=== Running condition: {condition} ({len(samples)} samples) ===")
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    details = []
    err_counter: Counter[str] = Counter()

    for i, row in enumerate(samples):
        prompt = build_prompt(row, use_rag=use_rag)
        gen = vlm.generate(prompt=prompt, images=[DATA_DIR / row["render"]], max_new_tokens=384)
        raw_text = gen.get("text", "")
        glb_out = ASSET_DIR / f"{condition}_{row['safe_id']}.glb"
        ver = verify_code(
            raw_text,
            save_glb_to=glb_out,
            gt_extents=row["gt_extents"],
            timeout=20,
        )
        if not ver.build_ok and glb_out.exists():
            glb_out.unlink(missing_ok=True)
        cat = classify_error(ver.error)
        err_counter[cat] += 1
        rec = {
            "id": row["id"],
            "family": row["family"],
            "condition": condition,
            "gen_seconds": gen["elapsed_seconds"],
            "raw_chars": len(raw_text),
            "error_category": cat,
            "verify": ver.to_dict(),
            "raw_output_preview": raw_text[:400],
        }
        details.append(rec)
        print(
            f"  [{i+1:02d}/{len(samples)}] {row['id'][:32]:32s} | "
            f"syntax={int(ver.syntax_ok)} build={int(ver.build_ok)} reward={ver.reward:.3f} | "
            f"{cat:20s} ({gen['elapsed_seconds']:.1f}s)"
        )

    n = max(len(details), 1)
    summary = {
        "run_id": f"phase1_v2_wepm2b_{condition}",
        "stage": "Phase 1 Baseline (Exact API Prompt)",
        "model": "WePocketModel1.0-2B-MLX (4-bit)",
        "method": condition,
        "n_samples": len(details),
        "syntax_pass_rate": round(sum(d["verify"]["syntax_ok"] for d in details) / n, 4),
        "glb_build_pass_rate": round(sum(d["verify"]["build_ok"] for d in details) / n, 4),
        "mean_reward": round(sum(d["verify"]["reward"] for d in details) / n, 4),
        "mean_gen_seconds": round(sum(d["gen_seconds"] for d in details) / n, 2),
        "peak_memory_gib": vlm.peak_memory_gib(),
        "error_breakdown": dict(err_counter),
    }
    return {"summary": summary, "details": details}


def make_plots(rag_report: dict, zs_sum: dict, rag_sum: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Local 3D Asset RAG Retrieval Recall
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    labels = ["Image→3D\n(256-d MRL)", "Image→3D\n(2048-d Full)", "Text→3D\n(256-d MRL)"]
    r1 = [
        rag_report["image_to_3d_family_recall_at_1_256d"] * 100,
        rag_report["image_to_3d_family_recall_at_1_2048d"] * 100,
        rag_report["text_to_3d_family_recall_at_1_256d"] * 100,
    ]
    r5 = [
        rag_report["image_to_3d_family_recall_at_5_256d"] * 100,
        rag_report["image_to_3d_family_recall_at_5_2048d"] * 100,
        rag_report["text_to_3d_family_recall_at_5_256d"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, r1, w, label="Family Recall@1", color="#6366F1")
    b2 = ax.bar(x + w / 2, r5, w, label="Family Recall@5", color="#06B6D4")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Retrieval Recall (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f"Pocket3D Phase 1: Local 3D Asset RAG (WePM-2B MLX 4-bit · {rag_report['index_size']} assets)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase1_rag_retrieval.png")
    plt.close(fig)

    # Figure 2: Zero-Shot vs 1-Shot RAG Code-to-3D Baseline
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    metrics = ["Syntax Pass", "GLB Build Pass", "Mean Reward"]
    zs_vals = [zs_sum["syntax_pass_rate"] * 100, zs_sum["glb_build_pass_rate"] * 100, zs_sum["mean_reward"] * 100]
    rg_vals = [rag_sum["syntax_pass_rate"] * 100, rag_sum["glb_build_pass_rate"] * 100, rag_sum["mean_reward"] * 100]
    x = np.arange(len(metrics))
    b1 = ax1.bar(x - 0.18, zs_vals, 0.34, label="Zero-Shot", color="#F97316")
    b2 = ax1.bar(x + 0.18, rg_vals, 0.34, label="1-Shot 3D RAG", color="#22C55E")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Score / Pass Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_title("WePM-1.0-2B (Untuned Base) Code-to-3D")
    ax1.legend(frameon=False)

    # Right panel: Error taxonomy stacked / grouped
    cats = sorted(set(zs_sum["error_breakdown"].keys()) | set(rag_sum["error_breakdown"].keys()))
    y = np.arange(len(cats))
    zc = [zs_sum["error_breakdown"].get(c, 0) for c in cats]
    rc = [rag_sum["error_breakdown"].get(c, 0) for c in cats]
    ax2.barh(y - 0.18, zc, 0.34, label="Zero-Shot", color="#F97316")
    ax2.barh(y + 0.18, rc, 0.34, label="1-Shot 3D RAG", color="#22C55E")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats)
    ax2.set_xlabel("Sample Count")
    ax2.set_title("Outcome & Failure Taxonomy", fontsize=11)
    ax2.legend(frameon=False)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "phase1_baseline_eval.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures:", FIG_DIR / "phase1_rag_retrieval.png", FIG_DIR / "phase1_baseline_eval.png")


def main() -> None:
    print("Selecting diverse verified eval samples from sand3d-simready/validation...")
    samples = select_eval_samples(n_samples=10)
    rag_report = json.loads((ROOT / "results" / "rag_3d_benchmark.json").read_text())
    mode3_report = json.loads((ROOT / "results" / "wepm_2b_3mode_check.json").read_text())

    with PocketVLM(quantize_bits=4) as vlm:
        zs = evaluate_condition(vlm, samples, "zero_shot", use_rag=False)
        rg = evaluate_condition(vlm, samples, "rag_1shot", use_rag=True)

    (ROOT / "results" / "phase1_baseline_details.json").write_text(
        json.dumps({"zero_shot": zs, "rag_1shot": rg}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    make_plots(rag_report, zs["summary"], rg["summary"])

    # Update single source of truth metrics.json
    mpath = ROOT / "results" / "metrics.json"
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    metrics["updated"] = time.strftime("%Y-%m-%d")
    metrics["local_vlm_profile"] = mode3_report
    metrics["rag_3d_benchmark"] = rag_report
    existing_ids = {r.get("run_id") for r in metrics["runs"]}
    for s in (zs["summary"], rg["summary"]):
        if s["run_id"] in existing_ids:
            metrics["runs"] = [s if r.get("run_id") == s["run_id"] else r for r in metrics["runs"]]
        else:
            metrics["runs"].append(s)
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PHASE 1 BASELINE SUMMARY ===")
    print("Zero-Shot:", json.dumps(zs["summary"], indent=2))
    print("1-Shot RAG:", json.dumps(rg["summary"], indent=2))


if __name__ == "__main__":
    main()
