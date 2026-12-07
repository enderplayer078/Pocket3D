"""Ingest Colab Phase 2 ablation JSON, update results/metrics.json, and plot 3 publication figures."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
FIG_DIR = ROOT / "results" / "figures"
COLORS = {
    "base_untuned": "#94A3B8",
    "lora": "#6366F1",
    "qlora": "#06B6D4",
    "dora": "#F97316",
    "rslora": "#22C55E",
}
LABELS = {
    "base_untuned": "Untuned Base",
    "lora": "LoRA (BF16)",
    "qlora": "QLoRA (4-bit)",
    "dora": "DoRA (BF16)",
    "rslora": "rsLoRA (BF16)",
}


def plot_all(res: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    runs = res["runs"]
    order = [k for k in ["base_untuned", "lora", "qlora", "dora", "rslora"] if k in runs]

    # 1. Training Loss Curves (LoRA vs QLoRA vs DoRA vs rsLoRA)
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    for k in [x for x in order if x != "base_untuned"]:
        curve = runs[k].get("loss_curve", [])
        if not curve:
            continue
        steps = [p["step"] for p in curve]
        losses = [p["loss"] for p in curve]
        ax.plot(steps, losses, marker="o", markersize=3.5, linewidth=2.0, label=LABELS[k], color=COLORS[k])
    ax.set_xlabel("Optimizer Step (grad_accum=8)")
    ax.set_ylabel("SFT Cross-Entropy Loss (code tokens only)")
    ax.set_title(f"Pocket3D Phase 2: SFT Loss Curves on WePM-1.0-2B ({res.get('gpu', 'Colab GPU')})")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase2_loss_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Fair Ablation Bar Chart (Syntax Pass, GLB Build Pass, Mean Reward — Overall 20 & SimReady 10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    x = np.arange(len(order))
    w = 0.25
    for ax, split_key, title in [
        (ax1, "overall", "Overall Held-Out Val (20 items: 10 SimReady + 10 CAD)"),
        (ax2, "simready_10", "Phase 1 Matched Split (10 SimReady items)"),
    ]:
        syn = [runs[k]["eval"][split_key]["syntax_pass_rate"] * 100 for k in order]
        glb = [runs[k]["eval"][split_key]["glb_build_pass_rate"] * 100 for k in order]
        rew = [runs[k]["eval"][split_key]["mean_reward"] * 100 for k in order]
        b1 = ax.bar(x - w, syn, w, label="Syntax Pass (%)", color="#6366F1")
        b2 = ax.bar(x, glb, w, label="GLB Build Pass (%)", color="#22C55E")
        b3 = ax.bar(x + w, rew, w, label="Mean Reward (×100)", color="#F97316")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[k] for k in order], rotation=18, ha="right", fontsize=9.5)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontsize=10.5)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "phase2_ablation_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Efficiency Trade-off (Peak VRAM vs Final SFT Loss — lower is better)
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=160)
    offsets = {"qlora": (10, 6), "lora": (-108, 10), "rslora": (-115, -18)}
    for k in [x for x in order if x != "base_untuned"]:
        vram = runs[k]["peak_vram_gib"]
        t_min = runs[k]["train_seconds"] / 60.0
        fl = runs[k].get("final_loss")
        if fl is None:
            continue
        ax.scatter(vram, fl, s=170, color=COLORS[k], edgecolors="#0f172a", linewidth=1.2, zorder=4)
        ox, oy = offsets.get(k, (8, 4))
        ax.annotate(f"{LABELS[k]}\nloss={fl:.4f} · {t_min:.1f}m · {vram:.2f}G", (vram, fl), xytext=(ox, oy), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Peak GPU VRAM (GiB)")
    ax.set_ylabel("Final SFT Loss (lower is better)")
    ax.set_title("Adapter Efficiency Frontier: Peak VRAM vs Final SFT Loss\n(Note: DoRA diverged with NaN in BF16 on Qwen3.5 hybrid layers)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.set_xlim(4.9, 8.1)
    ax.set_ylim(0.40, 0.58)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase2_vram_speed_tradeoff.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3 Phase 2 figures into:", FIG_DIR)


def sync_metrics(res: dict) -> None:
    mpath = ROOT / "results" / "metrics.json"
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    metrics["updated"] = time.strftime("%Y-%m-%d")
    ablations = []
    for k, v in res["runs"].items():
        ablations.append({
            "run_id": f"phase2_wepm2b_{k}",
            "stage": "Phase 2 SFT Ablation",
            "model": res["base_model"],
            "variant": k,
            "gpu": res.get("gpu"),
            "trainable_params": v.get("trainable_params", 0),
            "trainable_pct": v.get("trainable_pct", 0.0),
            "peak_vram_gib": v.get("peak_vram_gib", 0.0),
            "train_seconds": v.get("train_seconds", 0.0),
            "final_loss": v.get("final_loss"),
            "overall_20": v["eval"]["overall"],
            "simready_10": v["eval"]["simready_10"],
            "cad_10": v["eval"]["cad_10"],
            "error_breakdown": v["eval"]["error_breakdown"],
        })
    metrics["ablations"] = ablations
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated:", mpath)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "results" / "phase2_ablation_results.json")
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    plot_all(data)
    sync_metrics(data)
