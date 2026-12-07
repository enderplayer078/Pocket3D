"""Ingest Phase 3 GRPO-RLVR results, update results/metrics.json, and generate 3 publication figures."""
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


def plot_phase3(res: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    sft = res["runs"]["sft_short_rslora"]
    grpo = res["runs"]["grpo_rlvr"]
    curve = grpo.get("rl_curve", [])

    # 1. GRPO Reward Curve & Rolling GLB Build Pass Rate vs SFT Baseline
    if curve:
        steps = [p["step"] for p in curve]
        mean_r = [p["mean_reward"] for p in curve]
        ma10_r = [p["ma10_reward"] for p in curve]
        glb_ma = [np.mean([curve[j]["glb_pass_rate"] for j in range(max(0, i - 9), i + 1)]) * 100 for i in range(len(curve))]
        sft_base_r = sft["eval"]["overall"]["mean_reward"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
        ax1.plot(steps, mean_r, alpha=0.35, color="#22C55E", linewidth=1.3, label="Step Mean Reward (G=4)")
        ax1.plot(steps, ma10_r, color="#16A34A", linewidth=2.4, label="GRPO 10-Step Moving Avg")
        ax1.axhline(sft_base_r, color="#6366F1", linestyle="--", linewidth=2.0, label=f"SFT Baseline Val Reward ({sft_base_r:.3f})")
        ax1.set_xlabel("GRPO Step")
        ax1.set_ylabel("Automated 3D Verifier Reward [0–1]")
        ax1.set_title("GRPO-RLVR Reward Curve vs SFT Baseline")
        ax1.set_ylim(0, 1.05)
        ax1.grid(alpha=0.25, linestyle="--")
        ax1.legend(frameon=False, fontsize=9)

        ax2.plot(steps, glb_ma, color="#F97316", linewidth=2.4, label="On-Policy GLB Build Pass (MA10)")
        sft_glb = sft["eval"]["overall"]["glb_build_pass_rate"] * 100
        ax2.axhline(sft_glb, color="#6366F1", linestyle="--", linewidth=2.0, label=f"SFT Baseline Val GLB Pass ({sft_glb:.1f}%)")
        ax2.set_xlabel("GRPO Step")
        ax2.set_ylabel("GLB Build Pass Rate (%)")
        ax2.set_title("Executable 3D Build Rate During RLVR")
        ax2.set_ylim(-3, 105)
        ax2.grid(alpha=0.25, linestyle="--")
        ax2.legend(frameon=False, fontsize=9)
        fig.tight_layout(pad=1.5)
        fig.savefig(FIG_DIR / "phase3_grpo_reward_curve.png", bbox_inches="tight")
        plt.close(fig)

        # 2. KL Divergence & Completion Length Stability (Reward Hacking Monitor)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=160)
        kls = [p["kl_div"] for p in curve]
        toks = [p["mean_tokens"] for p in curve]
        ax1.plot(steps, kls, color="#06B6D4", linewidth=2.0)
        ax1.set_xlabel("GRPO Step")
        ax1.set_ylabel("Schulman k3 KL(π || π_ref)")
        ax1.set_title(f"KL Stability (β={grpo.get('beta_kl', 0.04)}, skipped_zero_var={grpo.get('skipped_zero_var_steps', 0)})")
        ax1.grid(alpha=0.25, linestyle="--")

        ax2.plot(steps, toks, color="#8B5CF6", linewidth=2.0)
        ax2.set_xlabel("GRPO Step")
        ax2.set_ylabel("Mean Rollout Tokens")
        ax2.set_title(f"Completion Length Stability (Reward Hack Flags={grpo.get('total_reward_hack_flags', 0)})")
        ax2.grid(alpha=0.25, linestyle="--")
        fig.tight_layout(pad=1.5)
        fig.savefig(FIG_DIR / "phase3_kl_and_hacking_monitor.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Held-Out Validation Progression: Untuned Base -> SFT Baseline -> GRPO-RLVR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    stages = ["Untuned Base\n(Phase 1)", "SFT Baseline\n(Short rsLoRA)", "GRPO-RLVR\n(3D Verifier)"]
    x = np.arange(len(stages))
    w = 0.25

    for ax, split_key, base_vals, title in [
        (ax1, "overall", (20.0, 0.0, 4.0), "Overall Held-Out Val (20 items: 10 SimReady + 10 CAD)"),
        (ax2, "simready_10", (90.0, 0.0, 18.0), "Phase 1 Matched Split (10 SimReady items)"),
    ]:
        syn = [base_vals[0], sft["eval"][split_key]["syntax_pass_rate"] * 100, grpo["eval"][split_key]["syntax_pass_rate"] * 100]
        glb = [base_vals[1], sft["eval"][split_key]["glb_build_pass_rate"] * 100, grpo["eval"][split_key]["glb_build_pass_rate"] * 100]
        rew = [base_vals[2], sft["eval"][split_key]["mean_reward"] * 100, grpo["eval"][split_key]["mean_reward"] * 100]
        b1 = ax.bar(x - w, syn, w, label="Syntax Pass (%)", color="#6366F1")
        b2 = ax.bar(x, glb, w, label="GLB Build Pass (%)", color="#22C55E")
        b3 = ax.bar(x + w, rew, w, label="Mean Reward (×100)", color="#F97316")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 114)
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontsize=10.5)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "phase3_sft_vs_grpo_eval.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3 Phase 3 figures into:", FIG_DIR)


def sync_metrics(res: dict) -> None:
    mpath = ROOT / "results" / "metrics.json"
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    metrics["updated"] = time.strftime("%Y-%m-%d")
    metrics["rlvr_curves"] = res["runs"]["grpo_rlvr"].get("rl_curve", [])
    metrics["phase3_summary"] = {
        k: {
            "stage": v.get("stage"),
            "train_seconds": v.get("train_seconds"),
            "peak_vram_gib": v.get("peak_vram_gib"),
            "overall_20": v["eval"]["overall"],
            "simready_10": v["eval"]["simready_10"],
            "cad_10": v["eval"]["cad_10"],
            "error_breakdown": v["eval"]["error_breakdown"],
        }
        for k, v in res["runs"].items()
    }
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated:", mpath)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "results" / "phase3_grpo_results.json")
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    plot_phase3(data)
    sync_metrics(data)
