"""Generate Phase 4 Local Closed-Loop Studio figures and sync results/metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
P4_JSON = ROOT / "results" / "phase4_closed_loop_results.json"
METRICS_JSON = ROOT / "results" / "metrics.json"
FIG_DIR = ROOT / "results" / "figures"


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)


def plot_progression(data: dict) -> None:
    s = data["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: Full 4-Phase Progression on Matched SimReady-10 Split
    stages = [
        "Phase 1\nBase MLX\n(Untuned)",
        "Phase 2\nLoRA Best\n(Greedy)",
        "Phase 3\nSFT Short\n(rsLoRA)",
        "Phase 3\nGRPO-RLVR\n(L4 BF16)",
        "Phase 4\nLocal MLX\n(Pass 1)",
        "Phase 4\nClosed-Loop\n(M4, k<=3)",
    ]
    glb_rates = [
        0.0,
        10.0,
        20.0,
        50.0,
        s["pass1_glb_pass_rate"] * 100.0,
        s["closed_loop_glb_pass_rate"] * 100.0,
    ]
    rewards = [
        18.0,
        10.0,
        29.5,
        51.8,
        s["pass1_mean_reward"] * 100.0,
        s["closed_loop_mean_reward"] * 100.0,
    ]

    x = np.arange(len(stages))
    w = 0.36
    b1 = ax1.bar(x - w / 2, glb_rates, w, label="GLB Build Pass (%)", color="#10b981")
    b2 = ax1.bar(x + w / 2, rewards, w, label="Mean Verifier Reward (x100)", color="#f97316")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Score (%)", fontsize=10)
    ax1.set_title("Pocket3D Evolution on Matched SimReady-10 Split", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=9)
    _style_ax(ax1)

    # Panel B: Local MacBook Air M4 Single-Pass vs Closed-Loop (k <= 3)
    metrics = [
        "Syntax\nPass (%)",
        "GLB Build\nPass (%)",
        "Mean Geom\nReward (x100)",
        "Composite\nVisual (x100)",
    ]
    p1_vals = [
        s["pass1_syntax_rate"] * 100.0,
        s["pass1_glb_pass_rate"] * 100.0,
        s["pass1_mean_reward"] * 100.0,
        s["pass1_mean_composite"] * 100.0,
    ]
    cl_vals = [
        s["closed_loop_syntax_rate"] * 100.0,
        s["closed_loop_glb_pass_rate"] * 100.0,
        s["closed_loop_mean_reward"] * 100.0,
        s["closed_loop_mean_composite"] * 100.0,
    ]
    x2 = np.arange(len(metrics))
    w2 = 0.35
    bp1 = ax2.bar(x2 - w2 / 2, p1_vals, w2, label="Single-Pass Local MLX (k=1)", color="#6366f1")
    bcl = ax2.bar(x2 + w2 / 2, cl_vals, w2, label="Closed-Loop Studio (k<=3)", color="#059669")
    for bars in (bp1, bcl):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%)", fontsize=10)
    ax2.set_title(
        f"Local M4 MLX 4-bit (Peak {data['peak_memory_gib']:.2f} GiB): Pass-1 vs Closed-Loop",
        fontsize=11,
        fontweight="bold",
    )
    ax2.legend(frameon=False, loc="upper right", fontsize=9)
    _style_ax(ax2)

    fig.tight_layout()
    out = FIG_DIR / "phase4_progression_across_phases.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_critic_and_loop(data: dict) -> None:
    items = data["items"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=160)

    # Panel A: Per-Item Pass 1 vs Best-of-Loop Composite Score
    labels = [it["item_id"].replace("simready-", "").replace("_", " ")[:24] for it in items]
    p1_c = [it["pass1_composite"] for it in items]
    best_c = [it["best_composite"] for it in items]
    y = np.arange(len(labels))

    ax1.barh(y + 0.18, p1_c, height=0.34, label="Pass 1 (Single-Pass)", color="#94a3b8")
    bar_colors = []
    for it in items:
        if not it["best_build_ok"]:
            bar_colors.append("#ef4444")
        elif it["improved_by_loop"]:
            bar_colors.append("#10b981")
        else:
            bar_colors.append("#3b82f6")
    ax1.barh(y - 0.18, best_c, height=0.34, label="Closed-Loop Best (Green=Improved, Blue=P1 Held)", color=bar_colors)
    for idx, it in enumerate(items):
        tag = f"try#{it['best_attempt_idx']}" if it["best_build_ok"] else "fail"
        ax1.text(max(best_c[idx], p1_c[idx]) + 0.015, idx - 0.18, tag, va="center", fontsize=8, color="#1e293b")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.14)
    ax1.set_xlabel("Composite Visual-Semantic Score [0-1]", fontsize=9.5)
    ax1.set_title("Per-Item Self-Correction Trajectory (SimReady-10)", fontsize=11, fontweight="bold", pad=22)
    ax1.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.09),
        ncol=2,
        fontsize=7.8,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.28)
    ax1.set_axisbelow(True)

    # Panel B: Visual-Semantic Critic Diagnostics for Built GLB Models
    built = [it for it in items if it["best_build_ok"] and it["attempts"][it["best_attempt_idx"] - 1]["critic"]]
    if built:
        b_labels = [it["item_id"].replace("simready-", "").split("_")[-2] + "_" + it["item_id"].split("_")[-1] for it in built]
        vis_sims = [it["attempts"][it["best_attempt_idx"] - 1]["critic"]["visual_sim_256d"] for it in built]
        jev_acc = [it["attempts"][it["best_attempt_idx"] - 1]["critic"]["p_accurate_multipart"] for it in built]
        jev_prx = [it["attempts"][it["best_attempt_idx"] - 1]["critic"]["p_simplified_proxy"] for it in built]
        xb = np.arange(len(built))
        wb = 0.26
        ax2.bar(xb - wb, vis_sims, wb, label="256-d Visual Sim (Mode E)", color="#0ea5e9")
        ax2.bar(xb, jev_acc, wb, label="JEV P(Accurate) (Mode J)", color="#10b981")
        ax2.bar(xb + wb, jev_prx, wb, label="JEV P(Proxy) (Mode J)", color="#f59e0b")
        ax2.axhline(0.74, color="#0ea5e9", linestyle=":", alpha=0.6, linewidth=1.2)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(b_labels, rotation=22, ha="right", fontsize=8.5)
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("Score / Probability [0-1]", fontsize=9.5)
        ax2.set_title("WePM Mode E + Mode J Visual Critic on Built .glb Models", fontsize=11, fontweight="bold")
        ax2.legend(frameon=False, loc="upper right", fontsize=8)
        _style_ax(ax2)
    else:
        ax2.text(0.5, 0.5, "No built GLB models", ha="center", va="center")

    fig.tight_layout()
    out = FIG_DIR / "phase4_visual_critic_and_loop.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def sync_metrics(data: dict) -> None:
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    metrics["updated"] = data["date"]
    metrics["phase4_closed_loop"] = {
        "hardware": data["hardware"],
        "model": data["model"],
        "split": data["split"],
        "max_iters": data["max_iters"],
        "load_seconds": data["load_seconds"],
        "peak_memory_gib": data["peak_memory_gib"],
        "total_wall_seconds": data["total_wall_seconds"],
        "summary": data["summary"],
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated:", METRICS_JSON)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(P4_JSON.read_text(encoding="utf-8"))
    plot_progression(data)
    plot_critic_and_loop(data)
    sync_metrics(data)


if __name__ == "__main__":
    main()
