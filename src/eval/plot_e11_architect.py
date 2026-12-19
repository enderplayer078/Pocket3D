"""Generate publication figure for E11: WiSE-FT Pareto Curve & 7-Model Zero-Glossary Ablation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
RES_DIR = ROOT / "results" / "e11_architect"
FIG_OUT = ROOT / "results" / "figures" / "e11_wise_ft_pareto.png"


def main() -> None:
    files = [
        ("Coder-7B\n(Untuned)", "baseline1_qwen25_coder_7b.json", None),
        ("WePM-4B\n(λ=0.00)", "baseline2_wepm4b_untuned.json", 0.00),
        ("WiSE-FT\n(λ=0.25)", "model7_wepm4b_wise25.json", 0.25),
        ("WiSE-FT\n(λ=0.45)", "model5_wepm4b_wise45.json", 0.45),
        ("WiSE-FT\n(λ=0.60)", "model6_wepm4b_wise60.json", 0.60),
        ("rsLoRA SFT\n(λ=1.00)", "model3_wepm4b_sft.json", 1.00),
        ("SFT+GRPO\n(λ=1.00)", "model4_wepm4b_grpo.json", None),
    ]
    rows = []
    for label, fn, lam in files:
        s = json.loads((RES_DIR / fn).read_text(encoding="utf-8"))["summary"]
        ta, tb = s["task_a"], s["task_b"]
        rows.append({
            "label": label,
            "lam": lam,
            "r_arch": ta["mean_r_arch"],
            "route_pose": ta["route_pose_exact_acc"],
            "r_recolor": tb["mean_r_recolor"],
            "f1": tb["mean_cluster_f1"],
            "leak": tb["mean_untouched_leakage"],
            "mono": tb["mean_r_shading_mono"],
            "mean_both": 0.5 * (ta["mean_r_arch"] + tb["mean_r_recolor"]),
        })

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.0), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: 5-Point WiSE-FT Sweep (W_base + lambda * dW, 0 extra Colab Units!)
    wise = [r for r in rows if r["lam"] is not None]
    lams = [r["lam"] for r in wise]
    ax1.plot(lams, [r["r_arch"] for r in wise], "o-", color="#2563eb", lw=2.4, ms=7, label=r"Task A: Thai3D-Hard-25 ($R_{\mathrm{arch}}$, Zero Glossary)")
    ax1.plot(lams, [r["r_recolor"] for r in wise], "s-", color="#059669", lw=2.4, ms=7, label=r"Task B: Recolor-25 ($R_{\mathrm{recolor}}$, CIELAB)")
    ax1.plot(lams, [r["mean_both"] for r in wise], "D--", color="#7c3aed", lw=2.2, ms=7, label=r"Combined E11 Mean (Peak: $\lambda=0.25 \rightarrow 0.876$)")
    ax1.plot(lams, [r["leak"] for r in wise], "^:", color="#dc2626", lw=2.1, ms=6.5, label=r"Recolor Untouched Leakage $\downarrow$ ($23.3\% \rightarrow 1.7\%$)")

    ax1.axvspan(0.20, 0.50, color="#ede9fe", alpha=0.45, label="Pareto Optimal Zone (0 extra Colab Units)")
    ax1.annotate("F15 Closed-Set\nOverfitting ($\\lambda=1.0$)", xy=(1.0, 0.634), xytext=(0.64, 0.38),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4), fontsize=9, color="#b91c1c", fontweight="bold")
    ax1.annotate("WiSE25 Winner\n0.876 Mean · 1.7% Leak", xy=(0.25, 0.876), xytext=(0.30, 0.985),
                 arrowprops=dict(arrowstyle="->", color="#6d28d9", lw=1.4), fontsize=8.8, color="#5b21b6", fontweight="bold")
    ax1.set_title(r"A. WiSE-FT Weight Interpolation ($W_{\mathrm{base}} + \lambda\Delta W$)", fontweight="bold", pad=10)
    ax1.set_xlabel(r"Adapter Interpolation Strength ($\lambda$)")
    ax1.set_ylabel("Score / Leakage Rate (0 to 1)")
    ax1.set_xlim(-0.05, 1.07)
    ax1.set_ylim(-0.04, 1.09)
    ax1.grid(True, linestyle="--", alpha=0.35)
    # Place legend cleanly BELOW Panel A so zero data points or red triangles are ever covered
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.3, frameon=True, facecolor="white")

    # Panel B: Full 7-Model Bar Comparison on E11-Bench-50
    x = np.arange(len(rows))
    w = 0.25
    ax2.bar(x - w, [r["r_arch"] for r in rows], width=w, color="#3b82f6", label=r"Task A $R_{\mathrm{arch}}$")
    ax2.bar(x, [r["r_recolor"] for r in rows], width=w, color="#10b981", label=r"Task B $R_{\mathrm{recolor}}$")
    ax2.bar(x + w, [r["mono"] for r in rows], width=w, color="#f59e0b", label="3D Shading Mono")
    for idx, r in enumerate(rows):
        ax2.text(idx, max(r["r_arch"], r["r_recolor"], r["mono"]) + 0.025, f"Mean\n{r['mean_both']:.3f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b", linespacing=0.95)
    ax2.set_title("B. 7-Model Local M4 Ablation on E11-Bench-50 (4.06 GiB RAM)", fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in rows], fontsize=8.3)
    ax2.set_ylabel("Verified Score (0 to 1)")
    ax2.set_ylim(0, 1.16)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle(r"Pocket3D E11: WePM-4B Thai3D Architect & CIELAB Recolor (Zero-Glossary, 5.58 Colab Units)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=(0, 0.02, 1, 0.94))
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180, bbox_inches="tight")
    print(f"SAVED {FIG_OUT}")


if __name__ == "__main__":
    main()
