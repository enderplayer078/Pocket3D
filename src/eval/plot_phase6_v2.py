"""Generate publication-grade Phase 6 (WePM-4B v2) figures and sync results/metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

P6_CLOUD_JSON = RES_DIR / "phase6_v2_4b_results.json"
P6_4B_BASE_JSON = RES_DIR / "phase6_4b_base_simready10.json"
P6_4B_SFT_LOCAL_JSON = RES_DIR / "phase6_4b_sft_local_closed_loop.json"
P6_4B_GRPO_LOCAL_JSON = RES_DIR / "phase6_4b_v2_local_closed_loop.json"
P6_3MODE_JSON = RES_DIR / "phase6_4b_3mode_audit.json"
METRICS_JSON = RES_DIR / "metrics.json"


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)


def _load_opt(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def plot_scaling_and_tradeoff(cloud: dict, sft_loc: dict | None, grpo_loc: dict | None) -> None:
    sft_sim = cloud["runs"]["sft_v2_4b_rslora"]["eval"]["simready_10"]
    grpo_sim = cloud["runs"]["grpo_v2_4b_visual"]["eval"]["simready_10"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=170)

    # Panel A: Full 2B -> 4B Progression on Matched SimReady-10
    labels = [
        "2B Base\n(P1)",
        "2B SFT\n(P3)",
        "2B GRPO\n(P3)",
        "2B Local\nCL (P4)",
        "4B Base\nCL (P6)",
        "4B SFT\nCloud",
        "4B GRPO\nCloud",
    ]
    pass1 = [0.0, 20.0, 50.0, 30.0, 0.0, sft_sim["glb_build_pass_rate"] * 100.0, grpo_sim["glb_build_pass_rate"] * 100.0]
    closed = [0.0, 20.0, 50.0, 80.0, 20.0, sft_sim["glb_build_pass_rate"] * 100.0, grpo_sim["glb_build_pass_rate"] * 100.0]

    if sft_loc:
        s = sft_loc["summary"]
        labels.append("4B SFT\nLocal CL")
        pass1.append(s["pass1_glb_pass_rate"] * 100.0)
        closed.append(s["closed_loop_glb_pass_rate"] * 100.0)
    if grpo_loc:
        s = grpo_loc["summary"]
        labels.append("4B GRPO\nLocal CL")
        pass1.append(s["pass1_glb_pass_rate"] * 100.0)
        closed.append(s["closed_loop_glb_pass_rate"] * 100.0)

    x = np.arange(len(labels))
    w = 0.37
    b1 = ax1.bar(x - w / 2, pass1, w, label="Single-Shot Pass@1 (%)", color="#6366f1")
    b2 = ax1.bar(x + w / 2, closed, w, label="Best / Closed-Loop k<=3 (%)", color="#059669")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Executable .glb Pass Rate (%)", fontsize=10)
    ax1.set_title("Pocket3D v1 (2B) -> v2 (4B) Progression on Matched SimReady-10", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)
    _style_ax(ax1)

    # Panel B: 4B-SFT vs 4B-GRPO-v2 Reliability vs Visual Fidelity Trade-Off (2nd-Order Proxy Audit)
    metrics = [
        "Syntax\nPass",
        "Pass@1\nGLB",
        "Multi-Part\n(Built)",
        "Mode E\nVisual Sim",
        "Mode J\nP(Accurate)",
        "Anti-Proxy\n1-P(Proxy)",
    ]
    sft_mp = (sft_sim["multipart_glb_count"] / max(sft_sim["glb_build_count"], 1)) * 100.0
    grpo_mp = (grpo_sim["multipart_glb_count"] / max(grpo_sim["glb_build_count"], 1)) * 100.0
    sft_vals = [
        sft_sim["syntax_pass_rate"] * 100.0,
        sft_sim["glb_build_pass_rate"] * 100.0,
        sft_mp,
        sft_sim["mean_visual_sim_built"] * 100.0,
        sft_sim["mean_jev_acc_built"] * 100.0,
        (1.0 - sft_sim["mean_jev_proxy_built"]) * 100.0,
    ]
    grpo_vals = [
        grpo_sim["syntax_pass_rate"] * 100.0,
        grpo_sim["glb_build_pass_rate"] * 100.0,
        grpo_mp,
        grpo_sim["mean_visual_sim_built"] * 100.0,
        grpo_sim["mean_jev_acc_built"] * 100.0,
        (1.0 - grpo_sim["mean_jev_proxy_built"]) * 100.0,
    ]
    x2 = np.arange(len(metrics))
    bs = ax2.bar(x2 - w / 2, sft_vals, w, label="Stage A: 4B-SFT rsLoRA (475 tok)", color="#0284c7")
    bg = ax2.bar(x2 + w / 2, grpo_vals, w, label="Stage B: 4B-GRPO-v2 (340 tok)", color="#f97316")
    for bars in (bs, bg):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax2.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax2.text(1.0, 108, "Execution Reliability (+)", ha="center", fontsize=8.5, color="#047857", fontweight="bold")
    ax2.text(4.0, 108, "Visual Fidelity Audit (-)", ha="center", fontsize=8.5, color="#c2410c", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=8.3)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Score (%)", fontsize=10)
    ax2.set_title("Honest Visual Audit: 2-Primitive Conservative Trade-Off (SimReady-10)", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.3)
    _style_ax(ax2)

    plt.tight_layout()
    out = FIG_DIR / "phase6_scaling_2b_vs_4b.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"Saved {out}")


def plot_grpo_v2_dynamics(cloud: dict) -> None:
    sft_curve = cloud["runs"]["sft_v2_4b_rslora"].get("loss_curve", [])
    grpo_curve = cloud["runs"]["grpo_v2_4b_visual"].get("rl_curve", [])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=170)

    # Panel A: Stage A SFT Loss Curve
    if sft_curve:
        steps = [p["step"] for p in sft_curve]
        losses = [p["loss"] for p in sft_curve]
        ax1.plot(steps, losses, marker="o", markersize=3.8, linewidth=2.0, color="#0284c7", label="Stage A rsLoRA r=32 Loss")
        ax1.fill_between(steps, losses, alpha=0.12, color="#0284c7")
        ax1.annotate(
            f"Final: {losses[-1]:.3f}",
            xy=(steps[-1], losses[-1]),
            xytext=(steps[-1] - 200, losses[-1] + 0.25),
            arrowprops={"arrowstyle": "->", "color": "#0284c7"},
            fontsize=8.5,
            fontweight="bold",
            color="#0369a1",
        )
    ax1.set_title("Stage A: WePM-4B SFT (3,613 Multi-Domain)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Optimizer Step (bs_eff=16)")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1)

    # Panel B: Stage B GRPO v2 Reward, GLB Pass & Multi-Part Rate
    if grpo_curve:
        gs = [p["step"] for p in grpo_curve]
        rw = [p["mean_reward"] for p in grpo_curve]
        ma10 = [p.get("ma10_reward", p["mean_reward"]) for p in grpo_curve]
        gp = [p.get("glb_pass_rate", 0.0) for p in grpo_curve]
        mp = [p.get("multipart_rate", 0.0) for p in grpo_curve]
        gp_ma = [float(np.mean(gp[max(0, i - 9) : i + 1])) for i in range(len(gp))]
        mp_ma = [float(np.mean(mp[max(0, i - 9) : i + 1])) for i in range(len(mp))]

        ax2.scatter(gs, rw, s=11, alpha=0.25, color="#f97316", label="Step Reward (G=4)")
        ax2.plot(gs, ma10, linewidth=2.2, color="#ea580c", label="Reward MA-10")
        ax2.plot(gs, gp_ma, linewidth=2.0, linestyle="--", color="#059669", label="GLB Pass MA-10")
        ax2.plot(gs, mp_ma, linewidth=1.8, linestyle=":", color="#0284c7", label="Multi-Part MA-10")
        ax2.set_ylim(0, 1.08)
    ax2.set_title("Stage B: Visual-GRPO v2 (480 CYCLES Rollouts)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("GRPO Step (120 steps x G=4)")
    ax2.set_ylabel("Reward / Pass Rate")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)
    _style_ax(ax2)

    # Panel C: KL Stability + Live Visual Similarity Trajectory
    if grpo_curve:
        gs = [p["step"] for p in grpo_curve]
        kl = [p.get("kl_div", 0.0) for p in grpo_curve]
        vis = [p.get("mean_visual_sim", 0.0) for p in grpo_curve]
        vis_ma = [float(np.mean([v for v in vis[max(0, i - 9) : i + 1] if v > 0] or [0.0])) for i in range(len(vis))]

        l1 = ax3.plot(gs, kl, linewidth=1.8, color="#7c3aed", label="KL Divergence (vs SFT Ref)")
        ax3.set_ylabel("KL Divergence", color="#6d28d9")
        ax3.tick_params(axis="y", labelcolor="#6d28d9")
        ax3.set_ylim(0, max(max(kl) * 1.35, 0.20))

        ax3b = ax3.twinx()
        l2 = ax3b.plot(gs, vis_ma, linewidth=2.0, linestyle="-.", color="#0f766e", label="CYCLES Mode E Vis Sim MA-10")
        ax3b.set_ylabel("Mode E 256-d Visual Sim", color="#0f766e")
        ax3b.tick_params(axis="y", labelcolor="#0f766e")
        ax3b.set_ylim(0.55, 0.95)
        ax3b.spines["top"].set_visible(False)

        lines = l1 + l2
        ax3.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper right", fontsize=7.8)
    ax3.set_title("KL Control & Live Mode E Visual Similarity", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("GRPO Step")
    _style_ax(ax3)

    plt.tight_layout()
    out = FIG_DIR / "phase6_grpo_v2_dynamics.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"Saved {out}")


def plot_domain_and_local_m4(cloud: dict, base_loc: dict | None, sft_loc: dict | None, grpo_loc: dict | None) -> None:
    sft_ev = cloud["runs"]["sft_v2_4b_rslora"]["eval"]
    grpo_ev = cloud["runs"]["grpo_v2_4b_visual"]["eval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=170)

    # Panel A: 26-Asset Multi-Domain Breakdown (SimReady-10 / CAD-10 / MultiPart-OOD-6 / Overall-26)
    doms = ["simready_10", "cad_10", "ood_6", "overall"]
    dom_labels = ["SimReady-10\n(Household)", "CAD-10\n(Mechanical)", "OOD-6\n(Incl. Pokeball)", "Overall-26\n(All Domains)"]
    sft_p = [sft_ev[d]["glb_build_pass_rate"] * 100.0 for d in doms]
    grpo_p = [grpo_ev[d]["glb_build_pass_rate"] * 100.0 for d in doms]
    sft_v = [sft_ev[d]["mean_visual_sim_built"] * 100.0 for d in doms]
    grpo_v = [grpo_ev[d]["mean_visual_sim_built"] * 100.0 for d in doms]

    x = np.arange(len(doms))
    w = 0.20
    bars_all = [
        ax1.bar(x - 1.5 * w, sft_p, w, label="4B-SFT Pass@1 (%)", color="#0284c7"),
        ax1.bar(x - 0.5 * w, grpo_p, w, label="4B-GRPO Pass@1 (%)", color="#059669"),
        ax1.bar(x + 0.5 * w, sft_v, w, label="4B-SFT Visual Sim (%)", color="#7dd3fc"),
        ax1.bar(x + 1.5 * w, grpo_v, w, label="4B-GRPO Visual Sim (%)", color="#fdba74"),
    ]
    for bars in bars_all:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Score (%)", fontsize=10)
    ax1.set_title("Multi-Domain 26-Asset Evaluation (A100 BF16 Single-Shot)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    _style_ax(ax1)

    # Panel B: Local MacBook Air M4 4-bit MLX Closed-Loop Comparison
    loc_models = ["2B-GRPO\n(Phase 4)"]
    loc_p1 = [30.0]
    loc_cl = [80.0]
    loc_vis = [80.2]
    loc_ram = [2.80]

    if base_loc:
        s = base_loc["summary"]
        loc_models.append("4B-Base\n(Untuned)")
        loc_p1.append(s["pass1_glb_pass_rate"] * 100.0)
        loc_cl.append(s["closed_loop_glb_pass_rate"] * 100.0)
        loc_vis.append(s["mean_visual_sim_built"] * 100.0)
        loc_ram.append(base_loc["peak_memory_gib"])
    if sft_loc:
        s = sft_loc["summary"]
        loc_models.append("4B-SFT\n(Phase 6)")
        loc_p1.append(s["pass1_glb_pass_rate"] * 100.0)
        loc_cl.append(s["closed_loop_glb_pass_rate"] * 100.0)
        loc_vis.append(s["mean_visual_sim_built"] * 100.0)
        loc_ram.append(sft_loc["peak_memory_gib"])
    if grpo_loc:
        s = grpo_loc["summary"]
        loc_models.append("4B-GRPO-v2\n(Phase 6)")
        loc_p1.append(s["pass1_glb_pass_rate"] * 100.0)
        loc_cl.append(s["closed_loop_glb_pass_rate"] * 100.0)
        loc_vis.append(s["mean_visual_sim_built"] * 100.0)
        loc_ram.append(grpo_loc["peak_memory_gib"])

    x2 = np.arange(len(loc_models))
    w2 = 0.25
    bl1 = ax2.bar(x2 - w2, loc_p1, w2, label="Local Pass@1 (%)", color="#6366f1")
    bl2 = ax2.bar(x2, loc_cl, w2, label="Local Closed-Loop k<=3 (%)", color="#059669")
    bl3 = ax2.bar(x2 + w2, loc_vis, w2, label="Built Visual Sim (%)", color="#0284c7")
    for bars in (bl1, bl2, bl3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for idx, ram in enumerate(loc_ram):
        ax2.text(idx, 107, f"Peak {ram:.2f} GiB", ha="center", fontsize=8, color="#475569", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(loc_models, fontsize=8.8)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Score (%)", fontsize=10)
    ax2.set_title("100% Local MacBook Air M4 (4-bit MLX) on SimReady-10", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.8)
    _style_ax(ax2)

    plt.tight_layout()
    out = FIG_DIR / "phase6_domain_breakdown_26.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"Saved {out}")


def sync_metrics_json(cloud: dict, base_loc: dict | None, sft_loc: dict | None, grpo_loc: dict | None, audit_3m: dict | None) -> None:
    if not METRICS_JSON.is_file():
        return
    m = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    m["updated"] = "2026-12-09"
    p6_block: dict = {
        "gpu": cloud.get("gpu"),
        "base_model": cloud.get("base_model"),
        "sft_train_size": cloud.get("sft_train_size"),
        "rl_pool_size": cloud.get("rl_pool_size"),
        "val_size": cloud.get("val_size"),
        "total_wall_seconds": cloud.get("total_wall_seconds"),
        "rag_5000_export": cloud.get("rag_5000_export"),
        "cloud_sft_v2_4b_rslora": {
            "train_seconds": cloud["runs"]["sft_v2_4b_rslora"]["train_seconds"],
            "peak_vram_gib": cloud["runs"]["sft_v2_4b_rslora"]["peak_vram_gib"],
            "final_loss": cloud["runs"]["sft_v2_4b_rslora"]["final_loss"],
            "eval": {k: v for k, v in cloud["runs"]["sft_v2_4b_rslora"]["eval"].items() if k != "details"},
        },
        "cloud_grpo_v2_4b_visual": {
            "train_seconds": cloud["runs"]["grpo_v2_4b_visual"]["train_seconds"],
            "peak_vram_gib": cloud["runs"]["grpo_v2_4b_visual"]["peak_vram_gib"],
            "eval": {k: v for k, v in cloud["runs"]["grpo_v2_4b_visual"]["eval"].items() if k != "details"},
        },
    }
    if base_loc:
        p6_block["local_4b_base_closed_loop"] = {
            "model": base_loc["model"],
            "peak_memory_gib": base_loc["peak_memory_gib"],
            "summary": base_loc["summary"],
        }
    if sft_loc:
        p6_block["local_4b_sft_closed_loop"] = {
            "model": sft_loc["model"],
            "peak_memory_gib": sft_loc["peak_memory_gib"],
            "total_wall_seconds": sft_loc["total_wall_seconds"],
            "summary": sft_loc["summary"],
        }
    if grpo_loc:
        p6_block["local_4b_grpo_closed_loop"] = {
            "model": grpo_loc["model"],
            "peak_memory_gib": grpo_loc["peak_memory_gib"],
            "total_wall_seconds": grpo_loc["total_wall_seconds"],
            "summary": grpo_loc["summary"],
        }
    if audit_3m:
        p6_block["local_4b_3mode_audit"] = audit_3m
    m["phase6_pocket3d_v2_4b"] = p6_block
    METRICS_JSON.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Synced {METRICS_JSON}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cloud = json.loads(P6_CLOUD_JSON.read_text(encoding="utf-8"))
    base_loc = _load_opt(P6_4B_BASE_JSON)
    sft_loc = _load_opt(P6_4B_SFT_LOCAL_JSON)
    grpo_loc = _load_opt(P6_4B_GRPO_LOCAL_JSON)
    audit_3m = _load_opt(P6_3MODE_JSON)

    plot_scaling_and_tradeoff(cloud, sft_loc, grpo_loc)
    plot_grpo_v2_dynamics(cloud)
    plot_domain_and_local_m4(cloud, base_loc, sft_loc, grpo_loc)
    sync_metrics_json(cloud, base_loc, sft_loc, grpo_loc, audit_3m)


if __name__ == "__main__":
    main()
