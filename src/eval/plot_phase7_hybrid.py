"""Generate publication-grade Phase 7 Hybrid Local 3D Studio figures and sync results/metrics.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Volumes/A/AI Workshop II")
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

APP_A_JSON = RES_DIR / "phase7_approach_a_benchmark.json"
CROSS_JSON = RES_DIR / "phase7_cross_paradigm_benchmark.json"
RAG_RICH_SUMMARY = ROOT / "data" / "rag_index" / "rag_rich" / "rag_rich_summary.json"
METRICS_JSON = RES_DIR / "metrics.json"


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)


def _load_iso_tile(path: str | Path | None, size: int = 260) -> Image.Image:
    """Crop the ISOMETRIC top-left quadrant from a 768x768 4-view render, or resize a single target image."""
    if not path or not Path(path).is_file():
        im = Image.new("RGB", (size, size), (235, 237, 240))
        d = ImageDraw.Draw(im)
        d.text((size // 3, size // 2 - 8), "FAILED", fill=(180, 40, 40))
        return im
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w == 768 and h == 768:
        im = im.crop((0, 0, 384, 384))
    return im.resize((size, size), Image.Resampling.LANCZOS)


def plot_approach_a_shootout(app_a: dict) -> None:
    order = [
        ("wepm4b_from_scratch", "WePM-4B\nFrom-Scratch"),
        ("wepm4b_retrieve_edit", "WePM-4B\nRetrieve-Edit"),
        ("qwen3_8b_retrieve_edit", "Qwen3-8B\nRetrieve-Edit"),
        ("qwen25_coder_7b_retrieve_edit", "Qwen2.5-Coder-7B\nRetrieve-Edit"),
    ]
    by_id = {r["config_id"]: r for r in app_a["leaderboard"]}
    rows = [(lbl, by_id[cid]) for cid, lbl in order if cid in by_id]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=170)

    # Panel A: Core Metrics Bar Chart
    labels = [lbl for lbl, _ in rows]
    x = np.arange(len(labels))
    w = 0.17
    metrics = [
        ("Pass@1 (%)", [r["pass1_rate"] * 100 for _, r in rows], "#6366f1"),
        ("Dim Exact (%)", [r["dim_adherence_rate"] * 100 for _, r in rows], "#059669"),
        ("Thai/EN Color (%)", [r["color_adherence_rate"] * 100 for _, r in rows], "#d97706"),
        ("Mode E Vis (%)", [r["mean_visual_sim_built"] * 100 for _, r in rows], "#0284c7"),
        ("Mode J P(Acc) (%)", [r["mean_jev_acc_built"] * 100 for _, r in rows], "#7c3aed"),
    ]
    for i, (m_lbl, vals, col) in enumerate(metrics):
        offs = (i - 2) * w
        bars = ax1.bar(x + offs, vals, w, label=m_lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)", fontsize=10)
    ax1.set_title("Approach A: From-Scratch vs Retrieve-then-Edit (8 Thai + EN Prompts)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.2)
    _style_ax(ax1)

    # Panel B: Efficiency & Holistic Score (Latency vs Overall Score + Peak RAM annotations)
    overall = [r["overall_score"] * 100 for _, r in rows]
    lat = [r["mean_latency_s"] for _, r in rows]
    ram = [r["peak_memory_gib"] for _, r in rows]
    colors = ["#94a3b8", "#0284c7", "#f97316", "#059669"]
    bars2 = ax2.bar(x, overall, width=0.48, color=colors)
    for idx, b in enumerate(bars2):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%\n({lat[idx]:.1f}s · {ram[idx]:.2f} GiB)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Composite Approach A Score (%)", fontsize=10)
    ax2.set_title("Model Shootout on MacBook Air M4 16 GB (4-bit MLX)", fontsize=11, fontweight="bold")
    _style_ax(ax2)

    plt.tight_layout()
    out = FIG_DIR / "phase7_approach_a_shootout.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"Saved {out}")


def plot_approach_a_visual_grid(app_a: dict) -> None:
    """Side-by-side isometric visual proof: From-Scratch vs Retrieve-then-Edit on Thai furniture prompts."""
    runs_by_id = {r["config_id"]: {x["item_id"]: x for x in r["items"]} for r in app_a["runs"]}
    cols = [
        ("wepm4b_from_scratch", "WePM-4B From-Scratch"),
        ("wepm4b_retrieve_edit", "WePM-4B Retrieve-Edit"),
        ("qwen3_8b_retrieve_edit", "Qwen3-8B Retrieve-Edit"),
        ("qwen25_coder_7b_retrieve_edit", "Qwen2.5-Coder-7B (Winner)"),
    ]
    row_items = [
        ("th_dining_table", "Thai Dining Table\n150x85x76cm Walnut + Black Legs"),
        ("th_wooden_chair", "Thai Wooden Chair\n48x46x96cm Green Seat + Oak"),
        ("th_office_desk", "Thai Office Desk\n160x75x75cm Birch + Dark Drawers"),
        ("th_bar_stool", "Thai Bar Stool\n75cm Red Seat + Brass Ring"),
    ]
    fig, axes = plt.subplots(len(row_items), len(cols), figsize=(13.2, 12.6), dpi=150)
    for r_idx, (iid, r_lbl) in enumerate(row_items):
        for c_idx, (cid, c_lbl) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            item = runs_by_id.get(cid, {}).get(iid, {})
            img = _load_iso_tile(item.get("best_render_path"), size=280)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(c_lbl, fontsize=9.8, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(r_lbl, fontsize=8.5, fontweight="bold", rotation=90, labelpad=8)
            ok = item.get("best_build_ok")
            dim_ok = item.get("dim_ok")
            col_ok = item.get("color_ok")
            mc = item.get("best_mesh_count", 0)
            sub = f"PASS {mc}m | Dim:{'OK' if dim_ok else 'X'} | Col:{'OK' if col_ok else 'X'}" if ok else "BUILD FAIL"
            ax.set_xlabel(sub, fontsize=8, color="#065f46" if (ok and dim_ok and col_ok) else ("#92400e" if ok else "#991b1b"), fontweight="bold")
    fig.suptitle("Approach A Visual Proof: From-Scratch Hallucination vs Retrieve-then-Edit (Thai Prompts)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    out = FIG_DIR / "phase7_approach_a_visual_grid.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def plot_cross_paradigm(cross: dict) -> None:
    s10 = cross["summary_simready10"]
    order = [
        ("wepm4b_sft_cl", "Code-to-3D\nWePM-4B-SFT\n(CL k<=3)"),
        ("wepm4b_v2_cl", "Code-to-3D\nWePM-4B-v2\n(CL k<=3)"),
        ("triposr", "Mesh Gen\nTripoSR\n(MPS 256)"),
        ("hunyuan3d", "Mesh Gen\nHunyuan3D\n2mini-turbo"),
    ]
    rows = [(lbl, s10[k]) for k, lbl in order if k in s10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.5), dpi=170)
    labels = [lbl for lbl, _ in rows]
    x = np.arange(len(labels))
    w = 0.25

    vis = [r["mean_visual_sim_256d"] * 100 for _, r in rows]
    jev = [r["mean_jev_p_acc"] * 100 for _, r in rows]
    comp = [r["mean_composite"] * 100 for _, r in rows]

    b1 = ax1.bar(x - w, vis, w, label="4-View Mode E Vis Sim (%)", color="#0284c7")
    b2 = ax1.bar(x, jev, w, label="4-View Mode J P(Acc) (%)", color="#059669")
    b3 = ax1.bar(x + w, comp, w, label="Composite Fidelity (%)", color="#6366f1")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("WePM-4B 4-View Audit Score (%)", fontsize=10)
    ax1.set_title("Cross-Paradigm Visual Quality on Matched SimReady-10", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.4)
    _style_ax(ax1)

    # Panel B: Speed, Peak RAM, and Parametric Editability Trade-Off
    lat = [r["mean_latency_s"] for _, r in rows]
    ram = [r["peak_memory_gib"] for _, r in rows]
    sliders = [r["mean_parametric_sliders"] for _, r in rows]
    cols = ["#059669", "#0284c7", "#d97706", "#7c3aed"]
    b_lat = ax2.bar(x, lat, width=0.45, color=cols)
    for idx, b in enumerate(b_lat):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 2.2,
            f"{h:.1f}s\nRAM: {ram[idx]:.2f} GiB\nSliders: {sliders[idx]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, max(lat + [100]) * 1.32)
    ax2.set_ylabel("Mean Generation Latency (seconds / item)", fontsize=10)
    ax2.set_title("M4 16 GB Runtime, Memory & Parametric Editability Trade-Off", fontsize=11, fontweight="bold")
    _style_ax(ax2)

    plt.tight_layout()
    out = FIG_DIR / "phase7_cross_paradigm_comparison.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"Saved {out}")


def plot_cross_paradigm_visual_matrix(cross: dict) -> None:
    """Visual side-by-side matrix: Input 2D -> Code-to-3D -> TripoSR -> Hunyuan3D-2mini on key matched assets."""
    item_by_id = {x["id"]: x for x in cross["matched_items"]}
    sys_maps = {k: {r["item_id"]: r for r in v} for k, v in cross["systems"].items()}

    showcase_ids = [
        ("furniture-dining_table", "Wooden Dining Table\n(Furniture CAD)"),
        ("ood-pokeball", "OOD Pokéball\n(Flat 2D Icon)"),
        ("simready-food_beverage_beerBottle_h01", "SimReady Beer Bottle\n(Glassware)"),
        ("simready-testingTool_multimeter_c01", "SimReady Multimeter\n(Electronics)"),
        ("simready-tool_hammer_a03", "SimReady Claw Hammer\n(Hand Tool)"),
    ]
    col_defs = [
        ("input", "Target 2D Image"),
        ("code3d", "Code-to-3D (Pocket3D)"),
        ("triposr", "TripoSR (MPS 256)"),
        ("hunyuan3d", "Hunyuan3D-2mini-turbo"),
    ]
    fig, axes = plt.subplots(len(showcase_ids), len(col_defs), figsize=(13.2, 15.2), dpi=150)
    for r_idx, (iid, r_lbl) in enumerate(showcase_ids):
        item = item_by_id[iid]
        for c_idx, (ckey, clbl) in enumerate(col_defs):
            ax = axes[r_idx, c_idx]
            if ckey == "input":
                img = _load_iso_tile(item["image_path"], size=260)
                sub = "Input Reference"
            elif ckey == "code3d":
                rec = sys_maps.get("winner_coder_table", {}).get(iid) or sys_maps.get("wepm4b_sft_cl", {}).get(iid, {})
                img = _load_iso_tile(rec.get("render_path"), size=260)
                c = rec.get("critic") or {}
                sub = f"Vis={c.get('visual_sim_256d', 0):.2f} · {rec.get('params_count', 0)} sliders"
            else:
                rec = sys_maps.get(ckey, {}).get(iid, {})
                img = _load_iso_tile(rec.get("render_path"), size=260)
                c = rec.get("critic") or {}
                sub = f"Vis={c.get('visual_sim_256d', 0):.2f} · {rec.get('faces', 0)//1000}k f · 0 sliders"
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(clbl, fontsize=9.8, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(r_lbl, fontsize=8.5, fontweight="bold", labelpad=8)
            ax.set_xlabel(sub, fontsize=8, color="#1e293b", fontweight="bold")
    fig.suptitle("Phase 7 Cross-Paradigm Visual Audit: Code-to-3D vs Local Mesh Generators on MacBook Air M4 16 GB", fontsize=12.2, fontweight="bold", y=0.995)
    plt.tight_layout()
    out = FIG_DIR / "phase7_cross_paradigm_visual_matrix.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def sync_metrics_json(app_a: dict, cross: dict, rag_rich: dict | None) -> None:
    m = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    m["updated"] = time.strftime("%Y-%m-%d")
    m["phase7_hybrid_studio"] = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": "MacBook Air M4 16 GB Unified RAM (External SSD /Volumes/A)",
        "rag_rich_library": rag_rich,
        "approach_a_retrieve_then_edit": {
            "n_prompts": app_a["n_prompts"],
            "winner_config": app_a["winner_config"],
            "winner_model": app_a["winner_model"],
            "leaderboard": app_a["leaderboard"],
        },
        "approach_b_and_cross_paradigm": {
            "n_matched_items": cross["n_matched_items"],
            "summary_simready10": cross["summary_simready10"],
            "summary_overall_12": cross["summary_overall"],
            "router_evaluation": {
                "n_cases": cross["router_evaluation"]["n_cases"],
                "accuracy": cross["router_evaluation"]["accuracy"],
                "mean_decision_seconds": cross["router_evaluation"]["mean_decision_seconds"],
            },
        },
    }
    METRICS_JSON.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {METRICS_JSON}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    app_a = json.loads(APP_A_JSON.read_text(encoding="utf-8"))
    cross = json.loads(CROSS_JSON.read_text(encoding="utf-8"))
    rag_rich = json.loads(RAG_RICH_SUMMARY.read_text(encoding="utf-8")) if RAG_RICH_SUMMARY.is_file() else None

    plot_approach_a_shootout(app_a)
    plot_approach_a_visual_grid(app_a)
    plot_cross_paradigm(cross)
    plot_cross_paradigm_visual_matrix(cross)
    sync_metrics_json(app_a, cross, rag_rich)


if __name__ == "__main__":
    main()
