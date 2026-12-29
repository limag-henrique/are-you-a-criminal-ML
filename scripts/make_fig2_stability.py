#!/usr/bin/env python3
"""Generate publication-grade Figure 2: Archival clustering instability across
group counts (k) and routine operational perturbations (from stability_summary.csv).

Matches Figure 1's editorial print aesthetic (pure white paper canvas,
warm charcoal ink + single deep crimson accent, direct end-of-line labels,
clean lollipop dot plot instead of heavy bars).

Zero photographs, zero individual records, zero relinking risk.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "research_audit_v2" / "outputs" / "final" / "tables" / "stability_summary.csv"
OUT_DIR = ROOT / "docs" / "manuscript" / "figures"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ink = "#1C1917"
    crimson = "#9B2226"
    stone_dark = "#57534E"
    stone_mid = "#A8A29E"
    stone_light = "#E7E5E4"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.edgecolor": ink,
        "axes.linewidth": 0.65,
        "xtick.color": stone_dark,
        "ytick.color": ink,
        "text.color": ink,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.05, 3.05), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42}
    )

    # =========================================================================
    # PANEL A: Seed instability across k = 32..128 (4,950 distinct pairs each)
    # =========================================================================
    ks = [32, 48, 64, 80, 96, 128]
    ari_rows = [df[(df["instability_type"] == "stochastic") & (df["k"] == k) & (df["metric"] == "ari")].iloc[0] for k in ks]
    jac_rows = [df[(df["instability_type"] == "stochastic") & (df["k"] == k) & (df["metric"] == "target_jaccard")].iloc[0] for k in ks]

    ari_med = [float(r["median"]) for r in ari_rows]
    ari_q1 = [float(r["q1"]) for r in ari_rows]
    ari_q3 = [float(r["q3"]) for r in ari_rows]
    jac_med = [float(r["median"]) for r in jac_rows]
    jac_q1 = [float(r["q1"]) for r in jac_rows]
    jac_q3 = [float(r["q3"]) for r in jac_rows]
    jac_p95 = [float(r["p95"]) for r in jac_rows]

    ax1.fill_between(ks, ari_q1, ari_q3, color=ink, alpha=0.10, zorder=1)
    ax1.plot(ks, ari_med, marker="o", markersize=4.0, color=ink, linewidth=1.35, zorder=3)
    ax1.fill_between(ks, jac_q1, jac_q3, color=crimson, alpha=0.13, zorder=1)
    ax1.plot(ks, jac_med, marker="s", markersize=4.0, color=crimson, linewidth=1.35, zorder=4)
    ax1.plot(ks, jac_p95, linestyle="--", color=crimson, linewidth=0.85, alpha=0.75, zorder=2)

    # Direct clean end-of-line labels with well-separated vertical anchors & subtle ticks
    ax1.annotate(
        "95th pct. overlap", xy=(128, jac_p95[-1]), xytext=(134, 0.165),
        fontsize=6.4, color=crimson, va="center", ha="left", alpha=0.88,
        arrowprops=dict(arrowstyle="-", color=crimson, linewidth=0.5, alpha=0.5)
    )
    ax1.annotate(
        "Full grouping\n(median ARI)", xy=(128, ari_med[-1]), xytext=(134, 0.095),
        fontsize=6.4, fontweight="bold", color=ink, va="center", ha="left", linespacing=1.12,
        arrowprops=dict(arrowstyle="-", color=ink, linewidth=0.5, alpha=0.5)
    )
    ax1.annotate(
        "Flagged group\n(median overlap)", xy=(128, jac_med[-1]), xytext=(134, 0.016),
        fontsize=6.4, fontweight="bold", color=crimson, va="center", ha="left", linespacing=1.12,
        arrowprops=dict(arrowstyle="-", color=crimson, linewidth=0.5, alpha=0.5)
    )

    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=7.2)
    ax1.set_xlim(28, 174)
    ax1.set_ylim(-0.025, 0.47)
    ax1.set_xlabel("Number of visual groups (k; 4,950 seed pairs each)", fontsize=7.4, labelpad=5)
    ax1.set_ylabel("Agreement / overlap (0 to 1)", fontsize=7.4, labelpad=4)
    ax1.grid(axis="y", color=stone_light, linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(stone_mid)
    ax1.tick_params(length=3, width=0.6)

    ax1.text(0.0, 1.078, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=ink, va="bottom")
    ax1.text(0.058, 1.081, "Low stability across group counts", transform=ax1.transAxes,
             fontsize=8.3, fontweight="bold", color=ink, va="bottom")
    ax1.plot([0.0, 1.0], [1.053, 1.053], transform=ax1.transAxes, color=ink, linewidth=1.1, clip_on=False)

    # =========================================================================
    # PANEL B: Routine operational perturbations at k = 64 (paired lollipop dots)
    # =========================================================================
    labels = [
        "PCA-64 projection*\n(1 pair)",
        "Shuffling row order\n(6 pairs)",
        "Changing batch size\n(10 pairs)",
        "Changing random seed\n(4,950 pairs)",
    ]
    types = ["representation", "operational_order", "operational_batch", "stochastic"]
    y = np.arange(len(labels), dtype=float)
    offset = 0.16

    for yi, t in zip(y, types):
        ra = df[(df["instability_type"] == t) & (df["k"] == 64) & (df["metric"] == "ari")].iloc[0]
        rj = df[(df["instability_type"] == t) & (df["k"] == 64) & (df["metric"] == "target_jaccard")].iloc[0]
        av, jv = float(ra["median"]), float(rj["median"])

        ax2.plot([0, av], [yi + offset, yi + offset], color=stone_mid, linewidth=1.1, zorder=2)
        ax2.scatter([av], [yi + offset], s=32, color=ink, marker="o", zorder=4)
        ax2.text(av + 0.004, yi + offset, f"{av:.3f}", fontsize=6.8, fontweight="bold", color=ink, va="center")

        ax2.plot([0, max(jv, 0.0005)], [yi - offset, yi - offset], color=crimson, linewidth=1.1, alpha=0.65, zorder=2)
        ax2.scatter([jv], [yi - offset], s=30, color=crimson, marker="s", zorder=4)
        ax2.text(jv + 0.004, yi - offset, f"{jv * 100:.1f}%", fontsize=6.8, fontweight="bold", color=crimson, va="center")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.0, linespacing=1.15)
    ax2.set_xlim(-0.003, 0.132)
    ax2.set_ylim(-0.55, 3.55)
    ax2.set_xticks([0.0, 0.04, 0.08, 0.12])
    ax2.set_xticklabels(["0.00", "0.04", "0.08", "0.12"], fontsize=7.2)
    ax2.set_xlabel("Median agreement / overlap (0 to 1)", fontsize=7.4, labelpad=5)
    ax2.grid(axis="x", color=stone_light, linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(stone_mid)
    ax2.tick_params(axis="y", length=0, pad=5)
    ax2.tick_params(axis="x", length=3, width=0.6)

    ax2.text(0.0, 1.078, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color=ink, va="bottom")
    ax2.text(0.075, 1.081, "Routine tweaks at k = 64", transform=ax2.transAxes,
             fontsize=8.3, fontweight="bold", color=ink, va="bottom")
    ax2.plot([0.0, 1.0], [1.053, 1.053], transform=ax2.transAxes, color=ink, linewidth=1.1, clip_on=False)

    handles = [
        Line2D([0], [0], marker="o", color=ink, linewidth=1.2, markeredgecolor="none", markersize=5.0,
               label="Full grouping agreement (median ARI)"),
        Line2D([0], [0], marker="s", color=crimson, linewidth=1.2, markeredgecolor="none", markersize=4.8,
               label="Flagged-group overlap (median Jaccard)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False,
        fontsize=6.6, bbox_to_anchor=(0.54, 0.01), handlelength=1.4, columnspacing=1.8
    )

    plt.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.235)
    fig.savefig(OUT_DIR / "fig2_stability_curves.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig2_stability_curves.pdf", facecolor="white")
    plt.close(fig)
    print("Saved polished editorial fig2_stability_curves.{png,pdf}")


if __name__ == "__main__":
    main()
