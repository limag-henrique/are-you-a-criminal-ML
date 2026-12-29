#!/usr/bin/env python3
"""Generate crisp two-panel Figure 2: Real archival stability across k, order,
batch size, and PCA-64 representation (from stability_summary.csv).

Zero photos, zero individual records, zero relinking risk.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "research_audit_v2" / "outputs" / "final" / "tables" / "stability_summary.csv"
OUT_DIR = ROOT / "docs" / "manuscript" / "figures"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
    })

    teal = "#0E6B78"
    coral = "#B84736"
    slate = "#3B4A59"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.5, 2.75), dpi=300,
        gridspec_kw={"width_ratios": [1.1, 1.05], "wspace": 0.42}
    )

    # Panel A: Stochastic stability across k = 32..128 (4,950 distinct pairs each)
    ks = [32, 48, 64, 80, 96, 128]
    ari_rows = [df[(df["instability_type"] == "stochastic") & (df["k"] == k) & (df["metric"] == "ari")].iloc[0] for k in ks]
    jac_rows = [df[(df["instability_type"] == "stochastic") & (df["k"] == k) & (df["metric"] == "target_jaccard")].iloc[0] for k in ks]

    ari_med = [r["median"] for r in ari_rows]
    ari_q1 = [r["q1"] for r in ari_rows]
    ari_q3 = [r["q3"] for r in ari_rows]
    jac_med = [r["median"] for r in jac_rows]
    jac_q1 = [r["q1"] for r in jac_rows]
    jac_q3 = [r["q3"] for r in jac_rows]
    jac_p95 = [r["p95"] for r in jac_rows]

    ax1.fill_between(ks, ari_q1, ari_q3, color=teal, alpha=0.18, label="ARI IQR")
    ax1.plot(ks, ari_med, marker="o", markersize=4, color=teal, linewidth=1.4, label="Median ARI (partition)")
    ax1.fill_between(ks, jac_q1, jac_q3, color=coral, alpha=0.20, label="Jaccard IQR")
    ax1.plot(ks, jac_med, marker="s", markersize=4, color=coral, linewidth=1.4, label="Median Jaccard (target)")
    ax1.plot(ks, jac_p95, linestyle="--", color=coral, linewidth=0.85, alpha=0.8, label="Jaccard P95")

    ax1.set_xticks(ks)
    ax1.set_ylim(-0.01, 0.48)
    ax1.set_xlabel("Cluster count (k; 4,950 distinct seed pairs each)")
    ax1.set_ylabel("Agreement / overlap (0 to 1)")
    ax1.set_title("A. Seed instability across k", loc="left", fontweight="bold", pad=6)
    ax1.grid(axis="both", color="#E2E8F0", linewidth=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=6.0)

    # Panel B: Perturbation comparison at k = 64
    labels = [
        "L2 vs. PCA-64*\n(1 pair)",
        "Row order\n(6 pairs)",
        "Batch size\n(10 pairs)",
        "Random seed\n(4,950 pairs)",
    ]
    types = ["representation", "operational_order", "operational_batch", "stochastic"]
    y = np.arange(len(labels))
    h = 0.34
    b_ari, b_jac = [], []
    for t in types:
        ra = df[(df["instability_type"] == t) & (df["k"] == 64) & (df["metric"] == "ari")].iloc[0]
        rj = df[(df["instability_type"] == t) & (df["k"] == 64) & (df["metric"] == "target_jaccard")].iloc[0]
        b_ari.append(float(ra["median"]))
        b_jac.append(float(rj["median"]))

    ax2.barh(y + h / 2, b_ari, height=h, color=teal, alpha=0.92, label="Median ARI")
    for yi, jv in zip(y, b_jac):
        ax2.barh(yi - h / 2, max(jv, 0.002), height=h, color=coral, alpha=0.92,
                 label="Median Jaccard" if yi == 0 else None)
        ax2.text(max(jv, 0.002) + 0.003, yi - h / 2, f"{jv:.3f}", va="center", fontsize=6.5, color=coral)
    for yi, av in zip(y, b_ari):
        ax2.text(av + 0.003, yi + h / 2, f"{av:.3f}", va="center", fontsize=6.5, color=teal, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.0)
    ax2.set_xlim(0.0, 0.145)
    ax2.set_xlabel("Median agreement / overlap")
    ax2.set_title("B. Perturbations at k = 64", loc="left", fontweight="bold", pad=6)
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2,
        frameon=False, fontsize=6.4, handlelength=1.2, columnspacing=1.2
    )

    plt.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.25)
    fig.savefig(OUT_DIR / "fig2_stability_curves.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig2_stability_curves.pdf", facecolor="white")
    plt.close(fig)
    print("Saved fig2_stability_curves.{png,pdf}")


if __name__ == "__main__":
    main()
