#!/usr/bin/env python3
"""Generate publication-grade Figure 1 for Weizenbaum Conference 2027.

Editorial print aesthetic (pure white paper canvas, warm lithographic charcoal
ink + single deep crimson accent, high data-ink ratio, connected dumbbell gap
plot + uncluttered paired-run zoom, plain-language labels).

Zero photographs, zero personal records, zero relinking risk.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENS_DIR = ROOT / "artifacts" / "weizenbaum_2027_synthetic_sensitivity"
GEN_DIR = ROOT / "artifacts" / "weizenbaum_2027_generated_audit"
ARCH_PATH = ROOT / "artifacts" / "weizenbaum_2027_archival_check" / "archival_verification.json"
OUT_DIR = ROOT / "docs" / "manuscript" / "figures"


def main() -> None:
    all_pairs = pd.read_csv(SENS_DIR / "all_config_pairs.csv")
    sens = json.loads((SENS_DIR / "synthetic_sensitivity_results.json").read_text(encoding="utf-8"))
    sci = json.loads((GEN_DIR / "scientific_results.json").read_text(encoding="utf-8"))
    arch = json.loads(ARCH_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Editorial 2-ink print palette: warm charcoal ink + stone grays + deep crimson
    ink = "#1C1917"
    crimson = "#9B2226"
    stone_dark = "#57534E"
    stone_mid = "#A8A29E"
    stone_light = "#E7E5E4"
    band_fill = "#F4F3F0"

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
        1, 2, figsize=(7.05, 3.55), dpi=300,
        gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.28}
    )

    # Pull verified statistics
    p_auc = arch["primary_oof"]["mean_fold_metrics"]["roc_auc"]
    p_min = arch["primary_oof"]["mean_fold_metrics"]["roc_auc_min"]
    p_max = arch["primary_oof"]["mean_fold_metrics"]["roc_auc_max"]
    s_jac = arch["stability_pairwise"]["k64_jaccard_median"]
    s_q25 = arch["stability_pairwise"]["k64_jaccard_q25"]
    s_q75 = arch["stability_pairwise"]["k64_jaccard_q75"]
    v_cal = arch["voronoi_tautology_checks"][1]["pooled_calibrated_auc"]

    cfg_map = {c["config_id"]: c for c in sens["configs"]}
    km_c = cfg_map["kmeans_n10_i300"]
    mbk_c = cfg_map["mbk_n1_i8"]
    null_info = sci["group_level_null_repeat0"]
    n_auc = float(null_info["mean_auc"])
    n_lo = float(null_info["q025_auc"])
    n_hi = float(null_info["q975_auc"])

    # =========================================================================
    # PANEL A: Connected dumbbell / gap plot (Overlap vs. Score on 0–1 scale)
    # =========================================================================
    y = np.array([0.0, 1.0, 2.0, 3.70, 4.70])
    labels = [
        "Unrelated label\n(499 random draws)",
        "Mini-Batch K-Means\n(60 shuffled pairs)",
        "Full K-Means\n(20 shuffled pairs)",
        "Archived faces*\n(cosine score)",
        "Archived faces\n(margin tautology)",
    ]

    for xv in [0.0, 0.25, 0.75, 1.0]:
        ax1.axvline(xv, color=stone_light, linewidth=0.55, zorder=0)
    ax1.axvline(0.50, color=stone_mid, linestyle=":", linewidth=0.85, zorder=0)

    # Clean section eyebrows with generous whitespace
    ax1.axhline(2.92, color=stone_mid, linewidth=0.6, linestyle="-", alpha=0.65, zorder=0)
    ax1.text(0.0, 5.20, "ARCHIVED FACE EMBEDDINGS", fontsize=6.0, fontweight="bold",
             color=stone_dark, ha="left", va="bottom")
    ax1.text(0.0, 2.79, "SYNTHETIC CONTROLS (NO BIOMETRICS)", fontsize=6.0, fontweight="bold",
             color=stone_dark, ha="left", va="top")

    # Place Chance (0.50) neatly right above the bottom row (zero overlap anywhere)
    ax1.text(0.50, 0.34, "Chance (0.50)", fontsize=6.1, color=stone_dark,
             ha="center", va="bottom", style="italic",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    # Row 4: Voronoi tautology (score only)
    ax1.plot([0.0, 1.0], [y[4], y[4]], color=stone_light, linewidth=0.95, zorder=1)
    ax1.scatter([1.0], [y[4]], s=34, color=ink, zorder=4)
    ax1.scatter([v_cal], [y[4]], s=26, facecolor="white", edgecolor=ink,
                linewidth=0.95, marker="D", zorder=5)
    ax1.text(1.038, y[4], "1.000", fontsize=7.0, fontweight="bold", color=ink, va="center", ha="left")
    ax1.text(0.46, y[4] + 0.14, "rule grades its own label (calibrated 0.979)",
             fontsize=6.1, color=stone_dark, style="italic", va="bottom", ha="center")

    # Connected dumbbell rows: (idx, overlap_med, q25, q75, auc_med, auc_range)
    dumbbell_rows = [
        (3, s_jac, s_q25, s_q75, p_auc, (p_min, p_max)),
        (2, km_c["jaccard_median"], km_c["jaccard_q25"], km_c["jaccard_q75"], km_c["auc_canonical_median"], None),
        (1, mbk_c["jaccard_median"], mbk_c["jaccard_q25"], mbk_c["jaccard_q75"], mbk_c["auc_canonical_median"], None),
    ]
    for idx, jv, q1, q3, av, arange in dumbbell_rows:
        # Unbroken connector rule visualizing the gap
        ax1.plot([jv, av], [y[idx], y[idx]], color=stone_mid, linewidth=1.15, zorder=2)
        # IQR whisker on overlap
        ax1.plot([q1, q3], [y[idx], y[idx]], color=crimson, linewidth=1.8, alpha=0.55, zorder=3)
        # Optional fold range on AUC
        if arange is not None:
            ax1.plot([arange[0], arange[1]], [y[idx], y[idx]], color=ink, linewidth=1.8, alpha=0.45, zorder=3)
        # Endpoints
        ax1.scatter([jv], [y[idx]], s=32, color=crimson, marker="s", zorder=5)
        ax1.scatter([av], [y[idx]], s=34, color=ink, marker="o", zorder=5)
        # Direct percentage label cleanly ABOVE the connector line (zero line strike-through)
        ax1.text(0.02, y[idx] + 0.14, f"{jv * 100:.1f}%",
                 fontsize=6.7, fontweight="bold", color=crimson, va="bottom", ha="left")
        # Direct score label cleanly to the right of the ink dot
        ax1.text(av + 0.038, y[idx], f"{av:.3f}",
                 fontsize=7.0, fontweight="bold", color=ink, va="center", ha="left")

    # Quiet explanatory note centered above the first gap
    ax1.text(0.51, y[3] + 0.15, "high internal score, near-zero overlap",
             fontsize=6.0, color=stone_dark, style="italic", ha="center", va="bottom")

    # Row 0: Unrelated label coin-flip control
    ax1.plot([n_lo, n_hi], [y[0], y[0]], color=stone_dark, linewidth=1.35, zorder=3)
    ax1.scatter([n_auc], [y[0]], s=34, facecolor="white", edgecolor=ink, linewidth=1.1, zorder=4)
    ax1.text(n_hi + 0.035, y[0], f"{n_auc:.3f} (coin flip)", fontsize=6.7, color=stone_dark, va="center", ha="left")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.0, linespacing=1.15)
    ax1.set_xlim(-0.04, 1.19)
    ax1.set_ylim(-0.58, 5.52)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"], fontsize=7.2)
    ax1.set_xlabel("Overlap share (left) vs. internal ranking score (right)", fontsize=7.4, labelpad=5, color=ink)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(stone_mid)
    ax1.tick_params(axis="y", length=0, pad=5)
    ax1.tick_params(axis="x", length=3, width=0.6)

    # Panel A editorial header + crisp top rule
    ax1.text(0.0, 1.072, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold",
             color=ink, va="bottom", ha="left")
    ax1.text(0.055, 1.075, "High internal scores mask near-zero agreement",
             transform=ax1.transAxes, fontsize=8.4, fontweight="bold", color=ink, va="bottom", ha="left")
    ax1.plot([0.0, 1.0], [1.050, 1.050], transform=ax1.transAxes, color=ink,
             linewidth=1.1, clip_on=False)

    # =========================================================================
    # PANEL B: Zoom on all 80 synthetic order-swap pairs (4 clustering setups)
    # =========================================================================
    mbk_df = all_pairs[all_pairs["config_id"] != "kmeans_n10_i300"]
    km_df = all_pairs[all_pairs["config_id"] == "kmeans_n10_i300"]

    # Subtle warm-stone chance band (unrelated label)
    ax2.axhspan(n_lo, n_hi, color=band_fill, zorder=0)
    ax2.axhline(n_auc, color=stone_dark, linestyle="--", linewidth=0.8, zorder=1)
    ax2.text(
        0.106, n_hi + 0.015,
        f"Unrelated label: {n_auc:.3f}\n(95% range: {n_lo:.2f}–{n_hi:.2f})",
        fontsize=6.1, color=stone_dark, ha="right", va="bottom", linespacing=1.18
    )

    # Subtle pre-declared thresholds (clean hairlines, zero loud fills)
    ax2.axhline(0.85, color=stone_mid, linestyle=":", linewidth=0.8, zorder=1)
    ax2.axvline(0.10, color=stone_mid, linestyle=":", linewidth=0.8, zorder=1)
    ax2.text(0.097, 0.834, "0.85 cutoff", fontsize=5.8, color=stone_dark,
             ha="right", va="top", style="italic")

    ax2.axvline(0.010, color=stone_dark, linestyle="-.", linewidth=0.65, alpha=0.6, zorder=1)
    ax2.text(0.013, 0.72, "Expected random\noverlap (~1%)", fontsize=6.1,
             color=stone_dark, ha="left", va="center", linespacing=1.18)

    # Plot Mini-Batch (hollow charcoal) and Full K-Means (solid crimson diamonds)
    ax2.scatter(
        mbk_df["jaccard"], np.minimum(mbk_df["auc_canonical"], mbk_df["auc_permuted"]),
        s=22, facecolor="white", edgecolor="#44403C", linewidth=0.75, alpha=0.82, zorder=2
    )
    ax2.scatter(
        km_df["jaccard"], np.minimum(km_df["auc_canonical"], km_df["auc_permuted"]),
        s=27, facecolor=crimson, edgecolor="white", linewidth=0.45, alpha=0.95,
        marker="D", zorder=4
    )

    # Clean direct callout positioned cleanly ABOVE the 0.85 dotted line
    ax2.annotate(
        "All 80 / 80 pairs\nScore > 0.98, overlap ≤ 5.2%\n(10/20 Full K-Means = 0%)",
        xy=(0.019, 0.984), xytext=(0.059, 0.903),
        fontsize=6.1, color=ink, ha="center", va="center", linespacing=1.2,
        arrowprops=dict(arrowstyle="-", color=stone_dark, linewidth=0.65, shrinkA=2, shrinkB=4),
        bbox=dict(facecolor="white", edgecolor=stone_light, linewidth=0.6, pad=2.3)
    )

    ax2.set_xlim(-0.004, 0.112)
    ax2.set_ylim(0.38, 1.04)
    ax2.set_xticks([0.0, 0.025, 0.05, 0.075, 0.10])
    ax2.set_xticklabels(["0%", "2.5%", "5%", "7.5%", "10%"], fontsize=7.2)
    ax2.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_yticklabels(["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=7.2)
    ax2.set_xlabel("Shared flagged records (Jaccard overlap)", fontsize=7.4, labelpad=5, color=ink)
    ax2.set_ylabel("Internal ranking score (lower of pair)", fontsize=7.4, labelpad=4, color=ink)
    ax2.grid(axis="y", color=stone_light, linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(stone_mid)
    ax2.tick_params(length=3, width=0.6)

    # Panel B editorial header + crisp top rule
    ax2.text(0.0, 1.072, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold",
             color=ink, va="bottom", ha="left")
    ax2.text(0.075, 1.075, "All 80 order-swap pairs (4 setups)",
             transform=ax2.transAxes, fontsize=8.4, fontweight="bold", color=ink, va="bottom", ha="left")
    ax2.plot([0.0, 1.0], [1.050, 1.050], transform=ax2.transAxes, color=ink,
             linewidth=1.1, clip_on=False)

    # Clean, understated horizontal footer key matching exact plotted strokes
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=crimson,
               markeredgecolor="none", markersize=5.2, label="Flagged-set overlap (median, IQR)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ink,
               markeredgecolor="none", markersize=5.4, label="Internal ranking score (AUC)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=ink, markeredgewidth=0.95, markersize=4.6, label="Calibrated score"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#44403C", markeredgewidth=0.85, markersize=4.9, label="Mini-Batch (60 pairs)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=crimson,
               markeredgecolor="none", markersize=5.0, label="Full K-Means (20 pairs)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, frameon=False,
        fontsize=6.3, bbox_to_anchor=(0.52, 0.012), handlelength=0.9,
        columnspacing=1.05, handletextpad=0.35
    )

    plt.subplots_adjust(left=0.20, right=0.985, top=0.84, bottom=0.215)
    fig.savefig(OUT_DIR / "fig1_weizenbaum2027.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig1_weizenbaum2027.pdf", facecolor="white")
    plt.close(fig)
    print("Saved polished editorial fig1_weizenbaum2027.{png,pdf}")


if __name__ == "__main__":
    main()
