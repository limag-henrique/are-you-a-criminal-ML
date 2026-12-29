#!/usr/bin/env python3
"""Generate publication-quality two-panel Figure 1 for Weizenbaum 2027.

Uses ONLY aggregate verified statistics and zero-biometric generated-vector
results. Zero photographs, zero individual records, zero relinking risk.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "artifacts" / "weizenbaum_2027_generated_audit"
ARCH_PATH = ROOT / "artifacts" / "weizenbaum_2027_archival_check" / "archival_verification.json"
OUT_PATH = ROOT / "docs" / "manuscript" / "fig1_weizenbaum2027.png"


def main() -> None:
    sci = json.loads((GEN_DIR / "scientific_results.json").read_text(encoding="utf-8"))
    arch = json.loads(ARCH_PATH.read_text(encoding="utf-8"))
    pairs = pd.DataFrame(sci["pairs"])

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

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.35, 3.0), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.46}
    )

    # Colors: sober editorial palette (slate, deep teal, muted coral)
    teal = "#0E6B78"
    coral = "#B84736"
    slate = "#3B4A59"
    muted = "#7B8A99"
    shade = "#FCECE9"

    # --- Panel A: Same-record paired repeats (generated vectors) ---
    ax1.add_patch(Rectangle((0.0, 0.85), 0.10, 0.15, facecolor=shade, edgecolor="none", alpha=0.90, zorder=0))
    min_auc = np.minimum(pairs["auc_canonical"], pairs["auc_permuted"])
    ax1.scatter(
        pairs["jaccard"], min_auc,
        s=30, color=coral, edgecolor="white", linewidth=0.5, alpha=0.92, zorder=3
    )
    hg_med = float(sci["primary_summary"]["hg_exact_expected_jaccard_median"])
    ax1.axvline(hg_med, color=slate, linestyle="--", linewidth=0.9, zorder=2)
    ax1.text(
        hg_med + 0.003, 0.725, f"Chance\noverlap\n({hg_med:.3f})",
        fontsize=6.6, color=slate, va="center", ha="left", linespacing=1.15
    )
    ax1.axhline(0.85, color=muted, linestyle=":", linewidth=0.8, zorder=1)
    ax1.axvline(0.10, color=muted, linestyle=":", linewidth=0.8, zorder=1)

    ax1.text(
        0.056, 0.910, "20/20 pairs:\nAUC ≥ 0.85, |ΔAUC| ≤ 0.02\nJaccard ≤ 0.10",
        fontsize=6.2, color=coral, fontweight="bold", ha="center", va="center",
        linespacing=1.22
    )
    # Show repeat-0 null band on bottom
    null_info = sci["group_level_null_repeat0"]
    ax1.axhspan(null_info["q025_auc"], null_info["q975_auc"], color="#DCE5EC", alpha=0.65, zorder=0)
    ax1.axhline(null_info["mean_auc"], color=teal, linestyle="-.", linewidth=0.9, zorder=2)
    ax1.text(
        0.132, null_info["q975_auc"] + 0.012,
        f"Unrelated group label\n(mean {null_info['mean_auc']:.3f}; 95% 0.430–0.577)",
        fontsize=6.0, color=teal, ha="right", va="bottom", linespacing=1.15
    )

    ax1.set_xlim(-0.005, 0.136)
    ax1.set_ylim(0.38, 1.03)
    ax1.set_xlabel("Held-out set overlap (Jaccard)")
    ax1.set_ylabel("Lower of paired ROC-AUCs")
    ax1.set_title("A. Generated vectors (same records)", loc="left", fontweight="bold", pad=7)
    ax1.grid(axis="both", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Ranking vs. overlap across evidence arms ---
    p_auc = arch["primary_oof"]["mean_fold_metrics"]["roc_auc"]
    p_min = arch["primary_oof"]["mean_fold_metrics"]["roc_auc_min"]
    p_max = arch["primary_oof"]["mean_fold_metrics"]["roc_auc_max"]
    s_jac = arch["stability_pairwise"]["k64_jaccard_median"]
    s_q25 = arch["stability_pairwise"]["k64_jaccard_q25"]
    s_q75 = arch["stability_pairwise"]["k64_jaccard_q75"]
    v_cal = arch["voronoi_tautology_checks"][1]["pooled_calibrated_auc"]
    g_auc = float(sci["primary_summary"]["auc_canonical_median"])
    g_jac = float(sci["primary_summary"]["jaccard_median"])
    g_q25 = float(sci["primary_summary"]["jaccard_q25"])
    g_q75 = float(sci["primary_summary"]["jaccard_q75"])
    n_auc = float(null_info["mean_auc"])

    labels = [
        "Unrelated group label\n(499 draws, repeat 0)",
        "Generated vectors\n(20 order-swap pairs)",
        "Wanted-list corpus*\n(cosine / separate seeds)",
        "Wanted-list corpus\n(Voronoi margin score)",
    ]
    y = np.arange(len(labels))
    h = 0.34

    aucs = [n_auc, g_auc, p_auc, 1.0]

    ax2.barh(y + h / 2, aucs, height=h, color=teal, alpha=0.92, label="ROC-AUC (ranking)")
    # Overlay pooled calibrated marker for Voronoi row
    ax2.plot([v_cal], [y[3] + h / 2], marker="D", markersize=4.2, color="white",
             markeredgecolor=slate, markeredgewidth=0.9, zorder=5)
    # Draw valid Jaccard bars (tiny values visible with minimum edge marker)
    for yi, jv, q1, q3 in [(1, g_jac, g_q25, g_q75), (2, s_jac, s_q25, s_q75)]:
        ax2.barh(yi - h / 2, max(jv, 0.010), height=h, color=coral, alpha=0.92,
                 label="Median Jaccard (overlap)" if yi == 1 else None)
        ax2.plot([q1, q3], [yi - h / 2, yi - h / 2], color=slate, linewidth=1.0, zorder=4)

    # Direct labels (zero overlap)
    ax2.text(n_auc + 0.02, y[0] + h / 2, f"{n_auc:.3f}", va="center", fontsize=6.6, color=teal, fontweight="bold")
    ax2.text(g_auc + 0.015, y[1] + h / 2, f"{g_auc:.3f}", va="center", fontsize=6.6, color=teal, fontweight="bold")
    ax2.text(p_max + 0.015, y[2] + h / 2, f"{p_auc:.3f}", va="center", fontsize=6.6, color=teal, fontweight="bold")
    ax2.text(1.018, y[3] + h / 2, "1.000", va="center", fontsize=6.6, color=teal, fontweight="bold")

    ax2.text(g_q75 + 0.022, y[1] - h / 2, f"{g_jac:.3f} (IQR 0–{g_q75:.3f})", va="center", fontsize=6.3, color=coral)
    ax2.text(s_q75 + 0.022, y[2] - h / 2, f"{s_jac:.3f} (IQR 0–{s_q75:.3f})", va="center", fontsize=6.3, color=coral)
    ax2.text(0.02, y[3] - h / 2, "Rule tautology (score > 0 ≡ label)", va="center", fontsize=6.1, color=slate, style="italic")
    ax2.text(0.02, y[0] - h / 2, "Chance baseline (no overlap test)", va="center", fontsize=6.1, color=muted, style="italic")

    # Fold range whisker on wanted-list cosine AUC
    ax2.plot([p_min, p_max], [y[2] + h / 2, y[2] + h / 2], color="#063B42", linewidth=1.2, zorder=5)

    ax2.axvline(0.5, color=muted, linestyle=":", linewidth=0.8, zorder=0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=6.9)
    ax2.set_xlim(0.0, 1.18)
    ax2.set_ylim(-0.52, 3.55)
    ax2.set_xlabel("Score / overlap (0 to 1)")
    ax2.set_title("B. Ranking vs. selection stability", loc="left", fontweight="bold", pad=7)
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Single clean horizontal legend below both panels
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=teal, alpha=0.92, label="ROC-AUC (ranking; whisker = fold range)"),
        Rectangle((0, 0), 1, 1, facecolor=coral, alpha=0.92, label="Median Jaccard overlap (whisker = IQR)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=slate, markeredgewidth=0.9, markersize=4.5,
               label="Pooled calibrated AUC (0.979)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False,
        fontsize=6.4, bbox_to_anchor=(0.51, 0.015), handlelength=1.2, columnspacing=1.2
    )

    plt.subplots_adjust(left=0.09, right=0.985, top=0.87, bottom=0.25)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white")
    out_pdf = OUT_PATH.with_suffix(".pdf")
    fig.savefig(out_pdf, facecolor="white")
    # Also publish crisp copies to the unified Artigos folders if they exist
    for extra_dir in [
        Path(r"D:\Artigos\Weizenbaum2027_Artigo_LaTeX\figures"),
        Path(r"D:\Artigos\Weizenbaum2027_Pesquisa_Cientifica\results\figures"),
    ]:
        if extra_dir.exists():
            fig.savefig(extra_dir / "fig1_weizenbaum2027.png", dpi=300, facecolor="white")
            fig.savefig(extra_dir / "fig1_weizenbaum2027.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size} bytes) and {out_pdf} ({out_pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
