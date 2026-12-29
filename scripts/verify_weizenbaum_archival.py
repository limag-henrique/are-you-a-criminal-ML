#!/usr/bin/env python3
"""Read-only archival verification of saved aggregate predictions and tables.

Does NOT fit any model on biometric embeddings and does NOT export row-level
identifiers or individual predictions. Emits only verified aggregate metrics.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_audit_v2.second_phase.src.io import atomic_write_json
from research_audit_v2.second_phase.src.privacy_scan import write_privacy_report


def verify_primary_oof() -> dict:
    base = ROOT / "artifacts" / "primary_oof_confirmatory"
    oof = pd.read_csv(base / "tables" / "oof_predictions.csv")
    cfm = pd.read_csv(base / "tables" / "cross_fitted_metrics.csv")
    boot_saved = json.loads((base / "bootstrap_metrics.json").read_text(encoding="utf-8"))

    # Per-fold checks
    fold_checks = []
    max_diff = 0.0
    for _, row in cfm.iterrows():
        f = int(row["fold"])
        sub = oof[oof["fold"] == f]
        y = sub["y_true"].to_numpy(dtype=int)
        p = sub["prob_calibrated"].to_numpy(dtype=float)
        r = sub["score_raw"].to_numpy(dtype=float)
        thr = float(row["threshold"])
        pred = (p >= thr).astype(int)
        m = {
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
        }
        diffs = {k: abs(m[k] - float(row[k])) for k in m}
        max_diff = max(max_diff, max(diffs.values()))
        fold_checks.append({
            "fold": f,
            "n": int(len(sub)),
            "n_groups": int(sub["group_id"].nunique()),
            "pos": int(y.sum()),
            "prevalence": round(float(y.mean()), 6),
            "roc_auc": round(m["roc_auc"], 6),
            "pr_auc": round(m["pr_auc"], 6),
            "brier": round(m["brier"], 6),
            "balanced_accuracy": round(m["balanced_accuracy"], 6),
            "max_abs_diff_vs_saved": float(f"{max(diffs.values()):.3e}"),
        })

    # Verify zero group overlap across folds
    seen_groups: dict[str, int] = {}
    overlap_groups = 0
    for f, grp in oof.groupby("fold"):
        for g in grp["group_id"].unique():
            if g in seen_groups:
                overlap_groups += 1
            seen_groups[g] = int(f)

    # Regenerate conditional within-fold group bootstrap (2000 draws)
    rng = np.random.default_rng(20260727)
    fold_groups = []
    for f in sorted(oof["fold"].unique()):
        sub = oof[oof["fold"] == f]
        groups = [idx.to_numpy() for _, idx in sub.groupby("group_id").groups.items()]
        y = sub["y_true"].to_numpy(dtype=int)
        p = sub["prob_calibrated"].to_numpy(dtype=float)
        fold_groups.append((sub.index.to_numpy(), groups, y, p))

    # Build fast position-indexed groups per fold
    fast_folds = []
    for f in sorted(oof["fold"].unique()):
        sub = oof[oof["fold"] == f].reset_index(drop=True)
        g_idx = [np.asarray(v, dtype=int) for v in sub.groupby("group_id").indices.values()]
        fast_folds.append((g_idx, sub["y_true"].to_numpy(dtype=int), sub["prob_calibrated"].to_numpy(dtype=float)))

    n_boot = 2000
    b_auc = np.empty(n_boot)
    b_pr = np.empty(n_boot)
    b_brier = np.empty(n_boot)
    for b in range(n_boot):
        fa, fp, fb = [], [], []
        for g_idx, y, p in fast_folds:
            pick = rng.integers(0, len(g_idx), size=len(g_idx))
            rows = np.concatenate([g_idx[i] for i in pick])
            yb, pb = y[rows], p[rows]
            fa.append(roc_auc_score(yb, pb))
            fp.append(average_precision_score(yb, pb))
            fb.append(brier_score_loss(yb, pb))
        b_auc[b] = np.mean(fa)
        b_pr[b] = np.mean(fp)
        b_brier[b] = np.mean(fb)

    return {
        "source_oof_sha256": hashlib.sha256((base / "tables" / "oof_predictions.csv").read_bytes()).hexdigest(),
        "n_records": int(len(oof)),
        "n_groups": int(oof["group_id"].nunique()),
        "n_positives": int(oof["y_true"].sum()),
        "pooled_prevalence": round(float(oof["y_true"].mean()), 6),
        "cross_fold_group_overlap": overlap_groups,
        "max_abs_diff_vs_saved_fold_metrics": float(f"{max_diff:.3e}"),
        "fold_checks": fold_checks,
        "mean_fold_metrics": {
            "roc_auc": round(float(np.mean([c["roc_auc"] for c in fold_checks])), 6),
            "roc_auc_min": round(float(min(c["roc_auc"] for c in fold_checks)), 6),
            "roc_auc_max": round(float(max(c["roc_auc"] for c in fold_checks)), 6),
            "pr_auc": round(float(np.mean([c["pr_auc"] for c in fold_checks])), 6),
            "brier": round(float(np.mean([c["brier"] for c in fold_checks])), 6),
            "balanced_accuracy": round(float(np.mean([c["balanced_accuracy"] for c in fold_checks])), 6),
        },
        "saved_bootstrap_ci": boot_saved,
        "regenerated_conditional_group_bootstrap_2000": {
            "seed": 20260727,
            "scope": "conditional on saved fitted fold states; reflects hold-out group sampling only, not refit/seed variability",
            "auc_ci95": [round(float(np.quantile(b_auc, 0.025)), 6), round(float(np.quantile(b_auc, 0.975)), 6)],
            "pr_auc_ci95": [round(float(np.quantile(b_pr, 0.025)), 6), round(float(np.quantile(b_pr, 0.975)), 6)],
            "brier_ci95": [round(float(np.quantile(b_brier, 0.025)), 6), round(float(np.quantile(b_brier, 0.975)), 6)],
        },
    }


def verify_voronoi_tautology(run_name: str) -> dict:
    p = ROOT / "artifacts" / run_name / "oof_predictions.csv"
    df = pd.read_csv(p)
    y = df["y_true"].to_numpy(dtype=int)
    raw = df["score_raw"].to_numpy(dtype=float)
    prob = df["prob_calibrated"].to_numpy(dtype=float)
    exact_sign_match = float(np.mean((raw > 0) == (y == 1)))
    fold_raw_aucs = [
        float(roc_auc_score(g["y_true"], g["score_raw"])) for _, g in df.groupby("fold")
    ]
    return {
        "run_name": run_name,
        "n_records": int(len(df)),
        "n_positives": int(y.sum()),
        "prevalence": round(float(y.mean()), 6),
        "raw_gt_0_matches_y_true_fraction": exact_sign_match,
        "per_fold_raw_auc_min": round(min(fold_raw_aucs), 6),
        "per_fold_raw_auc_max": round(max(fold_raw_aucs), 6),
        "pooled_raw_auc": round(float(roc_auc_score(y, raw)), 6),
        "pooled_calibrated_auc": round(float(roc_auc_score(y, prob)), 6),
        "pooled_calibrated_pr_auc": round(float(average_precision_score(y, prob)), 6),
        "prob_max": round(float(prob.max()), 6),
        "count_prob_ge_05": int((prob >= 0.5).sum()),
        "balanced_accuracy_at_05": round(float(balanced_accuracy_score(y, (prob >= 0.5).astype(int))), 6),
    }


def verify_stability_pairwise() -> dict:
    p = ROOT / "research_audit_v2" / "outputs" / "final" / "tables" / "stability_pairwise.csv"
    runs_p = ROOT / "research_audit_v2" / "outputs" / "final" / "tables" / "stability_runs.csv"
    pw = pd.read_csv(p)
    runs = pd.read_csv(runs_p)
    # Count distinct unordered off-diagonal comparisons
    id_a = pw["run_a"].astype(str)
    id_b = pw["run_b"].astype(str)
    is_diag = id_a == id_b
    off = pw[~is_diag].copy()
    unordered = set(zip(np.minimum(off["run_a"].astype(str), off["run_b"].astype(str)),
                        np.maximum(off["run_a"].astype(str), off["run_b"].astype(str))))
    # Verify k=64 stochastic seed pairs
    stoch = pw[(pw["comparison_group"] == "stochastic_k_64") & (pw["run_a"] != pw["run_b"])]
    stoch_unordered = stoch.copy()
    stoch_unordered["p1"] = np.minimum(stoch_unordered["run_a"].astype(str), stoch_unordered["run_b"].astype(str))
    stoch_unordered["p2"] = np.maximum(stoch_unordered["run_a"].astype(str), stoch_unordered["run_b"].astype(str))
    stoch_dedup = stoch_unordered.drop_duplicates(subset=["p1", "p2"])
    # Also verify k=64 Jaccard thresholds
    return {
        "n_runs": int(len(runs)),
        "total_matrix_rows": int(len(pw)),
        "diagonal_rows": int(is_diag.sum()),
        "distinct_unordered_offdiag_pairs": int(len(unordered)),
        "k64_stochastic_distinct_pairs": int(len(stoch_dedup)),
        "k64_ari_median": round(float(stoch_dedup["ari"].median()), 6),
        "k64_ari_q25": round(float(stoch_dedup["ari"].quantile(0.25)), 6),
        "k64_ari_q75": round(float(stoch_dedup["ari"].quantile(0.75)), 6),
        "k64_jaccard_median": round(float(stoch_dedup["target_jaccard"].median()), 6),
        "k64_jaccard_q25": round(float(stoch_dedup["target_jaccard"].quantile(0.25)), 6),
        "k64_jaccard_q75": round(float(stoch_dedup["target_jaccard"].quantile(0.75)), 6),
        "k64_jaccard_pct_le_005": round(float((stoch_dedup["target_jaccard"] <= 0.05).mean()), 6),
        "k64_jaccard_pct_le_010": round(float((stoch_dedup["target_jaccard"] <= 0.10).mean()), 6),
        "k64_jaccard_pct_le_020": round(float((stoch_dedup["target_jaccard"] <= 0.20).mean()), 6),
        "k64_jaccard_pct_zero": round(float((stoch_dedup["target_jaccard"] == 0.0).mean()), 6),
    }


def main() -> None:
    out_dir = ROOT / "artifacts" / "weizenbaum_2027_archival_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "primary_oof": verify_primary_oof(),
        "voronoi_tautology_checks": [
            verify_voronoi_tautology("cv_oof_confirmatory"),
            verify_voronoi_tautology("cv_oof_grouped_confirmatory"),
        ],
        "stability_pairwise": verify_stability_pairwise(),
    }
    atomic_write_json(out_dir / "archival_verification.json", result)
    write_privacy_report(out_dir, out_dir / "privacy_report.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
