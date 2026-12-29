#!/usr/bin/env python3
"""Synthetic-only sensitivity analysis across clustering configurations.

Tests whether simultaneous high internal ROC-AUC and low positive-set overlap
(Jaccard) under training-row order permutation persists beyond the locked
MiniBatchKMeans(n_init=1, max_iter=8) baseline — covering:
  1. mbk_n1_i8      : MiniBatchKMeans(n_init=1, max_iter=8, batch_size=1024)
  2. mbk_n3_i100    : MiniBatchKMeans(n_init=3, max_iter=100, batch_size=1024)
  3. mbk_n10_i100   : MiniBatchKMeans(n_init=10, max_iter=100, batch_size=1024)
  4. kmeans_n10_i300: Full KMeans(n_init=10, max_iter=300, algorithm='lloyd')

Uses ZERO human or biometric data (6,000 generated 64-D vectors, seed 192701,
3,000 groups x 2 noisy copies with sd=0.01). Single-threaded, low RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_audit_v2.second_phase.src.io import atomic_write_json
from research_audit_v2.second_phase.src.privacy_scan import write_privacy_report

# Pre-declared thresholds fixed prior to running this sensitivity analysis
AUC_FLOOR = 0.85
DIFF_CEIL = 0.02
JAC_CEIL = 0.10
N_REPEATS = 20
K = 64

CONFIGS: list[dict[str, Any]] = [
    {"id": "mbk_n1_i8", "label": "MiniBatchKMeans (n_init=1, max_iter=8)", "kind": "mbk", "n_init": 1, "max_iter": 8, "batch_size": 1024},
    {"id": "mbk_n3_i100", "label": "MiniBatchKMeans (n_init=3, max_iter=100)", "kind": "mbk", "n_init": 3, "max_iter": 100, "batch_size": 1024},
    {"id": "mbk_n10_i100", "label": "MiniBatchKMeans (n_init=10, max_iter=100)", "kind": "mbk", "n_init": 10, "max_iter": 100, "batch_size": 1024},
    {"id": "kmeans_n10_i300", "label": "Full KMeans (n_init=10, max_iter=300)", "kind": "kmeans", "n_init": 10, "max_iter": 300},
]


def _l2_normalize_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (x / norms).astype(np.float32, copy=False)


def _generate_dataset(seed: int = 192701, n_groups: int = 3000, dim: int = 64, noise_sd: float = 0.01):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal(size=(n_groups, dim))
    noise = rng.normal(loc=0.0, scale=noise_sd, size=(n_groups, 2, dim))
    vectors = (centres[:, None, :] + noise).reshape(n_groups * 2, dim)
    return (
        np.arange(n_groups * 2, dtype=np.int32),
        np.repeat(np.arange(n_groups, dtype=np.int32), 2),
        _l2_normalize_f32(vectors),
    )


def _fit_fold(x_train: np.ndarray, x_test: np.ndarray, cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    if cfg["kind"] == "mbk":
        model = MiniBatchKMeans(
            n_clusters=K,
            random_state=seed,
            batch_size=int(cfg["batch_size"]),
            max_iter=int(cfg["max_iter"]),
            n_init=int(cfg["n_init"]),
            reassignment_ratio=0.01,
        ).fit(x_train)
    else:
        model = KMeans(
            n_clusters=K,
            random_state=seed,
            max_iter=int(cfg["max_iter"]),
            n_init=int(cfg["n_init"]),
            algorithm="lloyd",
        ).fit(x_train)
    tr_labels = model.labels_
    target = int(np.argmax(np.bincount(tr_labels)))
    y_tr = (tr_labels == target).astype(np.int8)
    centroid = _l2_normalize_f32(x_train[y_tr == 1].mean(axis=0, keepdims=True))[0]
    y_te = (model.predict(x_test) == target).astype(np.int8)
    raw_te = (x_test @ centroid).astype(np.float64)
    two_cls = len(np.unique(y_te)) == 2
    return {
        "y_test": y_te,
        "roc_auc": float(roc_auc_score(y_te, raw_te)) if two_cls else float("nan"),
        "pr_auc": float(average_precision_score(y_te, raw_te)) if two_cls else float("nan"),
        "prevalence": float(y_te.mean()),
        "two_classes": two_cls,
    }


def _jaccard_and_hg(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int, int, float]:
    n = len(a)
    sa, sb = int(a.sum()), int(b.sum())
    both = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    jac = 1.0 if union == 0 else float(both / union)
    # Exact hypergeometric E[X / (sa + sb - X)] for independent uniform random sets of sizes sa, sb
    dist = hypergeom(n, sa, sb)
    lo, hi = max(0, sa + sb - n), min(sa, sb)
    ks = np.arange(lo, hi + 1)
    pmf = dist.pmf(ks)
    unions = sa + sb - ks
    vals = np.where(unions == 0, 1.0, ks / np.where(unions == 0, 1, unions))
    exp_j = float(np.sum(pmf * vals))
    return jac, sa, sb, both, exp_j


def _run_config(cfg: dict[str, Any], record_ids: np.ndarray, vectors: np.ndarray, splits: list, n_repeats: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = []
    for rep in range(n_repeats):
        c_aucs, p_aucs, c_aps, p_aps = [], [], [], []
        c_map, p_map = {}, {}
        eligible = True
        for f, (tr, te) in enumerate(splits):
            c_seed = 192800 + 5 * rep + f
            p_seed = 193000 + 5 * rep + f
            perm_tr = np.random.default_rng(p_seed).permutation(tr)
            rc = _fit_fold(vectors[tr], vectors[te], cfg, c_seed)
            rp = _fit_fold(vectors[perm_tr], vectors[te], cfg, c_seed)
            if not (rc["two_classes"] and rp["two_classes"]):
                eligible = False
            c_aucs.append(rc["roc_auc"])
            p_aucs.append(rp["roc_auc"])
            c_aps.append(rc["pr_auc"])
            p_aps.append(rp["pr_auc"])
            for rid, yc, yp in zip(record_ids[te].tolist(), rc["y_test"].tolist(), rp["y_test"].tolist()):
                c_map[rid] = yc
                p_map[rid] = yp
        oids = sorted(c_map.keys())
        sel_c = np.array([c_map[i] for i in oids], dtype=bool)
        sel_p = np.array([p_map[i] for i in oids], dtype=bool)
        jac, sa, sb, both, exp_j = _jaccard_and_hg(sel_c, sel_p)
        mc = float(np.mean(c_aucs)) if eligible else float("nan")
        mp = float(np.mean(p_aucs)) if eligible else float("nan")
        ad = float(abs(mp - mc)) if eligible else float("nan")
        passed = bool(eligible and mc >= AUC_FLOOR and mp >= AUC_FLOOR and ad <= DIFF_CEIL and jac <= JAC_CEIL)
        rows.append({
            "config_id": cfg["id"],
            "repeat": rep,
            "eligible": eligible,
            "auc_canonical": round(mc, 6),
            "auc_permuted": round(mp, 6),
            "auc_diff_abs": round(ad, 6),
            "ap_canonical": round(float(np.mean(c_aps)), 6),
            "ap_permuted": round(float(np.mean(p_aps)), 6),
            "size_canonical": sa,
            "size_permuted": sb,
            "both_selected": both,
            "jaccard": round(jac, 6),
            "hg_expected_jaccard": round(exp_j, 6),
            "pass_criterion": passed,
        })
    df = pd.DataFrame(rows)
    el = df[df["eligible"]]
    return {
        "config_id": cfg["id"],
        "label": cfg["label"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "registered_pairs": n_repeats,
        "eligible_pairs": int(len(el)),
        "pass_count": int(el["pass_criterion"].sum()),
        "auc_canonical_median": round(float(el["auc_canonical"].median()), 6),
        "auc_permuted_median": round(float(el["auc_permuted"].median()), 6),
        "auc_min_any": round(float(min(el["auc_canonical"].min(), el["auc_permuted"].min())), 6),
        "auc_max_any": round(float(max(el["auc_canonical"].max(), el["auc_permuted"].max())), 6),
        "auc_diff_abs_median": round(float(el["auc_diff_abs"].median()), 6),
        "auc_diff_abs_max": round(float(el["auc_diff_abs"].max()), 6),
        "jaccard_median": round(float(el["jaccard"].median()), 6),
        "jaccard_q25": round(float(el["jaccard"].quantile(0.25)), 6),
        "jaccard_q75": round(float(el["jaccard"].quantile(0.75)), 6),
        "jaccard_min": round(float(el["jaccard"].min()), 6),
        "jaccard_max": round(float(el["jaccard"].max()), 6),
        "hg_expected_jaccard_median": round(float(el["hg_expected_jaccard"].median()), 6),
        "zero_overlap_count": int((el["jaccard"] == 0.0).sum()),
        "pairs": rows,
    }


def main() -> None:
    out_dir = ROOT / "artifacts" / "weizenbaum_2027_synthetic_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    record_ids, group_ids, vectors = _generate_dataset()
    splits = list(GroupKFold(n_splits=5).split(vectors, groups=group_ids))
    summaries = []
    all_rows = []
    for cfg in CONFIGS:
        print(f">>> Running {cfg['label']} ({N_REPEATS} pairs x 5 folds) ...", flush=True)
        res = _run_config(cfg, record_ids, vectors, splits, N_REPEATS)
        all_rows.extend(res.pop("pairs"))
        summaries.append(res)
        print(
            f"    done in {res['wall_seconds']}s | pass={res['pass_count']}/{res['eligible_pairs']} "
            f"| AUC med={res['auc_canonical_median']:.3f} | Jac med={res['jaccard_median']:.3f} "
            f"(IQR {res['jaccard_q25']:.3f}-{res['jaccard_q75']:.3f}, max {res['jaccard_max']:.3f})",
            flush=True,
        )

    payload = {
        "protocol_note": "Pre-declared diagnostic thresholds (AUC>=0.85, |dAUC|<=0.02, Jaccard<=0.10) applied uniformly across 4 clustering configurations on the identical 6,000 generated 64-D vectors (zero human/biometric data). Hypergeometric chance reference matches selection sizes on the 6,000-row universe while ignoring group pairing and fold-specific prevalence; no formal equivalence test is claimed.",
        "dataset_seed": 192701,
        "n_groups": 3000,
        "n_records": 6000,
        "k": K,
        "thresholds": {"auc_floor": AUC_FLOOR, "diff_ceiling": DIFF_CEIL, "jaccard_ceiling": JAC_CEIL},
        "configs": summaries,
    }
    atomic_write_json(out_dir / "synthetic_sensitivity_results.json", payload)
    pd.DataFrame(all_rows).to_csv(out_dir / "all_config_pairs.csv", index=False)
    write_privacy_report(out_dir, out_dir / "privacy_report.json")


if __name__ == "__main__":
    main()
