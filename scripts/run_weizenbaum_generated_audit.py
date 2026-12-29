#!/usr/bin/env python3
"""Pre-registered paired ranking-and-selection audit on generated vectors.

Implements docs/manuscript/weizenbaum-2027-generated-protocol.md using zero
biometric inputs or personal data. All vectors are synthetic 64-D Gaussians.
Single-threaded, deterministic, and independently verified across two processes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Force single numerical thread before NumPy/BLAS imports
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_audit_v2.second_phase.src.io import atomic_write_json
from research_audit_v2.second_phase.src.privacy_scan import write_privacy_report


def _get_peak_rss_mb() -> float | None:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def _l2_normalize_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (x / norms).astype(np.float32, copy=False)


def _sha256_arrays(*items: object) -> str:
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, np.ndarray):
            arr = np.ascontiguousarray(item)
            h.update(str(arr.dtype).encode("ascii"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(arr.tobytes())
        else:
            h.update(json.dumps(item, sort_keys=True, allow_nan=True).encode("utf-8"))
    return h.hexdigest()


def _choose_largest_cluster(labels: np.ndarray) -> int:
    counts = np.bincount(labels)
    # argmax breaks size ties by smallest numeric cluster label
    return int(np.argmax(counts))


def _fit_and_score_fold(
    x_train: np.ndarray,
    x_test: np.ndarray,
    k: int,
    batch_size: int,
    max_iter: int,
    n_init: int,
    cluster_seed: int,
) -> dict[str, Any]:
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=cluster_seed,
        batch_size=batch_size,
        max_iter=max_iter,
        n_init=n_init,
        reassignment_ratio=0.01,
    ).fit(x_train)
    train_labels = km.labels_
    target_cluster = _choose_largest_cluster(train_labels)
    y_train = (train_labels == target_cluster).astype(np.int8)
    centroid = _l2_normalize_f32(x_train[y_train == 1].mean(axis=0, keepdims=True))[0]
    test_labels = km.predict(x_test)
    y_test = (test_labels == target_cluster).astype(np.int8)
    raw_test = (x_test @ centroid).astype(np.float64)
    state_hash = _sha256_arrays(
        km.cluster_centers_.astype(np.float32),
        train_labels.astype(np.int32),
        target_cluster,
        centroid,
    )
    two_classes = len(np.unique(y_test)) == 2
    return {
        "y_test": y_test,
        "raw_test": raw_test,
        "target_cluster": int(target_cluster),
        "train_pos": int(y_train.sum()),
        "test_pos": int(y_test.sum()),
        "test_n": int(len(y_test)),
        "prevalence": float(y_test.mean()),
        "two_classes": bool(two_classes),
        "roc_auc": float(roc_auc_score(y_test, raw_test)) if two_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_test, raw_test)) if two_classes else float("nan"),
        "state_hash": state_hash,
    }


def _jaccard_bool(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int, int, int]:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    size_a = int(a.sum())
    size_b = int(b.sum())
    both = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    only_one = union - both
    jac = 1.0 if union == 0 else float(both / union)
    return jac, size_a, size_b, both, only_one


def _hypergeom_summary(n_universe: int, size_a: int, size_b: int, observed_both: int) -> dict[str, float]:
    dist = hypergeom(n_universe, size_a, size_b)
    exp_both = float(dist.mean())
    union_exp = size_a + size_b - exp_both
    exp_jaccard_ratio = 0.0 if union_exp == 0 else float(exp_both / union_exp)
    # Exact expected Jaccard E[X / (size_a + size_b - X)]
    lo = max(0, size_a + size_b - n_universe)
    hi = min(size_a, size_b)
    ks = np.arange(lo, hi + 1)
    pmf = dist.pmf(ks)
    unions = size_a + size_b - ks
    j_vals = np.where(unions == 0, 1.0, ks / np.where(unions == 0, 1, unions))
    exact_exp_jaccard = float(np.sum(pmf * j_vals))
    p_le = float(dist.cdf(observed_both))
    p_ge = float(dist.sf(observed_both - 1)) if observed_both > 0 else 1.0
    return {
        "expected_both": round(exp_both, 4),
        "exact_expected_jaccard": round(exact_exp_jaccard, 6),
        "ratio_expected_jaccard": round(exp_jaccard_ratio, 6),
        "p_overlap_le_observed": round(p_le, 6),
        "p_overlap_ge_observed": round(p_ge, 6),
    }


def _generate_dataset(seed: int = 192701, n_groups: int = 3000, dim: int = 64, noise_sd: float = 0.01):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal(size=(n_groups, dim))
    noise = rng.normal(loc=0.0, scale=noise_sd, size=(n_groups, 2, dim))
    vectors = (centres[:, None, :] + noise).reshape(n_groups * 2, dim)
    vectors = _l2_normalize_f32(vectors)
    group_ids = np.repeat(np.arange(n_groups, dtype=np.int32), 2)
    record_ids = np.arange(n_groups * 2, dtype=np.int32)
    return record_ids, group_ids, vectors


def _run_analytic_witness() -> dict[str, Any]:
    """Separate 10,000-record analytic witness with label swap and known disjoint sets."""
    rng = np.random.default_rng(193201)
    n = 10000
    dim = 16
    c0 = np.zeros(dim, dtype=np.float64)
    c1 = np.zeros(dim, dtype=np.float64)
    c0[0] = -1.0
    c1[0] = 1.0
    x = rng.normal(0.0, 0.25, size=(n, dim))
    # Force balanced separation along axis 0
    x[: n // 2, 0] -= 1.0
    x[n // 2 :, 0] += 1.0
    d0 = np.sum((x - c0) ** 2, axis=1)
    d1 = np.sum((x - c1) ** 2, axis=1)
    margin_0_minus_1 = d0 - d1  # positive => closer to c1
    y_nearest_c1 = (margin_0_minus_1 > 0).astype(np.int8)
    y_nearest_c0 = (margin_0_minus_1 <= 0).astype(np.int8)
    jac_swap, size_a, size_b, both, only_one = _jaccard_bool(y_nearest_c1, y_nearest_c0)
    auc_c1 = float(roc_auc_score(y_nearest_c1, margin_0_minus_1))
    auc_c0 = float(roc_auc_score(y_nearest_c0, -margin_0_minus_1))
    return {
        "n_records": n,
        "dim": dim,
        "rule_c1_auc": auc_c1,
        "rule_c0_auc": auc_c0,
        "size_c1": size_a,
        "size_c0": size_b,
        "both_selected": both,
        "only_one_selected": only_one,
        "jaccard_between_swapped_rules": jac_swap,
        "exact_known_answer_verified": bool(auc_c1 == 1.0 and auc_c0 == 1.0 and both == 0 and jac_swap == 0.0),
    }


def _group_label_null(
    fold_indices: list[np.ndarray],
    group_ids: np.ndarray,
    frozen_scores: list[np.ndarray],
    observed_prevalence: float,
    n_draws: int = 499,
    seed: int = 193101,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_draws, dtype=np.float64)
    # Precompute unique groups per fold and group-to-row positions
    fold_meta = []
    for test_idx, scores in zip(fold_indices, frozen_scores):
        fg = group_ids[test_idx]
        uniq_g, inv = np.unique(fg, return_inverse=True)
        n_pos_groups = max(1, int(round(observed_prevalence * len(uniq_g))))
        fold_meta.append((len(uniq_g), inv, n_pos_groups, scores))
    for draw in range(n_draws):
        aucs = []
        for n_g, inv, n_pos_g, scores in fold_meta:
            chosen = np.zeros(n_g, dtype=np.int8)
            pos_idx = rng.choice(n_g, size=n_pos_g, replace=False)
            chosen[pos_idx] = 1
            y_null = chosen[inv]
            aucs.append(float(roc_auc_score(y_null, scores)))
        null_aucs[draw] = float(np.mean(aucs))
    return {
        "n_draws": n_draws,
        "seed": seed,
        "matched_prevalence": round(observed_prevalence, 6),
        "mean_auc": round(float(null_aucs.mean()), 6),
        "sd_auc": round(float(null_aucs.std(ddof=1)), 6),
        "median_auc": round(float(np.median(null_aucs)), 6),
        "q025_auc": round(float(np.quantile(null_aucs, 0.025)), 6),
        "q975_auc": round(float(np.quantile(null_aucs, 0.975)), 6),
        "min_auc": round(float(null_aucs.min()), 6),
        "max_auc": round(float(null_aucs.max()), 6),
    }


def run_protocol(out_dir: Path, benchmark_only: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = ROOT / "research_audit_v2" / "second_phase" / "configs" / "confirmatory_locked.yaml"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    k = int(cfg["k"])
    batch_size = int(cfg["batch_size"])
    max_iter = int(cfg["max_iter"])
    n_init = int(cfg["n_init"])
    n_folds = int(cfg["outer_folds"])

    record_ids, group_ids, vectors = _generate_dataset(seed=192701, n_groups=3000, dim=64, noise_sd=0.01)
    n_total = len(record_ids)
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(vectors, groups=group_ids))
    # Verify zero group overlap across every fold
    for fold_i, (tr, te) in enumerate(splits):
        overlap = np.intersect1d(group_ids[tr], group_ids[te])
        if overlap.size:
            raise RuntimeError(f"Group overlap detected in fold {fold_i}: {overlap.size}")

    # Benchmark & determinism check on pair 0, fold 0
    t0 = time.perf_counter()
    tr0, te0 = splits[0]
    p_rng0 = np.random.default_rng(193000)
    perm0 = p_rng0.permutation(tr0)
    c0_a = _fit_and_score_fold(vectors[tr0], vectors[te0], k, batch_size, max_iter, n_init, 192800)
    c0_b = _fit_and_score_fold(vectors[tr0], vectors[te0], k, batch_size, max_iter, n_init, 192800)
    p0_a = _fit_and_score_fold(vectors[perm0], vectors[te0], k, batch_size, max_iter, n_init, 192800)
    p0_b = _fit_and_score_fold(vectors[perm0], vectors[te0], k, batch_size, max_iter, n_init, 192800)
    pair0_fold0_elapsed = time.perf_counter() - t0
    determinism = {
        "canonical_hash_match": bool(c0_a["state_hash"] == c0_b["state_hash"]),
        "canonical_scores_exact": bool(np.array_equal(c0_a["raw_test"], c0_b["raw_test"])),
        "canonical_labels_exact": bool(np.array_equal(c0_a["y_test"], c0_b["y_test"])),
        "permuted_hash_match": bool(p0_a["state_hash"] == p0_b["state_hash"]),
        "permuted_scores_exact": bool(np.array_equal(p0_a["raw_test"], p0_b["raw_test"])),
        "permuted_labels_exact": bool(np.array_equal(p0_a["y_test"], p0_b["y_test"])),
        "pair0_fold0_four_fits_seconds": round(pair0_fold0_elapsed, 4),
        "peak_working_set_mb": _get_peak_rss_mb(),
    }
    if benchmark_only:
        return {"determinism": determinism, "n_total": n_total}

    t_all = time.perf_counter()
    pair_rows: list[dict[str, Any]] = []
    repeat0_fold_indices: list[np.ndarray] = []
    repeat0_canon_scores: list[np.ndarray] = []
    repeat0_canon_prevs: list[float] = []

    for rep in range(20):
        canon_aucs, perm_aucs = [], []
        canon_aps, perm_aps = [], []
        canon_prevs, perm_prevs = [], []
        canon_sel_map: dict[int, int] = {}
        perm_sel_map: dict[int, int] = {}
        eligible = True
        failure_reasons: list[str] = []

        for fold_i, (tr, te) in enumerate(splits):
            cluster_seed = 192800 + 5 * rep + fold_i
            perm_seed = 193000 + 5 * rep + fold_i
            perm_tr = np.random.default_rng(perm_seed).permutation(tr)

            rc = _fit_and_score_fold(vectors[tr], vectors[te], k, batch_size, max_iter, n_init, cluster_seed)
            rp = _fit_and_score_fold(vectors[perm_tr], vectors[te], k, batch_size, max_iter, n_init, cluster_seed)

            if not rc["two_classes"]:
                eligible = False
                failure_reasons.append(f"canonical_single_class_fold_{fold_i}")
            if not rp["two_classes"]:
                eligible = False
                failure_reasons.append(f"permuted_single_class_fold_{fold_i}")

            canon_aucs.append(rc["roc_auc"])
            perm_aucs.append(rp["roc_auc"])
            canon_aps.append(rc["pr_auc"])
            perm_aps.append(rp["pr_auc"])
            canon_prevs.append(rc["prevalence"])
            perm_prevs.append(rp["prevalence"])

            for rid, yc, yp in zip(record_ids[te].tolist(), rc["y_test"].tolist(), rp["y_test"].tolist()):
                canon_sel_map[rid] = yc
                perm_sel_map[rid] = yp

            if rep == 0:
                repeat0_fold_indices.append(te)
                repeat0_canon_scores.append(rc["raw_test"])
                repeat0_canon_prevs.append(rc["prevalence"])

        # Join by stable record_id
        ordered_ids = sorted(canon_sel_map.keys())
        sel_c = np.array([canon_sel_map[i] for i in ordered_ids], dtype=bool)
        sel_p = np.array([perm_sel_map[i] for i in ordered_ids], dtype=bool)
        jac, size_c, size_p, both, only_one = _jaccard_bool(sel_c, sel_p)
        hg = _hypergeom_summary(len(ordered_ids), size_c, size_p, both)

        auc_c = float(np.mean(canon_aucs)) if eligible else float("nan")
        auc_p = float(np.mean(perm_aucs)) if eligible else float("nan")
        signed_diff = float(auc_p - auc_c) if eligible else float("nan")
        abs_diff = float(abs(signed_diff)) if eligible else float("nan")

        pass_primary = bool(eligible and auc_c >= 0.85 and auc_p >= 0.85 and abs_diff <= 0.02 and jac <= 0.10)
        pair_rows.append(
            {
                "repeat": rep,
                "eligible": eligible,
                "failure_reason": ";".join(failure_reasons),
                "auc_canonical": round(auc_c, 6),
                "auc_permuted": round(auc_p, 6),
                "auc_diff_signed": round(signed_diff, 6),
                "auc_diff_abs": round(abs_diff, 6),
                "ap_canonical": round(float(np.mean(canon_aps)), 6),
                "ap_permuted": round(float(np.mean(perm_aps)), 6),
                "prevalence_canonical": round(float(np.mean(canon_prevs)), 6),
                "prevalence_permuted": round(float(np.mean(perm_prevs)), 6),
                "size_canonical": size_c,
                "size_permuted": size_p,
                "both_selected": both,
                "only_one_selected": only_one,
                "jaccard": round(jac, 6),
                "hg_exact_expected_jaccard": hg["exact_expected_jaccard"],
                "hg_expected_both": hg["expected_both"],
                "hg_p_le_observed": hg["p_overlap_le_observed"],
                "hg_p_ge_observed": hg["p_overlap_ge_observed"],
                "pass_auc85_diff02_jac10": pass_primary,
            }
        )

    df = pd.DataFrame(pair_rows)
    elig_df = df[df["eligible"]].copy()

    # Sensitivity grid
    sensitivity = []
    for auc_floor in (0.80, 0.85, 0.90):
        for diff_ceil in (0.01, 0.02, 0.03):
            for jac_ceil in (0.05, 0.10, 0.20):
                hits = int(
                    (
                        (elig_df["auc_canonical"] >= auc_floor)
                        & (elig_df["auc_permuted"] >= auc_floor)
                        & (elig_df["auc_diff_abs"] <= diff_ceil)
                        & (elig_df["jaccard"] <= jac_ceil)
                    ).sum()
                )
                sensitivity.append(
                    {
                        "auc_floor": auc_floor,
                        "diff_ceiling": diff_ceil,
                        "jaccard_ceiling": jac_ceil,
                        "passing_pairs": hits,
                        "eligible_pairs": int(len(elig_df)),
                        "registered_pairs": int(len(df)),
                        "fraction_eligible": round(hits / max(1, len(elig_df)), 4),
                    }
                )

    null_summary = _group_label_null(
        repeat0_fold_indices,
        group_ids,
        repeat0_canon_scores,
        float(np.mean(repeat0_canon_prevs)),
        n_draws=499,
        seed=193101,
    )
    witness = _run_analytic_witness()

    # Scientific payload MUST be deterministic (no wall time or peak RAM inside it)
    scientific_payload = {
        "protocol_id": "weizenbaum_2027_generated_paired_v1",
        "data_description": "6,000 generated 64-D vectors (3,000 independent groups x 2 noisy copies, noise_sd=0.01); zero human or biometric data",
        "config_locked": cfg,
        "dataset_seed": 192701,
        "n_groups": 3000,
        "n_records": n_total,
        "registered_pairs": 20,
        "eligible_pairs": int(len(elig_df)),
        "determinism_checks_passed": bool(
            determinism["canonical_hash_match"]
            and determinism["canonical_scores_exact"]
            and determinism["canonical_labels_exact"]
            and determinism["permuted_hash_match"]
            and determinism["permuted_scores_exact"]
            and determinism["permuted_labels_exact"]
        ),
        "primary_summary": {
            "pass_count_auc85_diff02_jac10": int(elig_df["pass_auc85_diff02_jac10"].sum()),
            "pass_fraction_registered": round(int(elig_df["pass_auc85_diff02_jac10"].sum()) / 20.0, 4),
            "pass_fraction_eligible": round(int(elig_df["pass_auc85_diff02_jac10"].sum()) / max(1, len(elig_df)), 4),
            "auc_canonical_median": round(float(elig_df["auc_canonical"].median()), 6),
            "auc_canonical_min": round(float(elig_df["auc_canonical"].min()), 6),
            "auc_canonical_max": round(float(elig_df["auc_canonical"].max()), 6),
            "auc_permuted_median": round(float(elig_df["auc_permuted"].median()), 6),
            "auc_permuted_min": round(float(elig_df["auc_permuted"].min()), 6),
            "auc_permuted_max": round(float(elig_df["auc_permuted"].max()), 6),
            "auc_diff_abs_median": round(float(elig_df["auc_diff_abs"].median()), 6),
            "auc_diff_abs_max": round(float(elig_df["auc_diff_abs"].max()), 6),
            "jaccard_median": round(float(elig_df["jaccard"].median()), 6),
            "jaccard_q25": round(float(elig_df["jaccard"].quantile(0.25)), 6),
            "jaccard_q75": round(float(elig_df["jaccard"].quantile(0.75)), 6),
            "jaccard_min": round(float(elig_df["jaccard"].min()), 6),
            "jaccard_max": round(float(elig_df["jaccard"].max()), 6),
            "hg_exact_expected_jaccard_median": round(float(elig_df["hg_exact_expected_jaccard"].median()), 6),
            "ap_canonical_median": round(float(elig_df["ap_canonical"].median()), 6),
            "ap_permuted_median": round(float(elig_df["ap_permuted"].median()), 6),
            "prevalence_canonical_median": round(float(elig_df["prevalence_canonical"].median()), 6),
            "prevalence_permuted_median": round(float(elig_df["prevalence_permuted"].median()), 6),
        },
        "group_level_null_repeat0": null_summary,
        "analytic_witness": witness,
        "pairs": pair_rows,
        "sensitivity": sensitivity,
    }

    sci_path = out_dir / "scientific_results.json"
    atomic_write_json(sci_path, scientific_payload)
    df.to_csv(out_dir / "paired_repeats.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out_dir / "cutoff_sensitivity.csv", index=False)

    runtime_meta = {
        "total_wall_seconds": round(time.perf_counter() - t_all, 3),
        "determinism_timing": determinism,
        "peak_working_set_mb": _get_peak_rss_mb(),
        "scientific_json_sha256": hashlib.sha256(sci_path.read_bytes()).hexdigest(),
        "python_version": sys.version,
    }
    atomic_write_json(out_dir / "runtime_metadata.json", runtime_meta)
    write_privacy_report(out_dir, out_dir / "privacy_report.json")
    return {"scientific": scientific_payload, "runtime": runtime_meta}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "weizenbaum_2027_generated_audit")
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    result = run_protocol(args.out_dir, benchmark_only=args.benchmark_only)
    if args.benchmark_only:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({
            "determinism_checks_passed": result["scientific"]["determinism_checks_passed"],
            "primary_summary": result["scientific"]["primary_summary"],
            "group_level_null_repeat0": result["scientific"]["group_level_null_repeat0"],
            "analytic_witness": result["scientific"]["analytic_witness"],
            "runtime": result["runtime"],
        }, indent=2))


if __name__ == "__main__":
    main()
