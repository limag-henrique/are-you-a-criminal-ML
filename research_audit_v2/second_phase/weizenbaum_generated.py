"""Generate paired sensitivity evidence and replay saved aggregate case metrics."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import scipy
from scipy.stats import hypergeom
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_info, threadpool_limits

from research_audit_v2.src.clustering_stability import jaccard
from research_audit_v2.src.target_heuristic import choose_target_cluster

from .src.cross_fitting import run_fold
from .src.io import atomic_write_json
from .src.privacy_scan import scan_public_tree


ROOT = Path(__file__).resolve().parents[2]
LOCKED = ROOT / 'research_audit_v2' / 'second_phase' / 'configs' / 'confirmatory_locked.yaml'
PROTOCOL = ROOT / 'docs' / 'manuscript' / 'weizenbaum-2027-generated-protocol.md'
REPEATS = 20
CRITERION = (0.85, 0.02, 0.10)


class IneligibleRepeat(ValueError):
    """A predeclared condition made a repeat ineligible for the comparison."""


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def describe(values):
    points = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    return dict(zip(('min', 'q1', 'median', 'q3', 'max'), points.tolist(), strict=True))


def fit_pair(records, vectors, splits, config, repeat):
    results = {'canonical': [], 'permuted': []}
    fold_audit = []
    for fold, (train, test) in enumerate(splits):
        cluster_seed = 192800 + 5 * repeat + fold
        permutation_seed = 193000 + 5 * repeat + fold
        shuffled = np.random.default_rng(permutation_seed).permutation(train)
        np.testing.assert_array_equal(np.sort(shuffled), train)
        fit_config = {**config, 'random_seed': cluster_seed - fold}
        audit = {'fold': fold, 'cluster_seed': cluster_seed, 'permutation_seed': permutation_seed}
        for kind, order in (('canonical', train), ('permuted', shuffled)):
            result = run_fold(records, vectors, order, test, fit_config, fold=fold)
            assert result.metrics['group_overlap'] == 0
            assert result.audit_events and all(
                event['test_overlap'] == event['outside_train'] == 0 and event['fit_n'] == len(train)
                for event in result.audit_events
            )
            audit[kind] = {
                'fitted_state_sha256': result.metrics['training_state_sha256'],
                'train_only_audit_events': len(result.audit_events),
            }
            if repeat == fold == 0:
                again = run_fold(records, vectors, order, test, fit_config, fold=fold)
                assert again.metrics['training_state_sha256'] == result.metrics['training_state_sha256']
                pd.testing.assert_frame_equal(again.predictions, result.predictions, check_exact=True)
            if not np.isfinite(result.metrics['roc_auc']):
                raise IneligibleRepeat(f'{kind} fold {fold} contains a single class')
            results[kind].append(result)
        fold_audit.append(audit)

    aggregates = {'repeat': repeat, 'status': 'eligible', 'fit_audit': fold_audit}
    held_out = {}
    for kind, fits in results.items():
        predictions = pd.concat([fit.predictions for fit in fits]).set_index('record_id')
        assert len(predictions) == len(records) and predictions.index.is_unique
        held_out[kind] = predictions.sort_index()
        aggregates[kind] = {
            metric: float(np.mean([fit.metrics[metric] for fit in fits]))
            for metric in ('roc_auc', 'pr_auc', 'prevalence')
        }
    first, second = held_out.values()
    pd.testing.assert_frame_equal(first[['fold', 'group_id']], second[['fold', 'group_id']], check_exact=True)
    left, right = first['y_true'].to_numpy(bool), second['y_true'].to_numpy(bool)
    sizes = int(left.sum()), int(right.sum())
    overlap = int(np.logical_and(left, right).sum())
    difference = aggregates['permuted']['roc_auc'] - aggregates['canonical']['roc_auc']
    random_intersections = np.arange(min(sizes) + 1)
    random_weights = hypergeom.pmf(random_intersections, len(left), *sizes)
    chance = random_intersections / (sum(sizes) - random_intersections)
    aggregates.update(
        signed_auc_difference=difference,
        absolute_auc_difference=abs(difference),
        jaccard=jaccard(left, right),
        selected_canonical=sizes[0],
        selected_permuted=sizes[1],
        selected_by_both=overlap,
        selected_by_exactly_one=int(np.logical_xor(left, right).sum()),
        expected_random_set_jaccard=float(random_weights @ chance),
    )
    return aggregates, first


def generated_control(frozen):
    rng = np.random.default_rng(193101)
    fold_nulls = []
    fold_prevalence = []
    for _, test in frozen.groupby('fold', sort=True):
        _, groups = np.unique(test['group_id'], return_inverse=True)
        total_groups = int(groups.max() + 1)
        prevalence = float(test['y_true'].mean())
        positives = round(total_groups * prevalence)
        assert 0 < positives < total_groups
        score = test['score_raw'].to_numpy()
        auc = []
        for _ in range(499):
            shuffled_group_labels = rng.permutation(np.arange(total_groups) < positives)
            auc.append(roc_auc_score(shuffled_group_labels[groups], score))
        fold_nulls.append(auc)
        fold_prevalence.append({'constructed': prevalence, 'randomized': positives / total_groups})
    null = np.mean(fold_nulls, axis=0)
    assert abs(float(null.mean()) - 0.5) < 0.02

    # Short analytic witnesses give independently known targets and overlap.
    coordinates = np.arange(1, 10_001, dtype=float)
    centres = np.array([100., 9901.])
    distance = (coordinates[:, None] - centres) ** 2
    chosen = choose_target_cluster(np.array([0, 1, 1, 0]), 'largest_cluster')
    assert chosen == 0 and jaccard([False], [False]) == 1.0
    nearest = distance.argmin(axis=1) == chosen
    direct_score = distance[:, 1] - distance[:, 0]
    assert np.array_equal(nearest, coordinates <= 5000)
    assert roc_auc_score(nearest, direct_score) == 1.0
    first = coordinates <= 500
    second = coordinates >= 9501
    assert roc_auc_score(first, -coordinates) == roc_auc_score(second, coordinates) == 1.0
    assert jaccard(first, second) == 0.0 and int(first.sum()) == int(second.sum()) == 500
    return {
        'group_randomizations': len(null),
        'fold_prevalence': fold_prevalence,
        'independent_label_auc': {**describe(null), 'mean': float(null.mean())},
        'independent_label_auc_central_95_percent': np.quantile(null, [0.025, 0.975]).tolist(),
        'known_answer_direct_rule_auc': 1.0,
        'analytic_swap': {'records': len(coordinates), 'auc_each': 1.0, 'selected_each': 500, 'jaccard': 0.0},
    }


def archival_evidence():
    path = ROOT / 'artifacts' / 'primary_oof_confirmatory' / 'tables'
    filenames = ('oof_predictions.csv', 'cross_fitted_metrics.csv', 'fit_audit_events.csv')
    predictions = pd.read_csv(path / filenames[0])
    metrics = pd.read_csv(path / filenames[1]).set_index('fold')
    audit = pd.read_csv(path / filenames[2])
    assert not predictions['record_id'].duplicated().any()
    assert predictions.groupby('group_id')['fold'].nunique().eq(1).all()
    assert predictions['fold'].nunique() == len(metrics) == 5
    assert metrics['group_overlap'].eq(0).all()
    assert len(audit) == 25 and audit[['test_overlap', 'outside_train']].eq(0).all().all()
    assert audit['fit_n'].eq(audit['train_n']).all() and audit['fit_scope'].eq('train_only').all()
    for fold, test in predictions.groupby('fold', sort=True):
        observed = []
        for column in ('score_raw', 'prob_calibrated'):
            observed.append([roc_auc_score(test['y_true'], test[column]), average_precision_score(test['y_true'], test[column])])
        saved = metrics.loc[fold, ['roc_auc', 'pr_auc']].to_numpy(float)
        np.testing.assert_allclose(observed, np.tile(saved, (2, 1)), atol=1e-12, rtol=0)
        assert int(test['y_true'].sum()) == metrics.loc[fold, 'positives']
        assert len(test) == metrics.loc[fold, 'n']
    stability_path = ROOT / 'research_audit_v2' / 'outputs' / 'final' / 'tables' / 'stability_pairwise.csv'
    stability = pd.read_csv(stability_path)
    distinct = stability.loc[stability['run_a'] < stability['run_b']]
    subset = distinct.loc[distinct['comparison_group'].eq('stochastic_k_64')]
    assert (len(stability), len(distinct), len(subset)) == (60045, 29717, 4950)
    return {
        'archive_fingerprints': {**{filename: fingerprint(path / filename) for filename in filenames}, 'stability_pairwise.csv': fingerprint(stability_path)},
        'grouped_test': {
            'records': len(predictions), 'groups': int(predictions['group_id'].nunique()),
            'test_folds': len(metrics), 'train_only_fit_events': len(audit),
            'auc_mean': float(metrics['roc_auc'].mean()), 'auc_fold_range': [float(metrics['roc_auc'].min()), float(metrics['roc_auc'].max())],
            'average_precision_mean': float(metrics['pr_auc'].mean()), 'prevalence_mean': float(metrics['pr_auc_baseline'].mean()),
        },
        'separate_seed_stability': {'pairs_at_64_clusters': len(subset), 'ari': describe(subset['ari']), 'jaccard': describe(subset['target_jaccard'])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--benchmark', action='store_true', help='Run one pair without writing its metrics')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**json.loads(LOCKED.read_text(encoding='utf-8')), 'calibration': 'none'}
    rng = np.random.default_rng(192701)
    vectors = np.repeat(rng.normal(size=(3000, 64)), 2, axis=0) + rng.normal(0, 0.01, size=(6000, 64))
    groups = np.repeat(np.arange(3000), 2)
    records = pd.DataFrame({'record_id': np.arange(len(vectors)), 'group_id': groups})
    splits = list(GroupKFold(n_splits=config['outer_folds']).split(vectors, groups=groups))
    assignment = np.full(len(vectors), -1, dtype=np.int8)
    for fold, (_, test) in enumerate(splits):
        assert (assignment[test] == -1).all()
        assignment[test] = fold
    assert (assignment >= 0).all() and np.array_equal(assignment[::2], assignment[1::2])

    started = time.perf_counter()
    with threadpool_limits(limits=1):
        assert all(pool['num_threads'] <= 1 for pool in threadpool_info())
        if args.benchmark:
            fit_pair(records, vectors, splits, config, repeat=0)
            atomic_write_json(args.output / 'benchmark.json', {'seconds_for_one_pair_and_determinism_check': time.perf_counter() - started})
        else:
            pairs = []
            control = None
            for repeat in range(REPEATS):
                try:
                    pair, held_out = fit_pair(records, vectors, splits, config, repeat)
                except IneligibleRepeat as failure:
                    pairs.append({'repeat': repeat, 'status': 'ineligible', 'reason': str(failure)})
                    continue
                pairs.append(pair)
                if repeat == 0:
                    control = generated_control(held_out)
            assert len(pairs) == REPEATS and control is not None
            eligible = [row for row in pairs if row['status'] == 'eligible']
            sensitivity = []
            for floor, gap, overlap in product((0.80, 0.85, 0.90), (0.01, 0.02, 0.03), (0.05, 0.10, 0.20)):
                count = sum(
                    min(row['canonical']['roc_auc'], row['permuted']['roc_auc']) >= floor
                    and row['absolute_auc_difference'] <= gap and row['jaccard'] <= overlap
                    for row in eligible
                )
                sensitivity.append({'auc_floor': floor, 'max_auc_difference': gap, 'max_jaccard': overlap, 'qualifying_pairs': count})
            primary = next(row for row in sensitivity if tuple(row[key] for key in ('auc_floor', 'max_auc_difference', 'max_jaccard')) == CRITERION)
            atomic_write_json(args.output / 'evidence.json', {
                'generated_vectors': len(vectors), 'generated_groups': len(np.unique(groups)),
                'registered_repeats': REPEATS, 'eligible_repeats': len(eligible),
                'primary_criteria': primary, 'sensitivity': sensitivity, 'pair_results': pairs,
                'distributions': {
                    **{field: describe([row[field] for row in eligible]) for field in ('absolute_auc_difference', 'jaccard', 'expected_random_set_jaccard')},
                    **{f'{kind}_auc': describe([row[kind]['roc_auc'] for row in eligible]) for kind in ('canonical', 'permuted')},
                },
                'group_randomization_and_known_answer': control,
                'archive_replay': archival_evidence(),
                'identical_fit_determinism_checked': True,
                'config_sha256': fingerprint(LOCKED), 'protocol_sha256': fingerprint(PROTOCOL),
                'assignment_sha256': sha256(assignment.tobytes()).hexdigest(),
                'generated_fixture_sha256': sha256(vectors.tobytes()).hexdigest(),
            })
    findings = scan_public_tree(args.output)
    if findings:
        raise RuntimeError(f'Aggregate output failed privacy checks: {findings}')
    atomic_write_json(args.output / 'run_manifest.json', {
        'runtime_seconds': time.perf_counter() - started,
        'command': 'python -m research_audit_v2.second_phase.weizenbaum_generated OUTPUT' + (' --benchmark' if args.benchmark else ''),
        'numerical_threads': 1, 'python_version': platform.python_version(),
        'numpy_version': np.__version__, 'pandas_version': pd.__version__, 'scipy_version': scipy.__version__,
        'sklearn_version': sklearn.__version__,
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'tracked_worktree_changes': bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT)),
        'driver_sha256': fingerprint(Path(__file__)), 'privacy_scan': 'passed',
        'evidence_sha256': fingerprint(args.output / 'evidence.json') if not args.benchmark else None,
    })
    if scan_public_tree(args.output):
        raise RuntimeError('Final aggregate tree failed privacy checks')


if __name__ == '__main__':
    main()
