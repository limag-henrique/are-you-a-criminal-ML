from __future__ import annotations

import numpy as np

from face_profile_ml.gallery_calibration import build_gallery_calibration
from face_profile_ml.utils import l2_normalize


def test_empirical_percentiles_are_monotonic_and_do_not_use_display_floors() -> None:
    embeddings = l2_normalize(
        np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.8, 0.6, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    calibration = build_gallery_calibration(
        embeddings,
        subject_ids=np.asarray(["a", "b", "c", "d", "e"]),
        duplicate_group_ids=np.arange(5, dtype=np.int32),
        top_k=3,
    )

    low = calibration.percentile(0.15, calibration.impostor_max_scores)
    high = calibration.percentile(0.75, calibration.impostor_max_scores)

    assert low is not None
    assert high is not None
    assert high > low
    assert high != 75.0


def test_fmr_is_the_empirical_upper_tail() -> None:
    embeddings = l2_normalize(np.eye(6, dtype=np.float32))
    calibration = build_gallery_calibration(
        embeddings,
        subject_ids=np.asarray([f"subject-{index}" for index in range(6)]),
        duplicate_group_ids=np.arange(6, dtype=np.int32),
        top_k=3,
    )

    assert calibration.false_match_rate(0.8) <= calibration.false_match_rate(0.2)


def test_duplicate_groups_are_excluded_from_leave_one_out_distributions() -> None:
    embeddings = l2_normalize(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    calibration = build_gallery_calibration(
        embeddings,
        subject_ids=np.asarray(["a", "a", "b", "c"]),
        duplicate_group_ids=np.asarray([0, 0, 1, 2], dtype=np.int32),
        top_k=2,
    )

    assert float(np.max(calibration.impostor_max_scores)) < 0.01
