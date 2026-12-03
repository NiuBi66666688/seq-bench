import math

import numpy as np
import pytest

from bench.metrics import average_precision, auroc, bucket_auroc, confusion


def test_auroc_perfect_and_inverted():
    y = [0, 0, 0, 1, 1]
    s = [0.1, 0.2, 0.3, 0.8, 0.9]
    assert auroc(y, s) == pytest.approx(1.0)
    assert auroc(y, [-v for v in s]) == pytest.approx(0.0)


def test_auroc_ties_get_half_credit():
    assert auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert auroc([0, 0, 1, 1], [0.2, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_auroc_single_class_is_nan():
    assert math.isnan(auroc([1, 1, 1], [0.1, 0.5, 0.9]))


def test_average_precision_hand_calculated():
    # ranked: 1, 0, 1, 0 -> precision 1.0 and 2/3 at the two hits
    y = [1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.1]
    expected = 0.5 * 1.0 + 0.5 * (2.0 / 3.0)
    assert average_precision(y, s) == pytest.approx(expected)


def test_confusion_matrix_counts():
    conf = confusion([0, 1, 1, 0], [0.2, 0.9, 0.4, 0.6])
    assert (conf["tp"], conf["fp"], conf["tn"], conf["fn"]) == (1, 1, 1, 1)
    assert conf["accuracy"] == pytest.approx(0.5)


def test_metrics_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=300)
    s = np.clip(0.6 * y + rng.normal(0, 0.4, size=300), 0, 1)
    assert auroc(y, s) == pytest.approx(sklearn_metrics.roc_auc_score(y, s), abs=1e-9)
    assert average_precision(y, s) == pytest.approx(
        sklearn_metrics.average_precision_score(y, s), abs=1e-9
    )


def test_bucket_auroc_splits_by_length():
    seqs = ["A" * 50, "A" * 50, "A" * 170, "A" * 170, "A" * 250, "A" * 250]
    y = [0, 1, 0, 1, 0, 1]
    scores = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]
    buckets = bucket_auroc(seqs, y, scores, edges=(160, 200))
    assert [b["bucket"] for b in buckets] == ["<=160", "161-200", ">200"]
    assert all(b["n"] == 2 for b in buckets)
    assert all(b["auroc"] == pytest.approx(1.0) for b in buckets)


def test_bucket_with_one_class_reports_nan():
    buckets = bucket_auroc(["A" * 50, "A" * 50], [1, 1], [0.2, 0.8])
    assert len(buckets) == 1
    assert math.isnan(buckets[0]["auroc"])


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        auroc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        auroc([0, 1], [0.1, 0.2, 0.3])
