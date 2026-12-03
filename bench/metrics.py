"""Rank-based metrics, implemented with NumPy only.

Why not import sklearn.metrics? Two reasons: the metrics are the thing being
tested here, and the fallback path (no scikit-learn installed) must still be
able to report numbers. sklearn is used only inside tests as a cross-check.

Definitions used throughout:

* AUROC -- Mann-Whitney U form, with average ranks for tied scores.
* AUPRC -- average precision (step-wise sum), identical to
  sklearn.metrics.average_precision_score. This is *not* the trapezoidal area
  under the PR curve; the two differ, so the name is spelled out in the UI too.
"""

from __future__ import annotations

import numpy as np


def _as_binary(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: y={y.shape} score={s.shape}")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y_true must be 0/1")
    if np.isnan(s).any():
        raise ValueError("y_score contains NaN")
    return y, s


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks, ties receive the average rank of their group."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def auroc(y_true, y_score) -> float:
    """Area under the ROC curve; NaN when only one class is present."""
    y, s = _as_binary(y_true, y_score)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true, y_score) -> float:
    """Step-wise average precision (sklearn's average_precision_score)."""
    y, s = _as_binary(y_true, y_score)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # One operating point per distinct score, so ties are handled as a group
    # (this is what sklearn.metrics.average_precision_score does).
    last_of_group = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[last_of_group]
    fp = (last_of_group + 1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    delta_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(delta_recall * precision))


def confusion(y_true, y_score, threshold: float = 0.5) -> dict:
    """Confusion matrix at a probability threshold."""
    y, s = _as_binary(y_true, y_score)
    pred = (s >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    total = tp + fp + tn + fn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / total if total else float("nan"),
        "prevalence": (tp + fn) / total if total else float("nan"),
    }


def bucket_names(lengths, edges=(160, 200)) -> list[str]:
    """Human-readable length buckets, e.g. '<=160', '161-200', '>200'."""
    labels = []
    for length in lengths:
        if length <= edges[0]:
            labels.append(f"<={edges[0]}")
        elif length <= edges[1]:
            labels.append(f"{edges[0] + 1}-{edges[1]}")
        else:
            labels.append(f">{edges[1]}")
    return labels


def bucket_auroc(seqs, y_true, y_score, edges=(160, 200)) -> list[dict]:
    """AUROC per sequence-length bucket, in bucket order.

    Buckets with fewer than 2 samples or a single class get auroc = NaN and are
    still returned, so a missing bucket is visible instead of silently dropped.
    """
    y, s = _as_binary(y_true, y_score)
    names = bucket_names([len(q) for q in seqs], edges)
    out: list[dict] = []
    order = [f"<={edges[0]}", f"{edges[0] + 1}-{edges[1]}", f">{edges[1]}"]
    present = set(names)
    for name in order:
        if name not in present:
            continue
        mask = np.asarray([n == name for n in names])
        if mask.sum() < 2:
            out.append({"bucket": name, "n": int(mask.sum()), "auroc": float("nan")})
            continue
        out.append({
            "bucket": name,
            "n": int(mask.sum()),
            "auroc": auroc(y[mask], s[mask]),
        })
    return out
