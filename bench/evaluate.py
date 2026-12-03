"""Stratified k-fold evaluation.

Leakage rules enforced here:

1. Folds are disjoint and cover every sample exactly once.
2. The model object is created fresh for every fold; nothing is shared.
3. Sequence encoders that need a length (the CNN) see only the training fold:
   `model.fit` receives only training sequences and derives max_len from them.
   Test sequences longer than that are clipped at predict time.
4. The k-mer vocabulary is fixed (all 4^1..4^4 k-mers), so it carries no
   information from test data at all.

Aggregation: reported AUROC / AUPRC are computed on the pooled out-of-fold
predictions (every sample scored exactly once by a model that never saw it),
and per-fold AUROC is stored separately in the folds table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .data import Dataset, DATASET_NAMES, load_dataset
from .metrics import average_precision, auroc, bucket_auroc, confusion
from .models import MODEL_ALIASES, make_model


@dataclass(frozen=True)
class FoldResult:
    fold: int
    n_test: int
    auroc: float
    auprc: float


@dataclass
class CVResult:
    model: str
    dataset: str
    seed: int
    auroc: float
    auprc: float
    folds: list[FoldResult] = field(default_factory=list)
    confusion: dict = field(default_factory=dict)
    buckets: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    n_params: int = 0
    n_samples: int = 0
    dataset_kind: str = ""

    def summary(self) -> str:
        return (
            f"{self.model:12s} {self.dataset:9s} seed={self.seed} "
            f"AUROC={self.auroc:.4f} AUPRC={self.auprc:.4f} "
            f"({self.n_params} params, {self.seconds:.2f}s)"
        )


def assign_folds(y, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Stratified fold id per sample (0..n_splits-1), deterministic per seed."""
    y = np.asarray(y).astype(np.int64).ravel()
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n_splits > len(y):
        raise ValueError("n_splits larger than the dataset")
    rng = np.random.default_rng(seed)
    assignment = np.full(len(y), -1, dtype=np.int64)
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        idx = rng.permutation(idx)
        for pos, sample in enumerate(idx):
            assignment[sample] = pos % n_splits
    if (assignment < 0).any():
        raise AssertionError("every sample must be assigned to a fold")
    return assignment


def stratified_kfold(y, n_splits: int = 5, seed: int = 0):
    """List of (train_idx, test_idx) arrays."""
    assignment = assign_folds(y, n_splits=n_splits, seed=seed)
    splits = []
    all_idx = np.arange(len(assignment))
    for fold in range(n_splits):
        test = all_idx[assignment == fold]
        train = all_idx[assignment != fold]
        splits.append((train, test))
    return splits


def cross_validate(
    model_name: str,
    ds: Dataset,
    seed: int = 0,
    n_splits: int = 5,
    edges=(160, 200),
) -> CVResult:
    """Run stratified k-fold CV for one (model, dataset, seed)."""
    canonical = MODEL_ALIASES.get(model_name, model_name)
    y = np.asarray(ds.y).astype(np.int64)
    started = perf_counter()
    oof = np.full(len(y), np.nan, dtype=np.float64)
    folds: list[FoldResult] = []
    n_params = 0

    for fold, (train_idx, test_idx) in enumerate(stratified_kfold(y, n_splits, seed)):
        model = make_model(canonical, seed=seed)
        train_seqs = [ds.seqs[i] for i in train_idx]
        test_seqs = [ds.seqs[i] for i in test_idx]
        model.fit(train_seqs, y[train_idx])
        proba = np.asarray(model.predict_proba(test_seqs), dtype=np.float64)
        if proba.shape != (len(test_idx),):
            raise AssertionError(f"unexpected proba shape {proba.shape}")
        oof[test_idx] = proba
        n_params = int(model.n_params)
        folds.append(
            FoldResult(
                fold=fold,
                n_test=len(test_idx),
                auroc=auroc(y[test_idx], proba),
                auprc=average_precision(y[test_idx], proba),
            )
        )

    if np.isnan(oof).any():
        raise AssertionError("some samples were never scored out-of-fold")

    result = CVResult(
        model=canonical,
        dataset=ds.name,
        seed=int(seed),
        auroc=auroc(y, oof),
        auprc=average_precision(y, oof),
        folds=folds,
        confusion=confusion(y, oof),
        buckets=bucket_auroc(ds.seqs, y, oof, edges=edges),
        seconds=perf_counter() - started,
        n_params=n_params,
        n_samples=len(y),
        dataset_kind=ds.kind,
    )
    return result


def run_single(
    model_name: str,
    dataset_name: str,
    seed: int = 0,
    n_splits: int = 5,
    ds: Dataset | None = None,
) -> CVResult:
    if dataset_name not in DATASET_NAMES:
        raise ValueError(f"unknown dataset {dataset_name!r}")
    dataset = ds if ds is not None else load_dataset(dataset_name, seed=0)
    return cross_validate(model_name, dataset, seed=seed, n_splits=n_splits)
