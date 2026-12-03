import numpy as np
import pytest

from bench.data import synthesize_promoters
from bench.evaluate import assign_folds, cross_validate, stratified_kfold
from bench.models import NumpyCNN


def test_stratified_folds_are_disjoint_and_cover_everything():
    y = np.array([0] * 50 + [1] * 50)
    splits = stratified_kfold(y, n_splits=5, seed=0)
    seen = []
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(set(test_idx))
        assert len(train_idx) + len(test_idx) == len(y)
        seen.extend(test_idx.tolist())
    assert sorted(seen) == list(range(len(y)))


def test_each_fold_keeps_the_class_ratio():
    y = np.array([0] * 50 + [1] * 50)
    assignment = assign_folds(y, n_splits=5, seed=1)
    for fold in range(5):
        mask = assignment == fold
        assert mask.sum() == 20
        assert y[mask].sum() == 10


def test_fold_assignment_depends_on_seed():
    y = np.array([0] * 20 + [1] * 20)
    assert not np.array_equal(assign_folds(y, 5, 0), assign_folds(y, 5, 1))
    assert np.array_equal(assign_folds(y, 5, 0), assign_folds(y, 5, 0))


def test_cross_validate_scores_every_sample_once():
    ds = synthesize_promoters(n=60, seed=2)
    result = cross_validate("kmer", ds, seed=0, n_splits=3)
    assert len(result.folds) == 3
    assert sum(f.n_test for f in result.folds) == len(ds)
    assert 0.0 <= result.auroc <= 1.0
    assert 0.0 <= result.auprc <= 1.0
    assert result.n_params == 341
    assert result.dataset_kind == "synthetic"


def test_cross_validate_never_fits_on_test_sequences(monkeypatch):
    """A spy model asserts that every sequence it trains on is a training one."""
    ds = synthesize_promoters(n=40, seed=4)
    assert len(set(ds.seqs)) == len(ds.seqs)  # unique sequences make identity a valid check

    fits = []
    class SpyModel:
        name = "spy"
        n_params = 1
        def fit(self, seqs, y):
            self.train_seqs = set(seqs)
            fits.append(len(self.train_seqs))
            return self
        def predict_proba(self, seqs):
            assert not (self.train_seqs & set(seqs)), "test sequence seen during fit"
            return np.full(len(seqs), 0.5)

    monkeypatch.setattr("bench.evaluate.make_model", lambda name, seed=0: SpyModel())
    result = cross_validate("kmer", ds, seed=0, n_splits=4)
    assert len(fits) == 4
    assert len(result.folds) == 4


def test_cnn_never_sees_test_lengths():
    """The CNN's padding length is fitted on the training fold only."""
    train = ["ACGT" * 10, "ACGT" * 12, "ACGT" * 15]  # 40, 48, 60 bp
    y_train = np.array([0, 1, 1])
    model = NumpyCNN(steps=1, seed=0)
    model.fit(train, y_train)
    assert model.max_len == 60
    scores = model.predict_proba(["ACGT" * 22, "ACGT" * 8])  # 88 and 32 bp
    assert scores.shape == (2,)
    assert np.all((scores > 0) & (scores < 1))


def test_bad_n_splits_is_rejected():
    with pytest.raises(ValueError):
        assign_folds([0, 1], n_splits=1)
    with pytest.raises(ValueError):
        assign_folds([0, 1], n_splits=5)
