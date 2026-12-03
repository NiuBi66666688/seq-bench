import numpy as np
import pytest

from bench.features import encode_kmers, one_hot_encode
from bench.metrics import auroc
from bench.models import KmerLogReg, NumpyCNN, NumpyLogReg


def _toy_dataset(n=40, seed=0):
    rng = np.random.default_rng(seed)
    pos = ["TTGACA" + "A" * 10 + "TATAAT" + "C" * 8 for _ in range(n // 2)]
    neg = ["".join(rng.choice(list("ACGT"), size=len(pos[0]))) for _ in range(n // 2)]
    seqs = pos + neg
    y = np.array([1] * (n // 2) + [0] * (n // 2))
    return seqs, y


def test_cnn_parameter_budget_is_273():
    model = NumpyCNN()
    assert model.n_params == 8 * 4 * 8 + 8 + 8 + 1 == 273


def test_cnn_gradients_match_finite_differences():
    model = NumpyCNN(conv_width=3, n_filters=2, steps=1, seed=0)
    model.max_len = 7
    X = one_hot_encode(["ACGTACG", "TTGACAT", "CCCCAAA", "GGTTAAC"], 7)
    y = np.array([1.0, 1.0, 0.0, 0.0])
    model._init_params(np.random.default_rng(1))
    loss, grads = model._loss_grads(X, y)
    assert np.isfinite(loss)

    eps = 1e-6
    for f, c, w in [(0, 0, 0), (1, 2, 1), (0, 3, 2)]:
        original = model.W[f, c, w]
        model.W[f, c, w] = original + eps
        plus, _ = model._loss_grads(X, y)
        model.W[f, c, w] = original - eps
        minus, _ = model._loss_grads(X, y)
        model.W[f, c, w] = original
        numeric = (plus - minus) / (2 * eps)
        assert numeric == pytest.approx(float(grads[0][f, c, w]), rel=1e-4, abs=1e-6)


def test_cnn_training_reduces_loss_and_learns_toy_data():
    seqs, y = _toy_dataset(n=40, seed=0)
    model = NumpyCNN(steps=200, batch_size=16, seed=0)
    model.fit(seqs, y)
    assert min(model.loss_history[-10:]) < model.loss_history[0]
    scores = model.predict_proba(seqs)
    assert scores.shape == (40,)
    assert np.all(scores >= 0) and np.all(scores <= 1)
    assert auroc(y, scores) > 0.9


def test_kmer_logreg_learns_toy_data():
    seqs, y = _toy_dataset(n=40, seed=1)
    model = KmerLogReg(seed=0)
    model.fit(seqs, y)
    assert model.n_params == 341
    assert model.backend in {"sklearn", "numpy"}
    scores = model.predict_proba(seqs)
    assert scores.shape == (40,)
    assert auroc(y, scores) > 0.95


def test_kmer_logreg_uses_numpy_when_sklearn_is_absent(monkeypatch):
    import bench.models as models

    monkeypatch.setattr(models, "HAS_SKLEARN", False)
    seqs, y = _toy_dataset(n=24, seed=3)
    model = KmerLogReg(seed=0).fit(seqs, y)
    assert model.backend == "numpy"
    assert model.n_params == 341
    assert auroc(y, model.predict_proba(seqs)) > 0.9


def test_numpy_fallback_logistic_regression():
    """The no-sklearn path must still train a usable classifier."""
    seqs, y = _toy_dataset(n=40, seed=2)
    X = encode_kmers(seqs)
    model = NumpyLogReg(C=1.0).fit(X, y)
    scores = model.predict_proba(X)
    assert auroc(y, scores) > 0.95
    assert model.n_iter_ >= 1


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        KmerLogReg().predict_proba(["ACGT"])
    with pytest.raises(RuntimeError):
        NumpyCNN().predict_proba(["ACGT"])
