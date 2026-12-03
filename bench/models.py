"""Two classifiers behind one interface: fit(seqs, y) / predict_proba(seqs).

Sizes are deliberately small so the whole 12-run matrix trains on a laptop CPU
in well under two minutes:

* KmerLogReg -- k-mer counts (k=1..4, 340 dims) -> L2 logistic regression.
  scikit-learn is used when importable; otherwise a NumPy Newton/IRLS solver
  takes over, so the project still runs on a bare NumPy install.
* NumpyCNN   -- 1D convolution (8 filters, width 8) -> ReLU -> global max-pool
  -> linear head. 8*4*8 + 8 + 8 + 1 = 273 parameters. Forward and backward
  passes are written by hand; there is no autograd and no deep-learning
  framework involved.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import encode_kmers, one_hot_encode

try:  # optional dependency, with a tested NumPy fallback
    from sklearn.linear_model import LogisticRegression as _SkLogReg

    HAS_SKLEARN = True
except Exception:  # pragma: no cover - exercised only on bare NumPy installs
    _SkLogReg = None
    HAS_SKLEARN = False


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class NumpyLogReg:
    """Ridge logistic regression via Newton / IRLS, NumPy only.

    Standardises features first (k-mer counts have very different scales), then
    runs a handful of Newton steps. The Hessian is 341x341 for k=1..4, so a
    dense solve is cheap and deterministic.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 30, tol: float = 1e-7):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0
        self.n_iter_ = 0

    def fit(self, X, y) -> "NumpyLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, _ = X.shape
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0.0] = 1.0
        Z = np.hstack([np.ones((n, 1)), (X - self.mu_) / self.sd_])
        w = np.zeros(Z.shape[1])
        reg = 1.0 / (self.C * n)
        for it in range(1, self.max_iter + 1):
            p = _sigmoid(Z @ w)
            grad = Z.T @ (p - y) / n
            grad[1:] += reg * w[1:]
            s = p * (1.0 - p)
            H = (Z.T * s) @ Z / n
            H[1:, 1:] += reg * np.eye(Z.shape[1] - 1)
            H += 1e-10 * np.eye(Z.shape[1])
            step = np.linalg.solve(H, grad)
            w -= step
            self.n_iter_ = it
            if np.linalg.norm(step) < self.tol:
                break
        self.coef_ = w[1:] / self.sd_
        self.intercept_ = float(w[0] - np.dot(self.coef_, self.mu_))
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("NumpyLogReg is not fitted")
        logits = np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
        return _sigmoid(logits)


class KmerLogReg:
    """k-mer counts + logistic regression (scikit-learn or NumPy fallback)."""

    name = "kmer_logreg"

    def __init__(self, k_min: int = 1, k_max: int = 4, C: float = 1.0, seed: int = 0):
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.C = float(C)
        self.seed = int(seed)
        self.n_params = 0
        self.backend = "unfitted"
        self._model = None

    def _features(self, seqs) -> np.ndarray:
        return encode_kmers(seqs, self.k_min, self.k_max)

    def fit(self, seqs, y) -> "KmerLogReg":
        X = self._features(seqs)
        y = np.asarray(y).astype(np.int64).ravel()
        self.n_params = int(X.shape[1] + 1)  # weights + intercept
        if HAS_SKLEARN:
            try:
                clf = _SkLogReg(C=self.C, max_iter=2000, solver="lbfgs", random_state=self.seed)
                clf.fit(X, y)
                self.n_params = int(clf.coef_.size + clf.intercept_.size)
                self._model = clf
                self.backend = "sklearn"
                return self
            except Exception:  # solver failure: fall through to NumPy
                pass
        self._model = NumpyLogReg(C=self.C).fit(X, y)
        self.backend = "numpy"
        return self

    def predict_proba(self, seqs) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("KmerLogReg is not fitted")
        X = self._features(seqs)
        if self.backend == "sklearn":
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict_proba(X)


class NumpyCNN:
    """Hand-written 1D CNN with a 273-parameter budget."""

    name = "numpy_cnn"

    def __init__(
        self,
        conv_width: int = 8,
        n_filters: int = 8,
        steps: int = 300,
        batch_size: int = 32,
        lr: float = 0.02,
        l2: float = 1e-4,
        seed: int = 0,
    ):
        self.conv_width = int(conv_width)
        self.n_filters = int(n_filters)
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.n_params = self.n_filters * 4 * self.conv_width + 2 * self.n_filters + 1
        self.max_len = 0
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.b2: np.ndarray | None = None
        self.loss_history: list[float] = []

    # ---------- parameters ----------
    def _init_params(self, rng: np.random.Generator) -> None:
        self.W = rng.normal(0.0, 0.3, size=(self.n_filters, 4, self.conv_width))
        self.b = np.zeros(self.n_filters)
        self.v = rng.normal(0.0, 0.3, size=self.n_filters)
        self.b2 = np.zeros(1)

    # ---------- forward ----------
    def _forward(self, X: np.ndarray):
        n, channels, length = X.shape
        filters, width = self.n_filters, self.conv_width
        if length < width:
            raise ValueError(f"sequence length {length} shorter than conv width {width}")
        l_out = length - width + 1
        windows = sliding_window_view(X, width, axis=2)  # (n, C, Lout, w)
        win2d = np.ascontiguousarray(windows.transpose(0, 2, 1, 3)).reshape(n * l_out, channels * width)
        Z = win2d @ self.W.reshape(filters, channels * width).T + self.b
        Z = Z.reshape(n, l_out, filters).transpose(0, 2, 1)  # (n, F, Lout)
        A = np.maximum(Z, 0.0)
        idx = A.argmax(axis=2)  # (n, F)
        pooled = np.take_along_axis(A, idx[:, :, None], axis=2)[:, :, 0]
        logits = pooled @ self.v + self.b2[0]
        return logits, (win2d, Z, A, idx, pooled)

    # ---------- loss + gradients ----------
    def _loss_grads(self, X: np.ndarray, y: np.ndarray):
        n = X.shape[0]
        logits, (win2d, Z, A, idx, pooled) = self._forward(X)
        # numerically stable BCE with logits
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        loss += 0.5 * self.l2 * float(np.sum(self.W ** 2))
        p = _sigmoid(logits)
        dlogits = (p - y) / n
        dv = pooled.T @ dlogits
        db2 = np.array([dlogits.sum()])
        dpooled = dlogits[:, None] * self.v[None, :]
        dA = np.zeros_like(A)
        np.put_along_axis(dA, idx[:, :, None], dpooled[:, :, None], axis=2)
        dZ = dA * (Z > 0.0)
        l_out = Z.shape[2]
        dZ2 = np.ascontiguousarray(dZ.transpose(0, 2, 1)).reshape(n * l_out, self.n_filters)
        dW = (dZ2.T @ win2d).reshape(self.n_filters, 4, self.conv_width) + self.l2 * self.W
        db = dZ2.sum(axis=0)
        return loss, (dW, db, dv, db2)

    # ---------- training ----------
    def fit(self, seqs, y) -> "NumpyCNN":
        """Mini-batch Adam. 300 steps x batch 64 costs about one second and is
        far better converged than 40 full-batch steps at the same budget."""
        y = np.asarray(y, dtype=np.float64).ravel()
        self.max_len = max(self.conv_width, max(len(s) for s in seqs))
        X = one_hot_encode(seqs, self.max_len)
        n = len(y)
        rng = np.random.default_rng(self.seed)
        self._init_params(rng)
        params = [self.W, self.b, self.v, self.b2]
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        self.loss_history = []
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        batch = min(self.batch_size, n)
        for step in range(1, self.steps + 1):
            idx = rng.choice(n, size=batch, replace=False)
            loss, grads = self._loss_grads(X[idx], y[idx])
            self.loss_history.append(loss)
            for i, (p, g) in enumerate(zip(params, grads)):
                first[i] = beta1 * first[i] + (1.0 - beta1) * g
                second[i] = beta2 * second[i] + (1.0 - beta2) * (g * g)
                m_hat = first[i] / (1.0 - beta1 ** step)
                v_hat = second[i] / (1.0 - beta2 ** step)
                p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        return self

    def predict_proba(self, seqs) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("NumpyCNN is not fitted")
        X = one_hot_encode(seqs, self.max_len)
        logits, _ = self._forward(X)
        return _sigmoid(logits)


MODELS = {
    "kmer_logreg": KmerLogReg,
    "numpy_cnn": NumpyCNN,
}

# CLI aliases -> canonical model names stored in SQLite
MODEL_ALIASES = {
    "kmer": "kmer_logreg",
    "cnn": "numpy_cnn",
    "kmer_logreg": "kmer_logreg",
    "numpy_cnn": "numpy_cnn",
}


def make_model(name: str, seed: int = 0):
    """Instantiate a model by name: the two built-ins first, then the registry.

    The registry lookup is lazy so that `bench` stays importable on its own and
    so a model registered through `seqbench.register_model` resolves here
    without an import cycle (seqbench imports bench, not the other way round).
    """
    canonical = MODEL_ALIASES.get(name, name)
    if canonical not in MODELS:
        try:
            from seqbench.registry import build_model
        except ImportError as exc:  # pragma: no cover - both ship together
            raise ValueError(f"unknown model {name!r}; known: {sorted(MODELS)}") from exc
        return build_model(canonical, seed=seed)
    if canonical == "numpy_cnn":
        return NumpyCNN(seed=seed)
    return KmerLogReg(seed=seed)
