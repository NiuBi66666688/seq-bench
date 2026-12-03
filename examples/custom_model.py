"""A 20-line third-party model: base frequencies -> logistic regression.

Run it from the project root:

    python examples/custom_model.py

It registers "char_freq_logreg" and then runs it on the two bundled datasets
(3 seeds x 5 folds), printing the mean +/- 95% interval the run wrote to SQLite.
The CLI sees the same registry, so this also works:

    python -m bench.run --matrix --models kmer_logreg,char_freq_logreg \
        --import examples.custom_model
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import seqbench
from bench.models import NumpyLogReg

BASES = "ACGT"
DB = Path(__file__).with_name("example.sqlite3")
STATE: dict = {}


def _features(seqs):
    """(n, 4) matrix: fraction of A, C, G, T per sequence."""
    X = np.zeros((len(seqs), len(BASES)), dtype=np.float64)
    for i, seq in enumerate(seqs):
        s = seq.upper()
        for j, base in enumerate(BASES):
            X[i, j] = s.count(base) / max(len(s), 1)
    return X


def fit(X, y):
    """Train and keep the estimator for predict_proba(); None means 'use my function'."""
    STATE["model"] = NumpyLogReg(C=1.0).fit(_features(X), y)
    return None


def predict_proba(X):
    """P(label = 1) for every sequence."""
    return STATE["model"].predict_proba(_features(X))


seqbench.register_model("char_freq_logreg", fit, predict_proba, n_params=len(BASES) + 1)

if __name__ == "__main__":
    print(seqbench.run_matrix(
        models=["char_freq_logreg"],
        datasets=["promoter", "splice"],
        seeds=(0, 1, 2),
        db=DB,
    ))
