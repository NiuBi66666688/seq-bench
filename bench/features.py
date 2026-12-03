"""Sequence encoders.

Two encodings, one per model:

* k-mer counts (k = 1..4, 340 dimensions). A fixed, dataset-independent
  vocabulary, so there is nothing to "fit" and nothing that can leak across CV
  folds.
* one-hot (4 x L). Variable length sequences are padded / clipped to a max
  length that is computed on the training fold only.
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np

BASES = "ACGT"
BASE_TO_INDEX = {b: i for i, b in enumerate(BASES)}


@lru_cache(maxsize=8)
def _kmer_table(k_min: int, k_max: int) -> tuple[tuple[str, ...], dict[str, int]]:
    kmers: list[str] = []
    for k in range(k_min, k_max + 1):
        kmers.extend("".join(t) for t in itertools.product(BASES, repeat=k))
    return tuple(kmers), {kmer: i for i, kmer in enumerate(kmers)}


def kmer_list(k_min: int = 1, k_max: int = 4) -> list[str]:
    """All k-mers for k_min..k_max in a deterministic order."""
    return list(_kmer_table(k_min, k_max)[0])


def kmer_dim(k_min: int = 1, k_max: int = 4) -> int:
    """Feature dimension for a k range: 4 + 16 + 64 + 256 = 340 for 1..4."""
    return 4 ** (k_max + 1) // 3 - 4 ** k_min // 3


def encode_kmers(seqs, k_min: int = 1, k_max: int = 4) -> np.ndarray:
    """Dense k-mer count matrix, shape (n, kmer_dim)."""
    kmers, index = _kmer_table(k_min, k_max)
    out = np.zeros((len(seqs), len(kmers)), dtype=np.float32)
    for row, seq in enumerate(seqs):
        s = seq.upper()
        for k in range(k_min, k_max + 1):
            for i in range(len(s) - k + 1):
                j = index.get(s[i:i + k])
                if j is not None:
                    out[row, j] += 1.0
    return out


def one_hot_encode(seqs, max_len: int) -> np.ndarray:
    """One-hot matrix, shape (n, 4, max_len).

    Characters outside ACGT (here only possible with 'N') become an all-zero
    column. Sequences longer than max_len are clipped; shorter ones are
    zero-padded on the right.
    """
    if max_len < 1:
        raise ValueError("max_len must be positive")
    out = np.zeros((len(seqs), 4, max_len), dtype=np.float32)
    for row, seq in enumerate(seqs):
        for pos, base in enumerate(seq[:max_len].upper()):
            idx = BASE_TO_INDEX.get(base)
            if idx is not None:
                out[row, idx, pos] = 1.0
    return out


def sequence_lengths(seqs) -> np.ndarray:
    return np.asarray([len(s) for s in seqs], dtype=np.int64)
