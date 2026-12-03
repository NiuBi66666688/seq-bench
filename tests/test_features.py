import numpy as np
import pytest

from bench.features import encode_kmers, kmer_dim, kmer_list, one_hot_encode, sequence_lengths


def test_kmer_dimension_is_340_for_k1_to_k4():
    assert kmer_dim(1, 4) == 4 + 16 + 64 + 256 == 340
    assert len(kmer_list(1, 4)) == 340
    matrix = encode_kmers(["ACGTACGT", "AAAA"], 1, 4)
    assert matrix.shape == (2, 340)


def test_kmer_counts_are_exact():
    kmers = kmer_list(1, 2)
    index = {kmer: i for i, kmer in enumerate(kmers)}
    row = encode_kmers(["AAAA"], 1, 2)[0]
    assert row[index["A"]] == 4.0
    assert row[index["AA"]] == 3.0
    assert row[index["C"]] == 0.0


def test_kmer_encoding_ignores_unknown_bases():
    row = encode_kmers(["ACNT"], 1, 1)[0]
    index = {kmer: i for i, kmer in enumerate(kmer_list(1, 1))}
    assert row[index["A"]] == 1.0
    assert row[index["C"]] == 1.0
    assert row[index["T"]] == 1.0
    assert row[index["G"]] == 0.0


def test_one_hot_shape_and_padding():
    encoded = one_hot_encode(["AC", "ACGT"], max_len=4)
    assert encoded.shape == (2, 4, 4)
    assert encoded[0, :, 2:].sum() == 0  # padded positions are all zero
    assert encoded[0, 0, 0] == 1.0 and encoded[0, 1, 1] == 1.0
    assert encoded.sum(axis=(1, 2)).tolist() == [2.0, 4.0]


def test_one_hot_clips_long_sequences_and_zeroes_n():
    encoded = one_hot_encode(["ACGT", "AN"], max_len=2)
    assert encoded[0].sum() == 2.0  # only the first two bases survive
    assert encoded[1, :, 1].sum() == 0.0  # N has no channel


def test_sequence_lengths():
    assert sequence_lengths(["A", "ACG"]).tolist() == [1, 3]


def test_one_hot_rejects_bad_max_len():
    with pytest.raises(ValueError):
        one_hot_encode(["AC"], max_len=0)
