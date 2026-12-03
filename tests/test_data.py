import csv

import pytest

from bench.data import (
    MOTIF_MINUS10,
    MOTIF_MINUS35,
    export_splice_csv,
    load_splice,
    splice_counts,
    synthesize_promoters,
)


def test_synthetic_dataset_is_balanced_and_labelled_synthetic():
    ds = synthesize_promoters(n=100, seed=3)
    assert len(ds) == 100
    assert ds.n_pos == 50 and ds.n_neg == 50
    assert ds.kind == "synthetic"
    assert "synthetic" in ds.source


def test_positive_sequences_contain_both_motifs_with_correct_spacer():
    ds = synthesize_promoters(n=60, seed=11)
    checked = 0
    for seq, label, group in zip(ds.seqs, ds.y, ds.groups):
        if group != "both_motifs":
            continue
        assert label == 1
        spacers = [
            i10 - (i35 + len(MOTIF_MINUS35))
            for i35 in range(len(seq))
            if seq.startswith(MOTIF_MINUS35, i35)
            for i10 in range(i35 + len(MOTIF_MINUS35), len(seq))
            if seq.startswith(MOTIF_MINUS10, i10)
        ]
        assert any(15 <= gap <= 19 for gap in spacers), (spacers, seq)
        checked += 1
    assert checked == 30


def test_negative_sequences_carry_no_exact_motif():
    ds = synthesize_promoters(n=80, seed=5)
    assert set(ds.groups) == {"both_motifs", "background", "decoy_motif"}
    for seq, label, group in zip(ds.seqs, ds.y, ds.groups):
        if label != 0:
            continue
        assert MOTIF_MINUS35 not in seq, (group, seq)
        assert MOTIF_MINUS10 not in seq, (group, seq)


def test_generator_is_deterministic_per_seed():
    a = synthesize_promoters(n=40, seed=7)
    b = synthesize_promoters(n=40, seed=7)
    c = synthesize_promoters(n=40, seed=8)
    assert a.seqs == b.seqs
    assert a.y.tolist() == b.y.tolist()
    assert a.seqs != c.seqs


def test_full_splice_dataset_uses_every_deduplicated_record():
    """Default is the whole UCI file after the ACGT filter and dedup."""
    ds = load_splice()
    counts = splice_counts()
    assert ds.kind == "real"
    assert len(ds) == counts["total"] == 2990
    assert ds.n_pos == counts["pos"] == 1344
    assert ds.n_neg == counts["neg"] == 1646
    assert set(ds.groups) == {"EI", "IE", "N"}
    assert {len(s) for s in ds.seqs} == {60}
    assert all(set(s) <= set("ACGT") for s in ds.seqs)
    assert "UCI" in ds.source
    assert "3190" in ds.source  # the raw row count is stated, not implied


def test_full_splice_keeps_the_raw_class_ratio():
    """1344 / 2990 is the file's own ratio; nothing is rebalanced."""
    ds = load_splice()
    assert ds.n_pos / len(ds) == pytest.approx(1344 / 2990)
    assert 0.40 < ds.n_pos / len(ds) < 0.50


def test_splice_dedup_actually_drops_records():
    """3175 pure-ACGT rows collapse to 2990 unique sequences."""
    counts = splice_counts()
    assert counts["total"] < 3175
    assert counts == {"total": 2990, "EI": 674, "IE": 670, "N": 1646, "pos": 1344, "neg": 1646}


def test_explicit_n_still_gives_a_stratified_subset():
    ds = load_splice(n=200)
    assert len(ds) == 200
    assert ds.n_pos == 100 and ds.n_neg == 100
    assert ds.groups.count("EI") == 50 and ds.groups.count("IE") == 50
    assert "stratified 200-record subset" in ds.source


def test_load_dataset_accepts_the_ablation_size():
    from bench.data import load_dataset

    assert len(load_dataset("splice")) == 2990
    assert len(load_dataset("splice", splice_n=200)) == 200
    assert len(load_dataset("promoter", splice_n=200)) == 400  # ignored off-splice


def test_full_splice_is_deterministic_per_seed():
    a = load_splice(seed=0)
    b = load_splice(seed=0)
    c = load_splice(seed=3)
    assert a.seqs == b.seqs
    assert a.y.tolist() == b.y.tolist()
    assert sorted(a.seqs) == sorted(c.seqs)  # same records ...
    assert a.seqs != c.seqs                   # ... in a different fixed-seed order
    assert int(a.y.sum()) == int(c.y.sum())


def test_real_splice_file_missing_falls_back_and_says_so(tmp_path):
    ds = load_splice(raw_path=tmp_path / "nope.data")
    assert ds.kind == "synthetic-fallback"
    assert "fell back" in ds.source
    assert len(ds) == 400
    assert len(load_splice(n=200, raw_path=tmp_path / "nope.data")) == 200


def test_splice_export_matches_the_benchmark_set(tmp_path):
    out = export_splice_csv(tmp_path / "splice.csv")
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 2990
    assert {r["uci_class"] for r in rows} == {"EI", "IE", "N"}
    assert all(len(r["sequence"]) == 60 for r in rows)
    assert sum(int(r["label"]) for r in rows) == 1344
