import math

import pytest

from bench.stats import ci95, interval, mean, sd, summarize_runs


def test_mean_and_sample_sd():
    assert mean([1, 2, 3]) == pytest.approx(2.0)
    assert sd([1, 2, 3]) == pytest.approx(1.0)  # ddof=1
    assert sd([0.5]) is None


def test_ci95_is_196_sd_over_sqrt_n():
    values = [1.0, 2.0, 3.0]
    expected = 1.96 * 1.0 / math.sqrt(3)
    assert ci95(values) == pytest.approx(expected)
    span = interval(values)
    assert span.mean == pytest.approx(2.0)
    assert span.ci95 == pytest.approx(expected)
    assert span.lo == pytest.approx(2.0 - span.ci95)
    assert span.hi == pytest.approx(2.0 + span.ci95)
    assert span.n == 3


def test_ci_shrinks_as_the_seed_count_grows():
    base = [0.80, 0.84, 0.82]  # sd = 0.02
    three = ci95(base)
    six = ci95(base + base)  # same mean, sd = sqrt(0.0016 / 5)
    assert six < three
    assert six == pytest.approx(1.96 * math.sqrt(0.00032) / math.sqrt(6))


def test_zero_variance_has_a_zero_width_interval():
    assert interval([0.9, 0.9, 0.9]).ci95 == pytest.approx(0.0)


def test_single_seed_reports_no_interval():
    one = interval([0.75])
    assert one.sd is None and one.ci95 is None
    assert one.label() == "0.750 (n=1)"


def test_label_is_mean_plus_minus_ci():
    text = interval([0.9, 0.92, 0.94]).label(3)
    assert text.startswith("0.920 +/- ")
    assert float(text.split("+/- ")[1]) == pytest.approx(1.96 * 0.02 / 3 ** 0.5, abs=5e-4)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        interval([])


def _row(model, dataset, seed, auroc, auprc, n_params=273):
    return {"model": model, "dataset": dataset, "seed": seed, "auroc": auroc,
            "auprc": auprc, "n_params": n_params}


def test_summarize_runs_groups_by_cell_and_orders_by_mean():
    rows = [
        _row("kmer_logreg", "splice", 0, 0.70, 0.65, 341),
        _row("kmer_logreg", "splice", 1, 0.72, 0.66, 341),
        _row("kmer_logreg", "splice", 2, 0.74, 0.67, 341),
        _row("numpy_cnn", "splice", 0, 0.80, 0.75),
        _row("numpy_cnn", "splice", 1, 0.82, 0.76),
        _row("numpy_cnn", "splice", 2, 0.84, 0.77),
        _row("numpy_cnn", "promoter", 0, 0.95, 0.94),
        _row("numpy_cnn", "promoter", 1, 0.96, 0.95),
        _row("numpy_cnn", "promoter", 2, 0.97, 0.96),
    ]
    summaries = summarize_runs(rows)
    assert len(summaries) == 3
    assert [(s.dataset, s.model) for s in summaries] == [
        ("promoter", "numpy_cnn"),
        ("splice", "numpy_cnn"),
        ("splice", "kmer_logreg"),
    ]
    cnn = summaries[1]
    assert cnn.auroc.mean == pytest.approx(0.82)
    assert cnn.auroc.ci95 == pytest.approx(1.96 * 0.02 / math.sqrt(3))
    assert cnn.n_seeds == 3
    assert cnn.n_params == 273
    assert summaries[2].n_params == 341


def test_summary_row_roundtrips_the_metric_fields():
    summary = summarize_runs([_row("numpy_cnn", "splice", s, 0.7 + s / 100, 0.6)
                              for s in range(3)])[0]
    row = summary.as_row()
    assert row["auroc_mean"] == pytest.approx(0.71)
    assert row["auroc_ci95"] == pytest.approx(1.96 * 0.01 / math.sqrt(3))
    assert row["n_seeds"] == 3
    assert row["n_samples"] == 0  # the runs table does not carry a sample count
