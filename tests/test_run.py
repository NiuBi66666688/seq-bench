import pytest

from bench.data import synthesize_promoters
from bench.evaluate import cross_validate
from bench.run import store_summaries
from bench.store import Store


def test_matrix_summary_step_writes_one_row_per_cell(tmp_path):
    """The --matrix path must persist mean +/- CI, not just the raw runs."""
    ds = synthesize_promoters(n=40, seed=1)
    store = Store(tmp_path / "bench.db").init()
    for seed in range(3):
        cv = cross_validate("kmer", ds, seed=seed, n_splits=3)
        store.save_run(
            model=cv.model, dataset="promoter", seed=seed, auroc=cv.auroc, auprc=cv.auprc,
            n_params=cv.n_params, seconds=cv.seconds, cmd="cmd",
            folds=[{"fold": f.fold, "auroc": f.auroc} for f in cv.folds],
        )
    rows = store_summaries(store, {"promoter": ds})
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "kmer_logreg" and row["dataset"] == "promoter"
    assert row["n_seeds"] == 3
    assert row["n_samples"] == 40
    assert row["auroc_ci95"] is not None and row["auroc_ci95"] >= 0.0
    # The same aggregate must be reproducible from the runs table alone.
    again = store.recompute_summaries()
    assert again[0]["auroc_mean"] == pytest.approx(row["auroc_mean"])
    assert again[0]["auroc_ci95"] == pytest.approx(row["auroc_ci95"])


def test_clear_then_matrix_keeps_run_ids_consistent(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    store.save_run(model="numpy_cnn", dataset="splice", seed=0, auroc=0.5, auprc=0.5,
                   n_params=273, seconds=0.1, cmd="cmd", folds=[{"fold": 0, "auroc": 0.5}])
    store.clear()
    assert store.count_runs() == 0
    fresh = store.save_run(model="numpy_cnn", dataset="splice", seed=0, auroc=0.7, auprc=0.6,
                           n_params=273, seconds=0.1, cmd="cmd", folds=[{"fold": 0, "auroc": 0.7}])
    assert store.count_runs() == 1
    assert store.run_detail(fresh)["auroc"] == pytest.approx(0.7)
