import math

import pytest

from bench.store import Store


def _save(store: Store, model="kmer_logreg", dataset="promoter", seed=0,
          auroc_value=0.9, fold_auroc=0.88):
    return store.save_run(
        model=model,
        dataset=dataset,
        seed=seed,
        auroc=auroc_value,
        auprc=0.85,
        n_params=341,
        seconds=0.5,
        cmd="python -m bench.run --one --model kmer --dataset promoter --seed 0",
        folds=[{"fold": i, "auroc": fold_auroc + i * 0.01} for i in range(5)],
        buckets=[{"bucket": "<=160", "auroc": 0.9, "n": 10},
                 {"bucket": "161-200", "auroc": float("nan"), "n": 4}],
        confusion={"tp": 5, "fp": 1, "tn": 4, "fn": 0},
    )


def test_required_schema_columns_exist(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    import sqlite3

    with sqlite3.connect(tmp_path / "bench.db") as con:
        runs = {row[1] for row in con.execute("PRAGMA table_info(runs)")}
        folds = {row[1] for row in con.execute("PRAGMA table_info(folds)")}
        summaries = {row[1] for row in con.execute("PRAGMA table_info(summaries)")}
    assert {"model", "dataset", "seed", "auroc", "auprc", "n_params", "seconds", "cmd", "created_at"} <= runs
    assert {"run_id", "fold", "auroc"} <= folds
    assert {"model", "dataset", "n_seeds", "auroc_mean", "auroc_sd", "auroc_ci95",
            "auprc_mean", "auprc_sd", "auprc_ci95", "n_params", "n_samples"} <= summaries


def test_roundtrip_and_leaderboard_order(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    _save(store, seed=0, auroc_value=0.80)
    _save(store, model="numpy_cnn", seed=1, auroc_value=0.95)
    rows = store.leaderboard()
    assert len(rows) == 2
    assert rows[0]["model"] == "numpy_cnn"
    assert rows[0]["n_folds"] == 5
    detail = store.run_detail(rows[0]["id"])
    assert len(detail["folds"]) == 5
    assert detail["folds"][0]["fold"] == 0
    assert detail["confusion"]["tp"] == 5


def test_upsert_replaces_previous_run(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    first = _save(store, seed=0, auroc_value=0.7)
    second = _save(store, seed=0, auroc_value=0.9)
    assert first != second
    assert store.count_runs() == 1
    assert store.run_detail(first) is None
    assert store.run_detail(second)["auroc"] == pytest.approx(0.9)


def test_nan_fold_is_stored_as_null(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    run_id = store.save_run(
        model="kmer_logreg", dataset="promoter", seed=0, auroc=0.5, auprc=0.5,
        n_params=341, seconds=0.1, cmd="cmd", folds=[{"fold": 0, "auroc": float("nan")}],
    )
    detail = store.run_detail(run_id)
    assert detail["folds"][0]["auroc"] is None


def test_clear_removes_runs_and_children(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    run_id = _save(store)
    store.recompute_summaries()
    assert store.count_summaries() == 1
    store.clear()
    assert store.count_runs() == 0
    assert store.count_summaries() == 0
    assert store.run_detail(run_id) is None


def _summary(model="numpy_cnn", dataset="splice", mean=0.8, ci=0.02, n_samples=2990):
    return {
        "model": model, "dataset": dataset, "n_seeds": 3,
        "auroc_mean": mean, "auroc_sd": 0.018, "auroc_ci95": ci,
        "auprc_mean": mean - 0.05, "auprc_sd": 0.017, "auprc_ci95": ci,
        "n_params": 273, "n_samples": n_samples,
    }


def test_summary_upsert_and_ordering(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    store.save_summary(_summary("kmer_logreg", "splice", mean=0.74))
    store.save_summary(_summary("numpy_cnn", "splice", mean=0.81))
    store.save_summary(_summary("numpy_cnn", "promoter", mean=0.96))
    store.save_summary(_summary("numpy_cnn", "splice", mean=0.83))  # same key: replace
    rows = store.summaries()
    assert [(r["dataset"], r["model"], r["auroc_mean"]) for r in rows] == [
        ("promoter", "numpy_cnn", 0.96),
        ("splice", "numpy_cnn", 0.83),
        ("splice", "kmer_logreg", 0.74),
    ]
    assert store.count_summaries() == 3
    assert rows[1]["auroc_ci95"] == pytest.approx(0.02)


def test_recompute_summaries_from_runs_keeps_sample_count(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    for seed, value in enumerate([0.70, 0.72, 0.74]):
        _save(store, model="numpy_cnn", dataset="splice", seed=seed, auroc_value=value)
    store.save_summary(_summary(n_samples=2990))
    rows = store.recompute_summaries()
    assert len(rows) == 1
    row = rows[0]
    assert row["auroc_mean"] == pytest.approx(0.72)
    assert row["auroc_ci95"] == pytest.approx(1.96 * 0.02 / 3 ** 0.5)
    assert row["n_seeds"] == 3
    assert row["n_params"] == 341  # whatever the run rows carry, not the summary input
    assert row["n_samples"] == 2990  # carried over: the runs schema has no sample count
