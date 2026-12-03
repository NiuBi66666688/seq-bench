import pytest

pytest.importorskip("matplotlib")  # figures are optional; the benchmark is not

from bench.plots import collect, plot_model_compare, plot_seed_variance  # noqa: E402
from bench.store import Store  # noqa: E402

SEEDS = {
    "promoter": {"kmer_logreg": (0.87, 0.85, 0.86), "numpy_cnn": (0.94, 0.96, 0.99)},
    "splice": {"kmer_logreg": (0.74, 0.75, 0.73), "numpy_cnn": (0.72, 0.73, 0.75)},
}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture()
def db(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    for dataset, per_model in SEEDS.items():
        for model, values in per_model.items():
            for seed, value in enumerate(values):
                store.save_run(
                    model=model, dataset=dataset, seed=seed, auroc=value,
                    auprc=value - 0.02, n_params=341 if model == "kmer_logreg" else 273,
                    seconds=0.1, cmd="cmd",
                    folds=[{"fold": i, "auroc": value} for i in range(5)],
                )
    store.recompute_summaries()
    return tmp_path / "bench.db"


def test_collect_reads_seeds_mean_and_ci(db):
    cells = collect(db)
    assert set(cells) == {
        ("kmer_logreg", "promoter"),
        ("numpy_cnn", "promoter"),
        ("kmer_logreg", "splice"),
        ("numpy_cnn", "splice"),
    }
    cnn = cells[("numpy_cnn", "splice")]
    assert cnn["mean"] == pytest.approx((0.72 + 0.73 + 0.75) / 3)
    assert cnn["span"] == pytest.approx(0.03)
    assert cnn["ci"] > 0
    assert [t[0] for t in cnn["seeds"]] == [0, 1, 2]  # seeds are sorted


def test_collect_without_summaries_derives_the_same_numbers(tmp_path):
    store = Store(tmp_path / "bench.db").init()
    for seed, value in enumerate([0.70, 0.73, 0.76]):
        store.save_run(model="numpy_cnn", dataset="splice", seed=seed, auroc=value,
                       auprc=value, n_params=273, seconds=0.1, cmd="cmd",
                       folds=[{"fold": 0, "auroc": value}])
    cells = collect(tmp_path / "bench.db")  # summaries deliberately not built
    assert cells[("numpy_cnn", "splice")]["mean"] == pytest.approx(0.73)
    assert cells[("numpy_cnn", "splice")]["ci"] == pytest.approx(1.96 * 0.03 / 3 ** 0.5)


def test_both_figures_are_written_as_png(db, tmp_path):
    cells = collect(db)
    first = plot_model_compare(cells, tmp_path / "model_compare.png")
    second = plot_seed_variance(cells, tmp_path / "seed_variance.png")
    for path in (first, second):
        data = path.read_bytes()
        assert data[:8] == PNG_MAGIC
        assert len(data) > 8_000
        assert path.stat().st_size > 8_000
