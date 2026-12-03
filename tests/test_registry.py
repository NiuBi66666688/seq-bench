"""Third-party registration: the facade, the registry and the CLI.

These tests are the acceptance test for "a stranger can plug in": a model and a
dataset that live nowhere in `bench/` must be runnable by name, land in SQLite,
and be visible to the CLI. The autouse fixture restores both registries so the
tests cannot leak entries into each other or into `--matrix` defaults.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

import bench.run as bench_run
import seqbench
from bench.data import synthesize_promoters
from bench.store import Store
from seqbench import registry

ROOT = Path(__file__).resolve().parents[1]
STATE: dict = {}


class _GcModel:
    """One-parameter toy: score = GC fraction of the sequence."""

    def __init__(self) -> None:
        self.n_params = 1

    def fit(self, X, y):
        self.n_params = 1
        return self

    def predict_proba(self, X):
        return np.asarray(
            [(seq.count("G") + seq.count("C")) / max(len(seq), 1) for seq in X],
            dtype=np.float64,
        )


def _fit(X, y):
    STATE["model"] = _GcModel().fit(X, y)
    return None  # None -> the registered predict_proba below is used


def _predict_proba(X):
    return STATE["model"].predict_proba(X)


def _toy_loader(seed=0):
    """40 sequences, 20 GC-rich positives vs 20 AT-rich negatives."""
    rng = np.random.default_rng(seed)
    seqs: list[str] = []
    labels: list[int] = []
    for label, gc in ((1, 0.8), (0, 0.2)):
        probs = [(1.0 - gc) / 2, gc / 2, gc / 2, (1.0 - gc) / 2]
        for _ in range(20):
            seqs.append("".join(rng.choice(list("ACGT"), size=24, p=probs)))
            labels.append(label)
    return seqs, labels


def _register_toy() -> None:
    seqbench.register_model("gc_model", _fit, _predict_proba, n_params=1)
    seqbench.register_dataset("toy_gc", _toy_loader, kind="synthetic")


@pytest.fixture(autouse=True)
def _isolate_registry():
    before = registry.snapshot()
    yield
    registry.restore(before)
    STATE.clear()


def test_public_api_shape():
    """The acceptance numbers: the documented signature is the shipped one."""
    matrix = inspect.signature(seqbench.run_matrix)
    assert list(matrix.parameters)[:3] == ["models", "datasets", "seeds"]
    assert matrix.parameters["models"].default is None
    assert matrix.parameters["datasets"].default is None
    assert matrix.parameters["seeds"].default == (0, 1, 2)

    model = inspect.signature(seqbench.register_model)
    assert list(model.parameters)[:4] == ["name", "fit", "predict_proba", "n_params"]
    assert model.parameters["n_params"].default is None

    dataset = inspect.signature(seqbench.register_dataset)
    assert list(dataset.parameters)[:3] == ["name", "loader", "kind"]
    assert dataset.parameters["kind"].default == "real"

    assert callable(seqbench.list_models) and callable(seqbench.list_datasets)


def test_builtins_are_registered_on_import():
    assert {"kmer_logreg", "numpy_cnn"} <= set(seqbench.list_models())
    assert {"promoter", "splice"} <= set(seqbench.list_datasets())
    assert registry.dataset_kind("promoter") == "synthetic"
    assert registry.dataset_kind("splice") == "real"


def test_registered_pair_runs_matrix_and_lands_in_sqlite(tmp_path):
    _register_toy()
    db = tmp_path / "registry.db"
    result = seqbench.run_matrix(
        models=["gc_model"], datasets=["toy_gc"], seeds=(0, 1), folds=2, db=db
    )

    assert len(result) == 2 and len(result.runs) == 2
    assert result.db == db
    store = Store(db)
    rows = store.leaderboard()
    assert len(rows) == 2
    assert {row["model"] for row in rows} == {"gc_model"}
    assert {row["dataset"] for row in rows} == {"toy_gc"}
    assert all(row["n_params"] == 1 for row in rows)
    assert all(row["auroc"] > 0.8 for row in rows)  # GC is separable by construction
    assert all(row["cmd"].startswith("python -m bench.run --one") for row in rows)

    summaries = store.summaries()
    assert len(summaries) == 1
    assert summaries[0]["n_seeds"] == 2
    assert summaries[0]["n_samples"] == 40
    assert summaries[0]["auroc_mean"] > 0.8


def test_fit_may_return_the_fitted_object(tmp_path):
    """The other registration style: fit returns an object with predict_proba."""

    def fit_returning(X, y):
        return _GcModel().fit(X, y)

    def never_called(X):
        raise AssertionError("registered predict_proba must not run when fit returned a model")

    _register_toy()
    seqbench.register_model("gc_state_model", fit_returning, never_called, n_params=1)
    result = seqbench.run_matrix(
        models=["gc_state_model"], datasets=["toy_gc"], seeds=(0,), folds=2, db=tmp_path / "s.db"
    )
    assert result.runs[0]["auroc"] > 0.8


def test_unknown_names_fail_before_the_database_is_touched(tmp_path):
    _register_toy()
    db = tmp_path / "never.db"

    with pytest.raises(seqbench.UnknownModelError) as excinfo:
        seqbench.run_matrix(models=["gc_modle"], datasets=["toy_gc"], db=db)
    message = str(excinfo.value)
    assert "gc_modle" in message
    assert "did you mean 'gc_model'" in message
    assert not db.exists(), "a typo must not create or clear the database"

    with pytest.raises(seqbench.UnknownDatasetError) as excinfo:
        seqbench.run_matrix(models=["gc_model"], datasets=["promoter_x"], db=db)
    assert "promoter_x" in str(excinfo.value)
    assert "promoter" in str(excinfo.value)
    assert not db.exists()


def test_loader_forms_are_normalised():
    seqbench.register_dataset(
        "pair_ds", lambda: (["ACGT"] * 10 + ["TGCA"] * 10, [1] * 10 + [0] * 10), kind="synthetic"
    )
    ds = registry.load_dataset("pair_ds")
    assert (ds.name, ds.kind, len(ds)) == ("pair_ds", "synthetic", 20)

    seqbench.register_dataset(
        "renamed_toy", lambda seed=0: synthesize_promoters(n=40, seed=3), kind="synthetic"
    )
    renamed = registry.load_dataset("renamed_toy", seed=0)
    assert renamed.name == "renamed_toy"
    assert renamed.kind == "synthetic"
    assert len(renamed) == 40


def test_registration_validation():
    with pytest.raises(TypeError):
        seqbench.register_model("bad_model", fit=lambda X, y: None)
    with pytest.raises(TypeError):
        seqbench.register_dataset("bad_loader", loader=None)
    with pytest.raises(ValueError):
        seqbench.register_dataset("bad_kind", lambda: (["A"], [1]), kind="semi-real")
    with pytest.raises(ValueError):
        seqbench.register_model("   ", lambda X, y: None, lambda X: X)
    with pytest.raises(seqbench.SeqBenchError):
        # `kmer` is a CLI alias for kmer_logreg; shadowing it would be silent.
        seqbench.register_model("kmer", _fit, _predict_proba)


def test_cli_one_accepts_a_registered_model(tmp_path, capsys):
    _register_toy()
    db = tmp_path / "cli.db"
    rc = bench_run.main(
        ["--one", "--model", "gc_model", "--dataset", "toy_gc", "--folds", "2", "--db", str(db)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "stored as run 1" in out
    assert Store(db).count_runs() == 1


def test_cli_matrix_models_flag_reads_the_registry(tmp_path, capsys):
    _register_toy()
    db = tmp_path / "cli_matrix.db"
    rc = bench_run.main(
        [
            "--matrix", "--models", "gc_model", "--datasets", "toy_gc",
            "--seeds", "2", "--folds", "2", "--db", str(db),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "gc_model" in out and "toy_gc" in out
    store = Store(db)
    assert store.count_runs() == 2
    assert store.count_summaries() == 1


def test_cli_rejects_an_unregistered_name_with_a_clear_message(tmp_path, capsys):
    db = tmp_path / "x.db"
    with pytest.raises(SystemExit) as excinfo:
        bench_run.main(
            ["--one", "--model", "ghost_model", "--dataset", "promoter", "--db", str(db)]
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "unknown model 'ghost_model'" in err
    assert "kmer_logreg" in err
    assert not db.exists()


def test_entry_points_are_loaded(monkeypatch):
    class FakeEntryPoint:
        name = "fake_plugin"

        def __init__(self):
            self.loaded = False

        def load(self):
            self.loaded = True

    class FakeEntryPoints:
        def __init__(self, items):
            self.items = items

        def select(self, group):
            assert group == registry.ENTRY_POINT_GROUP
            return self.items

    entry_point = FakeEntryPoint()
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda: FakeEntryPoints([entry_point])
    )
    assert registry.load_entry_points() == ["fake_plugin"]
    assert entry_point.loaded is True


def test_example_module_registers_and_runs(tmp_path):
    path = ROOT / "examples" / "custom_model.py"
    spec = importlib.util.spec_from_file_location("seqbench_example_custom_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # registers; __main__ block is guarded

    assert "char_freq_logreg" in seqbench.list_models()
    result = seqbench.run_matrix(
        models=["char_freq_logreg"], datasets=["promoter"], seeds=(0,), folds=3,
        db=tmp_path / "example.db",
    )
    assert len(result.runs) == 1
    assert 0.0 < result.runs[0]["auroc"] <= 1.0
