"""The public workflow: run a CV matrix over registered models and datasets.

`run_matrix` is the only function a newcomer needs: it loads every dataset once,
runs stratified k-fold CV for every (model, dataset, seed) cell, writes one row
per run plus the derived mean +/- 95% interval row, and returns the rows it
wrote. `python -m bench.run --matrix` is a thin wrapper around it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from bench.evaluate import cross_validate
from bench.models import MODEL_ALIASES
from bench.stats import summarize_runs
from bench.store import Store

from . import registry


def default_db() -> Path:
    """Where runs go when the caller passes no `db`: $SEQBENCH_DB or ./bench.db."""
    env = os.environ.get("SEQBENCH_DB")
    return Path(env) if env else Path.cwd() / "bench.db"


def canonical_model_name(name: str) -> str:
    """Apply the legacy CLI aliases (`kmer` -> `kmer_logreg`, `cnn` -> `numpy_cnn`)."""
    return MODEL_ALIASES.get(str(name).strip(), str(name).strip())


def load_dataset(name: str, splice_n: int | None = None):
    """Load one registered dataset; `splice_n` keeps the old subset ablation."""
    if name == "splice" and splice_n:
        from bench.data import load_splice

        return load_splice(n=int(splice_n), seed=0)
    return registry.load_dataset(name, seed=0)


@dataclass
class MatrixResult:
    """Everything one matrix run produced, in memory and on disk."""

    db: Path
    runs: list[dict] = field(default_factory=list)
    summaries: list[dict] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    seeds: tuple[int, ...] = ()
    folds: int = 5
    seconds: float = 0.0

    def __len__(self) -> int:
        return len(self.runs)

    def __str__(self) -> str:
        head = (
            f"seq-bench matrix: {len(self.models)} model(s) x {len(self.datasets)} dataset(s) "
            f"x {len(self.seeds)} seed(s), {self.folds}-fold, {self.seconds:.1f}s, "
            f"{len(self.runs)} runs -> {self.db}"
        )
        return head if not self.summaries else head + "\n" + format_summaries(self.summaries)


def format_summaries(rows: Sequence[dict]) -> str:
    """The across-seed table; shared by the API result, the CLI and the README."""
    rows = list(rows)
    if not rows:
        return "no summaries stored yet"
    w_model = max([12] + [len(str(row["model"])) for row in rows])
    w_dataset = max([9] + [len(str(row["dataset"])) for row in rows])
    header = (
        f"{'model':{w_model}s}  {'dataset':{w_dataset}s}  {'seeds':>5}  {'n':>5}  "
        f"{'AUROC mean':>10}  {'+/-95%':>7}  {'AUPRC mean':>10}  {'+/-95%':>7}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        auroc_ci = row["auroc_ci95"]
        auprc_ci = row["auprc_ci95"]
        lines.append(
            f"{str(row['model']):{w_model}s}  {str(row['dataset']):{w_dataset}s}  {row['n_seeds']:>5}  "
            f"{row['n_samples']:>5}  {row['auroc_mean']:>10.4f}  "
            f"{('n/a' if auroc_ci is None else f'{auroc_ci:.4f}'):>7}  "
            f"{row['auprc_mean']:>10.4f}  "
            f"{('n/a' if auprc_ci is None else f'{auprc_ci:.4f}'):>7}"
        )
    return "\n".join(lines)


def run_matrix(
    models: Sequence[str] | str | None = None,
    datasets: Sequence[str] | str | None = None,
    seeds: Sequence[int] | int = (0, 1, 2),
    *,
    db: str | Path | None = None,
    folds: int = 5,
    clear: bool = False,
    progress: Callable[[str], None] | None = None,
    on_dataset: Callable[[str, object], None] | None = None,
    splice_n: int | None = None,
) -> MatrixResult:
    """Run every (model x dataset x seed) cell, store it, and return the rows.

    `models`/`datasets` accept a name, a comma-separated string, or a sequence;
    None means "everything registered". Unknown names raise
    `seqbench.UnknownModelError` / `seqbench.UnknownDatasetError` *before* the
    database is opened or cleared, so a typo cannot destroy previous results.
    """
    model_names = _as_names(models) or registry.list_models()
    dataset_names = _as_names(datasets) or registry.list_datasets()
    seed_list = _as_seeds(seeds)
    folds = int(folds)

    if not model_names:
        raise registry.SeqBenchError("no models registered; call seqbench.register_model(...) first")
    if not dataset_names:
        raise registry.SeqBenchError("no datasets registered; call seqbench.register_dataset(...) first")
    if folds < 2:
        raise ValueError("folds must be >= 2")
    for name in model_names:
        registry.model_spec(canonical_model_name(name))
    for name in dataset_names:
        registry.dataset_spec(name)

    store_path = Path(db) if db is not None else default_db()
    loaded = {}
    for name in dataset_names:
        dataset = load_dataset(name, splice_n=splice_n)
        loaded[name] = dataset
        if on_dataset is not None:
            on_dataset(name, dataset)

    store = Store(store_path).init()
    if clear:
        store.clear()

    started = perf_counter()
    runs: list[dict] = []
    total = len(loaded) * len(model_names) * len(seed_list)
    index = 0
    for dataset_name, dataset in loaded.items():
        for raw_model in model_names:
            model_name = canonical_model_name(raw_model)
            for seed in seed_list:
                index += 1
                cv = cross_validate(model_name, dataset, seed=seed, n_splits=folds)
                cmd = repro_command(model_name, dataset_name, seed, folds, splice_n)
                run_id = store.save_run(
                    model=cv.model,
                    dataset=dataset_name,
                    seed=cv.seed,
                    auroc=cv.auroc,
                    auprc=cv.auprc,
                    n_params=cv.n_params,
                    seconds=cv.seconds,
                    cmd=cmd,
                    folds=[{"fold": f.fold, "auroc": f.auroc} for f in cv.folds],
                    buckets=cv.buckets,
                    confusion=cv.confusion,
                )
                row = {
                    "id": run_id,
                    "model": cv.model,
                    "dataset": dataset_name,
                    "seed": int(seed),
                    "auroc": cv.auroc,
                    "auprc": cv.auprc,
                    "n_params": cv.n_params,
                    "seconds": cv.seconds,
                    "cmd": cmd,
                }
                runs.append(row)
                if progress is not None:
                    progress(
                        f"[{index:02d}/{total}] {cv.model:12s} {dataset_name:9s} seed={seed} "
                        f"AUROC={cv.auroc:.4f} AUPRC={cv.auprc:.4f} "
                        f"params={cv.n_params:4d} {cv.seconds:5.2f}s -> run {run_id}"
                    )
    elapsed = perf_counter() - started

    sizes = {name: len(dataset) for name, dataset in loaded.items()}
    _refresh_summaries(store, sizes)
    return MatrixResult(
        db=store_path,
        runs=runs,
        summaries=store.summaries(),
        models=[canonical_model_name(name) for name in model_names],
        datasets=list(loaded),
        seeds=seed_list,
        folds=folds,
        seconds=elapsed,
    )


def repro_command(
    model: str, dataset: str, seed: int, folds: int, splice_n: int | None = None
) -> str:
    """The exact CLI invocation that reproduces one stored run row."""
    spec = registry.model_spec(canonical_model_name(model))
    parts = [
        "python", "-m", "bench.run", "--one",
        "--model", spec.name, "--dataset", dataset,
        "--seed", str(int(seed)), "--folds", str(int(folds)),
    ]
    if spec.module and spec.module != "__main__" and not spec.module.startswith("seqbench."):
        parts += ["--import", spec.module]
    if splice_n and dataset == "splice":
        parts += ["--splice-n", str(int(splice_n))]
    return " ".join(parts)


def _refresh_summaries(store: Store, sizes: dict[str, int]) -> None:
    """Recompute the derived table, keeping n_samples for datasets not in this run."""
    previous = {(row["model"], row["dataset"]): row for row in store.summaries()}
    for summary in summarize_runs(store.leaderboard()):
        row = summary.as_row()
        if row["dataset"] in sizes:
            row["n_samples"] = int(sizes[row["dataset"]])
        elif not row["n_samples"]:
            prior = previous.get((row["model"], row["dataset"])) or {}
            row["n_samples"] = int(prior.get("n_samples") or 0)
        store.save_summary(row)


def _as_names(value: Sequence[str] | str | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _as_seeds(seeds: Sequence[int] | int) -> tuple[int, ...]:
    if isinstance(seeds, int):
        return tuple(range(int(seeds)))
    out = tuple(int(seed) for seed in seeds)
    if not out:
        raise ValueError("seeds must not be empty")
    return out
