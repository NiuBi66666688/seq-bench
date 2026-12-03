"""Command line entry point.

    python -m bench.run --matrix                     # every registered model x dataset x 3 seeds
    python -m bench.run --matrix --models kmer_logreg,my_model
    python -m bench.run --matrix --models my_model --import my_package.models
    python -m bench.run --one --model cnn --dataset promoter --seed 0
    python -m bench.run --show                       # print the stored leaderboard

Names come from the seqbench registry (`seqbench.list_models()` /
`seqbench.list_datasets()`), not from a hard-coded tuple: a model registered by
a third-party module is runnable here as soon as that module has been imported
(`--import`), or automatically if the package ships a `seqbench.models` entry
point. `--help` prints the current registry contents.

--matrix clears the database first (runs and the derived `summaries` table), so
the README table can never mix runs from two different dataset versions. Pass
--no-clear to keep previous rows.

After the runs, every (model, dataset) cell is aggregated into `summaries`:
mean AUROC / AUPRC over the seeds plus the 95% interval half-width
1.96 * sd / sqrt(n). Every run row stores the exact command that reproduces it,
so a number in the README can be traced back to a single invocation.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import seqbench
from seqbench import api as sb_api

from .evaluate import cross_validate
from .stats import summarize_runs
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "bench.db"


def _save(store: Store, cv, cmd: str) -> int:
    return store.save_run(
        model=cv.model,
        dataset=cv.dataset,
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


def store_summaries(store: Store, datasets: dict) -> list[dict]:
    """Aggregate every (model, dataset) cell and persist it in `summaries`."""
    sizes = {name: len(ds) for name, ds in datasets.items()}
    for summary in summarize_runs(store.leaderboard()):
        row = summary.as_row()
        row["n_samples"] = sizes.get(summary.dataset, 0)
        store.save_summary(row)
    return store.summaries()


def _print_dataset(name: str, ds) -> None:
    print(f"dataset {name:9s} kind={ds.kind:18s} n={len(ds):4d} pos={ds.n_pos:3d} neg={ds.n_neg:3d}")


def run_matrix(
    db: Path,
    folds: int,
    seeds: int,
    clear: bool = True,
    splice_n: int | None = None,
    models: list[str] | None = None,
    datasets: list[str] | None = None,
) -> int:
    """Run the matrix through the public API and print the same summary as before."""
    if clear:
        print(f"cleared {db} (runs + summaries)")
    result = sb_api.run_matrix(
        models=models,
        datasets=datasets,
        seeds=tuple(range(int(seeds))),
        db=db,
        folds=folds,
        clear=clear,
        progress=print,
        on_dataset=_print_dataset,
        splice_n=splice_n,
    )
    print(f"\ntotal wall time: {result.seconds:.1f}s over {len(result.runs)} runs (db={result.db})")
    print_leaderboard(Store(result.db))
    print_summaries(Store(result.db))
    return 0


def run_one(
    db: Path, model: str, dataset: str, seed: int, folds: int, splice_n: int | None = None
) -> int:
    canonical = sb_api.canonical_model_name(model)
    seqbench.registry.model_spec(canonical)   # clear error before any work
    seqbench.registry.dataset_spec(dataset)
    ds = sb_api.load_dataset(dataset, splice_n=splice_n)
    cv = cross_validate(canonical, ds, seed=seed, n_splits=folds)
    cmd = sb_api.repro_command(cv.model, dataset, seed, folds, splice_n)
    store = Store(db).init()
    run_id = _save(store, cv, cmd)
    print(cv.summary())
    print(f"fold AUROC: {[round(f.auroc, 4) for f in cv.folds]}")
    print(
        "buckets:    "
        f"{[(b['bucket'], round(b['auroc'], 4) if b['auroc'] == b['auroc'] else None) for b in cv.buckets]}"
    )
    print(f"confusion:  {cv.confusion}")
    print(f"stored as run {run_id} in {db}")
    return 0


def print_summaries(store: Store) -> None:
    """Across-seed mean +/- 95% interval, straight from the summaries table."""
    rows = store.summaries()
    if not rows:
        return
    print()
    print(sb_api.format_summaries(rows))


def print_leaderboard(store: Store) -> None:
    rows = store.leaderboard()
    if not rows:
        print("no runs stored yet; run --matrix first")
        return
    w_model = max([12] + [len(str(row["model"])) for row in rows])
    w_dataset = max([9] + [len(str(row["dataset"])) for row in rows])
    header = (
        f"{'id':>3}  {'model':{w_model}s}  {'dataset':{w_dataset}s}  {'seed':>4}  "
        f"{'AUROC':>6}  {'AUPRC':>6}  {'params':>6}  {'secs':>6}  folds"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['id']:>3}  {r['model']:{w_model}s}  {r['dataset']:{w_dataset}s}  {r['seed']:>4}  "
            f"{r['auroc']:.4f}  {r['auprc']:.4f}  {r['n_params']:>6}  {r['seconds']:>6.2f}  {r['n_folds']}"
        )


def build_parser() -> argparse.ArgumentParser:
    models = ", ".join(seqbench.list_models()) or "(none registered)"
    datasets = ", ".join(seqbench.list_datasets()) or "(none registered)"
    parser = argparse.ArgumentParser(
        prog="python -m bench.run",
        description="seq-bench runner",
        epilog=f"registered models: {models}\nregistered datasets: {datasets}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--matrix", action="store_true", help="run the model x dataset x seed matrix")
    parser.add_argument("--one", action="store_true", help="run a single (model, dataset, seed)")
    parser.add_argument("--model", default=None, help="model for --one (any registered name)")
    parser.add_argument("--dataset", default=None, help="dataset for --one (any registered name)")
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated model names for --matrix (default: every registered model)",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="comma-separated dataset names for --matrix (default: every registered dataset)",
    )
    parser.add_argument(
        "--import",
        dest="import_modules",
        action="append",
        default=[],
        metavar="MODULE",
        help="import MODULE before resolving names, e.g. --import examples.custom_model (repeatable)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for --one")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds for --matrix")
    parser.add_argument("--folds", type=int, default=5, help="number of CV folds")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file (default: bench.db)")
    parser.add_argument("--show", action="store_true", help="print the stored leaderboard")
    parser.add_argument("--no-clear", action="store_true", help="keep existing rows before --matrix")
    parser.add_argument(
        "--splice-n",
        type=int,
        default=None,
        help="ablation only: use an n-record stratified splice subset instead of the full 2990",
    )
    return parser


def _split_names(raw: str | None) -> list[str]:
    return [part.strip() for part in (raw or "").split(",") if part.strip()]


def _check_names(parser: argparse.ArgumentParser, models, datasets) -> None:
    """Fail with the registry's own message (including a 'did you mean' hint)."""
    for name in models or []:
        try:
            seqbench.registry.model_spec(sb_api.canonical_model_name(name))
        except seqbench.UnknownModelError as exc:
            parser.error(str(exc))
    for name in datasets or []:
        try:
            seqbench.registry.dataset_spec(name)
        except seqbench.UnknownDatasetError as exc:
            parser.error(str(exc))


def _import_modules(parser: argparse.ArgumentParser, specs) -> None:
    for raw in specs or []:
        for module in _split_names(raw):
            try:
                importlib.import_module(module)
            except Exception as exc:
                parser.error(f"cannot import {module!r}: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _import_modules(parser, args.import_modules)
    seqbench.registry.load_entry_points()
    models = _split_names(args.models)
    datasets = _split_names(args.datasets)

    db = Path(args.db)
    if args.matrix:
        _check_names(parser, models, datasets)
        return run_matrix(
            db,
            folds=args.folds,
            seeds=args.seeds,
            clear=not args.no_clear,
            splice_n=args.splice_n,
            models=models or None,
            datasets=datasets or None,
        )
    if args.one:
        if not args.model or not args.dataset:
            parser.error("--one requires --model and --dataset")
        _check_names(parser, [args.model], [args.dataset])
        return run_one(db, args.model, args.dataset, args.seed, args.folds,
                       splice_n=args.splice_n)
    if args.show:
        store = Store(db).init()
        print_leaderboard(store)
        if store.count_summaries() == 0 and store.count_runs():
            store.recompute_summaries()
        print_summaries(store)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
