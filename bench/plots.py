"""Regenerate the README figures from SQLite.

    python -m bench.plots                     # -> assets/model_compare.png, assets/seed_variance.png
    python -m bench.plots --db bench.db --out assets

Both figures are drawn from the same rows the README table quotes: the per-seed
runs table for the dots and the summaries table for the mean / 95% interval.
Nothing is hand-typed into the plots, so re-running --matrix and then this
module cannot leave a stale figure behind.

matplotlib is only needed for this module (Agg backend, no GUI); the benchmark
itself still runs on numpy + scikit-learn alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: CI and Windows both work without a display

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
from matplotlib.patches import Rectangle  # noqa: E402

from .stats import interval  # noqa: E402
from .store import Store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DEFAULT_DB = ROOT / "bench.db"

MODEL_LABELS = {
    "kmer_logreg": "k-mer + logistic",
    "numpy_cnn": "1D CNN (273 params)",
}
DATASET_LABELS = {
    "promoter": "promoter · synthetic",
    "splice": "splice · real (UCI)",
}
COLORS = {
    "kmer_logreg": "#3f6fa8",
    "numpy_cnn": "#c25b4e",
}
INK = "#1b1b1b"
SEED_JITTER = (-0.07, 0.0, 0.07)


def collect(db: Path) -> dict:
    """{(model, dataset): {...}} with the per-seed points and the CI."""
    store = Store(db).init()
    runs = store.leaderboard()
    if not runs:
        return {}
    stored = {(s["model"], s["dataset"]): s for s in store.summaries()}

    cells: dict[tuple[str, str], dict] = {}
    for row in runs:
        key = (str(row["model"]), str(row["dataset"]))
        cell = cells.setdefault(key, {"seeds": [], "n_params": int(row["n_params"])})
        cell["seeds"].append((int(row["seed"]), float(row["auroc"]), float(row["auprc"])))
    for key, cell in cells.items():
        cell["seeds"].sort(key=lambda t: t[0])
        aurocs = [t[1] for t in cell["seeds"]]
        agg = interval(aurocs)
        row = stored.get(key)
        if row:
            cell["mean"] = float(row["auroc_mean"])
            cell["ci"] = float(row["auroc_ci95"] or 0.0)
            cell["n_seeds"] = int(row["n_seeds"])
            cell["n_samples"] = int(row["n_samples"])
        else:  # summaries not built yet: derive the same numbers on the fly
            cell["mean"] = agg.mean
            cell["ci"] = agg.ci95 or 0.0
            cell["n_seeds"] = agg.n
            cell["n_samples"] = 0
        cell["span"] = max(aurocs) - min(aurocs)
        cell["auprc_mean"] = sum(t[2] for t in cell["seeds"]) / len(cell["seeds"])
    return cells


def _models(cells) -> list[str]:
    known = [m for m in MODEL_LABELS if any(key[0] == m for key in cells)]
    extra = sorted({key[0] for key in cells} - set(known))
    return known + extra


def _datasets(cells) -> list[str]:
    known = [d for d in DATASET_LABELS if any(key[1] == d for key in cells)]
    extra = sorted({key[1] for key in cells} - set(known))
    return known + extra


def _label(kind: str, name: str) -> str:
    table = MODEL_LABELS if kind == "model" else DATASET_LABELS
    return table.get(name, name)


def _ylim(cells, dataset: str | None = None, pad: float = 0.18) -> tuple[float, float]:
    """Data-driven y range; `dataset` restricts it to one panel's cells."""
    lows, highs = [], []
    for (_, name), cell in cells.items():
        if dataset is not None and name != dataset:
            continue
        lows.append(min(t[1] for t in cell["seeds"]))
        highs.append(max(t[1] for t in cell["seeds"]))
        lows.append(cell["mean"] - cell["ci"])
        highs.append(cell["mean"] + cell["ci"])
    if not lows:
        return 0.0, 1.0
    lo, hi = min(lows), max(highs)
    span = max(hi - lo, 0.05)
    return max(0.0, lo - pad * span), min(1.04, hi + pad * span)


def _style(ax) -> None:
    ax.grid(axis="y", color="#cccccc", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def plot_model_compare(cells: dict, path: Path | None = None, dpi: int = 160) -> Path:
    """Grouped bars: mean AUROC with the 95% interval as the error bar."""
    out = Path(path) if path else ASSETS / "model_compare.png"
    datasets, models = _datasets(cells), _models(cells)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.9 * len(datasets), 4.3),
                             sharey=True, squeeze=False)
    lo, hi = _ylim(cells)
    for ax, dataset in zip(axes[0], datasets):
        xs = list(range(len(models)))
        means = [cells.get((m, dataset), {"mean": 0.0})["mean"] for m in models]
        cis = [cells.get((m, dataset), {"ci": 0.0})["ci"] for m in models]
        bars = ax.bar(xs, means, width=0.56,
                      color=[COLORS.get(m, "#888888") for m in models],
                      edgecolor="white", linewidth=1.2,
                      yerr=cis, capsize=6,
                      error_kw={"ecolor": INK, "elinewidth": 1.3, "capthick": 1.3})
        for x, model in zip(xs, models):
            cell = cells.get((model, dataset))
            if not cell:
                continue
            for y in (t[1] for t in cell["seeds"]):
                ax.scatter([x], [y], s=22, color=INK, alpha=0.65, zorder=4, linewidths=0)
            top = cell["mean"] + cell["ci"]
            ax.annotate(f"{cell['mean']:.3f}\n±{cell['ci']:.3f}",
                        (x, top), textcoords="offset points", xytext=(0, 7),
                        ha="center", va="bottom", fontsize=8.5, color=INK)
        n = next((cells[(m, dataset)]["n_samples"] for m in models
                  if (m, dataset) in cells), 0)
        title = _label("dataset", dataset) + (f", n={n}" if n else "")
        ax.set_title(title, fontsize=10.5, color=INK, pad=10)
        ax.set_xticks(xs, [_label("model", m) for m in models], fontsize=9)
        ax.set_ylim(lo, hi)
        _style(ax)
    axes[0][0].set_ylabel("AUROC (pooled out-of-fold)", fontsize=9.5, color=INK)
    fig.suptitle("Synthetic vs. real: mean AUROC over 3 seeds, error bar = 95% CI",
                 fontsize=11.5, color=INK, y=1.02)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_seed_variance(cells: dict, path: Path | None = None, dpi: int = 160) -> Path:
    """Per-seed dots, mean line and the 95% interval band for every cell."""
    out = Path(path) if path else ASSETS / "seed_variance.png"
    datasets, models = _datasets(cells), _models(cells)
    # Each panel gets its own y range: on the real set every score sits inside
    # 0.72..0.76, and a shared axis would flatten the very spread this figure is
    # about. Absolute levels are compared in model_compare.png instead.
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.9 * len(datasets), 4.3),
                             sharey=False, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        xs = list(range(len(models)))
        lo, hi = _ylim(cells, dataset)
        for x, model in zip(xs, models):
            cell = cells.get((model, dataset))
            if not cell:
                continue
            color = COLORS.get(model, "#888888")
            values = [t[1] for t in cell["seeds"]]
            if cell["ci"]:
                ax.add_patch(Rectangle((x - 0.28, cell["mean"] - cell["ci"]), 0.56,
                                       2 * cell["ci"], color=color, alpha=0.20,
                                       linewidth=0, zorder=1))
            ax.hlines(cell["mean"], x - 0.28, x + 0.28, color=color, linewidth=2.0, zorder=3)
            offsets = SEED_JITTER[: len(values)]
            ax.scatter([x + off for off in offsets], values, s=58, color=color,
                       edgecolor="white", linewidth=0.9, zorder=4)
            # Label above the band, never on top of a seed dot.
            top = max(values + [cell["mean"] + cell["ci"]])
            ax.annotate(f"span {cell['span']:.3f}", (x, top),
                        textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(xs, [_label("model", m) for m in models], fontsize=9)
        ax.set_ylim(lo, hi)
        title = _label("dataset", dataset)
        ax.set_title(title, fontsize=10.5, color=INK, pad=10)
        _style(ax)
    axes[0][0].set_ylabel("AUROC per seed", fontsize=9.5, color=INK)
    fig.suptitle("Seed variance: 3 seeds per cell, band = 95% CI of the mean",
                 fontsize=11.5, color=INK, y=1.02)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_all(db: Path | None = None, out_dir: Path | None = None) -> list[Path]:
    db_path = Path(db) if db else DEFAULT_DB
    out = Path(out_dir) if out_dir else ASSETS
    cells = collect(db_path)
    if not cells:
        raise SystemExit(f"no runs in {db_path}; run 'python -m bench.run --matrix' first")
    return [
        plot_model_compare(cells, out / "model_compare.png"),
        plot_seed_variance(cells, out / "seed_variance.png"),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.plots",
                                     description="redraw the README figures from SQLite")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out", default=str(ASSETS))
    args = parser.parse_args(argv)
    for path in make_all(Path(args.db), Path(args.out)):
        size = path.stat().st_size
        print(f"wrote {path} ({size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
