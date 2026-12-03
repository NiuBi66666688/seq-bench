"""Seed-level aggregation with a 95% confidence interval.

Each (model, dataset) cell of the matrix is run with three seeds. The reported
interval is the normal-approximation interval for the mean:

    mean +/- 1.96 * sd / sqrt(n)      sd = sample standard deviation (ddof=1)

Two things this function deliberately does **not** hide:

* With n = 3 seeds the exact Student-t quantile is 4.303 (df = 2), so this
  interval is roughly 2.2x narrower than the t-interval. It is reported as a
  seed-variance indicator, not as a population-level precision claim.
* The three seeds share the same underlying data, so the interval reflects
  optimiser/split noise only; it says nothing about dataset sampling error.

Pure Python on purpose: three numbers do not need a dependency, and the exact
floating-point order is fixed, so the stored summary is byte-reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Z_95 = 1.96
T_95_DF2 = 4.303  # two-sided 95% Student-t quantile for n = 3; noted for context
DEFAULT_Z = Z_95


def mean(values) -> float:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("mean of an empty sequence")
    return sum(vals) / len(vals)


def sd(values) -> float | None:
    """Sample standard deviation (ddof=1); None when fewer than 2 values."""
    vals = [float(v) for v in values]
    if len(vals) < 2:
        return None
    mu = sum(vals) / len(vals)
    variance = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    return math.sqrt(variance)


def ci95(values, z: float = DEFAULT_Z) -> float | None:
    """Half-width of the mean's interval: z * sd / sqrt(n)."""
    vals = [float(v) for v in values]
    spread = sd(vals)
    if spread is None:
        return None
    return z * spread / math.sqrt(len(vals))


@dataclass(frozen=True)
class Interval:
    """Mean plus the 95% interval half-width for one metric."""

    mean: float
    sd: float | None
    ci95: float | None
    n: int

    @property
    def lo(self) -> float | None:
        return None if self.ci95 is None else self.mean - self.ci95

    @property
    def hi(self) -> float | None:
        return None if self.ci95 is None else self.mean + self.ci95

    def label(self, digits: int = 3) -> str:
        """'0.931 +/- 0.030' — the string used in the README and the CLI."""
        if self.ci95 is None:
            return f"{self.mean:.{digits}f} (n={self.n})"
        return f"{self.mean:.{digits}f} +/- {self.ci95:.{digits}f}"


def interval(values, z: float = DEFAULT_Z) -> Interval:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("interval of an empty sequence")
    return Interval(mean=mean(vals), sd=sd(vals), ci95=ci95(vals, z=z), n=len(vals))


@dataclass(frozen=True)
class SeedSummary:
    """Aggregate of the per-seed runs for one (model, dataset) cell."""

    model: str
    dataset: str
    n_seeds: int
    auroc: Interval
    auprc: Interval
    n_params: int = 0
    n_samples: int = 0

    def as_row(self) -> dict:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "n_seeds": self.n_seeds,
            "auroc_mean": self.auroc.mean,
            "auroc_sd": self.auroc.sd,
            "auroc_ci95": self.auroc.ci95,
            "auprc_mean": self.auprc.mean,
            "auprc_sd": self.auprc.sd,
            "auprc_ci95": self.auprc.ci95,
            "n_params": self.n_params,
            "n_samples": self.n_samples,
        }


def summarize_runs(rows: list[dict], z: float = DEFAULT_Z) -> list[SeedSummary]:
    """Group per-seed run rows by (model, dataset) and aggregate them.

    Rows are the dicts returned by Store.leaderboard(): one per
    (model, dataset, seed). Order is deterministic: dataset name, then the
    model with the higher mean AUROC first.
    """
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["dataset"]))
        grouped.setdefault(key, []).append(row)

    out: list[SeedSummary] = []
    for (model, dataset), group in grouped.items():
        group = sorted(group, key=lambda r: int(r["seed"]))
        aurocs = [float(r["auroc"]) for r in group]
        auprcs = [float(r["auprc"]) for r in group]
        out.append(
            SeedSummary(
                model=model,
                dataset=dataset,
                n_seeds=len(group),
                auroc=interval(aurocs, z=z),
                auprc=interval(auprcs, z=z),
                n_params=int(group[0].get("n_params") or 0),
                n_samples=_n_samples(group),
            )
        )
    out.sort(key=lambda s: (s.dataset, -s.auroc.mean, s.model))
    return out


def _n_samples(group: list[dict]) -> int:
    """Sample count if a caller attached it; the runs schema does not store it."""
    for row in group:
        if row.get("n_samples") is not None:
            try:
                return int(row["n_samples"])
            except (TypeError, ValueError):
                return 0
    return 0
