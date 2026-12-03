"""SQLite persistence for runs, folds and length buckets.

Schema is fixed by the project brief:

    runs(model, dataset, seed, auroc, auprc, n_params, seconds, cmd, created_at)
    folds(run_id, fold, auroc)

Two additive tables make the web detail view possible without widening the
brief's columns: `buckets` (AUROC per sequence-length bucket) and
`confusions` (out-of-fold confusion matrix at threshold 0.5).

A third additive table, `summaries`, holds one row per (model, dataset): the
across-seed mean and the 95% interval half-width (1.96 * sd / sqrt(n), sample
sd), so the README table and the leaderboard can be regenerated from the
database alone. See bench/stats.py for the exact formula and its caveats.

(runs.id, model, dataset, seed) is unique: re-running the matrix replaces the
previous row instead of appending duplicates; (model, dataset) is unique in
`summaries`.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .stats import summarize_runs

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    model       TEXT    NOT NULL,
    dataset     TEXT    NOT NULL,
    seed        INTEGER NOT NULL,
    auroc       REAL    NOT NULL,
    auprc       REAL    NOT NULL,
    n_params    INTEGER NOT NULL,
    seconds     REAL    NOT NULL,
    cmd         TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_runs_key ON runs(model, dataset, seed);

CREATE TABLE IF NOT EXISTS folds (
    run_id  INTEGER NOT NULL,
    fold    INTEGER NOT NULL,
    auroc   REAL,
    PRIMARY KEY (run_id, fold),
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS buckets (
    run_id  INTEGER NOT NULL,
    bucket  TEXT    NOT NULL,
    auroc   REAL,
    n       INTEGER NOT NULL,
    PRIMARY KEY (run_id, bucket),
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS confusions (
    run_id  INTEGER PRIMARY KEY,
    tp      INTEGER NOT NULL,
    fp      INTEGER NOT NULL,
    tn      INTEGER NOT NULL,
    fn      INTEGER NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS summaries (
    model       TEXT    NOT NULL,
    dataset     TEXT    NOT NULL,
    n_seeds     INTEGER NOT NULL,
    auroc_mean  REAL    NOT NULL,
    auroc_sd    REAL,
    auroc_ci95  REAL,
    auprc_mean  REAL    NOT NULL,
    auprc_sd    REAL,
    auprc_ci95  REAL,
    n_params    INTEGER NOT NULL DEFAULT 0,
    n_samples   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL,
    PRIMARY KEY (model, dataset)
);
"""


class Store:
    """Thin SQLite wrapper; one connection per operation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.path), timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def init(self) -> "Store":
        with closing(self._connect()) as con:
            con.executescript(SCHEMA)
            con.commit()
        return self

    def save_run(
        self,
        *,
        model: str,
        dataset: str,
        seed: int,
        auroc: float,
        auprc: float,
        n_params: int,
        seconds: float,
        cmd: str,
        folds: list[dict],
        buckets: list[dict] | None = None,
        confusion: dict | None = None,
    ) -> int:
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(self._connect()) as con:
            with con:
                con.execute("PRAGMA foreign_keys = ON")
                con.execute(
                    "DELETE FROM runs WHERE model = ? AND dataset = ? AND seed = ?",
                    (model, dataset, int(seed)),
                )
                cur = con.execute(
                    "INSERT INTO runs(model, dataset, seed, auroc, auprc, n_params, seconds, cmd, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (model, dataset, int(seed), float(auroc), float(auprc), int(n_params),
                     float(seconds), cmd, created_at),
                )
                run_id = int(cur.lastrowid)
                con.executemany(
                    "INSERT INTO folds(run_id, fold, auroc) VALUES (?, ?, ?)",
                    [(run_id, int(f["fold"]), _maybe_float(f.get("auroc"))) for f in folds],
                )
                if buckets:
                    con.executemany(
                        "INSERT INTO buckets(run_id, bucket, auroc, n) VALUES (?, ?, ?, ?)",
                        [(run_id, str(b["bucket"]), _maybe_float(b.get("auroc")), int(b.get("n", 0)))
                         for b in buckets],
                    )
                if confusion:
                    con.execute(
                        "INSERT INTO confusions(run_id, tp, fp, tn, fn) VALUES (?, ?, ?, ?, ?)",
                        (run_id, int(confusion["tp"]), int(confusion["fp"]),
                         int(confusion["tn"]), int(confusion["fn"])),
                    )
        return run_id

    def leaderboard(self) -> list[dict]:
        with closing(self._connect()) as con:
            rows = con.execute(
                "SELECT r.*, (SELECT COUNT(*) FROM folds f WHERE f.run_id = r.id) AS n_folds "
                "FROM runs r ORDER BY r.auroc DESC, r.model ASC, r.dataset ASC, r.seed ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def run_detail(self, run_id: int) -> dict | None:
        with closing(self._connect()) as con:
            row = con.execute("SELECT * FROM runs WHERE id = ?", (int(run_id),)).fetchone()
            if row is None:
                return None
            folds = [dict(r) for r in con.execute(
                "SELECT fold, auroc FROM folds WHERE run_id = ? ORDER BY fold", (int(run_id),)
            ).fetchall()]
            buckets = [dict(r) for r in con.execute(
                "SELECT bucket, auroc, n FROM buckets WHERE run_id = ?", (int(run_id),)
            ).fetchall()]
            buckets.sort(key=lambda b: _bucket_key(b["bucket"]))
            conf = con.execute(
                "SELECT tp, fp, tn, fn FROM confusions WHERE run_id = ?", (int(run_id),)
            ).fetchone()
        detail = dict(row)
        detail["folds"] = folds
        detail["buckets"] = buckets
        detail["confusion"] = dict(conf) if conf else None
        return detail

    def save_summary(self, row: dict) -> None:
        """Insert or replace one (model, dataset) aggregate row."""
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(self._connect()) as con:
            with con:
                con.execute(
                    "INSERT INTO summaries(model, dataset, n_seeds, auroc_mean, auroc_sd, "
                    "auroc_ci95, auprc_mean, auprc_sd, auprc_ci95, n_params, n_samples, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(model, dataset) DO UPDATE SET "
                    "n_seeds = excluded.n_seeds, auroc_mean = excluded.auroc_mean, "
                    "auroc_sd = excluded.auroc_sd, auroc_ci95 = excluded.auroc_ci95, "
                    "auprc_mean = excluded.auprc_mean, auprc_sd = excluded.auprc_sd, "
                    "auprc_ci95 = excluded.auprc_ci95, n_params = excluded.n_params, "
                    "n_samples = excluded.n_samples, created_at = excluded.created_at",
                    (
                        str(row["model"]),
                        str(row["dataset"]),
                        int(row.get("n_seeds", 0)),
                        float(row["auroc_mean"]),
                        _maybe_float(row.get("auroc_sd")),
                        _maybe_float(row.get("auroc_ci95")),
                        float(row["auprc_mean"]),
                        _maybe_float(row.get("auprc_sd")),
                        _maybe_float(row.get("auprc_ci95")),
                        int(row.get("n_params") or 0),
                        int(row.get("n_samples") or 0),
                        created_at,
                    ),
                )

    def summaries(self) -> list[dict]:
        """Stored aggregates, one row per (model, dataset), best mean AUROC first."""
        with closing(self._connect()) as con:
            rows = con.execute(
                "SELECT * FROM summaries ORDER BY dataset ASC, auroc_mean DESC, model ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def recompute_summaries(self) -> list[dict]:
        """Rebuild the summaries table from the run rows themselves.

        `n_samples` is not part of the runs schema, so any sample count already
        stored for a cell is carried over instead of being reset to 0.
        """
        previous = {(r["model"], r["dataset"]): r for r in self.summaries()}
        computed = summarize_runs(self.leaderboard())
        with closing(self._connect()) as con:
            with con:
                con.execute("DELETE FROM summaries")
        for summary in computed:
            row = summary.as_row()
            prior = previous.get((row["model"], row["dataset"]))
            if prior and not row["n_samples"]:
                row["n_samples"] = int(prior.get("n_samples") or 0)
            self.save_summary(row)
        return self.summaries()

    def count_runs(self) -> int:
        with closing(self._connect()) as con:
            return int(con.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def count_summaries(self) -> int:
        with closing(self._connect()) as con:
            return int(con.execute("SELECT COUNT(*) FROM summaries").fetchone()[0])

    def clear(self) -> None:
        """Drop every run (children cascade) and every stored aggregate."""
        with closing(self._connect()) as con:
            with con:
                con.execute("DELETE FROM summaries")
                con.execute("DELETE FROM runs")


def _bucket_key(name: str):
    """Canonical order: '<=160', '161-200', '>200'."""
    if name.startswith("<="):
        return (0, 0)
    if name.startswith(">"):
        return (2, 0)
    try:
        return (1, int(name.split("-")[0]))
    except ValueError:
        return (3, 0)


def _maybe_float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if value != value else value  # NaN -> NULL
