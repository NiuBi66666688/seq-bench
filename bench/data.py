"""Datasets for the benchmark.

Two datasets live here and the difference between them is load-bearing:

* `promoter` -- fully synthetic (kind="synthetic"). A generator places the
  sigma-70 motifs TTGACA (-35) and TATAAT (-10) at a random offset with a
  15..19 bp spacer, on an AT-rich background. Half of the negatives are pure
  background; the other half carry one motif with two substitutions ("decoy"),
  so "both exact motifs present" is the only perfectly reliable signal.
  Background is scrubbed of accidental motif hits, so the label is exact.
* `splice` -- real (kind="real"). The UCI "Splice junction gene sequences"
  dataset (id 69), bundled as data/raw/splice.data. The file holds 3190 rows;
  the loader keeps the 3175 pure-ACGT rows, drops the 185 exact duplicate
  sequences and uses all remaining 2990 records (1344 positive / 1646
  negative). Records are 60 bp windows labelled EI / IE / N; we use the binary
  task "splice site (EI or IE) vs. neither (N)". An explicit `n` still gives a
  class-stratified subset for ablations.

If the raw UCI file is missing, load_splice() degrades to a clearly labelled
second synthetic set (kind="synthetic-fallback"). Synthetic data is never
relabelled as real anywhere in this project.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_SPLICE = DATA_DIR / "raw" / "splice.data"
SPLICE_CSV = DATA_DIR / "splice_uci_full.csv"

MOTIF_MINUS35 = "TTGACA"
MOTIF_MINUS10 = "TATAAT"
SPACER_RANGE = (15, 19)  # bp between the two hexamers; 17 +/- 1 in real sigma-70 promoters
PROMOTER_LEN_RANGE = (140, 240)
MUTATION_RATE = 0.03
DECOY_MUTATIONS = 2

# AT-rich background: matches the base composition the motifs themselves impose,
# so "count the G/C" is not a free shortcut for the classifier.
BACKGROUND_WEIGHTS = (0.31, 0.19, 0.19, 0.31)  # A, C, G, T
_BASES = "ACGT"


@dataclass(frozen=True)
class Dataset:
    """Sequences plus binary labels, with provenance attached."""

    name: str
    kind: str  # "synthetic" | "real" | "synthetic-fallback"
    source: str
    seqs: tuple[str, ...]
    y: np.ndarray
    groups: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if len(self.seqs) != len(self.y):
            raise ValueError("seqs and y must have the same length")
        if len(self.seqs) == 0:
            raise ValueError("empty dataset")
        labels = set(int(v) for v in self.y)
        if not labels <= {0, 1}:
            raise ValueError(f"labels must be 0/1, got {sorted(labels)}")
        for s in self.seqs:
            if not s or set(s.upper()) - set(_BASES):
                raise ValueError(f"unexpected characters in sequence: {s!r}")

    def __len__(self) -> int:
        return len(self.seqs)

    @property
    def n_pos(self) -> int:
        return int(np.asarray(self.y).sum())

    @property
    def n_neg(self) -> int:
        return len(self) - self.n_pos

    @property
    def is_synthetic(self) -> bool:
        return self.kind.startswith("synthetic")


def _background(rng: random.Random, length: int) -> str:
    return "".join(rng.choices(_BASES, weights=BACKGROUND_WEIGHTS, k=length))


def _find_all(haystack: str, needle: str):
    start = 0
    while True:
        hit = haystack.find(needle, start)
        if hit < 0:
            return
        yield hit
        start = hit + 1


def _scrub_motifs(seq: str, rng: random.Random, protected=()) -> str:
    """Remove accidental motif hits outside the deliberately inserted block.

    Random AT-rich background produces an exact TATAAT about once per six
    sequences, which would turn a "negative" into a positive label. Scrubbing
    keeps the benchmark's label definition exact: a sequence is labelled 1 if
    and only if it carries both inserted motifs.
    """
    blocked = set(protected)
    for _ in range(400):
        hits = [
            (motif, pos)
            for motif in (MOTIF_MINUS35, MOTIF_MINUS10)
            for pos in _find_all(seq, motif)
            if not (set(range(pos, pos + len(motif))) & blocked)
        ]
        if not hits:
            return seq
        _, pos = hits[0]
        j = pos + 2
        seq = seq[:j] + rng.choice([b for b in _BASES if b != seq[j]]) + seq[j + 1:]
    raise RuntimeError("could not scrub background motifs")


def _mutate_background(seq: str, rng: random.Random, protected=()) -> str:
    """Substitute a small fraction of bases outside the motif block."""
    blocked = set(protected)
    chars = list(seq)
    for i in range(len(chars)):
        if i in blocked:
            continue
        if rng.random() < MUTATION_RATE:
            chars[i] = rng.choice([b for b in _BASES if b != chars[i]])
    return "".join(chars)


def _positive(rng: random.Random) -> str:
    length = rng.randint(*PROMOTER_LEN_RANGE)
    spacer = rng.randint(*SPACER_RANGE)
    block_len = len(MOTIF_MINUS35) + spacer + len(MOTIF_MINUS10)
    start = rng.randint(20, length - block_len - 20)
    prefix = _scrub_motifs(_background(rng, start), rng)
    middle = _scrub_motifs(_background(rng, spacer), rng)
    suffix = _scrub_motifs(_background(rng, length - start - block_len), rng)
    seq = prefix + MOTIF_MINUS35 + middle + MOTIF_MINUS10 + suffix
    block = range(start, start + block_len)
    seq = _mutate_background(seq, rng, block)
    return _scrub_motifs(seq, rng, block)


def _negative(rng: random.Random, decoy: bool) -> str:
    length = rng.randint(*PROMOTER_LEN_RANGE)
    seq = _scrub_motifs(_background(rng, length), rng)
    if not decoy:
        seq = _mutate_background(seq, rng)
        return _scrub_motifs(seq, rng)

    motif = MOTIF_MINUS35 if rng.random() < 0.5 else MOTIF_MINUS10
    chars = list(motif)
    for j in rng.sample(range(len(chars)), DECOY_MUTATIONS):  # decoy: motif-like, not exact
        chars[j] = rng.choice([b for b in _BASES if b != chars[j]])
    decoy_motif = "".join(chars)
    start = rng.randint(20, length - len(decoy_motif) - 20)
    seq = seq[:start] + decoy_motif + seq[start + len(decoy_motif):]
    protected = range(start, start + len(decoy_motif))
    seq = _mutate_background(seq, rng, protected)
    return _scrub_motifs(seq, rng, protected)


def synthesize_promoters(n: int = 400, seed: int = 0) -> Dataset:
    """Generate a balanced synthetic promoter set.

    Positives: both exact motifs, random spacer 15..19 bp, random flanking
    length. Negatives: half pure background, half one decoy motif (two
    substitutions). Background mutations never touch the motif block, so the
    label really is "are both exact motifs present".
    """
    if n < 4 or n % 2:
        raise ValueError("n must be even and >= 4")
    rng = random.Random(seed)
    seqs: list[str] = []
    labels: list[int] = []
    groups: list[str] = []

    for _ in range(n // 2):
        seqs.append(_positive(rng))
        labels.append(1)
        groups.append("both_motifs")
    for i in range(n // 2):
        decoy = i % 2 == 0
        seqs.append(_negative(rng, decoy=decoy))
        labels.append(0)
        groups.append("decoy_motif" if decoy else "background")

    order = list(range(n))
    rng.shuffle(order)
    y = np.asarray([labels[i] for i in order], dtype=np.int64)
    return Dataset(
        name="promoter",
        kind="synthetic",
        source=f"synthetic generator bench.data.synthesize_promoters(n={n}, seed={seed}); "
        "sigma-70 motifs TTGACA/TATAAT, random 15-19 bp spacer, decoy negatives",
        seqs=tuple(seqs[i] for i in order),
        y=y,
        groups=tuple(groups[i] for i in order),
    )


def _read_splice_raw(path: Path) -> list[tuple[str, str, str]]:
    """Parse UCI splice.data: 'CLASS,  NAME,   SEQUENCE'."""
    rows: list[tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            cls, name, seq = parts
            seq = seq.upper()
            if cls not in {"EI", "IE", "N"} or set(seq) - set(_BASES):
                continue
            rows.append((cls, name, seq))
    return rows


def _splice_pools(path: Path) -> dict[str, list[tuple[str, str]]]:
    """Deduplicated sequences per UCI class, in a deterministic order.

    Duplicate sequences are dropped globally, first occurrence in file order
    wins, because exact duplicates spread across CV folds would leak test
    information into training. Each class list is then sorted by record name so
    the pool does not depend on dictionary or filesystem ordering.
    """
    records = _read_splice_raw(path)
    pools: dict[str, list[tuple[str, str]]] = {"EI": [], "IE": [], "N": []}
    seen: set[str] = set()
    for cls, name, seq in records:
        if seq in seen:
            continue
        seen.add(seq)
        pools[cls].append((seq, name))
    for items in pools.values():
        items.sort(key=lambda t: t[1])
    return pools


def splice_counts(raw_path: Path | None = None) -> dict[str, int]:
    """Class counts of the pool the loader actually uses (dedup applied)."""
    path = Path(raw_path) if raw_path else RAW_SPLICE
    if not path.exists():
        return {"total": 0, "EI": 0, "IE": 0, "N": 0, "pos": 0, "neg": 0}
    pools = _splice_pools(path)
    ei, ie, neg = (len(pools[cls]) for cls in ("EI", "IE", "N"))
    return {"total": ei + ie + neg, "EI": ei, "IE": ie, "N": neg, "pos": ei + ie, "neg": neg}


def load_splice(n: int | None = None, seed: int = 0, raw_path: Path | None = None) -> Dataset:
    """Real UCI splice data -- the whole deduplicated set by default.

    `n=None` (the default, and what the matrix uses) takes every record that
    survives the loader's filters: 3190 raw rows -> 3175 pure-ACGT rows ->
    2990 after dropping exact duplicates. Passing an explicit `n` keeps the
    stratified behaviour used for ablations: n//4 EI + n//4 IE (label 1) and
    n - 2*(n//4) N (label 0), so the class ratio stays 1:1.

    The row order is a fixed-seed shuffle either way, so two calls with the same
    (n, seed) return an identical dataset.
    """
    path = Path(raw_path) if raw_path else RAW_SPLICE
    if not path.exists():
        fb = synthesize_promoters(n=n if n is not None else 400, seed=seed + 991)
        return Dataset(
            name="splice",
            kind="synthetic-fallback",
            source=f"raw UCI splice file not found at {path}; fell back to synthetic promoters (seed+991)",
            seqs=fb.seqs,
            y=fb.y,
            groups=fb.groups,
        )

    pools = _splice_pools(path)
    rng = random.Random(seed)
    picked: list[tuple[str, str, str]] = []
    if n is None:
        for cls, items in pools.items():
            picked.extend((cls, name, seq) for seq, name in items)
        source = (
            f"UCI Splice junction gene sequences (id 69), all {len(picked)} records that "
            "survive filtering (3190 raw rows, pure ACGT only, duplicate sequences dropped); "
            "60 bp windows, EI+IE -> 1 vs N -> 0"
        )
    else:
        if n < 4:
            raise ValueError("n must be >= 4")
        per_site = n // 4
        per_negative = n - 2 * per_site
        for cls, take in (("EI", per_site), ("IE", per_site), ("N", per_negative)):
            if len(pools[cls]) < take:
                raise ValueError(f"not enough {cls} records in {path}: {len(pools[cls])} < {take}")
            picked.extend((cls, name, seq) for seq, name in rng.sample(pools[cls], take))
        source = (
            f"UCI Splice junction gene sequences (id 69), stratified {n}-record subset "
            f"(seed={seed}); 60 bp windows, EI+IE -> 1 vs N -> 0"
        )

    rng.shuffle(picked)  # fixed seed -> identical order on every call
    y = np.asarray([0 if cls == "N" else 1 for cls, _, _ in picked], dtype=np.int64)
    return Dataset(
        name="splice",
        kind="real",
        source=source,
        seqs=tuple(seq for _, _, seq in picked),
        y=y,
        groups=tuple(cls for cls, _, _ in picked),
    )


DATASET_INFO = {
    "promoter": {
        "kind": "synthetic",
        "label": "合成启动子",
        "n": 400,
        "source": "generated by bench.data.synthesize_promoters(); TTGACA + TATAAT, random 15-19 bp spacer",
    },
    "splice": {
        "kind": "real",
        "label": "UCI 真实剪接位点",
        "n": None,  # filled in by dataset_info(): 2990 once the raw file is there
        "source": "UCI Splice junction gene sequences (id 69), 60 bp windows, EI+IE -> 1 vs N -> 0",
    },
}


def dataset_info() -> dict:
    """Provenance shown in the web UI; reflects the actual fallback state."""
    info = {name: dict(meta) for name, meta in DATASET_INFO.items()}
    if not RAW_SPLICE.exists():
        info["splice"]["kind"] = "synthetic-fallback"
        info["splice"]["n"] = 400
        info["splice"]["source"] = (
            "data/raw/splice.data missing; load_splice() falls back to synthetic promoters"
        )
        return info
    counts = splice_counts()
    info["splice"]["n"] = counts["total"]
    info["splice"]["n_pos"] = counts["pos"]
    info["splice"]["n_neg"] = counts["neg"]
    return info


DATASET_NAMES = ("promoter", "splice")


def load_dataset(name: str, seed: int = 0, splice_n: int | None = None) -> Dataset:
    """Load a named dataset; `splice_n` is an ablation knob (default: full set)."""
    if name == "promoter":
        return synthesize_promoters(n=400, seed=seed)
    if name == "splice":
        return load_splice(n=splice_n, seed=seed)  # None -> the full deduplicated set
    raise ValueError(f"unknown dataset {name!r}; expected one of {DATASET_NAMES}")


def export_splice_csv(path: Path | None = None, seed: int = 0) -> Path:
    """Write the exact dataset the benchmark uses to CSV (inspection / tests)."""
    out = Path(path) if path else SPLICE_CSV
    ds = load_splice(n=None, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "uci_class", "sequence"])
        for seq, label, cls in zip(ds.seqs, ds.y, ds.groups):
            writer.writerow([int(label), cls, seq])
    return out


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="seq-bench data utilities")
    parser.add_argument("--export-splice", action="store_true", help="write data/splice_uci_full.csv")
    args = parser.parse_args(argv)
    if args.export_splice:
        out = export_splice_csv()
        print(f"wrote {out}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
