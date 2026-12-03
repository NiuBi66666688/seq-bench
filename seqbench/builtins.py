"""Built-in entries: the same two models and two datasets as before.

They are registered exactly like a third-party model would be, so `--matrix`
with no `--models` flag runs whatever the registry holds -- which for a plain
install is still the original 2 x 2 grid.
"""

from __future__ import annotations

from . import registry


def register_builtins() -> None:
    """Idempotent: re-registering the built-ins replaces their own entries only."""
    from bench.data import load_splice, synthesize_promoters
    from bench.models import KmerLogReg, NumpyCNN

    registry.register_model(
        "kmer_logreg",
        factory=lambda seed=0: KmerLogReg(seed=seed),
        n_params=341,
        module="seqbench.builtins",
    )
    registry.register_model(
        "numpy_cnn",
        factory=lambda seed=0: NumpyCNN(seed=seed),
        n_params=273,
        module="seqbench.builtins",
    )
    registry.register_dataset(
        "promoter",
        lambda seed=0: synthesize_promoters(n=400, seed=seed),
        kind="synthetic",
        module="seqbench.builtins",
    )
    registry.register_dataset(
        "splice",
        lambda seed=0: load_splice(n=None, seed=seed),
        kind="real",
        module="seqbench.builtins",
    )
