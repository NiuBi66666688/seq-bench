"""seqbench -- public facade for the seq-bench evaluation harness.

Ten lines, copy-paste, no source reading required::

    import seqbench
    from bench.features import encode_kmers
    from bench.models import NumpyLogReg

    state = {}
    def fit(X, y):        state["m"] = NumpyLogReg().fit(encode_kmers(X), y)
    def predict_proba(X): return state["m"].predict_proba(encode_kmers(X))

    seqbench.register_model("my_model", fit, predict_proba, n_params=341)
    print(seqbench.run_matrix(models=["my_model"], datasets=["promoter"]))

Then `python -m bench.run --matrix --models kmer_logreg,my_model` runs the same
model from the command line, and `seqbench.list_models()` tells you what the
registry currently holds.
"""

from __future__ import annotations

from . import registry
from .api import (
    MatrixResult,
    canonical_model_name,
    default_db,
    format_summaries,
    load_dataset,
    repro_command,
    run_matrix,
)
from .builtins import register_builtins
from .registry import (
    SeqBenchError,
    UnknownDatasetError,
    UnknownModelError,
    list_datasets,
    list_models,
    register_dataset,
    register_model,
)

__version__ = "0.2.0"

# Register the two reference models and the two bundled datasets on import, so
# `import seqbench` is enough to get the original benchmark plus your own entries.
register_builtins()

__all__ = [
    "MatrixResult",
    "SeqBenchError",
    "UnknownDatasetError",
    "UnknownModelError",
    "canonical_model_name",
    "default_db",
    "format_summaries",
    "list_datasets",
    "list_models",
    "load_dataset",
    "register_dataset",
    "register_model",
    "registry",
    "repro_command",
    "run_matrix",
    "__version__",
]
