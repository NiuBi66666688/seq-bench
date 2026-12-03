"""Model and dataset registry.

This module is the single source of truth for "what can be run": the CLI reads
names from here instead of a hard-coded tuple, so a model registered by a
third-party package is immediately runnable by name.

Import rules: nothing here imports `bench` at module import time. The one
lookup that needs `bench.data.Dataset` does it lazily, which keeps
`import seqbench` cheap and free of import cycles (`bench.models` resolves
registered names at call time instead of at import time).

Two registration styles are supported:

* `register_model(name, fit, predict_proba)` -- two plain callables, the form
  documented in the README (fit(X, y) / predict_proba(X)).
* `register_model(name, factory=fn)` -- `fn(seed)` returns a ready model
  object. The two reference implementations use this form because their
  constructors take a seed.

Fold isolation: `bench.evaluate.cross_validate` builds one adapter per fold and
calls `fit` on it, so a registered pair sees fresh training data in every fold.
Keep state on an object returned by `fit` (preferred) or in a closure that
`fit` always fully overwrites.
"""

from __future__ import annotations

import difflib
import inspect
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

ENTRY_POINT_GROUP = "seqbench.models"
DATASET_KINDS = ("real", "synthetic")


class SeqBenchError(Exception):
    """Base class for errors raised by the seqbench facade."""


class UnknownModelError(SeqBenchError, ValueError):
    """A model name that was never registered."""


class UnknownDatasetError(SeqBenchError, ValueError):
    """A dataset name that was never registered."""


def _unknown_message(kind: str, name: str, known: list[str]) -> str:
    close = difflib.get_close_matches(str(name), known, n=1)
    hint = f" did you mean {close[0]!r}?" if close else ""
    listing = ", ".join(known) if known else "(none registered)"
    return f"unknown {kind} {name!r}.{hint} registered {kind}s: {listing}"


def _check_name(name: Any, kind: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string, got {name!r}")
    return name.strip()


def _module_of(fn: Any) -> str:
    return str(getattr(fn, "__module__", "") or "")


def _cli_alias(name: str) -> str | None:
    """Reject names like `kmer`/`cnn` that the runner resolves to a built-in."""
    try:
        from bench.models import MODEL_ALIASES
    except ImportError:  # pragma: no cover - bench always ships with seqbench
        return None
    target = MODEL_ALIASES.get(name)
    return None if target is None or target == name else str(target)


def _as_proba(raw: Any, name: str) -> np.ndarray:
    """Normalise a score vector; (n, 2) sklearn-style output becomes P(class 1)."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        arr = arr[:, 1]
    arr = arr.ravel()
    if arr.size == 0:
        raise SeqBenchError(f"model {name!r} returned an empty score vector")
    return arr


class FunctionModel:
    """Adapter that gives a (fit, predict_proba) pair the benchmark's model API.

    `bench.evaluate` uses exactly three members: `.fit(seqs, y)`,
    `.predict_proba(seqs)` and `.n_params`.
    """

    def __init__(self, spec: "ModelSpec", seed: int = 0):
        self.spec = spec
        self.name = spec.name
        self.seed = int(seed)
        self.n_params = int(spec.n_params or 0)
        self._state: Any = None

    def fit(self, seqs, y):
        y = np.asarray(y).astype(np.int64).ravel()
        self._state = self.spec.fit(list(seqs), y)
        if self.spec.n_params is None:
            self.n_params = int(getattr(self._state, "n_params", 0) or 0)
        return self

    def predict_proba(self, seqs) -> np.ndarray:
        state = self._state
        if state is not None and hasattr(state, "predict_proba"):
            raw = state.predict_proba(list(seqs))
        elif self.spec.predict_proba is not None:
            raw = self.spec.predict_proba(list(seqs))
        else:  # pragma: no cover - registration rejects this combination
            raise SeqBenchError(f"model {self.name!r} has no predict_proba")
        return _as_proba(raw, self.name)


@dataclass(frozen=True)
class ModelSpec:
    """Everything the runner needs to build one model instance."""

    name: str
    fit: Callable[..., Any] | None = None
    predict_proba: Callable[..., Any] | None = None
    factory: Callable[[int], Any] | None = None
    n_params: int | None = None
    module: str = ""

    @property
    def style(self) -> str:
        return "factory" if self.factory is not None else "functions"

    def build(self, seed: int = 0):
        if self.factory is not None:
            return self.factory(int(seed))
        return FunctionModel(self, seed=int(seed))


@dataclass(frozen=True)
class DatasetSpec:
    """A loader plus the provenance it claims for the web UI."""

    name: str
    loader: Callable[..., Any]
    kind: str = "real"
    module: str = ""

    def load(self, seed: int = 0):
        return _to_dataset(self, _call_loader(self.loader, seed))


_MODELS: dict[str, ModelSpec] = {}
_DATASETS: dict[str, DatasetSpec] = {}


def register_model(
    name: str,
    fit: Callable[..., Any] | None = None,
    predict_proba: Callable[..., Any] | None = None,
    n_params: int | None = None,
    *,
    factory: Callable[[int], Any] | None = None,
    replace: bool = True,
    module: str | None = None,
) -> str:
    """Register (or replace) a model under `name`.

    `fit(X, y)` gets a list of sequences and a 0/1 int64 array; it may return a
    fitted object (anything exposing `predict_proba`) or None. `predict_proba(X)`
    returns one probability per sequence and is used when `fit` returned None.
    `n_params` is optional: when omitted, `fit`'s return value's `n_params`
    attribute is used, else 0.
    """
    name = _check_name(name, "model")
    if factory is None and not (callable(fit) and callable(predict_proba)):
        raise TypeError(
            "register_model needs factory=... or both fit and predict_proba callables; "
            f"got fit={type(fit).__name__}, predict_proba={type(predict_proba).__name__}"
        )
    if factory is not None and not callable(factory):
        raise TypeError("factory must be callable: factory(seed) -> model object")
    alias = _cli_alias(name)
    if alias is not None:
        raise SeqBenchError(
            f"model name {name!r} is a CLI alias for {alias!r}; pick a different name"
        )
    if not replace and name in _MODELS:
        raise SeqBenchError(f"model {name!r} is already registered")
    _MODELS[name] = ModelSpec(
        name=name,
        fit=fit,
        predict_proba=predict_proba,
        factory=factory,
        n_params=None if n_params is None else int(n_params),
        module=module or _module_of(fit or factory),
    )
    return name


def register_dataset(
    name: str,
    loader: Callable[..., Any],
    kind: str = "real",
    *,
    replace: bool = True,
    module: str | None = None,
) -> str:
    """Register (or replace) a dataset loader.

    `loader(seed=0)` must return a `bench.data.Dataset`, a `(seqs, y)` pair or
    a dict with `seqs`/`y` (plus optional `groups`, `source`, `kind`). A
    zero-argument loader is accepted as well. `kind` declares provenance and
    must be "real" or "synthetic".
    """
    name = _check_name(name, "dataset")
    if not callable(loader):
        raise TypeError("loader must be callable: loader(seed=0) -> Dataset | (seqs, y) | dict")
    if kind not in DATASET_KINDS:
        raise ValueError(f"kind must be one of {DATASET_KINDS}, got {kind!r}")
    if not replace and name in _DATASETS:
        raise SeqBenchError(f"dataset {name!r} is already registered")
    _DATASETS[name] = DatasetSpec(
        name=name, loader=loader, kind=kind, module=module or _module_of(loader)
    )
    return name


def model_spec(name: str) -> ModelSpec:
    key = str(name).strip()
    spec = _MODELS.get(key)
    if spec is None:
        raise UnknownModelError(_unknown_message("model", key, list(_MODELS)))
    return spec


def dataset_spec(name: str) -> DatasetSpec:
    key = str(name).strip()
    spec = _DATASETS.get(key)
    if spec is None:
        raise UnknownDatasetError(_unknown_message("dataset", key, list(_DATASETS)))
    return spec


def build_model(name: str, seed: int = 0):
    """Instantiate a registered model; used by `bench.models.make_model`."""
    return model_spec(name).build(seed)


def load_dataset(name: str, seed: int = 0):
    """Load a registered dataset; used by `seqbench.api` and the CLI."""
    return dataset_spec(name).load(seed)


def list_models() -> list[str]:
    """Registered model names in registration order (built-ins first)."""
    return list(_MODELS)


def list_datasets() -> list[str]:
    """Registered dataset names in registration order (built-ins first)."""
    return list(_DATASETS)


def dataset_kind(name: str) -> str:
    """Declared provenance ("real" or "synthetic") of a registered dataset."""
    return dataset_spec(name).kind


def snapshot() -> dict:
    """Copy of both registries; used by tests and long-running notebooks."""
    return {"models": dict(_MODELS), "datasets": dict(_DATASETS)}


def restore(state: dict) -> None:
    """Restore a snapshot taken with `snapshot()`."""
    _MODELS.clear()
    _MODELS.update(state.get("models", {}))
    _DATASETS.clear()
    _DATASETS.update(state.get("datasets", {}))


def load_entry_points(group: str = ENTRY_POINT_GROUP) -> list[str]:
    """Import every module advertised under `[project.entry-points]`.

    A third-party distribution can ship

        [project.entry-points."seqbench.models"]
        my_models = "my_pkg.models"

    and have its models appear in `list_models()` without anyone passing
    `--import`. Broken plugins are skipped so one bad package cannot take the
    CLI down; the returned list holds the entry point names that loaded.
    """
    from importlib import metadata

    loaded: list[str] = []
    try:
        eps = metadata.entry_points()
        selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
    except Exception:  # metadata is best effort; never break the runner
        return loaded
    for entry_point in selected:
        try:
            entry_point.load()
        except Exception:
            continue
        loaded.append(entry_point.name)
    return loaded


def _call_loader(loader: Callable[..., Any], seed: int):
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):  # builtins / C callables
        return loader()
    accepts_seed = "seed" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    return loader(seed=int(seed)) if accepts_seed else loader()


def _to_dataset(spec: DatasetSpec, raw: Any):
    from bench.data import Dataset

    if isinstance(raw, Dataset):
        if raw.name == spec.name:
            return raw
        return Dataset(
            name=spec.name,
            kind=raw.kind,
            source=raw.source,
            seqs=raw.seqs,
            y=raw.y,
            groups=raw.groups,
        )
    if isinstance(raw, dict):
        if "seqs" not in raw or "y" not in raw:
            raise TypeError(f"dataset {spec.name!r} loader dict needs 'seqs' and 'y'")
        seqs, labels = raw["seqs"], raw["y"]
        extra = {k: raw[k] for k in ("source", "kind", "groups") if k in raw}
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        seqs, labels = raw
        extra = {}
    else:
        raise TypeError(
            f"dataset {spec.name!r} loader must return a Dataset, a (seqs, y) pair "
            f"or a dict, got {type(raw).__name__}"
        )
    return Dataset(
        name=spec.name,
        kind=str(extra.get("kind", spec.kind)),
        source=str(extra.get("source", f"registered loader {spec.module or '?'}")),
        seqs=tuple(str(s) for s in seqs),
        y=np.asarray(labels, dtype=np.int64),
        groups=tuple(extra.get("groups", ())),
    )
