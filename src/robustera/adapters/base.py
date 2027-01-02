"""Model adapter contract.

An adapter wraps a *frozen* model behind a uniform interface: ``predict`` and optional
``predict_proba`` on batches, capability flags, the class order, and a static
fingerprint. Adapters validate every output (shape, finiteness, probability simplex,
class order) because silent contract violations are a common source of wrong
robustness numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from robustera.core.data import ModelInput
from robustera.core.errors import AdapterError

Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class Capabilities:
    task: Task
    predict_proba: bool
    batching: bool = True
    device: str = "cpu"
    modality: Literal["tabular", "image", "text", "any"] = "any"


@dataclass
class Predictions:
    """Validated model outputs for one evaluation."""

    y_pred: np.ndarray
    proba: np.ndarray | None
    n: int
    seconds: float

    @property
    def latency_ms_per_row(self) -> float:
        return 1000.0 * self.seconds / max(self.n, 1)

    @property
    def throughput(self) -> float:
        return self.n / self.seconds if self.seconds > 0 else float("inf")


@runtime_checkable
class ModelAdapter(Protocol):
    """Structural protocol every adapter satisfies."""

    capabilities: Capabilities
    classes_: np.ndarray | None

    def predict(self, X: Any) -> np.ndarray: ...

    def predict_proba(self, X: Any) -> np.ndarray: ...

    def fingerprint(self) -> str: ...


class BaseAdapter:
    """Shared batching and validation logic."""

    capabilities: Capabilities
    classes_: np.ndarray | None = None
    batch_size: int | None = None
    proba_atol: float = 1e-4
    #: ``"argmax"`` derives labels from probabilities (one model call per batch);
    #: ``"predict"`` calls the model's own ``predict`` as well (needed for models whose
    #: ``predict`` is not the arg-max of ``predict_proba``, e.g. Platt-scaled SVMs).
    label_mode: Literal["argmax", "predict"] = "argmax"

    def predict(self, X: Any) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_proba(self, X: Any) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fingerprint(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---------------------------------------------------------------- validation
    def _check_pred(self, y: Any, n: int) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.shape != (n,):
            raise AdapterError(f"predict returned shape {arr.shape}, expected ({n},)")
        if self.capabilities.task == "regression":
            arr = arr.astype(float)
            if not np.all(np.isfinite(arr)):
                raise AdapterError("regression predictions contain NaN/inf")
        elif self.classes_ is not None:
            unknown = np.setdiff1d(np.unique(arr), self.classes_)
            if unknown.size:
                raise AdapterError(
                    f"predict returned labels {unknown[:5].tolist()} not in classes_"
                )
        return arr

    def _check_proba(self, p: Any, n: int) -> np.ndarray:
        arr = np.asarray(p, dtype=float)
        k = None if self.classes_ is None else len(self.classes_)
        if arr.ndim == 1 and k == 2:
            arr = np.column_stack([1 - arr, arr])
        if arr.ndim != 2 or arr.shape[0] != n or (k is not None and arr.shape[1] != k):
            raise AdapterError(f"predict_proba returned shape {arr.shape}, expected ({n}, {k})")
        if not np.all(np.isfinite(arr)):
            raise AdapterError("predict_proba returned NaN/inf")
        if np.any(arr < -self.proba_atol) or np.any(
            np.abs(arr.sum(axis=1) - 1.0) > self.proba_atol * max(1, arr.shape[1])
        ):
            raise AdapterError("predict_proba rows must be non-negative and sum to 1")
        return np.clip(arr, 0.0, 1.0)

    # ---------------------------------------------------------------- batching
    def run(self, X: ModelInput, want_proba: bool = True) -> Predictions:
        """Predict on every row of ``X`` in batches, validating outputs."""
        n = X.n_rows
        bs = self.batch_size or n
        preds, probas = [], []
        use_proba = want_proba and self.capabilities.predict_proba
        t0 = time.perf_counter()
        for start in range(0, n, bs):
            stop = min(start + bs, n)
            xb = X.to_model_input(start, stop)
            m = stop - start
            if use_proba:
                pb = self._check_proba(self.predict_proba(xb), m)
                probas.append(pb)
                if self.label_mode == "argmax" and self.classes_ is not None:
                    preds.append(np.asarray(self.classes_)[np.argmax(pb, axis=1)])
                else:
                    preds.append(self._check_pred(self.predict(xb), m))
            else:
                preds.append(self._check_pred(self.predict(xb), m))
        seconds = time.perf_counter() - t0
        y_pred = np.concatenate(preds) if preds else np.empty(0)
        proba = np.concatenate(probas) if probas else None
        return Predictions(y_pred=y_pred, proba=proba, n=n, seconds=seconds)
