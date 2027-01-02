"""Adapter for plain prediction callables (any framework, remote endpoints, ...)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from robustera.adapters.base import BaseAdapter, Capabilities, Task
from robustera.core.errors import AdapterError


class CallableAdapter(BaseAdapter):
    """Wrap ``predict_fn(X) -> labels/values`` and optionally ``predict_proba_fn``.

    For classification, ``classes`` gives the column order of ``predict_proba_fn``'s
    output and the label set of ``predict_fn``; it is required so that class order is
    explicit rather than guessed.
    """

    def __init__(
        self,
        predict_fn: Callable[[Any], Any] | None = None,
        *,
        task: Task,
        predict_proba_fn: Callable[[Any], Any] | None = None,
        classes: Sequence[Any] | None = None,
        batch_size: int | None = None,
        name: str | None = None,
        label_mode: Literal["argmax", "predict"] = "argmax",
        modality: Literal["tabular", "image", "text", "any"] = "any",
    ) -> None:
        if predict_fn is None and predict_proba_fn is None:
            raise AdapterError("provide predict_fn and/or predict_proba_fn")
        if task == "classification":
            if classes is None:
                raise AdapterError("classification callables require explicit classes")
            self.classes_ = np.asarray(classes)
            if len(np.unique(self.classes_)) != len(self.classes_):
                raise AdapterError("classes must be unique")
        elif task == "regression":
            if predict_fn is None:
                raise AdapterError("regression requires predict_fn")
            self.classes_ = None
        else:
            raise AdapterError(f"unsupported task {task!r}")
        if predict_fn is None:
            label_mode = "argmax"
        self._predict = predict_fn
        self._proba = predict_proba_fn
        self.capabilities = Capabilities(
            task=task,
            predict_proba=predict_proba_fn is not None and task == "classification",
            modality=modality,
        )
        self.batch_size = batch_size
        self.label_mode = label_mode
        self.name = name or getattr(predict_fn or predict_proba_fn, "__qualname__", "callable")

    def predict(self, X: Any) -> np.ndarray:
        if self._predict is None:
            assert self.classes_ is not None
            proba = self._check_proba(self.predict_proba(X), len(X))
            return np.asarray(self.classes_)[np.argmax(proba, axis=1)]
        return np.asarray(self._predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        if self._proba is None:
            raise AdapterError("no predict_proba_fn was provided")
        return np.asarray(self._proba(X))

    def fingerprint(self) -> str:
        """Callables cannot be hashed by content; the fingerprint names the function.

        Robustera additionally records a *behavioural* fingerprint (hash of clean
        predictions) in every manifest, which is what replay verifies.
        """
        parts = [
            self.name,
            self.capabilities.task,
            repr(None if self.classes_ is None else self.classes_.tolist()),
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()
