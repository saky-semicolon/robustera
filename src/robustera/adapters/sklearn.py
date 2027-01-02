"""Adapter for scikit-learn compatible estimators (including pipelines, XGBoost/LightGBM
sklearn wrappers and any object with ``fit``-style ``predict``/``predict_proba``)."""

from __future__ import annotations

import hashlib
import pickle
from typing import Any, Literal

import numpy as np

from robustera.adapters.base import BaseAdapter, Capabilities, Task
from robustera.core.errors import AdapterError


def _infer_task(est: Any) -> Task:
    et = getattr(est, "_estimator_type", None)
    # sklearn >= 1.6 tags API; only for objects that implement it: on others, sklearn 1.6-1.7
    # warns (DeprecationWarning) and later versions raise
    if et is None and hasattr(est, "__sklearn_tags__"):
        try:
            from sklearn.utils import get_tags

            et = get_tags(est).estimator_type
        except Exception:
            et = None
    if et == "classifier" or hasattr(est, "classes_"):
        return "classification"
    if et == "regressor":
        return "regression"
    raise AdapterError("cannot infer task; pass task='classification' or 'regression'")


class SklearnAdapter(BaseAdapter):
    """Wrap a fitted scikit-learn compatible estimator.

    Parameters
    ----------
    estimator:
        A fitted estimator. It is never refitted or mutated.
    task:
        ``"classification"`` or ``"regression"``; inferred when omitted.
    batch_size:
        Rows per ``predict`` call (``None`` = whole split at once).
    label_mode:
        See :attr:`BaseAdapter.label_mode`.
    """

    def __init__(
        self,
        estimator: Any,
        task: Task | None = None,
        batch_size: int | None = None,
        label_mode: Literal["argmax", "predict"] = "argmax",
    ) -> None:
        if not hasattr(estimator, "predict"):
            raise AdapterError(f"{type(estimator).__name__} has no predict method")
        try:
            from sklearn.exceptions import NotFittedError
            from sklearn.utils.validation import check_is_fitted

            check_is_fitted(estimator)
        except NotFittedError as e:
            raise AdapterError(f"estimator is not fitted: {e}") from None
        except TypeError:  # not an sklearn estimator; rely on duck typing
            pass
        self.estimator = estimator
        task = task or _infer_task(estimator)
        if task not in ("classification", "regression"):
            raise AdapterError(f"unsupported task {task!r}")
        has_proba = task == "classification" and callable(getattr(estimator, "predict_proba", None))
        if task == "classification":
            classes = getattr(estimator, "classes_", None)
            if classes is None:
                raise AdapterError("classifier must expose classes_ (fitted class order)")
            self.classes_ = np.asarray(classes)
        else:
            self.classes_ = None
        # "any": a pipeline may start with a vectorizer and take texts
        self.capabilities = Capabilities(task=task, predict_proba=has_proba, modality="any")
        self.batch_size = batch_size
        self.label_mode = label_mode

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self.capabilities.predict_proba:
            raise AdapterError("estimator has no predict_proba")
        return np.asarray(self.estimator.predict_proba(X))

    def fingerprint(self) -> str:
        """SHA-256 of the pickled estimator (dumped locally, never loaded)."""
        h = hashlib.sha256(type(self.estimator).__qualname__.encode())
        try:
            h.update(pickle.dumps(self.estimator, protocol=4))
        except Exception:
            h.update(repr(getattr(self.estimator, "get_params", dict)()).encode())
        return h.hexdigest()
