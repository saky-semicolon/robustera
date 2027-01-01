"""Metric registry with explicit direction, requirements and skip semantics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from robustera.core.errors import MetricUnavailable
from robustera.core.registry import Registry
from robustera.metrics import functional as F

Direction = Literal["higher", "lower"]


@dataclass
class MetricContext:
    """Everything a metric may need for one evaluation."""

    task: Literal["classification", "regression"]
    y: np.ndarray | None
    y_pred: np.ndarray
    proba: np.ndarray | None = None
    classes: np.ndarray | None = None

    def subset(self, idx: np.ndarray) -> MetricContext:
        return MetricContext(
            task=self.task,
            y=None if self.y is None else self.y[idx],
            y_pred=self.y_pred[idx],
            proba=None if self.proba is None else self.proba[idx],
            classes=self.classes,
        )


@dataclass(frozen=True)
class MetricDef:
    name: str
    task: Literal["classification", "regression", "any"]
    direction: Direction
    fn: Callable[[MetricContext], float]
    needs_labels: bool = True
    needs_proba: bool = False
    worst: float | None = None
    best: float | None = None
    description: str = ""
    definition: dict[str, Any] = field(default_factory=dict)

    def check(self, ctx: MetricContext) -> None:
        if self.task != "any" and ctx.task != self.task:
            raise MetricUnavailable(f"{self.name} is a {self.task} metric; task is {ctx.task}")
        if self.needs_labels and ctx.y is None:
            raise MetricUnavailable(f"{self.name} needs labels (unlabelled run)")
        if self.needs_proba and ctx.proba is None:
            raise MetricUnavailable(f"{self.name} needs predict_proba, which the model lacks")

    def __call__(self, ctx: MetricContext) -> float:
        self.check(ctx)
        v = float(self.fn(ctx))
        if not np.isfinite(v):
            raise MetricUnavailable(f"{self.name} is not finite for these inputs")
        return v


METRICS: Registry[MetricDef] = Registry("metric")


def register_metric(m: MetricDef, *, overwrite: bool = False) -> MetricDef:
    """Register a metric (plugins use this)."""
    return METRICS.add(m.name, m, overwrite=overwrite)


def get_metric(name: str) -> MetricDef:
    try:
        return METRICS.get(name)
    except KeyError as e:
        raise MetricUnavailable(str(e)) from None


def _cls(ctx: MetricContext) -> np.ndarray:
    assert ctx.classes is not None
    return np.asarray(ctx.classes)


def _y(ctx: MetricContext) -> np.ndarray:
    assert ctx.y is not None
    return ctx.y


def _p(ctx: MetricContext) -> np.ndarray:
    assert ctx.proba is not None
    return ctx.proba


def _f1(avg: Literal["macro", "weighted", "binary"]) -> Callable[[MetricContext], float]:
    def fn(ctx: MetricContext) -> float:
        cls = _cls(ctx)
        if avg == "binary" and len(cls) != 2:
            raise MetricUnavailable("f1_binary requires exactly two classes")
        return F.f1(_y(ctx), ctx.y_pred, cls, average=avg, pos_label=cls[-1])

    return fn


def _binary(
    name: str, fn: Callable[[np.ndarray, np.ndarray, object], float], *, neg: bool = False
) -> Callable[[MetricContext], float]:
    def wrapped(ctx: MetricContext) -> float:
        cls = _cls(ctx)
        if len(cls) != 2:
            raise MetricUnavailable(f"{name} requires exactly two classes")
        label = cls[0] if neg else cls[-1]
        return fn(_y(ctx), ctx.y_pred, label)

    return wrapped


def _regr(fn: Callable[[np.ndarray, np.ndarray], float]) -> Callable[[MetricContext], float]:
    return lambda ctx: fn(_y(ctx).astype(float), ctx.y_pred.astype(float))


_BUILTIN = [
    MetricDef(
        "accuracy",
        "classification",
        "higher",
        lambda c: F.accuracy(_y(c), c.y_pred),
        worst=0.0,
        best=1.0,
        description="Fraction of predictions matching the true label.",
    ),
    MetricDef(
        "balanced_accuracy",
        "classification",
        "higher",
        lambda c: F.balanced_accuracy(_y(c), c.y_pred),
        worst=0.0,
        best=1.0,
        description="Mean per-class recall over the classes present in the true labels.",
    ),
    MetricDef(
        "mcc",
        "classification",
        "higher",
        lambda c: F.mcc(_y(c), c.y_pred),
        worst=-1.0,
        best=1.0,
        description="Matthews correlation coefficient.",
    ),
    MetricDef(
        "f1_macro",
        "classification",
        "higher",
        _f1("macro"),
        worst=0.0,
        best=1.0,
        description="Unweighted mean per-class F1 over true and predicted labels.",
    ),
    MetricDef(
        "f1_weighted",
        "classification",
        "higher",
        _f1("weighted"),
        worst=0.0,
        best=1.0,
        description="Support-weighted mean per-class F1 over true and predicted labels.",
    ),
    MetricDef(
        "f1_binary",
        "classification",
        "higher",
        _f1("binary"),
        worst=0.0,
        best=1.0,
        description="F1 of the positive class classes_[-1].",
    ),
    MetricDef(
        "precision_macro",
        "classification",
        "higher",
        lambda c: F.precision_recall_macro(_y(c), c.y_pred)[0],
        worst=0.0,
        best=1.0,
        description="Unweighted mean per-class precision; classes never predicted score 0.",
    ),
    MetricDef(
        "recall_macro",
        "classification",
        "higher",
        lambda c: F.precision_recall_macro(_y(c), c.y_pred)[1],
        worst=0.0,
        best=1.0,
        description="Unweighted mean per-class recall; classes absent from true labels score 0.",
    ),
    MetricDef(
        "precision_binary",
        "classification",
        "higher",
        _binary("precision_binary", F.precision_binary),
        worst=0.0,
        best=1.0,
        description="Precision of the positive class classes_[-1]; 0 when none are predicted.",
    ),
    MetricDef(
        "recall_binary",
        "classification",
        "higher",
        _binary("recall_binary", F.recall_binary),
        worst=0.0,
        best=1.0,
        description="Recall (sensitivity) of the positive class classes_[-1]; 0 when absent.",
    ),
    MetricDef(
        "specificity",
        "classification",
        "higher",
        _binary("specificity", F.specificity, neg=True),
        worst=0.0,
        best=1.0,
        description="Recall of the negative class classes_[0], TN / (TN + FP); 0 when absent.",
    ),
    MetricDef(
        "auroc",
        "classification",
        "higher",
        lambda c: F.auroc(_y(c), _p(c), _cls(c)),
        needs_proba=True,
        worst=0.0,
        best=1.0,
        description="Binary AUROC, or one-vs-rest macro AUROC for multiclass.",
    ),
    MetricDef(
        "auprc",
        "classification",
        "higher",
        lambda c: F.auprc(_y(c), _p(c), _cls(c)),
        needs_proba=True,
        worst=0.0,
        best=1.0,
        description="Average precision (step-wise), OvR macro for multiclass.",
    ),
    MetricDef(
        "brier",
        "classification",
        "lower",
        lambda c: F.brier(_y(c), _p(c), _cls(c)),
        needs_proba=True,
        worst=None,
        best=0.0,
        description="Binary: mean (p_pos-y)^2; multiclass: mean sum_k (p_k-y_k)^2.",
    ),
    MetricDef(
        "nll",
        "classification",
        "lower",
        lambda c: F.nll(_y(c), _p(c), _cls(c)),
        needs_proba=True,
        best=0.0,
        description="Mean negative log probability of the true class (log loss).",
    ),
    MetricDef(
        "ece",
        "classification",
        "lower",
        lambda c: F.ece(_y(c), _p(c), _cls(c), 15, "uniform"),
        needs_proba=True,
        worst=1.0,
        best=0.0,
        description="Top-label expected calibration error (L1), 15 equal-width confidence bins.",
        definition={
            "confidence": "top-label",
            "n_bins": 15,
            "strategy": "uniform",
            "norm": "l1",
            "bins": "(lo, hi], first closed",
        },
    ),
    MetricDef(
        "ece_quantile",
        "classification",
        "lower",
        lambda c: F.ece(_y(c), _p(c), _cls(c), 15, "quantile"),
        needs_proba=True,
        worst=1.0,
        best=0.0,
        description="Top-label expected calibration error (L1), 15 equal-mass confidence bins.",
        definition={"confidence": "top-label", "n_bins": 15, "strategy": "quantile", "norm": "l1"},
    ),
    MetricDef(
        "aurc",
        "classification",
        "lower",
        lambda c: F.risk_coverage(_y(c), _p(c), _cls(c))[2],
        needs_proba=True,
        worst=1.0,
        best=0.0,
        description="Area under the risk–coverage curve.",
    ),
    MetricDef(
        "mae",
        "regression",
        "lower",
        _regr(F.mae),
        best=0.0,
        description="Mean absolute error.",
    ),
    MetricDef(
        "max_error",
        "regression",
        "lower",
        _regr(F.max_error),
        best=0.0,
        description="Largest absolute residual.",
    ),
    MetricDef(
        "medae",
        "regression",
        "lower",
        _regr(F.medae),
        best=0.0,
        description="Median absolute error.",
    ),
    MetricDef(
        "rmse",
        "regression",
        "lower",
        _regr(F.rmse),
        best=0.0,
        description="Root mean squared error.",
    ),
    MetricDef(
        "r2",
        "regression",
        "higher",
        _regr(F.r2),
        best=1.0,
        description="Coefficient of determination (1 is perfect, 0 matches predicting the mean).",
    ),
    # Label-free diagnostics (available in unlabelled runs)
    MetricDef(
        "mean_confidence",
        "classification",
        "higher",
        lambda c: float(np.mean(_p(c).max(axis=1))),
        needs_labels=False,
        needs_proba=True,
        worst=0.0,
        best=1.0,
        description="Mean top-label probability (diagnostic, not accuracy).",
    ),
    MetricDef(
        "prediction_entropy",
        "classification",
        "lower",
        lambda c: float(np.mean(-np.sum(_p(c) * np.log(np.clip(_p(c), 1e-12, 1)), axis=1))),
        needs_labels=False,
        needs_proba=True,
        best=0.0,
        description="Mean predictive entropy in nats (diagnostic).",
    ),
    MetricDef(
        "prediction_mean",
        "regression",
        "higher",
        lambda c: float(np.mean(c.y_pred.astype(float))),
        needs_labels=False,
        description="Mean prediction (diagnostic for label-free regression runs).",
    ),
]
for _m in _BUILTIN:
    register_metric(_m)


@dataclass
class MetricValue:
    name: str
    value: float | None
    direction: Direction
    skipped: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "direction": self.direction,
            "skipped": self.skipped,
        }


def compute_metrics(names: Iterable[str], ctx: MetricContext) -> dict[str, MetricValue]:
    """Compute metrics; unavailable ones are recorded as skipped with the reason."""
    out = {}
    for n in names:
        try:
            m = get_metric(n)
        except MetricUnavailable as e:
            out[n] = MetricValue(n, None, "higher", skipped=str(e))
            continue
        try:
            out[n] = MetricValue(n, m(ctx), m.direction)
        except MetricUnavailable as e:
            out[n] = MetricValue(n, None, m.direction, skipped=str(e))
    return out


def default_metrics(task: str, labelled: bool, has_proba: bool) -> list[str]:
    if not labelled:
        return (
            ["mean_confidence", "prediction_entropy"]
            if task == "classification"
            else ["prediction_mean"]
        )
    if task == "regression":
        return ["mae", "rmse", "r2"]
    base = ["accuracy", "balanced_accuracy", "f1_macro"]
    if has_proba:
        base += ["auroc", "auprc", "brier", "nll", "ece", "aurc"]
    return base
