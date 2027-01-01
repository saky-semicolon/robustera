"""Vectorised metric implementations (NumPy only).

They are re-implemented rather than imported from scikit-learn because they are called
thousands of times inside bootstraps; parity with scikit-learn is enforced by property
tests (``tests/property/test_metric_parity.py``).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import rankdata

from robustera.core.errors import MetricUnavailable


def _onehot(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(classes, y)
    idx = np.clip(idx, 0, len(classes) - 1)
    if not np.all(classes[idx] == y):
        raise MetricUnavailable("labels contain values not in the model's classes_")
    out = np.zeros((len(y), len(classes)))
    out[np.arange(len(y)), idx] = 1.0
    return out


def _sorted_classes(classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(classes, kind="stable")
    return classes[order], order


# ---------------------------------------------------------------- label metrics
def accuracy(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.mean(y == yp))


def confusion_counts(
    y: np.ndarray, yp: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-label true positives, predicted counts and true counts."""
    tp = np.array([np.sum((y == c) & (yp == c)) for c in labels], dtype=float)
    pred = np.array([np.sum(yp == c) for c in labels], dtype=float)
    true = np.array([np.sum(y == c) for c in labels], dtype=float)
    return tp, pred, true


def balanced_accuracy(y: np.ndarray, yp: np.ndarray) -> float:
    labels = np.unique(y)
    tp, _, true = confusion_counts(y, yp, labels)
    return float(np.mean(tp / true))


def mcc(y: np.ndarray, yp: np.ndarray) -> float:
    """Matthews correlation coefficient (binary and multiclass, sklearn convention)."""
    labels = np.union1d(np.unique(y), np.unique(yp))
    tp, pred, true = confusion_counts(y, yp, labels)
    c = float(np.sum(tp))
    s = float(len(y))
    t_sum = float(np.sum(true * pred))
    cov_ytyp = c * s - t_sum
    cov_ypyp = s * s - float(np.sum(pred * pred))
    cov_ytty = s * s - float(np.sum(true * true))
    if cov_ypyp == 0.0 or cov_ytty == 0.0:
        return 0.0
    return float(cov_ytyp / np.sqrt(cov_ypyp * cov_ytty))


def f1(
    y: np.ndarray,
    yp: np.ndarray,
    labels: np.ndarray,
    average: Literal["macro", "weighted", "binary", "micro"] = "macro",
    pos_label: object = None,
) -> float:
    """F1 with scikit-learn's ``zero_division=0`` convention.

    For ``macro``/``weighted`` the label set is the union of the true and predicted labels
    (scikit-learn's default). ``labels`` is accepted for API symmetry with the other
    metrics but not used.
    """
    if average == "micro":
        return accuracy(y, yp)
    if average == "binary":
        labs = np.array([pos_label])
    else:
        labs = np.union1d(np.unique(y), np.unique(yp))
        del labels
    tp, pred, true = confusion_counts(y, yp, labs)
    denom = pred + true
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(denom > 0, 2 * tp / denom, 0.0)
    if average == "binary":
        return float(f[0])
    if average == "weighted":
        return float(np.sum(f * true) / np.sum(true)) if true.sum() else 0.0
    return float(np.mean(f))


def precision_recall_macro(y: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
    labs = np.union1d(np.unique(y), np.unique(yp))
    tp, pred, true = confusion_counts(y, yp, labs)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(pred > 0, tp / pred, 0.0)
        r = np.where(true > 0, tp / true, 0.0)
    return float(np.mean(p)), float(np.mean(r))

def precision_binary(y: np.ndarray, yp: np.ndarray, pos_label: object) -> float:
    """Binary precision with scikit-learn's ``zero_division=0`` convention."""
    tp, pred, _ = confusion_counts(y, yp, np.array([pos_label]))
    return float(tp[0] / pred[0]) if pred[0] > 0 else 0.0


def recall_binary(y: np.ndarray, yp: np.ndarray, pos_label: object) -> float:
    """Binary recall (sensitivity) with scikit-learn's ``zero_division=0`` convention."""
    tp, _, true = confusion_counts(y, yp, np.array([pos_label]))
    return float(tp[0] / true[0]) if true[0] > 0 else 0.0


def specificity(y: np.ndarray, yp: np.ndarray, neg_label: object) -> float:
    """Binary specificity (recall of the negative class), ``zero_division=0``."""
    return recall_binary(y, yp, neg_label)


# ---------------------------------------------------------------- score metrics
def binary_auroc(y01: np.ndarray, score: np.ndarray) -> float:
    """AUROC via the Mann–Whitney U statistic (ties get average ranks)."""
    n1 = int(y01.sum())
    n0 = len(y01) - n1
    if n1 == 0 or n0 == 0:
        raise MetricUnavailable("AUROC undefined: only one class present")
    r = rankdata(score)
    return float((r[y01 == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Binary AUROC on the positive class (``classes[1]``) or one-vs-rest macro AUROC."""
    if len(classes) == 2:
        return binary_auroc((y == classes[1]).astype(int), proba[:, 1])
    present = np.unique(y)
    if len(present) < len(classes):
        raise MetricUnavailable("multiclass AUROC undefined: not all classes present")
    return float(
        np.mean([binary_auroc((y == c).astype(int), proba[:, k]) for k, c in enumerate(classes)])
    )


def binary_average_precision(y01: np.ndarray, score: np.ndarray) -> float:
    """Average precision, identical to scikit-learn's step-wise definition."""
    n_pos = int(y01.sum())
    if n_pos == 0:
        raise MetricUnavailable("AUPRC undefined: no positive samples")
    order = np.argsort(-score, kind="mergesort")
    s, t = score[order], y01[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(t)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def auprc(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    if len(classes) == 2:
        return binary_average_precision((y == classes[1]).astype(int), proba[:, 1])
    present = np.unique(y)
    if len(present) < len(classes):
        raise MetricUnavailable("multiclass AUPRC undefined: not all classes present")
    return float(
        np.mean(
            [
                binary_average_precision((y == c).astype(int), proba[:, k])
                for k, c in enumerate(classes)
            ]
        )
    )


def brier(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Binary: mean (p_pos - y)^2 (scikit-learn convention). Multiclass: Brier's original
    definition, mean over rows of sum_k (p_k - 1[y=k])^2 (range [0, 2])."""
    if len(classes) == 2:
        return float(np.mean((proba[:, 1] - (y == classes[1])) ** 2))
    cls_sorted, order = _sorted_classes(classes)
    oh = _onehot(y, cls_sorted)
    return float(np.mean(np.sum((proba[:, order] - oh) ** 2, axis=1)))


def nll(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Negative log-likelihood (log loss); probabilities clipped to [eps, 1-eps] with
    ``eps`` = float64 machine epsilon, then renormalised (scikit-learn convention)."""
    cls_sorted, order = _sorted_classes(classes)
    oh = _onehot(y, cls_sorted)
    p = proba[:, order]
    eps = np.finfo(p.dtype).eps
    p = np.clip(p, eps, 1 - eps)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.sum(oh * np.log(p), axis=1)))


def ece(
    y: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 15,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> float:
    """Top-label expected calibration error (L1), Guo et al. (2017) binning.

    Confidence = max predicted probability; bins are ``(lo, hi]`` (first bin closed);
    ``uniform`` uses equal-width bins on [0, 1], ``quantile`` equal-mass bins. Note the
    estimator is biased and depends on the binning: compare ECE only at equal settings.
    """
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[np.argmax(proba, axis=1)]
    correct = (pred == y).astype(float)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    total = 0.0
    n = len(conf)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(
    y: np.ndarray, proba: np.ndarray, classes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Selective-classification risk–coverage curve and its area (AURC; lower is better).

    Rows are ranked by confidence (max probability); at coverage k/n the risk is the error
    rate among the k most confident predictions. Ties are broken by stable ordering.
    """
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[np.argmax(proba, axis=1)]
    err = (pred != y).astype(float)
    order = np.argsort(-conf, kind="mergesort")
    cum = np.cumsum(err[order])
    k = np.arange(1, len(y) + 1)
    risk = cum / k
    coverage = k / len(y)
    return coverage, risk, float(np.mean(risk))


# ---------------------------------------------------------------- regression
def mae(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yp)))


def max_error(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.max(np.abs(y - yp)))


def medae(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.median(np.abs(y - yp)))


def rmse(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yp) ** 2)))


def r2(y: np.ndarray, yp: np.ndarray) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        raise MetricUnavailable("R² undefined: constant target")
    return 1.0 - float(np.sum((y - yp) ** 2)) / ss_tot


# ---------------------------------------------------------------- curves
def stress_auc(severity: np.ndarray, values: np.ndarray, lo: float, hi: float) -> float:
    """Normalised area under a metric-vs-severity curve on the declared range ``[lo, hi]``.

    Points are sorted by severity, repeated severities averaged and the curve linearly
    interpolated. The result is divided by ``hi - lo`` so it stays in metric units (e.g. an
    accuracy-like number). Requires observations at or beyond both ends of the range.
    """
    if not hi > lo:
        raise MetricUnavailable("stress AUC needs hi > lo")
    s = np.asarray(severity, dtype=float)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(s) & np.isfinite(v)
    s, v = s[ok], v[ok]
    if s.size < 2 or s.min() > lo + 1e-12 or s.max() < hi - 1e-12:
        raise MetricUnavailable(f"stress AUC needs observations covering [{lo}, {hi}]")
    us = np.unique(s)
    uv = np.array([v[s == x].mean() for x in us])
    grid = np.union1d(us[(us > lo) & (us < hi)], [lo, hi])
    gv = np.interp(grid, us, uv)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]  # noqa: NPY201
    return float(trapezoid(gv, grid) / (hi - lo))
