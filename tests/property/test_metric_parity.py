"""Metric parity with scikit-learn on randomised inputs."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn import metrics as M

from robustera.metrics import functional as F
from robustera.metrics.registry import MetricContext, get_metric

TOL = 1e-10


@st.composite
def clf_case(draw):
    k = draw(st.integers(2, 4))
    n = draw(st.integers(k * 3, 120))
    seed = draw(st.integers(0, 10_000))
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.arange(k), rng.integers(0, k, n - k)])
    rng.shuffle(y)
    # ties included on purpose: quantised probabilities
    p = rng.dirichlet(np.ones(k), n)
    if draw(st.booleans()):
        p = np.round(p, 1) + 1e-3
        p /= p.sum(axis=1, keepdims=True)
    return y, p, np.arange(k)


@settings(max_examples=150, deadline=None)
@given(clf_case())
def test_label_metrics(case):
    y, p, cls = case
    yp = cls[p.argmax(1)]
    assert abs(F.accuracy(y, yp) - M.accuracy_score(y, yp)) < TOL
    assert abs(F.balanced_accuracy(y, yp) - M.balanced_accuracy_score(y, yp)) < TOL
    assert abs(F.mcc(y, yp) - M.matthews_corrcoef(y, yp)) < TOL
    for avg in ("macro", "weighted"):
        ref = M.f1_score(y, yp, average=avg, zero_division=0)
        assert abs(F.f1(y, yp, cls, average=avg) - ref) < TOL
    pr, rc = F.precision_recall_macro(y, yp)
    assert abs(pr - M.precision_score(y, yp, average="macro", zero_division=0)) < TOL
    assert abs(rc - M.recall_score(y, yp, average="macro", zero_division=0)) < TOL


@settings(max_examples=150, deadline=None)
@given(clf_case())
def test_score_metrics(case):
    y, p, cls = case
    if len(cls) == 2:
        assert abs(F.auroc(y, p, cls) - M.roc_auc_score(y, p[:, 1])) < TOL
        assert abs(F.auprc(y, p, cls) - M.average_precision_score(y, p[:, 1])) < TOL
        assert abs(F.brier(y, p, cls) - M.brier_score_loss(y, p[:, 1])) < TOL
        yp = cls[p.argmax(1)]
        assert (
            abs(F.f1(y, yp, cls, "binary", pos_label=1) - M.f1_score(y, yp, zero_division=0)) < TOL
        )
    else:
        assert abs(F.auroc(y, p, cls) - M.roc_auc_score(y, p, multi_class="ovr")) < TOL
        oh = np.eye(len(cls))[y]
        assert abs(F.brier(y, p, cls) - np.mean(np.sum((p - oh) ** 2, 1))) < TOL
    assert abs(F.nll(y, p, cls) - M.log_loss(y, p, labels=cls)) < 1e-9


@settings(max_examples=100, deadline=None)
@given(st.integers(5, 200), st.integers(0, 10_000))
def test_regression_metrics(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    yp = y + rng.normal(scale=0.5, size=n)
    assert abs(F.mae(y, yp) - M.mean_absolute_error(y, yp)) < TOL
    assert abs(F.max_error(y, yp) - M.max_error(y, yp)) < TOL
    assert abs(F.medae(y, yp) - M.median_absolute_error(y, yp)) < TOL
    mape_ref = M.mean_absolute_percentage_error(y, yp)
    assert abs(F.mape(y, yp) - mape_ref) < TOL * max(1.0, abs(mape_ref))
    assert abs(F.rmse(y, yp) - np.sqrt(M.mean_squared_error(y, yp))) < TOL
    assert abs(F.r2(y, yp) - M.r2_score(y, yp)) < TOL


def test_ece_reference_implementation():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(3), 500)
    y = np.array([rng.choice(3, p=row) for row in p])
    cls = np.arange(3)
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, 16)
    ref = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ref += m.mean() * abs(acc[m].mean() - conf[m].mean())
    assert abs(F.ece(y, p, cls, 15, "uniform") - ref) < 1e-12
    # perfectly calibrated one-hot predictions that are always right -> ECE 0
    y2 = np.arange(30) % 3
    assert F.ece(y2, np.eye(3)[y2], cls) == 0.0
    assert 0 <= F.ece(y, p, cls, 10, "quantile") <= 1


def test_risk_coverage():
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.55, 0.45]])
    cov, risk, aurc = F.risk_coverage(y, p, np.arange(2))
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0, 0, 1 / 3, 1 / 4])
    assert abs(aurc - np.mean(risk)) < 1e-15


def test_stress_auc():
    s = np.array([0.0, 0.5, 1.0])
    v = np.array([1.0, 0.5, 0.0])
    assert abs(F.stress_auc(s, v, 0.0, 1.0) - 0.5) < 1e-12
    assert abs(F.stress_auc(s, v, 0.0, 0.5) - 0.75) < 1e-12
    import pytest

    from robustera.core.errors import MetricUnavailable

    with pytest.raises(MetricUnavailable):
        F.stress_auc(np.array([0.2, 0.5]), np.array([1.0, 0.5]), 0.0, 1.0)
    with pytest.raises(MetricUnavailable):
        F.stress_auc(s, v, 1.0, 0.0)


def test_registry_skip_semantics():
    import pytest

    from robustera.core.errors import MetricUnavailable
    from robustera.metrics import compute_metrics

    ctx = MetricContext(
        task="classification",
        y=np.array([0, 0]),
        y_pred=np.array([0, 0]),
        proba=None,
        classes=np.array([0, 1]),
    )
    out = compute_metrics(["accuracy", "auroc", "mae", "nope"], ctx)
    assert out["accuracy"].value == 1.0
    assert "predict_proba" in out["auroc"].skipped
    assert "regression" in out["mae"].skipped
    assert "unknown" in out["nope"].skipped
    unl = MetricContext(
        task="classification",
        y=None,
        y_pred=np.array([0]),
        proba=np.array([[0.7, 0.3]]),
        classes=np.array([0, 1]),
    )
    assert "labels" in compute_metrics(["accuracy"], unl)["accuracy"].skipped
    assert abs(get_metric("mean_confidence")(unl) - 0.7) < 1e-12
    with pytest.raises(MetricUnavailable):
        get_metric("auroc")(
            MetricContext(
                task="classification",
                y=np.array([1, 1]),
                y_pred=np.array([1, 1]),
                proba=np.array([[0.2, 0.8], [0.4, 0.6]]),
                classes=np.array([0, 1]),
            )
        )
