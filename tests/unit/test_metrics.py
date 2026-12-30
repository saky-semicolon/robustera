"""Metric registry tests."""

import numpy as np
from sklearn import metrics as sk_metrics

from robustera.metrics import METRICS, get_metric
from robustera.metrics import functional as F
from robustera.metrics.registry import MetricContext


def test_metrics_all_have_descriptions() -> None:
    missing = [name for name in METRICS.names() if not get_metric(name).description.strip()]
    assert not missing, f"metrics without a description: {missing}"


def test_mape_matches_sklearn_including_zero_target() -> None:
    y = np.array([0.0, 100.0, 50.0])
    yp = np.array([1.0, 110.0, 40.0])
    expected = sk_metrics.mean_absolute_percentage_error(y, yp)
    result = F.mape(y, yp)
    assert np.isfinite(result)
    assert abs(result - expected) < 1e-12 * max(1.0, abs(expected))
    # Registered as a lower-is-better regression metric; 0.1 means 10%.
    assert get_metric("mape").direction == "lower"
    assert get_metric("mape").task == "regression"
    ctx = MetricContext(task="regression", y=y, y_pred=yp)
    assert abs(get_metric("mape")(ctx) - expected) < 1e-12 * max(1.0, abs(expected))
    assert F.mape(y, y) == 0.0
