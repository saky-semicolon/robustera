"""Metric registry tests."""

import numpy as np
import pytest
from sklearn.metrics import precision_score, recall_score

from robustera.core.errors import MetricUnavailable
from robustera.metrics import METRICS, get_metric
from robustera.metrics.registry import MetricContext


def test_metrics_all_have_descriptions() -> None:
    missing = [name for name in METRICS.names() if not get_metric(name).description.strip()]
    assert not missing, f"metrics without a description: {missing}"


def test_binary_precision_recall_specificity_parity() -> None:
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    classes = np.array([0, 1])
    ctx = MetricContext(task="classification", y=y, y_pred=y_pred, classes=classes)

    assert get_metric("precision_binary")(ctx) == pytest.approx(
        precision_score(y, y_pred, pos_label=1, zero_division=0)
    )
    assert get_metric("recall_binary")(ctx) == pytest.approx(
        recall_score(y, y_pred, pos_label=1, zero_division=0)
    )
    assert get_metric("specificity")(ctx) == pytest.approx(
        recall_score(y, y_pred, pos_label=0, zero_division=0)
    )


def test_binary_metrics_no_predicted_positives() -> None:
    y = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    classes = np.array([0, 1])
    ctx = MetricContext(task="classification", y=y, y_pred=y_pred, classes=classes)

    assert get_metric("precision_binary")(ctx) == 0.0
    assert get_metric("recall_binary")(ctx) == 0.0
    assert get_metric("specificity")(ctx) == 1.0


@pytest.mark.parametrize("name", ["precision_binary", "recall_binary", "specificity"])
def test_binary_metrics_reject_multiclass(name: str) -> None:
    y = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 2])
    classes = np.array([0, 1, 2])
    ctx = MetricContext(task="classification", y=y, y_pred=y_pred, classes=classes)

    with pytest.raises(MetricUnavailable, match="exactly two classes"):
        get_metric(name)(ctx)
