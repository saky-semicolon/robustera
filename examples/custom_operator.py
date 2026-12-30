"""Writing and registering a custom scenario operator.

The operator below simulates a *stuck sensor*: with probability ``rate`` a reading is
replaced by the feature's median (a common failure mode of field devices).

    python examples/custom_operator.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from robustera import EvalData, Operator, StressTest, register_operator
from robustera.core.data import Table, TabularSchema
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios.base import OperatorResult, ParamSpec


@register_operator
class StuckSensor(Operator):
    """Replace readings by the feature median with probability ``rate``."""

    name = "stuck_sensor"
    modality = "tabular"
    label_policy = "preserves"  # labels stay valid after the perturbation
    cost_per_row = 0.02  # relative cost estimate used by the cost-aware search

    class Config(Operator.Config):  # static (non-searched) options, validated by pydantic
        features: list[str] | None = None

    def params(self) -> list[ParamSpec]:  # searched parameters and their legal ranges
        return [ParamSpec(name="rate", low=0.0, high=1.0, identity=0.0)]

    def apply(
        self,
        data: EvalData,
        values: dict[str, Any],
        rng: np.random.Generator,
        schema: TabularSchema | None,
    ) -> tuple[EvalData, OperatorResult]:
        if not isinstance(data.X, Table):
            raise InvalidScenarioError("stuck_sensor requires tabular data")
        table = data.X
        feats = self.config.features or table.names
        # draw from the supplied rng only: it implements common random numbers, so a higher
        # rate sticks a superset of the readings stuck at a lower rate
        u = rng.random((table.n_rows, len(feats)))
        updates = {}
        for j, f in enumerate(feats):
            col = table[f].astype(float).copy()
            col[u[:, j] < values["rate"]] = np.nanmedian(table[f].astype(float))
            updates[f] = col
        stuck = int((u < values["rate"]).sum())
        new = EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        )
        return new, OperatorResult(realised_severity=stuck / max(1, u.size))


X, y = load_breast_cancer(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
X_s, X_c, y_s, y_c = train_test_split(
    X_rest, y_rest, test_size=0.5, random_state=1, stratify=y_rest
)
model = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)

res = StressTest(
    model, scenarios=[{"operator": "stuck_sensor", "params": {"rate": [0.0, 1.0]}}]
).run(X_s, y_s, confirm=(X_c, y_c), metric="accuracy", threshold=0.9, budget=25, seed=0)
print(res)
curve = res.atlas.curves["stuck_sensor.rate"]  # one-dimensional sweep, observed points
for rate, acc, lo, hi, status in curve["points"]:
    print(f"rate={rate:.2f}  accuracy={acc:.3f}  margin CI=[{lo:+.3f}, {hi:+.3f}]  {status}")
print("stress AUC:", round(curve["stress_auc"], 4))
