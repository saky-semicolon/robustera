"""Regression example: how much input noise can a ridge model take?

Run from the repository root after installing the package:

    python examples/regression.py
"""

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from robustera import find_failure_boundary

X, y = load_diabetes(return_X_y=True)
X_train, X_eval, y_train, y_eval = train_test_split(
    X, y, test_size=0.3, random_state=0
)

model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(X_train, y_train)

result = find_failure_boundary(
    model,
    X_eval,
    y_eval,
    metric="rmse",
    threshold=70.0,
    scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0.0, 1.0]}}],
    budget="quick",
    seed=0,
)

print(result.summary())
