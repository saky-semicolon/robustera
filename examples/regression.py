"""Regression example: find where a gradient-boosting model stops meeting its RMSE gate.

Runs fully offline (uses a dataset bundled with scikit-learn) in well under a minute.

    python examples/regression.py
"""

from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from robustera import StressTest

X, y = load_diabetes(return_X_y=True)
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.6, random_state=0)
# two independent evaluation splits: one to SEARCH for failures, one to CONFIRM them
X_search, X_holdout, y_search, y_holdout = train_test_split(
    X_rest, y_rest, test_size=0.5, random_state=1
)

model = HistGradientBoostingRegressor(random_state=0).fit(X_train, y_train)

report = StressTest(
    model,
    task="regression",
    scenarios=[
        {"operator": "mcar", "params": {"rate": [0.0, 0.6]}},  # missing values
        {"operator": "gaussian_noise", "params": {"scale": [0.0, 1.5]}},  # sensor noise
    ],
).run(
    X_search,
    y_search,
    confirm=(X_holdout, y_holdout),
    metric="rmse",
    threshold=80.0,
    # the conditions the model MUST handle: a failure confirmed inside this envelope fails
    # the run. Failures beyond it (the scenario ranges above are wider) are mapped and
    # reported but do not block release.
    envelope={"mcar.rate": [0.0, 0.2], "gaussian_noise.scale": [0.0, 0.5]},
    budget=60,
    seed=42,
)

print(report)
for line in report.reasons:
    print(" -", line)
s = report.summary()
print(
    f"observed failures: {s['observed_failures']} in {s['failure_regions']} region(s); "
    f"confirmed on holdout: {s['confirmed_failures']}/{s['confirmation_family']}"
)
if report.atlas.least_severe_failure:
    print("least severe observed failure:", report.atlas.least_severe_failure["description"])
report.export("regression_report.html")
report.save("regression_run")  # replayable evidence bundle
print("wrote regression_report.html and regression_run/")
