"""Generate and execute the tutorial notebooks (outputs are real, produced by this run).

python docs/tutorials/build_notebooks.py          # writes docs/tutorials/*.ipynb
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

NOTEBOOKS = {
    "01_tabular_quickstart.ipynb": [
        md(
            "# 1 · Tabular quickstart\n\nFind where a gradient-boosting classifier drops below "
            "`f1_macro = 0.90` under missing values and sensor noise, then confirm the "
            "failures on an independent holdout."
        ),
        code("""from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from robustera import StressTest

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
X_search, X_hold, y_search, y_hold = train_test_split(X_rest, y_rest, test_size=0.5,
                                                      random_state=1, stratify=y_rest)
model = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)"""),
        md(
            "Two splits, two roles: the **search** split is used to explore the space; the "
            "**holdout** is touched only after the confirmation family has been locked."
        ),
        code("""st = StressTest(model, task="classification", scenarios=[
    {"operator": "mcar", "name": "missing", "params": {"rate": [0.0, 0.6]}},
    {"operator": "gaussian_noise", "name": "noise", "params": {"scale": [0.0, 1.5]}},
])
report = st.run(X_search, y_search, confirm=(X_hold, y_hold),
                metric="f1_macro", threshold=0.90, budget=60, seed=42,
                envelope={"missing.rate": [0.0, 0.2], "noise.scale": [0.0, 0.3]})
report"""),
        md(
            "`report` renders as HTML in Jupyter. The decision takes the declared operating "
            "*envelope* into account: only confirmed failures inside it fail the run."
        ),
        code("""print(report.decision, report.reasons)
s = report.summary()
{k: s[k] for k in ("evaluations", "observed_failures", "failure_regions",
                   "confirmed_failures", "confirmation_family")}"""),
        md(
            "## Observed vs predicted vs unknown\n\nThe atlas keeps the three apart. "
            "Predicted regions are surrogate interpolations, not guarantees."
        ),
        code("""pred = report.atlas.predicted
{k: round(pred[k], 3) for k in ("fraction_predicted_fail", "fraction_predicted_pass",
                                "fraction_unknown")}"""),
        code("""for e in report.confirmation["scenarios"][:5]:
    print(f"{e['description']:<48} holdout margin {e['margin']:+.4f}  "
          f"p_adj={e['p_adjusted']:.4f}  confirmed={e['confirmed']}")"""),
        md("## Evidence bundle and replay"),
        code("""import pathlib
import tempfile

from robustera.core.replay import replay

out = pathlib.Path(tempfile.mkdtemp()) / "bundle"
report.save(out)
rep = replay(out, model, (X_search, y_search), (X_hold, y_hold))
rep.to_dict()["ok"], rep.n_matched, rep.n_checked"""),
    ],
    "02_model_comparison.ipynb": [
        md(
            "# 2 · Paired model comparison\n\nBoth models see *identical* perturbed samples "
            "(same scenario, same random masks, same bootstrap rows), so differences are "
            "paired and much less noisy than comparing two separate runs."
        ),
        code("""from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from robustera.core.compare import compare_models

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_ev, y_tr, y_ev = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
models = {
    "logreg": make_pipeline(SimpleImputer(), StandardScaler(),
                            LogisticRegression(max_iter=3000)).fit(X_tr, y_tr),
    "boosting": HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr),
}
cmp = compare_models(models, X_ev, y_ev, metric="accuracy", n_scenarios=12, seed=0,
                     scenarios=[{"operator": "mcar", "params": {"rate": [0.0, 0.5]}},
                                {"operator": "gaussian_noise", "params": {"scale": [0.0, 1.0]}}])
cmp.to_dict()["summary"]"""),
        code("""pair, rows = next(iter(cmp.pairs.items()))
print(pair)
for r in rows[:6]:
    print(f"{r['scenario']:<44} diff={r['estimate']:+.4f} [{r['lower']:+.4f}, {r['upper']:+.4f}]"
          f"  p_adj={r['p_adjusted']:.4f}  significant={r['significant']}")"""),
        md(
            "Holm correction is applied across scenarios for each pair; the number of "
            "bootstrap replicates is raised automatically so that significance is attainable."
        ),
    ],
    "03_vision_torch.ipynb": [
        md(
            "# 3 · Image model (PyTorch)\n\nA small CNN on 8×8 digits, stressed by blur and "
            "sensor noise. Requires `pip install robustera[torch]`. The adapter defaults to CPU. "
            'Pass `device="auto"` to `TorchAdapter` to prefer CUDA, then Apple MPS, then CPU.'
        ),
        code("""import numpy as np
import torch
from sklearn.datasets import load_digits

from robustera import StressTest
from robustera.adapters.torch import TorchAdapter

d = load_digits()
imgs = (d.images / 16.0).astype(np.float32)
y = d.target
perm = np.random.default_rng(0).permutation(len(y))
tr, se, co = perm[:900], perm[900:1350], perm[1350:]
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(),
                          torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(256, 10))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
xt, yt = torch.from_numpy(imgs[tr, None]), torch.from_numpy(y[tr])
for _ in range(150):
    opt.zero_grad()
    torch.nn.functional.cross_entropy(net(xt), yt).backward()
    opt.step()
adapter = TorchAdapter(net, classes=list(range(10)))
float((adapter.predict(imgs[se]) == y[se]).mean())"""),
        md(
            "Images are `(N, H, W)` arrays in [0, 1]; the adapter adds the channel axis "
            "(NHWC → NCHW) and applies softmax."
        ),
        code("""report = StressTest(adapter, task="classification", scenarios=[
    {"operator": "gaussian_blur", "params": {"sigma": [0.0, 1.5]}},
    {"operator": "sensor_noise", "params": {"sigma": [0.0, 0.3]}},
]).run(imgs[se], y[se], confirm=(imgs[co], y[co]), metric="accuracy", threshold=0.90,
       budget=40, seed=0)
print(report)
report.atlas.least_severe_failure["description"] if report.atlas.least_severe_failure else None"""),
    ],
}


def main() -> int:
    for name, cells in NOTEBOOKS.items():
        nb = nbformat.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
        with tempfile.TemporaryDirectory() as tmp:
            NotebookClient(
                nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": tmp}}
            ).execute()
        nbformat.write(nb, HERE / name)
        print("executed", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
