# Examples

Each example runs on a laptop CPU in seconds, offline, with scikit-learn's bundled
datasets or generated texts.

| Example | What it shows | Run it |
|---|---|---|
| [`quickstart.py`](quickstart.py) | The Python API end to end: search, confirmation, decision, HTML report, replay | `python examples/quickstart.py` |
| [`text_classifier.py`](text_classifier.py) | Stress-testing a text classifier with typos and missing words | `python examples/text_classifier.py` |
| [`custom_operator.py`](custom_operator.py) | Writing and registering your own perturbation operator | `python examples/custom_operator.py` |
| [`configs/breast_cancer_hgb.yaml`](configs/breast_cancer_hgb.yaml) | A CLI release gate with an operating envelope | `robustera run examples/configs/breast_cancer_hgb.yaml` |
| [`configs/compare_models.yaml`](configs/compare_models.yaml) | Paired comparison of several models | `robustera compare examples/configs/compare_models.yaml` |

Executed notebooks (tabular, model comparison, vision with PyTorch) are in
[`docs/tutorials`](../docs/tutorials/).

To make a config for your own data, run `robustera init`.
