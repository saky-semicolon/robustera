<p align="center">
  <img src="https://raw.githubusercontent.com/saky-semicolon/robustera/main/docs/assets/logo.svg" alt="Robustera logo" width="120">
</p>

<h1 align="center">Robustera</h1>

<p align="center">
  <strong>Find where your ML model stops being good enough, and prove it.</strong><br>
  Budget-aware search for failure boundaries, independent confirmation, replayable evidence.
</p>

<p align="center">
  <a href="https://pypi.org/project/robustera/"><img src="https://img.shields.io/pypi/v/robustera?color=3776ab" alt="PyPI version"></a>
  <a href="https://github.com/saky-semicolon/robustera/actions/workflows/ci.yml"><img src="https://github.com/saky-semicolon/robustera/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://saky-semicolon.github.io/robustera/"><img src="https://img.shields.io/badge/docs-mkdocs-4f46e5" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-3776ab" alt="Python 3.10 to 3.14">
  <a href="https://github.com/saky-semicolon/robustera/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0f766e" alt="License: Apache 2.0"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <img src="https://img.shields.io/badge/types-mypy%20checked-2a6db2" alt="Type checked with mypy">
  <img src="https://img.shields.io/badge/telemetry-none-0f766e" alt="No telemetry">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#validation">Validation</a> ·
  <a href="https://saky-semicolon.github.io/robustera/">Documentation</a> ·
  <a href="https://github.com/saky-semicolon/robustera/blob/main/CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/saky-semicolon/robustera/main/docs/assets/demo-run.svg" alt="robustera run: a readable pass/fail verdict, confirmed failures, and a verified replay" width="820">
</p>

Accuracy on a clean test set says little about how a model behaves when sensors get
noisy, values go missing or the data drifts. **Robustera** stress-tests a trained model
under realistic perturbations and answers a release question:

> *Under which conditions does this model stop meeting its requirement, how sure are we,
> and can someone else reproduce the answer?*

You state the requirement (for example `accuracy ≥ 0.90`) and the conditions the model
**must** handle (for example up to 10% missing values). Robustera then finds where the model
breaks, confirms each failure on data the search never saw, and gives a verdict a CI
pipeline can act on: `pass`, `fail`, `inconclusive` or `invalid`.

## Key features

- **Focused search.** Robustera spends its limited number of model evaluations near the
  point where the model starts to fail, instead of testing a fixed grid. Grid, random,
  Sobol and level-set searchers are included for comparison.
- **Independent confirmation.** A suspected failure is first recorded (hashed) and then
  tested again on separate holdout data that the search never used. A one-sided bootstrap
  test with Holm correction keeps the false-alarm rate under control, and that rate is
  [measured](https://saky-semicolon.github.io/robustera/validation/).
- **A clear release decision.** Exit codes `0 / 1 / 2` let a CI pipeline act on the result.
  Failures inside the conditions you declared (the operating envelope) block a release.
  Failures outside it are reported but do not block.
- **Reproducible results.** `robustera replay` re-runs every evaluation, checks the data
  and model fingerprints, and derives the decision again.
- **Easy setup.** `robustera init` asks a few questions and writes a commented config file.
  It can measure your model's score on clean data to help you choose a threshold.
- **Offline and safe by default.** No cloud service, LLM or telemetry. Configs are read
  with safe YAML only. Pickled models load only with an explicit flag and a matching SHA-256.

## Quickstart

```bash
pip install robustera                 # Python 3.10–3.14
# latest development version: pip install git+https://github.com/saky-semicolon/robustera

robustera init                        # answer ~8 questions -> robustera.yaml
robustera run robustera.yaml          # live progress, then a readable verdict
robustera open robustera_runs/<name>  # the full HTML report in your browser
```

<details>
<summary><b>See the setup wizard</b> (real output, wine dataset)</summary>
<p align="center"><img src="https://raw.githubusercontent.com/saky-semicolon/robustera/main/docs/assets/demo-init.svg" alt="robustera init: the interactive setup wizard" width="640"></p>
</details>

### From Python

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from robustera import StressTest, replay

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
X_search, X_hold, y_search, y_hold = train_test_split(X_rest, y_rest, test_size=0.5,
                                                      random_state=1, stratify=y_rest)
model = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)

report = StressTest(model, task="classification", scenarios=[
    {"operator": "mcar", "params": {"rate": [0.0, 0.6]}},             # missing values
    {"operator": "gaussian_noise", "params": {"scale": [0.0, 1.5]}},  # sensor noise
]).run(
    X_search, y_search,                    # data the search explores
    confirm=(X_hold, y_hold),              # independent data that confirms failures
    metric="f1_macro", threshold=0.90,     # the requirement
    envelope={"mcar.rate": [0.0, 0.2],     # what the model MUST handle
              "gaussian_noise.scale": [0.0, 0.5]},
    budget=60, seed=42,
)

print(report.decision, report.reasons)   # pass / fail / inconclusive / invalid, and why
report.export("report.html")             # or .json / .csv / .tex (.pdf figures need [plot])
report.save("run_bundle")                # replayable evidence bundle

# Later, or on another machine: re-run every evaluation and re-derive the decision.
check = replay("run_bundle", model, (X_search, y_search), confirm=(X_hold, y_hold))
assert check.ok and check.conclusions_verified
```

This example takes about 10 seconds on a laptop CPU. A longer, commented version is
[`examples/quickstart.py`](https://github.com/saky-semicolon/robustera/blob/main/examples/quickstart.py).

### In CI and pytest

```yaml
# .github/workflows/model-gate.yml (excerpt)
- run: pip install robustera
- run: robustera run configs/release_gate.yaml   # exit 1 blocks the merge
```

```python
import pytest

@pytest.mark.robustera
def test_tolerates_mild_missingness(robustera_assert, model, search_split, holdout_split):
    robustera_assert(model, *search_split, confirm=holdout_split,
                     metric="accuracy", threshold=0.90, budget=30,
                     scenarios=[{"operator": "mcar", "params": {"rate": [0.0, 0.1]}}])
```

When output is piped (as in CI), commands print JSON; on a terminal they print the
readable summary. `--format text|json` forces either.

## How it works

A run goes through these steps:

1. **Baseline.** Measure the model on clean data against your requirement.
2. **Sweeps and envelope probe.** Vary one condition at a time, then test the corners and
   interior of the operating envelope (the conditions the model must handle).
3. **Adaptive search.** Spend the evaluation budget near the boundary between pass and fail.
4. **Shrinking.** Move each failure toward the clean baseline to find the mildest
   condition that still fails.
5. **Locking.** Fix the list of suspected failures and record its SHA-256 hash.
6. **Confirmation.** Test the locked failures on the independent holdout data.
7. **Decision and evidence.** Report `pass`, `fail`, `inconclusive` or `invalid`, and save a
   report and a replayable evidence bundle.

| Decision | Exit | When |
|---|:---:|---|
| `pass` | 0 | No failure inside the envelope was confirmed at level α |
| `fail` | 1 | The clean model misses the requirement, the model crashes inside the envelope, or an in-envelope failure is confirmed |
| `inconclusive` | 1 | In-envelope failures, or the envelope's worst corner, could not all be tested within the budget |
| `invalid` | 2 | The run could not produce a decision (bad config or data) |

Declare an envelope: without one, failures are reported but only the clean model decides
the outcome, and the reason says so. Details: [Concepts](https://saky-semicolon.github.io/robustera/concepts/).

## What is included

| Area | Contents |
|---|---|
| **Models** | scikit-learn estimators and pipelines, any Python callable, PyTorch modules |
| **Tabular perturbations** | `mcar`, `mar`, `mnar`, `feature_dropout`, `group_dropout`, `gaussian_noise`, `affine_shift`, `quantize`, `category_shift`, `subgroup_reweight` |
| **Image perturbations** | `gaussian_blur`, `jpeg`, `brightness`, `contrast`, `occlusion`, `sensor_noise`, `salt_pepper` |
| **Text perturbations** | `char_typos`, `word_dropout` (Python API, with texts wrapped in `TextArray`) |
| **Search** | `afbd` (default), `lse`, `sobol`, `random`, `grid`; checkpoint and resume; deterministic cache |
| **Statistics** | row, cluster and block bootstrap; paired differences; Holm and Benjamini–Hochberg; per-gate tests; Wilson intervals; subgroup minimum support |
| **Metrics** | accuracy, balanced accuracy, MCC, F1, precision, recall, AUROC, AUPRC, Brier, NLL, ECE, AURC, MAE, MedAE, Max Error (`max_error`), RMSE, R² (parity-tested against scikit-learn) |
| **Reports** | self-contained HTML (no JavaScript), JSON with a schema, CSV, LaTeX, PDF/SVG/PNG figures |
| **CLI** | `init`, `run`, `validate`, `replay`, `show`, `open`, `compare`, `operators`, `metrics`, `schema`, `version` |

Add your own perturbation by subclassing `robustera.Operator`: see
[Extending](https://saky-semicolon.github.io/robustera/extending/).

## Validation

Robustera's own correctness is tested end to end against planted failures whose answers
are known in closed form (see [docs/validation.md](https://saky-semicolon.github.io/robustera/validation/)).

| Check | Result |
|---|---|
| Pre-registered validation checks | **149 / 156 pass**; each failure investigated with a committed control |
| False alarms at the exact boundary | **2.6%** pooled over 5,370 null runs (α = 5%) |
| Detection of clear failures (−4.5 SE) | about **97%** of runs; marginal failures less often ([power table](https://saky-semicolon.github.io/robustera/validation/)) |
| Model comparison | 540 / 540 true differences detected; 0 / 60 false alarms on an equal pair |

Benchmarks report negative results too ([docs/benchmarks.md](https://saky-semicolon.github.io/robustera/benchmarks/)). The
adaptive searcher beats grid search (18 of 30 synthetic cells, never significantly worse) but is **not**
better than the level-set (`lse`) baseline, and the original target of 20% fewer
evaluations was **not** met. Known limits are listed in
[docs/limitations.md](https://saky-semicolon.github.io/robustera/limitations/). In short: `pass` means *no failure was
confirmed*, not *proven safe*.

## Documentation

| | |
|---|---|
| [Getting started](https://saky-semicolon.github.io/robustera/getting-started/) | Install, the wizard, reading a result |
| [Concepts](https://saky-semicolon.github.io/robustera/concepts/) | Margins, envelopes, search, confirmation, replay |
| [CLI reference](https://saky-semicolon.github.io/robustera/cli/) | Every command and option |
| [Configuration](https://saky-semicolon.github.io/robustera/configuration/) | The YAML format |
| [Tutorials](https://saky-semicolon.github.io/robustera/tutorials/) | Executed notebooks: tabular, model comparison, vision |
| [Extending](https://saky-semicolon.github.io/robustera/extending/) | Operators, metrics, adapters, searchers |
| [Security](https://github.com/saky-semicolon/robustera/blob/main/SECURITY.md) | Threat model and reporting |

## Roadmap

Planned next: a Zenodo DOI for citation, benchmarks on public OpenML and real-shift
datasets, and more perturbation families. See [ROADMAP.md](https://github.com/saky-semicolon/robustera/blob/main/ROADMAP.md). Ideas and votes are welcome in
[Discussions](https://github.com/saky-semicolon/robustera/discussions).

## Contributing

Contributions of every size are welcome: bug reports, perturbation operators, metrics,
docs and benchmark results (negative ones included). Start with
[CONTRIBUTING.md](https://github.com/saky-semicolon/robustera/blob/main/CONTRIBUTING.md) and the
[good first issues](https://github.com/saky-semicolon/robustera/labels/good%20first%20issue).
Please follow the [Code of Conduct](https://github.com/saky-semicolon/robustera/blob/main/CODE_OF_CONDUCT.md).

If you find Robustera useful, starring the repository helps others find it.

## Citation

If you use Robustera in research, please cite it (GitHub's *Cite this repository* button
reads [CITATION.cff](https://github.com/saky-semicolon/robustera/blob/main/CITATION.cff)):

```bibtex
@software{saky_robustera,
  author  = {{S M Asiful Islam Saky}},
  title   = {Robustera: budget-aware discovery, confirmation and replay of ML failure boundaries},
  url     = {https://github.com/saky-semicolon/robustera},
  version = {0.1.0},
  year    = {2026}
}
```

## License

[Apache License 2.0](https://github.com/saky-semicolon/robustera/blob/main/LICENSE). Copyright © 2026 S M Asiful Islam Saky.
