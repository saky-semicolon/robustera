# Contributing

Thanks for helping. Bugs, operators, metrics, documentation and benchmark results
(including negative ones) are all welcome.

## Development setup

```bash
git clone https://github.com/saky-semicolon/robustera.git && cd robustera
python -m venv .venv && . .venv/bin/activate      # or: uv venv
make install                                       # pip install -e ".[dev,docs,all]"
pre-commit install                                 # optional: lint on every commit
```

Common tasks (`make help` lists them all):

| Command | Does |
|---|---|
| `make test` / `make test-fast` | Full suite / skip slow, perf and torch tests |
| `make lint`, `make format`, `make typecheck` | ruff and mypy, as CI runs them |
| `make cov` | Coverage, must stay at or above 90% |
| `make docs` / `make docs-serve` | Build the site strictly / preview it locally |
| `make build` | Build the sdist and wheel and run `twine check` |
| `make assets` | Regenerate the logo and the README's terminal screenshots |

The terminal screenshots are rendered from real command output by
`docs/assets/src/make_screenshots.py`; regenerate them (`make assets`) after changing
what the CLI prints, rather than editing the SVGs.

## Where things are

| Path | Contents |
|---|---|
| `src/robustera/core` | Runner, evaluator, envelope, replay, comparison, run spec |
| `src/robustera/scenarios` | Perturbation operators (tabular, image, text) and scenario spaces |
| `src/robustera/search` | Searchers, surrogates and failure shrinking |
| `src/robustera/stats` | Bootstrap, paired tests, multiplicity correction |
| `src/robustera/metrics` | Metrics and subgroup metrics |
| `src/robustera/adapters` | scikit-learn, function and PyTorch model adapters |
| `src/robustera/cli` | Commands, the `init` wizard, terminal rendering |
| `src/robustera/reporting` | HTML, JSON, CSV, LaTeX and figures |
| `src/robustera/testing` | The pytest plugin |
| `tests/` | unit, integration, property, regression (goldens), validation, performance and docs tests |
| `benchmarks/` | Validation and benchmark drivers, with their committed results |

Use `python -m coverage run -m pytest`, not `pytest --cov`: the pytest plugin imports the
package before `pytest-cov` starts, so `--cov` under-reports.

## Rules for changes

* **Tests first for bugs:** add a failing regression test, then fix.
* **Determinism:** randomness must come from `robustera.core.rng.derive_rng`. A change that
  alters search trajectories or bootstrap draws must update
  `tests/regression/goldens.json` and explain why in the PR.
* **No unverified claims:** docstrings and docs must not claim performance that
  `benchmarks/` does not show. Benchmark changes must keep the protocol in
  `docs/benchmarks.md` (equal budgets, shared estimator, pre-registered seeds) and report
  every method.
* **Security:** never add code paths that unpickle, `eval` or import user-controlled input
  without an explicit opt-in flag. See [SECURITY.md](https://github.com/saky-semicolon/robustera/blob/main/SECURITY.md).
* **Style:** ruff (line length 100), type hints on all public functions (mypy runs in CI).
* Update `CHANGELOG.md` under *Unreleased*.

## Pull requests

Keep PRs focused, describe the motivation and how you verified the change, and make sure
CI is green. By contributing you agree that your contribution is licensed under the
Apache License 2.0.

Participation is governed by the [Code of Conduct](https://github.com/saky-semicolon/robustera/blob/main/CODE_OF_CONDUCT.md).
