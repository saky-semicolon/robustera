# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Text models can be stress-tested: wrap the texts in the new `TextArray`. The `char_typos`
  operator swaps, deletes or inserts letters (`rate` in `[0, 0.5]`) and `word_dropout` removes
  words (`rate` in `[0, 1]`, always keeping one word per text). Both use common random numbers.
  Config files do not support text inputs yet.
- `python -m robustera` runs the CLI, like the `robustera` console script, for when the
  virtual environment's `bin` folder is not on `PATH`.
- `quantize` tabular perturbation operator (rounds numeric features to multiples of
  `step * sd` with `step` in `[0, 2]`, where `sd` is each feature's reference standard
  deviation).
- `salt_pepper` image perturbation operator (impulse noise with `rate` in `[0, 0.5]`, using common random numbers).
- `robustera --version` (and `-V`) prints the installed version, like `robustera version`.
- `robustera operators` takes `--format` (`-f`), like the other commands: `--format json`
  prints a JSON array of operators with their modality, parameters and description.
- `medae` (median absolute error) metric for regression, parity-tested against scikit-learn.
- `max_error` (maximum absolute error) metric for regression, parity-tested against scikit-learn.
- `mcc` (Matthews correlation coefficient) metric for classification, parity-tested against scikit-learn.
- `robustera metrics` lists the registered metrics with their task, direction and description,
  with `--format auto|text|json` like `robustera operators`.
- Every registered metric now has a description, so `robustera metrics` shows no blanks, and a test fails if a metric is registered without one.
- The setup wizard suggests the label column when a CSV or Parquet file has a column named
  `label`, `target`, `y`, `class` or `outcome`.
- A weekly post-release workflow installs the published package from PyPI on Linux, macOS
  and Windows with Python 3.10 to 3.14 and runs that release's tests against it.
- A CI job runs the test suite with every dependency at its lowest allowed version.
- A test runs every script in `examples/` (marked `slow`), so a new example is checked
  without being added to the CI workflow by name.

### Fixed
- The minimum Typer version is now 0.16. With Typer 0.9 to 0.15, which 0.1.0 allowed,
  the command line crashed with current Click releases, for example on `robustera --help`.
  pip keeps an installed Typer that meets the old bound, so this affected existing
  environments.
- An envelope wider than the scenario's own range (for example `[0, 9]` for a parameter
  explored over `[0, 2]`) was silently clipped. It is now a configuration error (exit 2),
  as are `lo > hi`, non-numeric or non-finite ends, and unknown categorical choices.
- `robustera compare` ignored the config's `output:` folder and wrote no files unless
  `--out` was given. It now writes `comparison.json` and `comparison.csv` there.
- `robustera replay` verified only the copy of the records inside `report.json`. An edited
  `records.jsonl` or `manifest.json` in the same folder now fails the replay (exit 1).
- Wrapping a model that is not a scikit-learn estimator no longer triggers a scikit-learn
  deprecation warning (scikit-learn 1.6 and 1.7).

### Documentation
- The README describes the pipeline as numbered steps instead of a diagram, so it reads the
  same on GitHub and on PyPI. The quickstart timing now says "about 10 seconds".
- SECURITY.md explains how Pillow is used and the Pillow advisories on Python 3.10.

## [0.1.0] - 2026-12-26

First public release.

### Stress testing
- `StressTest` Python API and the `robustera` command line, with exit codes
  0 pass / 1 fail or inconclusive / 2 invalid.
- Model adapters for scikit-learn estimators and pipelines, Python callables and PyTorch.
- 15 perturbation operators. Tabular: missingness (MCAR, MAR, MNAR), feature and group
  dropout, Gaussian noise, affine drift, category shift and subgroup reweighting. Image:
  blur, JPEG, brightness, contrast, occlusion and sensor noise. Common random numbers are
  used across severities.
- Scenario spaces with continuous, integer, log-scaled and categorical dimensions, and
  declarative constraints.
- Searchers: AFBD (adaptive failure boundary discovery, the default), LSE straddle,
  Sobol, random and grid. Failure shrinking, checkpoint and resume, and a deterministic
  evaluation cache.

### Confirmation and decisions
- Operating envelopes: the envelope's corners and an interior design are always
  evaluated, and the most severe corners are always locked for confirmation, so a model
  failing at the envelope's edge cannot pass by chance.
- Independent confirmation on a holdout: a hash-locked family, one-sided bootstrap
  tests per gate (Bonferroni within a scenario, then Holm or Benjamini–Hochberg across
  scenarios) and automatic replicate counts.
- Row, cluster and block bootstrap. Subgroup metrics with minimum support, bootstrap CIs,
  adjusted tests, an explicit `<missing>` level and holdout confirmation.
- Metrics parity-tested against scikit-learn: accuracy, balanced accuracy, F1,
  precision, recall, AUROC, AUPRC, Brier, NLL, ECE, AURC, MAE, RMSE, R² and stress AUC.
- Safeguards: confirmation budgets are reserved up front; row overlap between the search
  and holdout splits is detected; model errors inside the envelope fail the run;
  noise and drift use the search split's per-feature scale on every split; confirmations
  that would need more than 1,000,000 bootstrap replicates per test are refused.

### Reports and reproducibility
- Self-contained HTML reports (no JavaScript, strict CSP), JSON with a published JSON
  Schema (`docs/schema/report.schema.json`), CSV, LaTeX, and PDF/SVG/PNG figures.
- Replayable evidence bundles: `robustera replay` re-runs every evaluation, checks data
  and model fingerprints, and re-derives the confirmation tests and the decision.
  Checkpoints refuse to resume for a different model, spec, data or code version.

### Command line
- `robustera init`: a setup wizard that writes a commented, validated config, can
  measure the clean score to help choose the quality bar, and pins pickled models by
  SHA-256 without loading them.
- `run`, `validate`, `replay`, `show`, `open`, `compare`, `operators`, `schema` and
  `version`, grouped in `robustera --help`.
- Readable terminal output with a live progress line; `--format auto|text|json`, with
  JSON whenever output is piped, so scripts and CI are unaffected. Honours `NO_COLOR`.

### Testing and evidence
- pytest plugin: the `robustera_assert` fixture and the `robustera` marker.
  `assert_robust` confirms failures on a held-out half by default.
- Ground-truth validation (`benchmarks/ground_truth.py`, `docs/validation.md`):
  end-to-end checks against analytically known answers. 149 of 156 pre-registered checks
  pass; each failure is explained.
- Benchmarks of all searchers under equal budgets (`benchmarks/`), with every table and
  figure generated from the raw results. They include negative findings: AFBD is not
  better than the LSE baseline, and the target of ≥ 20% fewer evaluations was not met.

[Unreleased]: https://github.com/saky-semicolon/robustera/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/saky-semicolon/robustera/releases/tag/v0.1.0
