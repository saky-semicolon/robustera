# Configuration reference (CLI YAML)

The YAML is read with `yaml.safe_load` and validated by pydantic models with
`extra="forbid"`, so a misspelled key is an error (exit 2). Relative paths, including
`output:`, are resolved against the config file's directory. The JSON Schema of this
config file is published at
<https://saky-semicolon.github.io/robustera/schema/config.schema.json> and can be printed
with `robustera schema --config`; the report's schema is available from `robustera schema`.

Editors with a YAML language server (the VS Code YAML extension, for example) can
autocomplete keys and flag a typo such as `gate:` before anything runs. Add this as the
first line of the config file:

```yaml
# yaml-language-server: $schema=https://saky-semicolon.github.io/robustera/schema/config.schema.json
```

```yaml
task: classification | regression
data:
  source: {type: sklearn | csv | npz | parquet, name: ..., path: ..., target: ..., features: [...]}
  split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0, stratify: true}
  # or give explicit splits instead of source+split:
  # train: {...}  search: {...}  confirm: {...}
  groups: [col, ...]          # subgroup columns for subgroup metrics
  clusters: col               # cluster ids (strings allowed): bootstrap resamples whole
                              # clusters; the column is removed from the model features
  categorical: [col, ...]
  immutable: [col, ...]       # operators never touch these
model:                         # exactly one of:
  estimator: HistGradientBoostingClassifier   # allowlisted scikit-learn estimator
  params: {...}
  preprocess: [SimpleImputer, StandardScaler] # allowlisted steps
  # pickle: model.pkl + sha256: <hex>   requires --trust-model
  # import: "pkg.module:factory" + args  requires --allow-import
models: {name: {...}, ...}     # for `robustera compare`
gates:
  - {metric: f1_macro, threshold: 0.9, scale: 0.05}   # scale required when >1 gate
metrics: [accuracy, ece, ...]  # extra metrics to record (optional)
scenarios:
  - {operator: mcar, name: missing, params: {rate: [0.0, 0.6]}}
constraints:
  - {type: linear, coefficients: {missing.rate: 1, noise.scale: 1}, upper: 1.5}
  - {type: forbid, when: {missing.rate: [0.5, 0.6]}, reason: "not a realistic regime"}
envelope: {missing.rate: [0.0, 0.2]}    # keys are full dimension names (step.param);
                                        # each range must lie inside the scenario's range
budget:
  max_evaluations: 100          # search + shrink evaluations
  confirmation_evaluations: 10  # reserved, not part of max_evaluations
  shrink_evaluations: 0
  initial_fraction: 0.25
  exploration_fraction: 0.1
  max_predictions: null         # hard cap on model predictions (incl. shift/subgroup analyses)
  max_seconds: null             # wall-clock cap on search phases (non-reproducible)
search: {method: afbd | lse | sobol | random | grid, options: {...}, seed: null}  # seed: searcher only
confirm: {alpha: 0.05, correction: holm | bh | none, n_boot: 1000, max_scenarios: null, include_shrunk: true}
seed: 0
n_boot: 200                   # bootstrap replicates during search
sweep_points: 5               # one-dimensional sweeps per dimension (0 = off)
min_subgroup_support: 30
level: 0.95                   # CI level
block_size: null              # moving-block bootstrap for serially dependent rows (>= 2)
shrink_targets: 3             # failure regions to shrink toward the clean baseline
surrogate: auto | gp | forest # AFBD/LSE surrogate (auto: GP for small continuous spaces)
cost_source: estimated | measured   # measured: wall time (non-reproducible)
atlas_alpha: 0.05             # predicted-region level of the failure atlas
track_memory: false           # tracemalloc peak per evaluation (slower)
output: robustera_runs/run
reports: [html, json, csv, tex, pdf]
```

`robustera operators` lists every operator with its parameters and ranges. `robustera
validate CONFIG` loads the data, builds the model and the space, and checks the envelope
without running any search.

## Writing a config with the wizard

`robustera init` asks a few questions and writes a commented config (`-o` sets the file,
default `robustera.yaml`; `--force` overwrites). The file is an ordinary config: it is
validated with the same schema as a hand-written one, so it gives the same run. The
wizard offers:

* data from CSV, Parquet, NPZ or a bundled scikit-learn dataset. It lists the columns,
  asks for the label and suggests the task; text columns can be left out of the features;
* a model trained from the allowlist, with imputation (and scaling) added for models that
  cannot take missing values; or a pickle file, pinned by its SHA-256, which is never
  loaded unless you pass `--trust-model`;
* a quality bar. For a trained model it can measure the clean score on the search split,
  through the evaluator's own prediction path, and suggest a starting threshold
  (0.05 below a higher-is-better score, 20% above a lower-is-better one). You decide the
  real bar;
* scenarios: missing values (`mcar`), noise (`gaussian_noise`), drift (`affine_shift` on
  all features) and feature outage (`feature_dropout`). For each it asks how far to explore
  and how much the model must handle, which becomes the `envelope`;
* a budget preset: quick (30 + 6), standard (60 + 10) or thorough (150 + 20) evaluations.

`--check` validates the written config against the data at once; `--no-check` skips it.
The wizard checks first that it can write the file, and validates the config before
writing it. The clean-score measurement runs in memory and writes no temporary file.
Column names are written into the file only as escaped YAML values, or, in comments,
with control characters escaped, so a data file cannot add keys to the config.

## Terminal output

`run`, `validate`, `replay` and `show` take `--format auto|text|json`. `auto`, the
default, prints a readable summary when stdout is a terminal and JSON otherwise, so
scripts and CI keep receiving JSON. During `run` on a terminal, a progress line shows the
evaluations done, the failures seen so far and the elapsed time. `-v` prints one line per
evaluation instead, and `-q` prints nothing. `robustera show RUN_DIR` prints a finished run's summary;
`robustera open RUN_DIR` opens its `report.html` in the browser. Colour is off when
`NO_COLOR` is set or the output is not a terminal.

## Exit codes

| code | meaning |
|---|---|
| 0 | pass |
| 1 | `fail` or `inconclusive` decision, or replay mismatch |
| 2 | invalid run: config, data, scenario, unsafe operation, or any unexpected error (`ROBUSTERA_DEBUG=1` prints the traceback). Also: a confirmation that would need more than 1,000,000 bootstrap replicates per test (a tiny `confirm.alpha`), refused before anything runs |
| 130 | `robustera init` cancelled (Ctrl-C or end of input): nothing was written |

`show` and `open` exit 0 when they could read the run; `show`'s own exit code is not the
run's decision (read `decision` from `--format json`, which prints the run's `summary`).
