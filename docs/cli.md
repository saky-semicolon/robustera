# CLI reference

```text
robustera [COMMAND] [OPTIONS]
```

Every command has `--help`. The commands are grouped as `robustera --help` shows them.
The same commands also work as `python -m robustera`, which is handy when the virtual
environment's `bin` folder is not on `PATH`.

## Start here

### `robustera init`

Asks a few questions and writes a ready-to-run config.

| Option | Default | |
|---|---|---|
| `-o, --output PATH` | `robustera.yaml` | Where to write the config |
| `--force` | off | Overwrite an existing file |
| `--check / --no-check` | asked | Validate the config against the data afterwards |

Exit 0 when the file was written, 130 when you cancelled (nothing is written), 2 on an
error. The wizard escapes data-derived names before they reach the YAML, and never loads
a pickled model unless you pin its SHA-256 and pass `--trust-model` to `run`. See
[Writing a config with the wizard](configuration.md#writing-a-config-with-the-wizard).

### `robustera run CONFIG`

Runs the stress test a config describes and writes the results folder (report, records,
manifest, figures).

| Option | Default | |
|---|---|---|
| `-o, --out PATH` | config's `output` | Output folder |
| `--budget N` | config | Override `budget.max_evaluations` |
| `--seed N` | config | Override the seed |
| `--trust-model` | off | Allow a hash-pinned pickle model |
| `--allow-import` | off | Allow importing a model factory |
| `--resume` | off | Resume from the checkpoint in the output folder |
| `-q, --quiet` | off | No progress output |
| `-v, --verbose` | off | One line per evaluation instead of a progress line |
| `-f, --format` | `auto` | `auto` (text on a terminal, JSON when piped), `text` or `json` |

Exit code: 0 `pass`, 1 `fail` or `inconclusive`, 2 `invalid`.

### `robustera validate CONFIG`

Checks a config, its data, its model and its scenario space without running anything.
Takes `--trust-model`, `--allow-import` and `--format`. Exit 0 when valid, 2 otherwise.

## Results

### `robustera show RUN`

Prints the summary of a finished run (`RUN` is the folder or its `report.json`). Takes
`--format`.

### `robustera open RUN`

Opens the run's self-contained `report.html` in your web browser.

### `robustera replay RUN`

Re-runs every recorded evaluation, checks the data and model fingerprints, and
re-derives the decision and the confirmation results.

| Option | Default | |
|---|---|---|
| `--config PATH` | the bundle's copy | Config to replay with |
| `--tolerance X` | `1e-9` | Allowed absolute metric difference |
| `--trust-model`, `--allow-import` | off | As for `run` |
| `-f, --format` | `auto` | As for `run` |

Exit 0 when everything reproduced, 1 on any mismatch, 2 on an error.

## More

### `robustera compare CONFIG`

Compares two or more models (the config's `models` list; the first is the reference) on
the clean data plus a fixed Sobol design of scenarios. Each scenario gets a paired
bootstrap test, Holm-corrected. The summary is printed; `comparison.json` and
`comparison.csv` are written to `-o, --out`, or to the config's `output:` folder when the
config sets one. Other options: `--n-scenarios` (default 16), `--trust-model`,
`--allow-import`. Exit 0 when the comparison ran.

### `robustera operators`

Lists the registered perturbation operators and their parameters.

Takes `--format` (`-f`): with `--format json` it prints a JSON array of objects with
`name`, `modality`, `label_policy`, `parameters` (each with `name`, `kind`, `low`, `high`
and `choices`) and `description`, so scripts can discover operators without parsing the
human-readable list. `parameters` is `null` for operators that need config before their
parameters can be known. `--format text` prints the human-readable list; `auto` (the
default) is text on a terminal and JSON when piped, as on the other commands.

### `robustera metrics`

Lists the registered evaluation metrics with their task, direction (`higher` or `lower`
is better) and description.

Takes `--format` (`-f`): with `--format json` it prints a JSON array of objects with
`name`, `task`, `direction` and `description`. `--format text` prints the human-readable
list; `auto` (the default) is text on a terminal and JSON when piped, as on the other
commands.

### `robustera schema`

Prints the JSON Schema of `report.json`.

### `robustera version`

Prints the installed version. `robustera --version` (or `-V`) does the same.

### `robustera completion SHELL`

Prints the shell Tab-completion script for `bash`, `zsh`, `fish` or `powershell`.

```bash
# bash (~/.bashrc)
eval "$(robustera completion bash)"

# zsh (~/.zshrc)
eval "$(robustera completion zsh)"

# fish (~/.config/fish/config.fish)
robustera completion fish | source
```

```powershell
# PowerShell ($PROFILE)
robustera completion powershell | Out-String | Invoke-Expression
```

## Environment variables

| Variable | Effect |
|---|---|
| `NO_COLOR` | Turns colour off (also off when output is not a terminal) |
| `ROBUSTERA_DEBUG=1` | Prints the full traceback of an unexpected error |
