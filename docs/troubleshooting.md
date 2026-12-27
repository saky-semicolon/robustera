# Troubleshooting

This guide covers common problems when using Robustera to find where a model stops being good enough. Start with [getting-started.md](getting-started.md) and [concepts.md](concepts.md) if the terms below are new.

## The package does not import

- Confirm that you installed Robustera into the same Python environment that runs your script.
- Check your Python version against the requirement in the README (Python 3.10 or later).
- If you installed from a local checkout, reinstall it in a clean virtual environment to rule out a conflict with another package.

## A boundary search returns nothing useful

1. Confirm that the model and task behave as expected at zero perturbation. A search cannot find a failure boundary if the clean case already fails.
2. Check the perturbation range and budget. A budget that is too small, or a range that never reaches the failure region, can leave the boundary unlocated.
3. Re-run with a fixed seed and a smaller example, then add complexity back one step at a time.
4. Read [limitations.md](limitations.md) to check whether your setup is inside the supported scope.

## A result does not reproduce

- Record the seed, the exact command or API call, and the package version.
- Check whether the model, data or perturbation code changed between runs.
- Replay the saved evidence instead of re-running the search, so you can tell a search difference from an evidence difference.

## A confirmation run disagrees with the search

That is the point of independent confirmation: it can refute a candidate boundary. Treat the confirmed result as the finding, keep both runs in the report, and check [validation.md](validation.md) for how confirmation is meant to be read.

## Still stuck?

Follow [SUPPORT.md](../SUPPORT.md). When you open an issue, include the Robustera and Python versions, a minimal script that reproduces the problem, what you expected, what happened, and the full error output. Please remove private data, credentials and model weights that you cannot share.
