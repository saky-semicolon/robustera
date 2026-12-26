# Frequently asked questions

## What does robustera do?

robustera helps you find where a machine learning model stops being good enough and prove it. It uses budget aware search for failure boundaries, independent confirmation and replayable evidence.

## What is a failure boundary?

A failure boundary is the point where changing an input condition, such as noise, drift or another stress factor, makes model quality fall below the level you require. Finding that boundary is more useful than only reporting average performance.

## Why does the search need a budget?

Evaluating a model under many conditions can be expensive. A budget limits the search effort, so results should be read with the budget and search settings in mind. A larger or different search may find a boundary that a smaller search missed.

## Why is independent confirmation important?

A search can overfit to the cases it explored. Confirming a suspected boundary with independent cases helps show that the failure is repeatable and not only an artefact of the search.

## What should I include in a bug report?

Include the robustera version or commit, Python version, model and dataset details that are safe to share, search budget and settings, a small reproduction case, expected behaviour, actual behaviour and the evidence or logs produced.

## How can I contribute or get support?

Read `CONTRIBUTING.md` before opening a pull request and `SUPPORT.md` for support routes. For security issues, follow `SECURITY.md` instead of sharing sensitive details in a public issue.
