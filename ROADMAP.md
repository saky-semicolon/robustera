# Roadmap

Robustera 0.1.0 is feature-complete for tabular and image models and has been through
a ground-truth validation study. This roadmap lists what is planned, drawn from the
[known limitations](https://github.com/saky-semicolon/robustera/blob/main/docs/limitations.md).
Nothing here is promised by a date.
Comments and votes in [Discussions](https://github.com/saky-semicolon/robustera/discussions)
help set the order.

## Next: release 0.1.x

- [x] CI on GitHub: Linux, macOS and Windows × Python 3.10–3.14, all passing.
- [x] Published on [PyPI](https://pypi.org/project/robustera/) with trusted publishing.
- [ ] Zenodo DOI for citation.
- [x] Hosted documentation on [GitHub Pages](https://saky-semicolon.github.io/robustera/).

## Later: 0.2

- [ ] **Benchmarks on public datasets:** OpenML suites and a real held-out shift dataset
      next to the synthetic operators (the `shifts=` API already accepts them).
- [ ] **Row ids** for exact search/holdout leakage detection on low-cardinality data.
- [ ] **Per-gate search statuses** with calibrated intervals (today the search uses a
      combined margin; holdout confirmation is already per gate).
- [ ] **Faster mixed categorical spaces** (currently about 10 times slower than continuous ones).
- [ ] **Replay as a signature:** detecting consistently removed records needs replay to
      re-run the searcher.

## Ideas, not yet scoped

- Time-series perturbation operators, and text inputs in config files.
- Distributed execution of evaluations.
- A web dashboard for browsing many runs.

Have an idea? Open a [feature request](https://github.com/saky-semicolon/robustera/issues/new/choose).
