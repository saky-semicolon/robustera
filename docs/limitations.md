# Known limitations

Stated plainly so that results are not over-read.

* **No guarantees.** Search is a heuristic allocation of a finite budget. A run that finds
  no failure has not *proved* robustness; it reports what it observed, what the surrogate
  predicts (an interpolation) and what is unknown.
* **Synthetic perturbations are proxies.** Operators model plausible corruptions
  (missingness mechanisms, noise, drift, resampling, image corruptions, typos). Whether they match
  your production shifts is a domain question. `shifts=` lets you evaluate real shifted
  datasets next to the synthetic ones.
* **Confirmation controls one family.** Holm or BH correct within the locked confirmation
  family of one run. Repeated runs with changed gates or spaces on the same holdout spend
  that holdout; keep a fresh holdout for final release decisions.
* **Bootstrap assumptions.** Row resampling assumes exchangeable rows. Declare `clusters`
  (grouped data) or `block_size` (time series) when that is false. For very small
  evaluation sets the intervals are wide and many scenarios will be `uncertain`, which is
  the honest outcome.
* **Surrogate scope.** The GP is used for continuous spaces with at most 8 dimensions;
  otherwise an extra-trees surrogate with K-fold-calibrated uncertainty. Neither is
  reliable in high-dimensional spaces with small budgets. Keep scenario spaces small and
  meaningful (2–6 dimensions).
* **Shrinking is local.** Coordinate bisection finds *a* milder failing scenario, not the
  globally mildest one, and assumes approximate monotonicity in each severity.
* **Conditional on one perturbation realisation.** CIs and p-values resample rows of one
  perturbed dataset (see Concepts). They do not include the randomness of stochastic
  operators.
* **Cost-aware search rarely matters for tabular spaces.** Tabular operators have
  severity-independent cost estimates, so AFBD's cost model switches itself off
  (log-cost spread < 0.05). It only acts when costs vary with the scenario (for example
  `gaussian_blur`, or `cost_source="measured"`). Claims about cost-aware search rest only on
  the synthetic cost benchmark.
* **Resampling operators.** After `subgroup_reweight` (resampling with replacement), the
  row bootstrap treats duplicated rows as independent, so SEs are somewhat optimistic for
  that operator.
* **`pass` is a test outcome, not a proof.** It means no in-envelope failure was
  confirmed at level alpha. Marginal failures (a few standard errors) are often missed;
  see the power table in [Validation](validation.md). At the exact boundary the
  false-alarm rate is about alpha, because the envelope's corner is always tested.
* **The corner guarantee assumes severity grows outward.** Envelope corners are ranked by
  distance in parameter space, not by the metric. A worst point *inside* the envelope
  (non-monotone severity) is found only by the search: in a stress check, a
  −4 SE interior dip with the envelope equal to the space passed in 5 of 67 runs.
* **Search-split statuses with several gates use the combined margin** `min_k g_k /
  scale_k`. Its interval is not calibrated per gate. Holdout confirmation tests each
  gate separately and is calibrated.
* **Mixed categorical spaces are slower.** The extra-trees surrogate used when a space
  has categorical dimensions makes runs about 10 times slower than continuous spaces of
  the same size.
* **Replay is a consistency check, not a signature.** It detects edits that make the
  records, manifest and report disagree, and re-derives every conclusion. A bundle edited
  consistently in all three files, for example with records removed, cannot be detected
  without re-running the search.
* **Model error messages are kept in short form.** An exception's first line (at most
  200 characters) is stored in reports. Some libraries quote input values in their
  errors, so this can expose a value. Messages are truncated, not redacted.
* **Split-overlap detection is statistical.** Copies of search rows in the confirmation
  data are estimated against the chance duplicate rate. Near-duplicates (for example
  rounded values) are not detected. On data with very few distinct rows, leakage is
  effectively invisible (even a fully copied holdout scores about 5%). Only row ids
  would allow an exact check; they are not supported in 0.1.0.
* **Time budgets break reproducibility.** `max_seconds` and `cost_source="measured"` make
  trajectories depend on machine speed; replay still verifies every recorded evaluation,
  but a fresh run may differ.
* **Text operators assume that labels survive.** `word_dropout` can remove the one word that
  decides a label, such as "not" in a sentiment dataset. Keep its range small for such data.
* **Not implemented yet:** text inputs in config files, time-series operators, distributed
  execution and a web dashboard. See the [Roadmap](roadmap.md).
