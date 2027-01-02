# Reading the report

`robustera run` writes `report.html`. This page goes through it from top to bottom, using
the shipped breast cancer example:

```bash
robustera run examples/configs/breast_cancer_hgb.yaml
robustera open examples/configs/robustera_runs/breast_cancer_hgb
```

The example trains a gradient-boosting classifier, then damages its input in two ways:
`missing.rate` removes values and `noise.scale` adds noise. The numbers below come from one
run with robustera 0.1.0. Yours may differ a little with other library versions.

Three words appear all over the report:

* A **gate** is a bar the model must meet. Here: `f1_macro` at least 0.9 and `ece` at most 0.1.
* The **margin** says how far a result is from the bar. Below 0 means the bar is missed.
  With two gates, each distance is divided by its `scale` (0.05 here) and the smaller one
  is used. See [Margin and three-valued status](concepts.md#margin-and-three-valued-status).
* The **envelope** is the range of damage the model must handle. Here: `missing.rate` up to
  0.2 and `noise.scale` up to 0.5. It is set in the config file; the report has no separate
  envelope section.

## Decision

The banner at the top gives the answer. In this run it is **PASS**:

> all release gates passed inside the declared operating envelope (no failure there was
> confirmed on the holdout); 4 failure(s) confirmed outside it are reported, not
> release-blocking

The *holdout* (also called the confirmation split) is data kept aside from the search and
used to check its findings.

PASS does not mean the model never fails, or that it is proven safe inside the envelope.
It means no failure there was confirmed. See [Decision](concepts.md#decision).

| Decision | What to do next |
|---|---|
| PASS | Read the confirmation table for in-envelope rows with a negative holdout margin, and decide whether you need more holdout data |
| FAIL | Read the reasons, then the confirmed rows. Fix the model or the input pipeline. Change the envelope only if the requirement really was wrong |
| INCONCLUSIVE | Raise `budget.max_evaluations` or `budget.confirmation_evaluations`, or supply more holdout rows |
| INVALID | Read the message and fix the configuration or data |

## Summary

| Row | In this run | How to read it |
|---|---|---|
| Gates | `f1_macro` ≥ 0.9, `ece` ≤ 0.1 | The bars being tested |
| Search method | `afbd` (stop: converged) | How test points were chosen and why the search stopped. See [Search](concepts.md#search) |
| Evaluations | 47 search + 10 confirmation | How much of the budget was used |
| Observed failures | 16, of which 7 have a confidence interval entirely below 0 | Results from the search data. Treat them as leads, not findings |
| Confirmed failures | 4 of 9 locked scenarios | Failures that held up on the holdout |

A *scenario* is one combination of damage settings, such as 0.2 missing and 0.5 noise.

## Clean baseline

This table shows every metric on undamaged data, for both splits. Check it first: if the
clean model misses a gate, stress results are not your main problem.

Here `f1_macro` is 0.957 on the search split and 0.924 on the confirmation split. Both pass,
but the confirmation split has less room above 0.9.

## Stress curves

Each curve changes one kind of damage and leaves the other at zero. The horizontal axis is
the amount of damage, the vertical axis is the first gate's metric (`f1_macro`), and the
dashed line is the threshold.

![f1_macro against missing rate, dropping below 0.9 only at 0.6](assets/report-curve-missing.svg)

![f1_macro against noise scale, below 0.9 from 0.75 upwards](assets/report-curve-noise.svg)

A cross means the measured value is below the threshold (or the evaluation failed). It does
not mean the failure is statistically clear. Open **Table view** under a curve to see the
status of each point. At noise 0.75 the point is a cross, but its status is `uncertain`:

| status | meaning |
|---|---|
| `pass` | the confidence interval of the margin is entirely above 0 |
| `uncertain` | the interval includes 0 |
| `fail` | the interval is entirely below 0 |

The status uses both gates, while the curve shows only `f1_macro`.

**Stress AUC** is the average height of the curve over the tested range (0.938 for missing
values and 0.881 for noise). Higher is better for `f1_macro`.

**Next:** find where each curve crosses the line and compare that with your envelope.

## Failure atlas

The atlas shows both kinds of damage at once.

![Map of missing rate against noise scale, with failures concentrated at high noise](assets/report-atlas.png)

* Filled dots passed, crosses failed, and open circles are uncertain. These points were
  measured.
* The background colour is a **prediction** made from those points: blue for pass, red for
  fail. The black line is the predicted boundary. The envelope is not drawn.

Below the map, the report says 56.2% of the space is predicted to fail, 28.5% to pass, and
15.3% is unknown. These are estimates over the whole tested space, not measurements, and
not the chance of failure in real use.

The region table groups nearby observed failures. This run has one region with 16 failing
evaluations. Its worst margin is -3.419. Its least severe observed failure is
`missing.rate=0, noise.scale=0.75`, which is outside the envelope.

**Next:** see which direction reaches the red area first. Here, noise alone can do it. See
[Failure atlas](concepts.md#failure-atlas).

## Shrunk failures

Shrinking tries to make a failure milder while it still fails. This gives a simpler example
to investigate.

In this run the start and result are the same (`missing.rate=0, noise.scale=0.75`, margin
-0.197), after 4 evaluations: no milder failing point was found. *Severity* runs from 0 (no
damage) to 1 (every setting at its maximum). Here it is 0.25. See
[Shrinking](concepts.md#shrinking).

## Independent confirmation

The search looks hardest where results are bad, so its own numbers lean towards failure.
The report therefore picks a list of scenarios, locks it, and tests it on the holdout (171
rows here). See [Independent confirmation](concepts.md#independent-confirmation).

Four of the nine rows:

| Scenario (missing, noise) | Holdout margin [interval] | p (adjusted) | Result |
|---|---|---|---|
| 0.2, 0.5 | -0.277 [-1.367, 0.647] | 0.634 (0.634) | not confirmed |
| 0, 0.75 | -1.131 [-2.365, -0.060] | 0.049 (0.155) | not confirmed |
| 0, 1.12 | -1.883 [-3.189, -0.673] | 0.004 (0.025) | confirmed |
| 0, 1.5 | -2.495 [-3.744, -1.221] | 0.001 (0.012) | confirmed |

How to read the columns:

* **Source** says why the scenario was chosen: `envelope_corner` (the harshest setting
  inside the envelope), `shrunk`, or `search`.
* **Search margin** and **Holdout margin** are the same measure on the two splits.
* **p (adj.)** shows the raw p-value, then the adjusted value in brackets. A row is
  confirmed when the adjusted value is below 0.05. The adjustment accounts for testing
  nine scenarios. This is why the second row is not confirmed although its interval is
  below 0.
* **Δ vs clean** is the change in `f1_macro` compared with the clean holdout.

Look closely at the first row. It is the corner of the envelope. Its holdout margin is
negative, but the interval is wide and includes 0. It is not a confirmed failure, and it is
also not evidence that the model meets the bar there.

**Next:** if that corner matters to you, test again with more holdout rows.

## Search diagnostics

![Search diagnostic staying close to 0.5](assets/report-convergence.svg)

This chart shows, for each search round, the highest probability that any candidate point
is on the wrong side of the predicted boundary. In this run it stays close to 0.5, and the
search still stopped as `converged`: the stopping rule looks at how many points remain
unclassified, not at this maximum. See [Search](concepts.md#search). You do not need this
chart to read the decision.

## Evaluations

Click **Show all evaluations** for one row per evaluation: phase, split, scenario, margin,
interval, status and time per row. Use it to trace any number above. The list can be longer
than the count in the Summary; here some rows repeat the clean scenario.

## Reproducibility and replay

The last section records the seed, fingerprints (short codes that identify the model and
data), package versions and metric definitions.

The HTML report does not show a replay result. To check that the saved run can be
reproduced, run:

```bash
robustera replay examples/configs/robustera_runs/breast_cancer_hgb
```

For this run it returns `"ok": true`, with 60 of 60 records matched. See
[Replay](concepts.md#replay) for what this does and does not verify.

## Sections that may appear in other runs

* **Subgroups** appears when you provide groups. See [Subgroups](concepts.md#subgroups).
* **Natural shift datasets** appears when you provide shifted datasets.

Neither is part of this example.
