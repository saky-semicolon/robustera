# Interpreting results

robustera helps you find where an ML model stops being good enough, using budget-aware search for failure boundaries, independent confirmation, and replayable evidence. Use this checklist when you read a run.

## State the question first

- Write down the metric, the threshold that counts as good enough, and the budget you allowed before you look at the boundary.
- Note which inputs were varied and which were held fixed, so the boundary is not read as more general than it is.

## Check the evidence

1. Replay at least one reported failure and one nearby pass from the saved evidence.
2. Confirm the independent confirmation used fresh inputs or a fresh seed, not only the search examples.
3. Check whether the boundary moves when the budget increases. If it moves a lot, report the budget with the result.

## Common misreadings

- A failure boundary is not a guarantee that every input inside it is safe.
- A pass at one seed is not proof of robustness. Report variation across seeds when you have it.
- Do not compare boundaries across models unless the metric, threshold, and budget match.

## Reporting a result

Include the model version, metric, threshold, budget, seed, and a link or file for the replayable evidence.
