# Extending Robustera

## Custom scenario operators

Subclass `robustera.Operator`, declare the searched parameters with `ParamSpec`, and
register the class with `@register_operator`. A complete, runnable example is
`examples/custom_operator.py` in the repository, a "stuck sensor" operator. Annotate
`apply` with the `Operator.apply` signature (`EvalData`, `dict[str, Any]`,
`np.random.Generator`, `TabularSchema | None`) so new operators start typed.

Rules an operator must follow, since search, caching and replay depend on them:

* **Use only the `rng` argument for randomness.** The runner derives it from
  `(seed, step index, operator name)` and passes the same stream for every parameter
  value (common random numbers). Draw random numbers in a shape that does not depend on
  the parameter values and compare them against the severity. This keeps perturbations
  nested across severities.
* **Never mutate the input.** Return a new `EvalData`. `Table.with_columns` shares the
  unchanged columns (copy-on-write).
* **Declare an identity value** (`ParamSpec(identity=...)`) where the operator is a no-op.
  Identity scenarios are free and are used for shrinking.
* **Declare `label_policy`.**
  * `preserves`: labels remain valid.
  * `resamples`: rows are resampled together with their labels.
  * `invalidates`: labels can no longer be trusted. Such scenarios are refused whenever
    labels are needed.
* **Put static options in a nested `Config` (pydantic) model.** Unknown keys are rejected.
* **Override `validate_schema`** to reject misconfiguration (unknown or immutable
  features, wrong modality) before any budget is spent.

## Custom metrics

```python
import numpy as np
from robustera.metrics.registry import MetricContext, MetricDef, register_metric

def top2_error(ctx: MetricContext) -> float:
    top2 = np.argsort(ctx.proba, axis=1)[:, -2:]
    hit = (ctx.classes[top2] == ctx.y[:, None]).any(axis=1)
    return float(1.0 - hit.mean())

register_metric(MetricDef(
    name="top2_error", task="classification", direction="lower", fn=top2_error,
    needs_labels=True, needs_proba=True, worst=1.0, best=0.0,
    description="1 - top-2 accuracy"))
```

`fn` receives a `MetricContext` (`task`, `y`, `y_pred`, `proba`, `classes`) and returns
a float. After registration the metric can be used in gates (`metric="top2_error"`). Add a
parity test against a reference implementation, as `tests/property` does.

## Custom model adapters

Anything with `predict` (and optionally `predict_proba`) is wrapped automatically by
`wrap_model`. For a plain function, use `CallableAdapter`. For other interfaces,
subclass `robustera.adapters.base.BaseAdapter`, set `capabilities` and `classes_`, and
implement `predict`, `predict_proba` and `fingerprint`. Batching (`run`) and output
validation (shape, finiteness, probability simplex, class membership) come from the base
class. See `robustera/adapters/torch.py` for a complete adapter.

## Custom searchers

Subclass `robustera.search.Searcher`, implement `propose(history, n, total)` returning
points in the unit cube, and register the class with `@register_searcher`. Benchmark it
with `benchmarks/harness.py` (`run_method`, `boundary_scores`), which already compares
any registered searcher against the built-in ones under the same budget.
