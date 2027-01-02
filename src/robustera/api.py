"""High-level Python API.

>>> from robustera import StressTest                                    # doctest: +SKIP
>>> report = StressTest(model, task="classification").run(               # doctest: +SKIP
...     X_search, y_search, confirm=(X_holdout, y_holdout),
...     metric="f1_macro", threshold=0.75, budget=100, seed=42)
>>> report.export("report.html")                                       # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from robustera.adapters import BaseAdapter, wrap_model
from robustera.core.budget import Budget
from robustera.core.data import EvalData, ImageArray, Table, TabularSchema, TextArray
from robustera.core.errors import InvalidRunSpecError
from robustera.core.evaluator import Gate
from robustera.core.result import RunResult
from robustera.core.runner import ProgressFn, run_stress
from robustera.core.runspec import ConfirmConfig, RunSpec, SearchConfig, SpaceConfig


def default_space(data: EvalData, schema: TabularSchema | None) -> list[dict[str, Any]]:
    """A conservative default scenario space.

    Tabular: MCAR missingness on all mutable features (rate 0–0.6) composed with Gaussian
    noise on numeric features (0–1.5 std). Images: Gaussian blur (σ 0–3 px) and sensor
    noise (σ 0–0.3). Texts: typos in up to 20% of letters and dropout of up to 30% of words.
    """
    if isinstance(data.X, ImageArray):
        return [
            {"operator": "gaussian_blur", "params": {"sigma": [0.0, 3.0]}},
            {"operator": "sensor_noise", "params": {"sigma": [0.0, 0.3]}},
        ]
    if isinstance(data.X, TextArray):
        return [
            {"operator": "char_typos", "params": {"rate": [0.0, 0.2]}},
            {"operator": "word_dropout", "params": {"rate": [0.0, 0.3]}},
        ]
    assert schema is not None
    steps: list[dict[str, Any]] = [
        {
            "operator": "mcar",
            "config": {"features": schema.mutable()},
            "params": {"rate": [0.0, 0.6]},
        },
    ]
    numeric = [f for f in schema.numeric() if f in schema.mutable()]
    if numeric:
        steps.append(
            {
                "operator": "gaussian_noise",
                "config": {"features": numeric},
                "params": {"scale": [0.0, 1.5]},
            }
        )
    return steps


def _as_data(
    X: Any, y: Any, name: str, groups: Any, clusters: Any, feature_names: Sequence[str] | None
) -> EvalData:
    if isinstance(X, EvalData):
        return X
    return EvalData.build(
        X, y, groups=groups, clusters=clusters, feature_names=feature_names, name=name
    )


def _split(obj: Any) -> tuple[Any, Any, Any, Any]:
    """Accept ``(X, y)``, ``(X, y, groups)``, ``(X, y, groups, clusters)`` or EvalData."""
    if obj is None or isinstance(obj, EvalData):
        return obj, None, None, None
    if isinstance(obj, (tuple, list)) and 2 <= len(obj) <= 4:
        X, y, *rest = obj
        return X, y, (rest[0] if rest else None), (rest[1] if len(rest) > 1 else None)
    raise InvalidRunSpecError("confirm must be (X, y), (X, y, groups[, clusters]) or EvalData")


class StressTest:
    """Budget-aware search for failure conditions of a frozen model.

    Parameters
    ----------
    model:
        A fitted scikit-learn compatible estimator, a ``torch.nn.Module``, a Robustera
        adapter, or a prediction callable (then pass ``task`` and ``classes``).
    task:
        ``"classification"`` or ``"regression"`` (inferred for estimators).
    scenarios:
        Scenario steps (list of ``{"operator", "config", "params"}`` mappings whose params
        may be ``[low, high]`` ranges). Defaults to :func:`default_space`.
    constraints:
        Declarative constraints (``{"type": "linear" | "forbid", ...}``).
    search:
        ``"afbd"`` (default), ``"lse"``, ``"sobol"``, ``"random"`` or ``"grid"``.
    """

    def __init__(
        self,
        model: Any,
        task: str | None = None,
        *,
        scenarios: Sequence[Mapping[str, Any]] | None = None,
        constraints: Sequence[Mapping[str, Any]] = (),
        search: str = "afbd",
        search_options: Mapping[str, Any] | None = None,
        search_seed: int | None = None,
        **adapter_kwargs: Any,
    ) -> None:
        self.adapter: BaseAdapter = wrap_model(model, task=task, **adapter_kwargs)  # type: ignore[arg-type]
        self.task = self.adapter.capabilities.task
        if task is not None and task != self.task:
            raise InvalidRunSpecError(f"task {task!r} conflicts with the model ({self.task!r})")
        self.scenarios = list(scenarios) if scenarios is not None else None
        self.constraints = list(constraints)
        self.search = search
        self.search_options = dict(search_options or {})
        self.search_seed = search_seed

    def build_spec(
        self,
        search_data: EvalData,
        *,
        metric: str | None,
        threshold: float | None,
        gates: Sequence[Gate | Mapping[str, Any]] | None,
        budget: int | Budget | Mapping[str, Any],
        seed: int,
        categorical: Sequence[str] | None,
        immutable: Sequence[str] | None,
        **spec_kwargs: Any,
    ) -> RunSpec:
        if gates is None:
            if metric is None or threshold is None:
                raise InvalidRunSpecError("pass metric= and threshold= (or gates=[...])")
            gate_list = [Gate(metric=metric, threshold=float(threshold))]
        else:
            gate_list = [g if isinstance(g, Gate) else Gate(**g) for g in gates]
        if isinstance(budget, Budget):
            b = budget
        elif isinstance(budget, Mapping):
            b = Budget(**budget)
        else:
            n = int(budget)
            b = Budget(
                max_evaluations=n, shrink_evaluations=max(0, min(n // 10, 20)) if n >= 20 else 0
            )
        steps: Sequence[Mapping[str, Any]]
        if self.scenarios is not None:
            steps = self.scenarios
        else:
            schema = (
                TabularSchema.infer(search_data.X, categorical=categorical, immutable=immutable)
                if isinstance(search_data.X, Table)
                else None
            )
            steps = default_space(search_data, schema)
        return RunSpec(
            task=self.task,
            gates=gate_list,
            space=SpaceConfig(
                steps=[dict(s) for s in steps], constraints=[dict(c) for c in self.constraints]
            ),
            budget=b,
            search=SearchConfig(
                method=self.search, options=self.search_options, seed=self.search_seed
            ),
            seed=seed,
            categorical=list(categorical) if categorical else None,
            immutable=list(immutable) if immutable else None,
            **spec_kwargs,
        )

    def run(
        self,
        X: Any,
        y: Any = None,
        *,
        confirm: Any = None,
        metric: str | None = None,
        threshold: float | None = None,
        gates: Sequence[Gate | Mapping[str, Any]] | None = None,
        budget: int | Budget | Mapping[str, Any] = 100,
        seed: int = 0,
        groups: Any = None,
        clusters: Any = None,
        feature_names: Sequence[str] | None = None,
        categorical: Sequence[str] | None = None,
        immutable: Sequence[str] | None = None,
        shifts: Mapping[str, Any] | None = None,
        confirm_options: Mapping[str, Any] | None = None,
        checkpoint: str | Path | None = None,
        resume: bool = False,
        progress: ProgressFn | None = None,
        **spec_kwargs: Any,
    ) -> RunResult:
        """Run baseline, search, shrinking and (if ``confirm`` is given) confirmation."""
        search_data = _as_data(X, y, "search", groups, clusters, feature_names)
        cX, cy, cg, cc = _split(confirm)
        confirm_data = None
        if cX is not None:
            if isinstance(cX, EvalData):
                confirm_data = cX
            else:
                if cg is None and groups is not None and not isinstance(groups, Mapping):
                    cg = groups  # column names apply to both splits
                confirm_data = _as_data(cX, cy, "confirm", cg, cc, feature_names)
        shift_data = {}
        for k, v in (shifts or {}).items():
            sX, sy, sg, sc = _split(v)
            shift_data[k] = (
                sX
                if isinstance(sX, EvalData)
                else _as_data(sX, sy, f"shift:{k}", sg, sc, feature_names)
            )
        if confirm_options:
            spec_kwargs["confirm"] = ConfirmConfig(**confirm_options)
        spec = self.build_spec(
            search_data,
            metric=metric,
            threshold=threshold,
            gates=gates,
            budget=budget,
            seed=seed,
            categorical=categorical,
            immutable=immutable,
            **spec_kwargs,
        )
        return run_stress(
            self.adapter,
            spec,
            search_data,
            confirm_data,
            shifts=shift_data,
            checkpoint=checkpoint,
            resume=resume,
            progress=progress,
        )
