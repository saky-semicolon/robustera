"""Property-based contract tests for all registered built-in scenario operators.

Every operator discovered in :data:`robustera.scenarios.OPERATORS` is checked against the
operator contract:

1. Identity parameters return output equal to the input.
2. Input data is never mutated.
3. Identical parameters and seeds produce identical output.
4. Tabular output preserves row count, feature names and column dtype kinds; image output
   preserves image shape.
5. ``realised_severity`` is finite and non-negative.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from robustera.core.data import EvalData, ImageArray, Table, TabularSchema, _is_missing_scalar
from robustera.core.rng import derive_rng
from robustera.scenarios import (
    OPERATORS,
    Operator,
    ParamSpec,
    ScenarioSpec,
    StepSpec,
    apply_scenario,
    make_operator,
)

# Explicit default configuration for every registered built-in operator.
# New operators must add an entry here so they are automatically exercised.
DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    # Tabular operators
    "mcar": {},
    "mar": {"features": ["num_a"], "condition": "num_b"},
    "mnar": {},
    "feature_dropout": {},
    "group_dropout": {"groups": {"g1": ["num_a", "num_b"], "g2": ["cat"]}},
    "gaussian_noise": {},
    "quantize": {},
    "affine_shift": {"features": ["num_a", "num_b"]},
    "category_shift": {"feature": "cat"},
    "subgroup_reweight": {"group": "cat", "target": "x"},
    # Image operators
    "gaussian_blur": {},
    "jpeg": {},
    "brightness": {},
    "contrast": {},
    "occlusion": {},
    "sensor_noise": {},
    "salt_pepper": {},
}

# Captured at import time so dummy operators registered dynamically inside other tests
# (e.g. test_label_invalidating_operator_rejected) do not cause order-dependent failures.
BUILTIN_OPERATORS: tuple[str, ...] = tuple(sorted(OPERATORS.names()))

# Operators requiring an optional dependency: name -> (importable module, skip reason).
OPTIONAL_DEPS: dict[str, tuple[str, str]] = {
    "jpeg": ("PIL", "jpeg needs the optional vision extra (Pillow)"),
}


def _make_tabular() -> tuple[EvalData, TabularSchema]:
    """Small mixed-type tabular dataset with missing values and an immutable ID column."""
    rng = np.random.default_rng(0)
    n = 60
    num_a = rng.normal(loc=1.0, scale=2.0, size=n)
    num_a[[3, 17]] = np.nan
    num_b = rng.uniform(0.0, 10.0, size=n)
    # 20 rows of "x" (default min_support for subgroup_reweight), 20 of "y", 19 of "z", 1 None.
    cat = np.array(["x", "y", "z"] * (n // 3), dtype=object)
    cat[5] = None
    row_id = np.arange(n, dtype=float)
    table = Table.from_input({"num_a": num_a, "num_b": num_b, "cat": cat, "id": row_id})
    y = (np.nan_to_num(num_a, nan=0.0) > 1.0).astype(int)
    data = EvalData(X=table, y=y, groups={"cat": cat.copy()})
    schema = TabularSchema.infer(table, categorical=["cat"], immutable=["id"])
    return data, schema


def _make_images() -> EvalData:
    """Small uint8 RGB image batch."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(4, 16, 16, 3), dtype=np.uint8)
    y = np.arange(4) % 2
    return EvalData.build(imgs, y)


def _snapshot(data: EvalData) -> EvalData:
    if isinstance(data.X, Table):
        X_copy: Any = data.X.copy()
    elif isinstance(data.X, ImageArray):
        X_copy = ImageArray(data.X.images.copy())
    else:  # pragma: no cover - defensive
        raise TypeError(f"unsupported EvalData.X type: {type(data.X)!r}")
    return EvalData(
        X=X_copy,
        y=None if data.y is None else data.y.copy(),
        groups={k: v.copy() for k, v in data.groups.items()},
        clusters=None if data.clusters is None else data.clusters.copy(),
        name=data.name,
    )


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    if a.dtype.kind == "O":
        return all(
            (_is_missing_scalar(x) and _is_missing_scalar(y)) or x == y
            for x, y in zip(a.tolist(), b.tolist())
        )
    return bool(np.array_equal(a, b))


def _data_equal(a: EvalData, b: EvalData) -> bool:
    if a.n_rows != b.n_rows or type(a.X) is not type(b.X):
        return False
    if isinstance(a.X, Table) and isinstance(b.X, Table):
        if a.X.names != b.X.names:
            return False
        if not all(_arrays_equal(a.X[n], b.X[n]) for n in a.X.names):
            return False
    elif isinstance(a.X, ImageArray) and isinstance(b.X, ImageArray):
        if not _arrays_equal(a.X.images, b.X.images):
            return False
    else:  # pragma: no cover - defensive
        return False
    if (a.y is None) != (b.y is None):
        return False
    if a.y is not None and b.y is not None and not _arrays_equal(a.y, b.y):
        return False
    if set(a.groups) != set(b.groups):
        return False
    if not all(_arrays_equal(a.groups[k], b.groups[k]) for k in a.groups):
        return False
    if (a.clusters is None) != (b.clusters is None):
        return False
    if (
        a.clusters is not None
        and b.clusters is not None
        and not _arrays_equal(a.clusters, b.clusters)
    ):
        return False
    return a.name == b.name


def _param_strategy(spec: ParamSpec) -> st.SearchStrategy[Any]:
    if spec.kind == "categorical":
        assert spec.choices is not None
        return st.sampled_from(list(spec.choices))
    assert spec.low is not None and spec.high is not None
    if spec.kind == "int":
        return st.integers(min_value=int(spec.low), max_value=int(spec.high))
    return st.floats(
        min_value=float(spec.low),
        max_value=float(spec.high),
        allow_nan=False,
        allow_infinity=False,
    )


def _params_strategy(op: Operator) -> st.SearchStrategy[dict[str, Any]]:
    return st.fixed_dictionaries({p.name: _param_strategy(p) for p in op.params()})


def _prepare(op_name: str) -> tuple[Operator, dict[str, Any], EvalData, TabularSchema | None]:
    if op_name not in DEFAULT_CONFIGS:
        pytest.fail(
            f"Operator {op_name!r} is registered in OPERATORS but has no entry in "
            f"DEFAULT_CONFIGS in {__file__}. Please add a default config for it."
        )
    if op_name in OPTIONAL_DEPS:
        mod, reason = OPTIONAL_DEPS[op_name]
        pytest.importorskip(mod, reason=reason)
    config = DEFAULT_CONFIGS[op_name]
    op = make_operator(op_name, config)
    if op.modality == "tabular":
        data, schema = _make_tabular()
        return op, config, data, schema
    if op.modality == "image":
        return op, config, _make_images(), None
    pytest.fail(f"Operator {op_name!r} has unsupported modality {op.modality!r}")


def _run(
    op_name: str,
    config: dict[str, Any],
    params: dict[str, Any],
    data: EvalData,
    schema: TabularSchema | None,
    seed: int,
) -> tuple[EvalData, dict[str, Any]]:
    spec = ScenarioSpec(
        steps=(StepSpec(operator=op_name, config=config, params=params),),
        seed=seed,
    )
    out, ev = apply_scenario(spec, data, schema)
    return out, ev[0]


def test_all_registered_operators_have_default_config() -> None:
    missing = sorted(set(BUILTIN_OPERATORS) - set(DEFAULT_CONFIGS))
    assert not missing, (
        f"Registered operator(s) missing from DEFAULT_CONFIGS in {__file__}: {missing}. "
        "Add a default config entry for each."
    )


@pytest.mark.parametrize("op_name", BUILTIN_OPERATORS)
def test_operator_identity_contract(op_name: str) -> None:
    op, config, data, schema = _prepare(op_name)
    before = _snapshot(data)
    identity_params = {p.name: p.identity for p in op.params()}
    out, ev = _run(op_name, config, identity_params, data, schema, seed=0)

    assert _data_equal(out, before), f"{op_name}: identity params changed the data"
    assert _data_equal(data, before), f"{op_name}: identity call mutated input data"
    sev = ev["realised_severity"]
    assert math.isfinite(sev) and sev == 0.0, (
        f"{op_name}: expected realised_severity=0.0, got {sev}"
    )

    # Also call op.apply() directly to verify identity without apply_scenario's shortcut.
    # Direct realised_severity need only be finite and non-negative because operators like
    # subgroup_reweight report observed prevalence when called directly.
    rng = derive_rng(0, "step", 0, op_name)
    direct_out, direct_res = op.apply(data, identity_params, rng, schema)
    assert _data_equal(direct_out, before), f"{op_name}: direct apply() changed identity output"
    assert _data_equal(data, before), f"{op_name}: direct apply() mutated input data"
    direct_sev = direct_res.realised_severity
    assert math.isfinite(direct_sev) and direct_sev >= 0.0, (
        f"{op_name}: direct apply() returned invalid realised_severity={direct_sev!r}"
    )


@pytest.mark.parametrize("op_name", BUILTIN_OPERATORS)
def test_operator_property_contract(op_name: str) -> None:
    op, config, data, schema = _prepare(op_name)
    before = _snapshot(data)

    @settings(max_examples=25, deadline=None)
    @given(params=_params_strategy(op), seed=st.integers(min_value=0, max_value=10_000))
    def check(params: dict[str, Any], seed: int) -> None:
        out1, ev1 = _run(op_name, config, params, data, schema, seed=seed)
        # 2. Input data remains unchanged after the first execution.
        assert _data_equal(data, before), f"{op_name}: input data was mutated for params={params}"
        out1_snapshot = _snapshot(out1)

        # 3. Identical parameters and seed produce identical output, without mutating input.
        out2, ev2 = _run(op_name, config, params, data, schema, seed=seed)
        assert _data_equal(data, before), (
            f"{op_name}: input data was mutated on replay for params={params}"
        )
        assert _data_equal(out1_snapshot, out2), (
            f"{op_name}: non-deterministic output for params={params}"
        )
        assert ev1["realised_severity"] == ev2["realised_severity"]

        # 4. Preserve modality-specific structure.
        if op.modality == "tabular":
            assert isinstance(before.X, Table) and isinstance(out1.X, Table)
            assert out1.n_rows == before.n_rows
            assert out1.X.names == before.X.names
            for col in before.X.names:
                assert out1.X[col].dtype.kind == before.X[col].dtype.kind, (
                    f"{op_name}: column {col!r} dtype kind changed from "
                    f"{before.X[col].dtype.kind!r} to {out1.X[col].dtype.kind!r}"
                )
        else:
            assert isinstance(before.X, ImageArray) and isinstance(out1.X, ImageArray)
            assert out1.X.images.shape == before.X.images.shape

        # 5. realised_severity is finite and non-negative.
        sev = ev1["realised_severity"]
        assert math.isfinite(sev) and sev >= 0.0, (
            f"{op_name}: invalid realised_severity={sev!r} for params={params}"
        )

    check()
