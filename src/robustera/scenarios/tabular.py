"""Tabular scenario operators: missingness, noise, dropout, category and population shifts.

All operators draw their random numbers with shapes that do not depend on the severity
parameters, so results are nested/monotone across severities (common random numbers).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator
from scipy.special import expit
from scipy.stats import rankdata

from robustera.core.data import EvalData, Table, TabularSchema, _is_missing_scalar, take_eval
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios.base import Operator, OperatorResult, ParamSpec, register_operator


def _table(data: EvalData, op: str) -> Table:
    if not isinstance(data.X, Table):
        raise InvalidScenarioError(f"operator {op!r} requires tabular data")
    return data.X


def _resolve_features(
    names: list[str] | None,
    data: EvalData,
    schema: TabularSchema | None,
    op: str,
    kinds: tuple[str, ...] = ("numeric", "categorical"),
) -> list[str]:
    table = _table(data, op)
    if names is None:
        if schema is None:
            return table.names
        names = [f.name for f in schema.features if not f.immutable and f.kind in kinds]
        if not names:
            raise InvalidScenarioError(f"operator {op!r}: no eligible features")
        return names
    missing = [n for n in names if n not in table.names]
    if missing:
        raise InvalidScenarioError(f"operator {op!r}: unknown features {missing}")
    if schema is not None:
        for n in names:
            spec = schema[n]
            if spec.immutable:
                raise InvalidScenarioError(
                    f"operator {op!r} may not modify immutable feature {n!r}"
                )
            if spec.kind not in kinds:
                raise InvalidScenarioError(
                    f"operator {op!r} cannot be applied to {spec.kind} feature {n!r}"
                )
    return list(names)


def _missing_value(col: np.ndarray) -> Any:
    return np.nan if col.dtype.kind == "f" else None


def _apply_mask(table: Table, feats: list[str], mask: np.ndarray) -> tuple[Table, int]:
    updates = {}
    count = 0
    for j, f in enumerate(feats):
        m = mask[:, j]
        if not m.any():
            continue
        col = table[f].copy()
        already = (
            np.isnan(col)
            if col.dtype.kind == "f"
            else np.fromiter((_is_missing_scalar(v) for v in col), bool, len(col))
        )
        count += int((m & ~already).sum())
        col[m] = _missing_value(col)
        updates[f] = col
    return table.with_columns(updates), count


def _calibrate_logistic(z: np.ndarray, rate: float, strength: float) -> np.ndarray:
    """Probabilities sigmoid(strength*z + b) with b solved so that mean(p) == rate."""
    if rate <= 0:
        return np.zeros_like(z)
    if rate >= 1:
        return np.ones_like(z)
    lo, hi = -50.0, 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if expit(strength * z + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return np.asarray(expit(strength * z + 0.5 * (lo + hi)))


def _clip_to_range(new: np.ndarray, col: np.ndarray, spec: Any) -> np.ndarray:
    """Clip perturbed values to the feature's range: the declared/inferred bounds widened
    to this split's own observed range. Bounds are inferred from the search split, and a
    holdout may legitimately extend beyond them. Clipping must never move a value just
    because the split being perturbed has a wider range."""
    finite = col[np.isfinite(col)]
    lo = -np.inf if spec.lower is None else float(spec.lower)
    hi = np.inf if spec.upper is None else float(spec.upper)
    if finite.size:
        lo, hi = min(lo, float(finite.min())), max(hi, float(finite.max()))
    return np.clip(new, lo, hi)


def _reference_sd(name: str, col: np.ndarray, schema: TabularSchema | None) -> float:
    """The feature's reference standard deviation: the schema's ``scale`` (inferred from
    the search split) when known, so that search and confirmation splits receive the same
    absolute perturbation; otherwise the standard deviation of ``col``; 1 if degenerate."""
    if schema is not None and name in schema and schema[name].scale:
        return float(schema[name].scale)  # type: ignore[arg-type]
    sd = float(np.nanstd(col)) if np.isfinite(col).any() else 0.0
    return sd if sd > 0 else 1.0


def _standardised_rank(x: np.ndarray) -> np.ndarray:
    """Rank-based standardisation robust to outliers and categoricals (missing -> 0)."""
    if x.dtype.kind == "f":
        ok = ~np.isnan(x)
        vals = x
    else:
        ok = np.fromiter((not _is_missing_scalar(v) for v in x), bool, len(x))
        vals = np.array([str(v) for v in x], dtype=object)
    z = np.zeros(len(x))
    if ok.sum() > 1:
        r = rankdata(vals[ok], method="average")
        z[ok] = (r - r.mean()) / (r.std() + 1e-12)
    return z


@register_operator
class MCAR(Operator):
    """Missing completely at random: each selected cell is masked with probability ``rate``."""

    name = "mcar"
    cost_per_row = 0.02

    class Config(Operator.Config):
        features: list[str] | None = None

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="rate",
                low=0.0,
                high=1.0,
                identity=0.0,
                description="Per-cell missingness probability.",
            )
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name)
        u = rng.random((table.n_rows, len(feats)))
        new, count = _apply_mask(table, feats, u < values["rate"])
        res = OperatorResult(realised_severity=count / max(1, u.size), cells_masked=count)
        return EvalData(
            X=new, y=data.y, groups=data.groups, clusters=data.clusters, name=data.name
        ), res


@register_operator
class MAR(Operator):
    """Missing at random: masking probability of ``features`` depends on an observed
    ``condition`` feature via a calibrated logistic model (mean rate = ``rate``)."""

    name = "mar"
    cost_per_row = 0.03

    class Config(Operator.Config):
        features: list[str]
        condition: str
        direction: Literal["high", "low"] = "high"

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="rate",
                low=0.0,
                high=1.0,
                identity=0.0,
                description="Average missingness probability.",
            ),
            ParamSpec(
                name="strength",
                low=0.0,
                high=5.0,
                identity=2.0,
                increasing=True,
                description="Logistic slope on the standardised condition rank.",
            ),
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        feats = _resolve_features(self.config.features, data, schema, self.name)
        if self.config.condition not in _table(data, self.name).names:
            raise InvalidScenarioError(f"mar: unknown condition feature {self.config.condition!r}")
        if self.config.condition in feats:
            raise InvalidScenarioError(
                "mar: the condition feature must not be masked itself (that would be MNAR)"
            )

    def is_identity(self, values: dict[str, Any]) -> bool:
        return bool(values["rate"] == 0.0)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name)
        z = _standardised_rank(table[self.config.condition])
        if self.config.direction == "low":
            z = -z
        p = _calibrate_logistic(z, values["rate"], values["strength"])
        u = rng.random((table.n_rows, len(feats)))
        new, count = _apply_mask(table, feats, u < p[:, None])
        res = OperatorResult(realised_severity=count / max(1, u.size), cells_masked=count)
        return EvalData(
            X=new, y=data.y, groups=data.groups, clusters=data.clusters, name=data.name
        ), res


@register_operator
class MNAR(Operator):
    """Missing not at random (self-masking): a cell's masking probability depends on its own
    (standardised-rank) value."""

    name = "mnar"
    cost_per_row = 0.03

    class Config(Operator.Config):
        features: list[str] | None = None
        direction: Literal["high", "low"] = "high"

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(name="rate", low=0.0, high=1.0, identity=0.0),
            ParamSpec(name="strength", low=0.0, high=5.0, identity=2.0),
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name)

    def is_identity(self, values: dict[str, Any]) -> bool:
        return bool(values["rate"] == 0.0)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name)
        u = rng.random((table.n_rows, len(feats)))
        mask = np.zeros_like(u, dtype=bool)
        sign = 1.0 if self.config.direction == "high" else -1.0
        for j, f in enumerate(feats):
            p = _calibrate_logistic(
                sign * _standardised_rank(table[f]), values["rate"], values["strength"]
            )
            mask[:, j] = u[:, j] < p
        new, count = _apply_mask(table, feats, mask)
        res = OperatorResult(realised_severity=count / max(1, u.size), cells_masked=count)
        return EvalData(
            X=new, y=data.y, groups=data.groups, clusters=data.clusters, name=data.name
        ), res


def _fill(col: np.ndarray, strategy: str, value: Any) -> np.ndarray:
    out = col.copy()
    if strategy == "missing":
        out[:] = _missing_value(col)
    elif strategy == "constant":
        out[:] = value
    elif strategy == "mean":
        if col.dtype.kind != "f":
            vals, counts = np.unique(np.array([str(v) for v in col]), return_counts=True)
            mode = vals[np.argmax(counts)]
            out[:] = next(v for v in col if str(v) == mode)
        else:
            out[:] = np.nanmean(col) if np.isfinite(col).any() else 0.0
    return out


@register_operator
class FeatureDropout(Operator):
    """Remove a fraction of the selected features entirely (sensor/pipeline outage).

    Dropped features are set to missing, their mean/mode or a constant. Which features are
    dropped is a seeded random order, nested across fractions.
    """

    name = "feature_dropout"
    cost_per_row = 0.01

    class Config(Operator.Config):
        features: list[str] | None = None
        fill: Literal["missing", "mean", "constant"] = "missing"
        value: float = 0.0

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="fraction", low=0.0, high=1.0, identity=0.0)]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name)
        order = rng.permutation(len(feats))
        k = int(np.floor(values["fraction"] * len(feats) + 1e-9))
        dropped = [feats[i] for i in order[:k]]
        updates = {f: _fill(table[f], self.config.fill, self.config.value) for f in dropped}
        res = OperatorResult(realised_severity=k / max(1, len(feats)), dropped=dropped)
        return EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        ), res


@register_operator
class GroupDropout(Operator):
    """Drop one named group of features (e.g. all lab values), chosen by a categorical
    parameter. ``"none"`` is the identity."""

    name = "group_dropout"
    cost_per_row = 0.01

    class Config(Operator.Config):
        groups: dict[str, list[str]]
        fill: Literal["missing", "mean", "constant"] = "missing"
        value: float = 0.0

        @field_validator("groups")
        @classmethod
        def _nonempty(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
            if not v or any(not fs for fs in v.values()):
                raise ValueError("groups must be a non-empty mapping of non-empty lists")
            if "none" in v:
                raise ValueError("'none' is reserved for the identity")
            return v

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="group",
                kind="categorical",
                choices=("none", *sorted(self.config.groups)),
                identity="none",
                increasing=False,
            )
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        for fs in self.config.groups.values():
            _resolve_features(fs, data, schema, self.name)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        g = values["group"]
        feats = [] if g == "none" else self.config.groups[g]
        updates = {f: _fill(table[f], self.config.fill, self.config.value) for f in feats}
        res = OperatorResult(realised_severity=len(feats) / max(1, len(table.names)), dropped=feats)
        return EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        ), res


@register_operator
class GaussianNoise(Operator):
    """Additive Gaussian noise scaled by each feature's reference standard deviation (the
    search split's, so every split gets the same absolute noise), bounded to the
    declared feature range (``clip``) so values stay physically plausible."""

    name = "gaussian_noise"
    cost_per_row = 0.02

    class Config(Operator.Config):
        features: list[str] | None = None
        bound: Literal["clip", "none"] = "clip"
        integer_features: list[str] = Field(default_factory=list)

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="scale",
                low=0.0,
                high=3.0,
                identity=0.0,
                description="Noise standard deviation in units of the feature's reference "
                "std (from the search split).",
            )
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        if schema is None and self.config.features is None:
            t = _table(data, self.name)
            bad = [n for n in t.names if t[n].dtype.kind != "f"]
            if bad:
                raise InvalidScenarioError(
                    f"gaussian_noise: non-numeric features {bad}; pass features= or a schema"
                )

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        z = rng.standard_normal((table.n_rows, len(feats)))
        updates, moved = {}, []
        for j, f in enumerate(feats):
            col = table[f].astype(float)
            sd = _reference_sd(f, col, schema)
            new = col + values["scale"] * sd * z[:, j]
            if self.config.bound == "clip" and schema is not None:
                new = _clip_to_range(new, col, schema[f])
            if f in self.config.integer_features:
                new = np.round(new)
            ok = np.isfinite(col)
            moved.append(
                float(np.mean(np.abs(new[ok] - col[ok])) / (sd or 1.0)) if ok.any() else 0.0
            )
            updates[f] = new
        res = OperatorResult(realised_severity=float(np.mean(moved)) if moved else 0.0)
        return EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        ), res


@register_operator
class Quantize(Operator):
    """Quantize numeric features to multiples of ``step * sd``, where ``sd`` is each
    feature's reference standard deviation (the search split's, so every split uses the
    same bin width)."""

    name = "quantize"
    cost_per_row = 0.01

    class Config(Operator.Config):
        features: list[str] | None = None

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="step",
                low=0.0,
                high=2.0,
                identity=0.0,
                description="Quantization bin width in units of the feature's reference "
                "std (from the search split).",
            )
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        if schema is None and self.config.features is None:
            t = _table(data, self.name)
            bad = [n for n in t.names if t[n].dtype.kind != "f"]
            if bad:
                raise InvalidScenarioError(
                    f"quantize: non-numeric features {bad}; pass features= or a schema"
                )

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        step = values["step"]
        if step == 0.0:
            return data, OperatorResult(realised_severity=0.0)
        updates, moved = {}, []
        for f in feats:
            col = table[f].astype(float)
            sd = _reference_sd(f, col, schema)
            width = step * sd
            new = np.round(col / width) * width
            ok = np.isfinite(col)
            moved.append(
                float(np.mean(np.abs(new[ok] - col[ok])) / (sd or 1.0)) if ok.any() else 0.0
            )
            updates[f] = new
        res = OperatorResult(realised_severity=float(np.mean(moved)) if moved else 0.0)
        return EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        ), res


@register_operator
class Outliers(Operator):
    """Replace a fraction of values with extreme ones: ``x + sign * magnitude * sd``,
    where ``sd`` is each feature's reference standard deviation (the search split's, so
    every split receives the same absolute displacement) and ``sign`` is a random +/-1.
    Unlike ``gaussian_noise``, changed values are deliberately NOT clipped to the
    declared feature range: going outside it is the point of this operator."""

    name = "outliers"
    cost_per_row = 0.01

    class Config(Operator.Config):
        features: list[str] | None = None

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="rate",
                low=0.0,
                high=0.2,
                identity=0.0,
                description="Fraction of rows changed in each selected feature.",
            ),
            ParamSpec(
                name="magnitude",
                low=0.0,
                high=10.0,
                identity=0.0,
                description="How far a changed value moves from the original, in units "
                "of the feature's reference std (from the search split).",
            ),
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        if schema is None and self.config.features is None:
            t = _table(data, self.name)
            bad = [n for n in t.names if t[n].dtype.kind != "f"]
            if bad:
                raise InvalidScenarioError(
                    f"outliers: non-numeric features {bad}; pass features= or a schema"
                )

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        rate = float(values["rate"])
        magnitude = float(values["magnitude"])
        if rate == 0.0 or magnitude == 0.0:
            return data, OperatorResult(realised_severity=0.0)
        # Drawn independently of both parameters (common random numbers): the mask at a
        # smaller rate is nested inside the mask at a larger rate for the same seed.
        u = rng.random((table.n_rows, len(feats)))
        signs = rng.integers(0, 2, size=u.shape).astype(float) * 2.0 - 1.0
        updates, moved = {}, []
        for j, f in enumerate(feats):
            col = table[f].astype(float)
            sd = _reference_sd(f, col, schema)
            ok = np.isfinite(col)
            mask = (u[:, j] < rate) & ok
            new = col.copy()
            new[mask] = col[mask] + signs[mask, j] * magnitude * sd
            moved.append(
                float(np.mean(np.abs(new[ok] - col[ok])) / (sd or 1.0)) if ok.any() else 0.0
            )
            updates[f] = new
        res = OperatorResult(realised_severity=float(np.mean(moved)) if moved else 0.0)
        return EvalData(
            X=table.with_columns(updates),
            y=data.y,
            groups=data.groups,
            clusters=data.clusters,
            name=data.name,
        ), res


@register_operator
class AffineShift(Operator):
    """Covariate drift: ``x -> x * (1 + scale) + shift * std`` (unit/calibration drift)."""

    name = "affine_shift"
    cost_per_row = 0.01

    class Config(Operator.Config):
        features: list[str]
        bound: Literal["clip", "none"] = "none"

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="scale",
                low=-0.9,
                high=2.0,
                identity=0.0,
                description="Relative multiplicative change.",
            ),
            ParamSpec(
                name="shift",
                low=-3.0,
                high=3.0,
                identity=0.0,
                description="Additive shift in units of the feature's reference std "
                "(from the search split).",
            ),
        ]

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        feats = _resolve_features(self.config.features, data, schema, self.name, kinds=("numeric",))
        updates = {}
        for f in feats:
            col = table[f].astype(float)
            sd = _reference_sd(f, col, schema)
            new = col * (1.0 + values["scale"]) + values["shift"] * sd
            if self.config.bound == "clip" and schema is not None:
                new = _clip_to_range(new, col, schema[f])
            updates[f] = new
        sev = abs(values["scale"]) + abs(values["shift"])
        return (
            EvalData(
                X=table.with_columns(updates),
                y=data.y,
                groups=data.groups,
                clusters=data.clusters,
                name=data.name,
            ),
            OperatorResult(realised_severity=sev),
        )


@register_operator
class CategoryShift(Operator):
    """Replace a categorical feature's value with probability ``rate``, either by a declared
    target category or by a uniformly chosen *different* valid category."""

    name = "category_shift"
    cost_per_row = 0.02

    class Config(Operator.Config):
        feature: str
        to: Any = None

    def params(self) -> list[ParamSpec]:
        return [ParamSpec(name="rate", low=0.0, high=1.0, identity=0.0)]

    def _categories(self, data: EvalData, schema: TabularSchema | None) -> list[Any]:
        f = self.config.feature
        table = _table(data, self.name)
        if f not in table.names:
            raise InvalidScenarioError(f"category_shift: unknown feature {f!r}")
        if schema is not None:
            spec = schema[f]
            if spec.kind != "categorical" or not spec.categories:
                raise InvalidScenarioError(f"category_shift: feature {f!r} is not categorical")
            if spec.immutable:
                raise InvalidScenarioError(f"category_shift: feature {f!r} is immutable")
            cats = list(spec.categories)
        else:
            cats = sorted({v for v in table[f].tolist() if not _is_missing_scalar(v)}, key=str)
        if self.config.to is not None and self.config.to not in cats:
            raise InvalidScenarioError(
                f"category_shift: target {self.config.to!r} is not a valid category of {f!r}"
            )
        if len(cats) < 2:
            raise InvalidScenarioError(f"category_shift: {f!r} needs at least two categories")
        return cats

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        self._categories(data, schema)

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        table = _table(data, self.name)
        cats = self._categories(data, schema)
        col = table[self.config.feature]
        n = table.n_rows
        u = rng.random(n)
        pick = rng.integers(0, len(cats) - 1, size=n)
        new = col.copy()
        changed = 0
        for i in np.flatnonzero(u < values["rate"]):
            cur = col[i]
            if self.config.to is not None:
                target = self.config.to
            else:
                others = [c for c in cats if c != cur]
                target = others[pick[i] % len(others)]
            if _is_missing_scalar(cur) or target != cur:
                changed += 1
            new[i] = target
        return (
            EvalData(
                X=table.with_columns({self.config.feature: new}),
                y=data.y,
                groups=data.groups,
                clusters=data.clusters,
                name=data.name,
            ),
            OperatorResult(realised_severity=changed / n, rows_changed=changed),
        )


@register_operator
class SubgroupReweight(Operator):
    """Population shift: resample rows (with their labels) so that subgroup ``target`` of
    group variable ``group`` makes up ``prevalence`` of the evaluation set."""

    name = "subgroup_reweight"
    label_policy = "resamples"
    cost_per_row = 0.01

    class Config(Operator.Config):
        group: str
        target: Any
        min_support: int = Field(20, ge=1)

    def params(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prevalence",
                low=0.0,
                high=1.0,
                identity=None,
                description="Target share of the subgroup (identity = observed).",
            )
        ]

    def check_params(self, values: dict[str, Any]) -> dict[str, Any]:
        if values.get("prevalence") is None:
            unknown = set(values) - {"prevalence"}
            if unknown:
                raise InvalidScenarioError(
                    f"subgroup_reweight: unknown parameters {sorted(unknown)}"
                )
            return {"prevalence": None}
        return super().check_params(values)

    def is_identity(self, values: dict[str, Any]) -> bool:
        return values["prevalence"] is None

    def _mask(self, data: EvalData) -> np.ndarray:
        g = self.config.group
        if g in data.groups:
            arr = data.groups[g]
        elif isinstance(data.X, Table) and g in data.X.names:
            arr = data.X[g]
        else:
            raise InvalidScenarioError(f"subgroup_reweight: unknown group variable {g!r}")
        target = self.config.target
        return np.fromiter((v == target for v in arr.tolist()), dtype=bool, count=len(arr))

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:
        mask = self._mask(data)
        if mask.sum() < self.config.min_support:
            raise InvalidScenarioError(
                f"subgroup_reweight: subgroup {self.config.group}={self.config.target!r} has "
                f"{int(mask.sum())} rows < min_support={self.config.min_support}"
            )
        if (~mask).sum() < 1:
            raise InvalidScenarioError("subgroup_reweight: subgroup covers all rows")

    def apply(self, data, values, rng, schema):  # type: ignore[no-untyped-def]
        mask = self._mask(data)
        n = data.n_rows
        u = rng.random(n)
        if values["prevalence"] is None:
            return data, OperatorResult(realised_severity=float(mask.mean()))
        inside, outside = np.flatnonzero(mask), np.flatnonzero(~mask)
        k = int(round(values["prevalence"] * n))
        idx = np.empty(n, dtype=np.int64)
        idx[:k] = inside[np.minimum((u[:k] * len(inside)).astype(int), len(inside) - 1)]
        idx[k:] = outside[np.minimum((u[k:] * len(outside)).astype(int), len(outside) - 1)]
        out = take_eval(data, idx)
        return out, OperatorResult(realised_severity=k / n, observed_prevalence=float(mask.mean()))
