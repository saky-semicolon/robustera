"""Scenario operator contract.

An *operator* is a parameterised, seeded transformation of evaluation data. Its contract:

* ``Config`` (a Pydantic model) holds static configuration (which features, which
  conditioning variable...). It is validated against the data schema up front.
* :meth:`Operator.params` declares the searchable *severity* parameters with bounds and
  an identity value (the value at which the operator does nothing).
* :meth:`Operator.apply` must be pure: it never mutates its input, and its randomness
  comes only from the generator it receives. Robustera hands every operator a generator
  derived from ``(scenario seed, step index, operator name)`` **but not from the
  parameter values** — *common random numbers*. Consequently, e.g. MCAR masks are nested
  across rates (the mask at rate 0.3 is a subset of the mask at 0.4), which makes the
  metric a much smoother function of severity and reduces variance in comparisons.
* ``label_policy`` states how the operator relates to labels: ``"preserves"`` (labels stay
  valid), ``"resamples"`` (rows are resampled with their labels), or ``"invalidates"``
  (labels would no longer be correct; such operators are rejected for labelled metrics).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import InvalidScenarioError
from robustera.core.registry import Registry

LabelPolicy = Literal["preserves", "resamples", "invalidates"]
Modality = Literal["tabular", "image", "text"]


class ParamSpec(BaseModel):
    """A searchable operator parameter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: Literal["float", "int", "categorical"] = "float"
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None
    identity: Any = Field(None, description="Value at which the operator is a no-op.")
    increasing: bool = Field(
        True, description="Larger values are more severe (used by failure shrinking)."
    )
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> ParamSpec:
        if self.kind == "categorical":
            if not self.choices:
                raise ValueError(f"categorical parameter {self.name!r} needs choices")
        else:
            if self.low is None or self.high is None or self.low > self.high:
                raise ValueError(f"parameter {self.name!r} needs low <= high")
        return self

    def check(self, value: Any, op: str) -> Any:
        """Validate and canonicalise a value."""
        if self.kind == "categorical":
            assert self.choices is not None
            if value not in self.choices:
                raise InvalidScenarioError(
                    f"{op}.{self.name}={value!r} is not one of {list(self.choices)}"
                )
            return value
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise InvalidScenarioError(f"{op}.{self.name} must be numeric, got {value!r}") from None
        if not np.isfinite(v):
            raise InvalidScenarioError(f"{op}.{self.name} must be finite")
        assert self.low is not None and self.high is not None
        eps = 1e-12 * max(1.0, abs(self.high), abs(self.low))
        if v < self.low - eps or v > self.high + eps:
            raise InvalidScenarioError(
                f"{op}.{self.name}={v} outside the valid range [{self.low}, {self.high}]"
            )
        v = min(max(v, self.low), self.high)
        if self.kind == "int":
            if abs(v - round(v)) > 1e-9:
                raise InvalidScenarioError(f"{op}.{self.name} must be an integer, got {value!r}")
            return int(round(v))
        return v


class OperatorResult(BaseModel):
    """Realised effect of an operator application (recorded as evidence)."""

    model_config = ConfigDict(extra="allow")

    realised_severity: float = Field(
        ..., description="Operator-specific realised magnitude (e.g. fraction of cells masked)."
    )


class Operator(ABC):
    """Base class for scenario operators."""

    name: ClassVar[str]
    modality: ClassVar[Modality] = "tabular"
    label_policy: ClassVar[LabelPolicy] = "preserves"
    #: relative transformation cost per row (model inference is cost 1 per row)
    cost_per_row: ClassVar[float] = 0.05

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid")

    config: Any  # validated instance of the subclass's ``Config``

    def __init__(self, **config: Any) -> None:
        try:
            self.config = self.Config(**config)
        except ValidationError as e:
            raise InvalidScenarioError(f"invalid config for operator {self.name!r}: {e}") from None

    @abstractmethod
    def params(self) -> list[ParamSpec]:
        """Searchable parameters."""

    def param(self, name: str) -> ParamSpec:
        for p in self.params():
            if p.name == name:
                return p
        raise InvalidScenarioError(f"operator {self.name!r} has no parameter {name!r}")

    def check_params(self, values: dict[str, Any]) -> dict[str, Any]:
        """Validate a full parameter assignment (missing ones take identity values)."""
        specs = {p.name: p for p in self.params()}
        unknown = set(values) - set(specs)
        if unknown:
            raise InvalidScenarioError(
                f"operator {self.name!r}: unknown parameters {sorted(unknown)}"
            )
        out = {}
        for n, spec in specs.items():
            out[n] = spec.check(values.get(n, spec.identity), self.name)
        return out

    def validate_schema(self, schema: TabularSchema | None, data: EvalData) -> None:  # noqa: B027
        """Check the static config against the data (override in subclasses)."""

    def is_identity(self, values: dict[str, Any]) -> bool:
        return all(values[p.name] == p.identity for p in self.params())

    @abstractmethod
    def apply(
        self,
        data: EvalData,
        values: dict[str, Any],
        rng: np.random.Generator,
        schema: TabularSchema | None,
    ) -> tuple[EvalData, OperatorResult]:
        """Return transformed data (new object) and realised-effect evidence."""

    def cost(self, values: dict[str, Any]) -> float:
        """Deterministic relative transformation cost per row (0 for the identity).

        Override when the cost grows with severity (e.g. blur kernel size)."""
        return 0.0 if self.is_identity(values) else float(self.cost_per_row)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "label_policy": self.label_policy,
            "config": self.config.model_dump(mode="json"),
            "params": [p.model_dump(mode="json") for p in self.params()],
            "doc": (type(self).__doc__ or "").strip().split("\n")[0],
        }


OPERATORS: Registry[type[Operator]] = Registry("operator")


def register_operator(cls: type[Operator]) -> type[Operator]:
    """Class decorator registering an operator under ``cls.name``."""
    OPERATORS.add(cls.name, cls)
    return cls


def make_operator(name: str, config: dict[str, Any] | None = None) -> Operator:
    try:
        cls = OPERATORS.get(name)
    except KeyError as e:
        raise InvalidScenarioError(str(e)) from None
    return cls(**(config or {}))
