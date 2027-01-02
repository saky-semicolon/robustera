"""Scenario operators, specifications and search spaces."""

from robustera.scenarios import image as _image  # noqa: F401  (registers operators)
from robustera.scenarios import tabular as _tabular  # noqa: F401
from robustera.scenarios import text as _text  # noqa: F401
from robustera.scenarios.base import (
    OPERATORS,
    LabelPolicy,
    Operator,
    OperatorResult,
    ParamSpec,
    make_operator,
    register_operator,
)
from robustera.scenarios.spec import (
    Dimension,
    ForbiddenRegion,
    LinearConstraint,
    RangeSpec,
    ScenarioSpace,
    ScenarioSpec,
    StepSpec,
    StepTemplate,
    apply_scenario,
)

__all__ = [
    "OPERATORS",
    "Dimension",
    "ForbiddenRegion",
    "LabelPolicy",
    "LinearConstraint",
    "Operator",
    "OperatorResult",
    "ParamSpec",
    "RangeSpec",
    "ScenarioSpace",
    "ScenarioSpec",
    "StepSpec",
    "StepTemplate",
    "apply_scenario",
    "make_operator",
    "register_operator",
]
