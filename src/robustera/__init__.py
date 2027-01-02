"""Robustera — budget-aware discovery, confirmation and replay of ML failure boundaries."""

from robustera._version import __version__
from robustera.adapters import CallableAdapter, SklearnAdapter, wrap_model
from robustera.api import StressTest, default_space
from robustera.core.budget import Budget
from robustera.core.compare import ComparisonResult, compare_models
from robustera.core.data import (
    EvalData,
    FeatureSpec,
    ImageArray,
    Table,
    TabularSchema,
    TextArray,
)
from robustera.core.errors import (
    AdapterError,
    InvalidRunSpecError,
    InvalidScenarioError,
    ReplayMismatchError,
    RobusteraError,
    UnsafeOperationError,
)
from robustera.core.evaluator import Gate
from robustera.core.replay import ReplayReport, replay
from robustera.core.result import RunResult
from robustera.core.runner import run_stress
from robustera.core.runspec import RunSpec
from robustera.scenarios import OPERATORS, Operator, ScenarioSpace, ScenarioSpec, register_operator

__all__ = [
    "OPERATORS",
    "AdapterError",
    "Budget",
    "CallableAdapter",
    "ComparisonResult",
    "EvalData",
    "FeatureSpec",
    "Gate",
    "ImageArray",
    "InvalidRunSpecError",
    "InvalidScenarioError",
    "Operator",
    "ReplayMismatchError",
    "ReplayReport",
    "RobusteraError",
    "RunResult",
    "RunSpec",
    "ScenarioSpace",
    "ScenarioSpec",
    "SklearnAdapter",
    "StressTest",
    "Table",
    "TabularSchema",
    "TextArray",
    "UnsafeOperationError",
    "__version__",
    "compare_models",
    "default_space",
    "register_operator",
    "replay",
    "run_stress",
    "wrap_model",
]
