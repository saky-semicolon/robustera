import numpy as np
import pytest

from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import InvalidScenarioError
from robustera.scenarios import (
    OPERATORS,
    Operator,
    OperatorResult,
    ParamSpec,
    ScenarioSpace,
    ScenarioSpec,
    StepSpec,
    apply_scenario,
    make_operator,
    register_operator,
)

try:
    import pandas as pd
except ImportError:  # pandas is optional: the minimal-install CI job runs without it
    pd = None

requires_pandas = pytest.mark.skipif(pd is None, reason="needs pandas")


@pytest.fixture
def tab():
    if pd is None:
        pytest.skip("needs pandas")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=200),
            "b": rng.uniform(0, 10, 200),
            "c": rng.choice(["x", "y", "z"], 200),
            "id": np.arange(200),
        }
    )
    d = EvalData.build(df, (df["a"] > 0).astype(int).to_numpy(), groups=["c"])
    s = TabularSchema.infer(d.X, immutable=["id"])
    return d, s


def run(op, params, d, s, seed=0, config=None):
    spec = ScenarioSpec(
        steps=(StepSpec(operator=op, config=config or {}, params=params),), seed=seed
    )
    return apply_scenario(spec, d, s)


def test_all_builtin_operators_registered():
    expected = {
        "mcar",
        "mar",
        "mnar",
        "feature_dropout",
        "group_dropout",
        "gaussian_noise",
        "affine_shift",
        "category_shift",
        "subgroup_reweight",
        "gaussian_blur",
        "jpeg",
        "brightness",
        "contrast",
        "occlusion",
        "sensor_noise",
        "salt_pepper",
    }
    assert expected <= set(OPERATORS.names())


@requires_pandas
def test_mcar_rate_and_nesting(tab):
    d, s = tab
    out3, ev3 = run("mcar", {"rate": 0.3}, d, s, config={"features": ["a", "b"]})
    out5, _ = run("mcar", {"rate": 0.5}, d, s, config={"features": ["a", "b"]})
    m3 = np.isnan(out3.X["a"])
    m5 = np.isnan(out5.X["a"])
    assert abs(ev3[0]["realised_severity"] - 0.3) < 0.07
    assert np.all(m5[m3]), "common random numbers: masks must be nested"
    assert not np.isnan(d.X["a"]).any(), "original data must be preserved"
    assert out3.y is d.y or np.array_equal(out3.y, d.y)


@requires_pandas
def test_mcar_identity_and_immutable(tab):
    d, s = tab
    out, ev = run("mcar", {"rate": 0.0}, d, s)
    assert ev[0]["realised_severity"] == 0.0 and out is d
    with pytest.raises(InvalidScenarioError, match="immutable"):
        run("mcar", {"rate": 0.2}, d, s, config={"features": ["id"]})


@requires_pandas
def test_out_of_range_and_unknown_params(tab):
    d, s = tab
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("mcar", {"rate": 1.5}, d, s)
    with pytest.raises(InvalidScenarioError, match="unknown parameters"):
        run("mcar", {"ratio": 0.5}, d, s)
    with pytest.raises(InvalidScenarioError, match="numeric"):
        run("mcar", {"rate": "high"}, d, s)
    with pytest.raises(InvalidScenarioError):
        make_operator("does_not_exist")
    with pytest.raises(InvalidScenarioError, match="invalid config"):
        make_operator("mcar", {"bogus": 1})


@requires_pandas
def test_mar_calibrated_and_depends_on_condition(tab):
    d, s = tab
    out, _ev = run(
        "mar", {"rate": 0.4, "strength": 4.0}, d, s, config={"features": ["a"], "condition": "b"}
    )
    m = np.isnan(out.X["a"])
    assert abs(m.mean() - 0.4) < 0.1
    b = d.X["b"]
    assert b[m].mean() > b[~m].mean(), "high condition values should be masked more"
    with pytest.raises(InvalidScenarioError, match="condition"):
        run("mar", {"rate": 0.4}, d, s, config={"features": ["a"], "condition": "a"})


@requires_pandas
def test_mnar_self_masking(tab):
    d, s = tab
    out, _ = run("mnar", {"rate": 0.3, "strength": 4.0}, d, s, config={"features": ["b"]})
    m = np.isnan(out.X["b"])
    assert d.X["b"][m].mean() > d.X["b"][~m].mean()


@requires_pandas
def test_noise_bounded_and_numeric_only(tab):
    d, s = tab
    out, ev = run("gaussian_noise", {"scale": 3.0}, d, s, config={"features": ["b"]})
    assert out.X["b"].min() >= s["b"].lower and out.X["b"].max() <= s["b"].upper
    assert ev[0]["realised_severity"] > 0
    with pytest.raises(InvalidScenarioError, match="categorical"):
        run("gaussian_noise", {"scale": 1.0}, d, s, config={"features": ["c"]})


@requires_pandas
def test_feature_and_group_dropout(tab):
    d, s = tab
    out, ev = run(
        "feature_dropout", {"fraction": 0.5}, d, s, config={"features": ["a", "b"], "fill": "mean"}
    )
    assert len(ev[0]["dropped"]) == 1
    f = ev[0]["dropped"][0]
    assert np.allclose(out.X[f], np.nanmean(d.X[f]))
    out, ev = run("group_dropout", {"group": "g1"}, d, s, config={"groups": {"g1": ["a", "b"]}})
    assert np.isnan(out.X["a"]).all() and np.isnan(out.X["b"]).all()
    with pytest.raises(InvalidScenarioError):
        run("group_dropout", {"group": "g9"}, d, s, config={"groups": {"g1": ["a"]}})


@requires_pandas
def test_category_shift_valid_targets(tab):
    d, s = tab
    out, ev = run("category_shift", {"rate": 1.0}, d, s, config={"feature": "c", "to": "z"})
    assert set(out.X["c"]) == {"z"}
    out, _ev = run("category_shift", {"rate": 1.0}, d, s, config={"feature": "c"})
    assert np.all(out.X["c"] != d.X["c"])  # always a *different* valid category
    with pytest.raises(InvalidScenarioError, match="not a valid category"):
        run("category_shift", {"rate": 0.5}, d, s, config={"feature": "c", "to": "w"})
    with pytest.raises(InvalidScenarioError, match="not categorical"):
        run("category_shift", {"rate": 0.5}, d, s, config={"feature": "a"})


@requires_pandas
def test_subgroup_reweight(tab):
    d, s = tab
    out, _ev = run(
        "subgroup_reweight", {"prevalence": 0.8}, d, s, config={"group": "c", "target": "x"}
    )
    assert out.n_rows == d.n_rows
    assert abs(np.mean(out.groups["c"] == "x") - 0.8) < 0.01
    # labels follow their rows
    assert np.array_equal(out.y, (out.X["a"] > 0).astype(int))
    with pytest.raises(InvalidScenarioError, match="min_support"):
        run(
            "subgroup_reweight",
            {"prevalence": 0.5},
            d,
            s,
            config={"group": "c", "target": "x", "min_support": 1000},
        )


@requires_pandas
def test_affine_shift(tab):
    d, s = tab
    out, _ = run("affine_shift", {"scale": 0.5, "shift": 0.0}, d, s, config={"features": ["b"]})
    np.testing.assert_allclose(out.X["b"], d.X["b"] * 1.5)


@requires_pandas
def test_label_invalidating_operator_rejected(tab):
    d, s = tab

    class FlipLabels(Operator):
        name = "test_flip_labels"
        label_policy = "invalidates"

        def params(self):
            return [ParamSpec(name="p", low=0, high=1, identity=0)]

        def apply(self, data, values, rng, schema):
            return data, OperatorResult(realised_severity=values["p"])

    if "test_flip_labels" not in OPERATORS:
        register_operator(FlipLabels)
    with pytest.raises(InvalidScenarioError, match="label-invalidating"):
        run("test_flip_labels", {"p": 0.5}, d, s)
    # allowed for label-free diagnostics
    spec = ScenarioSpec(steps=(StepSpec(operator="test_flip_labels", params={"p": 0.5}),))
    apply_scenario(spec, d, s, labelled_metrics=False)


def test_scenario_key_stable_and_sensitive():
    a = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.1}),), seed=1)
    b = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.1}),), seed=1)
    c = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.1}),), seed=2)
    assert a.key() == b.key() != c.key()
    assert "mcar" in a.describe() and ScenarioSpec().describe() == "clean"


@requires_pandas
def test_space_encode_decode_and_constraints(tab):
    _d, _s = tab
    sp = ScenarioSpace(
        [
            {"operator": "mcar", "params": {"rate": [0.0, 0.8]}},
            {
                "operator": "group_dropout",
                "config": {"groups": {"g": ["a"]}},
                "params": {"group": {"choices": ["none", "g"]}},
            },
            {"operator": "jpeg", "params": {"quality": [10, 90]}},
        ],
        constraints=[
            {"type": "forbid", "when": {"mcar.rate": [0.5, 0.8], "group_dropout.group": ["g"]}}
        ],
    )
    assert sp.names == ["mcar.rate", "group_dropout.group", "jpeg.quality"]
    v = sp.decode(np.array([0.5, 0.9, 0.5]))
    assert v == {"mcar.rate": 0.4, "group_dropout.group": "g", "jpeg.quality": 50}
    assert sp.decode(sp.encode(v)) == v
    assert not sp.is_valid({"mcar.rate": 0.6, "group_dropout.group": "g", "jpeg.quality": 50})
    assert sp.is_valid({"mcar.rate": 0.6, "group_dropout.group": "none", "jpeg.quality": 50})
    with pytest.raises(InvalidScenarioError):
        sp.to_scenario({"mcar.rate": 0.6, "group_dropout.group": "g", "jpeg.quality": 50}, 0)
    assert sp.mildest()["group_dropout.group"] == "none"
    assert sp.severity(sp.mildest()) == 0.0


def test_space_rejects_bad_definitions():
    with pytest.raises(InvalidScenarioError):
        ScenarioSpace([])
    with pytest.raises(InvalidScenarioError, match="no searchable"):
        ScenarioSpace([{"operator": "mcar", "params": {"rate": 0.2}}])
    with pytest.raises(InvalidScenarioError, match="outside"):
        ScenarioSpace([{"operator": "mcar", "params": {"rate": [0.0, 1.5]}}])
    with pytest.raises(InvalidScenarioError, match="unknown dimensions"):
        ScenarioSpace(
            [{"operator": "mcar", "params": {"rate": [0.0, 0.5]}}],
            constraints=[{"type": "linear", "coefficients": {"zz": 1}, "upper": 1}],
        )
    with pytest.raises(InvalidScenarioError, match="type"):
        ScenarioSpace(
            [{"operator": "mcar", "params": {"rate": [0.0, 0.5]}}],
            constraints=[{"expr": "mcar.rate < 0.3"}],
        )


def test_linear_constraint():
    sp = ScenarioSpace(
        [
            {"operator": "mcar", "params": {"rate": [0, 1]}},
            {"operator": "gaussian_noise", "params": {"scale": [0, 2]}},
        ],
        constraints=[
            {
                "type": "linear",
                "coefficients": {"mcar.rate": 1.0, "gaussian_noise.scale": 0.5},
                "upper": 1.0,
            }
        ],
    )
    assert sp.is_valid({"mcar.rate": 0.5, "gaussian_noise.scale": 1.0})
    assert not sp.is_valid({"mcar.rate": 0.6, "gaussian_noise.scale": 1.0})
    assert sp.valid_mask(np.array([[0.5, 0.5], [1.0, 1.0]])).tolist() == [True, False]


@requires_pandas
def test_composition_and_seed_determinism(tab):
    d, s = tab
    steps = (
        StepSpec(operator="mcar", config={"features": ["a"]}, params={"rate": 0.3}),
        StepSpec(operator="gaussian_noise", config={"features": ["b"]}, params={"scale": 1.0}),
    )
    o1, _ = apply_scenario(ScenarioSpec(steps=steps, seed=5), d, s)
    o2, _ = apply_scenario(ScenarioSpec(steps=steps, seed=5), d, s)
    o3, _ = apply_scenario(ScenarioSpec(steps=steps, seed=6), d, s)
    assert o1.X.fingerprint() == o2.X.fingerprint() != o3.X.fingerprint()


def test_operator_describe():
    info = make_operator("mcar").describe()
    assert info["name"] == "mcar" and info["params"][0]["name"] == "rate"
