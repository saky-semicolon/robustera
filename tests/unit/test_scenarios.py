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
        "quantize",
        "outliers",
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


def test_quantize_identity_selection_and_distortion():
    x = np.linspace(0.0, 10.0, 201)
    other = np.linspace(-5.0, 5.0, 201)
    X = np.column_stack([x, other])
    d = EvalData.build(X, (x > 5.0).astype(int), feature_names=["a", "b"])
    s = TabularSchema.infer(d.X)

    # Identity at step=0 returns the input unchanged.
    out0, ev0 = run("quantize", {"step": 0.0}, d, s, config={"features": ["a"]})
    assert out0 is d and ev0[0]["realised_severity"] == 0.0

    # Calling apply directly at step=0 also returns the input unchanged.
    op = make_operator("quantize", {"features": ["a"]})
    direct_out, direct_ev = op.apply(d, {"step": 0.0}, np.random.default_rng(0), s)
    assert direct_out is d and direct_ev.realised_severity == 0.0

    # Only selected features are modified; input is not mutated.
    orig_a = d.X["a"].copy()
    orig_b = d.X["b"].copy()
    out_small, ev_small = run("quantize", {"step": 0.25}, d, s, config={"features": ["a"]})
    out_large, ev_large = run("quantize", {"step": 1.0}, d, s, config={"features": ["a"]})
    np.testing.assert_array_equal(d.X["a"], orig_a)
    np.testing.assert_array_equal(d.X["b"], orig_b)
    np.testing.assert_array_equal(out_small.X["b"], orig_b)
    np.testing.assert_array_equal(out_large.X["b"], orig_b)

    # Matches formula round(x / (step * sd)) * step * sd.
    sd_a = s["a"].scale
    expected_small = np.round(orig_a / (0.25 * sd_a)) * (0.25 * sd_a)
    expected_large = np.round(orig_a / (1.0 * sd_a)) * (1.0 * sd_a)
    np.testing.assert_allclose(out_small.X["a"], expected_small)
    np.testing.assert_allclose(out_large.X["a"], expected_large)

    # Larger step produces greater distortion.
    assert ev_large[0]["realised_severity"] > ev_small[0]["realised_severity"] > 0.0


def test_quantize_edge_cases_and_validation():
    # Zero standard deviation (constant feature) and missing values.
    const = np.full(10, 5.0)
    with_nan = np.array([0.0, np.nan, 1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0])
    all_nan = np.full(10, np.nan)
    X = np.column_stack([const, with_nan, all_nan])
    d = EvalData.build(X, np.zeros(10, dtype=int), feature_names=["const", "with_nan", "all_nan"])
    s = TabularSchema.infer(d.X)

    # Constant feature falls back to reference sd=1.0 (no division by zero).
    out_c, ev_c = run("quantize", {"step": 2.0}, d, s, config={"features": ["const"]})
    assert np.all(np.isfinite(out_c.X["const"]))
    np.testing.assert_allclose(out_c.X["const"], np.round(const / 2.0) * 2.0)
    assert ev_c[0]["realised_severity"] == pytest.approx(1.0)

    # Missing values are preserved and excluded from realised_severity.
    out_n, ev_n = run("quantize", {"step": 0.5}, d, s, config={"features": ["with_nan"]})
    assert np.array_equal(np.isnan(out_n.X["with_nan"]), np.isnan(with_nan))
    assert np.isfinite(ev_n[0]["realised_severity"]) and ev_n[0]["realised_severity"] >= 0.0

    # All-NaN feature yields realised_severity 0.0 and remains all NaN.
    out_a, ev_a = run("quantize", {"step": 0.5}, d, s, config={"features": ["all_nan"]})
    assert np.isnan(out_a.X["all_nan"]).all()
    assert ev_a[0]["realised_severity"] == 0.0

    # Parameter validation and ScenarioSpace config usage.
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("quantize", {"step": 2.5}, d, s, config={"features": ["with_nan"]})
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("quantize", {"step": -0.1}, d, s, config={"features": ["with_nan"]})
    with pytest.raises(InvalidScenarioError, match="unknown parameters"):
        run("quantize", {"scale": 0.5}, d, s, config={"features": ["with_nan"]})
    with pytest.raises(InvalidScenarioError, match="invalid config"):
        make_operator("quantize", {"bogus": 1})

    sp = ScenarioSpace([{"operator": "quantize", "params": {"step": [0.0, 2.0]}}])
    assert sp.names == ["quantize.step"]
    spec = sp.to_scenario({"quantize.step": 1.0}, seed=0)
    out_sp, ev_sp = apply_scenario(spec, d, s)
    assert ev_sp[0]["operator"] == "quantize"
    assert out_sp.n_rows == d.n_rows


@requires_pandas
def test_quantize_rejects_categorical_and_immutable(tab):
    d, s = tab
    with pytest.raises(InvalidScenarioError, match="categorical"):
        run("quantize", {"step": 0.5}, d, s, config={"features": ["c"]})
    with pytest.raises(InvalidScenarioError, match="immutable"):
        run("quantize", {"step": 0.5}, d, s, config={"features": ["id"]})


def test_outliers_identity_selection_and_rate():
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    b = np.linspace(-5.0, 5.0, 400)
    X = np.column_stack([a, b])
    d = EvalData.build(X, (a > 0).astype(int), feature_names=["a", "b"])
    s = TabularSchema.infer(d.X)

    # Identity when rate == 0 or magnitude == 0.
    out_r0, ev_r0 = run(
        "outliers", {"rate": 0.0, "magnitude": 5.0}, d, s, config={"features": ["a"]}
    )
    assert out_r0 is d and ev_r0[0]["realised_severity"] == 0.0
    out_m0, ev_m0 = run(
        "outliers", {"rate": 0.2, "magnitude": 0.0}, d, s, config={"features": ["a"]}
    )
    assert out_m0 is d and ev_m0[0]["realised_severity"] == 0.0

    # Only selected features change; the input is not mutated.
    orig_a, orig_b = a.copy(), b.copy()
    out, ev = run("outliers", {"rate": 0.1, "magnitude": 5.0}, d, s, config={"features": ["a"]})
    np.testing.assert_array_equal(d.X["a"], orig_a)
    np.testing.assert_array_equal(d.X["b"], orig_b)
    np.testing.assert_array_equal(out.X["b"], orig_b)

    # About rate * n rows change, each by exactly magnitude * sd (sign aside).
    changed = out.X["a"] != orig_a
    assert abs(changed.mean() - 0.1) < 0.04
    sd_a = s["a"].scale
    np.testing.assert_allclose(np.abs(out.X["a"][changed] - orig_a[changed]), 5.0 * sd_a)
    # Deliberately unclipped: changed values leave the declared range.
    assert out.X["a"].max() > s["a"].upper or out.X["a"].min() < s["a"].lower
    assert ev[0]["realised_severity"] == pytest.approx(changed.mean() * 5.0)

    # Same seed gives the same output; masks are nested across rates (common random numbers).
    out_again, _ = run(
        "outliers", {"rate": 0.1, "magnitude": 5.0}, d, s, config={"features": ["a"]}
    )
    np.testing.assert_array_equal(out_again.X["a"], out.X["a"])
    out_big, _ = run("outliers", {"rate": 0.2, "magnitude": 5.0}, d, s, config={"features": ["a"]})
    changed_big = out_big.X["a"] != orig_a
    assert np.all(changed_big[changed])


def test_outliers_missing_validation_and_space():
    const = np.full(50, 5.0)
    with_nan = np.array([0.0, np.nan, 1.0, 2.0, np.nan, *range(3, 48)], dtype=float)
    all_nan = np.full(50, np.nan)
    X = np.column_stack([const, with_nan, all_nan])
    d = EvalData.build(X, np.zeros(50, dtype=int), feature_names=["const", "with_nan", "all_nan"])
    s = TabularSchema.infer(d.X)

    # Constant feature falls back to reference sd=1.0; values stay finite.
    out_c, _ev_c = run(
        "outliers", {"rate": 0.2, "magnitude": 3.0}, d, s, config={"features": ["const"]}
    )
    assert np.all(np.isfinite(out_c.X["const"]))
    assert set(np.unique(out_c.X["const"])) <= {2.0, 5.0, 8.0}

    # Missing values are preserved and excluded from realised_severity.
    out_n, ev_n = run(
        "outliers", {"rate": 0.2, "magnitude": 3.0}, d, s, config={"features": ["with_nan"]}
    )
    assert np.array_equal(np.isnan(out_n.X["with_nan"]), np.isnan(with_nan))
    assert np.isfinite(ev_n[0]["realised_severity"]) and ev_n[0]["realised_severity"] >= 0.0

    # All-NaN feature yields realised_severity 0.0 and remains all NaN.
    out_a, ev_a = run(
        "outliers", {"rate": 0.2, "magnitude": 3.0}, d, s, config={"features": ["all_nan"]}
    )
    assert np.isnan(out_a.X["all_nan"]).all()
    assert ev_a[0]["realised_severity"] == 0.0

    # Parameter validation and ScenarioSpace config usage.
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("outliers", {"rate": 0.3, "magnitude": 1.0}, d, s, config={"features": ["const"]})
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("outliers", {"rate": 0.1, "magnitude": 10.5}, d, s, config={"features": ["const"]})
    with pytest.raises(InvalidScenarioError, match="outside"):
        run("outliers", {"rate": -0.1, "magnitude": 1.0}, d, s, config={"features": ["const"]})
    with pytest.raises(InvalidScenarioError, match="unknown parameters"):
        run("outliers", {"scale": 0.5}, d, s, config={"features": ["const"]})
    with pytest.raises(InvalidScenarioError, match="invalid config"):
        make_operator("outliers", {"bogus": 1})

    sp = ScenarioSpace(
        [{"operator": "outliers", "params": {"rate": [0.0, 0.2], "magnitude": [0.0, 10.0]}}]
    )
    assert sp.names == ["outliers.rate", "outliers.magnitude"]
    spec = sp.to_scenario({"outliers.rate": 0.1, "outliers.magnitude": 2.0}, seed=0)
    _out_sp, ev_sp = apply_scenario(spec, d, s)
    assert ev_sp[0]["operator"] == "outliers"


@requires_pandas
def test_outliers_rejects_categorical_and_immutable(tab):
    d, s = tab
    with pytest.raises(InvalidScenarioError, match="categorical"):
        run("outliers", {"rate": 0.1, "magnitude": 1.0}, d, s, config={"features": ["c"]})
    with pytest.raises(InvalidScenarioError, match="immutable"):
        run("outliers", {"rate": 0.1, "magnitude": 1.0}, d, s, config={"features": ["id"]})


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
