import importlib.util
import json

import numpy as np
import pytest

from robustera import Budget, StressTest
from robustera.core.errors import InvalidRunSpecError, InvalidScenarioError
from robustera.core.replay import replay
from robustera.reporting import validate_report

try:
    import pandas as pd
except ImportError:  # pandas is optional: the minimal-install CI job runs without it
    pd = None

requires_pandas = pytest.mark.skipif(pd is None, reason="needs pandas")


SCEN = [
    {"operator": "mcar", "params": {"rate": [0.0, 0.8]}},
    {"operator": "gaussian_noise", "params": {"scale": [0.0, 2.0]}},
]


@pytest.fixture(scope="module")
def result(hgb_model, cancer_splits):
    _, _, Xs, ys, Xc, yc = cancer_splits
    return StressTest(hgb_model, scenarios=SCEN).run(
        Xs,
        ys,
        confirm=(Xc, yc),
        metric="f1_macro",
        threshold=0.9,
        budget=Budget(max_evaluations=40, shrink_evaluations=6, confirmation_evaluations=6),
        seed=7,
        n_boot=100,
    )


def test_budget_enforced(result):
    b = result.manifest["budget"]
    assert b["evaluations"] <= 40 and b["confirm_evaluations"] <= 6
    phases = [r.phase for r in result.records if not r.cached]
    assert phases[0] == "baseline"
    assert sum(p in ("baseline", "sweep", "search", "shrink") for p in phases) <= 40
    # the predictions counter equals the rows actually predicted
    assert b["predictions"] == sum(
        r.predictions for r in result.records if not r.cached and r.phase not in ("subgroup",)
    )


def test_confirmation_locked_and_corrected(result):
    c = result.confirmation
    assert c is not None and c["family_size"] <= 5 and c["correction"] == "holm"
    keys = [e["key"] for e in c["scenarios"]]
    import hashlib

    assert hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() == c["lock_hash"]
    # search phase records all precede the first holdout prediction
    first_confirm = min(r.index for r in result.records if r.split == "confirm")
    assert all(
        r.index < first_confirm
        for r in result.records
        if r.split == "search" and r.phase in ("search", "shrink", "sweep")
    )
    for e in c["scenarios"]:
        if e["p_adjusted"] is not None:
            assert e["p_adjusted"] >= e["p_value"] - 1e-12
            assert e["confirmed"] == (e["p_adjusted"] < c["alpha"])


def test_report_schema_and_exports(result, tmp_path):
    doc = validate_report(result.to_json())
    assert doc.decision == result.decision
    out = result.save(tmp_path / "bundle")
    for f in (
        "manifest.json",
        "report.json",
        "records.jsonl",
        "report.html",
        "evaluations.csv",
        "tables.tex",
    ):
        assert (out / f).stat().st_size > 0, f
    # PDF figures need the optional matplotlib extra; without it they are skipped
    has_matplotlib = importlib.util.find_spec("matplotlib") is not None
    assert (out / "figures.pdf").exists() == has_matplotlib
    assert result.export(tmp_path / "r.svg").exists()
    assert "\\begin{tabular}" in (out / "tables.tex").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        result.export(tmp_path / "r.docx")
    html = result._repr_html_()
    assert "<html" not in html and "Robustera stress-test report" in html


def test_replay_is_exact(result, hgb_model, cancer_splits, tmp_path):
    from robustera import EvalData, wrap_model

    _, _, Xs, ys, Xc, yc = cancer_splits
    bundle = result.save(tmp_path / "b")
    rep = replay(bundle, wrap_model(hgb_model), EvalData.build(Xs, ys), EvalData.build(Xc, yc))
    assert rep.ok, rep.mismatches[:3]
    assert rep.n_checked >= 30
    # tampered data is detected
    Xbad = Xs.copy()
    Xbad[0, 0] += 1
    rep2 = replay(bundle, wrap_model(hgb_model), EvalData.build(Xbad, ys), EvalData.build(Xc, yc))
    assert not rep2.ok and rep2.fingerprints["data:search"] is False


def test_envelope_decision(hgb_model, cancer_splits):
    _, _, Xs, ys, Xc, yc = cancer_splits
    res = StressTest(hgb_model, scenarios=SCEN).run(
        Xs,
        ys,
        confirm=(Xc, yc),
        metric="f1_macro",
        threshold=0.9,
        budget=30,
        seed=1,
        n_boot=100,
        envelope={"mcar.rate": [0, 0.8], "gaussian_noise.scale": [0, 2.0]},
    )
    if res.confirmation["n_confirmed"] > 0:
        assert res.decision == "fail" and res.exit_code == 1
        assert any("envelope" in r for r in res.reasons)


def test_clean_failure_gives_fail(hgb_model, cancer_splits):
    _, _, Xs, ys, *_ = cancer_splits
    res = StressTest(hgb_model, scenarios=SCEN).run(
        Xs, ys, metric="accuracy", threshold=0.999, budget=12, n_boot=50, sweep_points=0
    )
    assert res.decision == "fail" and "clean model fails" in res.reasons[0]


def test_invalid_runs(hgb_model, cancer_splits):
    _, _, Xs, ys, *_ = cancer_splits
    with pytest.raises(InvalidRunSpecError):
        StressTest(hgb_model).run(Xs, ys)  # no metric/threshold
    with pytest.raises(InvalidRunSpecError, match="independent"):
        StressTest(hgb_model).run(Xs, ys, confirm=(Xs, ys), metric="accuracy", threshold=0.5)
    with pytest.raises(InvalidScenarioError):
        StressTest(
            hgb_model,
            scenarios=[
                {"operator": "mcar", "config": {"features": ["zz"]}, "params": {"rate": [0, 0.5]}}
            ],
        ).run(Xs, ys, metric="accuracy", threshold=0.5)
    with pytest.raises(Exception, match="scale"):
        StressTest(hgb_model).run(
            Xs,
            ys,
            gates=[{"metric": "accuracy", "threshold": 0.9}, {"metric": "ece", "threshold": 0.1}],
        )


def test_regression_run(small_reg):
    model, X, y = small_reg
    res = StressTest(model).run(X, y, metric="rmse", threshold=30.0, budget=20, n_boot=50)
    assert res.baseline.metrics["rmse"] < 30 and "mae" in res.baseline.metrics
    assert res.decision in ("pass", "fail")


@requires_pandas
def test_pandas_categorical_pipeline_and_subgroups():
    from sklearn.compose import make_column_transformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder

    rng = np.random.default_rng(0)
    n = 900
    df = pd.DataFrame(
        {
            "age": rng.normal(50, 10, n),
            "income": rng.lognormal(10, 0.5, n),
            "region": rng.choice(["north", "south", "east"], n),
        }
    )
    y = ((df["age"] > 50) ^ (df["region"] == "south")).astype(int).to_numpy()
    pre = make_column_transformer(
        (
            OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2
            ),
            ["region"],
        ),
        remainder="passthrough",
    )
    model = make_pipeline(pre, HistGradientBoostingClassifier(random_state=0)).fit(
        df[:300], y[:300]
    )
    scen = [
        {
            "operator": "category_shift",
            "config": {"feature": "region"},
            "params": {"rate": [0.0, 1.0]},
        },
        {
            "operator": "mar",
            "config": {"features": ["age"], "condition": "income"},
            "params": {"rate": [0.0, 0.7]},
        },
    ]
    res = StressTest(model, scenarios=scen).run(
        df[300:600],
        y[300:600],
        confirm=(df[600:], y[600:]),
        groups=["region"],
        metric="balanced_accuracy",
        threshold=0.8,
        budget=30,
        n_boot=60,
        min_subgroup_support=50,
    )
    assert res.baseline.metrics["balanced_accuracy"] > 0.8
    assert res.atlas.n_failed > 0, "category shift of the decisive feature must break the model"
    sg = res.subgroups["search"]
    assert sg["worst"] is not None and {r["level"] for r in sg["subgroups"]} == {
        "north",
        "south",
        "east",
    }


def test_checkpoint_resume_reproduces_run(small_clf, tmp_path):
    model, Xs, ys, Xc, yc = small_clf
    kw = dict(metric="accuracy", threshold=0.85, budget=25, seed=3, n_boot=50)
    ck = tmp_path / "ck.jsonl"
    full = StressTest(model, scenarios=SCEN).run(Xs, ys, confirm=(Xc, yc), checkpoint=ck, **kw)
    assert ck.exists()
    # truncate the checkpoint as if the run had been interrupted
    lines = ck.read_text(encoding="utf-8").splitlines()[:12]
    ck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    resumed = StressTest(model, scenarios=SCEN).run(
        Xs, ys, confirm=(Xc, yc), checkpoint=ck, resume=True, **kw
    )
    a = [(r.key, r.margin) for r in full.records]
    b = [(r.key, r.margin) for r in resumed.records]
    assert a == b


def test_shifts_and_progress(small_clf):
    model, Xs, ys, Xc, yc = small_clf
    seen = []
    res = StressTest(model, scenarios=SCEN).run(
        Xs,
        ys,
        metric="accuracy",
        threshold=0.5,
        budget=15,
        n_boot=40,
        shifts={"other_site": (Xc + 0.5, yc)},
        progress=seen.append,
    )
    assert "other_site" in res.shifts and len(seen) == len(res.records)


def test_callable_model_and_unlabelled_run(small_clf):
    model, Xs, *_ = small_clf
    st = (
        StressTest(model.predict_proba, task="classification", scenarios=SCEN[:1])
        if False
        else None
    )
    from robustera import CallableAdapter

    a = CallableAdapter(
        None, predict_proba_fn=model.predict_proba, task="classification", classes=[0, 1]
    )
    res = StressTest(a, scenarios=SCEN[:1]).run(
        Xs, None, metric="mean_confidence", threshold=0.7, budget=12, n_boot=30
    )
    assert "accuracy" not in res.baseline.metrics
    assert res.baseline.metrics["mean_confidence"] > 0.5
    del st


def _norm_schema(node):
    """pydantic < 2.11 leaves out ``additionalProperties: true`` on open objects; that is
    JSON Schema's default, so both spellings describe the same schema."""
    if isinstance(node, dict):
        return {
            k: _norm_schema(v)
            for k, v in node.items()
            if not (k == "additionalProperties" and v is True)
        }
    if isinstance(node, list):
        return [_norm_schema(v) for v in node]
    return node


def test_published_schema_is_current_and_validates(result):
    """The committed JSON Schema matches the code and accepts a real report."""
    import json
    from pathlib import Path

    jsonschema = pytest.importorskip("jsonschema")
    from robustera.reporting import json_schema

    path = Path(__file__).resolve().parents[2] / "docs" / "schema" / "report.schema.json"
    committed = json.loads(path.read_text(encoding="utf-8"))

    assert _norm_schema(committed) == _norm_schema(json.loads(json.dumps(json_schema()))), (
        "regenerate docs/schema/report.schema.json"
    )
    jsonschema.validate(json.loads(result.to_json()), committed)


def test_published_config_schema_is_current_and_accepts_configs():
    """The committed config JSON Schema matches RunConfig and accepts real configs."""
    import json
    from pathlib import Path

    import yaml

    jsonschema = pytest.importorskip("jsonschema")
    from robustera.cli.config import RunConfig
    from robustera.cli.wizard import Answers, ScenarioChoice, config_text

    root = Path(__file__).resolve().parents[2]
    committed = json.loads(
        (root / "docs" / "schema" / "config.schema.json").read_text(encoding="utf-8")
    )
    assert _norm_schema(committed) == _norm_schema(RunConfig.model_json_schema()), (
        "regenerate docs/schema/config.schema.json with: robustera schema --config"
    )

    # Every example config validates against the schema.
    examples = sorted((root / "examples" / "configs").glob("*.yaml"))
    assert examples, "expected example configs under examples/configs/"
    for path in examples:
        jsonschema.validate(yaml.safe_load(path.read_text(encoding="utf-8")), committed)

    # So does the config the init wizard writes.
    wizard_text = config_text(
        Answers(
            source={"type": "sklearn", "name": "wine"},
            task="classification",
            model={
                "estimator": "LogisticRegression",
                "preprocess": ["SimpleImputer", "StandardScaler"],
            },
            split={"train": 0.4, "search": 0.3, "confirm": 0.3, "seed": 0},
            metric="accuracy",
            threshold=0.8,
            scenarios=[ScenarioChoice("missing", "mcar", "rate", 0.5, 0.1)],
        )
    )
    jsonschema.validate(yaml.safe_load(wizard_text), committed)
