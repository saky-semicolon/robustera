import json
import pickle
import shutil

import numpy as np
import pytest
from typer.testing import CliRunner

from robustera.cli.main import app

runner = CliRunner()

BASE = """
task: classification
data:
  source: {type: sklearn, name: breast_cancer}
  split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0}
model:
  estimator: LogisticRegression
  params: {max_iter: 3000}
  preprocess: [SimpleImputer, StandardScaler]
gates: [{metric: f1_macro, threshold: THR}]
scenarios:
  - {operator: mcar, params: {rate: [0.0, 0.8]}}
budget: {max_evaluations: 14, confirmation_evaluations: 4}
n_boot: 50
sweep_points: 0
seed: 1
output: out
reports: [html, json]
"""


def write(tmp_path, thr=0.5, extra=""):
    p = tmp_path / "cfg.yaml"
    p.write_text(BASE.replace("THR", str(thr)) + extra, encoding="utf-8")
    return p


def test_run_pass_and_replay(tmp_path):
    cfg = write(tmp_path)
    r = runner.invoke(app, ["run", str(cfg), "-q"])
    assert r.exit_code == 0, r.output
    out = tmp_path / "out"
    assert (out / "report.html").exists() and (out / "config.yaml").exists()
    assert json.loads(r.stdout)["decision"] == "pass"
    r2 = runner.invoke(app, ["replay", str(out)])
    assert r2.exit_code == 0, r2.output
    assert json.loads(r2.stdout)["ok"] is True


def test_run_failed_gate_exit_1(tmp_path):
    r = runner.invoke(app, ["run", str(write(tmp_path, thr=0.999)), "-q"])
    assert r.exit_code == 1, r.output


def test_invalid_configs_exit_2(tmp_path):
    bad = write(tmp_path, extra="unknown_key: 1\n")
    assert runner.invoke(app, ["run", str(bad)]).exit_code == 2
    p = tmp_path / "bad.yaml"
    p.write_text(
        BASE.replace("THR", "0.5").replace("LogisticRegression", "os.system"), encoding="utf-8"
    )
    r = runner.invoke(app, ["run", str(p)])
    assert r.exit_code == 2 and "allowlist" in r.output
    p.write_text(
        BASE.replace("THR", "0.5").replace("rate: [0.0, 0.8]", "rate: [0.0, 1.8]"), encoding="utf-8"
    )
    assert runner.invoke(app, ["run", str(p)]).exit_code == 2
    p.write_text("task: [unclosed", encoding="utf-8")
    assert runner.invoke(app, ["validate", str(p)]).exit_code == 2
    p.write_text("!!python/object/apply:os.system ['echo pwned']", encoding="utf-8")
    r = runner.invoke(app, ["validate", str(p)])
    assert r.exit_code == 2  # safe_load refuses python tags


def test_pickle_requires_trust_and_hash(tmp_path):
    import hashlib

    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(0).normal(size=(50, 30))
    m = LogisticRegression().fit(X, (X[:, 0] > 0).astype(int))
    pk = tmp_path / "m.pkl"
    pk.write_bytes(pickle.dumps(m))
    digest = hashlib.sha256(pk.read_bytes()).hexdigest()
    cfg = BASE.replace("THR", "0.1").replace(
        "  estimator: LogisticRegression\n  params: {max_iter: 3000}\n"
        "  preprocess: [SimpleImputer, StandardScaler]\n",
        f"  pickle: m.pkl\n  sha256: {digest}\n",
    )
    p = tmp_path / "p.yaml"
    p.write_text(cfg, encoding="utf-8")
    r = runner.invoke(app, ["validate", str(p)])
    assert r.exit_code == 2 and "trust-model" in r.output
    assert runner.invoke(app, ["validate", str(p), "--trust-model"]).exit_code == 0
    p.write_text(cfg.replace(digest, "f" * 64), encoding="utf-8")
    r = runner.invoke(app, ["validate", str(p), "--trust-model"])
    assert r.exit_code == 2 and "SHA-256 mismatch" in r.output


def test_import_requires_flag(tmp_path):
    cfg = BASE.replace("THR", "0.5").replace(
        "  estimator: LogisticRegression\n  params: {max_iter: 3000}\n"
        "  preprocess: [SimpleImputer, StandardScaler]\n",
        "  import: 'sklearn.dummy:DummyClassifier'\n",
    )
    p = tmp_path / "i.yaml"
    p.write_text(cfg, encoding="utf-8")
    r = runner.invoke(app, ["validate", str(p)])
    assert r.exit_code == 2 and "allow-import" in r.output


def test_csv_source_and_compare(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    lines = ["a,b,c,label"] + [f"{r[0]},{r[1]},{r[2]},{t}" for r, t in zip(X, y)]
    (tmp_path / "d.csv").write_text("\n".join(lines), encoding="utf-8")
    cfg = """
task: classification
data:
  source: {type: csv, path: d.csv, target: label}
  split: {train: 0.5, search: 0.25, confirm: 0.25}
models:
  lr: {estimator: LogisticRegression}
  tree: {estimator: DecisionTreeClassifier, params: {max_depth: 3, random_state: 0}}
gates: [{metric: accuracy, threshold: 0.7}]
scenarios:
  - {operator: gaussian_noise, params: {scale: [0.0, 2.0]}}
budget: {max_evaluations: 10}
"""
    p = tmp_path / "c.yaml"
    p.write_text(cfg, encoding="utf-8")
    r = runner.invoke(app, ["compare", str(p), "--n-scenarios", "4", "-o", str(tmp_path / "cmp")])
    assert r.exit_code == 0, r.output
    summ = json.loads(r.stdout)
    assert "tree - lr" in summ
    assert (tmp_path / "cmp" / "comparison.csv").exists()


def test_misc_commands():
    assert runner.invoke(app, ["operators"]).exit_code == 0
    r = runner.invoke(app, ["schema"])
    assert r.exit_code == 0 and json.loads(r.stdout)["title"].startswith("Robustera report")
    assert runner.invoke(app, ["version"]).stdout.strip()
    from robustera import __version__

    for flag in ("--version", "-V"):
        r = runner.invoke(app, [flag])
        assert r.exit_code == 0 and r.stdout.strip() == __version__
    assert runner.invoke(app, ["run"]).exit_code == 2  # usage error


def test_operators_format_json():
    r = runner.invoke(app, ["operators", "--format", "json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout)
    assert isinstance(rows, list) and rows
    for row in rows:
        assert set(row) == {"name", "modality", "label_policy", "parameters", "description"}
        assert row["parameters"] is None or isinstance(row["parameters"], list)
        for param in row["parameters"] or []:
            assert set(param) == {"name", "kind", "low", "high", "choices"}
    by_name = {row["name"]: row for row in rows}
    assert by_name["mcar"]["modality"] == "tabular"
    assert by_name["mcar"]["label_policy"] == "preserves"
    assert by_name["mcar"]["description"].startswith("Missing completely at random")
    assert by_name["mcar"]["parameters"] == [
        {"name": "rate", "kind": "float", "low": 0.0, "high": 1.0, "choices": None}
    ]
    # Operators that need config report parameters as null, not a fake empty list.
    assert by_name["affine_shift"]["parameters"] is None
    # auto is JSON when piped (CliRunner).
    assert json.loads(runner.invoke(app, ["operators"]).stdout)


def test_operators_format_short_alias():
    r = runner.invoke(app, ["operators", "-f", "json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout)
    assert "mcar" in {row["name"] for row in rows}


def test_operators_format_text():
    r = runner.invoke(app, ["operators", "--format", "text"])
    assert r.exit_code == 0, r.output
    assert "mcar" in r.stdout
    assert "(needs config)" in r.stdout


def test_operators_invalid_format():
    r = runner.invoke(app, ["operators", "--format", "yaml"])
    assert r.exit_code == 2
    assert "format must be auto, text or json" in r.output
    assert "Traceback" not in r.output


def test_metrics_format_json():
    r = runner.invoke(app, ["metrics", "--format", "json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout)
    assert isinstance(rows, list) and rows
    for row in rows:
        assert set(row) == {"name", "task", "direction", "description"}
    by_name = {row["name"]: row for row in rows}
    assert by_name["accuracy"]["task"] == "classification"
    assert by_name["accuracy"]["direction"] == "higher"
    assert by_name["rmse"]["task"] == "regression"
    assert by_name["rmse"]["direction"] == "lower"
    # auto is JSON when piped (CliRunner).
    assert json.loads(runner.invoke(app, ["metrics"]).stdout)


def test_metrics_format_short_alias():
    r = runner.invoke(app, ["metrics", "-f", "json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.stdout)
    assert "accuracy" in {row["name"] for row in rows}


def test_metrics_format_text():
    r = runner.invoke(app, ["metrics", "--format", "text"])
    assert r.exit_code == 0, r.output
    assert "accuracy" in r.stdout
    assert "rmse" in r.stdout
    assert "[classification/higher]" in r.stdout


def test_metrics_invalid_format():
    r = runner.invoke(app, ["metrics", "--format", "yaml"])
    assert r.exit_code == 2
    assert "format must be auto, text or json" in r.output
    assert "Traceback" not in r.output


def test_replay_mismatch_exit_1(tmp_path):
    cfg = write(tmp_path)
    assert runner.invoke(app, ["run", str(cfg), "-q"]).exit_code == 0
    out = tmp_path / "out"
    rec = out / "report.json"
    doc = json.loads(rec.read_text(encoding="utf-8"))
    doc["records"][1]["metrics"]["f1_macro"] += 0.01
    rec.write_text(json.dumps(doc), encoding="utf-8")
    r = runner.invoke(app, ["replay", str(out)])
    assert r.exit_code == 1
    shutil.rmtree(out)


def test_validate_rejects_bad_envelope_like_run(tmp_path):
    """Regression: `validate` must apply the same envelope checks as `run`."""
    cfg = write(tmp_path, extra="envelope: {missing: [0.0, 0.2]}\n")
    res = runner.invoke(app, ["validate", str(cfg)])
    assert res.exit_code == 2
    assert "unknown dimension" in res.output


def test_bundle_replays_in_place_with_relative_csv_path(tmp_path):
    """Run then `replay BUNDLE` must work for configs with relative data paths."""
    from sklearn.datasets import load_breast_cancer

    proj = tmp_path / "proj"
    proj.mkdir()
    d = load_breast_cancer()
    rows = [",".join([*map(str, range(d.data.shape[1])), "target"])]
    rows += [",".join([*map(repr, x.tolist()), str(t)]) for x, t in zip(d.data, d.target)]
    (proj / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    cfg = proj / "cfg.yaml"
    cfg.write_text(
        BASE.replace("THR", "0.5")
        .replace(
            "source: {type: sklearn, name: breast_cancer}",
            "source: {type: csv, path: data.csv, target: target}",
        )
        .replace("output: out", "output: runs/r1")
        .replace("reports: [html, json]", "reports: [json, csv]"),
        encoding="utf-8",
    )
    res = runner.invoke(app, ["run", str(cfg), "--quiet", "--seed", "3"])
    assert res.exit_code == 0, res.output
    bundle = proj / "runs" / "r1"
    # only the requested formats (plus the replay core) are written
    names = {p.name for p in bundle.iterdir()}
    assert {"manifest.json", "report.json", "records.jsonl", "evaluations.csv"} <= names
    assert "report.html" not in names and "figures.pdf" not in names
    copied = (bundle / "config.yaml").read_text(encoding="utf-8")
    assert "seed: 3" in copied and str(tmp_path) not in copied  # overrides kept, no abs paths
    rep = runner.invoke(app, ["replay", str(bundle)])
    assert rep.exit_code == 0, rep.output
    assert json.loads(rep.output)["ok"] is True


def test_unexpected_exception_is_exit_2(tmp_path):
    """A TypeError from a bad estimator parameter is an invalid run, not a failed gate."""
    cfg = write(tmp_path)
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            "params: {max_iter: 3000}", "params: {max_iter: 3000, bogus_param: 1}"
        ),
        encoding="utf-8",
    )
    for cmd in ("validate", "run"):
        res = runner.invoke(app, [cmd, str(cfg)])
        assert res.exit_code == 2, (cmd, res.output)
        assert "TypeError" in res.output


def test_string_cluster_ids_are_not_features(tmp_path):
    """String cluster ids work; the column is neither trained on nor
    perturbed; the bootstrap resamples clusters."""
    rng = np.random.default_rng(0)
    n = 900
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    rows = ["a,b,site,y"] + [
        f"{a:.5f},{b:.5f},site{i % 30},{t}" for i, ((a, b), t) in enumerate(zip(X, y))
    ]
    (tmp_path / "d.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        BASE.replace("THR", "0.5")
        .replace(
            "source: {type: sklearn, name: breast_cancer}",
            "source: {type: csv, path: d.csv, target: y}\n  clusters: site",
        )
        .replace(
            "split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0}",
            "split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0, stratify: false}",
        ),
        encoding="utf-8",
    )
    res = runner.invoke(app, ["run", str(cfg), "--quiet"])
    assert res.exit_code == 0, res.output
    man = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert man["bootstrap_unit"] == "cluster"
    assert "site" not in json.dumps(man["space"])
    assert [f["name"] for f in man["schema"]["features"]] == ["a", "b"]
    assert runner.invoke(app, ["replay", str(tmp_path / "out")]).exit_code == 0


def test_envelope_outside_the_scenario_range_is_invalid(tmp_path):
    """Regression: an envelope wider than the scenario's range was silently clipped."""
    cases = {
        "[0.0, 0.9]": "outside the scenario's range",  # space is mcar.rate in [0, 0.8]
        "[0.5, 0.1]": "lo <= hi",
        "[0.0, .nan]": "finite",
        "[a, b]": "two numbers",
    }
    for env, msg in cases.items():
        cfg = write(tmp_path, extra=f"envelope: {{mcar.rate: {env}}}\n")
        for cmd in ("validate", "run"):
            r = runner.invoke(app, [cmd, str(cfg), "-q"] if cmd == "run" else [cmd, str(cfg)])
            assert r.exit_code == 2, (env, cmd, r.output)
            assert msg in r.output, (env, cmd, r.output)
    ok = write(tmp_path, extra="envelope: {mcar.rate: [0.0, 0.8]}\n")  # exactly the range
    assert runner.invoke(app, ["validate", str(ok)]).exit_code == 0


def test_compare_writes_to_the_config_output_folder(tmp_path):
    """Regression: `compare` ignored the config's `output:` and wrote nothing without -o."""
    body = BASE.replace("THR", "0.5").replace(
        "model:\n  estimator: LogisticRegression\n  params: {max_iter: 3000}\n"
        "  preprocess: [SimpleImputer, StandardScaler]\n",
        "models:\n  lr: {estimator: LogisticRegression, params: {max_iter: 3000},"
        " preprocess: [SimpleImputer, StandardScaler]}\n"
        "  tree: {estimator: DecisionTreeClassifier, params: {max_depth: 3, random_state: 0},"
        " preprocess: [SimpleImputer]}\n",
    )
    p = tmp_path / "cmp.yaml"
    p.write_text(body, encoding="utf-8")
    r = runner.invoke(app, ["compare", str(p), "--n-scenarios", "3"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "out" / "comparison.json").exists()
    assert (tmp_path / "out" / "comparison.csv").exists()
    # without an explicit `output:` nothing is written unless -o is given
    q = tmp_path / "sub" / "cmp.yaml"
    q.parent.mkdir()
    q.write_text(body.replace("output: out\n", ""), encoding="utf-8")
    assert runner.invoke(app, ["compare", str(q), "--n-scenarios", "3"]).exit_code == 0
    assert not any((tmp_path / "sub").rglob("comparison.json"))


def test_replay_detects_edited_sibling_copies(tmp_path):
    """Regression: replay verified report.json only, so an edited records.jsonl or
    manifest.json in the same folder went unnoticed."""
    cfg = write(tmp_path)
    assert runner.invoke(app, ["run", str(cfg), "-q"]).exit_code == 0
    out = tmp_path / "out"
    r = runner.invoke(app, ["replay", str(out)])
    assert r.exit_code == 0 and json.loads(r.stdout)["ok"] is True, r.output
    for name, edit in (
        ("records.jsonl", lambda t: t.replace('"margin": ', '"margin": 1', 1)),
        ("manifest.json", lambda t: t.replace('"seed": 1', '"seed": 2', 1)),
    ):
        copy = tmp_path / f"copy-{name}"
        shutil.copytree(out, copy)
        f = copy / name
        text = f.read_text(encoding="utf-8")
        assert edit(text) != text
        f.write_text(edit(text), encoding="utf-8")
        r = runner.invoke(app, ["replay", str(copy)])
        assert r.exit_code == 1, (name, r.output)
        descs = [m["description"] for m in json.loads(r.stdout)["mismatches"]]
        assert any(name in d for d in descs), descs


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish", "powershell"])
def test_completion_supported_shells(shell):
    r = runner.invoke(app, ["completion", shell])
    assert r.exit_code == 0, r.output
    assert r.stdout.strip()
    assert "robustera" in r.stdout


def test_completion_rejects_unknown_shell():
    r = runner.invoke(app, ["completion", "tcsh"])
    assert r.exit_code == 2
    for shell in ("bash", "zsh", "fish", "powershell"):
        assert shell in r.output
