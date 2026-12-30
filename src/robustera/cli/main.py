"""Command-line interface.

Exit codes: ``0`` pass, ``1`` failed gate (or replay mismatch), ``2`` invalid run.

Output: ``--format auto`` (the default) prints a readable summary on a terminal and JSON
when stdout is piped or redirected, so scripts keep receiving JSON. ``--format text`` or
``--format json`` forces either.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError

from robustera._version import __version__
from robustera.core.errors import RobusteraError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Robustera: find where an ML model stops meeting its requirement, confirm it on "
        "independent data, and replay the evidence. New here? Run: robustera init"
    ),
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Print the version and exit.",
        callback=_show_version,
        is_eager=True,
    ),
) -> None:
    """Top-level options (the help text comes from ``app``)."""


EXIT_PASS, EXIT_FAIL, EXIT_INVALID = 0, 1, 2
EXIT_CANCELLED = 130  # init cancelled (Ctrl-C or end of input): nothing written


FORMAT_HELP = "Output: auto (text on a terminal, JSON when piped), text or json."


def _err(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)


def _q(p: Path | str) -> str:
    """A path quoted for copy-pasting into a POSIX shell (unchanged when already safe)."""
    import shlex

    return shlex.quote(str(p))


def _styled(text: str, **style: Any) -> str:
    return text if os.environ.get("NO_COLOR") else typer.style(text, **style)


def _bundle_dir(bundle: Path) -> Path:
    return bundle if bundle.is_dir() else bundle.parent


def _prepare(config: Path, trust_model: bool, allow_import: bool) -> dict[str, Any]:
    from robustera.cli.config import build_model, load_config, load_data, to_eval

    cfg, base = load_config(config)
    splits = load_data(cfg, base)
    groups, clusters = cfg.data.groups, cfg.data.clusters
    search = to_eval(splits["search"], "search", groups, clusters)
    confirm = (
        to_eval(splits["confirm"], "confirm", groups, clusters) if "confirm" in splits else None
    )
    models = {}
    mcs: dict[str, Any] = cfg.models or {"model": cfg.model}
    for name, mc in mcs.items():
        models[name] = build_model(
            mc, base, splits.get("train"), trust_model=trust_model, allow_import=allow_import
        )
    return {
        "cfg": cfg,
        "base": base,
        "search": search,
        "confirm": confirm,
        "models": models,
        "splits": splits,
    }


def _guard(fn: Any) -> int:
    """Run a command body. Exit 1 is reserved for a failed gate / replay mismatch: every
    exception (expected or not) means the run itself was invalid, exit 2. Set
    ``ROBUSTERA_DEBUG=1`` to get the traceback."""
    import os

    try:
        return int(fn())
    except (typer.Exit, typer.Abort, KeyboardInterrupt):
        raise
    except (RobusteraError, ValidationError, FileNotFoundError, KeyError, ValueError) as e:
        _err(f"{type(e).__name__}: {e}")
        return EXIT_INVALID
    except Exception as e:  # unexpected: still "invalid", never "gate failed"
        if os.environ.get("ROBUSTERA_DEBUG"):
            raise
        first = str(e).strip().splitlines()[0] if str(e).strip() else ""
        _err(f"unexpected {type(e).__name__}: {first} (set ROBUSTERA_DEBUG=1 for a traceback)")
        return EXIT_INVALID


@app.command(rich_help_panel="Start here")
def init(
    output: Path = typer.Option(
        Path("robustera.yaml"), "--output", "-o", help="Where to write the config."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
    check: bool | None = typer.Option(
        None, "--check/--no-check", help="Validate against the data afterwards (asked if unset)."
    ),
) -> None:
    """Answer a few questions and get a ready-to-run config file."""
    from robustera.cli.wizard import ask, config_text

    if (
        output.exists()
        and not force
        and not typer.confirm(f"{output} exists. Overwrite it?", default=False)
    ):
        _err(f"{output} exists; choose another --output or pass --force")
        raise typer.Exit(EXIT_INVALID)
    # find out now, not after all the questions, whether the file can be written
    anc = output.resolve().parent
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    if output.is_dir() or not os.access(anc, os.W_OK):
        _err(f"cannot write {output} (choose another --output)")
        raise typer.Exit(EXIT_INVALID)

    def go() -> int:
        import yaml

        from robustera.cli.config import RunConfig, load_config

        try:
            answers = ask(output)
        except typer.Abort:
            _err("cancelled: nothing was written")
            return EXIT_CANCELLED
        text = config_text(answers)
        RunConfig.model_validate(yaml.safe_load(text))  # validated before anything is written
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        load_config(output)  # the schema check a hand-written config gets
        typer.echo(_styled(f"\nWrote {output}", fg="green", bold=True))
        trust = "pickle" in answers.model
        do_check = check
        if do_check is None:
            do_check = typer.confirm(
                "Check it against your data now (loads the data and builds the model)?",
                default=not trust,
            )
        if do_check:
            if trust and not typer.confirm(
                "The model is a pickle file, and loading it runs code from it. Trust it?",
                default=False,
            ):
                typer.echo(f"Skipped. Later: robustera validate {_q(output)} --trust-model")
            else:
                return _validate(output, trust, False, "text")  # prints the next step
        flag = " --trust-model" if trust else ""
        typer.echo(f"\nNext:  robustera run {_q(output)}{flag}")
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="Start here")
def run(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML run config."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output directory."),
    budget: int | None = typer.Option(None, help="Override budget.max_evaluations."),
    seed: int | None = typer.Option(None, help="Override the seed."),
    trust_model: bool = typer.Option(False, help="Allow hash-pinned pickle models."),
    allow_import: bool = typer.Option(False, help="Allow importing model factories."),
    resume: bool = typer.Option(False, help="Resume from the checkpoint in the output dir."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress output."),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="One line per evaluation instead of a progress bar."
    ),
    fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP),
) -> None:
    """Run a stress test described by a YAML config."""
    from robustera.cli.render import Progress, render_run, resolve_format

    out_fmt = resolve_format(fmt)

    def go() -> int:
        from robustera.adapters import wrap_model
        from robustera.core.runner import run_stress

        p = _prepare(config, trust_model, allow_import)
        cfg = p["cfg"]
        if budget is not None:
            cfg.budget = cfg.budget.model_copy(update={"max_evaluations": budget})
        if seed is not None:
            cfg.seed = seed
        spec = cfg.run_spec()
        out_dir = out or (p["base"] / cfg.output)
        model = wrap_model(next(iter(p["models"].values())), task=cfg.task)

        bar = None
        if not quiet and not verbose and sys.stderr.isatty():
            bar = Progress(
                spec.budget.max_evaluations,
                spec.budget.confirmation_evaluations if p["confirm"] is not None else 0,
            )

        def prog(r: Any) -> None:
            if quiet:
                return
            if bar is not None:
                bar.update(r)
                return
            m = "n/a" if r.margin is None else f"{r.margin:+.4f}"
            typer.echo(
                f"[{r.index:4d}] {r.phase:<16} {r.status:<9} g={m}  {r.description}", err=True
            )

        try:
            res = run_stress(
                model,
                spec,
                p["search"],
                p["confirm"],
                checkpoint=out_dir / "checkpoint.jsonl",
                resume=resume,
                progress=prog,
            )
        finally:
            if bar is not None:
                bar.close()
        from robustera.cli.config import bundle_config
        from robustera.reporting import save_bundle

        save_bundle(res, out_dir, cfg.reports)
        # effective config (overrides applied), paths relative to the bundle: replayable
        (out_dir / "config.yaml").write_text(
            bundle_config(cfg, p["base"], out_dir), encoding="utf-8"
        )
        (out_dir / "checkpoint.jsonl").unlink(missing_ok=True)
        s = res.summary()
        if out_fmt == "text":
            typer.echo(render_run(json.loads(res.to_json()), str(out_dir)))
        else:
            typer.echo(
                json.dumps(
                    {
                        "decision": s["decision"],
                        "reasons": s["reasons"],
                        "observed_failures": s["observed_failures"],
                        "confirmed_failures": s["confirmed_failures"],
                        "output": str(out_dir),
                    },
                    indent=2,
                )
            )
        return res.exit_code

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="Results")
def replay(
    bundle: Path = typer.Argument(..., exists=True, help="Run directory or report.json."),
    config: Path | None = typer.Option(None, help="Config (defaults to the bundle's copy)."),
    trust_model: bool = typer.Option(False, help="Allow hash-pinned pickle models."),
    allow_import: bool = typer.Option(False, help="Allow importing model factories."),
    tolerance: float = typer.Option(1e-9, help="Allowed absolute metric difference."),
    fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP),
) -> None:
    """Re-run every recorded evaluation and verify hashes and metrics."""
    from robustera.cli.render import render_replay, resolve_format

    out_fmt = resolve_format(fmt)

    def go() -> int:
        from robustera.adapters import wrap_model
        from robustera.core.replay import replay as _replay

        cfg_path = config or ((bundle if bundle.is_dir() else bundle.parent) / "config.yaml")
        if not cfg_path.exists():
            _err(f"config not found: {cfg_path} (pass --config)")
            return EXIT_INVALID
        p = _prepare(cfg_path, trust_model, allow_import)
        model = wrap_model(next(iter(p["models"].values())), task=p["cfg"].task)
        rep = _replay(bundle, model, p["search"], p["confirm"], tolerance=tolerance)
        if out_fmt == "text":
            typer.echo(render_replay(rep.to_dict()))
        else:
            typer.echo(json.dumps(rep.to_dict(), indent=2, default=str)[:20000])
        return EXIT_PASS if rep.ok else EXIT_FAIL

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="Start here")
def validate(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML run config."),
    trust_model: bool = typer.Option(False, help="Allow hash-pinned pickle models."),
    allow_import: bool = typer.Option(False, help="Allow importing model factories."),
    fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP),
) -> None:
    """Validate a config, its data and its scenario space without running."""
    from robustera.cli.render import resolve_format

    out_fmt = resolve_format(fmt)

    def go() -> int:
        return _validate(config, trust_model, allow_import, out_fmt)

    raise typer.Exit(_guard(go))


def _validate(config: Path, trust_model: bool, allow_import: bool, out_fmt: str) -> int:
    from robustera.core.runner import (
        build_space,
        check_confirmation_feasible,
        infer_schema,
        validate_envelope,
    )

    p = _prepare(config, trust_model, allow_import)
    spec = p["cfg"].run_spec()
    space = build_space(spec)
    schema = infer_schema(spec, p["search"])
    space.validate_on(p["search"], schema)
    if p["confirm"] is not None:
        space.validate_on(p["confirm"], schema)
    validate_envelope(space, spec.envelope)
    if p["confirm"] is not None:
        check_confirmation_feasible(spec)
    confirm_rows = None if p["confirm"] is None else p["confirm"].n_rows
    if out_fmt == "text":
        from robustera.cli.render import render_validate

        cfg = p["cfg"]
        mc = cfg.model or next(iter((cfg.models or {}).values()))
        ranges = {}
        for d in space.dimensions:
            ranges[d.name] = (
                f"in {list(d.choices or [])}"
                if d.kind == "categorical"
                else f"[{d.low:g}, {d.high:g}]"
            )
        typer.echo(
            render_validate(
                {
                    "config": str(config),
                    "task": cfg.task,
                    "model": mc.estimator or ("pickle file" if mc.pickle else mc.factory),
                    "search_rows": p["search"].n_rows,
                    "confirm_rows": confirm_rows,
                    "gates": [g.model_dump() for g in cfg.gates],
                    "ranges": ranges,
                    "envelope": spec.envelope,
                    "budget": cfg.budget.model_dump(),
                    "trust_model": trust_model,
                }
            )
        )
    else:
        typer.echo(
            json.dumps(
                {
                    "valid": True,
                    "dimensions": space.names,
                    "search_rows": p["search"].n_rows,
                    "confirm_rows": confirm_rows,
                },
                indent=2,
            )
        )
    return EXIT_PASS


@app.command(rich_help_panel="More")
def compare(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML run config."),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Write comparison.json/.csv here (default: the config's output folder, if set).",
    ),
    n_scenarios: int = typer.Option(16, help="Scenarios to compare the models on."),
    trust_model: bool = typer.Option(False, help="Allow hash-pinned pickle models."),
    allow_import: bool = typer.Option(False, help="Allow importing model factories."),
) -> None:
    """Compare two or more models (the config's `models`) on identical scenarios."""

    def go() -> int:
        from robustera.core.compare import compare_models

        p = _prepare(config, trust_model, allow_import)
        cfg = p["cfg"]
        if len(p["models"]) < 2:
            _err("compare needs a 'models' mapping with at least two entries")
            return EXIT_INVALID
        data = p["confirm"] or p["search"]
        X = data.X.to_model_input()
        res = compare_models(
            p["models"],
            X,
            data.y,
            metric=cfg.gates[0].metric,
            scenarios=cfg.scenarios,
            constraints=cfg.constraints,
            n_scenarios=n_scenarios,
            seed=cfg.seed,
            task=cfg.task,
            categorical=cfg.data.categorical,
            clusters=data.clusters,
        )
        doc = res.to_dict()
        target = out
        if target is None and "output" in cfg.model_fields_set:
            target = p["base"] / cfg.output  # resolved like `run`: next to the config
        if target is not None:
            target.mkdir(parents=True, exist_ok=True)
            (target / "comparison.json").write_text(
                json.dumps(doc, indent=2, default=str), encoding="utf-8"
            )
            (target / "comparison.csv").write_text(res.to_csv(), encoding="utf-8")
        typer.echo(json.dumps(doc["summary"], indent=2))
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="Results")
def show(
    bundle: Path = typer.Argument(..., exists=True, help="Run directory or its report.json."),
    fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP),
) -> None:
    """Print the summary of a finished run."""
    from robustera.cli.render import render_run, resolve_format

    out_fmt = resolve_format(fmt)

    def go() -> int:
        path = bundle / "report.json" if bundle.is_dir() else bundle
        if not path.exists():
            _err(f"no report.json in {bundle} (was the run saved with reports: [json]?)")
            return EXIT_INVALID
        doc = json.loads(path.read_text(encoding="utf-8"))
        if out_fmt == "text":
            typer.echo(render_run(doc, str(_bundle_dir(bundle))))
        else:
            typer.echo(json.dumps(doc.get("summary", {}), indent=2, default=str))
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command("open", rich_help_panel="Results")
def open_report(
    bundle: Path = typer.Argument(..., exists=True, help="Run directory or its report.html."),
) -> None:
    """Open a run's HTML report in the web browser."""
    import webbrowser

    def go() -> int:
        path = bundle / "report.html" if bundle.is_dir() else bundle
        if not path.exists() or path.suffix.lower() != ".html":
            _err(f"no report.html in {bundle} (add html to the config's reports)")
            return EXIT_INVALID
        uri = path.resolve().as_uri()
        if not webbrowser.open(uri):
            typer.echo(f"Could not start a browser. Open this file yourself: {path.resolve()}")
        else:
            typer.echo(f"Opened {path}")
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="More")
def operators(fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP)) -> None:
    """List registered scenario operators and their parameters."""
    from robustera.cli.render import resolve_format
    from robustera.scenarios import OPERATORS, make_operator

    out_fmt = resolve_format(fmt)

    def go() -> int:
        rows = []
        for name in OPERATORS:
            cls = OPERATORS.get(name)
            doc = (cls.__doc__ or "").strip().split("\n")[0]
            try:
                specs = make_operator(name).params()
                params = ", ".join(
                    f"{p.name}∈[{p.low},{p.high}]"
                    if p.kind != "categorical"
                    else f"{p.name}∈choices"
                    for p in specs
                )
            except RobusteraError:
                specs = None
                params = "(needs config)"
            rows.append((name, cls, doc, specs, params))
        if out_fmt == "json":
            typer.echo(
                json.dumps(
                    [
                        {
                            "name": name,
                            "modality": cls.modality,
                            "label_policy": cls.label_policy,
                            "parameters": (
                                None
                                if specs is None
                                else [
                                    {
                                        "name": p.name,
                                        "kind": p.kind,
                                        "low": p.low,
                                        "high": p.high,
                                        "choices": list(p.choices) if p.choices else None,
                                    }
                                    for p in specs
                                ]
                            ),
                            "description": doc,
                        }
                        for name, cls, doc, specs, _params in rows
                    ],
                    indent=2,
                )
            )
        else:
            for name, cls, doc, _specs, params in rows:
                typer.echo(f"{name:<18} [{cls.modality}/{cls.label_policy}] {params}\n    {doc}")
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="More")
def metrics(fmt: str = typer.Option("auto", "--format", "-f", help=FORMAT_HELP)) -> None:
    """List registered metrics and their metadata."""
    from robustera.cli.render import resolve_format
    from robustera.metrics.registry import METRICS

    out_fmt = resolve_format(fmt)

    def go() -> int:
        rows = [METRICS.get(name) for name in METRICS]
        if out_fmt == "json":
            typer.echo(
                json.dumps(
                    [
                        {
                            "name": m.name,
                            "task": m.task,
                            "direction": m.direction,
                            "description": m.description,
                        }
                        for m in rows
                    ],
                    indent=2,
                )
            )
        else:
            for m in rows:
                desc = f"\n    {m.description}" if m.description else ""
                typer.echo(f"{m.name:<22} [{m.task}/{m.direction}]{desc}")
        return EXIT_PASS

    raise typer.Exit(_guard(go))


@app.command(rich_help_panel="More")
def schema() -> None:
    """Print the JSON Schema of report.json."""
    from robustera.reporting.schema import json_schema

    typer.echo(json.dumps(json_schema(), indent=2))


@app.command(rich_help_panel="More")
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


_COMPLETION_SHELLS = ("bash", "zsh", "fish", "powershell")


@app.command(rich_help_panel="More")
def completion(
    shell: str = typer.Argument(..., help="Shell name: bash, zsh, fish or powershell."),
) -> None:
    """Print the shell completion script for bash, zsh, fish or powershell."""
    from typer.completion import get_completion_script

    shell_name = shell.strip().lower()
    if shell_name not in _COMPLETION_SHELLS:
        _err(f"unsupported shell {shell!r}; choose from: {', '.join(_COMPLETION_SHELLS)}")
        raise typer.Exit(EXIT_INVALID)
    script = get_completion_script(
        prog_name="robustera",
        complete_var="_ROBUSTERA_COMPLETE",
        shell=shell_name,
    )
    typer.echo(script)


def main() -> None:  # entry point
    try:
        # Fixed prog_name so ``python -m robustera`` (see robustera.__main__) reports
        # itself as ``robustera``, not ``__main__.py``.
        app(prog_name="robustera")
    except SystemExit as e:  # typer raises SystemExit with our code
        sys.exit(e.code)


if __name__ == "__main__":  # pragma: no cover
    main()
