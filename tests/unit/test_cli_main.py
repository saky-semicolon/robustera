"""``python -m robustera`` works like the ``robustera`` console script."""

import os
import re
import subprocess
import sys
from pathlib import Path

import robustera
from robustera._version import __version__

# Variables that make Typer force a coloured terminal even when output is piped.
_FORCE_COLOUR = ("GITHUB_ACTIONS", "FORCE_COLOR", "PY_COLORS")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    src = str(Path(robustera.__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k not in _FORCE_COLOUR}
    env["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")
    env["NO_COLOR"] = "1"  # Typer's Rich help is coloured on CI (GITHUB_ACTIONS) otherwise
    return subprocess.run(
        [sys.executable, "-m", "robustera", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
        check=False,
    )


def test_module_version():
    result = _run_module("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == __version__


def test_module_help_uses_robustera_prog_name():
    result = _run_module("--help")
    assert result.returncode == 0
    out = _ANSI.sub("", result.stdout)
    assert "Usage: robustera" in out
    assert "__main__" not in out
