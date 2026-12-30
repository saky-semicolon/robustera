"""``python -m robustera`` works like the ``robustera`` console script."""

import os
import subprocess
import sys
from pathlib import Path

import robustera
from robustera._version import __version__


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    src = str(Path(robustera.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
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
    assert "Usage: robustera" in result.stdout
    assert "__main__" not in result.stdout
