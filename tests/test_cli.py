import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "diabetes_ai", *args], cwd=ROOT, text=True, capture_output=True)


def test_cli_help_and_validation():
    help_result = run_cli("--help")
    assert help_result.returncode == 0
    for name in ("audit", "split", "select-features", "train", "tune-policy", "evaluate", "predict"):
        assert name in help_result.stdout
    assert run_cli("validate-config").returncode == 0


@pytest.mark.parametrize("command,extra", [
    ("evaluate", ["--frozen", "nonexistent.json"]),
    ("predict", ["--answers", "nonexistent.json"]),
])
def test_missing_artifacts_fail_clearly(command, extra):
    result = run_cli(command, *extra)
    assert result.returncode == 2
    assert "Error:" in result.stderr


def test_required_cli_arguments():
    assert run_cli("evaluate").returncode == 2
    assert run_cli("predict").returncode == 2
