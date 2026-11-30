"""Day 128: the build script and its GitHub workflow. A planted regression fails the build."""

from pathlib import Path

import pytest

from cricketmind_v3.application.assurance import faith_check as faith_check_module
from cricketmind_v3.application.assurance import harness
from cricketmind_v3.pipeline.real_runs import practice_questions
from scripts import ci
from tests.unit.test_evaluation import without_c5

WORKFLOW = Path(__file__).resolve().parents[3] / "ci" / "cricketmind-v3.yml"


def no_subprocess(name, command):
    return True  # lint and the tests are not run inside the tests


def test_the_build_passes_on_this_code(monkeypatch, capsys):
    monkeypatch.setattr(ci, "run_step", no_subprocess)
    assert ci.main([]) == 0
    assert "BUILD PASSED" in capsys.readouterr().out


def test_a_planted_regression_fails_the_build(monkeypatch, capsys):
    monkeypatch.setattr(ci, "run_step", no_subprocess)
    monkeypatch.setattr(harness, "GATES", (("v4 design", without_c5()),))
    monkeypatch.setattr(faith_check_module, "ALL_CHECKS", without_c5())
    assert ci.main([]) == 1
    out = capsys.readouterr().out
    assert "lies not caught: F3" in out and "BUILD FAILED: evaluation" in out


def test_a_failed_step_fails_the_build(monkeypatch, capsys):
    def lint_fails(name, command):
        return name != "lint"

    monkeypatch.setattr(ci, "run_step", lint_fails)
    assert ci.main(["--quick"]) == 1
    assert "BUILD FAILED: lint" in capsys.readouterr().out


def test_the_practice_set_is_there():
    assert len(practice_questions()) == 15


LIVE_WORKFLOW = (
    Path(__file__).resolve().parents[4] / ".github" / "workflows" / "cricketmind-v3.yml"
)


@pytest.mark.skipif(not LIVE_WORKFLOW.exists(), reason="not copied to the root here")
def test_the_copy_github_reads_is_the_same_as_its_source():
    """GitHub reads the root's copy; the project changes ci/'s. They must not drift."""
    source = WORKFLOW.read_text(encoding="utf-8")
    assert LIVE_WORKFLOW.read_text(encoding="utf-8") == source, (
        "copy ci/cricketmind-v3.yml to .github/workflows/ again"
    )


def test_the_workflow_runs_the_build_on_the_locked_versions():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "working-directory: cricketmind-v3/backend" in text
    assert "uv sync --locked" in text
    assert "uv run python scripts/ci.py" in text
    assert '"cricketmind-v3/**"' in text
