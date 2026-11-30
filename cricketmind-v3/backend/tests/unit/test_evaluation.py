"""Day 128: the build's evaluation, and planted regressions that must fail it. The demo
world (made-up numbers) and the practice questions, never the locked exam."""

from pathlib import Path

from cricketmind_v3.application.assurance import faith_check as faith_check_module
from cricketmind_v3.application.assurance import harness
from cricketmind_v3.application.newsroom import nodes
from cricketmind_v3.application.operations.evaluation import (
    LIE_CLASSES,
    build_problems,
    evaluate,
    summary,
)
from cricketmind_v3.domain.faith.c5_numbers import check_c5
from cricketmind_v3.domain.faith.checks import ALL_CHECKS
from cricketmind_v3.infrastructure.demo import DemoModel, demo_context
from cricketmind_v3.pipeline.real_runs import read_questions

PRACTICE = Path(__file__).resolve().parents[3] / "thesis" / "practice"


def practice() -> list[str]:
    return read_questions(PRACTICE / "day67_questions.txt") + read_questions(
        PRACTICE / "day78_questions.txt"
    )


class TypingModel(DemoModel):
    """The demo model, but it types a number of its own into every finding."""

    def answer(self, system, prompt, shape):
        if shape.__name__ == "FindingForm" and "{c1}" in prompt:
            return shape.model_validate({"template": "The record shows {c1}, not 99."})
        return super().answer(system, prompt, shape)


def typing_context():
    return demo_context(TypingModel())


def without_c5() -> tuple:
    kept = []
    for check in ALL_CHECKS:
        if check is not check_c5:
            kept.append(check)
    return tuple(kept)


def test_the_build_passes_on_this_code():
    scores = evaluate(practice(), demo_context)
    assert build_problems(scores) == [], summary(scores)
    assert len(scores.lies_caught) == LIE_CLASSES and scores.questions == 15


def test_a_model_typing_a_number_is_stopped_by_the_gate():
    scores = evaluate(practice(), typing_context)
    assert scores.unchecked == ()  # C5 withholds the finding: 99 is never shown


def test_planted_regression_a_check_switched_off_fails_the_build(monkeypatch):
    """C5 switched off: the harness's F3 gets through, and a typed 99 is shown."""
    monkeypatch.setattr(harness, "GATES", (("v4 design", without_c5()),))
    monkeypatch.setattr(faith_check_module, "ALL_CHECKS", without_c5())
    scores = evaluate(practice(), typing_context)
    problems = build_problems(scores)
    assert problems[0] == "lies not caught: F3"
    shown = []
    for problem in problems:
        if problem.startswith("unchecked number shown"):
            shown.append(problem)
    assert shown and shown[0].endswith(": 99")


def test_planted_regression_a_crash_fails_the_build(monkeypatch):
    def broken(state, runtime):
        raise RuntimeError("a bug in the reviewer")

    monkeypatch.setattr(nodes, "reviewer", broken)
    problems = build_problems(evaluate(practice()[:2], demo_context))
    assert problems and problems[0].startswith("crashed: ")


def test_planted_regression_a_correct_finding_stopped_fails_the_build(monkeypatch):
    def too_strict(finding, context):
        return [harness.Failure(agent=finding.agent, claim="", check="C9", reason="no")]

    monkeypatch.setattr(harness, "GATES", (("v4 design", (*ALL_CHECKS, too_strict)),))
    problems = build_problems(evaluate([], demo_context))
    assert problems == ["correct findings stopped: 2"]
