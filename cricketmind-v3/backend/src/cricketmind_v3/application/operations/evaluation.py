"""The evaluation (Days 128-129): what every change is measured on, before it is used.

Three numbers, the ones a release may never make worse:
    lies caught          of the eight kinds the harness plants (F1-F8), by the full gate
    correct stopped      correct findings the gate wrongly stopped (the harness's controls)
    unchecked shown      numbers in an answer that no receipt accounts for (practice set)
and the practice questions that crashed. The build (CI) runs it with the demo model, so
it tests the code and its checks; a prompt or a model is measured with the real model.
"""

from collections.abc import Callable
from dataclasses import dataclass

from cricketmind_v3.application.assurance.harness import (
    classes_caught,
    controls_passed,
    run,
)
from cricketmind_v3.application.newsroom.build import build_newsroom
from cricketmind_v3.application.newsroom.parts import parts_of
from cricketmind_v3.domain.answer import newsroom_sections
from cricketmind_v3.domain.unchecked import unchecked_numbers

GATE = "v4 design"  # the full gate: C1-C7
LIE_CLASSES = 8  # F1-F8


@dataclass(frozen=True, kw_only=True)
class Scores:
    lies_caught: tuple[str, ...]  # ("F1", ..., "F8")
    correct_stopped: int  # controls the gate wrongly stopped
    controls: int
    unchecked: tuple[str, ...]  # "question: number" for each unchecked number shown
    questions: int  # practice questions run
    crashed: tuple[str, ...]  # "question: error" for each run that crashed
    answered: int = 0  # questions whose answer shows a checked number (not a rule)


def harness_scores() -> tuple[tuple[str, ...], int, int]:
    """The 8-lie harness on the full gate: (classes caught, controls stopped, controls)."""
    results = run()
    caught = tuple(classes_caught(results, GATE))
    controls = 0
    for result in results:
        if result.case.expected == ():
            controls += 1
    stopped = controls - controls_passed(results, GATE)
    return caught, stopped, controls


def practice_scores(
    questions: list[str], make_context: Callable[[], object]
) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """Every practice question through the whole newsroom: (unchecked, crashed,
    answered)."""
    context = make_context()
    graph = build_newsroom(voices=context.voices or None)
    unchecked = []
    crashed = []
    answered = 0
    for question in questions:
        try:
            state = graph.invoke(
                {"question": question, "clip": None},
                context=make_context(),
            )
            sections = newsroom_sections(parts_of(state))
        except Exception as problem:  # noqa: BLE001 - a crash is a finding to count
            crashed.append(f"{question}: {type(problem).__name__}: {problem}")
            continue
        for number in unchecked_numbers(sections):
            unchecked.append(f"{question}: {number}")
        if sections.receipts:
            answered += 1
    return tuple(unchecked), tuple(crashed), answered


def evaluate(questions: list[str], make_context: Callable[[], object]) -> Scores:
    caught, stopped, controls = harness_scores()
    unchecked, crashed, answered = practice_scores(questions, make_context)
    return Scores(
        lies_caught=caught,
        correct_stopped=stopped,
        controls=controls,
        unchecked=unchecked,
        questions=len(questions),
        crashed=crashed,
        answered=answered,
    )


def build_problems(scores: Scores) -> list[str]:
    """What fails the build (Day 128): every kind of lie caught, no correct finding
    stopped, no unchecked number shown, no crash."""
    problems = []
    if len(scores.lies_caught) < LIE_CLASSES:
        missed = []
        for number in range(1, LIE_CLASSES + 1):
            if f"F{number}" not in scores.lies_caught:
                missed.append(f"F{number}")
        problems.append("lies not caught: " + ", ".join(missed))
    if scores.correct_stopped > 0:
        problems.append(f"correct findings stopped: {scores.correct_stopped}")
    for item in scores.unchecked:
        problems.append(f"unchecked number shown: {item}")
    for item in scores.crashed:
        problems.append(f"crashed: {item}")
    return problems


def summary(scores: Scores) -> str:
    return (
        f"lies caught {len(scores.lies_caught)} of {LIE_CLASSES}; "
        f"correct findings stopped {scores.correct_stopped} of {scores.controls}; "
        f"unchecked numbers shown {len(scores.unchecked)}; "
        f"practice questions {scores.questions}, answered {scores.answered}, "
        f"crashed {len(scores.crashed)}"
    )
