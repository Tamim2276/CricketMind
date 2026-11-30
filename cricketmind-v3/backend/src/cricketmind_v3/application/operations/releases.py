"""The evaluation gate (Day 129): a change to a prompt or a model is a release, and a
release must pass the gate before it is used.

A release is named by what it is made of: the SHA-256 of every prompt file, and the
model's name, so the same files and model are always the same release. The gate measures
it (Day 128's evaluation) and compares it with the last release that passed:
    it may not miss a kind of lie the last one caught
    it may not stop more correct findings
    it may show no unchecked number, and crash on no question
A release that breaks a rule is refused, and the last passing release can be restored.
"""

import hashlib
from dataclasses import dataclass

from cricketmind_v3.application.operations.evaluation import Scores

PASSED = "passed"
REFUSED = "refused"


@dataclass(frozen=True, kw_only=True)
class Release:
    id: str  # 12 characters of the SHA-256 of its prompt files and model
    prompts: dict[str, str]  # each prompt file -> its SHA-256
    model: str  # the model the answers use
    scored_with: str  # "demo" (the code's checks only) or the real model's name
    lies_caught: tuple[str, ...]
    correct_stopped: int
    unchecked: int  # numbers shown with no receipt behind them
    crashed: int
    questions: int
    answered: int  # practice questions answered with a checked number (not a rule)
    status: str  # passed or refused
    why: tuple[str, ...] = ()  # the rules it broke
    made: str = ""  # when it was judged (ISO 8601, UTC)


def release_id(prompts: dict[str, str], model: str) -> str:
    digest = hashlib.sha256()
    for path in sorted(prompts):
        digest.update(f"{path}\t{prompts[path]}\n".encode())
    digest.update(f"model\t{model}\n".encode())
    return digest.hexdigest()[:12]


def judge(scores: Scores, last: Release | None) -> list[str]:
    """The rules this release breaks; an empty list: it passes."""
    problems = []
    if last is not None:
        missed = []
        for lie in last.lies_caught:
            if lie not in scores.lies_caught:
                missed.append(lie)
        if missed:
            problems.append(
                f"catches fewer lies than release {last.id}: misses {', '.join(missed)}"
            )
        if scores.correct_stopped > last.correct_stopped:
            problems.append(
                f"stops more correct findings than release {last.id}: "
                f"{scores.correct_stopped} > {last.correct_stopped}"
            )
    if scores.unchecked:
        problems.append(
            f"shows {len(scores.unchecked)} unchecked numbers (first: {scores.unchecked[0]})"
        )
    if scores.crashed:
        problems.append(
            f"crashed on {len(scores.crashed)} questions (first: {scores.crashed[0]})"
        )
    return problems


def judged(
    prompts: dict[str, str],
    model: str,
    scores: Scores,
    scored_with: str,
    last: Release | None,
    made: str = "",
) -> Release:
    """The release, with the gate's verdict on it."""
    problems = judge(scores, last)
    status = PASSED
    if problems:
        status = REFUSED
    return Release(
        id=release_id(prompts, model),
        prompts=dict(prompts),
        model=model,
        scored_with=scored_with,
        lies_caught=scores.lies_caught,
        correct_stopped=scores.correct_stopped,
        unchecked=len(scores.unchecked),
        crashed=len(scores.crashed),
        questions=scores.questions,
        answered=scores.answered,
        status=status,
        why=tuple(problems),
        made=made,
    )
