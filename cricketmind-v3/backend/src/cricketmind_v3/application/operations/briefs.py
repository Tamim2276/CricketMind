"""Proactive briefs (Day 132): after each refresh, the user's saved questions (the
watchlist) run on the new snapshot, through the same agents and the same gate, and the
checked brief is saved, naming its snapshot and the time.

A brief is checked like any answer, and once more as a whole: an answer that shows a
number no receipt accounts for is held out of the brief, and so is one whose receipts
name another snapshot. A brief is a job keyed by its snapshot: one question a step, each
answer saved as it is made, so a stop costs one question and a finished brief is never
made twice.
"""

from collections.abc import Callable
from dataclasses import dataclass

from cricketmind_v3.application.newsroom.parts import parts_of
from cricketmind_v3.application.operations.jobs import Step
from cricketmind_v3.domain.answer import newsroom_answer, newsroom_sections
from cricketmind_v3.domain.unchecked import unchecked_numbers

SHOWN = "shown"
HELD = "held"
JOB = "briefs"


@dataclass(frozen=True, kw_only=True)
class BriefItem:
    question: str
    status: str  # shown, or held out of the brief
    text: str  # the answer, as the user would read it
    receipts: tuple[dict, ...]  # each number's receipt, as data
    why: str = ""  # why it was held


def brief_item(question: str, state: dict, fingerprint: str) -> BriefItem:
    """One saved question's answer, checked again for the brief."""
    parts = parts_of(state)
    sections = newsroom_sections(parts)
    receipts = []
    other = []
    for receipt in sections.receipts:
        receipts.append(
            {
                "engine": receipt.engine,
                "version": receipt.version,
                "data": receipt.data,
                "query": receipt.query,
                "value": receipt.value,
                "n": receipt.n,
                "interval": receipt.interval,
            }
        )
        if receipt.data != fingerprint:
            other.append(receipt.data[:12])
    status = SHOWN
    why = ""
    unchecked = unchecked_numbers(sections)
    if unchecked:
        status = HELD
        why = "numbers with no receipt: " + ", ".join(unchecked)
    elif other:
        status = HELD
        why = "receipts from another snapshot: " + ", ".join(other)
    return BriefItem(
        question=question,
        status=status,
        text=newsroom_answer(parts),
        receipts=tuple(receipts),
        why=why,
    )


def brief_steps(
    questions: list[str],
    ask: Callable[[str], dict],
    fingerprint: str,
    save_item: Callable[[int, BriefItem], None],
    finish: Callable[[], None],
) -> list[Step]:
    """One step for each saved question, and one to finish the brief."""
    steps = []
    for number, question in enumerate(questions, start=1):
        steps.append(
            Step(
                name=f"question {number}",
                run=_one(number, question, ask, fingerprint, save_item),
            )
        )

    def done() -> str:
        finish()
        return f"{len(questions)} questions"

    steps.append(Step(name="finish", run=done))
    return steps


def _one(number, question, ask, fingerprint, save_item) -> Callable[[], str]:
    def run() -> str:
        item = brief_item(question, ask(question), fingerprint)
        save_item(number, item)  # saved under its number: saving twice changes nothing
        return item.status

    return run
