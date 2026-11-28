"""The newsroom's notebook (Day 87): each key is a page, and a node returns only the
pages it changed. Pages written by specialists side by side have reducers that join."""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from cricketmind_v3.application.control.reviewer import Review
from cricketmind_v3.application.control.specialist import Turn
from cricketmind_v3.domain.audiences import Audience
from cricketmind_v3.domain.faith.gate import Failure, Withheld
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.ledger import (
    LedgerFact,
    ProgressLedger,
    SubTask,
    TaskLedger,
    join_facts,
)
from cricketmind_v3.domain.reading import Reading
from cricketmind_v3.domain.report import Report


@dataclass(frozen=True, kw_only=True)
class Job:
    """One sub-task sent to its specialist this round, with why its last try failed."""

    task: SubTask
    failures: tuple[Failure, ...] = ()


def add_counts(old: dict[str, int], new: dict[str, int]) -> dict[str, int]:
    """Tries per specialist: specialists run side by side, so their counts are added."""
    joined = dict(old)
    for who, count in new.items():
        joined[who] = joined.get(who, 0) + count
    return joined


def merge(old: dict, new: dict) -> dict:
    joined = dict(old)
    joined.update(new)
    return joined


class NewsroomState(TypedDict, total=False):
    question: str  # what the user typed, and any replies to questions asked back
    clip: str | None
    visited: Annotated[list[str], operator.add]
    reading: Reading
    asked: tuple[str, ...]  # each question asked back, with its reply (Day 88)
    reread: bool  # a reply came: read the question again
    task: TaskLedger  # what is known, and the plan (Day 86)
    progress: ProgressLedger  # how the work is going (Day 87)
    ledger: Annotated[list[LedgerFact], join_facts]  # every tool's fact (Day 81)
    turns: Annotated[list[Turn], operator.add]  # every specialist turn, for the trace
    findings: Annotated[list[Finding], operator.add]  # every try; the last one counts
    tries: Annotated[dict[str, int], add_counts]
    receipts: Annotated[dict, merge]  # (agent, claim) -> the gate's own receipt
    failures: tuple[Failure, ...]  # the last check's failures: who goes back, and why
    verified: tuple[Finding, ...]
    withheld: tuple[Withheld, ...]
    found_nothing: tuple[str, ...]  # specialists whose tools found no fact
    queue: tuple[Job, ...]  # this round's work
    next: str  # where the run goes after scheduling or review
    notes: tuple[str, ...]  # why a new plan is wanted
    review: Review
    reviews: int  # replans the Reviewer asked for (at most one)
    model_calls: Annotated[int, operator.add]  # against the cap of 60 (Day 94)
    unfinished: tuple[str, ...]  # what a budget stopped
    audience: Audience
    report: Report
    answer: str
