"""The three ledgers of Architecture v5 (Day 81).

The task ledger is what the Orchestrator knows and plans; the progress ledger is how the
work is going; the fact ledger holds every number a tool found, a blackboard every
specialist can read. A fact enters the fact ledger only from a tool, and always with its
receipt (I1, I8): nothing an agent writes can become a fact.
"""

import hashlib
from dataclasses import dataclass

from cricketmind_v3.domain.claims import Claim, ClaimError
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.receipts import query_text
from cricketmind_v3.domain.registry import lookup
from cricketmind_v3.domain.subject import Subject


class LedgerError(ValueError):
    """Something tried to enter a ledger without what it needs."""


def fact_id(tool: str, metric: str, subject: Subject, clip: str | None = None) -> str:
    """The same question to the same tool always gets the same id, whoever asked it: so
    two specialists never count the same balls twice."""
    asked = tool + " " + query_text(metric, subject, clip)
    return "f" + hashlib.sha256(asked.encode("utf-8")).hexdigest()[:10]


@dataclass(frozen=True, kw_only=True)
class LedgerFact:
    """One number a tool found, filed by what it is about."""

    id: str  # "f3a91c0d2e7"
    tool: str  # "count"
    metric: str  # "strike_rate"
    subject: Subject
    fact: Fact
    by: str  # the specialist whose call made it: "batting"
    clip: str | None = None  # the clip behind a measured fact

    def __post_init__(self):
        if self.fact.receipt is None:
            raise LedgerError(
                f"{self.metric}: a fact enters the ledger only with its receipt"
            )
        if self.id != fact_id(self.tool, self.metric, self.subject, self.clip):
            raise LedgerError(
                f"{self.id}: the id does not match what the fact is about"
            )
        receipt = self.fact.receipt
        if receipt.query != query_text(self.metric, self.subject, self.clip):
            raise LedgerError(f"{self.id}: the receipt is for another question")
        if receipt.value != self.fact.value:
            raise LedgerError(f"{self.id}: the receipt says another number")


def file_fact(
    tool: str,
    metric: str,
    subject: Subject,
    fact: Fact,
    by: str,
    clip: str | None = None,
) -> LedgerFact:
    """What a tool hands the ledger: the only way a fact is made."""
    return LedgerFact(
        id=fact_id(tool, metric, subject, clip),
        tool=tool,
        metric=metric,
        subject=subject,
        fact=fact,
        by=by,
        clip=clip,
    )


def claim_from_entry(claim_id: str, entry: LedgerFact) -> Claim | None:
    """A claim made from a ledger fact, pointing to it. The model never fills these."""
    row = lookup(entry.metric)
    if row is None:
        return None
    try:
        return Claim(
            id=claim_id,
            kind=row.provenance,
            metric=entry.metric,
            subject=entry.subject,
            value=entry.fact.value,
            n=entry.fact.n,
            interval=entry.fact.interval,
            clip_id=entry.clip,
            source=row.source,
            fact_id=entry.id,
        )
    except ClaimError:
        return None  # a count with no sample, or a chance with no range, cannot be said


def join_facts(old: list[LedgerFact], new: list[LedgerFact]) -> list[LedgerFact]:
    """The fact ledger's reducer: facts found side by side are joined, each only once.
    Anything that is not a tool's fact is refused, so an agent cannot write here."""
    joined = list(old)
    have = set()
    for entry in joined:
        have.add(entry.id)
    for entry in new:
        if not isinstance(entry, LedgerFact):
            raise LedgerError(f"only a tool's fact can enter the ledger, not {entry!r}")
        if entry.id not in have:
            joined.append(entry)
            have.add(entry.id)
    return joined


def find_fact(ledger: list[LedgerFact], wanted: str) -> LedgerFact | None:
    for entry in ledger:
        if entry.id == wanted:
            return entry
    return None


# the task ledger


@dataclass(frozen=True, kw_only=True)
class SubTask:
    """One piece of the plan: a specialist, what to find out, and what it waits for."""

    id: str  # "t1"
    specialist: str  # "batting"
    goal: str  # "his record against spin, and the average batter's"
    after: tuple[str, ...] = ()  # sub-tasks that must finish first


@dataclass(frozen=True, kw_only=True)
class TaskLedger:
    """What is asked, what is known, and the plan (Magentic-One's outer loop)."""

    question: str
    known: tuple[str, ...]  # what the reading found, in words
    plan: tuple[SubTask, ...]
    plans_made: int  # 1 for the first plan; a replan adds one
    by: str  # "model", or "rules" when the plan was made by the fallback
    reason: str = ""  # why this plan: the model's sentence, or the fallback's


# the progress ledger


@dataclass(frozen=True, kw_only=True)
class ProgressLedger:
    """How the work is going (Magentic-One's inner loop)."""

    round: int = 0  # rounds of dispatch so far
    done: tuple[
        str, ...
    ] = ()  # sub-tasks finished: a finding verified, withheld or empty
    stalls: int = 0  # rounds in a row with no new verified finding
    replans: int = 0  # new plans after the first
    notes: tuple[str, ...] = ()  # what happened, for the answer and the trace
    started: tuple[str, ...] = ()  # sub-tasks sent out at least once
    facts_seen: int = (
        0  # the ledger's size when the round began: new facts are progress
    )
    verified_seen: int = 0  # verified findings when the round began


def ready_tasks(plan: tuple[SubTask, ...], done: tuple[str, ...]) -> list[SubTask]:
    """The sub-tasks that can start now: not done, and all they wait for is done."""
    ready = []
    for task in plan:
        if task.id in done:
            continue
        waiting = False
        for before in task.after:
            if before not in done:
                waiting = True
        if not waiting:
            ready.append(task)
    return ready
