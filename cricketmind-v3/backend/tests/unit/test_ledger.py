"""Day 81: the three ledgers. A fact enters only from a tool, and always with its receipt."""

import pytest

from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.ledger import (
    LedgerError,
    LedgerFact,
    ProgressLedger,
    SubTask,
    TaskLedger,
    fact_id,
    file_fact,
    find_fact,
    join_facts,
    ready_tasks,
)
from cricketmind_v3.domain.receipts import Receipt, query_text
from cricketmind_v3.domain.subject import CricketSubject

KOHLI = CricketSubject(player="V Kohli", match_format="T20")
ROHIT = CricketSubject(player="RG Sharma", match_format="T20")


def counted(metric: str, subject: CricketSubject, value: float) -> Fact:
    # a number as the engines give it: with its receipt (made-up numbers)
    receipt = Receipt(
        data="a1b2c3",
        engine="N8.M1",
        version="1",
        query=query_text(metric, subject, None),
        value=value,
        n=900,
        interval=None,
    )
    return Fact(value=value, n=900, receipt=receipt)


def test_a_tool_files_a_fact_with_its_receipt():
    entry = file_fact(
        "count", "strike_rate", KOHLI, counted("strike_rate", KOHLI, 135.1), "batting"
    )
    assert entry.id == fact_id("count", "strike_rate", KOHLI)
    assert entry.id.startswith("f") and len(entry.id) == 11
    assert entry.fact.receipt is not None


def test_a_fact_without_a_receipt_is_refused():
    with pytest.raises(LedgerError, match="only with its receipt"):
        file_fact("count", "strike_rate", KOHLI, Fact(value=135.1, n=900), "batting")


def test_a_receipt_for_another_question_is_refused():
    # Rohit's receipt cannot carry a number filed as Kohli's
    borrowed = counted("strike_rate", ROHIT, 135.1)
    with pytest.raises(LedgerError, match="another question"):
        file_fact("count", "strike_rate", KOHLI, borrowed, "batting")


def test_a_receipt_with_another_number_is_refused():
    fact = counted("strike_rate", KOHLI, 135.1)
    changed = Fact(value=150.0, n=900, receipt=fact.receipt)
    with pytest.raises(LedgerError, match="another number"):
        file_fact("count", "strike_rate", KOHLI, changed, "batting")


def test_a_forged_id_is_refused():
    fact = counted("strike_rate", KOHLI, 135.1)
    with pytest.raises(LedgerError, match="does not match"):
        LedgerFact(
            id="f0000000000",
            tool="count",
            metric="strike_rate",
            subject=KOHLI,
            fact=fact,
            by="batting",
        )


def test_an_agent_cannot_write_a_fact():
    # whatever a node returns that is not a tool's fact is refused by the reducer
    with pytest.raises(LedgerError, match="only a tool's fact"):
        join_facts([], [{"metric": "strike_rate", "value": 150.0}])


def test_the_same_question_is_filed_once_whoever_asked():
    first = file_fact(
        "count", "strike_rate", KOHLI, counted("strike_rate", KOHLI, 135.1), "batting"
    )
    again = file_fact(
        "count", "strike_rate", KOHLI, counted("strike_rate", KOHLI, 135.1), "bowling"
    )
    other = file_fact(
        "count", "strike_rate", ROHIT, counted("strike_rate", ROHIT, 140.2), "batting"
    )
    joined = join_facts([first], [again, other])
    assert joined == [first, other]
    assert find_fact(joined, other.id) is other
    assert find_fact(joined, "f0000000000") is None


def test_ready_tasks_wait_for_what_they_need():
    plan = (
        SubTask(id="t1", specialist="batting", goal="his record against spin"),
        SubTask(id="t2", specialist="venue", goal="how the ground plays"),
        SubTask(id="t3", specialist="forecaster", goal="the chance", after=("t1",)),
    )
    assert [task.id for task in ready_tasks(plan, ())] == ["t1", "t2"]
    assert [task.id for task in ready_tasks(plan, ("t1",))] == ["t2", "t3"]
    assert ready_tasks(plan, ("t1", "t2", "t3")) == []


def test_the_ledgers_start_empty_and_name_who_planned():
    task = TaskLedger(
        question="q", known=("V Kohli, T20",), plan=(), plans_made=1, by="rules"
    )
    assert task.by == "rules"
    progress = ProgressLedger()
    assert (progress.round, progress.done, progress.stalls, progress.replans) == (
        0,
        (),
        0,
        0,
    )
