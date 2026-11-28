"""Day 87: the Orchestrator's dispatch and progress, through the whole newsroom with
fakes. Sub-tasks run side by side; a sub-task waits for the one it needs; a stuck plan
is replanned, at most twice. Every number is made up (tests/world5.py)."""

from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.subject import CricketSubject
from tests.world import reading
from tests.world5 import (
    ABOVE,
    AHEAD,
    CHANCE,
    KOHLI,
    RATE,
    SPIN,
    call,
    done,
    engines,
    newsroom,
    newsroom_model,
    planned,
    task,
    words,
)

AGAINST = CricketSubject(player="V Kohli", bowler="JJ Bumrah", match_format="T20")


def test_one_specialist_answers_with_a_receipt():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        }
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert [f.agent for f in state["verified"]] == ["batting"]
    assert state["progress"].round == 1
    assert state["task"].by == "model"
    lines = state["answer"].splitlines()
    assert lines[0] == "I read this as: a question about what happened: V Kohli, T20."
    assert (
        lines[1]
        == "Batting Analyst: Kohli returns a strike rate of 135.1 [D, 9841 balls]."
    )
    assert lines[2] == "Receipts:"
    # the reader, the planner, three steps of the specialist, the reviewer
    assert state["model_calls"] == 6


def test_two_specialists_run_side_by_side():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ],
            "Bowling Analyst": [
                call("count", "wickets"),
                done(),
                words("Bumrah took {c1}."),
            ],
        },
        plans=[planned(task("t1", "batting"), task("t2", "bowling"))],
        reports=[words("Kohli returns {c1}, and Bumrah took {c2}.")],
        reads=[reading(bowler="Bumrah")],
    )
    source = engines(
        ("strike_rate", AGAINST, RATE),
        ("wickets", AGAINST, Fact(value=4.0, n=120)),
    )
    state = newsroom(llm, source, question="Kohli against Bumrah in T20s?")
    assert sorted(f.agent for f in state["verified"]) == ["batting", "bowling"]
    assert state["progress"].round == 1  # one round: they ran side by side
    assert state["report"].by == "model"
    assert len(state["ledger"]) == 2


def test_a_sub_task_waits_for_the_one_it_needs():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate", leave_out=["k"]),
                done(),
                words("Kohli returns {c1}."),
            ],
            "Forecaster": [
                call("simulate", "p_dismissal_within_k"),
                done(),
                words("Kohli is almost certainly not out soon: {c1}."),
            ],
        },
        plans=[
            planned(
                task("t1", "batting", "his record"),
                task("t2", "forecaster", "the chance, after his record", after=["t1"]),
            )
        ],
        reads=[reading(kind="prediction", k=6)],
        reports=[
            words("Kohli returns {c1}. He is almost certainly not out soon: {c2}.")
        ],
    )
    source = engines(
        ("strike_rate", KOHLI, RATE), ("p_dismissal_within_k", AHEAD, CHANCE)
    )
    state = newsroom(
        llm, source, question="Chance Kohli is out within 6 balls in T20s?"
    )
    assert [turn.task for turn in state["turns"]] == ["t1", "t2"]
    assert state["progress"].round == 2
    assert sorted(f.agent for f in state["verified"]) == ["batting", "forecaster"]


def test_a_stuck_plan_is_replanned():
    # the facts are in the ledger already (the judgment's test fetched them); the
    # specialist fetches nothing new and keeps typing a number: two rounds with nothing
    # new, and only its retry left, so the Orchestrator plans again
    bad = words("Kohli is 12 runs ahead of the rest: {c1}.")
    llm = newsroom_model(
        {"Batting Analyst": [done(), bad, done(), bad, done(), bad]},
        plans=[planned(task("t1", "batting")), planned(task("t1", "batting"))],
        reads=[reading(bowler_type="spin")],
    )
    source = engines(("sr_vs_average", SPIN, ABOVE))
    state = newsroom(llm, source, question="Why is Kohli bad against spin in T20s?")
    assert state["task"].plans_made == 2
    assert state["task"].plan[0].id == "r1.t1"
    notes = " ".join(state["progress"].notes)
    assert "plan 2 by model" in notes
    # three tries in all, then withheld; the judgment's own test still answers
    assert [w.agent for w in state["withheld"]] == ["batting"]
    assert 'On "bad": ' in state["answer"]
    assert "Withheld: Batting Analyst: its words did not pass C5." in state["answer"]


def test_nobody_found_anything():
    llm = newsroom_model({"Batting Analyst": [call("count", "runs"), done()]})
    state = newsroom(llm, engines())
    assert state["found_nothing"] == ("batting",)
    assert "Batting Analyst: no fact for this question was found." in state["answer"]
