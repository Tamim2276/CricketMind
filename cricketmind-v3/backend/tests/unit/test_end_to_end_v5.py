"""Day 95: the newsroom end to end, with fakes: Day 77's six kinds of question through
Architecture v5, and a plan the model cannot make. Together with test_newsroom_flow
(side by side, waiting, replanning), test_newsroom_durable (asking back, a power cut)
and test_newsroom_parts (a clip, the cap), every path of the plan's Day 95 runs here.
The numbers and the model's words are made up: this is how the system behaves, not how
well any model writes. Days 96 and 97 run a real model, once the exam is locked."""

from cricketmind_v3.application.ports import LLMError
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


def test_1_stats_two_measures_one_specialist():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                call("count", "sr_vs_average", thought="compare him with the rest"),
                done(),
                words("Kohli returns {c1}, and is strong against the rest: {c2}."),
            ]
        }
    )
    state = newsroom(
        llm, engines(("strike_rate", KOHLI, RATE), ("sr_vs_average", KOHLI, ABOVE))
    )
    assert state["answer"].splitlines()[:2] == [
        "I read this as: a question about what happened: V Kohli, T20.",
        (
            "Batting Analyst: Kohli returns a strike rate of 135.1 [D, 9841 balls], and "
            "is strong against the rest: a strike-rate difference of +12.0 from the "
            "average batter [D, 9841 balls, range +8.0 to +16.0]."
        ),
    ]
    assert len(state["turns"][0].steps) == 2  # every step traced


def test_2_a_prediction_with_its_range():
    llm = newsroom_model(
        {
            "Forecaster": [
                call("simulate", "p_dismissal_within_k"),
                done(),
                words("Kohli is almost certainly not out within the next balls: {c1}."),
            ]
        },
        plans=[planned(task("t1", "forecaster"))],
        reads=[reading(kind="prediction", k=6)],
    )
    state = newsroom(
        llm,
        engines(("p_dismissal_within_k", AHEAD, CHANCE)),
        question="Chance Kohli is out within 6 balls in T20s?",
    )
    assert state["answer"].splitlines()[1] == (
        "Forecaster: Kohli is almost certainly not out within the next balls: an 8% "
        "chance [P, range 6% to 10%]."
    )
    assert [f.agent for f in state["verified"]] == ["forecaster"]


def test_3_a_rule_in_words():
    llm = newsroom_model(
        {
            "Knowledge Agent": [
                words("A wide is a ball the batter cannot reach from a normal stance.")
            ]
        },
        plans=[planned(task("t1", "knowledge"))],
        reads=[reading(kind="rules", player=None, match_format=None)],
    )
    state = newsroom(llm, engines(), question="What is a wide?")
    assert "General explanation, not checked against data" in state["answer"]


def test_4_a_question_nobody_can_check_is_declined_without_a_plan():
    llm = newsroom_model({}, reads=[reading(kind="cant_check", match_format=None)])
    state = newsroom(llm, engines(), question="Is Kohli injured?")
    assert "plan" not in state["visited"]
    lines = state["answer"].splitlines()
    assert (
        lines[0]
        == "I read this as: a question no ball-by-ball record can answer: V Kohli."
    )
    assert lines[1].startswith("I can't check that:")


def test_5_a_false_premise_is_corrected_first():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Against spin, Kohli returns {c1}."),
            ]
        },
        reads=[reading(bowler_type="spin")],
    )
    source = engines(("strike_rate", SPIN, RATE), ("sr_vs_average", SPIN, ABOVE))
    state = newsroom(llm, source, question="Why is Kohli bad against spin in T20s?")
    lines = state["answer"].splitlines()
    assert lines[1].startswith('On "bad": ')
    assert "Against spin, Kohli returns a strike rate of 135.1" in state["answer"]


def test_6_nobody_finds_a_number():
    llm = newsroom_model({"Batting Analyst": [call("count", "strike_rate"), done()]})
    state = newsroom(llm, engines())
    assert (
        "Nothing is answered: no specialist found a checked number" in state["answer"]
    )


def test_a_plan_the_model_cannot_make_falls_back_to_the_rules():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        },
        plans=[LLMError("no reply"), LLMError("no reply")],
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert state["task"].by == "rules"
    assert [f.agent for f in state["verified"]] == ["batting"]
