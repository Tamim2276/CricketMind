"""Day 84: one specialist's loop with a scripted fake: a good loop, a bad tool name, a
budget spent, and a reply that tries to carry a number. Every number is made up."""

import json

from cricketmind_v3.application.control.specialist import (
    MAX_TOOL_CALLS,
    StepForm,
    claims_from_ledger,
    run_turn,
)
from cricketmind_v3.application.ports import FakeLLM, LLMError
from cricketmind_v3.domain.ledger import SubTask, find_fact
from cricketmind_v3.domain.specialists import SPECIALISTS
from tests.world5 import (
    ABOVE,
    KOHLI,
    RATE,
    CountingSource,
    call,
    done,
    engines,
    receipted,
    words,
)

BATTING = SPECIALISTS["batting"]
TASK = SubTask(
    id="t1", specialist="batting", goal="his record, and the average batter's"
)
QUESTION = "Kohli's strike rate in T20s?"


def turn(llm, source, ledger=(), failures=()):
    return run_turn(
        BATTING,
        TASK,
        KOHLI,
        QUESTION,
        llm,
        source,
        list(ledger),
        voice="How you sound: plain.",
        rules="Never type a figure.",
        failures=failures,
    )


def test_a_good_loop_fetches_two_facts_and_points_to_them():
    source = engines(("strike_rate", KOHLI, RATE), ("sr_vs_average", KOHLI, ABOVE))
    llm = FakeLLM(
        [
            call("count", "strike_rate"),
            call("count", "sr_vs_average", thought="compare him with the rest"),
            done(),
            words("Kohli returns {c1}, against the rest {c2}."),
        ]
    )
    result = turn(llm, source)
    assert len(result.found) == 2
    assert [step.said.split()[0] for step in result.steps] == ["found", "found"]
    assert result.model_calls == 4
    # every claim points to a fact in the ledger, and says the same number
    for claim in result.finding.claims:
        entry = find_fact(list(result.found), claim.fact_id)
        assert entry is not None
        assert entry.fact.value == claim.value
    assert result.finding.unreadable is None


def test_a_bad_tool_name_is_refused_and_the_loop_goes_on():
    source = engines(("strike_rate", KOHLI, RATE))
    llm = FakeLLM(
        [
            call("simulate", "p_dismissal_within_k"),
            call("count", "strike_rate"),
            done(),
            words("Kohli returns {c1}."),
        ]
    )
    result = turn(llm, source)
    assert result.steps[0].said.startswith("refused: simulate is not one of your tools")
    assert result.steps[1].said.startswith("found")
    assert len(result.finding.claims) == 1


def test_the_tool_budget_ends_the_loop():
    source = engines(("strike_rate", KOHLI, RATE))
    replies = []
    for _ in range(MAX_TOOL_CALLS):
        replies.append(call("count", "wickets"))  # never allowed: not its measure
    replies.append(words("Kohli returns {c1}."))
    llm = FakeLLM(replies)
    result = turn(llm, source, ledger=[])
    assert len(result.steps) == MAX_TOOL_CALLS
    # no fact found, so nothing to say: no model call for the finding
    assert result.finding.unreadable == "no fact for this question was found"
    assert result.model_calls == MAX_TOOL_CALLS


def test_a_reply_that_does_not_fit_costs_a_step():
    source = engines(("strike_rate", KOHLI, RATE))
    llm = FakeLLM(
        [
            LLMError("no reply"),
            call("count", "strike_rate"),
            done(),
            words("Kohli returns {c1}."),
        ]
    )
    result = turn(llm, source)
    assert result.steps[0].said == "the reply did not fit: no reply"
    assert result.finding.claims[0].metric == "strike_rate"


def test_a_step_cannot_carry_a_number():
    # the form has no place for a value: a reply that adds one does not fit at all
    reply = json.loads(call("count", "strike_rate"))
    reply["value"] = 150.0
    llm = FakeLLM([json.dumps(reply), done()])
    source = engines(("strike_rate", KOHLI, RATE))
    result = turn(llm, source)
    assert result.steps[0].said.startswith("the reply did not fit")
    assert "value" not in StepForm.model_fields


def test_the_ledger_is_read_before_the_engine():
    source = CountingSource()
    source.add("strike_rate", KOHLI, receipted("strike_rate", KOHLI, RATE))
    first = turn(
        FakeLLM([call("count", "strike_rate"), done(), words("{c1}.")]), source
    )
    again = turn(
        FakeLLM([call("count", "strike_rate"), done(), words("Kohli: {c1}.")]),
        source,
        ledger=first.found,
    )
    assert source.asked == 1
    assert again.found == ()  # nothing new was filed
    assert again.steps[0].said.startswith("already in the ledger")
    assert again.finding.claims[0].fact_id == first.found[0].id


def test_another_specialists_facts_can_be_used_only_for_its_own_measures():
    source = engines(("strike_rate", KOHLI, RATE))
    found = turn(
        FakeLLM([call("count", "strike_rate"), done(), words("{c1}.")]), source
    )
    assert claims_from_ledger(SPECIALISTS["batting"], list(found.found))
    assert claims_from_ledger(SPECIALISTS["bowling"], list(found.found)) == ()


def test_widening_a_filter_and_refusing_one_the_question_never_had():
    spin = KOHLI.__class__(player="V Kohli", match_format="T20", bowler_type="spin")
    source = engines(("strike_rate", KOHLI, RATE))
    llm = FakeLLM(
        [
            call("count", "strike_rate", leave_out=["venue"]),
            call("count", "strike_rate", leave_out=["bowler_type"]),
            done(),
            words("{c1}."),
        ]
    )
    result = run_turn(BATTING, TASK, spin, QUESTION, llm, source, [], "plain", "rules")
    assert result.steps[0].said == "refused: the question has no 'venue' to leave out"
    assert result.steps[1].said.startswith("found")
    assert result.found[0].subject == KOHLI


def test_a_second_try_hears_why():
    from cricketmind_v3.domain.faith.gate import Failure

    source = engines(("strike_rate", KOHLI, RATE))
    failure = Failure(
        agent="batting", claim="", check="C7", reason="praise needs a comparison"
    )
    llm = FakeLLM([done(), words("{c1}.")])
    turn(llm, source, ledger=[], failures=(failure,))
    step_prompt = llm.asked[0][1]
    assert "C7: praise needs a comparison" in step_prompt
