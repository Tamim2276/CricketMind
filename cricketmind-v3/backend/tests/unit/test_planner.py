"""Day 86: the Orchestrator's plan. The model proposes, the code checks; an unknown
specialist or a sub-task waiting on a later one is refused; a plan that fails twice is
made by Day 63's rules."""

import json

from cricketmind_v3.application.control.planner import (
    BY_MODEL,
    BY_RULES,
    can_help,
    fallback_plan,
    make_plan,
)
from cricketmind_v3.application.ports import FakeLLM, LLMError
from cricketmind_v3.domain.premise import Premise
from cricketmind_v3.domain.reading import Reading
from cricketmind_v3.domain.subject import CricketSubject

QUESTION = "Why is Kohli bad against spin in T20s?"
SPIN = CricketSubject(player="V Kohli", match_format="T20", bowler_type="spin")
STATS = Reading(
    subject=SPIN, by="model", kind="stats", premise=Premise(word="bad", better=False)
)
RULES = Reading(subject=CricketSubject(), by="model", kind="rules")
GROUND = Reading(
    subject=CricketSubject(
        venue="Shere Bangla National Stadium", match_format="T20I", gender="male"
    ),
    by="model",
    kind="stats",
)


def plan(*subtasks, reason="the batting record answers it") -> str:
    return json.dumps({"reason": reason, "subtasks": list(subtasks)})


def task(id, specialist, goal="find it", after=()):
    return {"id": id, "specialist": specialist, "goal": goal, "after": list(after)}


def test_the_models_plan_is_kept_when_it_passes():
    llm = FakeLLM(
        [
            plan(
                task(
                    "t1", "batting", "his record against spin, and the average batter's"
                )
            )
        ]
    )
    ledger = make_plan(QUESTION, STATS, llm)
    assert ledger.by == BY_MODEL
    assert ledger.plans_made == 1
    assert [t.specialist for t in ledger.plan] == ["batting"]
    assert ledger.known[0].startswith("I read this as:")
    assert 'judgment, "bad"' in ledger.known[-1]


def test_an_unknown_specialist_does_not_fit_the_form():
    llm = FakeLLM(
        [
            plan(task("t1", "astrologer")),
            plan(task("t1", "batting")),
        ]
    )
    ledger = make_plan(QUESTION, STATS, llm)
    assert ledger.by == BY_MODEL
    assert "Your last plan was not accepted" in llm.asked[1][1]


def test_waiting_on_a_later_sub_task_is_refused():
    llm = FakeLLM(
        [
            plan(task("t1", "batting", after=["t2"]), task("t2", "forecaster")),
            plan(task("t1", "batting")),
        ]
    )
    ledger = make_plan(QUESTION, STATS, llm)
    assert "t1 waits for t2, which is not before it" in llm.asked[1][1]
    assert len(ledger.plan) == 1


def test_a_specialist_with_nothing_for_the_question_is_refused():
    # a ground's question: nobody bats; a text question: the clip is never looked at
    llm = FakeLLM(
        [plan(task("t1", "batting"), task("t2", "video")), plan(task("t1", "venue"))]
    )
    ledger = make_plan("How does Mirpur play?", GROUND, llm)
    again = llm.asked[1][1]
    assert "batting has nothing for this question" in again
    assert "video has nothing for this question" in again
    assert ledger.plan[0].specialist == "venue"


def test_a_plan_that_fails_twice_is_made_by_rules():
    llm = FakeLLM([LLMError("no reply"), plan()])  # the second plan has no sub-task
    ledger = make_plan(QUESTION, STATS, llm)
    assert ledger.by == BY_RULES
    assert ledger.reason.startswith("planned by rules: the model's plan failed twice")
    assert [t.specialist for t in ledger.plan] == ["batting"]


def test_no_model_plans_by_rules():
    ledger = make_plan(QUESTION, STATS, None)
    assert ledger.by == BY_RULES
    assert ledger.reason == "planned by rules: no language model is running"


def test_the_fallback_puts_the_right_specialists_first():
    assert [t.specialist for t in fallback_plan(RULES, None)] == ["knowledge"]
    assert [t.specialist for t in fallback_plan(GROUND, None)] == ["venue"]
    prediction = Reading(
        subject=CricketSubject(player="V Kohli", match_format="T20", k=6),
        by="model",
        kind="prediction",
    )
    assert fallback_plan(prediction, None)[0].specialist == "forecaster"
    # with a clip, the video first; never more than four
    clip_plan = fallback_plan(
        Reading(subject=SPIN, by="model", kind="video"), "clip.mp4"
    )
    assert clip_plan[0].specialist == "video"
    assert len(clip_plan) <= 4


def test_who_can_help():
    assert can_help("knowledge", RULES, None)
    assert not can_help("batting", RULES, None)
    assert not can_help("video", STATS, None)
    assert can_help("video", STATS, "clip.mp4")
    assert can_help("batting", STATS, None)
    assert not can_help("venue", STATS, None)


def test_a_replan_says_why():
    llm = FakeLLM([plan(task("t1", "batting"))])
    ledger = make_plan(
        QUESTION, STATS, llm, plans_made=1, notes=("stalled twice: nothing new",)
    )
    assert ledger.plans_made == 2
    assert "stalled twice: nothing new" in llm.asked[0][1]
