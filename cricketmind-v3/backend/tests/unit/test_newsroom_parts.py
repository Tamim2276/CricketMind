"""Days 89-94 in the newsroom, with fakes. Every number is made up.

89: the gate's ledger rule; a lie fixed once; a lie always withheld; a borrowed fact.
90: one question, two audiences, the same checked facts.
91: the Video Analyst only for a clip (I11).
92: the Knowledge Agent: words only, labelled.
93: the Reviewer may ask for one new plan, and never blocks.
94: the cap of model calls, and the bound on steps.
"""

import dataclasses

from cricketmind_v3.application.newsroom import nodes
from cricketmind_v3.application.newsroom.build import newsroom_supersteps
from cricketmind_v3.application.operations import budget
from cricketmind_v3.domain.claims import Claim
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.c1_registry import check_c1
from cricketmind_v3.domain.faith.gate import Context
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.ledger import file_fact
from cricketmind_v3.domain.provenance import Provenance
from cricketmind_v3.domain.report import EXPLANATION_LABEL
from cricketmind_v3.domain.subject import CricketSubject
from tests.world import reading
from tests.world5 import (
    KOHLI,
    RATE,
    WRITER,
    CountingSource,
    call,
    done,
    engines,
    newsroom,
    newsroom_model,
    planned,
    receipted,
    reviewed,
    task,
    words,
)

ROHIT = CricketSubject(player="RG Sharma", match_format="T20")
CLIP = "clip_0001.mp4"
NOTHING = CricketSubject()


def ledger_of(*entries):
    found = {}
    for entry in entries:
        found[entry.id] = entry
    return found


def claim_for(entry, fact_id=None):
    return Claim(
        id="c1",
        kind=Provenance.DESCRIPTIVE,
        metric=entry.metric,
        subject=entry.subject,
        value=entry.fact.value,
        n=entry.fact.n,
        source="N8.M1",
        fact_id=fact_id,
    )


# Day 89: the gate's ledger rule


def test_c1_finds_every_claim_in_the_ledger():
    kohli = file_fact(
        "count", "strike_rate", KOHLI, receipted("strike_rate", KOHLI, RATE), "batting"
    )
    rohit = file_fact(
        "count",
        "strike_rate",
        ROHIT,
        receipted("strike_rate", ROHIT, Fact(value=140.2, n=8000)),
        "batting",
    )
    context = Context(
        allowed={"batting": ("strike_rate",)},
        ledger=ledger_of(kohli, rohit),
        tools={"batting": ("count",)},
    )
    good = Finding(
        agent="batting", claims=(claim_for(kohli, kohli.id),), template="{c1}"
    )
    assert check_c1(good, context) == []

    nowhere = Finding(agent="batting", claims=(claim_for(kohli),), template="{c1}")
    assert (
        check_c1(nowhere, context)[0].reason
        == "the claim points to no fact in this run's ledger"
    )

    # Kohli's number pointing to Rohit's fact: a borrowed fact
    borrowed = Finding(
        agent="batting", claims=(claim_for(kohli, rohit.id),), template="{c1}"
    )
    assert (
        check_c1(borrowed, context)[0].reason
        == f"the claim does not say what {rohit.id} says"
    )

    missing = dataclasses.replace(claim_for(kohli), fact_id="f0000000000")
    gone = Finding(agent="batting", claims=(missing,), template="{c1}")
    assert (
        check_c1(gone, context)[0].reason == "f0000000000 is not in this run's ledger"
    )


def test_c1_refuses_a_fact_made_by_a_tool_off_the_list():
    kohli = file_fact(
        "count", "strike_rate", KOHLI, receipted("strike_rate", KOHLI, RATE), "batting"
    )
    context = Context(
        allowed={"bowling": ("strike_rate",)},
        ledger=ledger_of(kohli),
        tools={"bowling": ("simulate",)},
    )
    finding = Finding(
        agent="bowling", claims=(claim_for(kohli, kohli.id),), template="{c1}"
    )
    reason = check_c1(finding, context)[0].reason
    assert (
        reason == f"{kohli.id} was made by count, which is not one of bowling's tools"
    )


def test_version_4_has_no_ledger_and_no_ledger_rule():
    kohli = file_fact(
        "count", "strike_rate", KOHLI, receipted("strike_rate", KOHLI, RATE), "batting"
    )
    finding = Finding(agent="N11b", claims=(claim_for(kohli),), template="{c1}")
    assert check_c1(finding, Context(allowed={"N11b": ("strike_rate",)})) == []


def test_a_lie_is_fixed_once():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}, about 135."),
                done(),
                words("Kohli returns {c1}."),
            ]
        }
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert [f.agent for f in state["verified"]] == ["batting"]
    assert state["tries"] == {"batting": 2}
    # the second turn heard why
    second_steps = [asked for asked in llm.asked if "Batting Analyst" in asked[0]]
    assert any("C5" in prompt for _, prompt, _ in second_steps)


def test_a_lie_is_always_withheld():
    lie = words("Kohli returns {c1}, about 135.")
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                lie,
                done(),
                lie,
                done(),
                lie,
            ]
        }
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert state["verified"] == ()
    assert state["tries"] == {"batting": 3}
    assert "Withheld: Batting Analyst: its words did not pass C5." in state["answer"]
    assert "Nothing is shown: no finding passed the checks." in state["answer"]


# Day 90: audiences


def test_one_question_two_audiences_the_same_facts():
    def asked_as(question, report):
        llm = newsroom_model(
            {
                "Batting Analyst": [
                    call("count", "strike_rate"),
                    done(),
                    words("Kohli returns {c1}."),
                ]
            },
            reports=[words(report)],
        )
        return newsroom(
            llm, engines(("strike_rate", KOHLI, RATE)), question=question
        ), llm

    coach, coach_llm = asked_as(
        "As his coach: Kohli's strike rate in T20s?",
        "For the plan: Kohli returns {c1}.",
    )
    fan, _ = asked_as(
        "For my fantasy team: Kohli's strike rate in T20s?", "Kohli returns {c1}, fans."
    )
    assert coach["audience"].id == "N11b"
    assert fan["audience"].id == "N11e"
    assert coach["ledger"][0].id == fan["ledger"][0].id  # researched the same way
    assert coach["report"].by == "model"
    writer_prompts = [system for system, _, _ in coach_llm.asked if WRITER in system]
    assert "a coach planning for the next match" in writer_prompts[0]


def test_a_question_for_nobody_in_particular_gets_the_general_voice():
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
    assert state["audience"].id == "general"
    assert state["report"].by == "one finding"  # nothing to rewrite for anyone


# Day 91: the Video Analyst, only for a clip


def measured_source():
    source = CountingSource()
    source.add(
        "weight_transfer",
        NOTHING,
        receipted("weight_transfer", NOTHING, Fact(value=0.31), clip=CLIP),
        CLIP,
    )
    return source


def test_a_text_question_never_wakes_the_video_analyst():
    perception = measured_source()
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        }
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)), perception=perception)
    assert perception.asked == 0
    assert "specialist:video" not in state["visited"]


def test_a_clip_question_is_measured_by_the_stub_tool():
    perception = measured_source()
    llm = newsroom_model(
        {
            "Video Analyst": [
                call("perceive", "weight_transfer"),
                done(),
                words("The clip shows {c1}."),
            ]
        },
        plans=[planned(task("t1", "video", "what the clip shows"))],
        reads=[reading(kind="video")],
    )
    state = newsroom(
        llm,
        engines(),
        clip=CLIP,
        perception=perception,
        question="Is his weight forward in this clip?",
    )
    assert [f.agent for f in state["verified"]] == ["video"]
    claim = state["verified"][0].claims[0]
    assert claim.kind == Provenance.MEASURED and claim.clip_id == CLIP
    assert "a weight transfer of 0.31 [M" in state["answer"]
    assert perception.asked == 2  # the tool once, the gate once more


# Day 92: the Knowledge Agent


def test_a_rules_question_is_explained_in_words_and_labelled():
    llm = newsroom_model(
        {
            "Knowledge Agent": [
                words(
                    "A free hit is a ball after a front-foot no-ball, on which the batter cannot be out bowled."
                )
            ]
        },
        plans=[planned(task("t1", "knowledge", "what a free hit is"))],
        reads=[reading(kind="rules", player=None, match_format=None)],
    )
    state = newsroom(llm, engines(), question="What is a free hit?")
    assert [f.agent for f in state["verified"]] == ["knowledge"]
    assert state["turns"][0].steps == ()  # no tool to call: no step was asked
    assert state["report"].text.startswith(EXPLANATION_LABEL)


# Day 93: the Reviewer


def test_a_missed_part_is_planned_once_more():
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
        plans=[planned(task("t1", "batting")), planned(task("t1", "bowling"))],
        reviews=[reviewed(False, "the bowling side"), reviewed(True)],
        reads=[reading(bowler="Bumrah")],
        reports=[words("Kohli returns {c1}, and Bumrah took {c2}.")],
    )
    against = CricketSubject(player="V Kohli", bowler="JJ Bumrah", match_format="T20")
    source = engines(
        ("strike_rate", against, RATE), ("wickets", against, Fact(value=4.0, n=120))
    )
    state = newsroom(llm, source, question="Kohli against Bumrah in T20s?")
    assert state["task"].plans_made == 2
    assert state["reviews"] == 1
    assert sorted(f.agent for f in state["verified"]) == ["batting", "bowling"]


def test_the_reviewer_never_blocks_an_answer():
    llm = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        },
        plans=[planned(task("t1", "batting")), planned(task("t1", "batting"))],
        reviews=[reviewed(False, "everything"), reviewed(False, "everything")],
    )
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert state["reviews"] == 1  # it asked once; the second time the answer goes on
    assert "Kohli returns a strike rate of 135.1" in state["answer"]


# Day 94: budgets


def test_the_cap_on_model_calls_stops_the_run_and_says_so(monkeypatch):
    monkeypatch.setattr(budget, "MODEL_CALL_CAP", 5)
    monkeypatch.setattr(nodes, "MODEL_CALL_CAP", 5)
    endless = []
    for _ in range(10):
        endless.append(call("count", "strike_rate"))
    llm = newsroom_model({"Batting Analyst": endless})
    state = newsroom(llm, engines(("strike_rate", KOHLI, RATE)))
    assert state["model_calls"] <= 5
    assert any(
        line.startswith("Not finished: Batting Analyst")
        for line in state["answer"].splitlines()
    )
    assert budget.SPENT in state["answer"]


def test_the_worst_case_is_a_sum_anyone_can_check():
    assert newsroom_supersteps() == 2 * 3 + 3 * (2 + 4 * 3) + 2 + 2 == 52
    assert budget.MODEL_CALL_CAP == 60
