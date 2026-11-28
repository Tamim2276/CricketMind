"""Day 88: asking back, and runs that survive a power cut. Only the Orchestrator asks;
the run pauses and resumes on the reply. The state is saved after every step, so a run
whose process dies resumes where it stopped. Every number is made up."""

import pytest
from langgraph.types import Command

from cricketmind_v3.application.newsroom.build import build_newsroom, run_config
from cricketmind_v3.domain.ledger import fact_id
from cricketmind_v3.infrastructure.checkpoints import (
    FileSaver,
    PickleSerde,
    make_checkpointer,
    sqlite_available,
)
from tests.world import reading
from tests.world5 import (
    AHEAD,
    CHANCE,
    KOHLI,
    QUESTION,
    RATE,
    VOICES,
    call,
    done,
    engines,
    newsroom_context,
    newsroom_model,
    planned,
    task,
    words,
)

NEXT_OVER = "What's the chance Kohli is out in the next over in T20s?"


def forecaster_model(reads):
    return newsroom_model(
        {
            "Forecaster": [
                call("simulate", "p_dismissal_within_k"),
                done(),
                words("Kohli is almost certainly not out soon: {c1}."),
            ]
        },
        plans=[planned(task("t1", "forecaster"))],
        reads=reads,
    )


def test_a_question_asked_back_pauses_the_run_and_the_reply_resumes_it(tmp_path):
    graph = build_newsroom(checkpointer=FileSaver(tmp_path / "runs.pkl"), voices=VOICES)
    llm = forecaster_model(
        [reading(kind="prediction"), reading(kind="prediction", k=6)]
    )
    context = newsroom_context(
        llm, engines(("p_dismissal_within_k", AHEAD, CHANCE)), ask_back=True
    )
    config = run_config("q1")
    paused = graph.invoke(
        {"question": NEXT_OVER, "clip": None}, config, context=context
    )
    asked = paused["__interrupt__"][0].value["ask"]
    assert asked.startswith('"the next over"')
    assert "Did you mean 6?" in asked

    state = graph.invoke(Command(resume="6 balls"), config, context=context)
    assert state["asked"] == (f"{asked} The user: 6 balls",)
    assert state["reading"].subject.k == 6
    assert [f.agent for f in state["verified"]] == ["forecaster"]
    assert "The user adds: 6 balls" in state["question"]


def test_without_a_checkpointer_nothing_is_asked():
    graph = build_newsroom(voices=VOICES)
    llm = forecaster_model([reading(kind="prediction")])
    context = newsroom_context(llm, engines(("p_dismissal_within_k", AHEAD, CHANCE)))
    state = graph.invoke(
        {"question": NEXT_OVER, "clip": None}, run_config(), context=context
    )
    assert "asked" not in state
    assert "__interrupt__" not in state


class PowerCut(RuntimeError):
    pass


class DiesAtTheSpecialist:
    """A model that answers the reader and the planner, then the power goes."""

    def __init__(self, llm):
        self.llm = llm

    def answer(self, system, prompt, shape):
        if "Batting Analyst" in system:
            raise PowerCut("the power went")
        return self.llm.answer(system, prompt, shape)


def test_a_run_resumes_after_its_process_dies(tmp_path):
    path = tmp_path / "runs.pkl"
    config = run_config("q2")
    first = newsroom_model({})
    graph = build_newsroom(checkpointer=FileSaver(path), voices=VOICES)
    with pytest.raises(PowerCut):
        graph.invoke(
            {"question": QUESTION, "clip": None},
            config,
            context=newsroom_context(
                DiesAtTheSpecialist(first), engines(("strike_rate", KOHLI, RATE))
            ),
            durability="sync",
        )
    # a new process: a new saver from the same file, a new graph, a new model that has
    # no reply for the reader or the planner, so they must not run again
    again = newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        },
        reads=[],
        plans=[],
    )
    graph = build_newsroom(checkpointer=FileSaver(path), voices=VOICES)
    state = graph.invoke(
        None,
        config,
        context=newsroom_context(again, engines(("strike_rate", KOHLI, RATE))),
        durability="sync",
    )
    assert [f.agent for f in state["verified"]] == ["batting"]
    assert state["visited"].count("read") == 1
    assert state["visited"].count("plan") == 1
    assert state["ledger"][0].id == fact_id("count", "strike_rate", KOHLI)


def test_the_state_comes_back_exactly():
    serde = PickleSerde()
    finding_like = (("c1", 1.0), ("c2", (2.0, 3.0)))
    assert serde.loads_typed(serde.dumps_typed(finding_like)) == finding_like
    with pytest.raises(ValueError):
        serde.loads_typed(("msgpack", b""))


def test_the_checkpointer_is_sqlite_when_installed(tmp_path):
    saver = make_checkpointer(tmp_path / "runs.db")
    if sqlite_available():
        assert type(saver).__name__ == "SqliteSaver"
    else:
        assert isinstance(saver, FileSaver)
