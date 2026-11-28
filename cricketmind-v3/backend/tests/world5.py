"""A small made-up world for Architecture v5 (Days 81-95): engines whose facts carry real
receipts, and replies a fake model gives. Every number is invented: these tests say how
the system behaves, and nothing about any real player."""

import json

from cricketmind_v3.application.newsroom.build import (
    build_newsroom,
    run_config,
)
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.ports import FakeFactSource, FakeLLMByWho
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.receipts import Receipt, query_text
from cricketmind_v3.domain.registry import lookup
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.infrastructure.prompt_files import (
    read_rules,
    read_specialist_voices,
    read_specs,
)
from tests.world import BUMRAH_PLAYER, KOHLI_PLAYER, NAMES, reading

KOHLI = CricketSubject(player="V Kohli", match_format="T20")
SPIN = CricketSubject(player="V Kohli", match_format="T20", bowler_type="spin")
AHEAD = CricketSubject(player="V Kohli", match_format="T20", k=6)

RATE = Fact(value=135.1, n=9841)
ABOVE = Fact(value=12.0, n=9841, interval=(8.0, 16.0))
BELOW = Fact(value=-12.0, n=9841, interval=(-16.0, -8.0))
CHANCE = Fact(value=0.08, n=9841, interval=(0.06, 0.1))


def receipted(metric: str, subject: CricketSubject, fact: Fact, clip=None) -> Fact:
    """A fact as the real engines give it: with a receipt for exactly this question."""
    receipt = Receipt(
        data="a1b2c3d4e5f6a7b8",
        engine=lookup(metric).source,
        version="1",
        query=query_text(metric, subject, clip),
        value=fact.value,
        n=fact.n,
        interval=fact.interval,
    )
    return Fact(value=fact.value, n=fact.n, interval=fact.interval, receipt=receipt)


def engines(*rows) -> FakeFactSource:
    """Engines that know these (metric, subject, fact) rows, and nothing else."""
    source = FakeFactSource()
    for metric, subject, fact in rows:
        source.add(metric, subject, receipted(metric, subject, fact))
    return source


class CountingSource(FakeFactSource):
    """A fake that also counts how often it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    def fact(self, metric, subject, clip_id=None):
        self.asked += 1
        return super().fact(metric, subject, clip_id)


def call(tool: str, metric: str | None = None, leave_out=(), thought="next") -> str:
    """What the fake model replies at a step: a call."""
    return json.dumps(
        {
            "thought": thought,
            "action": "call",
            "tool": tool,
            "metric": metric,
            "leave_out": list(leave_out),
        }
    )


def done(thought: str = "the facts answer my task") -> str:
    return json.dumps({"thought": thought, "action": "done"})


def words(template: str) -> str:
    """What the fake model replies when a finding or a report is written."""
    return json.dumps({"template": template})


# the newsroom (Days 87-95): the whole v5 graph with fakes

READER = "You read cricket questions"
PLANNER = "editor-in-chief"
REVIEWER = "You check whether"
WRITER = "You join specialists"
QUESTION = "Kohli's strike rate in T20s?"
VOICES = read_specialist_voices()
RULES = read_rules()
AUDIENCES = {}
for _agent, _spec in read_specs().items():
    if _agent != "N11m":
        AUDIENCES[_agent] = _spec.voice


def task(id: str, specialist: str, goal: str = "find it", after=()) -> dict:
    return {"id": id, "specialist": specialist, "goal": goal, "after": list(after)}


def planned(*subtasks, reason: str = "a test") -> str:
    return json.dumps({"reason": reason, "subtasks": list(subtasks)})


def reviewed(answered: bool = True, missing: str = "") -> str:
    return json.dumps({"answered": answered, "missing": missing})


def newsroom_model(
    specialists: dict[str, list],
    plans: list | None = None,
    reviews: list | None = None,
    reports: list | None = None,
    reads: list | None = None,
) -> FakeLLMByWho:
    replies = {
        READER: reads if reads is not None else [reading()],
        PLANNER: plans if plans is not None else [planned(task("t1", "batting"))],
        REVIEWER: reviews if reviews is not None else [reviewed()],
        WRITER: reports if reports is not None else [],
    }
    replies.update(specialists)
    return FakeLLMByWho(replies)


def newsroom_context(llm, source=None, perception=None, ask_back=False):
    return NewsroomContext(
        llm=llm,
        engines=source,
        perception=perception,
        names=NAMES,
        players=(KOHLI_PLAYER, BUMRAH_PLAYER),
        voices=VOICES,
        audiences=AUDIENCES,
        rules=RULES,
        ask_back=ask_back,
    )


def newsroom(llm, source=None, question: str = QUESTION, clip=None, perception=None):
    """The whole newsroom, once."""
    return build_newsroom(voices=VOICES).invoke(
        {"question": question, "clip": clip},
        run_config(),
        context=newsroom_context(llm, source, perception),
    )
