"""The API in fake mode (Day 125): a real server, but with made-up engines and a tiny demo
model, so the website can be built and tested with no database, no Ollama and no GPU
(Phase 7's tests run against it). Every number here is made up, and says so.

    uv run uvicorn cricketmind_v3.api.fake_mode:app --port 8000

The demo model is not a language model: it reads by the rules, plans by the rules, calls
the first measure that fits, and writes "{c1}." Nothing it says is a real answer.
"""

import re
import tempfile
from pathlib import Path

from pydantic import BaseModel

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.ports import FakeFactSource, LLMError
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer
from cricketmind_v3.domain.names import Player
from cricketmind_v3.domain.receipts import Receipt, query_text
from cricketmind_v3.domain.registry import lookup
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.tools import tool_for
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.prompt_files import (
    read_rules,
    read_specialist_voices,
    read_specs,
)
from cricketmind_v3.infrastructure.sqlite_reports import ReportStore

MADE_UP = "fake-mode-made-up-numbers"  # the data fingerprint every fake receipt names

PLAYERS = (
    Player(person_id="ba607b88", name="V Kohli", aliases=("Virat Kohli",), matches=600),
    Player(
        person_id="462411b3", name="JJ Bumrah", aliases=("Jasprit Bumrah",), matches=400
    ),
    Player(
        person_id="740742ef", name="RG Sharma", aliases=("Rohit Sharma",), matches=590
    ),
)
NAMES = cricket_gazetteer(
    {
        "V Kohli": ("Kohli", "Virat Kohli"),
        "JJ Bumrah": ("Bumrah", "Jasprit Bumrah"),
        "RG Sharma": ("Rohit", "Rohit Sharma"),
    }
)

# the made-up facts: (metric, subject, value, n, range)
FACTS = (
    (
        "strike_rate",
        CricketSubject(player="V Kohli", match_format="T20"),
        135.1,
        9841,
        None,
    ),
    ("runs", CricketSubject(player="V Kohli", match_format="T20"), 13300.0, 9841, None),
    (
        "batting_average",
        CricketSubject(player="V Kohli", match_format="T20"),
        41.6,
        9841,
        None,
    ),
    (
        "strike_rate",
        CricketSubject(player="RG Sharma", match_format="T20"),
        133.2,
        9000,
        None,
    ),
    (
        "wickets",
        CricketSubject(bowler="JJ Bumrah", match_format="T20"),
        320.0,
        6900,
        None,
    ),
    (
        "economy",
        CricketSubject(bowler="JJ Bumrah", match_format="T20"),
        6.9,
        6900,
        None,
    ),
    (
        "p_dismissal_within_k",
        CricketSubject(player="V Kohli", match_format="T20", k=6),
        0.08,
        9841,
        (0.06, 0.1),
    ),
)


def fake_engines() -> FakeFactSource:
    source = FakeFactSource()
    for metric, subject, value, n, interval in FACTS:
        receipt = Receipt(
            data=MADE_UP,
            engine=lookup(metric).source,
            version="0",
            query=query_text(metric, subject, None),
            value=value,
            n=n,
            interval=interval,
        )
        source.add(
            metric, subject, Fact(value=value, n=n, interval=interval, receipt=receipt)
        )
    return source


FITS = re.compile(r"your measures that fit: (.*)\.")


class DemoModel:
    """Not a language model: a fixed script that lets the whole graph run (fake mode)."""

    def answer[Shape: BaseModel](
        self, system: str, prompt: str, shape: type[Shape]
    ) -> Shape:
        name = shape.__name__
        if name == "StepForm":
            return shape.model_validate(self._step(prompt))
        if name == "FindingForm":
            if "{c1}" in prompt:
                return shape.model_validate({"template": "The record shows {c1}."})
            return shape.model_validate({"template": ""})
        if name == "ReviewForm":
            return shape.model_validate({"answered": True, "missing": ""})
        # the reader, the planner and the Writer: the rules and the fixed order instead
        raise LLMError(f"the demo model does not write a {name}")

    def _step(self, prompt: str) -> dict:
        if "Your steps so far:" in prompt:
            return {"thought": "one fact is enough for a demo", "action": "done"}
        found = FITS.search(prompt)
        if found is None:
            return {"thought": "nothing fits", "action": "done"}
        for part in found.group(1).split(";"):
            metric = part.strip().split(" ")[0]
            if "(fits as asked)" in part and tool_for(metric) is not None:
                return {
                    "thought": f"fetch {metric}",
                    "action": "call",
                    "tool": tool_for(metric),
                    "metric": metric,
                }
        return {"thought": "nothing fits as asked", "action": "done"}


def fake_container(folder: Path) -> Container:
    """Everything made up, under one folder: runs, reports and clips."""
    folder.mkdir(parents=True, exist_ok=True)
    engines = fake_engines()
    voices = read_specialist_voices()
    rules = read_rules()
    audiences = {}
    for agent, spec in read_specs().items():
        if spec.allowed:
            audiences[agent] = spec.voice
    model = DemoModel()
    saver = FileSaver(folder / "runs.pkl")

    def make_context() -> NewsroomContext:
        return NewsroomContext(
            llm=model,
            engines=engines,
            names=NAMES,
            players=PLAYERS,
            voices=voices,
            audiences=audiences,
            rules=rules,
            ask_back=True,
        )

    def the_saver():
        return saver

    return Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        players=PLAYERS,
        clips=folder / "clips",
        max_clip_bytes=50 * 1024 * 1024,
        origins=("http://localhost:5173",),
        reports=ReportStore(folder / "reports.db"),
    )


app = create_app(fake_container(Path(tempfile.mkdtemp(prefix="cricketmind-fake-"))))
