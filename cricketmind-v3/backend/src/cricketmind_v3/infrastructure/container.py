"""The composition root (Day 116): the one place where every port meets its adapter.

The registers are loaded once. Each run gets a fresh context with its own database
cursors, so two queries never share one: on one cursor, queries side by side swap their
rows (D-082). Tests build a Container from fakes instead.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.domain.names import Player


@dataclass(kw_only=True)
class Container:
    make_context: Callable[[], NewsroomContext]  # a fresh context, fresh cursors
    make_checkpointer: Callable[[], object]  # where runs are saved after every step
    players: tuple[Player, ...] = ()  # for autocomplete (Day 122)
    clips: Path = Path("clips")
    max_clip_bytes: int = 50 * 1024 * 1024
    origins: tuple[str, ...] = ()
    reports: object | None = None  # the reports store (Day 120)
    closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for closer in self.closers:
            closer()


def live_container(settings) -> Container:
    """Everything on the real data: DuckDB read-only, the registers, the local model."""
    import duckdb

    from cricketmind_v3.domain.faith.gazetteer import (
        cricket_gazetteer,
        gate_gazetteer,
    )
    from cricketmind_v3.domain.names import name_list
    from cricketmind_v3.infrastructure.checkpoints import (
        close_checkpointer,
        make_checkpointer,
    )
    from cricketmind_v3.infrastructure.duckdb_engines import engines_on
    from cricketmind_v3.infrastructure.duckdb_ranks import (
        DuckDBShortlist,
    )
    from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
    from cricketmind_v3.infrastructure.prompt_files import (
        read_rules,
        read_specialist_voices,
        read_specs,
    )
    from cricketmind_v3.infrastructure.sqlite_reports import (
        ReportStore,
    )
    from cricketmind_v3.infrastructure.tesseract_cards import (
        TesseractCardReader,
    )
    from cricketmind_v3.pipeline.grounds import load_grounds
    from cricketmind_v3.pipeline.players import load_players
    from cricketmind_v3.pipeline.teams import load_teams

    db = duckdb.connect(str(settings.database), read_only=True)
    players = tuple(load_players(db))
    grounds = tuple(load_grounds(db))
    teams = tuple(load_teams(db))
    team_names = []
    for team in teams:
        team_names.append(team.name)
    ground_names = []
    for ground in grounds:
        ground_names.append(ground.name)
    said = name_list(list(players))
    names = cricket_gazetteer(said)
    gate_names = gate_gazetteer(said, tuple(team_names), tuple(ground_names))
    audiences = {}
    for agent, spec in read_specs().items():
        if spec.allowed:  # the Explainer is not an audience (Day 90)
            audiences[agent] = spec.voice
    voices = read_specialist_voices()
    rules = read_rules()
    llm = LangChainLLM(settings.model)
    cards = TesseractCardReader()

    def make_context() -> NewsroomContext:
        return NewsroomContext(
            llm=llm,
            engines=engines_on(db.cursor()),  # fresh cursors for every run (D-082)
            names=names,
            gate_names=gate_names,
            players=players,
            grounds=grounds,
            teams=teams,
            voices=voices,
            audiences=audiences,
            rules=rules,
            ask_back=True,
            shortlist=DuckDBShortlist(db.cursor()),
            cards=cards,
        )

    settings.runs.parent.mkdir(parents=True, exist_ok=True)
    saver = make_checkpointer(settings.runs)
    reports = ReportStore(settings.reports)

    def the_saver():
        return saver  # one saver for every run: each run is its own thread in it

    def close_all() -> None:
        close_checkpointer(saver)
        db.close()

    return Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        players=players,
        clips=settings.clips,
        max_clip_bytes=settings.max_clip_bytes,
        origins=settings.origins,
        reports=reports,
        closers=[close_all],
    )
