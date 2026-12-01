"""The composition root (Day 116): the one place where every port meets its adapter.

The registers are loaded once for each snapshot. Each run gets a fresh context with its
own database cursors, so two queries never share one: on one cursor, queries side by side
swap their rows (D-082). After a refresh (Day 127) the next run opens the new live
snapshot; a run that asked the user something resumes on the snapshot it began on. Tests
build a Container from fakes instead.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.domain.names import Player


def no_snapshot() -> str:
    return ""  # fakes have no snapshots


@dataclass(kw_only=True)
class Container:
    # a fresh context, fresh cursors; given a snapshot's id, on that snapshot
    make_context: Callable[..., NewsroomContext]
    make_checkpointer: Callable[[], object]  # where runs are saved after every step
    players: tuple[Player, ...] = ()  # for autocomplete (Day 122)
    clips: Path = Path("clips")
    max_clip_bytes: int = 50 * 1024 * 1024
    origins: tuple[str, ...] = ()
    reports: object | None = None  # the reports store (Day 120)
    closers: list[Callable[[], None]] = field(default_factory=list)
    # one model run at a time, whoever asks: the API or a scheduled job (one GPU)
    gpu: threading.Lock = field(default_factory=threading.Lock)
    live_snapshot: Callable[[], str] = no_snapshot  # the live snapshot's id (Day 127)
    scheduler: object | None = None  # started and stopped with the app (Day 126)
    release: str = ""  # the prompt files and model in use, by id (Day 129)
    briefs: object | None = None  # the checked briefs (Day 132)
    claims: object | None = None  # saved reviews, watched after each refresh (Day 134)
    dossiers: object | None = None  # fixtures and their dossiers (Day 137)
    jobs: object | None = None  # the job log, for the products' jobs (Day 126)
    match_reports: object | None = None  # one report for each match (Day 140)

    def close(self) -> None:
        for closer in self.closers:
            closer()


def live_container(settings) -> Container:
    """Everything on the real data: DuckDB read-only, the registers, the local model."""
    import duckdb

    from cricketmind_v3.application.operations.tracing import (
        TracedLLM,
        TracedSource,
        Tracing,
    )
    from cricketmind_v3.domain.faith.gazetteer import (
        cricket_gazetteer,
        gate_gazetteer,
    )
    from cricketmind_v3.domain.names import name_list
    from cricketmind_v3.infrastructure.brief_files import BriefFiles
    from cricketmind_v3.infrastructure.checkpoints import (
        close_checkpointer,
        make_checkpointer,
    )
    from cricketmind_v3.infrastructure.claim_store import ClaimStore
    from cricketmind_v3.infrastructure.dossier_files import DossierFiles
    from cricketmind_v3.infrastructure.duckdb_engines import engines_on
    from cricketmind_v3.infrastructure.duckdb_match_stories import DuckDBMatchStories
    from cricketmind_v3.infrastructure.duckdb_matches import DuckDBMatchIndex
    from cricketmind_v3.infrastructure.duckdb_ranks import (
        DuckDBShortlist,
    )
    from cricketmind_v3.infrastructure.duckdb_repo import DuckDBDeliveryRepository
    from cricketmind_v3.infrastructure.duckdb_squads import DuckDBSquads
    from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
    from cricketmind_v3.infrastructure.local_traces import local_tracer
    from cricketmind_v3.infrastructure.prompt_files import (
        PROMPTS,
        read_rules,
        read_specialist_voices,
        read_specs,
    )
    from cricketmind_v3.infrastructure.release_store import current_release
    from cricketmind_v3.infrastructure.report_files import ReportFiles
    from cricketmind_v3.infrastructure.snapshots import Snapshots
    from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog
    from cricketmind_v3.infrastructure.sqlite_reports import (
        ReportStore,
    )
    from cricketmind_v3.infrastructure.tesseract_cards import (
        TesseractCardReader,
    )
    from cricketmind_v3.pipeline.grounds import load_grounds
    from cricketmind_v3.pipeline.players import load_players
    from cricketmind_v3.pipeline.teams import load_teams

    snapshots = Snapshots(settings.snapshots)
    audiences = {}
    for agent, spec in read_specs().items():
        if spec.allowed:  # the Explainer is not an audience (Day 90)
            audiences[agent] = spec.voice
    voices = read_specialist_voices()
    rules = read_rules()
    llm = LangChainLLM(settings.model)
    cards = TesseractCardReader()
    tracer, provider = local_tracer(settings.traces)  # kept on this laptop (Day 130)
    opened = {}  # the open snapshot: its file, connection and registers
    lock = threading.Lock()

    def live_snapshot() -> str:
        snapshot = snapshots.live()
        if snapshot is None:
            return ""  # before the first refresh: the database built on Day 37
        return snapshot.id

    def database_for(snapshot_id: str) -> Path:
        if snapshot_id:
            snapshot = snapshots.get(snapshot_id)
            if snapshot is not None:
                return snapshots.database_of(snapshot)
        return snapshots.live_database(settings.database)

    def open_data(path: Path) -> dict:
        db = duckdb.connect(str(path), read_only=True)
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
        return {
            "path": path,
            "db": db,
            "players": players,
            "grounds": grounds,
            "teams": teams,
            "names": cricket_gazetteer(said),
            "gate_names": gate_gazetteer(said, tuple(team_names), tuple(ground_names)),
        }

    def data_for(snapshot_id: str) -> dict:
        """The snapshot asked for, opened if another one is open (runs take turns)."""
        path = database_for(snapshot_id)
        with lock:
            if opened.get("path") != path:
                old = opened.get("db")
                opened.clear()
                opened.update(open_data(path))
                if not snapshot_id or snapshot_id == live_snapshot():
                    container.players = opened["players"]  # autocomplete: the live
                if old is not None:
                    old.close()
            return dict(opened)

    def make_context(snapshot_id: str = "") -> NewsroomContext:
        data = data_for(snapshot_id)
        db = data["db"]
        tracing = Tracing(tracer, settings.model)  # this run's spans
        return NewsroomContext(
            llm=TracedLLM(llm, tracing, settings.model),
            # fresh cursors for every run (D-082)
            engines=TracedSource(engines_on(db.cursor()), tracing),
            names=data["names"],
            gate_names=data["gate_names"],
            players=data["players"],
            grounds=data["grounds"],
            teams=data["teams"],
            voices=voices,
            audiences=audiences,
            rules=rules,
            ask_back=True,
            shortlist=DuckDBShortlist(db.cursor()),
            cards=cards,
            tracing=tracing,
            matches=DuckDBMatchIndex(db.cursor()),
            deliveries=DuckDBDeliveryRepository(db.cursor()),
            squads=DuckDBSquads(db.cursor()),
            match_stories=DuckDBMatchStories(db.cursor()),
        )

    settings.runs.parent.mkdir(parents=True, exist_ok=True)
    saver = make_checkpointer(settings.runs)
    reports = ReportStore(settings.reports)

    def the_saver():
        return saver  # one saver for every run: each run is its own thread in it

    def close_all() -> None:
        close_checkpointer(saver)
        provider.shutdown()
        with lock:
            if opened.get("db") is not None:
                opened["db"].close()
            opened.clear()

    container = Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        clips=settings.clips,
        max_clip_bytes=settings.max_clip_bytes,
        origins=settings.origins,
        reports=reports,
        closers=[close_all],
        live_snapshot=live_snapshot,
        release=current_release(PROMPTS, settings.model)[0],
        briefs=BriefFiles(settings.briefs),
        claims=ClaimStore(settings.claims),
        dossiers=DossierFiles(settings.dossiers),
        jobs=SqliteJobLog(settings.jobs),
        match_reports=ReportFiles(settings.match_reports),
    )
    data_for("")  # the live snapshot, opened now: autocomplete needs its players
    if settings.schedule:
        from cricketmind_v3.infrastructure.automation import scheduler_for

        container.scheduler = scheduler_for(settings, container)
    return container
