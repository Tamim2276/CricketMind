"""What the newsroom's nodes are given, not what they write: passed in when the graph
runs, so a test can give fakes."""

from dataclasses import dataclass, field

from cricketmind_v3.application.ports import LLM, CardReader, FactSource, Shortlist
from cricketmind_v3.domain.faith.gazetteer import Entry
from cricketmind_v3.domain.grounds import Ground
from cricketmind_v3.domain.names import Player
from cricketmind_v3.domain.teams import Team


@dataclass(frozen=True, kw_only=True)
class NewsroomContext:
    llm: LLM | None = None  # without one: the reader's rules and the fallback plan
    engines: FactSource | None = None  # N8 and N9, as the count and simulate tools
    perception: FactSource | None = None  # the clip's tools (stubs until Phase 8)
    names: dict[str, list[Entry]] = field(default_factory=dict)  # the reader's
    gate_names: dict[str, list[Entry]] = field(default_factory=dict)  # C6's
    players: tuple[Player, ...] = ()
    grounds: tuple[Ground, ...] = ()
    teams: tuple[Team, ...] = ()
    voices: dict[str, str] = field(default_factory=dict)  # the specialists' files
    audiences: dict[str, str] = field(default_factory=dict)  # the twelve voices
    rules: str = ""  # the shared rules every finding is written under
    ask_back: bool = False  # True only with a checkpointer: a question pauses the run
    # Stat Review (Days 102-109): who might lead a measure, and where the data begins
    shortlist: Shortlist | None = None
    data_begins: str = "2003"
    cards: CardReader | None = None  # reads a stat card (Day 111)
    tracing: object | None = None  # this run's spans (Day 130); None: nothing recorded
    matches: object | None = None  # the matches by day (claim watch, Day 134)
    # the Dossier (Days 135-137): every ball, for ranking cuts; who plays for a side
    deliveries: object | None = None
    squads: object | None = None
    match_stories: object | None = None  # one match's balls (the Match Report, Day 138)
