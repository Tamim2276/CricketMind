"""Day 139, done when: an over-narrow record is refused, and a report passes C1-C7. The
report is made on the BPL final of the fixtures (real engines); the records are judged in
a made-up world where the numbers can be set by hand."""

import dataclasses
import json

from cricketmind_v3.application.assurance.umpire import review_claim
from cricketmind_v3.application.evidence.match_records import (
    career_bests,
    season_records,
)
from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.ports import (
    FakeLLMByWho,
    FakeShortlist,
    FilterError,
    LLMError,
    MatchStorySource,
)
from cricketmind_v3.application.products.match_report import (
    build_report,
    in_the_match,
    record_claim,
    report_text,
)
from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.gazetteer import gate_gazetteer
from cricketmind_v3.domain.match_story import (
    CAREER_BEST,
    RECORD,
    SCORE,
    MatchStoryData,
    Story,
    as_named,
    stories_of,
)
from cricketmind_v3.domain.matches import MatchInfo
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import STANDS, UMPIRES_CALL
from cricketmind_v3.domain.unchecked import unchecked_numbers
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_match_stories import DuckDBMatchStories
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.players import load_players
from cricketmind_v3.pipeline.teams import load_teams
from tests.integration.test_match_stories import BPL, db  # noqa: F401 - the fixture
from tests.world5 import engines

MATCH = MatchInfo(
    match_id="9",
    date="2026-01-23",
    team1="Rajshahi Warriors",
    team2="Chattogram Royals",
    competition="Bangladesh Premier League",
    gender="male",
    match_type="T20",
)
DATA = MatchStoryData(
    match=MATCH,
    venue="Shere Bangla National Stadium",
    season="2025/26",
    winner="Rajshahi Warriors",
    won_by_runs=63,
    won_by_wickets=None,
    result=None,
    balls=(),
)
LEADS = Story(
    kind=RECORD,
    who="Tanzid Hasan",
    team="Rajshahi Warriors",
    innings=1,
    numbers=(("place", 1.0),),
    weight=7.0,
    words="Tanzid Hasan now leads the Bangladesh Premier League 2025/26 list for runs",
)


def the_list(claim, rows: dict[str, dict[str, float]]):
    """Engines for a ranking: for each cut (by name), each player's runs."""
    shortlist = FakeShortlist()
    shortlist.add(
        "runs", "player", [("Tanzid Hasan", "Tanzid Hasan"), ("Other", "Other")]
    )
    made = []
    for cut, runs in rows.items():
        base = claim.subject
        if cut == "any venue":
            base = CricketSubject(**{**subject_fields(base), "venue": None})
        elif cut == "any innings":
            base = CricketSubject(**{**subject_fields(base), "innings": None})
        elif cut == "any season":
            base = CricketSubject(**{**subject_fields(base), "season": None})
        for who, value in runs.items():
            made.append(
                (
                    "runs",
                    CricketSubject(**{**subject_fields(base), "player": who}),
                    Fact(value=value, n=300),
                )
            )
    return shortlist, engines(*made)


def subject_fields(subject: CricketSubject) -> dict:
    fields = {}
    for name in subject.__dataclass_fields__:
        fields[name] = getattr(subject, name)
    return fields


def test_an_over_narrow_record_is_refused():
    """First on the season's list, but only at one ground batting first: drop either and
    someone else leads. An Umpire's call: never printed."""
    claim = record_claim(LEADS, DATA, venue="Shere Bangla National Stadium", innings=1)
    shortlist, source = the_list(
        claim,
        {
            "own": {"Tanzid Hasan": 300.0, "Other": 250.0},
            "any venue": {"Tanzid Hasan": 400.0, "Other": 500.0},
            "any innings": {"Tanzid Hasan": 450.0, "Other": 480.0},
            "any season": {"Tanzid Hasan": 900.0, "Other": 1000.0},
        },
    )
    verdict = review_claim(claim, source, shortlist)
    assert verdict.verdict == UMPIRES_CALL


def test_a_record_on_the_whole_season_stands():
    claim = record_claim(LEADS, DATA)
    shortlist, source = the_list(
        claim,
        {
            "own": {"Tanzid Hasan": 500.0, "Other": 450.0},
            "any season": {"Tanzid Hasan": 1200.0, "Other": 1100.0},
        },
    )
    assert review_claim(claim, source, shortlist).verdict == STANDS


def report_context(db, llm=None) -> NewsroomContext:  # noqa: F811 - db is the fixture
    players = tuple(load_players(db))
    teams = []
    for team in load_teams(db):
        teams.append(team.name)
    grounds = []
    for ground in load_grounds(db):
        grounds.append(ground.name)
    names = gate_gazetteer(name_list(list(players)), tuple(teams), tuple(grounds))
    return NewsroomContext(
        llm=llm,
        engines=engines_on(db.cursor()),
        names=names,
        shortlist=DuckDBShortlist(db.cursor()),
        match_stories=DuckDBMatchStories(db),
    )


def test_a_report_on_the_bpl_final_passes_c1_to_c7(db):  # noqa: F811 - the fixture
    report = build_report(BPL, report_context(db), "2026-11-30T12:00:00+00:00")
    texts = []
    for line in report.lines:
        texts.append(line.text)
        assert line.written_by == "rules"  # no model: code wrote it
        shown = Sections(
            read_back="",
            judgment=None,
            body=line.text,
            found_nothing=(),
            withheld=(),
            unfinished=(),
            receipts=line.receipts,
        )
        assert unchecked_numbers(shown) == [], line.text  # every number, its receipt
    assert texts[0] == (
        "Rajshahi Warriors beat Chattogram Royals: a win by 63 runs [D, 1 match]."
    )
    assert "A hundred for Tanzid Hasan: a total of 100 runs [D, 62 balls]." in texts
    assert report.angle_by == "rules" and len(report.lines) >= 4
    assert report_text(report).startswith("Rajshahi Warriors v Chattogram Royals")
    # the season's record: in the fixtures the final is the only BPL match, so Tanzid
    # leads, and the claim Stands; it is printed, and kept for claim watch
    record_lines = []
    for line in report.lines:
        if line.kind == RECORD:
            record_lines.append(line.text)
    kept = []
    for claim in report.records:
        assert claim.kind == "rank" and claim.rank == 1
        kept.append(claim.words)
    # a record is kept for claim watch only when its line is printed (the Phase 6B
    # review found a refused one kept)
    assert len(kept) == len(record_lines)
    for why in report.refused:
        for words in kept:
            assert not why.startswith(words), why


def test_a_writer_that_types_a_number_is_overruled(db):  # noqa: F811 - the fixture
    """The Writer slips in a number of its own: C5 stops the sentence, and code's plain
    one is printed instead."""
    typed = json.dumps({"template": "Tanzid Hasan made {c1}, a 9th fifty."})
    good = json.dumps({"template": "Rajshahi Warriors crushed it: {c1}."})
    llm = FakeLLMByWho(
        {
            "You edit a cricket match report": [
                json.dumps({"lead": 1, "more": [2], "why": "the hundred"})
            ],
            "You write one sentence of a cricket match report": [good, typed],
        }
    )
    report = build_report(BPL, report_context(db, llm), "2026-11-30T12:00:00+00:00")
    assert report.angle_by == "model"
    first, second = report.lines[0], report.lines[1]
    assert first.written_by == "model" and first.text.startswith(
        "Rajshahi Warriors crushed"
    )
    assert second.written_by == "rules"  # the typed "9th" was refused
    assert "9th" not in second.text


# Found by the Phase 6B review (2026-12-01): a name other players share


SHARED = dataclasses.replace(DATA, ids=(("Tanzid Hasan", "abc12345"),))
HUNDRED = Story(
    kind=SCORE,
    who="Tanzid Hasan",
    team="Rajshahi Warriors",
    innings=1,
    numbers=(("runs", 100.0), ("balls", 62.0)),
    weight=5.0,
    words="Tanzid Hasan made 100 off 62 balls for Rajshahi Warriors",
)


def test_a_shared_name_is_asked_by_register_id():
    """Three Rashid Khans: the engines are asked about this match's one by register id,
    and the sentence still says the name (C6 reads the id's ways)."""
    assert as_named(SHARED, "Tanzid Hasan") == "abc12345"
    assert as_named(SHARED, "Mirza Baig") == "Mirza Baig"
    asked = in_the_match(SHARED, player="Tanzid Hasan", opposition="Chattogram Royals")
    assert asked.player == "abc12345" and asked.opposition == "Chattogram Royals"
    assert record_claim(LEADS, SHARED).subject.player == "abc12345"


class Asked(MatchStorySource):
    def __init__(self, shared: bool = False) -> None:
        self.names = []
        self.shared = shared

    def best_innings(self, player, before, match_type, gender):
        self.names.append(player)
        if self.shared:
            raise FilterError(f"2 players are called {player}: say which one")
        return 92, 40

    def best_spell(self, bowler, before, match_type, gender):
        return None


def test_a_career_best_is_asked_by_register_id_and_never_crashes():
    source = Asked()
    found = career_bests(SHARED, [HUNDRED], source)
    assert source.names == ["abc12345"] and found[0].kind == CAREER_BEST
    assert career_bests(DATA, [HUNDRED], Asked(shared=True)) == []


def test_a_record_whose_line_is_refused_is_never_kept(db):  # noqa: F811 - the fixture
    """The editor leads with both of the final's records. Tanzid's line prints and is
    kept for claim watch; B Fernando's Stands in Stat Review but its line fails the gate
    (a season's wickets on 18 balls), so it is refused and never kept as printed."""
    data = DuckDBMatchStories(db).match(BPL)
    stories = stories_of(data)
    stories.extend(career_bests(data, stories, DuckDBMatchStories(db)))
    stories.extend(
        season_records(
            data, stories, DuckDBShortlist(db), RoutedSource(engines_on(db.cursor()))
        )
    )
    numbers = []
    for number, story in enumerate(stories, start=1):
        if story.kind == RECORD:
            numbers.append(number)
    assert len(numbers) == 2
    llm = FakeLLMByWho(
        {
            "You edit a cricket match report": [
                json.dumps({"lead": numbers[0], "more": numbers[1:], "why": "records"})
            ],
            "You write one sentence of a cricket match report": [
                LLMError("down")
                for _ in range(10)  # code writes every sentence
            ],
        }
    )
    report = build_report(BPL, report_context(db, llm), "2026-11-30T12:00:00+00:00")
    kept = []
    for claim in report.records:
        kept.append(claim.words)
    assert kept == [
        "Tanzid Hasan now leads the Bangladesh Premier League 2025/26 list for runs"
    ]
    assert (
        "B Fernando now leads the Bangladesh Premier League 2025/26 list for wickets: "
        + "its sentence did not pass the checks"
    ) in report.refused
