"""Day 138, done when: the story candidates of three real matches (one BPL, one IPL, one
women's), every one checked by hand. Each number below was counted a second way, by
separate loops over the raw match files, on 2026-11-30, and the results agree with
Cricsheet's own outcome of each match."""

import zipfile

import duckdb
import pytest

from cricketmind_v3.application.evidence.match_records import (
    career_bests,
    season_records,
)
from cricketmind_v3.application.ports import MatchStorySource
from cricketmind_v3.domain.match_story import (
    BIG_OVER,
    CAREER_BEST,
    COLLAPSE,
    FIGURES,
    MILESTONE,
    PARTNERSHIP,
    RECORD,
    RESULT,
    SCORE,
    stories_of,
)
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_match_stories import DuckDBMatchStories
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from cricketmind_v3.pipeline.attributes import build_attributes, read_player_meta
from cricketmind_v3.pipeline.derived import build_derived
from cricketmind_v3.pipeline.ingest import ingest
from cricketmind_v3.pipeline.players import build_players
from tests.integration.test_attributes_join import SAMPLE
from tests.integration.test_ingest import FIXTURES, quiet

BPL = "1516570"  # the BPL final, Mirpur, 2026-01-23
IPL = "1535463"  # Rajasthan Royals v Sunrisers Hyderabad, 2026-05-27
WOMEN = "1490709"  # England v Australia, women's T20 World Cup, 2026-07-05


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stories")
    path = folder / "all_json.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for match_id in (BPL, IPL, WOMEN):
            archive.write(FIXTURES / f"{match_id}.json", f"{match_id}.json")
    ingest(path, folder / "cricket.duckdb", say=quiet)
    connection = duckdb.connect(str(folder / "cricket.duckdb"))
    build_players(connection)
    build_attributes(connection, read_player_meta(SAMPLE), [])
    build_derived(connection)
    yield connection
    connection.close()


def told(db, match_id) -> list[str]:
    found = []
    for story in stories_of(DuckDBMatchStories(db).match(match_id)):
        found.append(f"{story.kind}: {story.words}")
    return found


def test_the_bpl_final(db):
    stories = told(db, BPL)
    assert (
        stories[0] == f"{RESULT}: Rajshahi Warriors beat Chattogram Royals by 63 runs"
    )
    for line in (
        f"{MILESTONE}: a hundred for Tanzid Hasan: 100 off 62 balls",
        f"{MILESTONE}: 4 wickets for B Fernando, for 9 runs",
        f"{COLLAPSE}: Chattogram Royals lost 4 wickets for 19 runs, from 92 for 6 to "
        + "111 for 10",
        f"{PARTNERSHIP}: Sahibzada Farhan and Tanzid Hasan put on 83 off 62 balls for "
        + "Rajshahi Warriors",
        f"{SCORE}: Tanzid Hasan made 100 off 62 balls for Rajshahi Warriors",
        f"{SCORE}: Sahibzada Farhan made 30 off 30 balls for Rajshahi Warriors",
        f"{SCORE}: Mirza Baig made 39 off 36 balls for Chattogram Royals",
        f"{SCORE}: Asif Ali made 21 off 16 balls for Chattogram Royals",
        f"{FIGURES}: B Fernando took 4 for 9 for Rajshahi Warriors",
        f"{FIGURES}: Hasan Murad took 3 for 15 for Rajshahi Warriors",
        f"{FIGURES}: Mukidul Islam took 2 for 20 for Chattogram Royals",
        f"{FIGURES}: Shoriful Islam took 2 for 33 for Chattogram Royals",
    ):
        assert line in stories, line
    assert len(stories) == 13  # and nothing else: no over of 20 runs or more


def test_the_ipl_match(db):
    stories = told(db, IPL)
    assert (
        stories[0] == f"{RESULT}: Rajasthan Royals beat Sunrisers Hyderabad by 47 runs"
    )
    for line in (
        f"{PARTNERSHIP}: V Suryavanshi and YBK Jaiswal put on 125 off 49 balls for "
        + "Rajasthan Royals",
        f"{MILESTONE}: a fifty for V Suryavanshi: 97 off 29 balls",
        f"{MILESTONE}: a fifty for Dhruv Jurel: 50 off 21 balls",
        f"{BIG_OVER}: Rajasthan Royals took 29 off over 8, bowled by PP Hinge",
        f"{BIG_OVER}: Rajasthan Royals took 25 off over 3, bowled by PJ Cummins",
        f"{FIGURES}: PP Hinge took 3 for 54 for Sunrisers Hyderabad",
        f"{FIGURES}: JC Archer took 3 for 58 for Rajasthan Royals",
        # two bowlers on 2 for 21, both told
        f"{FIGURES}: SS Mishra took 2 for 21 for Rajasthan Royals",
        f"{FIGURES}: RA Jadeja took 2 for 21 for Rajasthan Royals",
    ):
        assert line in stories, line
    for line in stories:
        assert not line.startswith(COLLAPSE)  # no four wickets for 30 runs or fewer


def test_the_womens_world_cup_match(db):
    stories = told(db, WOMEN)
    assert stories[0] == f"{RESULT}: Australia beat England by 7 wickets"
    for line in (
        f"{PARTNERSHIP}: BL Mooney and P Litchfield put on 100 off 67 balls for Australia",
        f"{PARTNERSHIP}: FG Kemp and NR Sciver-Brunt put on 80 off 55 balls for England",
        f"{MILESTONE}: a fifty for NR Sciver-Brunt: 58 off 53 balls",
        f"{MILESTONE}: a fifty for BL Mooney: 64 off 49 balls",
        f"{SCORE}: NR Sciver-Brunt made 58 not out off 53 balls for England",
        f"{SCORE}: FG Kemp made 44 not out off 28 balls for England",
        f"{SCORE}: BL Mooney made 64 off 49 balls for Australia",
        f"{SCORE}: P Litchfield made 48 off 35 balls for Australia",
        f"{FIGURES}: LK Hamilton took 1 for 19 for Australia",
        f"{FIGURES}: S Ecclestone took 1 for 24 for England",
    ):
        assert line in stories, line


def test_a_career_best_needs_a_career(db):
    """Each player has one match here: no earlier innings, so no career best."""
    match = DuckDBMatchStories(db).match(BPL)
    assert career_bests(match, stories_of(match), DuckDBMatchStories(db)) == []


class LongCareers(MatchStorySource):
    """A made-up past: Tanzid Hasan's best was 92 in 40 innings."""

    def best_innings(self, player, before, match_type, gender):
        if player == "Tanzid Hasan":
            return 92, 40
        return 150, 40

    def best_spell(self, bowler, before, match_type, gender):
        return 5, 40


def test_a_career_best_past_a_long_career(db):
    match = DuckDBMatchStories(db).match(BPL)
    found = career_bests(match, stories_of(match), LongCareers())
    assert len(found) == 1 and found[0].kind == CAREER_BEST
    assert found[0].words == (
        "a career-best score for Tanzid Hasan: 100, past 92 in 40 earlier"
    )


def test_records_come_from_the_rank_tool(db):
    match = DuckDBMatchStories(db).match(IPL)
    found = season_records(
        match, stories_of(match), DuckDBShortlist(db), engines_on(db.cursor())
    )
    words = []
    for story in found:
        assert story.kind == RECORD
        words.append(story.words)
    assert (
        "V Suryavanshi now leads the Indian Premier League 2026 list for runs" in words
    )
