"""Found by the Phase 6B review (2026-12-01): three players are called Rashid Khan, so the
engines cannot be asked by that name. The readers that list a match's players or a
side's squad give such a player by register id, as N3 does (Day 58). A tiny made-up
database, built here."""

import duckdb
import pytest

from cricketmind_v3.domain.match_story import as_named
from cricketmind_v3.infrastructure.duckdb_match_stories import DuckDBMatchStories
from cricketmind_v3.infrastructure.duckdb_squads import DuckDBSquads

MATCHES = (
    "CREATE TABLE matches (match_id VARCHAR, date DATE, team1 VARCHAR, team2 VARCHAR, "
    + "competition VARCHAR, gender VARCHAR, match_type VARCHAR, venue VARCHAR, "
    + "winner VARCHAR, won_by_runs INTEGER, won_by_wickets INTEGER, result VARCHAR, "
    + "season VARCHAR)"
)
DELIVERIES = (
    "CREATE TABLE deliveries (match_id VARCHAR, innings INTEGER, over INTEGER, "
    + "ball_index INTEGER, batting_team VARCHAR, batter VARCHAR, bowler VARCHAR, "
    + "non_striker VARCHAR, runs_batter INTEGER, runs_total INTEGER, wides INTEGER, "
    + "noballs INTEGER, player_out VARCHAR, wicket_kind VARCHAR, super_over BOOLEAN)"
)
PEOPLE = (
    "CREATE TABLE people (match_id VARCHAR, name VARCHAR, person_id VARCHAR, "
    + "team VARCHAR)"
)
TABLES = (
    MATCHES,
    DELIVERIES,
    PEOPLE,
    "CREATE TABLE players (person_id VARCHAR, name VARCHAR, matches INTEGER)",
)


@pytest.fixture
def db():
    connection = duckdb.connect()
    for table in TABLES:
        connection.execute(table)
    connection.execute(
        "INSERT INTO matches VALUES ('m1', DATE '2026-04-30', 'Gujarat Titans', "
        "'Mumbai Indians', 'Indian Premier League', 'male', 'T20', 'Ahmedabad', "
        "'Gujarat Titans', 10, NULL, NULL, '2026')"
    )
    connection.execute(
        "INSERT INTO deliveries VALUES ('m1', 1, 0, 1, 'Mumbai Indians', 'RG Sharma', "
        "'Rashid Khan', 'SA Yadav', 1, 1, 0, 0, NULL, NULL, false)"
    )
    for name, person_id, team in (
        ("Rashid Khan", "5f547c8b", "Gujarat Titans"),
        ("RG Sharma", "740742ef", "Mumbai Indians"),
        ("SA Yadav", "271f83cd", "Mumbai Indians"),
    ):
        connection.execute(
            "INSERT INTO people VALUES ('m1', ?, ?, ?)", [name, person_id, team]
        )
    for person_id, name in (
        ("5f547c8b", "Rashid Khan"),
        ("1eaac48d", "Rashid Khan"),  # two more players of that name
        ("69cccff3", "Rashid Khan"),
        ("740742ef", "RG Sharma"),
        ("271f83cd", "SA Yadav"),
    ):
        connection.execute("INSERT INTO players VALUES (?, ?, 1)", [person_id, name])
    yield connection
    connection.close()


def test_a_matchs_shared_name_comes_with_its_register_id(db):
    data = DuckDBMatchStories(db).match("m1")
    assert data.ids == (("Rashid Khan", "5f547c8b"),)
    assert as_named(data, "Rashid Khan") == "5f547c8b"
    assert as_named(data, "RG Sharma") == "RG Sharma"  # nobody else has the name


def test_a_squads_shared_name_is_given_by_register_id(db):
    season, squad = DuckDBSquads(db).latest_squad(
        "Gujarat Titans", "Indian Premier League", "male"
    )
    assert season == "2026" and squad == ["5f547c8b"]
    _, other = DuckDBSquads(db).latest_squad(
        "Mumbai Indians", "Indian Premier League", "male"
    )
    assert other == ["RG Sharma", "SA Yadav"]
