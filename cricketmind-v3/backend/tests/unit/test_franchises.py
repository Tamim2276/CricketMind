"""Day 101: teams that change their names. A franchise's names, a name two sides shared
years apart, the BPL's cities, and a team value that counts several names."""

import json
from pathlib import Path

import duckdb
import pytest

from cricketmind_v3.application.control.reader import read_question
from cricketmind_v3.application.ports import FakeLLM
from cricketmind_v3.domain.franchises import (
    city_of,
    city_sides,
    franchise_names,
    joined,
    sides,
    team_names,
)
from cricketmind_v3.domain.results import Result, win_share, won_by_runs
from cricketmind_v3.domain.teams import Team
from cricketmind_v3.pipeline.teams import load_teams
from tests.world import NAMES, reading

DATABASE = Path(__file__).resolve().parents[3] / "data" / "cricket.duckdb"


def test_a_franchises_names_oldest_first():
    assert franchise_names("Delhi Capitals") == ("Delhi Daredevils", "Delhi Capitals")
    assert franchise_names("Kings XI Punjab") == ("Kings XI Punjab", "Punjab Kings")
    assert franchise_names("Rangpur Riders") == ("Rangpur Riders",)


def test_a_team_value_holds_one_name_or_several():
    both = joined(("Delhi Daredevils", "Delhi Capitals"))
    assert both == "Delhi Daredevils|Delhi Capitals"
    assert team_names(both) == ("Delhi Daredevils", "Delhi Capitals")
    assert team_names("India") == ("India",)


def test_one_name_two_sides_years_apart():
    kings = Team(
        name="Chittagong Kings",
        first_year=2012,
        last_year=2025,
        years=(2012, 2013, 2025),
    )
    assert sides(kings) == [(2012, 2013), (2025, 2025)]
    riders = Team(
        name="Rangpur Riders",
        first_year=2013,
        last_year=2026,
        years=(2013, 2016, 2017, 2019, 2022),
    )
    assert sides(riders) == [
        (2013, 2022)
    ]  # a gap of three years is the BPL's own pause
    assert sides(Team(name="Old", first_year=2001, last_year=2002)) == [(2001, 2002)]


def test_the_bpl_cities():
    assert city_of("Fortune Barishal") == "Barishal"
    assert city_of("Barisal Burners") == "Barishal"
    assert city_of("Chattogram Challengers") == "Chattogram"
    assert city_of("Mumbai Indians") is None
    teams = [
        Team(name="Dhaka Dynamites", first_year=2015),
        Team(name="Dhaka Gladiators", first_year=2012),
        Team(name="Sylhet Sixers", first_year=2017),
    ]
    assert [team.name for team in city_sides("Dhaka", teams)] == [
        "Dhaka Gladiators",
        "Dhaka Dynamites",
    ]


def test_a_franchise_wins_under_every_name():
    results = [
        Result(
            teams=("Delhi Daredevils", "Mumbai Indians"),
            winner="Delhi Daredevils",
            by_runs=10,
            by_wickets=None,
            by_innings=False,
        ),
        Result(
            teams=("Delhi Capitals", "Mumbai Indians"),
            winner="Mumbai Indians",
            by_runs=5,
            by_wickets=None,
            by_innings=False,
        ),
    ]
    new_name_only = win_share(results, "Delhi Capitals")
    assert (new_name_only.value, new_name_only.n) == (0.0, 1)
    franchise = win_share(results, "Delhi Daredevils|Delhi Capitals")
    assert (franchise.value, franchise.n) == (0.5, 2)
    assert won_by_runs(results[:1], "Delhi Daredevils|Delhi Capitals").value == 10.0


def test_a_name_two_sides_shared_is_asked_back():
    kings = Team(
        name="Chittagong Kings",
        matches=30,
        first_year=2012,
        last_year=2025,
        years=(2012, 2013, 2025),
    )
    llm = FakeLLM(
        [
            json.dumps(
                json.loads(
                    reading(team="Chittagong Kings", player=None, match_format="T20")
                )
            )
        ]
    )
    found = read_question(
        "Chittagong Kings' win share in T20s?", llm, (), NAMES, (), (kings,)
    )
    asks = found.asks
    assert asks and asks[0].field == "team"
    assert (
        asks[0].why
        == "two sides played under this name, in 2012-2013 and in 2025-2025: which years?"
    )


@pytest.mark.skipif(not DATABASE.exists(), reason="the local database is not here")
def test_every_bpl_and_ipl_name_in_the_data_maps_to_a_franchise():
    db = duckdb.connect(str(DATABASE), read_only=True)
    names = set()
    for (name,) in db.execute(
        "SELECT DISTINCT team1 FROM matches WHERE competition IN "
        "('Bangladesh Premier League', 'Indian Premier League') "
        "UNION SELECT DISTINCT team2 FROM matches WHERE competition IN "
        "('Bangladesh Premier League', 'Indian Premier League')"
    ).fetchall():
        names.add(name)
    teams = {}
    for team in load_teams(db):
        teams[team.name] = team
    db.close()
    for name in names:
        assert name in franchise_names(name)
        assert sides(teams[name]), name
    bpl = []
    for name in names:
        if city_of(name) is not None:
            bpl.append(name)
    assert len(bpl) >= 34  # every BPL name says its city (N-048)
    assert len(sides(teams["Chittagong Kings"])) == 2
