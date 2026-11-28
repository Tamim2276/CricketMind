"""Day 102 on the fixture matches: the shortlist by SQL, then the engines count each
player exactly; the ranking agrees with the engines, row by row."""

import pytest

from cricketmind_v3.application.evidence.engine_source import EngineFactSource
from cricketmind_v3.application.evidence.ranks import ranking
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from tests.integration.test_duckdb_repo import build


@pytest.fixture
def db(tmp_path):
    connection = build(tmp_path)
    yield connection
    connection.close()


def test_a_ranking_of_runs_agrees_with_the_engines(db):
    source = engines_on(db.cursor())
    assert isinstance(source, EngineFactSource)
    shortlist = DuckDBShortlist(db.cursor())
    found = ranking(
        "runs", CricketSubject(match_format="T20"), shortlist, source, qualify=1
    )
    assert found is not None and found.rows
    values = []
    for row in found.rows:
        exact = source.fact("runs", CricketSubject(player=row.who, match_format="T20"))
        assert exact.value == row.fact.value
        values.append(row.fact.value)
    assert values == sorted(values, reverse=True)


def test_a_ranking_of_wickets_and_the_first_to_a_total(db):
    source = engines_on(db.cursor())
    shortlist = DuckDBShortlist(db.cursor())
    found = ranking(
        "wickets", CricketSubject(match_format="T20"), shortlist, source, qualify=1
    )
    assert found is not None
    best = found.rows[0]
    reached = shortlist.first_to(
        "wickets", CricketSubject(match_format="T20"), "bowler", 1.0
    )
    names = []
    for _, name, _ in reached:
        names.append(name)
    assert best.name in names
