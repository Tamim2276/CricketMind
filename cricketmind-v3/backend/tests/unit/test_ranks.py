"""Day 102: ranks and records with fakes. A ranking is made from exact facts; ties share
a place; the subject's own row is counted even off the shortlist; the ranking has its
receipt. Every number is made up."""

from datetime import date

from cricketmind_v3.application.evidence.ranks import first_to, ranking
from cricketmind_v3.application.ports import FakeShortlist
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.ranks import (
    at_place,
    how_many_reach,
    leads_alone,
    place_of,
    who_of,
)
from cricketmind_v3.domain.subject import CricketSubject
from tests.world5 import engines

CUT = CricketSubject(match_format="T20", since="2020")


def runs_of(name: str) -> CricketSubject:
    return CricketSubject(player=name, match_format="T20", since="2020")


def world():
    shortlist = FakeShortlist()
    shortlist.add("runs", "player", [("A", "A"), ("B", "B"), ("C", "C")])
    source = engines(
        ("runs", runs_of("A"), Fact(value=3000.0, n=2000)),
        ("runs", runs_of("B"), Fact(value=3100.0, n=2100)),
        ("runs", runs_of("C"), Fact(value=3000.0, n=2200)),
        ("runs", runs_of("D"), Fact(value=900.0, n=700)),
    )
    return shortlist, source


def test_who_a_measure_ranks():
    assert who_of("runs") == "player"
    assert who_of("economy") == "bowler"
    assert who_of("team_win_share") == "team"
    assert who_of("sr_difference") is None


def test_a_ranking_is_best_first_and_ties_share_a_place():
    shortlist, source = world()
    found = ranking("runs", runs_of("A"), shortlist, source)
    assert [row.name for row in found.rows] == ["B", "A", "C"]
    assert place_of(found, "B") == 1
    assert place_of(found, "A") == 2 and place_of(found, "C") == 2  # tied
    assert [row.name for row in at_place(found, 2)] == ["A", "C"]
    assert found.receipt.engine == "N8.M6" and found.receipt.value == 2.0
    assert found.receipt.n == 3
    for row in found.rows:
        assert row.fact.receipt is not None  # every number exact, with its receipt


def test_the_subjects_own_row_is_counted_off_the_shortlist():
    shortlist, source = world()
    found = ranking("runs", runs_of("D"), shortlist, source)
    assert place_of(found, "D") == 4


def test_lower_is_better_for_an_economy():
    shortlist = FakeShortlist()
    shortlist.add("economy", "bowler", [("P", "P"), ("Q", "Q")])
    p = CricketSubject(bowler="P", match_format="T20", since="2020")
    q = CricketSubject(bowler="Q", match_format="T20", since="2020")
    source = engines(
        ("economy", p, Fact(value=6.5, n=600)),
        ("economy", q, Fact(value=7.9, n=600)),
    )
    found = ranking("economy", p, shortlist, source)
    assert place_of(found, "P") == 1


def test_how_many_reach_a_mark():
    shortlist, source = world()
    found = ranking("runs", runs_of("A"), shortlist, source)
    assert len(how_many_reach(found, 3050.0)) == 1
    assert len(how_many_reach(found, 3000.0)) == 3


def test_a_measure_that_cannot_be_ranked_has_no_ranking():
    shortlist, source = world()
    assert ranking("sr_difference", runs_of("A"), shortlist, source) is None


def test_the_first_to_a_total():
    shortlist = FakeShortlist()
    shortlist.add_first(
        "runs", 8000.0, [("A", "A", date(2023, 5, 1)), ("B", "B", date(2024, 4, 2))]
    )
    reached = first_to("runs", runs_of("A"), 8000.0, shortlist)
    assert reached[0][1] == "A"
    assert first_to("strike_rate", runs_of("A"), 150.0, shortlist) == []


# Found by the Phase 6B review (2026-12-01)


def test_a_player_asked_by_name_is_ranked_once():
    """The shortlist keys rows by register id; a subject naming the player by name is
    the same row, never a second one."""
    shortlist = FakeShortlist()
    shortlist.add("runs", "player", [("ba607b88", "V Kohli"), ("b2", "B")])
    source = engines(
        ("runs", runs_of("ba607b88"), Fact(value=4000.0, n=3000)),
        ("runs", runs_of("V Kohli"), Fact(value=4000.0, n=3000)),
        ("runs", runs_of("b2"), Fact(value=3000.0, n=2000)),
    )
    found = ranking("runs", runs_of("V Kohli"), shortlist, source)
    assert [row.name for row in found.rows] == ["V Kohli", "B"]
    assert found.receipt.n == 2 and place_of(found, "V Kohli") == 1


def test_leads_only_when_nobody_is_level():
    shortlist, source = world()
    found = ranking("runs", runs_of("B"), shortlist, source)
    assert leads_alone(found, "B")
    level = FakeShortlist()
    level.add("runs", "player", [("A", "A"), ("C", "C")])
    tied = ranking("runs", runs_of("A"), level, source)
    assert place_of(tied, "A") == 1 and not leads_alone(tied, "A")  # joint first


def test_the_rankings_receipt_names_the_data_its_rows_were_counted_on():
    shortlist, source = world()
    found = ranking("runs", runs_of("A"), shortlist, source)
    assert found.receipt.data == found.rows[0].fact.receipt.data
    assert found.receipt.data == "a1b2c3d4e5f6a7b8"
