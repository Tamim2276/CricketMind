"""Day 134: claim watch, in a made-up world. A saved claim is reviewed again on newer data;
a changed verdict becomes a notice naming the match since which it changed."""

import dataclasses
from types import SimpleNamespace

from cricketmind_v3.application.operations.claim_watch import (
    SavedClaim,
    data_of,
    notice_as_data,
    notice_from_data,
    saved_as_data,
    saved_from_data,
    watch,
)
from cricketmind_v3.application.ports import FakeMatchIndex, FakeShortlist, FilterError
from cricketmind_v3.domain.claim_review import (
    OVER,
    RANK,
    ClaimToReview,
    claim_as_data,
    claim_from_data,
    written_number,
)
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.matches import MatchInfo, match_name
from cricketmind_v3.domain.receipts import UNNAMED, Receipt
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import OVERTURNED, STANDS, UMPIRES_CALL
from tests.world5 import engines

X = CricketSubject(player="X", match_format="T20")


def before(day: str) -> CricketSubject:
    return CricketSubject(player="X", match_format="T20", before=day)


def rate(value: float) -> Fact:
    return Fact(value=value, n=400)


def over_160() -> ClaimToReview:
    return ClaimToReview(
        id="k1",
        words="X's T20 strike rate is over 160",
        metric="strike_rate",
        kind=OVER,
        subject=X,
        number=written_number("160"),
    )


def saved(verdict=STANDS, until="2026-10-11") -> SavedClaim:
    return SavedClaim(
        id="r1-k1",
        review="r1",
        claim=over_160(),
        verdict=verdict,
        value=165.9,
        data="old-data",
        until=until,
    )


def match(match_id: str, day: str) -> MatchInfo:
    return MatchInfo(
        match_id=match_id,
        date=day,
        team1="Pakistan",
        team2="Sri Lanka",
        competition=None,
        gender="male",
        match_type="T20",
    )


def newer_matches() -> FakeMatchIndex:
    index = FakeMatchIndex()
    index.add(match("1", "2026-10-11"), ("X",))
    index.add(match("2", "2026-10-15"), ("Y",))  # X did not play
    index.add(match("3", "2026-10-20"), ("X",))
    return index


def test_a_claim_is_kept_and_read_back_the_same():
    claim = ClaimToReview(
        id="k2",
        words="X is third on the list",
        metric="runs",
        kind=RANK,
        subject=CricketSubject(competition="Indian Premier League", season="2025"),
        rank=3,
        said_on="2025-06-01",
    )
    assert claim_from_data(claim_as_data(claim)) == claim
    assert claim_from_data(claim_as_data(over_160())) == over_160()
    assert saved_from_data(saved_as_data(saved())) == saved()


def test_a_planted_match_flips_a_saved_claim_and_names_it():
    source = engines(
        ("strike_rate", X, rate(150.0)),  # now: under 160
        (
            "strike_rate",
            before("2026-10-16"),
            rate(165.9),
        ),  # after the 15th: still over
        ("strike_rate", before("2026-10-21"), rate(150.0)),  # after the 20th: under
    )
    updated, notices = watch([saved()], source, None, newer_matches(), "new-data")
    assert updated[0].verdict == OVERTURNED and updated[0].value == 150.0
    assert updated[0].data == "new-data" and updated[0].until == "2026-10-20"
    (notice,) = notices
    assert notice.since.match_id == "3"  # the 20th's match, which X played
    assert notice.text == (
        '"X\'s T20 strike rate is over 160": Overturned since '
        "Pakistan v Sri Lanka, 20 October 2026 (it was Stands)."
    )
    assert notice_from_data(notice_as_data(notice)) == notice


def test_an_unchanged_verdict_makes_no_notice():
    source = engines(("strike_rate", X, rate(170.0)))
    updated, notices = watch([saved()], source, None, newer_matches(), "new-data")
    assert updated[0].verdict == STANDS and notices == []


def test_a_change_that_is_not_a_turn_names_no_match():
    claim = ClaimToReview(
        id="k1",
        words="X's T20 strike rate since 2024 is over 160",
        metric="strike_rate",
        kind=OVER,
        subject=CricketSubject(player="X", match_format="T20", since="2024"),
        number=written_number("160"),
    )
    old = SavedClaim(
        id="r1-k1",
        review="r1",
        claim=claim,
        verdict=STANDS,
        value=165.0,
        data="old-data",
        until="2026-10-11",
    )
    since = CricketSubject(player="X", match_format="T20", since="2024")
    rows = [("strike_rate", since, rate(165.0))]
    for year in (
        "2023",
        "2025",
        "2022",
        "2026",
    ):  # still right, but only on its own cut
        moved = CricketSubject(player="X", match_format="T20", since=year)
        rows.append(("strike_rate", moved, rate(150.0)))
    rows.append(("strike_rate", X, rate(150.0)))
    updated, notices = watch([old], engines(*rows), None, newer_matches(), "new-data")
    assert updated[0].verdict == UMPIRES_CALL
    assert notices[0].since is None
    assert notices[0].text.endswith(
        "now Umpire's call (it was Stands), on the newer data."
    )


def test_a_match_name():
    ipl = MatchInfo(
        match_id="9",
        date="2026-05-27",
        team1="Rajasthan Royals",
        team2="Sunrisers Hyderabad",
        competition="Indian Premier League",
        gender="male",
        match_type="T20",
    )
    assert match_name(ipl) == (
        "Rajasthan Royals v Sunrisers Hyderabad, Indian Premier League, 27 May 2026"
    )


# Found by the Phase 6B review (2026-12-01)


def ipl_match(match_id: str, day: str, one: str, two: str) -> MatchInfo:
    return MatchInfo(
        match_id=match_id,
        date=day,
        team1=one,
        team2=two,
        competition="Indian Premier League",
        gender="male",
        match_type="T20",
    )


def test_a_rank_turned_by_another_players_match_names_that_match():
    """Kohli did not play on the day Pooran passed him: Pooran's match is named, the
    only IPL match that day, never a County Championship game that sorts first."""
    kohli = CricketSubject(
        player="V Kohli", competition="Indian Premier League", match_format="T20"
    )
    claim = ClaimToReview(
        id="k1",
        words="Kohli has the most IPL runs",
        metric="runs",
        kind=RANK,
        subject=kohli,
        rank=1,
    )
    shortlist = FakeShortlist()
    shortlist.add("runs", "player", [("ba607b88", "V Kohli"), ("3241e3fd", "N Pooran")])
    rows = []
    for day, pooran in ((None, 8100.0), ("2025-04-04", 7900.0), ("2025-04-05", 8100.0)):
        for key, runs in (("ba607b88", 8000.0), ("3241e3fd", pooran)):
            cut = CricketSubject(
                player=key,
                competition="Indian Premier League",
                match_format="T20",
                before=day,
            )
            rows.append(("runs", cut, Fact(value=runs, n=6000)))
    index = FakeMatchIndex()
    county = MatchInfo(
        match_id="1",
        date="2025-04-04",
        team1="Essex",
        team2="Surrey",
        competition="County Championship",
        gender="male",
        match_type="MDM",
    )
    index.add(county, ("A Cook",))
    index.add(ipl_match("2", "2025-04-04", "Lucknow Super Giants", "Mumbai Indians"))
    old = SavedClaim(
        id="r1-k1",
        review="r1",
        claim=claim,
        verdict=STANDS,
        value=None,
        data="old",
        until="2025-04-03",
    )
    updated, notices = watch([old], engines(*rows), shortlist, index, "new")
    assert updated[0].verdict == OVERTURNED
    assert notices[0].since.match_id == "2"
    assert "Lucknow Super Giants v Mumbai Indians" in notices[0].text


def test_a_match_added_late_is_never_blamed_on_a_new_one():
    """A match dated before the old data's last day came in late and turned the claim:
    no new match turned it, so none is named."""
    index = FakeMatchIndex()
    index.add(match("1", "2026-10-09"), ("X",))  # came in late
    index.add(match("2", "2026-10-11"), ("Y",))
    index.add(match("3", "2026-10-12"), ("Z",))  # X did not play
    source = engines(
        ("strike_rate", X, rate(150.0)),
        ("strike_rate", before("2026-10-12"), rate(150.0)),
        ("strike_rate", before("2026-10-13"), rate(150.0)),
    )
    _, notices = watch([saved()], source, None, index, "new-data")
    assert notices[0].since is None
    assert notices[0].text.endswith("on the newer data.")


def test_a_claim_about_old_years_is_never_blamed_on_a_new_match():
    """Before 2020: a match of 2026 is outside its window, whatever the day."""
    old_years = CricketSubject(player="X", match_format="T20", before="2020")
    claim = ClaimToReview(
        id="k1",
        words="Before 2020, X's T20 strike rate was over 160",
        metric="strike_rate",
        kind=OVER,
        subject=old_years,
        number=written_number("160"),
    )
    old = SavedClaim(
        id="r1-k1",
        review="r1",
        claim=claim,
        verdict=STANDS,
        value=161.0,
        data="old",
        until="2026-10-11",
    )
    source = engines(
        ("strike_rate", old_years, rate(158.0)),  # an old scorecard corrected
        ("strike_rate", before("2026-10-21"), rate(140.0)),
    )
    _, notices = watch([old], source, None, newer_matches(), "new-data")
    assert notices[0].since is None


class SharedNames(FakeMatchIndex):
    def matches_on(self, day, player=None, team=None):
        if player is not None:
            raise FilterError(f"3 players are called {player}: say which one")
        return super().matches_on(day, player, team)


def test_a_shared_name_never_stops_the_watch():
    index = SharedNames()
    for found in newer_matches().rows:
        index.add(*found)
    source = engines(
        ("strike_rate", X, rate(150.0)),
        ("strike_rate", before("2026-10-16"), rate(165.9)),
        ("strike_rate", before("2026-10-21"), rate(150.0)),
    )
    updated, notices = watch([saved()], source, None, index, "new-data")
    assert updated[0].verdict == OVERTURNED
    assert notices[0].since is None  # which match cannot be told


def test_the_data_a_review_counted_on_is_never_unnamed():
    named = Receipt(
        data="a1b2c3d4",
        engine="N8.M1",
        version="1",
        query="q",
        value=1.0,
        n=1,
        interval=None,
    )
    unnamed = dataclasses.replace(named, data=UNNAMED, engine="N8.M6")
    verdict = SimpleNamespace(measured=SimpleNamespace(receipts=(unnamed, named)))
    assert data_of([verdict]) == "a1b2c3d4"
