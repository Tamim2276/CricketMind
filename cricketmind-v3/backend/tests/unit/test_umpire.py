"""Days 103-107: the Umpire. The made-up example of the design document: "Since 2019, X
averages over 60 in ODI chases" is right (61.2) but only on its own cut: Umpire's call,
and "over 50" is fairer. Plus Overturned, Stands, Can't review, a rank, and a claim true
when it was said and not now. Every number is made up."""

import dataclasses

from cricketmind_v3.application.assurance.umpire import review_claim
from cricketmind_v3.application.ports import FakeShortlist
from cricketmind_v3.domain.claim_review import (
    OVER,
    RANK,
    VALUE,
    ClaimToReview,
    written_number,
)
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import (
    CANT_REVIEW,
    OVERTURNED,
    STANDS,
    UMPIRES_CALL,
    fairer_line,
    nearby_cuts,
    point_holds,
    robustness,
    step_for,
    verdict,
)
from tests.world5 import engines

CHASES = CricketSubject(player="X", match_format="ODI", innings=2, since="2019")


def cut(**changes) -> CricketSubject:
    return dataclasses.replace(CHASES, **changes)


def average(value: float) -> Fact:
    return Fact(value=value, n=40)


def the_documents_world(own: float = 61.2):
    return engines(
        ("batting_average", CHASES, average(own)),
        ("batting_average", cut(since="2018"), average(49.0)),
        ("batting_average", cut(since="2020"), average(52.3)),
        ("batting_average", cut(since="2017"), average(48.0)),
        ("batting_average", cut(since="2021"), average(55.0)),
        ("batting_average", cut(since=None), average(47.0)),
        ("batting_average", cut(innings=None), average(44.0)),
    )


def claim(kind=OVER, number="60", **fields) -> ClaimToReview:
    return ClaimToReview(
        id="k1",
        words="Since 2019, X averages over 60 in ODI chases",
        metric="batting_average",
        kind=kind,
        subject=fields.pop("subject", CHASES),
        number=written_number(number) if number else None,
        **fields,
    )


def test_the_nearby_cuts_of_the_example():
    labels = []
    for each in nearby_cuts(claim()):
        labels.append((each.label, each.weight))
    assert labels == [
        ("from 2018", 1.0),
        ("from 2020", 1.0),
        ("from 2017", 0.5),
        ("from 2021", 0.5),
        ("any start", 0.5),
        ("any innings", 0.5),
    ]


def test_right_but_only_on_its_own_cut_is_umpires_call():
    found = review_claim(claim(), the_documents_world(), None)
    assert found.verdict == UMPIRES_CALL
    assert found.measured.value == 61.2
    assert found.share == 0.0
    assert found.breaking.label == "from 2018"  # the nearest cut that breaks it
    assert found.fairer == "over 50"
    for _, measured, _ in found.cuts:
        assert measured.receipts  # every count it judged by has its receipt


def test_a_robust_claim_stands():
    found = review_claim(claim(number="40"), the_documents_world(), None)
    assert found.verdict == STANDS and found.share == 1.0


def test_a_wrong_number_is_overturned():
    found = review_claim(
        claim(kind=VALUE, number="52"), the_documents_world(own=47.3), None
    )
    assert found.verdict == OVERTURNED


def test_a_claim_true_when_said_and_not_now_is_overturned_since_then():
    then = dataclasses.replace(CHASES, before="2023-01-01")
    source = the_documents_world(own=55.0)
    source.add(
        "batting_average",
        then,
        engines(("batting_average", then, average(62.0))).facts[
            ("batting_average", then, None)
        ],
    )
    found = review_claim(claim(said_on="2023-01-01"), source, None)
    assert found.verdict == OVERTURNED
    assert found.true_then is True


def test_cant_review_says_why():
    old = review_claim(
        claim(subject=cut(since=None, before="1999")), the_documents_world(), None
    )
    assert old.verdict == CANT_REVIEW and "before our data begins" in old.reason
    shots = review_claim(claim(subject=cut(shot="Pull")), the_documents_world(), None)
    assert shots.verdict == CANT_REVIEW and "which shot" in shots.reason
    nothing = review_claim(
        claim(subject=cut(player="Nobody")), the_documents_world(), None
    )
    assert (
        nothing.verdict == CANT_REVIEW
        and nothing.reason == "nothing to count for this cut"
    )


def test_a_rank_claim():
    shortlist = FakeShortlist()
    shortlist.add("runs", "player", [("A", "A"), ("B", "B")])
    a = CricketSubject(player="A", match_format="T20")
    b = CricketSubject(player="B", match_format="T20")
    source = engines(
        ("runs", a, Fact(value=4000.0, n=3000)), ("runs", b, Fact(value=3500.0, n=2800))
    )
    most = ClaimToReview(
        id="k1",
        words="A has the most T20 runs",
        metric="runs",
        kind=RANK,
        subject=a,
        rank=1,
    )
    assert review_claim(most, source, shortlist).verdict == STANDS
    wrong = dataclasses.replace(most, subject=b, words="B has the most T20 runs")
    assert review_claim(wrong, source, shortlist).verdict == OVERTURNED


def test_the_rules_alone():
    assert verdict(None, None) == CANT_REVIEW
    assert verdict(False, 1.0) == OVERTURNED
    assert verdict(True, None) == STANDS  # nothing to move: it stands as asked
    assert verdict(True, 0.49) == UMPIRES_CALL
    assert point_holds(claim(number="50+"), 50.0) is True
    assert (
        point_holds(claim(number="50"), 50.0) is False
    )  # "over 50" means more than 50
    assert robustness([]) is None
    assert step_for(60) == 10 and step_for(135) == 50 and step_for(4000) == 1000


def test_no_fairer_line_when_none_holds():
    assert fairer_line(claim(), [(1.0, 10.0)]) is None
