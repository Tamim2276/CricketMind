"""The Umpire at work (Days 103-107, D-098): it counts a claim on its own cut and on
every nearby cut, and decides the verdict. Every count comes from the engines, with its
receipt; the model is never asked. The Faith Check judges CricketMind's own words; the
Umpire judges other people's numbers. Both are code (I10, I13)."""

import dataclasses
from dataclasses import dataclass

from cricketmind_v3.application.evidence.ranks import first_to, ranking
from cricketmind_v3.application.ports import FactSource, FilterError, Shortlist
from cricketmind_v3.domain.claim_review import (
    FIRST,
    MORE_THAN,
    ONLY,
    OVER,
    RANK,
    UNDER,
    ClaimToReview,
)
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.ranks import QUALIFY, how_many_reach, place_of, who_of
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.registry import extra_keys, lookup, missing_keys
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import (
    CANT_REVIEW,
    OVERTURNED,
    Cut,
    as_of,
    fairer_line,
    fairer_place,
    nearby_cuts,
    nearest_break,
    point_holds,
    robustness,
    verdict,
)


@dataclass(frozen=True, kw_only=True)
class Measured:
    """What one cut counted: the value or the place, and the receipts behind it."""

    value: float | None = None
    place: int | None = None
    other: float | None = None  # the other side of a comparison
    reached: int | None = None  # how many reach the mark (ONLY)
    receipts: tuple[Receipt, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ClaimVerdict:
    claim: ClaimToReview
    verdict: str  # one of the four
    measured: Measured | None  # on the claim's own cut
    share: float | None  # robustness: the weighted share of nearby cuts that hold
    cuts: tuple[tuple[Cut, Measured, bool], ...]  # every nearby cut judged
    breaking: Cut | None  # the nearest cut where the point fails
    fairer: str | None  # the strongest form that Stands, in words
    true_then: bool | None  # was it right on the day it was said?
    reason: str = ""  # why it could not be reviewed


def _cant(claim: ClaimToReview, why: str) -> ClaimVerdict:
    return ClaimVerdict(
        claim=claim,
        verdict=CANT_REVIEW,
        measured=None,
        share=None,
        cuts=(),
        breaking=None,
        fairer=None,
        true_then=None,
        reason=why,
    )


def coverage_problem(claim: ClaimToReview, data_begins: str) -> str | None:
    """Day 103: a cut that needs data CricketMind does not hold."""
    subject = claim.subject
    if subject.shot is not None or subject.other_shot is not None:
        return "which shot was played is not in the ball-by-ball records of old matches"
    before = subject.before
    if before is not None and before[:4] <= data_begins[:4]:
        return f"the claim is about matches before our data begins ({data_begins[:4]})"
    row = lookup(claim.metric)
    if claim.kind in (RANK, FIRST, ONLY) and who_of(claim.metric) is None:
        return f"no ranking or record is kept for {claim.metric.replace('_', ' ')}"
    if claim.kind not in (RANK, FIRST, ONLY):
        missing = missing_keys(row, subject)
        if missing:
            return "the claim does not say " + ", ".join(missing)
        extra = extra_keys(row, subject)
        if extra:
            return (
                f"{claim.metric.replace('_', ' ')} cannot be narrowed by "
                + ", ".join(extra)
            )
    return None


def measure(
    claim: ClaimToReview,
    subject: CricketSubject,
    source: FactSource,
    shortlist: Shortlist | None,
    qualify: int | None = None,
) -> Measured:
    """Count the claim's point on one cut."""
    if claim.kind in (RANK, ONLY):
        if shortlist is None:
            return Measured()
        found = ranking(claim.metric, subject, shortlist, source, qualify)
        if found is None:
            return Measured()
        receipts = [found.receipt]
        for row in found.rows:
            if row.fact.receipt is not None:
                receipts.append(row.fact.receipt)
        who = getattr(subject, found.who)
        if claim.kind == RANK:
            return Measured(place=place_of(found, who), receipts=tuple(receipts))
        reached = how_many_reach(found, claim.number.value if claim.number else 0.0)
        mine = 0
        for row in reached:
            if row.who == who or row.name == who:
                mine = 1
        return Measured(reached=len(reached) if mine else 0, receipts=tuple(receipts))
    if claim.kind == FIRST:
        if shortlist is None or claim.number is None:
            return Measured()
        who = who_of(claim.metric)
        reached = first_to(claim.metric, subject, claim.number.value, shortlist)
        place = None
        for number, (key, name, _) in enumerate(reached, start=1):
            if getattr(subject, who) in (key, name):
                place = number
        return Measured(place=place)
    fact = _fact(source, claim.metric, subject)
    if fact is None:
        return Measured()
    receipts = [fact.receipt] if fact.receipt is not None else []
    other = None
    if claim.kind == MORE_THAN and claim.other is not None:
        other_fact = _fact(source, claim.metric, _same_cut(claim.other, subject))
        if other_fact is not None:
            other = other_fact.value
            if other_fact.receipt is not None:
                receipts.append(other_fact.receipt)
    return Measured(value=fact.value, other=other, receipts=tuple(receipts))


def _fact(source: FactSource, metric: str, subject: CricketSubject) -> Fact | None:
    try:
        return source.fact(metric, subject)
    except FilterError:
        return None


def _same_cut(other: CricketSubject, cut: CricketSubject) -> CricketSubject:
    """The other side of a comparison, under the same dates and filters as this cut."""
    who = {"player": None, "bowler": None, "team": None}
    for field in ("player", "bowler", "team"):
        if getattr(other, field) is not None:
            who[field] = getattr(other, field)
    return dataclasses.replace(cut, **who)


def _holds(claim: ClaimToReview, measured: Measured) -> bool | None:
    return point_holds(
        claim, measured.value, measured.place, measured.other, measured.reached
    )


def review_claim(
    claim: ClaimToReview,
    source: FactSource,
    shortlist: Shortlist | None,
    data_begins: str = "2003",
    keep: tuple[str, ...] = (),
) -> ClaimVerdict:
    """The whole review of one claim: its own cut, the nearby cuts, the verdict, the
    fairer version, and the day it was said. `keep`: fields never moved (Day 136)."""
    problem = coverage_problem(claim, data_begins)
    if problem is not None:
        return _cant(claim, problem)
    qualify = QUALIFY.get(claim.metric) if claim.kind in (RANK, ONLY) else None
    own = measure(claim, claim.subject, source, shortlist, qualify)
    right = _holds(claim, own)
    if right is None:
        return _cant(claim, "nothing to count for this cut")
    judged = []
    for cut in nearby_cuts(claim, qualify, keep):
        counted = measure(claim, cut.subject, source, shortlist, cut.qualify or qualify)
        holds = _holds(claim, counted)
        if holds is not None:
            judged.append((cut, counted, holds))
    held = []
    for cut, _, holds in judged:
        held.append((cut, holds))
    share = robustness(held)
    decided = verdict(right, share)
    true_then = None
    if claim.said_on is not None:
        then = measure(
            claim, as_of(claim.subject, claim.said_on), source, shortlist, qualify
        )
        true_then = _holds(claim, then)
        if true_then and not right:
            decided = OVERTURNED  # it was true when said, and is not now
    return ClaimVerdict(
        claim=claim,
        verdict=decided,
        measured=own,
        share=share,
        cuts=tuple(judged),
        breaking=nearest_break(held),
        fairer=_fairer(claim, own, judged),
        true_then=true_then,
    )


def _fairer(
    claim: ClaimToReview, own: Measured, judged: list[tuple[Cut, Measured, bool]]
) -> str | None:
    """Day 106: the strongest form of the claim that Stands, in words."""
    if claim.kind in (OVER, UNDER):
        values = [(1.0, own.value)]
        for cut, counted, _ in judged:
            if counted.value is not None:
                values.append((cut.weight, counted.value))
        line = fairer_line(claim, values)
        if line is None:
            return None
        word = "over" if claim.kind == OVER else "under"
        return f"{word} {line:g}"
    if claim.kind == RANK:
        places = [(1.0, own.place)]
        for cut, counted, _ in judged:
            if counted.place is not None:
                places.append((cut.weight, counted.place))
        place = fairer_place(places)
        if place is None or place == claim.rank:
            return None
        return f"among the top {place}"
    if claim.kind == MORE_THAN:
        return "about the same"
    return None
