"""The Umpire's rules (Days 103-107, D-098): code that judges a claim someone else made.

Day 103, the verdict: is the claim's point right on its own cut, within the precision of
the number as written? Day 104, the nearby cuts: the claim's cut with its dates moved a
season or two, each filter dropped in turn, the minimum to qualify halved and doubled,
each weighted by how close it is (after Wu et al.'s query perturbation). Day 105,
robustness: the weighted share of nearby cuts in which the point still holds; Stands at
or above the line, Umpire's call below it. Day 106, the fairer version: the strongest form
of the claim that Stands (Asudeh et al.'s most supported statement). Day 107, as of when:
true when it was said and not now is Overturned, since then.

Nothing here asks a model; the verdict is code (I13).
"""

import dataclasses
import math
from dataclasses import dataclass

from cricketmind_v3.domain.claim_review import (
    FIRST,
    MORE_THAN,
    ONLY,
    OVER,
    RANK,
    UNDER,
    VALUE,
    ClaimToReview,
    within,
)
from cricketmind_v3.domain.ranks import better
from cricketmind_v3.domain.registry import lookup, missing_keys
from cricketmind_v3.domain.subject import CricketSubject

STANDS = "stands"
OVERTURNED = "overturned"
UMPIRES_CALL = "umpires_call"
CANT_REVIEW = "cant_review"
VERDICTS = (STANDS, OVERTURNED, UMPIRES_CALL, CANT_REVIEW)

# the line between Stands and Umpire's call: a design value (L-093), set on practice
# claims only (Day 112) and then frozen before CricClaims is opened
LINE = 0.5
NEAR = 1.0  # the weight of a cut one season away
FAR = 0.5  # two seasons away, a filter dropped, the minimum halved or doubled
MAX_CUTS = 40  # the nearby cuts of one claim (Table 5)

# filters a nearby cut may drop; the format and men's or women's never: they change what
# the claim is about, not how widely it looks
DROPPABLE = (
    "opposition",
    "venue",
    "innings",
    "phase",
    "bowler_type",
    "batting_hand",
    "season",
)


@dataclass(frozen=True, kw_only=True)
class Cut:
    """One nearby cut of a claim."""

    label: str  # "from 2018", "any innings", "at least 60 balls"
    subject: CricketSubject
    weight: float
    qualify: int | None = None  # for a rank: the minimum to be on the list


def point_holds(
    claim: ClaimToReview,
    value: float | None,
    place: int | None = None,
    other: float | None = None,
    reached: int | None = None,
) -> bool | None:
    """Is the claim's point right, given what was counted? None: nothing to judge by."""
    kind = claim.kind
    if kind == VALUE:
        return None if value is None else within(claim.number, value)
    if kind == OVER:
        if value is None:
            return None
        if claim.number.text.strip().endswith("+"):
            return value >= claim.number.value  # "50+": at least 50
        return value > claim.number.value
    if kind == UNDER:
        return None if value is None else value < claim.number.value
    if kind == RANK:
        return None if place is None else place == claim.rank
    if kind == MORE_THAN:
        if value is None or other is None:
            return None
        return better(claim.metric, value, other)
    if kind == FIRST:
        return None if place is None else place == 1
    if kind == ONLY:
        return None if reached is None else reached == 1
    return None


def _year(text: str | None) -> int | None:
    if text is None:
        return None
    return int(text[:4])


def nearby_cuts(
    claim: ClaimToReview, qualify: int | None = None, keep: tuple[str, ...] = ()
) -> list[Cut]:
    """The cuts a careful reader would also try, each different from the claim's own.
    A field in `keep` is what the claim is about, and is never moved or dropped: "a
    strike rate against spin" without "against spin" is only the usual (Day 136)."""
    subject = claim.subject
    cuts = []
    for field, word in (("since", "from"), ("before", "up to")):
        year = _year(getattr(subject, field))
        if year is None or field in keep:
            continue
        for step, weight in ((-1, NEAR), (1, NEAR), (-2, FAR), (2, FAR)):
            moved = dataclasses.replace(subject, **{field: str(year + step)})
            shown = year + step if field == "since" else year + step - 1
            cuts.append(Cut(label=f"{word} {shown}", subject=moved, weight=weight))
        dropped = dataclasses.replace(subject, **{field: None})
        label = "any start" if field == "since" else "to the end of the data"
        cuts.append(Cut(label=label, subject=dropped, weight=FAR))
    row = lookup(claim.metric)
    for field in DROPPABLE:
        if getattr(subject, field) is None or field in row.required_keys:
            continue
        if field in keep:
            continue
        dropped = dataclasses.replace(subject, **{field: None})
        if missing_keys(row, dropped):
            continue
        cuts.append(
            Cut(label=f"any {field.replace('_', ' ')}", subject=dropped, weight=FAR)
        )
    if claim.kind in (RANK, ONLY) and qualify:
        for factor, word in ((0.5, "half"), (2, "double")):
            changed = max(1, int(qualify * factor))
            cuts.append(
                Cut(
                    label=f"{word} the minimum ({changed})",
                    subject=subject,
                    weight=FAR,
                    qualify=changed,
                )
            )
    return cuts[:MAX_CUTS]


def robustness(held: list[tuple[Cut, bool]]) -> float | None:
    """The weighted share of nearby cuts in which the point still holds; None: no cut
    could be judged, so nothing moved."""
    total = 0.0
    holding = 0.0
    for cut, holds in held:
        total += cut.weight
        if holds:
            holding += cut.weight
    if total == 0:
        return None
    return holding / total


def nearest_break(held: list[tuple[Cut, bool]]) -> Cut | None:
    """The closest cut in which the point fails: the one to show the reader."""
    best = None
    for cut, holds in held:
        if not holds and (best is None or cut.weight > best.weight):
            best = cut
    return best


def verdict(right: bool | None, share: float | None) -> str:
    """Right and robust: Stands. Right but fragile: Umpire's call. Wrong: Overturned.
    Nothing to judge by: Can't review."""
    if right is None:
        return CANT_REVIEW
    if not right:
        return OVERTURNED
    if share is None or share >= LINE:
        return STANDS
    return UMPIRES_CALL


def step_for(value: float) -> float:
    """A round step for a fairer line: 10 near 60, 50 near 135, 1000 near 4000."""
    if value <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(value))
    if value / power < 2.5:
        return power / 2
    return power


def fairer_line(
    claim: ClaimToReview, values: list[tuple[float, float]]
) -> float | None:
    """For an OVER or UNDER claim: the strongest round line that holds in at least the
    line's share of all cuts (the claim's own counts with weight 1). `values` is
    (weight, value) for the claim's own cut and every nearby one."""
    if claim.kind not in (OVER, UNDER) or not values:
        return None
    step = step_for(claim.number.value)
    total = 0.0
    for weight, _ in values:
        total += weight
    candidates = []
    for _, value in values:
        if claim.kind == OVER:
            candidates.append(math.floor(value / step) * step)
        else:
            candidates.append(math.ceil(value / step) * step)
    candidates.sort(reverse=claim.kind == OVER)
    for line in candidates:
        held = 0.0
        for weight, value in values:
            if (claim.kind == OVER and value > line) or (
                claim.kind == UNDER and value < line
            ):
                held += weight
        if held / total >= LINE:
            return line
    return None


def fairer_place(values: list[tuple[float, int]]) -> int | None:
    """For a RANK claim: the place reached in at least the line's share of the cuts,
    'among the top N'. `values` is (weight, place)."""
    if not values:
        return None
    total = 0.0
    for weight, _ in values:
        total += weight
    places = []
    for _, place in values:
        places.append(place)
    places.sort()
    for place in places:
        held = 0.0
        for weight, other in values:
            if other <= place:
                held += weight
        if held / total >= LINE:
            return place
    return places[-1]


def first_day(text: str) -> str:
    """The first day a date names: "2020" -> "2020-01-01", "2020-06" -> "2020-06-01"."""
    if len(text) == 4:
        return text + "-01-01"
    if len(text) == 7:
        return text + "-01"
    return text


def as_of(subject: CricketSubject, day: str) -> CricketSubject:
    """The claim's cut as it stood on a day: nothing from that day on. A cut that ends
    earlier keeps its own end: "in 2019" said in 2023 is still about 2019."""
    if subject.before is not None and first_day(subject.before) <= first_day(day):
        return subject
    return dataclasses.replace(subject, before=day)


def counts_on(subject: CricketSubject, day: str) -> bool:
    """Would a match on this day be counted in the cut? Its own dates say."""
    if subject.date is not None and subject.date != day:
        return False
    if subject.since is not None and first_day(day) < first_day(subject.since):
        return False
    ended = subject.before is not None and first_day(day) >= first_day(subject.before)
    return not ended
