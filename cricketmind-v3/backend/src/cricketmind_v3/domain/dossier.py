"""The Dossier's research, part 1 (Day 135, D-098): what makes a fact worth telling.

A fixture is saved: the two sides, the ground, the day, the competition. For each player
of the other side, code cuts the player's record (by phase, against pace or spin, at
the ground, batting first or second, recent form) and ranks each cut by how far it
differs from the player's own usual, in standard errors:

    z = (the cut's value - the usual value) / (the spread of one ball of the usual / the
        square root of the cut's balls)

The standard error is the one a cut would have if it were just the usual, seen on fewer
balls: so a cut on 12 balls needs a far bigger difference to stand out than one on 400.
A cut under the floor (C3's: 30 balls) is never a candidate at all. Every number here is
for ranking only; a number shown comes from the engines, with its receipt (Day 136).
"""

import dataclasses
import math
from dataclasses import dataclass, field

from cricketmind_v3.domain.balls import Ball, bowlers_wicket, faced, legal
from cricketmind_v3.domain.claim_review import (
    OVER,
    UNDER,
    ClaimToReview,
    written_number,
)
from cricketmind_v3.domain.faith.c3_evidence import FLOORS
from cricketmind_v3.domain.grounds import find_grounds
from cricketmind_v3.domain.measures import outs_and_faced
from cricketmind_v3.domain.subject import CricketSubject

FLOOR = FLOORS["balls"]  # a cut on fewer balls is never a candidate
BATTER = "batter"
BOWLER = "bowler"
ALL = "all"  # a player's record: from all of the player's T20 matches
LEAGUE = "league"  # or from this competition only
SCOPES = (ALL, LEAGUE)
BATTER_MEASURES = ("strike_rate", "dismissal_rate")
BOWLER_MEASURES = ("economy", "bowling_strike_rate")
# a player's usual: the last three seasons before the fixture's, and that one (Day 136):
# recent enough to matter, and a window the Umpire can move a season either way
WINDOW = 3
# the places a number is written with when it becomes a line to test (as rendered)
PLACES = {"strike_rate": 1, "dismissal_rate": 3, "economy": 2, "bowling_strike_rate": 1}


@dataclass(frozen=True, kw_only=True)
class Fixture:
    """A match to prepare for: typed in, because the data holds only matches played."""

    id: str  # "fx1a2b3c4d5e"
    mine: str  # the user's side ("" for a fan: both sides are studied)
    other: str  # the side to study
    ground: str  # "Shere Bangla National Stadium, Mirpur"
    date: str  # "2027-01-10"
    competition: str  # "Bangladesh Premier League"
    gender: str = "male"
    scope: str = ALL  # each player's record from all T20 matches, or the league's only
    # squads typed in at the start of a season (auctions and drafts change every side)
    squads: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f"a player's record is from {' or '.join(SCOPES)}")
        if len(self.date) != 10 or self.date[4] != "-":
            raise ValueError("the fixture's day is YYYY-MM-DD")


@dataclass(frozen=True, kw_only=True)
class Spread:
    """What code counted on one cut, to rank it: never shown."""

    value: float  # in the measure's own unit: a strike rate, a share, an economy
    n: int  # balls faced (a batter) or legal balls bowled (a bowler)
    sd: float  # the spread of one ball, in the same unit


@dataclass(frozen=True, kw_only=True)
class Candidate:
    """One cut of one player's record, and how surprising it is."""

    player: str  # as the reader sees the player; the subject may use a register id
    role: str  # batter or bowler
    label: str  # "against spin", "in the powerplay", "at Mirpur", "since 2026"
    metric: str  # "strike_rate"
    subject: CricketSubject  # the cut, as the engines are asked it
    usual: CricketSubject  # the player's usual: the same record with no cut
    value: float
    usual_value: float
    n: int
    z: float  # how far from the usual, in standard errors; the sign says which way
    against: str = ""  # a matchup's other player, as the reader sees that player

    @property
    def id(self) -> str:
        return f"{self.player} | {self.label} | {self.metric}"


def _mean_and_sd(values: list[tuple[float, int]]) -> tuple[float, float, int]:
    """The mean and spread of numbers given with how often each came."""
    count = 0
    total = 0.0
    for value, times in values:
        count += times
        total += value * times
    if count == 0:
        return 0.0, 0.0, 0
    mean = total / count
    squares = 0.0
    for value, times in values:
        squares += (value - mean) ** 2 * times
    return mean, math.sqrt(squares / count), count


def spread_of(metric: str, counts: dict[Ball, int]) -> Spread | None:
    """A cut's value and the spread of one ball, by the engines' own counting rules."""
    outcomes = []
    if metric == "strike_rate":
        for ball, times in counts.items():
            if faced(ball):
                outcomes.append((100.0 * ball.runs_batter, times))
    elif metric == "dismissal_rate":
        # as the engine counts: an out on a wide too, over the balls faced
        outs, balls_faced = outs_and_faced(counts)
        if balls_faced == 0:
            return None
        share = outs / balls_faced
        return Spread(
            value=share, n=balls_faced, sd=math.sqrt(max(0.0, share * (1 - share)))
        )
    elif metric == "economy":
        conceded = []
        legal_balls = 0
        for ball, times in counts.items():
            conceded.append(
                (6.0 * (ball.runs_batter + ball.wides + ball.noballs), times)
            )
            if legal(ball):
                legal_balls += times
        mean, sd, deliveries = _mean_and_sd(conceded)
        if legal_balls == 0:
            return None
        # runs per legal ball: the extra deliveries' runs count, as in the economy
        return Spread(value=mean * deliveries / legal_balls, n=legal_balls, sd=sd)
    elif metric == "bowling_strike_rate":
        taken = 0
        legal_balls = 0
        for ball, times in counts.items():
            if legal(ball):
                legal_balls += times
            if bowlers_wicket(ball):
                taken += times
        if legal_balls == 0 or taken == 0:
            return None
        share = taken / legal_balls  # ranked on the chance of a wicket on a ball
        return Spread(
            value=legal_balls / taken,
            n=legal_balls,
            sd=math.sqrt(share * (1 - share)) / share**2,  # the delta method
        )
    else:
        return None
    mean, sd, count = _mean_and_sd(outcomes)
    if count == 0:
        return None
    return Spread(value=mean, n=count, sd=sd)


def z_score(cut: Spread, usual: Spread) -> float | None:
    """How far the cut is from the usual, in standard errors; None under the floor."""
    if cut.n < FLOOR or usual.sd == 0:
        return None
    return (cut.value - usual.value) / (usual.sd / math.sqrt(cut.n))


def by_surprise(candidate: Candidate) -> float:
    return -abs(candidate.z)


def ranked(candidates: list[Candidate]) -> list[Candidate]:
    """The most surprising first; ties keep the order they came in."""
    return sorted(candidates, key=by_surprise)


def usual_cut(player: str, role: str, fixture: Fixture) -> CricketSubject:
    """The usual: every T20 ball of the player's, or the league's, in men's or women's
    cricket."""
    since = str(int(fixture.date[:4]) - WINDOW)
    fields = {"match_format": "T20", "gender": fixture.gender, "since": since}
    if role == BATTER:
        fields["player"] = player
    else:
        fields["bowler"] = player
    if fixture.scope == LEAGUE:
        fields["competition"] = fixture.competition
    return CricketSubject(**fields)


def cuts_of(
    role: str, usual: CricketSubject, fixture: Fixture
) -> list[tuple[str, CricketSubject]]:
    """The cuts a coach would ask about, each with its label."""
    changes = [
        ("in the powerplay", {"phase": "powerplay"}),
        ("in the middle overs", {"phase": "middle"}),
        ("at the death", {"phase": "death"}),
    ]
    if role == BATTER:
        changes.append(("against pace", {"bowler_type": "pace"}))
        changes.append(("against spin", {"bowler_type": "spin"}))
    else:
        changes.append(("to left-handers", {"batting_hand": "left"}))
        changes.append(("to right-handers", {"batting_hand": "right"}))
    changes.append(
        ("batting first" if role == BATTER else "bowling first", {"innings": 1})
    )
    changes.append(("chasing" if role == BATTER else "defending", {"innings": 2}))
    changes.append((f"at {fixture.ground}", {"venue": fixture.ground}))
    # no digits in a label: a sentence may not type a number (C5); the window is in the
    # receipt
    changes.append(("recently", {"since": str(int(fixture.date[:4]) - 1)}))
    found = []
    for label, change in changes:
        found.append((label, dataclasses.replace(usual, **change)))
    return found


# which way is worse for the player: a slower batter, or one who gets out more; a
# bowler who goes for more, or takes wickets less often
HIGHER_IS_WORSE = ("dismissal_rate", "economy", "bowling_strike_rate")


def weaker(candidate: Candidate) -> bool:
    """Does this cut show the player at less than the usual?"""
    if candidate.metric in HIGHER_IS_WORSE:
        return candidate.z > 0
    return candidate.z < 0


def defining(candidate: Candidate) -> tuple[str, ...]:
    """The fields that make the cut what it is: never moved by the Umpire (Day 136)."""
    found = []
    for item in dataclasses.fields(candidate.subject):
        if getattr(candidate.subject, item.name) != getattr(candidate.usual, item.name):
            found.append(item.name)
    return tuple(found)


def as_claim(candidate: Candidate, claim_id: str = "k1") -> ClaimToReview:
    """The fact as a claim for the Umpire: this cut is under (or over) the usual, the
    usual written as the dossier shows it. Its nearby cuts ask if the difference holds
    when the seasons move."""
    line = f"{candidate.usual_value:.{PLACES[candidate.metric]}f}"
    kind = OVER
    word = "over"
    if candidate.value < candidate.usual_value:
        kind = UNDER
        word = "under"
    measure = candidate.metric.replace("_", " ")
    return ClaimToReview(
        id=claim_id,
        words=f"{candidate.player}'s {measure} {candidate.label} is {word} {line}",
        metric=candidate.metric,
        kind=kind,
        subject=candidate.subject,
        number=written_number(line),
    )


def ground_named(typed: str, grounds) -> str:
    """The register's name for a typed ground, which the engines count by: a name the
    matches used, or else the ground the words find, most played first (Day 137)."""
    wanted = typed.strip().lower()
    for ground in grounds:
        for name in (ground.name, *ground.other_names):
            if name.lower() == wanted:
                return ground.name
    found = find_grounds(typed.split(",")[0], list(grounds))
    if found:
        return found[0].name
    return typed
