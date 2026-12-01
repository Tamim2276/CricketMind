"""Ranks and records (Day 102, D-098): who leads a measure under a cut, where someone
stands, and how many reach a mark.

A ranking is made from facts the engines counted exactly, each with its receipt, for the
players a quick count shortlisted; so a rank can never disagree with a count. The place
itself is a number too, and carries a receipt of the whole ranking (I8).
"""

from dataclasses import dataclass

from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.registry import lookup

# lower is better for these: an economy of 6 beats one of 8
LOWER_IS_BETTER = ("economy", "bowling_strike_rate", "dismissal_rate", "dot_ball_share")
# the measures a ranking can be by, and the least a player needs to be on the list: balls
# faced or bowled, or matches for a team. A claim that sets its own minimum is moved by
# the Umpire's nearby cuts (Day 104)
QUALIFY = {
    "runs": 0,
    "strike_rate": 100,
    "batting_average": 100,
    "wickets": 0,
    "economy": 120,
    "bowling_strike_rate": 120,
    "team_win_share": 10,
}
RANK_ENGINE = "N8.M6"
RANK_VERSION = "1"


def who_of(metric: str) -> str | None:
    """Whom a measure ranks: "player", "bowler" or "team"; None if it cannot be ranked."""
    if metric not in QUALIFY:
        return None
    row = lookup(metric)
    for field in ("player", "bowler", "team"):
        if field in row.required_keys:
            return field
    return None


@dataclass(frozen=True, kw_only=True)
class Ranked:
    who: str  # a register id or a team's name, as the engines were asked
    name: str  # as the reader sees it: "V Kohli"
    fact: Fact  # the engine's exact count, with its receipt


@dataclass(frozen=True, kw_only=True)
class Ranking:
    metric: str
    who: str  # "player", "bowler" or "team"
    qualify: int
    rows: tuple[Ranked, ...]  # best first
    receipt: Receipt  # of the ranking as a whole: its query and how many were ranked


def best_first(metric: str, rows: list[Ranked]) -> tuple[Ranked, ...]:
    """The rows in order, best first; a tie in the order of their names."""
    lower = metric in LOWER_IS_BETTER
    ordered = list(rows)
    ordered.sort(key=_by_name)
    ordered.sort(key=_by_value, reverse=not lower)  # a stable sort keeps names in order
    return tuple(ordered)


def _by_name(row: Ranked) -> str:
    return row.name


def _by_value(row: Ranked) -> float:
    return row.fact.value


def better(metric: str, one: float, other: float) -> bool:
    if metric in LOWER_IS_BETTER:
        return one < other
    return one > other


def place_of(ranking: Ranking, who: str) -> int | None:
    """1 + how many are strictly better; tied players share a place. None: not ranked."""
    return place_in(ranking.metric, ranking.rows, who)


def place_in(metric: str, rows: tuple[Ranked, ...], who: str) -> int | None:
    mine = None
    for row in rows:
        if row.who == who or row.name == who:
            mine = row
    if mine is None:
        return None
    ahead = 0
    for row in rows:
        if better(metric, row.fact.value, mine.fact.value):
            ahead += 1
    return ahead + 1


def leads_alone(ranking: Ranking, who: str) -> bool:
    """First, with nobody level: only then does a report say "leads"."""
    if place_of(ranking, who) != 1:
        return False
    return len(at_place(ranking, 1)) == 1


def at_place(ranking: Ranking, place: int) -> list[Ranked]:
    found = []
    for row in ranking.rows:
        if place_of(ranking, row.who) == place:
            found.append(row)
    return found


def how_many_reach(ranking: Ranking, mark: float, over: bool = True) -> list[Ranked]:
    """Everyone on the list at or past a mark (at or under it, for an UNDER claim)."""
    found = []
    for row in ranking.rows:
        if (over and row.fact.value >= mark) or (not over and row.fact.value <= mark):
            found.append(row)
    return found
