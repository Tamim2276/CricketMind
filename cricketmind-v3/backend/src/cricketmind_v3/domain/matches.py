"""A match, as the products name it (Days 134-140): who played, where in the calendar,
in which competition. A notice says "since Pakistan v Sri Lanka, 20 October 2026"."""

import datetime
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MatchInfo:
    match_id: str
    date: str  # "2026-10-20"
    team1: str
    team2: str
    competition: str | None  # "Indian Premier League", or None for a series match
    gender: str  # "male" or "female"
    match_type: str  # "T20", "IT20", "ODI"...


def day_after(day: str) -> str:
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()


def match_name(match: MatchInfo) -> str:
    """'Pakistan v Sri Lanka, 20 October 2026', with the competition when it has one."""
    when = datetime.date.fromisoformat(match.date)
    day = f"{when.day} {when.strftime('%B')} {when.year}"
    name = f"{match.team1} v {match.team2}"
    if match.competition:
        name += f", {match.competition}"
    return f"{name}, {day}"
