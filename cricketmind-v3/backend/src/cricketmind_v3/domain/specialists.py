"""The eight specialists of Architecture v5 (Days 83, 85): each one is defined by what it
can find out, and by its allow-list: the tools it may call and the measures it may say.

C1 checks every claim against the measures here; the tool layer refuses any call outside
the tools here, before it runs. A prompt file can change how a specialist sounds, never
what it may do.
"""

from dataclasses import dataclass

from cricketmind_v3.domain.registry import lookup
from cricketmind_v3.domain.tools import (
    CAPABILITY,
    COUNT,
    LOOK_UP,
    PERCEIVE,
    RETRIEVE_LAWS,
    SIMULATE,
    TOOLS,
    tool_for,
)


@dataclass(frozen=True, kw_only=True)
class Specialist:
    id: str  # "batting"
    name: str  # "Batting Analyst"
    finds: str  # what it can find out, for the Orchestrator
    tools: tuple[str, ...]  # its allow-list of tools
    measures: tuple[str, ...]  # the menu rows it may say


BATTING = "batting"
BOWLING = "bowling"
FORECASTER = "forecaster"
VENUE = "venue"
TEAM_MATCH = "team_match"
WORKLOAD = "workload"
VIDEO = "video"
KNOWLEDGE = "knowledge"

SPECIALISTS: dict[str, Specialist] = {
    BATTING: Specialist(
        id=BATTING,
        name="Batting Analyst",
        finds="a batter's record under any filters, against the average batter, and "
        "one shot against another when shots are known",
        tools=(COUNT, LOOK_UP, CAPABILITY),
        measures=(
            "strike_rate",
            "dismissal_rate",
            "runs",
            "batting_average",
            "boundary_share",
            "dot_ball_share",
            "sr_vs_average",
            "sr_difference",
        ),
    ),
    BOWLING: Specialist(
        id=BOWLING,
        name="Bowling Analyst",
        finds="a bowler's record, and a batter against a bowler",
        tools=(COUNT, LOOK_UP, CAPABILITY),
        measures=("wickets", "economy", "bowling_strike_rate"),
    ),
    FORECASTER: Specialist(
        id=FORECASTER,
        name="Forecaster",
        finds="the chance of a dismissal within the next balls, and a what-if between "
        "two bowlers",
        tools=(SIMULATE, LOOK_UP, CAPABILITY),
        measures=("p_dismissal_within_k", "matchup_difference"),
    ),
    VENUE: Specialist(
        id=VENUE,
        name="Venue Analyst",
        finds="how a ground plays: first-innings scores, chasing, pace and spin wickets",
        tools=(COUNT, LOOK_UP, CAPABILITY),
        measures=(
            "venue_first_innings_avg",
            "venue_chasing_win_share",
            "venue_wicket_share",
        ),
    ),
    TEAM_MATCH: Specialist(
        id=TEAM_MATCH,
        name="Team and Match Analyst",
        finds="results, margins and win shares, and DRS reviews",
        tools=(COUNT, LOOK_UP, CAPABILITY),
        measures=(
            "team_win_share",
            "match_won_by_runs",
            "match_won_by_wickets",
            "review_overturn_rate",
        ),
    ),
    WORKLOAD: Specialist(
        id=WORKLOAD,
        name="Workload Monitor",
        finds="a bowler's recent load as a flag, never an injury chance",
        tools=(COUNT, CAPABILITY),
        measures=("workload_ratio_flag",),
    ),
    VIDEO: Specialist(
        id=VIDEO,
        name="Video Analyst",
        finds="what a clip shows: the shot and how sure, and the body's posture; only "
        "for a question about a clip",
        tools=(PERCEIVE, CAPABILITY),
        measures=("weight_transfer",),
    ),
    KNOWLEDGE: Specialist(
        id=KNOWLEDGE,
        name="Knowledge Agent",
        finds="the rules and terms of cricket, in words, with no numbers",
        tools=(RETRIEVE_LAWS,),
        measures=(),
    ),
}

# who may say what, for C1: each specialist's measures
ALLOWED_MEASURES: dict[str, tuple[str, ...]] = {}
for _id, _specialist in SPECIALISTS.items():
    ALLOWED_MEASURES[_id] = _specialist.measures

# the three parts of every specialist's prompt file, in this order (Day 85)
VOICE_PARTS = ("What you find out:", "How you sound:", "What you never say:")


def check_specialists(voices: dict[str, str]) -> list[str]:
    """Every problem with the specialists, one sentence each (Day 85): a tool that does
    not exist, a measure off the menu or computed by none of its tools, a measure
    with no tool, or a prompt file that is missing a part. Empty list: all is well."""
    problems = []
    for specialist in SPECIALISTS.values():
        who = specialist.id
        for tool in specialist.tools:
            if tool not in TOOLS:
                problems.append(f"{who}: no tool called {tool}")
        for metric in specialist.measures:
            if lookup(metric) is None:
                problems.append(f"{who}: {metric} is not on the menu")
                continue
            made_by = tool_for(metric)
            if made_by is None or made_by not in specialist.tools:
                problems.append(f"{who}: none of its tools computes {metric}")
        voice = voices.get(who)
        if voice is None:
            problems.append(f"{who}: no prompt file")
            continue
        at = -1
        for part in VOICE_PARTS:
            found = voice.find(part)
            if found <= at:
                problems.append(f"{who}: its prompt file lacks '{part}', in order")
            at = max(at, found)
    if SPECIALISTS[KNOWLEDGE].measures:
        problems.append("knowledge: it explains in words, so it may have no measures")
    return problems
