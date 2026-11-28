"""The tool layer (Days 82, 83): the code checks a call, runs it, and files what it found.

An agent only ever asks. A call outside the asker's allow-list is refused before it runs;
a number comes only from an engine, and enters the ledger with its receipt (I1, I8).
"""

import dataclasses
from dataclasses import dataclass

from cricketmind_v3.application.ports import FactSource, FilterError
from cricketmind_v3.domain.grounds import Ground, find_grounds
from cricketmind_v3.domain.ledger import (
    LedgerError,
    LedgerFact,
    fact_id,
    file_fact,
    find_fact,
)
from cricketmind_v3.domain.names import Player, find_players
from cricketmind_v3.domain.registry import extra_keys, lookup, missing_keys
from cricketmind_v3.domain.specialists import Specialist
from cricketmind_v3.domain.subject import Subject
from cricketmind_v3.domain.teams import Team, find_teams
from cricketmind_v3.domain.tools import NUMBER_TOOLS, TOOLS, tool_for

LOOKED_UP = 5  # at most this many names come back from one look-up


@dataclass(frozen=True, kw_only=True)
class ToolResult:
    """What one call gave: a fact (or none), and what happened, in words."""

    entry: LedgerFact | None
    said: str  # for the agent and the trace: "found f3a...", "no answer: ..."
    new: bool  # the engine was asked now; False when the ledger had it, or it was refused


def widened(subject: Subject, leave_out: tuple[str, ...]) -> Subject:
    """The subject with some filters left out: to compare with a wider group. Only
    filters can be left out; the code never adds one the question did not have."""
    changes = {}
    for name in leave_out:
        changes[name] = None
    return dataclasses.replace(subject, **changes)


def check_call(
    specialist: Specialist, tool: str | None, metric: str | None, subject: Subject
) -> str | None:
    """Why this call is refused, or None: the allow-list first, then the menu's rules,
    all before anything runs (Day 83)."""
    if tool is None or tool not in TOOLS:
        return f"there is no tool called '{tool}'"
    if tool not in specialist.tools:
        return f"{tool} is not one of your tools: " + ", ".join(specialist.tools)
    if tool not in NUMBER_TOOLS:
        return None
    if metric is None:
        return f"{tool} needs a measure: say which one"
    if metric not in specialist.measures:
        return f"{metric} is not one of your measures: " + ", ".join(
            specialist.measures
        )
    if tool_for(metric) != tool:
        return f"{metric} is computed by {tool_for(metric)}, not {tool}"
    row = lookup(metric)
    missing = missing_keys(row, subject)
    if missing:
        return f"{metric} needs to know: " + ", ".join(missing)
    extra = extra_keys(row, subject)
    if extra:
        return (
            f"{metric} cannot be narrowed by: " + ", ".join(extra) + "; leave them out"
        )
    return None


def run_number_tool(
    tool: str,
    metric: str,
    subject: Subject,
    source: FactSource | None,
    by: str,
    ledger: list[LedgerFact],
    clip: str | None = None,
) -> ToolResult:
    """Count, simulate or perceive: the ledger first (a fact found once is never counted
    again), then the engine, whose answer is filed with its receipt."""
    if tool not in NUMBER_TOOLS:
        raise ValueError(f"{tool} makes no numbers")
    if metric not in TOOLS[tool].metrics:
        return ToolResult(
            entry=None, said=f"{tool} does not compute {metric}", new=False
        )
    known = find_fact(ledger, fact_id(tool, metric, subject, clip))
    if known is not None:
        return ToolResult(
            entry=known, said=f"already in the ledger: {known.id}", new=False
        )
    if source is None:
        return ToolResult(entry=None, said="no engines are running", new=False)
    try:
        fact = source.fact(metric, subject, clip)
    except FilterError as error:
        return ToolResult(entry=None, said=f"refused: {error}", new=True)
    if fact is None:
        return ToolResult(
            entry=None, said="no answer: the engine has nothing to count", new=True
        )
    try:
        entry = file_fact(tool, metric, subject, fact, by, clip)
    except LedgerError as error:
        return ToolResult(entry=None, said=f"refused: {error}", new=True)
    return ToolResult(entry=entry, said=f"found {entry.id}", new=True)


def capability(specialist: Specialist, subject: Subject) -> dict[str, tuple[str, ...]]:
    """Which of its measures fit this question (Day 83, after Day 62's filter): measure ->
    the filters it would have to leave out (none: it fits as asked). A measure missing
    something the question never said is left out: no tool can fill that in."""
    found = {}
    for metric in specialist.measures:
        row = lookup(metric)
        if row is None or missing_keys(row, subject):
            continue
        found[metric] = tuple(extra_keys(row, subject))
    return found


def look_up(
    kind: str,
    written: str,
    players: tuple[Player, ...],
    grounds: tuple[Ground, ...],
    teams: tuple[Team, ...],
) -> tuple[str, ...]:
    """The registers' names for what was written, most played first (Day 58's search):
    kind is "player", "ground" or "team"."""
    if kind == "player":
        found = find_players(written, list(players))
    elif kind == "ground":
        found = find_grounds(written, list(grounds))
    elif kind == "team":
        found = find_teams(written, list(teams))
    else:
        raise ValueError(f"nothing to look up for '{kind}'")
    names = []
    for each in found[:LOOKED_UP]:
        names.append(each.name)
    return tuple(names)


class RoutedSource:
    """The engines for counts and chances; perception for what a clip shows (Day 91).
    The tools and the gate ask the same source, so a clip's number is asked again where
    it was made."""

    def __init__(
        self, engines: FactSource | None, perception: FactSource | None = None
    ) -> None:
        self.engines = engines
        self.perception = perception

    def fact(self, metric: str, subject: Subject, clip_id: str | None = None):
        if clip_id is not None:
            if self.perception is None:
                return None  # no clip tool is running
            return self.perception.fact(metric, subject, clip_id)
        if self.engines is None:
            return None
        return self.engines.fact(metric, subject, None)
