"""The tools of Architecture v5 (Day 82): every engine as a typed tool, in one registry.

A tool is code. Counting and simulating tools compute menu rows, each with a receipt; the
others look things up and compute nothing. The registry is checked when the graph is
built, so a tool with no engine stops the program at the start, not halfway through a
question (I2).
"""

from dataclasses import dataclass

from cricketmind_v3.domain.registry import CLAIM_TYPES, lookup


@dataclass(frozen=True, kw_only=True)
class Tool:
    name: str  # "count"
    does: str  # what it does, in the words the specialists read
    engine: str | None = None  # "N8": the engines whose menu rows it computes
    metrics: tuple[str, ...] = ()  # those rows' names


def rows_of(engine: str) -> tuple[str, ...]:
    """Every menu row an engine computes: "N8" gives strike_rate, wickets, ..."""
    names = []
    for row in CLAIM_TYPES:
        if row.source.split(".")[0] == engine:
            names.append(row.name)
    return tuple(names)


COUNT = "count"
SIMULATE = "simulate"
PERCEIVE = "perceive"
LOOK_UP = "look_up"
CAPABILITY = "capability"
RETRIEVE_LAWS = "retrieve_laws"

TOOLS: dict[str, Tool] = {
    COUNT: Tool(
        name=COUNT,
        does="counts from past matches (N8): a measure, under the question's filters",
        engine="N8",
        metrics=rows_of("N8"),
    ),
    SIMULATE: Tool(
        name=SIMULATE,
        does="simulates the next balls (N9): a chance, always with its range",
        engine="N9",
        metrics=rows_of("N9"),
    ),
    PERCEIVE: Tool(
        name=PERCEIVE,
        does="measures what a clip shows: the shot and how sure, the posture",
        engine="N6",
        metrics=rows_of("N6"),
    ),
    LOOK_UP: Tool(
        name=LOOK_UP,
        does="finds a player, a ground or a team in the registers",
    ),
    CAPABILITY: Tool(
        name=CAPABILITY,
        does="says which of your measures fit this question",
    ),
    RETRIEVE_LAWS: Tool(
        name=RETRIEVE_LAWS,
        does="finds the words of a Law of Cricket, only with MCC's permission",
    ),
}

# the tools that make numbers: their facts go to the ledger
NUMBER_TOOLS = (COUNT, SIMULATE, PERCEIVE)


def tool_for(metric: str) -> str | None:
    """Which tool computes this menu row, or None."""
    for name in NUMBER_TOOLS:
        if metric in TOOLS[name].metrics:
            return name
    return None


def check_tools(engine_sources: set[str], renderer_metrics: set[str]) -> list[str]:
    """Every problem with the tool registry, one sentence each (I2): a tool that makes
    numbers but has no engine, or a row it computes with no engine or no words."""
    problems = []
    for tool in TOOLS.values():
        if tool.engine is None:
            continue
        if not tool.metrics:
            problems.append(f"{tool.name}: no engine gives it anything to compute")
        for metric in tool.metrics:
            row = lookup(metric)
            if row is None:
                problems.append(f"{tool.name}: {metric} is not on the menu")
                continue
            if row.source not in engine_sources:
                problems.append(f"{tool.name}: no engine provides {row.source}")
            if metric not in renderer_metrics:
                problems.append(f"{tool.name}: the renderer has no words for {metric}")
    return problems
