"""The newsroom, wired (Days 87-95): Architecture v5's control flow.

    read -> ask back? -> plan -> schedule -> specialists, side by side -> gate -> schedule
    ... -> reviewer -> (one more plan?) -> write -> answer

Every loop is bounded: questions asked back, plans, rounds, tool calls, tries, and the cap
of model calls (I6). The tools and the specialists are checked when it is built (I2).
"""

import inspect

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from cricketmind_v3.application.control.planner import MAX_PLANS
from cricketmind_v3.application.evidence.engine_source import ENGINE_VERSIONS
from cricketmind_v3.application.newsroom import nodes
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.newsroom.state import NewsroomState
from cricketmind_v3.domain.registry import RegistryError
from cricketmind_v3.domain.render import METRICS
from cricketmind_v3.domain.specialists import SPECIALISTS, check_specialists
from cricketmind_v3.domain.tools import check_tools


def newsroom_supersteps() -> int:
    """The most rounds one question can take (I6, Day 94): reading and asking back, then
    every plan with its rounds, the Reviewer, the Writer and the answer.

    (read + ask back) x (1 + 2 questions back)        6
    plans x (plan + schedule + rounds x 3)            3 x (2 + 4 x 3) = 42
    the Reviewer, at most twice                        2
    the Writer and the answer                          2   -> 52
    """
    reading = 2 * (1 + nodes.MAX_QUESTIONS_BACK)
    one_plan = 2 + nodes.MAX_ROUNDS * 3  # a round: specialists, gate, schedule
    reviews = 1 + nodes.MAX_REVIEWER_REPLANS
    return reading + MAX_PLANS * one_plan + reviews + 2


# LangGraph stops a run after this many steps; the bound, so it never stops early
RECURSION_LIMIT = newsroom_supersteps() + 1


def run_config(thread: str | None = None) -> dict:
    """The config every newsroom run is given: the step limit, and a thread to save to."""
    config = {"recursion_limit": RECURSION_LIMIT}
    if thread is not None:
        config["configurable"] = {"thread_id": thread}
    return config


def check_the_newsroom(voices: dict[str, str] | None = None) -> None:
    """I2 for v5: a tool with no engine or words, or a broken specialist, stops the
    build, not a question. The clip's engine comes with Phase 8, as in Version 4."""
    engines = set(ENGINE_VERSIONS)
    engines.add("N6")
    problems = check_tools(engines, set(METRICS))
    if voices is not None:
        problems.extend(check_specialists(voices))
    if problems:
        raise RegistryError("; ".join(problems))


# each step's span (Day 130): the agents by OpenTelemetry's "invoke_agent" convention
AGENTS = {
    "read": "Reader",
    "plan": "Planner",
    "reviewer": "Reviewer",
    "write": "Writer",
}


def span_of(name: str, given) -> tuple[str, dict]:
    """A step's span name and attributes: an agent's turn, or a step done by code."""
    agent = AGENTS.get(name)
    if name == "specialist":
        agent = SPECIALISTS[given["job"].task.specialist].name
    if agent is None:
        return name, {"cricketmind.step": name}
    attributes = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": agent}
    return f"invoke_agent {agent}", attributes


def traced(name: str, node):
    """The node, inside a span when the run is traced."""
    takes_runtime = "runtime" in inspect.signature(node).parameters

    def run(given, runtime: Runtime[NewsroomContext]):
        tracing = None
        if runtime.context is not None:
            tracing = runtime.context.tracing
        if tracing is None:
            if takes_runtime:
                return node(given, runtime)
            return node(given)
        span_name, attributes = span_of(name, given)
        with tracing.node(span_name, attributes):
            if takes_runtime:
                return node(given, runtime)
            return node(given)

    run.__name__ = name
    return run


def build_newsroom(checkpointer=None, voices: dict[str, str] | None = None):
    check_the_newsroom(voices)
    graph = StateGraph(NewsroomState, context_schema=NewsroomContext)
    graph.add_node("read", traced("read", nodes.read))
    graph.add_node("ask_back", traced("ask_back", nodes.ask_back))
    graph.add_node("plan", traced("plan", nodes.plan))
    graph.add_node("schedule", traced("schedule", nodes.schedule))
    graph.add_node("specialist", traced("specialist", nodes.specialist))
    graph.add_node("gate", traced("gate", nodes.gate))
    graph.add_node("reviewer", traced("reviewer", nodes.reviewer))
    graph.add_node("write", traced("write", nodes.write))
    graph.add_node("answer", traced("answer", nodes.answer))

    graph.add_edge(START, "read")
    graph.add_edge("read", "ask_back")
    graph.add_conditional_edges(
        "ask_back", nodes.after_asking, ["read", "plan", "answer"]
    )
    graph.add_edge("plan", "schedule")
    graph.add_conditional_edges(
        "schedule", nodes.after_scheduling, ["specialist", "plan", "reviewer"]
    )
    graph.add_edge("specialist", "gate")
    graph.add_edge("gate", "schedule")
    graph.add_conditional_edges("reviewer", nodes.after_review, ["plan", "write"])
    graph.add_edge("write", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=checkpointer)
