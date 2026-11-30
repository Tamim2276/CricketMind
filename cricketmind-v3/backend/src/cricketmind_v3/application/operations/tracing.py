"""Tracing an agent (Day 130): one trace for each question, with a span for every agent's
turn, every model call, every tool call and every check.

The names follow OpenTelemetry's conventions for AI agents (still in development, so they
may change): "invoke_agent Batting Analyst", "chat qwen2.5:7b", "execute_tool count", with
gen_ai.* attributes. The application uses only OpenTelemetry's API: given no tracer,
every span is a no-op. No prompt and no model reply is ever written into a trace; only
names, counts, outcomes and times.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from cricketmind_v3.domain.tools import tool_for

SYSTEM = "CricketMind"


class Tracing:
    """One question's spans. Each run gets its own (its root is the question)."""

    def __init__(self, tracer=None, model: str = "") -> None:
        if tracer is None:
            tracer = trace.NoOpTracer()
        self.tracer = tracer
        self.model = model
        self.root = None  # the question's span, as a context, while it runs

    @contextmanager
    def question(self, question_id: str, question: str) -> Iterator[Span]:
        """The root: everything the newsroom does for this question goes under it."""
        attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": SYSTEM,
            "gen_ai.conversation.id": question_id,
            "cricketmind.question": question,
        }
        with self.tracer.start_as_current_span(
            f"invoke_agent {SYSTEM}", attributes=attributes
        ) as span:
            self.root = trace.set_span_in_context(span)
            try:
                yield span
            finally:
                self.root = None

    @contextmanager
    def node(self, name: str, attributes: dict) -> Iterator[Span]:
        """A step of the graph, always under the question, on whatever thread it runs.
        A question asked back pauses the graph by raising: that is no error."""
        with self.tracer.start_as_current_span(
            name,
            context=self.root,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield span
            except Exception as problem:
                if type(problem).__name__ == "GraphInterrupt":
                    span.set_attribute("cricketmind.paused", True)
                else:
                    span.record_exception(problem)
                    span.set_status(Status(StatusCode.ERROR, type(problem).__name__))
                raise

    def span(self, name: str, attributes: dict):
        """A span under whatever span is running on this thread."""
        return self.tracer.start_as_current_span(name, attributes=attributes)


def record_outcome(span: Span, state: dict, asking: bool) -> None:
    """How the run went, on its root span, for the monitor (Day 131): numbers only."""
    regenerated = 0
    for tries in state.get("tries", {}).values():
        if tries > 1:
            regenerated += tries - 1  # a finding sent back and written again
    replans = 0
    task = state.get("task")
    if task is not None and task.plans_made > 1:
        replans = task.plans_made - 1
    span.set_attribute("cricketmind.withheld", len(state.get("withheld", ())))
    span.set_attribute("cricketmind.verified", len(state.get("verified", ())))
    span.set_attribute("cricketmind.regenerated", regenerated)
    span.set_attribute("cricketmind.replans", replans)
    span.set_attribute("cricketmind.asking", asking)
    span.set_attribute("cricketmind.model_calls", state.get("model_calls", 0))
    span.set_attribute("cricketmind.unfinished", len(state.get("unfinished", ())))


class TracedLLM:
    """A language model whose every call is a span: which form, how long, did it fit.
    It decides nothing: it passes each call on."""

    def __init__(self, llm, tracing: Tracing, model: str) -> None:
        self.llm = llm
        self.tracing = tracing
        self.model = model

    def answer(self, system: str, prompt: str, shape):
        attributes = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "ollama",
            "gen_ai.request.model": self.model,
            "cricketmind.form": shape.__name__,
        }
        with self.tracing.span(f"chat {self.model}", attributes):
            return self.llm.answer(system, prompt, shape)


class TracedSource:
    """The engines, with every fact asked for as a tool-call span."""

    def __init__(self, source, tracing: Tracing) -> None:
        self.source = source
        self.tracing = tracing

    def fact(self, metric: str, subject, clip_id: str | None = None):
        tool = tool_for(metric) or "engine"
        attributes = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "cricketmind.metric": metric,
        }
        with self.tracing.span(f"execute_tool {tool}", attributes) as span:
            found = self.source.fact(metric, subject, clip_id)
            span.set_attribute("cricketmind.found", found is not None)
            if found is not None and found.n is not None:
                span.set_attribute("cricketmind.n", found.n)
            return found

    def __getattr__(self, name: str):
        return getattr(self.source, name)  # anything else, as the engines have it
