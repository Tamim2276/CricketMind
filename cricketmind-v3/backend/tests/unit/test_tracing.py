"""Day 130: tracing an agent. One question's trace, read step by step. The fake world of
tests/world5.py: every number made up, the model scripted."""

import dataclasses

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from cricketmind_v3.application.newsroom import nodes
from cricketmind_v3.application.newsroom.build import build_newsroom, run_config
from cricketmind_v3.application.operations.tracing import (
    TracedLLM,
    TracedSource,
    Tracing,
)
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.local_traces import (
    JsonLinesExporter,
    read_spans,
    trace_tree,
)
from tests.world import reading
from tests.world5 import (
    AHEAD,
    CHANCE,
    KOHLI,
    QUESTION,
    RATE,
    RULES,
    VOICES,
    call,
    done,
    engines,
    newsroom_context,
    newsroom_model,
    planned,
    task,
    words,
)

MODEL = "qwen2.5:7b"


def batting_model():
    return newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                words("Kohli returns {c1}."),
            ]
        }
    )


def traced_run(llm, source, exporter, question=QUESTION, saver=None, ask_back=False):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = Tracing(provider.get_tracer("cricketmind"), MODEL)
    context = dataclasses.replace(
        newsroom_context(llm, source, ask_back=ask_back),
        llm=TracedLLM(llm, tracing, MODEL),
        engines=TracedSource(source, tracing),
        tracing=tracing,
    )
    with tracing.question("job-1", question):
        build_newsroom(checkpointer=saver, voices=VOICES).invoke(
            {"question": question, "clip": None}, run_config("job-1"), context=context
        )
    return provider


def by_name(spans) -> dict:
    found = {}
    for span in spans:
        found.setdefault(span.name, []).append(span)
    return found


def test_every_step_of_a_question_is_a_span_in_one_trace():
    exporter = InMemorySpanExporter()
    traced_run(batting_model(), engines(("strike_rate", KOHLI, RATE)), exporter)
    spans = exporter.get_finished_spans()
    names = by_name(spans)
    root = names["invoke_agent CricketMind"][0]
    for name in (
        "invoke_agent Reader",
        "invoke_agent Planner",
        "invoke_agent Batting Analyst",
        "execute_tool count",
        f"chat {MODEL}",
        "gate",
        "check C1",
        "check C7",
        "invoke_agent Reviewer",
        "invoke_agent Writer",
        "answer",
    ):
        assert name in names, name
    traces = set()
    for span in spans:
        traces.add(span.context.trace_id)
    assert traces == {root.context.trace_id}  # one question, one trace
    analyst = names["invoke_agent Batting Analyst"][0]
    assert analyst.parent.span_id == root.context.span_id
    assert analyst.attributes["gen_ai.operation.name"] == "invoke_agent"
    tool = names["execute_tool count"][0]
    assert tool.parent.span_id == analyst.context.span_id  # called by the analyst
    assert tool.attributes["gen_ai.tool.name"] == "count"
    assert tool.attributes["cricketmind.metric"] == "strike_rate"
    assert tool.attributes["cricketmind.found"] is True
    gate = names["gate"][0]
    checks = 0
    for span in spans:
        if span.name.startswith("check C"):
            checks += 1
            assert span.parent.span_id == gate.context.span_id
            assert span.attributes["cricketmind.check.passed"] is True
    assert checks == 7
    chat = names[f"chat {MODEL}"][0]
    assert chat.attributes["gen_ai.request.model"] == MODEL
    assert root.attributes["gen_ai.conversation.id"] == "job-1"


def test_no_prompt_and_no_reply_is_written_into_a_trace():
    exporter = InMemorySpanExporter()
    traced_run(batting_model(), engines(("strike_rate", KOHLI, RATE)), exporter)
    secrets = [RULES[:60], VOICES["batting"][:60], "Kohli returns"]
    for span in exporter.get_finished_spans():
        for value in span.attributes.values():
            for secret in secrets:
                assert secret not in str(value), span.name


def test_a_question_asked_back_pauses_without_an_error(tmp_path):
    llm = newsroom_model(
        {
            "Forecaster": [
                call("simulate", "p_dismissal_within_k"),
                done(),
                words("{c1}."),
            ]
        },
        plans=[planned(task("t1", "forecaster"))],
        reads=[reading(kind="prediction")],
    )
    exporter = InMemorySpanExporter()
    traced_run(
        llm,
        engines(("p_dismissal_within_k", AHEAD, CHANCE)),
        exporter,
        question="What's the chance Kohli is out in the next over in T20s?",
        saver=FileSaver(tmp_path / "runs.pkl"),
        ask_back=True,
    )
    asked = by_name(exporter.get_finished_spans())["ask_back"][0]
    assert asked.attributes["cricketmind.paused"] is True
    assert asked.status.status_code.name != "ERROR"


def test_a_step_that_crashes_is_marked_as_an_error(monkeypatch):
    def broken(state, runtime):
        raise RuntimeError("a bug in the reviewer")

    monkeypatch.setattr(nodes, "reviewer", broken)
    exporter = InMemorySpanExporter()
    try:
        traced_run(batting_model(), engines(("strike_rate", KOHLI, RATE)), exporter)
    except RuntimeError:
        pass
    reviewer = by_name(exporter.get_finished_spans())["invoke_agent Reviewer"][0]
    assert reviewer.status.status_code.name == "ERROR"


def test_one_questions_trace_read_step_by_step(tmp_path):
    exporter = JsonLinesExporter(tmp_path / "traces")
    traced_run(batting_model(), engines(("strike_rate", KOHLI, RATE)), exporter)
    rows = read_spans(tmp_path / "traces")
    lines = trace_tree(rows, rows[0]["trace"][:8])
    assert lines[0].startswith("invoke_agent CricketMind")
    assert lines[1].startswith("  invoke_agent Reader")
    found = False
    for number, line in enumerate(lines):
        if line.startswith("  invoke_agent Batting Analyst"):
            found = True
            below = "\n".join(lines[number + 1 : number + 4])
            assert "    execute_tool count" in below
            assert "metric=strike_rate" in below and "found=True" in below
    assert found
    assert "    check C5" in "\n".join(lines)


def test_without_a_tracer_nothing_is_recorded_and_nothing_changes():
    tracing = Tracing()  # no tracer: a no-op
    with tracing.question("q", "Kohli?") as span:
        assert not span.is_recording()
