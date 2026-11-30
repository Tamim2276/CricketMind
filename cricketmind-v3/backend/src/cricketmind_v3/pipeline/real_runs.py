"""Running the real model on practice questions, after the exam is locked: Version 4's
workflow (Days 67, 78) and the newsroom of Architecture v5 (Days 96, 97).

Each result is written to its file as soon as it exists, and a question already there is
skipped. A newsroom run is also saved after every step (Day 88), so a power cut in the
middle of a question resumes that question. Nothing here scores anything.
"""

import dataclasses
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

from cricketmind_v3.application.assurance.faith_check import check_with_receipts
from cricketmind_v3.application.control.agent_factory import write_finding
from cricketmind_v3.application.control.reader import read_question
from cricketmind_v3.application.evidence.fact_surface import ask_engines
from cricketmind_v3.application.fixed_workflow.build import build_graph
from cricketmind_v3.application.fixed_workflow.context import GraphContext
from cricketmind_v3.application.newsroom.build import build_newsroom, run_config
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.operations.tracing import (
    TracedLLM,
    TracedSource,
    Tracing,
    record_outcome,
)
from cricketmind_v3.domain.faith.gate import MAX_REGENERATIONS, Context
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer, gate_gazetteer
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.domain.readback import read_back
from cricketmind_v3.domain.render import render
from cricketmind_v3.domain.roster import ROSTER
from cricketmind_v3.domain.shot_dna import stub_shot_dna
from cricketmind_v3.infrastructure.checkpoints import (
    close_checkpointer,
    make_checkpointer,
)
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_repo import DuckDBDeliveryRepository
from cricketmind_v3.infrastructure.prompt_files import (
    read_rules,
    read_specialist_voices,
    read_specs,
)
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.players import load_players
from cricketmind_v3.pipeline.teams import load_teams


def live_context(db, llm) -> GraphContext:
    """Everything the graph needs, on the real database. Each question's run gets its own
    cursors: one for N7a and one for the engines (D-082)."""
    players = tuple(load_players(db))
    grounds = tuple(load_grounds(db))
    teams = tuple(load_teams(db))
    team_names = []
    for team in teams:
        team_names.append(team.name)
    ground_names = []
    for ground in grounds:
        ground_names.append(ground.name)
    said = name_list(list(players))
    return GraphContext(
        names=cricket_gazetteer(said),
        gate_names=gate_gazetteer(said, tuple(team_names), tuple(ground_names)),
        llm=llm,
        players=players,
        grounds=grounds,
        teams=teams,
        deliveries=DuckDBDeliveryRepository(db.cursor()),
        engines=engines_on(db.cursor()),
        specs=read_specs(),
        rules=read_rules(),
    )


def read_questions(path: Path) -> list[str]:
    """One question a line; a line starting with # is a note."""
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            questions.append(line)
    return questions


# the practice questions the build and the evaluation gate run (Days 128-129)
PRACTICE = Path(__file__).resolve().parents[4] / "thesis" / "practice"
PRACTICE_FILES = ("day67_questions.txt", "day78_questions.txt")


def practice_questions() -> list[str]:
    questions = []
    for name in PRACTICE_FILES:
        questions.extend(read_questions(PRACTICE / name))
    return questions


def already_done(out: Path) -> set[str]:
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["question"])
    return done


def run_all(
    questions: list[str], out: Path, run_one: Callable[[str], dict], say=print
) -> int:
    """Each question not yet in the file; how many were run this time."""
    done = already_done(out)
    ran = 0
    for question in questions:
        if question in done:
            say(f"already done: {question}")
            continue
        row = run_one(question)
        row["question"] = question
        with open(out, "a", encoding="utf-8") as results:
            results.write(json.dumps(row) + "\n")  # kept before the next one starts
        ran += 1
    return ran


def one_agent(agent: str, question: str, context: GraphContext, say=print) -> dict:
    """Day 67: one agent on one question, with the real model and all seven checks. The
    numbers come as the graph gets them; tries and reasons are all kept."""
    started = time.time()
    reading = read_question(
        question,
        context.llm,
        context.players,
        context.names,
        context.grounds,
        context.teams,
    )
    say(f"\n{question}\n{read_back(reading)}")
    subject = stub_shot_dna(reading.subject, None).subject
    answers = ask_engines(subject, reading.kind, "N8", context.engines)
    answers += ask_engines(subject, reading.kind, "N9", context.engines)
    gate = Context(allowed=ROSTER, names=context.gate_names or context.names)
    tries = []
    failures = ()
    finding = None
    for _ in range(1 + MAX_REGENERATIONS):
        finding = write_finding(
            agent,
            question,
            answers,
            context.llm,
            context.specs.get(agent),
            context.rules,
            failures=failures,
            shown=dict(reading.shown),
            premise=reading.premise,
        )
        wrong, _receipts = check_with_receipts(finding, context.engines, gate)
        failures = tuple(wrong)
        reasons = []
        for failure in wrong:
            reasons.append({"check": failure.check, "reason": failure.reason})
        tries.append({"template": finding.template, "failures": reasons})
        say(f"  try {len(tries)}: {finding.template}")
        for failure in wrong:
            say(f"    {failure.check}: {failure.reason}")
        if not wrong:
            break
    passed = not failures
    row = {
        "read_back": read_back(reading),
        "by": reading.by,
        "kind": reading.kind,
        "numbers_offered": len(answers),
        "tries": tries,
        "passed": passed,
        "seconds": round(time.time() - started, 1),
    }
    if passed:
        row["answer"] = render(finding)
        say(f"  PASSED: {row['answer']}")
    else:
        say("  WITHHELD")
    return row


def whole_graph(question: str, context: GraphContext, say=print) -> dict:
    """Day 78: the whole graph on one question, and what each part did."""
    started = time.time()
    fresh = dataclasses.replace(context)  # the graph never writes to it
    state = build_graph().invoke({"question": question, "clip": None}, context=fresh)
    say(f"\n{question}\n{state['answer']}")
    routing = state.get("routing")
    report = state.get("report")
    withheld = []
    for each in state.get("withheld", ()):
        withheld.append(
            {"agent": each.agent, "checks": each.checks, "reasons": each.reasons}
        )
    tries = []
    for finding in state.get("findings", []):
        tries.append(
            {
                "agent": finding.agent,
                "template": finding.template,
                "unreadable": finding.unreadable,
            }
        )
    return {
        "answer": state["answer"],
        "read_by": state["reading"].by,
        "kind": state["reading"].kind,
        "chosen": list(routing.chosen) if routing is not None else [],
        "how": routing.how if routing is not None else None,
        "routed_by": routing.by if routing is not None else None,
        "checks_run": state.get("checks_run", 0),
        "tries": tries,
        "withheld": withheld,
        "report_by": report.by if report is not None else None,
        "report_note": report.note if report is not None else None,
        "seconds": round(time.time() - started, 1),
    }


# Architecture v5 (Days 96, 97): the newsroom on the real data


def newsroom_context(db, llm, tracer=None, model: str = "") -> NewsroomContext:
    """Everything the newsroom needs, on the real database: the same registers and
    names as Version 4's, the engines as its tools, the specialists' and the audiences'
    voices. Given a tracer, every step is kept as a span (Day 130)."""
    fixed = live_context(db, llm)
    audiences = {}
    for agent, spec in fixed.specs.items():
        if spec.allowed:  # the Explainer is not an audience (Day 90)
            audiences[agent] = spec.voice
    tracing = None
    engines = fixed.engines
    if tracer is not None:
        tracing = Tracing(tracer, model)
        llm = TracedLLM(llm, tracing, model)
        engines = TracedSource(engines, tracing)
    return NewsroomContext(
        llm=llm,
        engines=engines,
        names=fixed.names,
        gate_names=fixed.gate_names,
        players=fixed.players,
        grounds=fixed.grounds,
        teams=fixed.teams,
        voices=read_specialist_voices(),
        audiences=audiences,
        rules=fixed.rules,
        tracing=tracing,
    )


def thread_of(question: str) -> str:
    """The same question always resumes the same saved run."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def newsroom_run(
    question: str, context: NewsroomContext, saved: Path, say=print
) -> dict:
    """Day 96: the newsroom on one question, saved after every step, and what each part
    did: the plan, every tool call, every try, the checks, the cost."""
    started = time.time()
    saver = make_checkpointer(saved)
    graph = build_newsroom(checkpointer=saver, voices=context.voices)
    config = run_config(thread_of(question))
    tracing = context.tracing
    if tracing is None:
        tracing = Tracing()  # records nothing
    try:
        with tracing.question(thread_of(question), question) as root:
            if graph.get_state(config).next:
                state = graph.invoke(None, config, context=context, durability="sync")
            else:
                state = graph.invoke(
                    {"question": question, "clip": None},
                    config,
                    context=context,
                    durability="sync",
                )
            record_outcome(root, state, "__interrupt__" in state)
    finally:
        close_checkpointer(saver)
    say(f"\n{question}\n{state['answer']}")
    task = state.get("task")
    turns = []
    for turn in state.get("turns", []):
        steps = []
        for step in turn.steps:
            steps.append({"tool": step.tool, "metric": step.metric, "said": step.said})
        turns.append(
            {
                "specialist": turn.specialist,
                "task": turn.task,
                "steps": steps,
                "template": turn.finding.template,
                "unreadable": turn.finding.unreadable,
            }
        )
    withheld = []
    for each in state.get("withheld", ()):
        withheld.append({"agent": each.agent, "checks": each.checks})
    verified = []
    for finding in state.get("verified", ()):
        verified.append(finding.agent)
    report = state.get("report")
    return {
        "answer": state["answer"],
        "read_by": state["reading"].by,
        "kind": state["reading"].kind,
        "plan_by": task.by if task is not None else None,
        "plans_made": task.plans_made if task is not None else 0,
        "plan": [each.specialist for each in task.plan] if task is not None else [],
        "rounds": state["progress"].round if "progress" in state else 0,
        "turns": turns,
        "verified": verified,
        "withheld": withheld,
        "found_nothing": list(state.get("found_nothing", ())),
        "unfinished": list(state.get("unfinished", ())),
        "report_by": report.by if report is not None else None,
        "model_calls": state.get("model_calls", 0),
        "seconds": round(time.time() - started, 1),
    }
