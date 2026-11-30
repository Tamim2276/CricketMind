"""The newsroom's nodes (Days 87-94). Each signs the notebook and returns only the pages
it changed. Every language-model call goes through the cap (Day 94); every number comes
from a tool and is checked before it is shown."""

import dataclasses

from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from cricketmind_v3.application.assurance.faith_check import check_with_receipts
from cricketmind_v3.application.assurance.synthesis import write_report
from cricketmind_v3.application.control.planner import (
    MAX_ACTIVE,
    MAX_PLANS,
    make_plan,
)
from cricketmind_v3.application.control.reader import read_question
from cricketmind_v3.application.control.reviewer import review
from cricketmind_v3.application.control.specialist import run_turn
from cricketmind_v3.application.evidence.tools import RoutedSource, run_number_tool
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.newsroom.state import Job, NewsroomState
from cricketmind_v3.application.operations.budget import (
    MODEL_CALL_CAP,
    SPENT,
    calls_of,
    limited,
)
from cricketmind_v3.domain.answer import NewsroomParts, newsroom_answer
from cricketmind_v3.domain.audiences import infer_audience
from cricketmind_v3.domain.facts import Answer
from cricketmind_v3.domain.faith.gate import MAX_REGENERATIONS, Context, withheld_from
from cricketmind_v3.domain.findings import Finding, latest_findings
from cricketmind_v3.domain.ledger import (
    LedgerFact,
    ProgressLedger,
    SubTask,
    TaskLedger,
    ready_tasks,
)
from cricketmind_v3.domain.premise import PREMISE_AGENT
from cricketmind_v3.domain.premise_check import (
    COMPARISONS,
    comparisons_for,
    premise_finding,
)
from cricketmind_v3.domain.reading import Reading
from cricketmind_v3.domain.registry import fits, lookup
from cricketmind_v3.domain.specialists import ALLOWED_MEASURES, SPECIALISTS
from cricketmind_v3.domain.tools import COUNT

MAX_ROUNDS = 4  # rounds of dispatch for one plan (Table 5)
STALLS_BEFORE_REPLAN = 2  # rounds with nothing new
MAX_QUESTIONS_BACK = 2  # the Orchestrator asks at most twice
MAX_REVIEWER_REPLANS = 1  # the Reviewer may ask once
TRIES = 1 + MAX_REGENERATIONS  # three tries for a finding, as in Version 4
NO_FACT = "no fact for this question was found"  # specialist.py's reason

# who the gate lets say what, and with which tools (C1, Day 89): the specialists, and
# N3, whose test of a judgment is counted by code
ALLOWED = dict(ALLOWED_MEASURES)
ALLOWED[PREMISE_AGENT] = tuple(COMPARISONS)
TOOLS_ALLOWED = {}
for _id, _specialist in SPECIALISTS.items():
    TOOLS_ALLOWED[_id] = _specialist.tools
TOOLS_ALLOWED[PREMISE_AGENT] = (COUNT,)


def given(runtime: Runtime[NewsroomContext]) -> NewsroomContext:
    if runtime.context is None:
        raise ValueError("the newsroom was run without its context (a NewsroomContext)")
    return runtime.context


def sources(context: NewsroomContext) -> RoutedSource:
    return RoutedSource(context.engines, context.perception)


def gate_context(context: NewsroomContext, ledger: list[LedgerFact]) -> Context:
    by_id = {}
    for entry in ledger:
        by_id[entry.id] = entry
    return Context(
        allowed=ALLOWED,
        names=context.gate_names or context.names,
        ledger=by_id,
        tools=TOOLS_ALLOWED,
    )


# the Reader, and asking back (Days 87, 88)


def read(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    context = given(runtime)
    llm = limited(context.llm, state.get("model_calls", 0))
    reading = read_question(
        state["question"],
        llm,
        context.players,
        context.names,
        context.grounds,
        context.teams,
        state.get("clip"),
    )
    return {"visited": ["read"], "reading": reading, "model_calls": calls_of(llm)}


def what_to_ask(reading: Reading) -> str | None:
    """A name several players share, or words that could mean more than one thing."""
    for unsure in reading.unsure:
        names = []
        for candidate in unsure.candidates[:3]:
            names.append(candidate.name)
        return f"Which {unsure.written} do you mean: {', '.join(names)}?"
    for ask in reading.asks:
        text = f'"{ask.written}": {ask.why}.'
        if ask.suggestion:
            text += f" Did you mean {ask.suggestion}?"
        return text
    return None


def ask_back(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    """Only the Orchestrator talks to the user (Day 88): the run pauses on a question and
    resumes on the reply, which is read with the question. At most twice."""
    context = given(runtime)
    asked = state.get("asked", ())
    text = what_to_ask(state["reading"])
    if text is None or not context.ask_back or len(asked) >= MAX_QUESTIONS_BACK:
        return {"visited": ["ask_back"], "reread": False}
    reply = str(interrupt({"ask": text}))
    return {
        "visited": ["ask_back"],
        "asked": (*asked, f"{text} The user: {reply}"),
        "question": f"{state['question']}\nThe user adds: {reply}",
        "reread": True,
    }


def after_asking(state: NewsroomState) -> str:
    if state.get("reread"):
        return "read"
    if state["reading"].kind == "cant_check":
        return "answer"
    return "plan"


# the Orchestrator: plan, schedule (Days 86, 87)


def plan(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    """A plan, or a new one: the model proposes and the code checks; the rules plan
    when the model cannot. The first plan also tests a judgment the question holds."""
    context = given(runtime)
    llm = limited(context.llm, state.get("model_calls", 0))
    before = state.get("task")
    plans_made = 0 if before is None else before.plans_made
    notes = state.get("notes", ())
    task = make_plan(
        state["question"], state["reading"], llm, state.get("clip"), plans_made, notes
    )
    if plans_made:
        task = _renamed(task, f"r{plans_made}.")
    old = state.get("progress") or ProgressLedger()
    progress = ProgressLedger(
        replans=plans_made,
        notes=(*old.notes, f"plan {task.plans_made} by {task.by}: {task.reason}"),
        facts_seen=len(state.get("ledger", [])),
        verified_seen=len(state.get("verified", ())),
    )
    written = {
        "visited": ["plan"],
        "task": task,
        "progress": progress,
        "notes": (),
        "failures": (),
        "model_calls": calls_of(llm),
    }
    if plans_made == 0 and state["reading"].premise is not None:
        written.update(_test_the_judgment(state, context))
    return written


def _renamed(task: TaskLedger, prefix: str) -> TaskLedger:
    """A replan's sub-tasks get new ids, so they are never taken for the old plan's."""
    tasks = []
    for each in task.plan:
        after = []
        for before in each.after:
            after.append(prefix + before)
        tasks.append(dataclasses.replace(each, id=prefix + each.id, after=tuple(after)))
    return dataclasses.replace(task, plan=tuple(tasks))


def _test_the_judgment(state: NewsroomState, context: NewsroomContext) -> dict:
    """Day 76 in v5: code counts the comparison that can test the judgment, and the
    finding goes through the gate. Nobody regenerates it: code wrote it."""
    reading = state["reading"]
    ledger = list(state.get("ledger", []))
    found = []
    answers = []
    for metric in comparisons_for(reading.premise.word):
        if not fits(lookup(metric), reading.subject):
            continue
        result = run_number_tool(
            COUNT, metric, reading.subject, context.engines, PREMISE_AGENT, ledger
        )
        if result.entry is None:
            continue
        if result.new:
            found.append(result.entry)
            ledger.append(result.entry)
        entry = result.entry
        answers.append(
            Answer(metric=entry.metric, subject=entry.subject, fact=entry.fact)
        )
    finding = premise_finding(reading.premise, answers)
    if finding is None:
        return {"ledger": found}
    finding = _pointing_to(finding, ledger)
    wrong, receipts = check_with_receipts(
        finding, sources(context), gate_context(context, ledger)
    )
    written = {"ledger": found, "findings": [finding], "receipts": receipts}
    if not wrong:
        written["verified"] = (*state.get("verified", ()), finding)
    return written


def _pointing_to(finding: Finding, ledger: list[LedgerFact]) -> Finding:
    claims = []
    for claim in finding.claims:
        for entry in ledger:
            if entry.metric == claim.metric and entry.subject == claim.subject:
                claim = dataclasses.replace(claim, fact_id=entry.id)
        claims.append(claim)
    return dataclasses.replace(finding, claims=tuple(claims))


def settled(state: NewsroomState) -> set[str]:
    """Specialists with nothing left to do: verified, withheld, or nothing found."""
    done = set()
    for finding in state.get("verified", ()):
        done.add(finding.agent)
    for each in state.get("withheld", ()):
        done.add(each.agent)
    for who in state.get("found_nothing", ()):
        done.add(who)
    return done


def schedule(state: NewsroomState) -> dict:
    """The progress ledger (Day 87): what is done, who goes back with reasons, what can
    start, whether the work has stalled, and where the run goes next."""
    task = state["task"]
    progress = state["progress"]
    finished = settled(state)
    tries = state.get("tries", {})
    queue = []
    for failure in state.get("failures", ()):
        who = failure.agent
        if who in finished or tries.get(who, 0) >= TRIES or _queued(queue, who):
            continue
        mine = []
        for each in state.get("failures", ()):
            if each.agent == who:
                mine.append(each)
        queue.append(Job(task=_task_of(task, who), failures=tuple(mine)))
    done = []
    for each in task.plan:
        if each.specialist in finished:
            done.append(each.id)
    for each in ready_tasks(task.plan, tuple(done)):
        if each.id not in progress.started and not _queued(queue, each.specialist):
            queue.append(Job(task=each))
    queue = queue[:MAX_ACTIVE]

    stalls = progress.stalls
    facts = len(state.get("ledger", []))
    verified = len(state.get("verified", ()))
    if progress.round > 0:
        if facts > progress.facts_seen or verified > progress.verified_seen:
            stalls = 0
        else:
            stalls += 1
    left = []
    for each in task.plan:
        if each.id not in done:
            left.append(each)

    # stuck: only retries are left to run, and no new sub-task can start
    stuck = True
    for job in queue:
        if not job.failures:
            stuck = False
    written = {"visited": ["schedule"]}
    if not left or not queue:
        written["next"] = "reviewer"
        written["unfinished"] = _left_undone(state, left, "nothing more could start")
    elif stalls >= STALLS_BEFORE_REPLAN and task.plans_made < MAX_PLANS and stuck:
        written["next"] = "plan"
        written["notes"] = ("two rounds found nothing new; unfinished: " + _who(left),)
    elif progress.round >= MAX_ROUNDS:
        written["next"] = "reviewer"
        written["unfinished"] = _left_undone(state, left, "the round budget was spent")
    elif state.get("model_calls", 0) >= MODEL_CALL_CAP:
        written["next"] = "reviewer"
        written["unfinished"] = _left_undone(state, left, SPENT)
    else:
        started = list(progress.started)
        for job in queue:
            if job.task.id not in started:
                started.append(job.task.id)
        written["next"] = "specialists"
        written["queue"] = tuple(queue)
        written["progress"] = dataclasses.replace(
            progress,
            round=progress.round + 1,
            started=tuple(started),
            stalls=stalls,
            facts_seen=facts,
            verified_seen=verified,
        )
        return written
    written["progress"] = dataclasses.replace(progress, stalls=stalls)
    return written


def _queued(queue: list[Job], who: str) -> bool:
    for job in queue:
        if job.task.specialist == who:
            return True
    return False


def _task_of(task: TaskLedger, who: str) -> SubTask:
    for each in task.plan:
        if each.specialist == who:
            return each
    return SubTask(id=f"retry-{who}", specialist=who, goal="fix the last finding")


def _who(tasks: list[SubTask]) -> str:
    names = []
    for each in tasks:
        names.append(f"{each.id} ({each.specialist})")
    return ", ".join(names)


def _left_undone(state: NewsroomState, left: list[SubTask], why: str) -> tuple:
    """What the answer says was not finished (I9): sub-tasks never settled."""
    finished = settled(state)
    lines = list(state.get("unfinished", ()))
    for each in left:
        if each.specialist in finished:
            continue
        line = f"{SPECIALISTS[each.specialist].name} ({each.goal}): {why}"
        if line not in lines:
            lines.append(line)
    return tuple(lines)


def after_scheduling(state: NewsroomState):
    """Day 87: the round's jobs side by side, each a Send to the specialist node."""
    where = state["next"]
    if where != "specialists":
        return where
    left = max(0, MODEL_CALL_CAP - state.get("model_calls", 0))
    share = left // max(1, len(state["queue"]))
    sends = []
    for job in state["queue"]:
        payload = {
            "job": job,
            "question": state["question"],
            "reading": state["reading"],
            "ledger": list(state.get("ledger", [])),
            "clip": state.get("clip"),
            "calls_left": share,
        }
        sends.append(Send("specialist", payload))
    return sends


# the specialists (Days 84, 85, 90-92)


def specialist(payload: dict, runtime: Runtime[NewsroomContext]) -> dict:
    """One specialist's turn, sent by the schedule: its tool calls, then its finding."""
    context = given(runtime)
    job = payload["job"]
    who = SPECIALISTS[job.task.specialist]
    llm = None
    if context.llm is not None:
        llm = limited(context.llm, MODEL_CALL_CAP - payload["calls_left"])
    reading = payload["reading"]
    turn = run_turn(
        who,
        job.task,
        reading.subject,
        payload["question"],
        llm,
        sources(context),
        payload["ledger"],
        voice=context.voices.get(who.id, ""),
        rules=context.rules,
        failures=job.failures,
        shown=dict(reading.shown),
        premise=reading.premise,
        clip=payload["clip"],
    )
    return {
        "visited": [f"specialist:{who.id}"],
        "ledger": list(turn.found),
        "turns": [turn],
        "findings": [turn.finding],
        "tries": {who.id: 1},
        "model_calls": calls_of(llm),
    }


# the Faith gate (Day 89)


def gate(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    """The seven checks on the last try of each specialist that ran this round; C1 also
    checks the ledger. A finding that fails goes back with its reasons, at most twice,
    and is then withheld."""
    context = given(runtime)
    ran = set()
    for job in state.get("queue", ()):
        ran.add(job.task.specialist)
    checks = gate_context(context, state.get("ledger", []))
    verified = list(state.get("verified", ()))
    withheld = list(state.get("withheld", ()))
    nothing = list(state.get("found_nothing", ()))
    tries = state.get("tries", {})
    failures = []
    receipts = {}
    for finding in latest_findings(state.get("findings", [])):
        who = finding.agent
        if who not in ran or who in settled(state):
            continue
        if finding.unreadable == NO_FACT:
            nothing.append(who)
            continue
        wrong, theirs = check_with_receipts(
            finding, sources(context), checks, context.tracing
        )
        receipts.update(theirs)
        if not wrong:
            verified.append(finding)
        elif tries.get(who, 0) >= TRIES:
            withheld.extend(withheld_from(wrong))
        else:
            failures.extend(wrong)
    return {
        "visited": ["gate"],
        "receipts": receipts,
        "failures": tuple(failures),
        "verified": tuple(verified),
        "withheld": tuple(withheld),
        "found_nothing": tuple(nothing),
    }


# the Reviewer, the Writer, the Answer (Days 90, 93)


def plan_order(state: NewsroomState) -> list[Finding]:
    """What passed, in the plan's order; N3's test of a judgment has its own line."""
    ordered = []
    task = state.get("task")
    if task is None:
        return ordered
    for each in task.plan:
        for finding in state.get("verified", ()):
            if finding.agent == each.specialist and finding not in ordered:
                ordered.append(finding)
    return ordered


def reviewer(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    """Day 93: did what passed answer the question? It may ask for one new plan."""
    context = given(runtime)
    llm = limited(context.llm, state.get("model_calls", 0))
    if state.get("model_calls", 0) >= MODEL_CALL_CAP:
        llm = None
    result = review(state["question"], plan_order(state), llm)
    written = {"visited": ["reviewer"], "review": result, "model_calls": calls_of(llm)}
    reviews = state.get("reviews", 0)
    replan = (
        not result.answered
        and reviews < MAX_REVIEWER_REPLANS
        and state["task"].plans_made < MAX_PLANS
    )
    if replan:
        written["next"] = "plan"
        written["reviews"] = reviews + 1
        written["notes"] = (f"the reviewer: unanswered: {result.missing}",)
    else:
        written["next"] = "write"
    return written


def after_review(state: NewsroomState) -> str:
    return state["next"]


def write(state: NewsroomState, runtime: Runtime[NewsroomContext]) -> dict:
    """Day 90: the Writer joins what passed for the audience the question is for."""
    context = given(runtime)
    audience = infer_audience(state["question"], context.audiences)
    llm = limited(context.llm, state.get("model_calls", 0))
    names = context.gate_names or context.names
    report = write_report(
        state["question"], plan_order(state), llm, names, voice=audience.voice
    )
    return {
        "visited": ["write"],
        "audience": audience,
        "report": report,
        "model_calls": calls_of(llm),
    }


def answer(state: NewsroomState) -> dict:
    parts = NewsroomParts(
        reading=state["reading"],
        report=state.get("report"),
        verified=state.get("verified", ()),
        withheld=state.get("withheld", ()),
        receipts=state.get("receipts", {}),
        found_nothing=state.get("found_nothing", ()),
        unfinished=state.get("unfinished", ()),
    )
    return {"visited": ["answer"], "answer": newsroom_answer(parts)}
