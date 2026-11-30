"""From the newsroom's notebook to the API's shapes (Days 114, 119): the answer in its
parts, the run's plan and steps, and one live event for each step of the graph. Nothing
here makes a number: every number is rendered by the domain, as in the terminal."""

from cricketmind_v3.api.schemas import (
    AnswerOut,
    ReceiptOut,
    RunOut,
    StepOut,
    SubTaskOut,
)
from cricketmind_v3.domain.answer import (
    NewsroomParts,
    newsroom_answer,
    newsroom_sections,
    specialist_name,
)
from cricketmind_v3.domain.audiences import audience_name


def parts_of(state: dict) -> NewsroomParts:
    return NewsroomParts(
        reading=state["reading"],
        report=state.get("report"),
        verified=state.get("verified", ()),
        withheld=state.get("withheld", ()),
        receipts=state.get("receipts", {}),
        found_nothing=state.get("found_nothing", ()),
        unfinished=state.get("unfinished", ()),
    )


def answer_out(state: dict) -> AnswerOut:
    parts = parts_of(state)
    sections = newsroom_sections(parts)
    receipts = []
    for receipt in sections.receipts:
        receipts.append(
            ReceiptOut(
                engine=receipt.engine,
                version=receipt.version,
                data=receipt.data,
                query=receipt.query,
                value=receipt.value,
                n=receipt.n,
            )
        )
    audience = None
    if state.get("audience") is not None:
        audience = audience_name(state["audience"])
    return AnswerOut(
        read_back=sections.read_back,
        judgment=sections.judgment,
        body=sections.body,
        found_nothing=list(sections.found_nothing),
        withheld=list(sections.withheld),
        unfinished=list(sections.unfinished),
        receipts=receipts,
        audience=audience,
        text=newsroom_answer(parts),
    )


def run_out(state: dict) -> RunOut | None:
    task = state.get("task")
    if task is None:
        return None  # declined before any plan: a question nobody can check
    plan = []
    for each in task.plan:
        plan.append(
            SubTaskOut(
                id=each.id,
                specialist=each.specialist,
                goal=each.goal,
                after=list(each.after),
            )
        )
    steps = []
    for turn in state.get("turns", []):
        for step in turn.steps:
            steps.append(
                StepOut(
                    specialist=turn.specialist,
                    task=turn.task,
                    tool=step.tool,
                    metric=step.metric,
                    said=step.said,
                )
            )
    verified = []
    for finding in state.get("verified", ()):
        verified.append(finding.agent)
    rounds = 0
    if state.get("progress") is not None:
        rounds = state["progress"].round
    return RunOut(
        plan_by=task.by,
        plans_made=task.plans_made,
        plan=plan,
        rounds=rounds,
        steps=steps,
        verified=verified,
        model_calls=state.get("model_calls", 0),
    )


def event_of(node: str, update: dict) -> dict | None:
    """One step of the graph as a live event (Day 119): the plan, each specialist's tool
    calls, the checks, the questions asked back, the replans. None: nothing to show."""
    if update is None:
        return None
    if node == "read":
        return {"type": "reading", "kind": update["reading"].kind}
    if node == "plan":
        task = update["task"]
        tasks = []
        for each in task.plan:
            tasks.append(
                {"id": each.id, "specialist": each.specialist, "goal": each.goal}
            )
        kind = "plan" if task.plans_made == 1 else "replan"
        return {"type": kind, "by": task.by, "reason": task.reason, "tasks": tasks}
    if node == "schedule":
        if update.get("next") == "specialists":
            sent = []
            for job in update.get("queue", ()):
                sent.append(job.task.specialist)
            return {
                "type": "round",
                "round": update["progress"].round,
                "specialists": sent,
            }
        return None
    if node == "specialist":
        turn = update["turns"][0]
        steps = []
        for step in turn.steps:
            steps.append({"tool": step.tool, "metric": step.metric, "said": step.said})
        return {
            "type": "specialist",
            "specialist": turn.specialist,
            "name": specialist_name(turn.specialist),
            "steps": steps,
            "unreadable": turn.finding.unreadable,
        }
    if node == "gate":
        failures = []
        for failure in update.get("failures", ()):
            failures.append(
                {
                    "specialist": failure.agent,
                    "check": failure.check,
                    "reason": failure.reason,
                }
            )
        passed = []
        for finding in update.get("verified", ()):
            passed.append(finding.agent)
        held = []
        for each in update.get("withheld", ()):
            held.append(each.agent)
        return {
            "type": "checks",
            "passed": passed,
            "failures": failures,
            "withheld": held,
        }
    if node == "reviewer":
        review = update["review"]
        return {
            "type": "review",
            "answered": review.answered,
            "missing": review.missing,
        }
    if node == "write":
        return {"type": "report", "by": update["report"].by}
    if node == "answer":
        return {"type": "answered"}
    return None
