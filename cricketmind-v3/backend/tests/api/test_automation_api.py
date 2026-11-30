"""Days 126-127 in the API: the scheduler starts and stops with the app; one model run at
a time, whoever asks; a question asked back resumes on the snapshot it began on."""

import time

from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.sqlite_reports import ReportStore
from tests.api.test_api import NEXT_OVER, batting_model, until_settled
from tests.world import reading
from tests.world5 import (
    AHEAD,
    CHANCE,
    KOHLI,
    QUESTION,
    RATE,
    call,
    done,
    engines,
    newsroom_context,
    newsroom_model,
    planned,
    task,
    words,
)


class FakeScheduler:
    def __init__(self) -> None:
        self.calls = []

    def start(self) -> None:
        self.calls.append("start")

    def shutdown(self, wait: bool = True) -> None:
        self.calls.append("shutdown")


def container_of(tmp_path, llm, source, live="A") -> Container:
    saver = FileSaver(tmp_path / "runs.pkl")
    asked_for = []
    state = {"live": live}

    def make_context(snapshot_id: str = ""):
        asked_for.append(snapshot_id)
        return newsroom_context(llm, source, ask_back=True)

    def the_saver():
        return saver

    def live_snapshot() -> str:
        return state["live"]

    container = Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        clips=tmp_path / "clips",
        reports=ReportStore(":memory:"),
        live_snapshot=live_snapshot,
    )
    container.asked_for = asked_for  # what the test reads
    container.state = state
    return container


def test_the_scheduler_starts_and_stops_with_the_app(tmp_path):
    closed = []

    def close() -> None:
        closed.append(True)

    container = container_of(
        tmp_path, batting_model(), engines(("strike_rate", KOHLI, RATE))
    )
    container.scheduler = FakeScheduler()
    container.closers.append(close)
    with TestClient(create_app(container)) as client:
        assert container.scheduler.calls == ["start"]
        assert client.get("/api/health").status_code == 200
    assert container.scheduler.calls == ["start", "shutdown"]
    assert closed == [True]  # every file closed at the end


def test_one_model_run_at_a_time_whoever_asks(tmp_path):
    container = container_of(
        tmp_path, batting_model(), engines(("strike_rate", KOHLI, RATE))
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    container.gpu.acquire()  # a scheduled job is using the model
    try:
        job = client.post("/api/queries", json={"question": QUESTION}).json()
        time.sleep(0.3)
        assert client.get(f"/api/queries/{job['id']}").json()["status"] == "queued"
    finally:
        container.gpu.release()
    assert until_settled(client, job["id"])["status"] == "done"


def test_a_reply_resumes_on_the_snapshot_the_question_began_on(tmp_path):
    llm = newsroom_model(
        {
            "Forecaster": [
                call("simulate", "p_dismissal_within_k"),
                done(),
                words("Kohli is almost certainly not out soon: {c1}."),
            ]
        },
        plans=[planned(task("t1", "forecaster"))],
        reads=[reading(kind="prediction"), reading(kind="prediction", k=6)],
    )
    container = container_of(
        tmp_path, llm, engines(("p_dismissal_within_k", AHEAD, CHANCE)), live="A"
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    job = client.post("/api/queries", json={"question": NEXT_OVER}).json()
    assert until_settled(client, job["id"])["status"] == "asking"
    container.state["live"] = "B"  # a refresh happened while the user was away
    client.post(f"/api/queries/{job['id']}/reply", json={"reply": "6 balls"})
    assert until_settled(client, job["id"])["status"] == "done"
    assert container.asked_for[-1] == "A"  # resumed on its own snapshot
    second = client.post("/api/queries?wait=true", json={"question": NEXT_OVER}).json()
    assert second["status"] in ("asking", "done")
    assert container.asked_for[-1] == "B"  # a new question: the new live snapshot
