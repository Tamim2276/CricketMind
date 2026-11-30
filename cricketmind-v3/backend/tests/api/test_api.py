"""Days 114-124: the web API, with a Container of fakes (tests/world5.py). Every number is
made up; the model is scripted. One group of tests for each day of Phase 6."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.api.schemas import MAX_QUESTION
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.sqlite_reports import ReportStore
from tests.world import BUMRAH_PLAYER, KOHLI_PLAYER, reading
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

ORIGIN = "http://localhost:5173"
NEXT_OVER = "What's the chance Kohli is out in the next over in T20s?"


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


def client_of(tmp_path, llm, source=None, max_clip_bytes=1000) -> TestClient:
    saver = FileSaver(tmp_path / "runs.pkl")
    if source is None:
        source = engines(("strike_rate", KOHLI, RATE))

    def make_context():
        return newsroom_context(llm, source, ask_back=True)

    def the_saver():
        return saver

    container = Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        players=(KOHLI_PLAYER, BUMRAH_PLAYER),
        clips=tmp_path / "clips",
        max_clip_bytes=max_clip_bytes,
        origins=(ORIGIN,),
        reports=ReportStore(":memory:"),
    )
    return TestClient(create_app(container), raise_server_exceptions=False)


def until_settled(client: TestClient, job_id: str) -> dict:
    """A background job, waited for: done, failed, or asking (at most ten seconds)."""
    for _ in range(200):
        body = client.get(f"/api/queries/{job_id}").json()
        if body["status"] in ("done", "failed", "asking"):
            return body
        time.sleep(0.05)
    raise AssertionError("the job never finished")


# Day 114: the contract, on the /docs page


def test_the_contract_is_on_the_docs_page(tmp_path):
    client = client_of(tmp_path, batting_model())
    schema = client.get("/openapi.json").json()
    for path in (
        "/api/queries",
        "/api/queries/{job_id}/reply",
        "/api/clips",
        "/api/players",
    ):
        assert path in schema["paths"]
    answer = schema["components"]["schemas"]["AnswerOut"]["properties"]
    for part in ("read_back", "judgment", "body", "withheld", "unfinished", "receipts"):
        assert part in answer
    assert "steps" in schema["components"]["schemas"]["RunOut"]["properties"]
    assert client.get("/docs").status_code == 200


# Day 115: the app factory and health


def test_health(tmp_path):
    body = client_of(tmp_path, batting_model()).get("/api/health").json()
    assert body["status"] == "ok" and body["version"]


# Days 116, 117: the fakes are wired in, and a question answered while you wait


def test_a_question_answered_while_you_wait(tmp_path):
    client = client_of(tmp_path, batting_model())
    response = client.post("/api/queries?wait=true", json={"question": QUESTION})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "done"
    answer = body["answer"]
    assert (
        answer["read_back"]
        == "I read this as: a question about what happened: V Kohli, T20."
    )
    assert (
        answer["body"]
        == "Batting Analyst: Kohli returns a strike rate of 135.1 [D, 9841 balls]."
    )
    assert answer["receipts"][0]["engine"] == "N8.M1"
    assert answer["text"].startswith(answer["read_back"])
    run = body["run"]
    assert run["plan_by"] == "model" and run["plan"][0]["specialist"] == "batting"
    assert run["steps"][0]["tool"] == "count" and run["steps"][0]["said"].startswith(
        "found"
    )
    assert run["verified"] == ["batting"]


# Day 118: background jobs, and a question asked back


def test_a_question_is_a_job_at_once(tmp_path):
    client = client_of(tmp_path, batting_model())
    first = client.post("/api/queries", json={"question": QUESTION}).json()
    assert first["status"] in ("queued", "running", "done")
    body = until_settled(client, first["id"])
    assert body["status"] == "done" and body["answer"]["body"].startswith(
        "Batting Analyst"
    )


def test_a_question_asked_back_and_the_reply(tmp_path):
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
    client = client_of(tmp_path, llm, engines(("p_dismissal_within_k", AHEAD, CHANCE)))
    first = client.post("/api/queries", json={"question": NEXT_OVER}).json()
    asking = until_settled(client, first["id"])
    assert asking["status"] == "asking"
    assert "Did you mean 6?" in asking["asking"]
    replied = client.post(
        f"/api/queries/{first['id']}/reply", json={"reply": "6 balls"}
    )
    assert replied.status_code == 202
    body = until_settled(client, first["id"])
    assert body["status"] == "done"
    assert body["answer"]["body"].startswith(
        "Forecaster: Kohli is almost certainly not out soon"
    )


def test_a_reply_to_a_job_not_asking_is_a_conflict(tmp_path):
    client = client_of(tmp_path, batting_model())
    job = client.post("/api/queries?wait=true", json={"question": QUESTION}).json()
    response = client.post(f"/api/queries/{job['id']}/reply", json={"reply": "yes"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


# Day 119: the run, live


def test_the_run_streams_its_steps(tmp_path):
    client = client_of(tmp_path, batting_model())
    job = client.post("/api/queries?wait=true", json={"question": QUESTION}).json()
    with client.stream("GET", f"/api/queries/{job['id']}/events") as stream:
        assert stream.headers["content-type"].startswith("text/event-stream")
        events = []
        for line in stream.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    kinds = []
    for event in events:
        kinds.append(event["type"])
    for kind in (
        "reading",
        "plan",
        "round",
        "specialist",
        "checks",
        "review",
        "answered",
    ):
        assert kind in kinds, kind
    specialist = events[kinds.index("specialist")]
    assert (
        specialist["name"] == "Batting Analyst"
        and specialist["steps"][0]["tool"] == "count"
    )


def test_a_dropped_stream_picks_up_where_it_stopped(tmp_path):
    client = client_of(tmp_path, batting_model())
    job = client.post("/api/queries?wait=true", json={"question": QUESTION}).json()
    with client.stream(
        "GET", f"/api/queries/{job['id']}/events", headers={"Last-Event-ID": "3"}
    ) as stream:
        ids = []
        for line in stream.iter_lines():
            if line.startswith("id: "):
                ids.append(int(line[len("id: ") :]))
    assert ids[0] == 4


# Day 120: saved reports, and the history


def test_every_answer_is_saved_and_listed(tmp_path):
    client = client_of(tmp_path, batting_model())
    job = client.post("/api/queries?wait=true", json={"question": QUESTION}).json()
    history = client.get("/api/history").json()
    assert history[0]["id"] == job["id"] and history[0]["question"] == QUESTION
    saved = client.get(f"/api/reports/{job['id']}").json()
    assert saved["answer"]["text"] == job["answer"]["text"]
    assert client.get("/api/reports/nothing").status_code == 404


# Day 121: uploads, checked


def test_a_clip_is_saved_and_can_be_asked_about(tmp_path):
    client = client_of(tmp_path, batting_model())
    sent = client.post(
        "/api/clips", files={"clip": ("shot.mp4", b"0" * 500, "video/mp4")}
    )
    assert sent.status_code == 201
    clip = sent.json()
    assert clip["bytes"] == 500 and clip["id"].endswith(".mp4")
    assert (tmp_path / "clips" / clip["id"]).exists()


def test_a_clip_too_big_or_of_the_wrong_type_is_refused(tmp_path):
    client = client_of(tmp_path, batting_model(), max_clip_bytes=1000)
    too_big = client.post(
        "/api/clips", files={"clip": ("shot.mp4", b"0" * 2000, "video/mp4")}
    )
    assert too_big.status_code == 413 and too_big.json()["error"]["code"] == "too_large"
    assert list((tmp_path / "clips").iterdir()) == []  # nothing half-written is kept
    wrong = client.post(
        "/api/clips", files={"clip": ("notes.txt", b"hello", "text/plain")}
    )
    assert wrong.status_code == 415
    lying = client.post("/api/clips", files={"clip": ("shot.exe", b"0", "video/mp4")})
    assert lying.status_code == 415


def test_a_question_about_a_clip_that_is_not_there(tmp_path):
    client = client_of(tmp_path, batting_model())
    missing = client.post(
        "/api/queries", json={"question": QUESTION, "clip_id": "0123456789ab.mp4"}
    )
    assert missing.status_code == 404
    bad = client.post(
        "/api/queries", json={"question": QUESTION, "clip_id": "../../secret"}
    )
    assert bad.status_code == 422


# Day 122: autocomplete


def test_player_names_as_you_type(tmp_path):
    client = client_of(tmp_path, batting_model())
    found = client.get("/api/players?q=koh").json()  # half a name, as typed
    assert found[0]["name"] == "V Kohli" and found[0]["id"] == "ba607b88"
    assert client.get("/api/players?q=k").status_code == 422  # two letters at least


# Day 123: one error format


def test_every_error_has_one_shape(tmp_path):
    client = client_of(tmp_path, batting_model())
    missing = client.get("/api/queries/nope")
    assert missing.status_code == 404
    assert missing.json() == {
        "error": {"code": "not_found", "message": "no job called nope", "detail": []}
    }
    too_long = client.post("/api/queries", json={"question": "x" * (MAX_QUESTION + 1)})
    assert too_long.status_code == 422
    body = too_long.json()["error"]
    assert body["code"] == "invalid" and body["detail"][0].startswith("question:")


def test_a_crash_says_nothing_of_its_insides(tmp_path, monkeypatch):
    client = client_of(tmp_path, batting_model())

    def broken(self, job_id):
        raise RuntimeError("secret internals")

    monkeypatch.setattr("cricketmind_v3.api.jobs.JobStore.get", broken)
    response = client.get("/api/queries/abc")
    assert response.status_code == 500
    assert response.json()["error"]["message"] == "something went wrong on our side"
    assert "secret" not in response.text


# Day 124: CORS for the dev site only, and no secrets in git


def test_cors_lets_the_dev_site_in_and_no_one_else(tmp_path):
    client = client_of(tmp_path, batting_model())
    allowed = client.get("/api/health", headers={"Origin": ORIGIN})
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    other = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_dotenv_is_never_committed():
    root = Path(__file__).resolve().parents[3]
    assert ".env" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_question_is_refused(tmp_path, value):
    client = client_of(tmp_path, batting_model())
    assert client.post("/api/queries", json={"question": value}).status_code in (422,)
