"""Day 134 in the API: a stat is reviewed while you wait and saved; claim watch then keeps
it up to date. The made-up world of tests/world5.py; the model is scripted."""

import dataclasses

from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.operations.jobs import MemoryJobLog
from cricketmind_v3.application.ports import FakeLLMByWho, FakeMatchIndex
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.matches import MatchInfo
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.claim_store import ClaimStore
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.pipeline.claim_watch import watch_now
from tests.unit.test_stat_review import POSTS, QUESTIONS, one, split
from tests.world import reading
from tests.world5 import KOHLI, engines, newsroom_context

POST = "Kohli has 9000 runs in T20s."


def kohli_world(runs: float):
    return engines(("runs", KOHLI, Fact(value=runs, n=6300)))


def client_for(tmp_path, source, store) -> TestClient:
    saver = FileSaver(tmp_path / "runs.pkl")
    matches = FakeMatchIndex()
    matches.add(
        MatchInfo(
            match_id="1",
            date="2026-10-11",
            team1="India",
            team2="Australia",
            competition=None,
            gender="male",
            match_type="T20",
        ),
        ("V Kohli",),
    )

    def make_context(snapshot_id: str = ""):
        llm = FakeLLMByWho(
            {
                POSTS: [split(one(POST[:-1], "runs", "value", "9000"))],
                QUESTIONS: [reading()],
            }
        )
        return dataclasses.replace(newsroom_context(llm, source), matches=matches)

    def the_saver():
        return saver

    container = Container(
        make_context=make_context, make_checkpointer=the_saver, claims=store
    )
    return TestClient(create_app(container), raise_server_exceptions=False)


def test_a_stat_is_reviewed_saved_and_kept_up_to_date(tmp_path):
    store = ClaimStore(tmp_path / "claims.db")
    client = client_for(tmp_path, kohli_world(9000.0), store)
    sent = client.post("/api/reviews", json={"text": POST})
    assert sent.status_code == 201
    review = sent.json()
    assert review["text"] == POST and review["id"].startswith("r")
    (claim,) = review["claims"]
    assert claim["words"] == "Kohli has 9000 runs in T20s"
    assert claim["verdict"] == "Stands" and claim["value"] == 9000.0
    assert claim["until"] == "2026-10-11" and claim["notices"] == []
    assert 'k1: "Kohli has 9000 runs in T20s": Stands.' in review["answer"]

    # a refresh later: the engines count 8950 (a correction in the data)
    newer = NewsroomContext(engines=kohli_world(8950.0), matches=FakeMatchIndex())
    watch_now(store, newer, "newer-data", MemoryJobLog(), "snap-2", say=print)
    later = client.get(f"/api/reviews/{review['id']}").json()
    assert later["claims"][0]["verdict"] == "Overturned"
    assert later["claims"][0]["notices"][0]["now"] == "Overturned"
    assert later["answer"] == review["answer"]  # the review as written that day stays


def test_an_empty_or_badly_dated_review_is_refused(tmp_path):
    client = client_for(tmp_path, kohli_world(9000.0), ClaimStore(tmp_path / "c.db"))
    assert client.post("/api/reviews", json={"text": "   "}).status_code == 422
    bad = client.post("/api/reviews", json={"text": POST, "said_on": "May 2025"})
    assert bad.status_code == 422
    for never in ("2025-02-30", "2025-13-45"):  # the right shape, but no such day
        bad = client.post("/api/reviews", json={"text": POST, "said_on": never})
        assert bad.status_code == 422, never


def test_reviews_need_their_store(tmp_path):
    saver = FileSaver(tmp_path / "runs.pkl")

    def the_saver():
        return saver

    container = Container(make_context=no_model_context, make_checkpointer=the_saver)
    client = TestClient(create_app(container), raise_server_exceptions=False)
    refused = client.post("/api/reviews", json={"text": POST})
    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "unavailable"


def no_model_context(snapshot_id: str = ""):
    return newsroom_context(None, kohli_world(9000.0))
