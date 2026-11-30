"""Day 132, done when: a brief after a refresh, checked like any answer. A refresh loads the
fixture matches into a new snapshot; the watchlist runs on it through the whole newsroom
(real engines, a scripted model); the brief names its snapshot, every number in it has a
receipt from that snapshot that re-checks, and a finding with a typed number is withheld
by the gate as it would be on the website."""

import threading

import duckdb
from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.assurance.receipt_checker import check_receipt
from cricketmind_v3.application.operations.jobs import DONE, SKIPPED, MemoryJobLog
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.infrastructure.brief_files import BriefFiles
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.snapshots import Snapshots
from cricketmind_v3.pipeline.briefs import BriefSetup, brief_now
from cricketmind_v3.pipeline.real_runs import newsroom_context
from cricketmind_v3.pipeline.refresh import refresh_now
from tests.integration.test_refresh import setup_for, zip_of
from tests.world import reading
from tests.world5 import call, done, newsroom_model, words

WATCHLIST = """# my watchlist
Farhan's strike rate?
Fakhar Zaman's strike rate?
"""


def scripted(question: str):
    """The model's script for each saved question; the second types a number itself,
    in every one of its three tries."""
    if question.startswith("Farhan"):
        return newsroom_model(
            {
                "Batting Analyst": [
                    call("count", "strike_rate"),
                    done(),
                    words("Farhan returns {c1}."),
                ]
            },
            reads=[reading(player="Farhan", match_format=None)],
        )
    typed = words("Fakhar returns {c1}, not 99.")
    return newsroom_model(
        {
            "Batting Analyst": [
                call("count", "strike_rate"),
                done(),
                typed,
                typed,
                typed,
            ]
        },
        reads=[reading(player="Fakhar Zaman", match_format=None)],
    )


def receipt_of(saved: dict) -> Receipt:
    interval = None
    if saved["interval"] is not None:
        interval = (saved["interval"][0], saved["interval"][1])
    return Receipt(
        data=saved["data"],
        engine=saved["engine"],
        version=saved["version"],
        query=saved["query"],
        value=saved["value"],
        n=saved["n"],
        interval=interval,
    )


def quiet(line: str) -> None:
    pass


def test_a_brief_after_a_refresh_checked_like_any_answer(tmp_path):
    log = MemoryJobLog()
    refreshed = refresh_now(setup_for(tmp_path, zip_of(tmp_path, "new.zip")), log, "k1")
    assert refreshed.status == DONE
    snapshots = Snapshots(tmp_path / "snapshots")
    live = snapshots.live()
    db = duckdb.connect(str(snapshots.database_of(live)), read_only=True)
    (tmp_path / "watchlist.txt").write_text(WATCHLIST, encoding="utf-8")
    order = ["Farhan's strike rate?", "Fakhar Zaman's strike rate?"]
    asked_on = []

    def make_context(snapshot_id: str = ""):
        asked_on.append(snapshot_id)
        return newsroom_context(db.cursor(), scripted(order.pop(0)))

    setup = BriefSetup(
        snapshots=snapshots,
        files=BriefFiles(tmp_path / "briefs"),
        log=log,
        watchlist=tmp_path / "watchlist.txt",
        make_context=make_context,
        gpu=threading.Lock(),
        say=quiet,
    )
    assert brief_now(setup, live.id).status == DONE
    assert asked_on == [live.id, live.id]  # the brief runs on its own snapshot
    brief = BriefFiles(tmp_path / "briefs").get(live.id)
    assert brief["snapshot"] == live.id and brief["data"] == live.fingerprint
    assert brief["finished"] is not None  # and names its time

    farhan = brief["items"]["1"]
    assert farhan["status"] == "shown"
    assert "a strike rate of 165.9 [D, 44 balls]" in farhan["text"]  # Day 38's count
    engines = engines_on(db.cursor())
    for saved in farhan["receipts"]:
        assert saved["data"] == live.fingerprint
        assert check_receipt(receipt_of(saved), engines) == []  # it re-checks

    fakhar = brief["items"]["2"]
    assert "99" not in fakhar["text"]  # the gate withheld it, as on the website
    assert "Withheld: Batting Analyst" in fakhar["text"]

    assert brief_now(setup, live.id).status == SKIPPED  # never two briefs for one
    db.close()

    saver = FileSaver(tmp_path / "runs.pkl")

    def the_saver():
        return saver

    container = Container(
        make_context=demo_context,  # the API only reads the saved brief here
        make_checkpointer=the_saver,
        briefs=BriefFiles(tmp_path / "briefs"),
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    listed = client.get("/api/briefs").json()
    assert listed[0]["snapshot"] == live.id
    assert listed[0]["items"][0]["receipts"][0]["data"] == live.fingerprint
    assert client.get(f"/api/briefs/{live.id}").status_code == 200
    assert client.get("/api/briefs/000000000000").status_code == 404
    assert client.get("/api/briefs/not-a-snapshot").status_code == 404
