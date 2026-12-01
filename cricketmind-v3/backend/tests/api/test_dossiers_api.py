"""Day 137 in the API: a fixture is saved, its dossier built in the background, and read
as data, as a page and as a PDF. The made-up world of tests/unit/test_dossier_build.py."""

import time

from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.operations.jobs import MemoryJobLog
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.dossier_files import DossierFiles
from cricketmind_v3.pipeline.dossiers import make_dossier
from tests.unit.test_dossier_build import GROUND, made_up_world

FIXTURE = {
    "mine": "Rangpur Riders",
    "other": "Fortune Barishal",
    "ground": GROUND,
    "date": "2027-01-10",
    "competition": "Bangladesh Premier League",
}


def client_of(tmp_path) -> TestClient:
    saver = FileSaver(tmp_path / "runs.pkl")

    def make_context(snapshot_id: str = ""):
        return made_up_world()

    def the_saver():
        return saver

    container = Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        dossiers=DossierFiles(tmp_path / "dossiers"),
        jobs=MemoryJobLog(),
    )
    return TestClient(create_app(container), raise_server_exceptions=False)


def ready(client: TestClient, fixture_id: str) -> dict:
    for _ in range(200):
        for fixture in client.get("/api/fixtures").json():
            if fixture["id"] == fixture_id and fixture["status"] != "building":
                return fixture
        time.sleep(0.05)
    raise AssertionError("the dossier was never built")


def test_a_fixture_saved_and_its_dossier_read_three_ways(tmp_path):
    client = client_of(tmp_path)
    sent = client.post("/api/fixtures", json=FIXTURE)
    assert sent.status_code == 202
    fixture = sent.json()
    assert fixture["id"].startswith("fx") and fixture["status"] == "building"
    done = ready(client, fixture["id"])
    assert done["status"] == "ready" and done["dossiers"] == 1
    dossier = client.get(f"/api/fixtures/{fixture['id']}/dossier").json()
    assert dossier["squad"] == ["Iftikhar Ahmed"] and dossier["season"] == "2025/26"
    facts = dossier["players"][0]["facts"]
    spin = facts[0]
    assert spin["label"] == "against spin" and spin["verdict"] == "Stands"
    assert spin["receipts"][0]["engine"] == "N8.M1"
    assert dossier["ground"]["text"].startswith(f"At {GROUND}")
    assert any_starts(dossier["suggestions"], "Suggestion: bowl spin to Iftikhar Ahmed")
    page = client.get(f"/api/fixtures/{fixture['id']}/dossier.html")
    assert page.headers["content-type"].startswith("text/html")
    assert "Dossier: Fortune Barishal, for Rangpur Riders" in page.text
    pdf = client.get(f"/api/fixtures/{fixture['id']}/dossier.pdf")
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF-1.4")


def any_starts(lines: list[str], start: str) -> bool:
    for line in lines:
        if line.startswith(start):
            return True
    return False


def test_bad_fixtures_and_ids_are_refused(tmp_path):
    client = client_of(tmp_path)
    late = dict(FIXTURE)
    late["date"] = "10 January"
    assert client.post("/api/fixtures", json=late).status_code == 422
    nobody = dict(FIXTURE)
    nobody["other"] = "  "
    assert client.post("/api/fixtures", json=nobody).status_code == 422
    assert client.get("/api/fixtures/fx0000000000/dossier").status_code == 404
    assert client.get("/api/fixtures/..%2F..%2Fsecret/dossier").status_code == 404
    assert client.get("/api/fixtures/not-a-fixture/dossier.pdf").status_code == 404


def test_a_failed_build_clears_once_a_later_one_works(tmp_path):
    """Found by the Phase 6B review (2026-12-01): the first build fails; the scheduled
    one after the next refresh works; the fixture then says ready, not failed."""
    saver = FileSaver(tmp_path / "runs.pkl")
    calls = {"fail": False}

    def make_context(snapshot_id: str = ""):
        if calls["fail"]:
            calls["fail"] = False
            raise OSError("the database file is busy")
        return made_up_world()

    def the_saver():
        return saver

    log = MemoryJobLog()
    container = Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        dossiers=DossierFiles(tmp_path / "dossiers"),
        jobs=log,
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    calls["fail"] = True  # the next build, the fixture's first, fails
    fixture = client.post("/api/fixtures", json=FIXTURE).json()
    failed = ready(client, fixture["id"])
    assert failed["status"] == "failed" and "busy" in failed["error"]
    rebuilt = make_dossier(
        container.dossiers, fixture["id"], make_context("snap2"), "snap2", log, quiet
    )
    assert rebuilt.status == "done"
    now = ready(client, fixture["id"])
    assert now["status"] == "ready" and now["error"] is None and now["dossiers"] == 1


def quiet(line: str) -> None:
    pass
