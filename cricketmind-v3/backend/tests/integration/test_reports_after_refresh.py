"""Day 140, done when: a planted new match gets its report, checked. A refresh brings in a
new BPL match (a copy of the final, a week later); the report job writes its report, every
line checked at the gate and every number with its receipt; the feed and the API show it;
running the job again writes nothing."""

import json
import zipfile

import duckdb
from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.operations.jobs import DONE, SKIPPED, MemoryJobLog
from cricketmind_v3.application.products.match_report import MatchReport
from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.claim_review import RANK, ClaimToReview
from cricketmind_v3.domain.faith.gazetteer import gate_gazetteer
from cricketmind_v3.domain.matches import MatchInfo
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.unchecked import unchecked_numbers
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.claim_store import ClaimStore
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_match_stories import DuckDBMatchStories
from cricketmind_v3.infrastructure.duckdb_matches import DuckDBMatchIndex
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from cricketmind_v3.infrastructure.report_feed import rss
from cricketmind_v3.infrastructure.report_files import ReportFiles
from cricketmind_v3.infrastructure.snapshots import Snapshots
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.match_reports import keep_records, report_new
from cricketmind_v3.pipeline.players import load_players
from cricketmind_v3.pipeline.refresh import RefreshSetup, copy_from, refresh_now
from cricketmind_v3.pipeline.teams import load_teams
from tests.integration.test_attributes_join import SAMPLE
from tests.integration.test_ingest import FIXTURES, IDS, quiet

FINAL = "1516570"
PLANTED = "1516571"  # the final again, a week later
BPL = ("Bangladesh Premier League",)


def zip_with(folder, name, planted: bool):
    path = folder / name
    with zipfile.ZipFile(path, "w") as archive:
        for match_id in (*IDS, FINAL):
            archive.write(FIXTURES / f"{match_id}.json", f"{match_id}.json")
        if planted:
            match = json.loads((FIXTURES / f"{FINAL}.json").read_text(encoding="utf-8"))
            match["info"]["dates"] = ["2026-01-30"]
            archive.writestr(f"{PLANTED}.json", json.dumps(match))
    return path


def refresh(tmp_path, log, key, planted):
    setup = RefreshSetup(
        snapshots=Snapshots(tmp_path / "snapshots"),
        fetch=copy_from(zip_with(tmp_path, f"{key}.zip", planted)),
        player_meta=SAMPLE,
        say=quiet,
    )
    assert refresh_now(setup, log, key).status == DONE
    return Snapshots(tmp_path / "snapshots").live()


def context_on(db) -> NewsroomContext:
    players = tuple(load_players(db))
    teams = []
    for team in load_teams(db):
        teams.append(team.name)
    grounds = []
    for ground in load_grounds(db):
        grounds.append(ground.name)
    return NewsroomContext(
        engines=engines_on(db.cursor()),
        names=gate_gazetteer(name_list(list(players)), tuple(teams), tuple(grounds)),
        shortlist=DuckDBShortlist(db.cursor()),
        matches=DuckDBMatchIndex(db),
        match_stories=DuckDBMatchStories(db),
    )


def test_a_planted_new_match_gets_its_report_checked(tmp_path):
    log = MemoryJobLog()
    refresh(tmp_path, log, "2026-01-25", planted=False)
    live = refresh(tmp_path, log, "2026-02-01", planted=True)  # the planted match came
    snapshots = Snapshots(tmp_path / "snapshots")
    db = duckdb.connect(str(snapshots.database_of(live)), read_only=True)
    files = ReportFiles(tmp_path / "match_reports")
    said = []
    outcome = report_new(
        files, context_on(db), BPL, "2026-01-01", log, live.id, None, said.append
    )
    assert outcome.status == DONE
    planted = files.get(PLANTED)
    assert planted is not None and files.has(FINAL)
    texts = []
    for line in planted["lines"]:
        texts.append(line["text"])
        receipts = []
        for receipt in line["receipts"]:
            receipts.append(Receipt(**{**receipt, "interval": None}))
        shown = Sections(
            read_back="",
            judgment=None,
            body=line["text"],
            found_nothing=(),
            withheld=(),
            unfinished=(),
            receipts=tuple(receipts),
        )
        assert unchecked_numbers(shown) == [], line["text"]
        for receipt in line["receipts"]:
            assert receipt["data"] == live.fingerprint  # counted on the new snapshot
    assert (
        texts[0]
        == "Rajshahi Warriors beat Chattogram Royals: a win by 63 runs [D, 1 match]."
    )
    assert "A hundred for Tanzid Hasan: a total of 100 runs [D, 62 balls]." in texts

    again = report_new(
        files, context_on(db), BPL, "2026-01-01", log, live.id, None, quiet
    )
    assert again.status == SKIPPED  # never twice
    db.close()

    feed = rss(files.latest())
    assert feed.count("<item>") == 2 and "Rajshahi Warriors v Chattogram Royals" in feed

    saver = FileSaver(tmp_path / "runs.pkl")

    def the_saver():
        return saver

    container = Container(
        make_context=demo_context, make_checkpointer=the_saver, match_reports=files
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    listed = client.get("/api/match-reports").json()
    assert listed[0]["match_id"] == PLANTED  # the newest first
    one = client.get(f"/api/match-reports/{PLANTED}").json()
    assert one["lines"][0]["receipts"][0]["engine"] == "N8.M5"
    page = client.get("/api/match-reports.rss")
    assert page.headers["content-type"].startswith("application/rss+xml")
    assert client.get("/api/match-reports/../../secret").status_code == 404


def test_a_printed_record_is_kept_for_claim_watch(tmp_path):
    claim = ClaimToReview(
        id="k1",
        words="Tanzid Hasan now leads the Bangladesh Premier League 2025/26 list for runs",
        metric="runs",
        kind=RANK,
        subject=CricketSubject(
            player="Tanzid Hasan",
            competition="Bangladesh Premier League",
            season="2025/26",
            gender="male",
            match_format="T20",
            before="2026-01-31",
        ),
        rank=1,
    )
    report = MatchReport(
        match=MatchInfo(
            match_id=PLANTED,
            date="2026-01-30",
            team1="Rajshahi Warriors",
            team2="Chattogram Royals",
            competition="Bangladesh Premier League",
            gender="male",
            match_type="T20",
        ),
        venue="Shere Bangla National Stadium",
        angle_by="rules",
        lines=(),
        refused=(),
        records=(claim,),
        data="snapshot-data",
        made="2026-02-01T06:00:00+00:00",
    )
    store = ClaimStore(tmp_path / "claims.db")
    keep_records(store, report)
    (kept,) = store.claims(f"report-{PLANTED}")
    assert kept.source == "report" and kept.claim == claim and kept.verdict == "stands"
