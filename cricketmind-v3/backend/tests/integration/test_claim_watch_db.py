"""Day 134, done when: a planted new match flips a saved claim, and a notice is made. On
the fixture matches: Sahibzada Farhan's 73 off 44 (a strike rate of 165.9, counted by
hand on Day 38) makes "Farhan's strike rate is over 160" Stand; a planted later match, a
copy of that one with no runs scored off the same balls, turns it."""

import dataclasses
import json
import zipfile

import duckdb
import pytest
from fastapi.testclient import TestClient

from cricketmind_v3.api.main import create_app
from cricketmind_v3.application.assurance.umpire import review_claim
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.operations.claim_watch import (
    Notice,
    SavedClaim,
    saved_from_verdicts,
)
from cricketmind_v3.application.operations.jobs import DONE, SKIPPED, MemoryJobLog
from cricketmind_v3.domain.claim_review import OVER, ClaimToReview, written_number
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import OVERTURNED, STANDS
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.claim_store import ClaimStore
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_matches import DuckDBMatchIndex
from cricketmind_v3.infrastructure.snapshot import data_fingerprint
from cricketmind_v3.pipeline.attributes import build_attributes, read_player_meta
from cricketmind_v3.pipeline.claim_watch import watch_now
from cricketmind_v3.pipeline.derived import build_derived
from cricketmind_v3.pipeline.ingest import ingest
from cricketmind_v3.pipeline.players import build_players
from tests.integration.test_attributes_join import SAMPLE
from tests.integration.test_ingest import FIXTURES, IDS, quiet

FARHAN = "Sahibzada Farhan"
PLANTED = "1550710"  # a copy of 1550709, eleven days later


def planted_match() -> dict:
    """Pakistan v Sri Lanka again, on 20 October 2026: Farhan faces the same balls and
    scores nothing off them (those runs taken out of each ball's total too)."""
    match = json.loads((FIXTURES / "1550709.json").read_text(encoding="utf-8"))
    match["info"]["dates"] = ["2026-10-20"]
    for innings in match["innings"]:
        for over in innings["overs"]:
            for ball in over["deliveries"]:
                if ball["batter"] == FARHAN:
                    ball["runs"]["total"] -= ball["runs"]["batter"]
                    ball["runs"]["batter"] = 0
    return match


def database(folder, planted: bool) -> duckdb.DuckDBPyConnection:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "all_json.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for match_id in IDS:
            archive.write(FIXTURES / f"{match_id}.json", f"{match_id}.json")
        if planted:
            archive.writestr(f"{PLANTED}.json", json.dumps(planted_match()))
    ingest(path, folder / "cricket.duckdb", say=quiet)
    db = duckdb.connect(str(folder / "cricket.duckdb"))
    build_players(db)
    build_attributes(db, read_player_meta(SAMPLE), [])
    build_derived(db)
    return db


def over_160() -> ClaimToReview:
    return ClaimToReview(
        id="k1",
        words="Sahibzada Farhan's strike rate is over 160",
        metric="strike_rate",
        kind=OVER,
        subject=CricketSubject(player=FARHAN),
        number=written_number("160"),
    )


def context_on(db) -> NewsroomContext:
    return NewsroomContext(
        engines=engines_on(db.cursor()), matches=DuckDBMatchIndex(db)
    )


def test_a_planted_new_match_flips_a_saved_claim_and_a_notice_is_made(tmp_path):
    before = database(tmp_path / "before", planted=False)
    first = review_claim(over_160(), engines_on(before.cursor()), None)
    assert first.verdict == STANDS and round(first.measured.value, 1) == 165.9
    until = DuckDBMatchIndex(before).latest_day()
    assert until == "2026-10-11"
    store = ClaimStore(tmp_path / "claims.db")
    store.save_review(
        "r1",
        "Farhan strikes at over 160",
        "...",
        saved_from_verdicts("r1", [first], until),
    )
    before.close()

    after = database(tmp_path / "after", planted=True)
    data = data_fingerprint(after)
    said = []
    log = MemoryJobLog()
    outcome = watch_now(store, context_on(after), data, log, "snapshot-2", said.append)
    assert outcome.status == DONE
    (claim,) = store.claims("r1")
    assert claim.verdict == OVERTURNED  # 73 runs off 88 balls now
    assert round(claim.value, 1) == 83.0 and claim.until == "2026-10-20"
    (notice,) = store.notices(claim.id)
    assert notice.since.match_id == PLANTED
    assert notice.text.startswith(
        '"Sahibzada Farhan\'s strike rate is over 160": Overturned since '
        "Pakistan v Sri Lanka"
    )
    assert notice.text.endswith("20 October 2026 (it was Stands).")
    assert said[0] == notice.text  # the notice is said when it is made

    again = watch_now(store, context_on(after), data, log, "snapshot-2", said.append)
    assert again.status == SKIPPED and len(store.notices()) == 1  # nothing twice
    assert store.add_notice(notice) is False

    saver = FileSaver(tmp_path / "runs.pkl")

    def the_saver():
        return saver

    container = Container(
        make_context=demo_context,
        make_checkpointer=the_saver,
        claims=store,
    )
    client = TestClient(create_app(container), raise_server_exceptions=False)
    shown = client.get("/api/reviews/r1").json()
    assert shown["claims"][0]["verdict"] == "Overturned"
    assert shown["claims"][0]["notices"][0]["since"].startswith("Pakistan v Sri Lanka")
    assert client.get("/api/reviews/nothing").status_code == 404
    after.close()


def test_the_match_index_names_who_played(tmp_path):
    db = database(tmp_path / "db", planted=True)
    index = DuckDBMatchIndex(db)
    assert index.days_after("2026-10-11") == ["2026-10-20"]
    (found,) = index.matches_on("2026-10-20", player=FARHAN)
    assert found.match_id == PLANTED and found.team1 == "Pakistan"
    assert index.matches_on("2026-10-20", player="Ellyse Perry") == []
    (ipl,) = index.matches_on("2026-05-27", team="Rajasthan Royals")
    assert ipl.competition == "Indian Premier League"
    assert index.latest_day() == "2026-10-20"
    db.close()


# Found by the Phase 6B review (2026-12-01): a stop between saving the claims and saving
# their notices lost the notices for good (the claims already said the new verdict)


def test_a_watchs_claims_and_notices_are_kept_together_or_not_at_all(tmp_path):
    claim = ClaimToReview(
        id="k1",
        words="X's T20 strike rate is over 160",
        metric="strike_rate",
        kind=OVER,
        subject=CricketSubject(player="X", match_format="T20"),
        number=written_number("160"),
    )
    old = SavedClaim(
        id="r1-k1",
        review="r1",
        claim=claim,
        verdict=STANDS,
        value=165.0,
        data="old",
        until="2026-10-11",
    )
    store = ClaimStore(tmp_path / "claims.db")
    store.save_review("r1", "X strikes at over 160", "...", [old])
    new = dataclasses.replace(old, verdict=OVERTURNED, value=150.0, data="new")
    notice = Notice(
        claim=old.id,
        words=claim.words,
        was=STANDS,
        now=OVERTURNED,
        since=None,
        data="new",
        text="now Overturned",
    )
    broken = dataclasses.replace(notice, since="not a match")  # cannot be written
    with pytest.raises(TypeError):
        store.save_watch([new], [notice, broken])
    assert store.claims("r1")[0].verdict == STANDS  # nothing half kept
    assert store.notices() == []
    assert store.save_watch([new], [notice]) == [notice]
    assert store.claims("r1")[0].verdict == OVERTURNED
    assert store.save_watch([new], [notice]) == []  # once for each claim and data
