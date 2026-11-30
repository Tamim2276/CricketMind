"""Day 127: the data refresh, on zips made from the three fixture matches. A good file
loads and goes live; a broken file is refused and the last good snapshot stays live; a
refresh stopped halfway resumes and adds nothing twice; old receipts still re-check."""

import zipfile

import duckdb
import pytest

from cricketmind_v3.application.assurance.receipt_checker import check_receipt
from cricketmind_v3.application.operations.jobs import DONE, FAILED, MemoryJobLog
from cricketmind_v3.domain.receipts import to_line
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.snapshot import data_fingerprint
from cricketmind_v3.infrastructure.snapshots import KEPT, REFUSED, Snapshots
from cricketmind_v3.pipeline import refresh as refresh_module
from cricketmind_v3.pipeline.check_receipts import check_by_snapshot
from cricketmind_v3.pipeline.ingest import ingest
from cricketmind_v3.pipeline.refresh import (
    RefreshSetup,
    copy_from,
    problems_in,
    refresh_now,
)
from tests.integration.test_attributes_join import SAMPLE
from tests.integration.test_duckdb_repo import build
from tests.integration.test_ingest import BALLS, FIXTURES, IDS, quiet

FARHAN = CricketSubject(player="Sahibzada Farhan")


def zip_of(folder, name, new_match=False, broken=False, ids=IDS):
    """The fixture matches in a zip; new_match adds a fourth, a copy under a new id."""
    path = folder / name
    with zipfile.ZipFile(path, "w") as archive:
        for match_id in ids:
            archive.write(FIXTURES / f"{match_id}.json", f"{match_id}.json")
        if new_match:
            archive.write(FIXTURES / "1490709.json", "1490710.json")
        if broken:
            archive.writestr("9999999.json", "{ this is not json")
    return path


def setup_for(tmp_path, source, first=None) -> RefreshSetup:
    return RefreshSetup(
        snapshots=Snapshots(tmp_path / "snapshots"),
        fetch=copy_from(source),
        player_meta=SAMPLE,
        first=first,
        say=quiet,
    )


def good_refresh(tmp_path, log, key="2026-11-30", new_match=False):
    source = zip_of(tmp_path, f"source-{key}.zip", new_match=new_match)
    outcome = refresh_now(setup_for(tmp_path, source), log, key)
    assert outcome.status == DONE, outcome.said
    return Snapshots(tmp_path / "snapshots").live()


# a good file loads


def test_a_good_file_loads_and_goes_live(tmp_path):
    log = MemoryJobLog()
    live = good_refresh(tmp_path, log)
    snapshots = Snapshots(tmp_path / "snapshots")
    assert live is not None and live.status == KEPT
    assert live.matches == 3 and live.balls == BALLS
    database = snapshots.database_of(live)
    with duckdb.connect(str(database), read_only=True) as db:
        assert live.fingerprint == data_fingerprint(db)
        assert db.execute("SELECT COUNT(*) FROM players").fetchone()[0] > 0
        assert db.execute("SELECT COUNT(*) FROM venues").fetchone()[0] > 0
    assert (database.parent / "all_json.zip").exists()  # kept beside its database
    assert list((tmp_path / "snapshots" / "downloads").iterdir()) == []


def test_the_same_zip_again_changes_nothing(tmp_path):
    log = MemoryJobLog()
    first = good_refresh(tmp_path, log, "2026-11-30")
    source = zip_of(tmp_path, "again.zip")
    outcome = refresh_now(setup_for(tmp_path, source), log, "2026-12-01")
    assert outcome.status == DONE
    assert outcome.said[-1].startswith("compare: no new matches")
    snapshots = Snapshots(tmp_path / "snapshots")
    assert len(snapshots.all()) == 1 and snapshots.live().id == first.id


# a broken file is refused, and the last good snapshot stays live


def test_a_broken_match_file_is_refused_and_the_good_snapshot_stays_live(tmp_path):
    log = MemoryJobLog()
    good = good_refresh(tmp_path, log, "2026-11-30")
    source = zip_of(tmp_path, "broken.zip", new_match=True, broken=True)
    outcome = refresh_now(setup_for(tmp_path, source), log, "2026-12-01")
    assert outcome.status == FAILED
    assert (
        "check: Refused: unreadable matches: 1 matches (e.g. 9999999)"
        in outcome.said[-1]
    )
    snapshots = Snapshots(tmp_path / "snapshots")
    assert snapshots.live().id == good.id  # nothing changed for the users
    refused = []
    for snapshot in snapshots.all():
        if snapshot.status == REFUSED:
            refused.append(snapshot)
    assert len(refused) == 1 and "unreadable matches" in refused[0].why


def test_a_broken_zip_is_refused(tmp_path):
    log = MemoryJobLog()
    good = good_refresh(tmp_path, log, "2026-11-30")
    source = tmp_path / "cut.zip"
    whole = zip_of(tmp_path, "whole.zip", new_match=True).read_bytes()
    source.write_bytes(whole[: len(whole) // 2])  # a download cut in half
    outcome = refresh_now(setup_for(tmp_path, source), log, "2026-12-01")
    assert outcome.status == FAILED and "the zip is broken" in outcome.said[-1]
    assert Snapshots(tmp_path / "snapshots").live().id == good.id


def test_fewer_matches_than_the_live_snapshot_is_refused(tmp_path):
    log = MemoryJobLog()
    good = good_refresh(tmp_path, log, "2026-11-30", new_match=True)  # 4 matches
    source = zip_of(tmp_path, "smaller.zip", ids=IDS[:2])  # 2 matches
    outcome = refresh_now(setup_for(tmp_path, source), log, "2026-12-01")
    assert outcome.status == FAILED and "fewer matches" in outcome.said[-1]
    assert Snapshots(tmp_path / "snapshots").live().id == good.id


def test_a_known_source_error_is_kept_and_a_new_one_refused(tmp_path):
    database = tmp_path / "check.duckdb"
    ingest(zip_of(tmp_path, "z.zip"), database, say=quiet)
    with duckdb.connect(str(database)) as db:
        assert problems_in(db) == []
        db.execute("UPDATE innings SET target_runs = target_runs + 2 WHERE innings = 2")
        found = problems_in(db)
        assert len(found) == 1 and found[0].startswith("targets: ")
        match_ids = []
        for (match_id,) in db.execute(
            "SELECT match_id FROM innings WHERE innings = 2 AND target_runs IS NOT NULL"
        ).fetchall():
            match_ids.append(("targets", match_id))
        assert problems_in(db, frozenset(match_ids)) == []  # read by hand, and kept


# stopped halfway: it resumes, and adds nothing twice


def test_a_refresh_stopped_halfway_resumes_and_adds_nothing_twice(
    tmp_path, monkeypatch
):
    log = MemoryJobLog()
    source = zip_of(tmp_path, "source.zip")
    real_ingest = refresh_module.ingest

    def stopped_after_one_match(zip_path, db_path, say=print):
        real_ingest(zip_path, db_path, batch_size=1, stop_after=1, say=say)
        raise KeyboardInterrupt  # the power goes, mid-load

    monkeypatch.setattr(refresh_module, "ingest", stopped_after_one_match)
    with pytest.raises(KeyboardInterrupt):
        refresh_now(setup_for(tmp_path, source), log, "2026-11-30")
    assert log.status("refresh", "2026-11-30") == "running"
    assert Snapshots(tmp_path / "snapshots").live() is None  # nothing half-made is live

    def stopped_while_building(db):
        raise KeyboardInterrupt  # and again, while building

    monkeypatch.setattr(refresh_module, "ingest", real_ingest)
    monkeypatch.setattr(refresh_module, "build_derived", stopped_while_building)
    with pytest.raises(KeyboardInterrupt):
        refresh_now(setup_for(tmp_path, source), log, "2026-11-30", stale_after=0)

    monkeypatch.undo()
    outcome = refresh_now(setup_for(tmp_path, source), log, "2026-11-30", stale_after=0)
    assert outcome.status == DONE and outcome.attempt == 3
    assert outcome.said[0].startswith("build:")  # download to check were not run again
    live = Snapshots(tmp_path / "snapshots").live()
    assert live.matches == 3 and live.balls == BALLS  # every ball once


# old snapshots are kept, so old receipts still re-check


def test_old_receipts_still_recheck_after_a_refresh(tmp_path):
    log = MemoryJobLog()
    old = good_refresh(tmp_path, log, "2026-11-30")
    snapshots = Snapshots(tmp_path / "snapshots")
    with duckdb.connect(str(snapshots.database_of(old)), read_only=True) as db:
        receipt = engines_on(db).fact("strike_rate", FARHAN).receipt
    new = good_refresh(tmp_path, log, "2026-12-01", new_match=True)
    assert new.id != old.id and new.matches == 4
    assert snapshots.get(old.id).status == KEPT  # the old one is kept
    with duckdb.connect(str(snapshots.database_of(new)), read_only=True) as db:
        problems = check_receipt(receipt, engines_on(db))
        assert problems and problems[0].startswith("other data")  # why it is kept
    saved = tmp_path / "receipts.jsonl"
    saved.write_text(to_line(receipt) + "\n", encoding="utf-8")
    assert check_by_snapshot(snapshots, saved, say=quiet) == (1, 0)


def test_the_day_37_database_becomes_the_first_snapshot(tmp_path):
    day37 = tmp_path / "day37"
    day37.mkdir()
    build(day37).close()  # the database built before any refresh, from its own zip
    setup = setup_for(tmp_path, day37 / "all_json.zip", first=day37 / "cricket.duckdb")
    outcome = refresh_now(setup, MemoryJobLog(), "2026-11-30")
    assert outcome.status == DONE and "no new matches" in outcome.said[-1]
    snapshots = Snapshots(tmp_path / "snapshots")
    live = snapshots.live()
    assert snapshots.database_of(live) == (day37 / "cricket.duckdb").resolve()
    with duckdb.connect(str(day37 / "cricket.duckdb"), read_only=True) as db:
        assert live.fingerprint == data_fingerprint(db)
    assert live.database == "../day37/cricket.duckdb"
