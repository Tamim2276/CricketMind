"""The data refresh (Day 127): new Cricsheet matches, checked, in a new snapshot.

Run from backend/ (the scheduler runs it every morning when it is on):
    uv run python -m cricketmind_v3.pipeline.refresh
    uv run python -m cricketmind_v3.pipeline.refresh --zip ../data/raw/all_json.zip

Its steps, each safe to run twice (Day 126), under the job log:
    download   the newest all_json.zip (resumable)
    compare    the same zip as a kept snapshot: nothing to do
    load       every match into a new database (resumable, Day 31)
    check      Day 32's checks: a new problem refuses the snapshot
    build      players, batting hands and bowler types, the derived tables
    register   its fingerprint and counts, kept
    switch     made live, in one step
    tidy       the zip kept beside its database
Only "switch" changes what the system answers from, so anything that fails before it
leaves the last good snapshot live. A snapshot is named by its zip's SHA-256, so the same
zip on another day lands in the same folder and loads in no time.
"""

import argparse
import os
import shutil
import sys
import time
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import duckdb

from cricketmind_v3.application.operations.jobs import (
    STALE_AFTER,
    NothingToDo,
    Outcome,
    Step,
    run_job,
)
from cricketmind_v3.infrastructure.snapshot import data_fingerprint
from cricketmind_v3.infrastructure.snapshots import (
    KEPT,
    REFUSED,
    Snapshot,
    Snapshots,
)
from cricketmind_v3.pipeline.attributes import (
    build_attributes,
    read_hand_labels,
    read_player_meta,
)
from cricketmind_v3.pipeline.derived import build_derived
from cricketmind_v3.pipeline.ingest import fingerprint, ingest
from cricketmind_v3.pipeline.players import build_players
from cricketmind_v3.pipeline.quality import CHECKS

# Matches whose own numbers disagree in Cricsheet itself (Day 37, L-030): a target or a
# margin off by 1-3 runs, all associate matches, kept as published. Any other row that
# breaks a must-hold rule refuses the snapshot. A new one is added here only after the
# raw file is read by hand, as on Day 37.
KNOWN_SOURCE_ERRORS = frozenset(
    {
        ("targets", "1494140"),
        ("targets", "1457218"),
        ("targets", "1318395"),
        ("winning margins", "1506668"),
        ("winning margins", "1495657"),
        ("winning margins", "1536405"),
        ("winning margins", "1318396"),
    }
)
JOB = "refresh"


class Refused(Exception):
    """The new data broke a rule: it is kept out, and the live snapshot stays."""


@dataclass(frozen=True, kw_only=True)
class RefreshSetup:
    snapshots: Snapshots
    fetch: Callable[[Path], object]  # saves the newest zip at the path it is given
    player_meta: Path
    hand_labels: Path | None = None
    first: Path | None = None  # the database built on Day 37, before any refresh
    known: frozenset = KNOWN_SOURCE_ERRORS
    say: Callable[[str], None] = print


def problems_in(db, known: frozenset = KNOWN_SOURCE_ERRORS) -> list[str]:
    """Every must-hold check of Day 32, less the source's own known errors."""
    found = []
    for check in CHECKS:
        if not check.must_be_zero:
            continue
        rows = db.execute(f"SELECT match_id FROM ({check.sql}) AS broken").fetchall()
        matches = []
        for (match_id,) in rows:
            if (check.name, str(match_id)) in known:
                continue
            if str(match_id) not in matches:
                matches.append(str(match_id))
        if matches:
            shown = ", ".join(matches[:5])
            found.append(f"{check.name}: {len(matches)} matches (e.g. {shown})")
    return found


def counts(db) -> tuple[int, int]:
    matches = db.execute("SELECT COUNT(*) FROM loaded").fetchone()[0]
    balls = db.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
    return matches, balls


class Refresh:
    """One refresh, for one key (the day). Every step works out what it needs from the
    files, never from memory, so any step can be the first after a stop."""

    def __init__(self, setup: RefreshSetup, key: str) -> None:
        self.setup = setup
        self.snapshots = setup.snapshots
        self.zip = self.snapshots.folder / "downloads" / f"{key}.zip"

    def steps(self) -> list[Step]:
        return [
            Step(name="download", run=self.download),
            Step(name="compare", run=self.compare),
            Step(name="load", run=self.load),
            Step(name="check", run=self.check),
            Step(name="build", run=self.build),
            Step(name="register", run=self.register),
            Step(name="switch", run=self.switch),
            Step(name="tidy", run=self.tidy),
        ]

    # where things are

    def _sha(self) -> str:
        return fingerprint(self.zip)[0]

    def _id(self) -> str:
        return self._sha()[:12]

    def _database(self) -> Path:
        return self.snapshots.folder / self._id() / "cricket.duckdb"

    # the steps

    def download(self) -> str:
        self.setup.fetch(self.zip)
        return f"{self.zip.stat().st_size:,} bytes"

    def compare(self) -> str:
        self.adopt_first()
        sha = self._sha()
        known = self.snapshots.with_zip(sha)
        if known is not None:
            self.zip.unlink(missing_ok=True)
            raise NothingToDo(f"no new matches: the zip is snapshot {known.id}'s")
        return f"new data, snapshot {sha[:12]}"

    def load(self) -> str:
        database = self._database()
        database.parent.mkdir(parents=True, exist_ok=True)
        try:
            report = ingest(self.zip, database, say=self.setup.say)
        except zipfile.BadZipFile as problem:
            self._refuse(f"the zip is broken: {problem}")
            raise Refused(f"the zip is broken: {problem}") from None
        return (
            f"{report.loaded_now} matches added now, {report.already_done} already in, "
            f"{report.problems_now} unreadable"
        )

    def check(self) -> str:
        with duckdb.connect(str(self._database()), read_only=True) as db:
            problems = problems_in(db, self.setup.known)
            matches, _ = counts(db)
        live = self.snapshots.live()
        if live is not None and matches < live.matches:
            problems.append(
                f"fewer matches than the live snapshot: {matches} < {live.matches}"
            )
        if problems:
            why = "; ".join(problems)
            self._refuse(why)
            raise Refused(why)
        return f"every rule holds on {matches} matches"

    def build(self) -> str:
        with duckdb.connect(str(self._database())) as db:
            players = build_players(db)
            hand = []
            if self.setup.hand_labels is not None and self.setup.hand_labels.exists():
                hand = read_hand_labels(self.setup.hand_labels)
            build_attributes(db, read_player_meta(self.setup.player_meta), hand)
            build_derived(db)
        return f"{players} players, attributes and derived tables"

    def register(self) -> str:
        with duckdb.connect(str(self._database()), read_only=True) as db:
            data = data_fingerprint(db)
            matches, balls = counts(db)
        self.snapshots.save(
            Snapshot(
                id=self._id(),
                zip_sha256=self._sha(),
                database=self.snapshots.relative(self._database()),
                fingerprint=data,
                matches=matches,
                balls=balls,
                status=KEPT,
            )
        )
        return f"snapshot {self._id()}: {matches} matches, data {data[:12]}"

    def switch(self) -> str:
        self.snapshots.switch(self._id())
        return f"live: {self._id()}"

    def tidy(self) -> str:
        """The zip beside its database (its SHA-256 names the snapshot); refused
        snapshots' databases and older days' downloads deleted, the reasons kept."""
        kept = self._database().parent / "all_json.zip"
        if self.zip.exists():
            os.replace(self.zip, kept)
        removed = 0
        for snapshot in self.snapshots.all():
            if snapshot.status != REFUSED:
                continue
            database = self.snapshots.database_of(snapshot)
            if database.exists():
                database.unlink()
                removed += 1
        for old in sorted(self.zip.parent.glob("*.zip*")):
            if old.name < self.zip.name:  # an earlier day's: ISO dates sort in order
                old.unlink()
                removed += 1
        return (
            f"zip kept at {kept.parent.name}/{kept.name}; {removed} old files removed"
        )

    # helpers

    def _refuse(self, why: str) -> None:
        self.snapshots.save(
            Snapshot(
                id=self._id(),
                zip_sha256=self._sha(),
                database=self.snapshots.relative(self._database()),
                status=REFUSED,
                why=why,
            )
        )

    def adopt_first(self) -> None:
        """The database built on Day 37 becomes the first snapshot, so the refresh can
        compare with it and its receipts can still re-check."""
        first = self.setup.first
        if self.snapshots.all() or first is None or not Path(first).exists():
            return
        with duckdb.connect(str(first), read_only=True) as db:
            sha = db.execute("SELECT zip_sha256 FROM snapshot").fetchone()[0]
            data = data_fingerprint(db)
            matches, balls = counts(db)
        self.snapshots.save(
            Snapshot(
                id=sha[:12],
                zip_sha256=sha,
                database=self.snapshots.relative(Path(first)),
                fingerprint=data,
                matches=matches,
                balls=balls,
                status=KEPT,
            )
        )
        self.snapshots.switch(sha[:12])
        self.setup.say(f"the first database is snapshot {sha[:12]}")


def refresh_now(
    setup: RefreshSetup,
    log,
    key: str,
    owner: str = "",
    stale_after: float = STALE_AFTER,
) -> Outcome:
    """The refresh as a job: run under the log, so a stop resumes and a finished day
    is not run again."""
    if not owner:
        owner = f"refresh-{uuid.uuid4().hex[:8]}"
    steps = Refresh(setup, key).steps()
    return run_job(
        log, JOB, key, steps, owner, time.time, setup.say, stale_after=stale_after
    )


def copy_from(source: Path) -> Callable[[Path], object]:
    """A fetch that copies a zip already on disk (for a zip downloaded by hand)."""

    def fetch(path: Path) -> object:
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        shutil.copyfile(source, part)
        os.replace(part, path)
        return path

    return fetch


def main(arguments: list[str]) -> int:
    from cricketmind_v3.api.settings import load_settings
    from cricketmind_v3.infrastructure.download import CRICSHEET, download
    from cricketmind_v3.infrastructure.scheduler import today
    from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog

    parser = argparse.ArgumentParser(description="Refresh the cricket data.")
    parser.add_argument("--zip", help="a zip already downloaded, instead of fetching")
    parser.add_argument("--key", help="the run's key (default: today)")
    options = parser.parse_args(arguments)
    settings = load_settings()

    def fetch(path: Path) -> object:
        return download(CRICSHEET, path)

    if options.zip:
        fetch = copy_from(Path(options.zip))
    setup = RefreshSetup(
        snapshots=Snapshots(settings.snapshots),
        fetch=fetch,
        player_meta=settings.player_meta,
        hand_labels=settings.hand_labels,
        first=settings.database,
    )
    key = options.key or today(settings.timezone)
    outcome = refresh_now(setup, SqliteJobLog(settings.jobs), key)
    print(f"refresh {key}: {outcome.status}")
    if outcome.status == "failed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
