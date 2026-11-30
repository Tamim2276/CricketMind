"""The job log (Day 126): SQLite, one row per run of a job and one per finished step.

A new connection for every call, so any thread, and another process, can use the log at
once. A run is claimed inside one write lock (BEGIN IMMEDIATE), so two copies of a job
can never both think they hold it.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from cricketmind_v3.application.operations.jobs import RUNNING

TABLES = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        job TEXT NOT NULL,
        key TEXT NOT NULL,
        status TEXT NOT NULL,
        owner TEXT NOT NULL,
        beat REAL NOT NULL,
        attempts INTEGER NOT NULL,
        started TEXT NOT NULL,
        finished TEXT,
        note TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (job, key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS steps (
        job TEXT NOT NULL,
        key TEXT NOT NULL,
        step TEXT NOT NULL,
        said TEXT NOT NULL,
        finished TEXT NOT NULL,
        PRIMARY KEY (job, key, step)
    )
    """,
)


def when(seconds: float) -> str:
    """A time as ISO 8601 in UTC: it sorts in time order."""
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


class SqliteJobLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            for create in TABLES:
                db.execute(create)

    def _open(self) -> "_Connection":
        # autocommit: every transaction below is begun and ended by hand
        return _Connection(self.path)

    def status(self, job: str, key: str) -> str | None:
        with self._open() as db:
            row = db.execute(
                "SELECT status FROM runs WHERE job = ? AND key = ?", (job, key)
            ).fetchone()
        if row is None:
            return None
        return row[0]

    def claim(
        self, job: str, key: str, owner: str, now: float, stale_after: float
    ) -> int | None:
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")  # the write lock: one claimer at a time
            try:
                row = db.execute(
                    "SELECT status, owner, beat, attempts FROM runs "
                    "WHERE job = ? AND key = ?",
                    (job, key),
                ).fetchone()
                if row is None:
                    db.execute(
                        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, 1, ?, NULL, '')",
                        (job, key, RUNNING, owner, now, when(now)),
                    )
                    db.execute("COMMIT")
                    return 1
                status, holder, beat, attempts = row
                alive = now - beat < stale_after
                if status == RUNNING and holder != owner and alive:
                    db.execute("COMMIT")
                    return None
                db.execute(
                    "UPDATE runs SET status = ?, owner = ?, beat = ?, attempts = ?, "
                    "finished = NULL, note = '' WHERE job = ? AND key = ?",
                    (RUNNING, owner, now, attempts + 1, job, key),
                )
                db.execute("COMMIT")
                return attempts + 1
            except Exception:
                db.execute("ROLLBACK")
                raise

    def beat(self, job: str, key: str, owner: str, now: float) -> None:
        with self._open() as db:
            db.execute(
                "UPDATE runs SET beat = ? WHERE job = ? AND key = ? AND owner = ?",
                (now, job, key, owner),
            )

    def step_done(self, job: str, key: str, step: str) -> bool:
        with self._open() as db:
            row = db.execute(
                "SELECT 1 FROM steps WHERE job = ? AND key = ? AND step = ?",
                (job, key, step),
            ).fetchone()
        return row is not None

    def finish_step(self, job: str, key: str, step: str, said: str) -> None:
        now = datetime.now(UTC).timestamp()
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO steps VALUES (?, ?, ?, ?, ?)",
                (job, key, step, said, when(now)),
            )

    def finish(self, job: str, key: str, status: str, note: str, now: float) -> None:
        with self._open() as db:
            db.execute(
                "UPDATE runs SET status = ?, note = ?, beat = ?, finished = ? "
                "WHERE job = ? AND key = ?",
                (status, note, now, when(now), job, key),
            )

    def runs(self, limit: int = 50) -> list[dict]:
        """The latest runs, newest first: for the journal and the monitor."""
        with self._open() as db:
            rows = db.execute(
                "SELECT job, key, status, attempts, started, finished, note FROM runs "
                "ORDER BY started DESC LIMIT ?",
                (limit,),
            ).fetchall()
        found = []
        for job, key, status, attempts, started, finished, note in rows:
            found.append(
                {
                    "job": job,
                    "key": key,
                    "status": status,
                    "attempts": attempts,
                    "started": started,
                    "finished": finished,
                    "note": note,
                }
            )
        return found


class _Connection:
    """sqlite3's own `with` commits but never closes; this one closes, or Windows keeps
    the file locked."""

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(str(path), timeout=30, isolation_level=None)

    def __enter__(self) -> sqlite3.Connection:
        return self.db

    def __exit__(self, *problem) -> None:
        self.db.close()
