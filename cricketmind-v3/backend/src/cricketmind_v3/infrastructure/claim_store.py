"""Saved reviews, their claims and their notices (Day 134): SQLite, a new connection for
each call (the API's threads and the scheduler share it). A claim is kept as JSON; a
notice is kept once for each claim and each snapshot, so watching twice adds nothing."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from cricketmind_v3.application.operations.claim_watch import (
    Notice,
    SavedClaim,
    notice_as_data,
    notice_from_data,
    saved_as_data,
    saved_from_data,
)

TABLES = (
    """
    CREATE TABLE IF NOT EXISTS reviews (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        answer TEXT NOT NULL,
        made TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS claims (
        id TEXT PRIMARY KEY,
        review TEXT NOT NULL,
        body TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS notices (
        claim TEXT NOT NULL,
        data TEXT NOT NULL,
        body TEXT NOT NULL,
        made TEXT NOT NULL,
        PRIMARY KEY (claim, data)
    )
    """,
)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class _Connection:
    """Closed at the end of each use, or Windows keeps the file locked."""

    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path, timeout=30)

    def __enter__(self) -> sqlite3.Connection:
        return self.db

    def __exit__(self, kind, problem, trace) -> None:
        if kind is None:
            self.db.commit()
        else:
            self.db.rollback()  # half a change is never kept
        self.db.close()


class ClaimStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            for create in TABLES:
                db.execute(create)

    def _open(self) -> _Connection:
        return _Connection(str(self.path))

    def save_review(
        self, review_id: str, text: str, answer: str, claims: list[SavedClaim]
    ) -> None:
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?)",
                (review_id, text, answer, now()),
            )
            for saved in claims:
                db.execute(
                    "INSERT OR REPLACE INTO claims VALUES (?, ?, ?)",
                    (saved.id, saved.review, json.dumps(saved_as_data(saved))),
                )

    def review(self, review_id: str) -> dict | None:
        with self._open() as db:
            row = db.execute(
                "SELECT id, text, answer, made FROM reviews WHERE id = ?", (review_id,)
            ).fetchone()
        if row is None:
            return None
        return {"id": row[0], "text": row[1], "answer": row[2], "made": row[3]}

    def claims(self, review_id: str | None = None) -> list[SavedClaim]:
        with self._open() as db:
            if review_id is None:
                rows = db.execute("SELECT body FROM claims ORDER BY id").fetchall()
            else:
                rows = db.execute(
                    "SELECT body FROM claims WHERE review = ? ORDER BY id", (review_id,)
                ).fetchall()
        found = []
        for (body,) in rows:
            found.append(saved_from_data(json.loads(body)))
        return found

    def save_watch(
        self, updated: list[SavedClaim], notices: list[Notice]
    ) -> list[Notice]:
        """One watch's claims and notices, kept together or not at all: a stop between
        them would leave a claim updated and its notice lost. The notices new this time
        come back."""
        added = []
        with self._open() as db:
            for notice in notices:
                done = db.execute(
                    "INSERT OR IGNORE INTO notices VALUES (?, ?, ?, ?)",
                    (
                        notice.claim,
                        notice.data,
                        json.dumps(notice_as_data(notice)),
                        now(),
                    ),
                )
                if done.rowcount == 1:
                    added.append(notice)
            for saved in updated:
                db.execute(
                    "UPDATE claims SET body = ? WHERE id = ?",
                    (json.dumps(saved_as_data(saved)), saved.id),
                )
        return added

    def add_notice(self, notice: Notice) -> bool:
        """False when this claim already has its notice for this snapshot."""
        with self._open() as db:
            done = db.execute(
                "INSERT OR IGNORE INTO notices VALUES (?, ?, ?, ?)",
                (notice.claim, notice.data, json.dumps(notice_as_data(notice)), now()),
            )
            return done.rowcount == 1

    def notices(self, claim_id: str | None = None) -> list[Notice]:
        with self._open() as db:
            if claim_id is None:
                rows = db.execute("SELECT body FROM notices ORDER BY made").fetchall()
            else:
                rows = db.execute(
                    "SELECT body FROM notices WHERE claim = ? ORDER BY made",
                    (claim_id,),
                ).fetchall()
        found = []
        for (body,) in rows:
            found.append(notice_from_data(json.loads(body)))
        return found
