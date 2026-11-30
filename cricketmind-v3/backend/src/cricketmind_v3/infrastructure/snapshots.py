"""The snapshots (Day 127): every database the system has answered from, and which one
is live.

One file, registry.json, beside the snapshot folders. It is always replaced whole, in one
atomic step (os.replace), so the live snapshot switches all at once or not at all, even
at a power cut. Old snapshots are kept: a receipt names its snapshot's fingerprint, and
it re-checks on that snapshot's database (D-032).
"""

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

KEPT = "kept"
REFUSED = "refused"


@dataclass(frozen=True, kw_only=True)
class Snapshot:
    id: str  # "2026-11-30-2c0b9c7d4f86": the day it was made, and its zip's SHA-256
    zip_sha256: str
    database: str  # the DuckDB file, relative to the registry's folder
    fingerprint: str = ""  # the data fingerprint its receipts name
    matches: int = 0
    balls: int = 0
    made: str = ""  # when it was registered (ISO 8601, UTC)
    status: str = KEPT  # kept, or refused (and never live)
    why: str = ""  # why it was refused


class Snapshots:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.path = self.folder / "registry.json"

    def _read(self) -> dict:
        if not self.path.exists():
            return {"live": "", "snapshots": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, registry: dict) -> None:
        """The whole file, in one step: a stop leaves the old file or the new one."""
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as out:
            json.dump(registry, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(10):
            try:
                os.replace(temporary, self.path)
                return
            except PermissionError:  # Windows: a reader has the file open
                if attempt == 9:
                    raise
                time.sleep(0.1)

    def all(self) -> list[Snapshot]:
        found = []
        for row in self._read()["snapshots"]:
            found.append(Snapshot(**row))
        return found

    def get(self, snapshot_id: str) -> Snapshot | None:
        for snapshot in self.all():
            if snapshot.id == snapshot_id:
                return snapshot
        return None

    def live(self) -> Snapshot | None:
        live_id = self._read()["live"]
        if not live_id:
            return None
        return self.get(live_id)

    def with_zip(self, zip_sha256: str) -> Snapshot | None:
        for snapshot in self.all():
            if snapshot.zip_sha256 == zip_sha256 and snapshot.status == KEPT:
                return snapshot
        return None

    def with_fingerprint(self, fingerprint: str) -> Snapshot | None:
        for snapshot in self.all():
            if snapshot.fingerprint == fingerprint and snapshot.status == KEPT:
                return snapshot
        return None

    def database_of(self, snapshot: Snapshot) -> Path:
        return (self.folder / snapshot.database).resolve()

    def live_database(self, fallback: Path) -> Path:
        """The live snapshot's file; before the first refresh, the database built on
        Day 37."""
        snapshot = self.live()
        if snapshot is None:
            return Path(fallback)
        return self.database_of(snapshot)

    def save(self, snapshot: Snapshot) -> None:
        """Add a snapshot, or replace the one with its id: saving twice changes nothing."""
        registry = self._read()
        if not snapshot.made:
            now = datetime.now(UTC).isoformat(timespec="seconds")
            snapshot = dataclasses.replace(snapshot, made=now)
        rows = []
        replaced = False
        for row in registry["snapshots"]:
            if row["id"] == snapshot.id:
                rows.append(dataclasses.asdict(snapshot))
                replaced = True
            else:
                rows.append(row)
        if not replaced:
            rows.append(dataclasses.asdict(snapshot))
        registry["snapshots"] = rows
        self._write(registry)

    def switch(self, snapshot_id: str) -> None:
        """Make a kept snapshot the live one, in one step."""
        snapshot = self.get(snapshot_id)
        if snapshot is None or snapshot.status != KEPT or not snapshot.fingerprint:
            raise ValueError(f"{snapshot_id} is not a finished, kept snapshot")
        registry = self._read()
        registry["live"] = snapshot_id
        self._write(registry)

    def relative(self, database: Path) -> str:
        """How the registry names a database file: relative to its own folder, so the
        project can move; a file on another drive keeps its full path."""
        try:
            named = os.path.relpath(Path(database).resolve(), self.folder.resolve())
        except ValueError:  # Windows: another drive
            named = str(Path(database).resolve())
        return Path(named).as_posix()
