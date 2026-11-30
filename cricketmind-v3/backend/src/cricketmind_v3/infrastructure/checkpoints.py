"""Durable runs (Day 88, invariant I12): the state is saved after every step, so a run
stopped by a power cut resumes where it stopped.

LangGraph's checkpointer saves the state; this file decides how. Its own serializer turns
tuples into lists, and CricketMind's records refuse lists (a Finding's claims must be a
tuple), so the state is pickled whole. With `langgraph-checkpoint-sqlite` installed the
checkpoints go to SQLite; without it, to one file written whole after every step.
"""

import os
import pickle
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

PICKLED = "pickle"


class PickleSerde:
    """The state as Python saves it: every tuple and record comes back as it was. Only
    for our own files: a pickle from elsewhere is never loaded."""

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        return PICKLED, pickle.dumps(obj)

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        kind, raw = data
        if kind != PICKLED:
            raise ValueError(f"a checkpoint saved as {kind}, not as {PICKLED}")
        return pickle.loads(raw)


class FileSaver(InMemorySaver):
    """InMemorySaver that writes everything to one file after every change, atomically:
    a run killed halfway leaves the last good file behind."""

    def __init__(self, path: Path) -> None:
        super().__init__(serde=PickleSerde())
        self.path = Path(path)
        # specialists run side by side, and each saves its writes: one save at a time
        self.one_at_a_time = threading.RLock()
        if self.path.exists():
            saved = pickle.loads(self.path.read_bytes())
            for thread, spaces in saved["storage"].items():
                for space, checkpoints in spaces.items():
                    self.storage[thread][space].update(checkpoints)
            for key, value in saved["writes"].items():
                self.writes[key] = dict(value)
            self.blobs.update(saved["blobs"])

    def put(self, config, checkpoint, metadata, new_versions):
        with self.one_at_a_time:
            saved = super().put(config, checkpoint, metadata, new_versions)
            self._save()
        return saved

    def put_writes(self, config, writes, task_id, task_path=""):
        with self.one_at_a_time:
            super().put_writes(config, writes, task_id, task_path)
            self._save()

    def delete_thread(self, thread_id: str) -> None:
        with self.one_at_a_time:
            super().delete_thread(thread_id)
            self._save()

    def _save(self) -> None:
        storage = {}
        for thread, spaces in self.storage.items():
            storage[thread] = {}
            for space, checkpoints in spaces.items():
                storage[thread][space] = dict(checkpoints)
        writes = {}
        for key, value in self.writes.items():
            writes[key] = dict(value)
        saved = {"storage": storage, "writes": writes, "blobs": dict(self.blobs)}
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_bytes(pickle.dumps(saved))
        for attempt in range(10):
            try:
                os.replace(temporary, self.path)  # all or nothing, even in a power cut
                return
            except PermissionError:
                # Windows: another program (a virus scanner) may hold the file a moment
                if attempt == 9:
                    raise
                time.sleep(0.05)


def sqlite_available() -> bool:
    try:
        import langgraph.checkpoint.sqlite  # noqa: F401
    except ImportError:
        return False
    return True


def close_checkpointer(saver) -> None:
    """Close what a saver holds open: SQLite's connection keeps its file locked on
    Windows until it is closed. A file saver holds nothing open."""
    connection = getattr(saver, "conn", None)
    if connection is not None:
        connection.close()


def make_checkpointer(path: Path):
    """SQLite when its package is installed (`uv add langgraph-checkpoint-sqlite`); one
    file written after every step otherwise. Both survive a power cut."""
    if sqlite_available():
        from langgraph.checkpoint.sqlite import SqliteSaver

        connection = sqlite3.connect(str(path), check_same_thread=False)
        return SqliteSaver(connection, serde=PickleSerde())
    return FileSaver(path)
