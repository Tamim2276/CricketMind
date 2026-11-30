"""The briefs, kept (Day 132): one JSON file for each snapshot's brief, in data/briefs/,
written whole after each answer, so a power cut leaves the old file or the new one."""

import dataclasses
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from cricketmind_v3.application.operations.briefs import BriefItem


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class BriefFiles:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def _path(self, snapshot: str) -> Path:
        return self.folder / f"{snapshot}.json"

    def get(self, snapshot: str) -> dict | None:
        path = self._path(snapshot)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, snapshot: str, brief: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(snapshot)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as out:
            json.dump(brief, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)

    def start(self, snapshot: str, fingerprint: str, questions: list[str]) -> None:
        """A brief for this snapshot, if there is none yet."""
        if self.get(snapshot) is not None:
            return  # begun before a stop: carry on with it
        self._write(
            snapshot,
            {
                "snapshot": snapshot,
                "data": fingerprint,
                "started": now(),
                "finished": None,
                "questions": list(questions),
                "items": {},
            },
        )

    def save_item(self, snapshot: str, number: int, item: BriefItem) -> None:
        brief = self.get(snapshot)
        brief["items"][str(number)] = dataclasses.asdict(item)
        self._write(snapshot, brief)

    def finish(self, snapshot: str) -> None:
        brief = self.get(snapshot)
        if brief["finished"] is None:
            brief["finished"] = now()
            self._write(snapshot, brief)

    def all(self) -> list[dict]:
        """Every finished brief, newest first."""
        found = []
        for path in self.folder.glob("*.json"):
            brief = json.loads(path.read_text(encoding="utf-8"))
            if brief["finished"] is not None:
                found.append(brief)
        found.sort(key=finished_at, reverse=True)
        return found


def finished_at(brief: dict) -> str:
    return brief["finished"]
