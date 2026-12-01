"""The match reports, kept (Day 140): one JSON file for each match in data/reports_feed/,
written whole in one step. A match has one report; writing it again changes nothing."""

import json
import os
from pathlib import Path


class ReportFiles:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def _path(self, match_id: str) -> Path:
        return self.folder / f"{match_id}.json"

    def has(self, match_id: str) -> bool:
        return self._path(match_id).exists()

    def save(self, match_id: str, data: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(match_id)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as out:
            json.dump(data, out, indent=2, default=str)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)

    def get(self, match_id: str) -> dict | None:
        path = self._path(match_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def latest(self, limit: int = 30) -> list[dict]:
        """The newest matches' reports first."""
        found = []
        if not self.folder.exists():
            return found
        for path in self.folder.glob("*.json"):
            found.append(json.loads(path.read_text(encoding="utf-8")))
        found.sort(key=by_day)
        found.reverse()  # the newest first
        return found[:limit]


def by_day(report: dict) -> tuple[str, str]:
    match = report["match"]
    return (match["date"], match["match_id"])
