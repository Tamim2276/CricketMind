"""The saved fixtures and their dossiers (Day 137): one folder for each fixture in
data/dossiers/, its fixture.json and each dossier made for it, numbered, every file
written whole in one step. Old dossiers are kept, so what changed can be shown."""

import dataclasses
import json
import os
from pathlib import Path

from cricketmind_v3.domain.dossier import Fixture


def _write_whole(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


def fixture_from_data(data: dict) -> Fixture:
    squads = {}
    for team, players in data.get("squads", {}).items():
        squads[team] = tuple(players)
    fields = dict(data)
    fields["squads"] = squads
    return Fixture(**fields)


class DossierFiles:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def save_fixture(self, fixture: Fixture) -> None:
        text = json.dumps(dataclasses.asdict(fixture), indent=2)
        _write_whole(self.folder / fixture.id / "fixture.json", text)

    def fixture(self, fixture_id: str) -> Fixture | None:
        path = self.folder / fixture_id / "fixture.json"
        if not path.exists():
            return None
        return fixture_from_data(json.loads(path.read_text(encoding="utf-8")))

    def fixtures(self) -> list[Fixture]:
        """Every saved fixture, soonest first."""
        found = []
        if not self.folder.exists():
            return found
        for path in sorted(self.folder.glob("*/fixture.json")):
            found.append(
                fixture_from_data(json.loads(path.read_text(encoding="utf-8")))
            )
        found.sort(key=day_of)
        return found

    def versions(self, fixture_id: str) -> int:
        return len(list((self.folder / fixture_id).glob("dossier-*.json")))

    def save_dossier(self, fixture_id: str, data: dict) -> int:
        version = self.versions(fixture_id) + 1
        path = self.folder / fixture_id / f"dossier-{version:03d}.json"
        _write_whole(path, json.dumps(data, indent=2, default=str))
        return version

    def latest(self, fixture_id: str) -> dict | None:
        version = self.versions(fixture_id)
        if version == 0:
            return None
        path = self.folder / fixture_id / f"dossier-{version:03d}.json"
        return json.loads(path.read_text(encoding="utf-8"))


def day_of(fixture: Fixture) -> str:
    return fixture.date
