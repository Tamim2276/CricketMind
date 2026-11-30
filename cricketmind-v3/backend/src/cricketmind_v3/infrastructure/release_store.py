"""The releases' record (Day 129): every release judged, and a copy of every prompt file
it was made of, kept by its SHA-256, so any passing release can be restored exactly.

    data/releases/releases.json      every release, oldest first
    data/releases/prompts/<sha256>   each prompt file's text, once
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path

from cricketmind_v3.application.operations.releases import (
    PASSED,
    Release,
    release_id,
)


def prompt_files(root: Path) -> dict[str, bytes]:
    """Every file under the prompts folder, by its path inside it ("specialists/x.txt")."""
    found = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            found[path.relative_to(root).as_posix()] = path.read_bytes()
    return found


def hashes(files: dict[str, bytes]) -> dict[str, str]:
    found = {}
    for name, content in files.items():
        found[name] = hashlib.sha256(content).hexdigest()
    return found


def _write_whole(path: Path, content: bytes) -> None:
    """A file written in one step: a stop leaves the old file or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


class ReleaseStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.path = self.folder / "releases.json"
        self.blobs = self.folder / "prompts"

    def all(self) -> list[Release]:
        if not self.path.exists():
            return []
        found = []
        for row in json.loads(self.path.read_text(encoding="utf-8")):
            row["lies_caught"] = tuple(row["lies_caught"])
            row["why"] = tuple(row["why"])
            found.append(Release(**row))
        return found

    def get(self, release_id: str) -> Release | None:
        for release in self.all():
            if release.id == release_id:
                return release
        return None

    def passed(self, release_id: str) -> bool:
        release = self.get(release_id)
        return release is not None and release.status == PASSED

    def last_passing(self, other_than: str = "") -> Release | None:
        """The newest release that passed (not counting `other_than`)."""
        found = None
        for release in self.all():
            if release.status == PASSED and release.id != other_than:
                found = release  # the list is oldest first: the last one wins
        return found

    def record(self, release: Release, files: dict[str, bytes]) -> None:
        """The release, and its prompt files' text; judged again, it moves to the end."""
        for content in files.values():
            blob = self.blobs / hashlib.sha256(content).hexdigest()
            if not blob.exists():
                _write_whole(blob, content)
        rows = []
        for old in self.all():
            if old.id != release.id:
                rows.append(dataclasses.asdict(old))
        rows.append(dataclasses.asdict(release))
        _write_whole(self.path, json.dumps(rows, indent=2).encode("utf-8"))

    def restore(self, release_id: str, root: Path) -> list[str]:
        """Make the prompts folder exactly as it was in this release: each file's text
        written back, and any file the release did not have taken out. Git still has
        every version; this undoes a refused change in one step."""
        release = self.get(release_id)
        if release is None or release.status != PASSED:
            raise ValueError(f"{release_id} is not a release that passed")
        changed = []
        now = prompt_files(root)
        for name, sha in release.prompts.items():
            blob = self.blobs / sha
            if not blob.exists():
                raise ValueError(f"the text of {name} ({sha[:12]}) was not kept")
            if now.get(name) is None or hashlib.sha256(now[name]).hexdigest() != sha:
                _write_whole(Path(root) / name, blob.read_bytes())
                changed.append(name)
        for name in now:
            if name not in release.prompts:
                (Path(root) / name).unlink()
                changed.append(name)
        return changed


def current_release(root: Path, model: str) -> tuple[str, dict[str, bytes], dict]:
    """The release in use now: (its id, its prompt files, their SHA-256s)."""
    files = prompt_files(root)
    prompts = hashes(files)
    return release_id(prompts, model), files, prompts


class ReleaseNotPassed(SystemExit):
    """The live app does not start on a release the gate has not passed."""


def require_passing_release(folder: Path, root: Path, model: str) -> str:
    """The id of the release in use, if it passed the gate with the real model (the demo
    model tests only the code's checks); otherwise the app stops."""
    found, _files, _prompts = current_release(root, model)
    release = ReleaseStore(folder).get(found)
    if release is None or release.status != PASSED or release.scored_with == "demo":
        raise ReleaseNotPassed(
            f"release {found} (these prompt files and {model}) has not passed the "
            "evaluation gate with the real model. From backend/: "
            "uv run python scripts/release.py check --real"
        )
    return found
