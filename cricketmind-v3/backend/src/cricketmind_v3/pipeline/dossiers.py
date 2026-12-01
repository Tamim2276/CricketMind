"""Making a dossier as a job (Day 137): when a fixture is saved, and again after each
refresh until match day. One run for each fixture and snapshot (the job log's key); each
dossier is kept, with what changed since the one before."""

import dataclasses
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from cricketmind_v3.application.operations.jobs import Outcome, Step, run_job
from cricketmind_v3.application.products.dossier import build_dossier, changes

JOB = "dossier"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def make_dossier(
    files,
    fixture_id: str,
    context,
    snapshot_id: str,
    log,
    say: Callable[[str], None] = print,
    owner: str = "",
) -> Outcome:
    def build() -> str:
        fixture = files.fixture(fixture_id)
        if fixture is None:
            raise ValueError(f"no fixture called {fixture_id}")
        before = files.latest(fixture_id)
        if before is not None and before.get("snapshot") == snapshot_id:
            # stopped after saving, before the log heard: it is made already
            return f"dossier {files.versions(fixture_id)} was made on this data"
        dossier = build_dossier(fixture, context, now())
        data = dataclasses.asdict(dossier)
        data["snapshot"] = snapshot_id
        data["changed"] = list(changes(before, data))
        version = files.save_dossier(fixture_id, data)
        return (
            f"dossier {version}: {len(dossier.players)} players, "
            f"{len(dossier.suggestions)} suggestions, {len(data['changed'])} changes"
        )

    if not owner:
        owner = f"dossier-{uuid.uuid4().hex[:8]}"
    key = f"{fixture_id}:{snapshot_id}"
    return run_job(
        log, JOB, key, [Step(name="build", run=build)], owner, time.time, say
    )


def upcoming(files, today: str) -> list:
    """The fixtures not yet played: their dossiers are made again after each refresh."""
    found = []
    for fixture in files.fixtures():
        if fixture.date >= today:
            found.append(fixture)
    return found
