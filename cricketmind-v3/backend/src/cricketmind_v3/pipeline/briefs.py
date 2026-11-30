"""Running a brief (Day 132): the watchlist, on one snapshot, as a job. The scheduler runs
it after each refresh that made a new snapshot live. The watchlist is a text file, one
question a line (a line starting with # is a note): data/watchlist.txt by default.

Each question runs through the whole newsroom, the same agents and the same gate as a
question asked on the website, on the brief's own snapshot. Nobody is there to answer a
question asked back, so the newsroom goes on with its best reading.
"""

import dataclasses
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cricketmind_v3.application.newsroom.build import build_newsroom
from cricketmind_v3.application.operations.briefs import (
    JOB,
    BriefItem,
    brief_steps,
)
from cricketmind_v3.application.operations.jobs import Outcome, run_job
from cricketmind_v3.application.operations.tracing import Tracing, record_outcome
from cricketmind_v3.infrastructure.brief_files import BriefFiles
from cricketmind_v3.infrastructure.snapshots import Snapshots
from cricketmind_v3.pipeline.real_runs import read_questions


@dataclass(frozen=True, kw_only=True)
class BriefSetup:
    snapshots: Snapshots
    files: BriefFiles
    log: object  # the job log
    watchlist: Path
    make_context: Callable[[str], object]  # a fresh context on this snapshot
    gpu: object  # the lock every model run takes (one GPU)
    say: Callable[[str], None] = print


def asker(setup: BriefSetup, snapshot_id: str) -> Callable[[str], dict]:
    """One saved question through the newsroom, traced like any question."""

    def ask(question: str) -> dict:
        with setup.gpu:
            context = setup.make_context(snapshot_id)
            context = dataclasses.replace(context, ask_back=False)  # nobody to ask
            tracing = context.tracing
            if tracing is None:
                tracing = Tracing()
            graph = build_newsroom(voices=context.voices or None)
            with tracing.question(f"brief-{snapshot_id}", question) as root:
                state = graph.invoke(
                    {"question": question, "clip": None}, context=context
                )
                record_outcome(root, state, False)
            return state

    return ask


def brief_now(setup: BriefSetup, snapshot_id: str, owner: str = "") -> Outcome | None:
    """This snapshot's brief: made, or carried on after a stop, or left as it is."""
    if not setup.watchlist.exists():
        setup.say("no watchlist: no brief")
        return None
    watched = read_questions(setup.watchlist)
    if not watched:
        setup.say("the watchlist is empty: no brief")
        return None
    snapshot = setup.snapshots.get(snapshot_id)
    if snapshot is None or not snapshot.fingerprint:
        raise ValueError(f"{snapshot_id} is not a finished snapshot")
    setup.files.start(snapshot_id, snapshot.fingerprint, watched)
    questions = setup.files.get(snapshot_id)["questions"]  # as when it began

    def save_item(number: int, item: BriefItem) -> None:
        setup.files.save_item(snapshot_id, number, item)

    def finish() -> None:
        setup.files.finish(snapshot_id)

    steps = brief_steps(
        questions, asker(setup, snapshot_id), snapshot.fingerprint, save_item, finish
    )
    if not owner:
        owner = f"briefs-{uuid.uuid4().hex[:8]}"
    return run_job(setup.log, JOB, snapshot_id, steps, owner, time.time, setup.say)
