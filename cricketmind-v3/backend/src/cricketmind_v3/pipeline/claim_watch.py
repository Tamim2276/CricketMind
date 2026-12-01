"""Claim watch as a job (Day 134): after each refresh, every saved claim is reviewed on
the new live snapshot. One run for each snapshot (the job log's key), and a notice is
kept once for each claim and snapshot, so running it twice adds nothing."""

import time
import uuid
from collections.abc import Callable

from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.operations.claim_watch import watch
from cricketmind_v3.application.operations.jobs import Outcome, Step, run_job

JOB = "claim watch"


def watch_now(
    store,
    context,
    data: str,
    log,
    snapshot_id: str,
    say: Callable[[str], None] = print,
    owner: str = "",
) -> Outcome:
    """Every saved claim, reviewed on this snapshot; each changed verdict a notice."""

    def review_again() -> str:
        source = RoutedSource(context.engines, context.perception)
        updated, notices = watch(
            store.claims(),
            source,
            context.shortlist,
            context.matches,
            data,
            context.data_begins,
        )
        added = store.save_watch(updated, notices)
        for notice in added:
            say(notice.text)
        return f"{len(updated)} claims reviewed again, {len(added)} new notices"

    if not owner:
        owner = f"watch-{uuid.uuid4().hex[:8]}"
    steps = [Step(name="review", run=review_again)]
    return run_job(log, JOB, snapshot_id, steps, owner, time.time, say)
