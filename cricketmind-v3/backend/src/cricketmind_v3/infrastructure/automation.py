"""The jobs that run on their own (Phase 6A), put on the scheduler beside the API.

    refresh   every day at REFRESH_AT: new matches into a new snapshot (Day 127)
    claims    after each refresh: every saved claim reviewed again (Day 134)
    dossiers  after each refresh: every fixture not yet played, made again (Day 137)
    reports   after each refresh: a report on each new match you watch (Day 140)
    briefs    after each refresh: the watchlist on the live snapshot, once (Day 132)
    monitor   every hour: the day's numbers from the traces, and alerts (Day 131)

Each runs under the job log, so a run killed by a power cut runs again when the app
starts, and a finished one never runs twice (Day 126). Nothing here runs unless
CRICKETMIND_SCHEDULE=on.
"""

import datetime
import logging
import time
import uuid

from cricketmind_v3.application.operations.jobs import Outcome, Step, run_job
from cricketmind_v3.infrastructure.brief_files import BriefFiles
from cricketmind_v3.infrastructure.download import CRICSHEET, download
from cricketmind_v3.infrastructure.scheduler import (
    Timetable,
    make_scheduler,
    this_hour,
    today,
)
from cricketmind_v3.infrastructure.snapshots import Snapshots
from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog
from cricketmind_v3.pipeline.briefs import BriefSetup, brief_now
from cricketmind_v3.pipeline.claim_watch import watch_now
from cricketmind_v3.pipeline.dossiers import make_dossier, upcoming
from cricketmind_v3.pipeline.match_reports import report_new
from cricketmind_v3.pipeline.monitor import monitor_now
from cricketmind_v3.pipeline.refresh import RefreshSetup, refresh_now

log = logging.getLogger("cricketmind.jobs")
REPORT_DAYS = 30  # a report on each watched match of the last month that has none


def say(line: str) -> None:
    log.info(line)


def warn(line: str) -> None:
    log.warning(line)


def scheduler_for(settings, container):
    """Every job, wired to the live container and the job log."""
    jobs_log = SqliteJobLog(settings.jobs)
    snapshots = Snapshots(settings.snapshots)
    owner = f"api-{uuid.uuid4().hex[:8]}"  # this process, in the job log

    def fetch(path) -> object:
        return download(CRICSHEET, path, say=say)

    def briefs(snapshot_id: str) -> Outcome | None:
        setup = BriefSetup(
            snapshots=snapshots,
            files=BriefFiles(settings.briefs),
            log=jobs_log,
            watchlist=settings.watchlist,
            make_context=container.make_context,
            gpu=container.gpu,
            say=say,
        )
        return brief_now(setup, snapshot_id, owner)

    def claim_watch(snapshot_id: str) -> Outcome | None:
        snapshot = snapshots.get(snapshot_id)
        if container.claims is None or snapshot is None:
            return None
        with container.gpu:  # it opens the snapshot that runs take turns on
            context = container.make_context(snapshot_id)
            return watch_now(
                container.claims,
                context,
                snapshot.fingerprint,
                jobs_log,
                snapshot_id,
                say,
                owner,
            )

    def dossiers(snapshot_id: str) -> None:
        if container.dossiers is None:
            return
        for fixture in upcoming(container.dossiers, today(settings.timezone)):
            with container.gpu:  # its analyst may use the model
                context = container.make_context(snapshot_id)
                make_dossier(
                    container.dossiers,
                    fixture.id,
                    context,
                    snapshot_id,
                    jobs_log,
                    say,
                    owner,
                )

    def reports(snapshot_id: str) -> None:
        if container.match_reports is None:
            return
        since = (
            datetime.date.fromisoformat(today(settings.timezone))
            - datetime.timedelta(days=REPORT_DAYS)
        ).isoformat()
        with container.gpu:  # the Orchestrator and the Writer may use the model
            context = container.make_context(snapshot_id)
            report_new(
                container.match_reports,
                context,
                settings.report_competitions,
                since,
                jobs_log,
                snapshot_id,
                container.claims,
                say,
                owner,
            )

    def refresh() -> Outcome:
        setup = RefreshSetup(
            snapshots=snapshots,
            fetch=fetch,
            player_meta=settings.player_meta,
            hand_labels=settings.hand_labels,
            first=settings.database,
            say=say,
        )
        outcome = refresh_now(setup, jobs_log, today(settings.timezone), owner)
        live = container.live_snapshot()
        if live:
            # each made now if the snapshot is new, or if a stop came between the switch
            # and it; skipped if it was made before (the job log's key is the snapshot)
            claim_watch(live)
            dossiers(live)
            reports(live)
            briefs(live)
        return outcome

    def watch() -> str:
        days, new = monitor_now(settings.traces, settings.monitor, say=warn)
        return f"{len(days)} days, {len(new)} new alerts"

    def monitor() -> Outcome:
        steps = [Step(name="watch", run=watch)]
        key = this_hour(settings.timezone)
        return run_job(jobs_log, "monitor", key, steps, owner, time.time, say)

    jobs = [
        Timetable(name="refresh", run=refresh, at=settings.refresh_at),
        Timetable(name="monitor", run=monitor, every_minutes=60),
    ]
    return make_scheduler(jobs, settings.timezone)
