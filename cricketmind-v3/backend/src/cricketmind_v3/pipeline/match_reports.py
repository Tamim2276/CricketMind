"""Match reports as a job (Day 140): after each refresh, a report on each match of the
watched competitions (the BPL and the IPL by default) since a day, that has none yet.
Each report is saved as it is made, so a stop costs one match; a match that has its
report is never written again. Every record a report prints is kept for claim watch
(Day 134), so a record that stops being true becomes a notice."""

import dataclasses
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from cricketmind_v3.application.operations.claim_watch import SavedClaim
from cricketmind_v3.application.operations.jobs import Outcome, Step, run_job
from cricketmind_v3.application.products.match_report import (
    MatchReport,
    build_report,
    report_text,
)
from cricketmind_v3.domain.claim_review import claim_as_data
from cricketmind_v3.domain.matches import match_name
from cricketmind_v3.domain.umpire import STANDS

JOB = "match reports"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def report_data(report: MatchReport) -> dict:
    lines = []
    for line in report.lines:
        lines.append(dataclasses.asdict(line))
    records = []
    for claim in report.records:
        records.append(claim_as_data(claim))
    return {
        "match": dataclasses.asdict(report.match),
        "venue": report.venue,
        "angle_by": report.angle_by,
        "lines": lines,
        "refused": list(report.refused),
        "records": records,
        "data": report.data,
        "made": report.made,
    }


def keep_records(claims, report: MatchReport) -> None:
    """The records a report printed, saved for claim watch."""
    if claims is None or not report.records:
        return
    review_id = f"report-{report.match.match_id}"
    saved = []
    for number, claim in enumerate(report.records, start=1):
        saved.append(
            SavedClaim(
                id=f"{review_id}-k{number}",
                review=review_id,
                claim=claim,
                verdict=STANDS,
                value=None,
                data=report.data,
                until=report.match.date,
                source="report",
            )
        )
    claims.save_review(
        review_id,
        f"The records printed in the report on {match_name(report.match)}",
        report_text(report),
        saved,
    )


def report_new(
    files,
    context,
    competitions: tuple[str, ...],
    since: str,
    log,
    snapshot_id: str,
    claims=None,
    say: Callable[[str], None] = print,
    owner: str = "",
) -> Outcome:
    def write() -> str:
        made = 0
        for match in context.match_stories.recent_matches(competitions, since):
            if files.has(match.match_id):
                continue  # written before: never again
            report = build_report(match.match_id, context, now())
            if report is None:
                continue
            files.save(match.match_id, report_data(report))
            keep_records(claims, report)
            made += 1
            say(f"a report on {match_name(match)}: {len(report.lines)} lines")
        return f"{made} new reports"

    if not owner:
        owner = f"reports-{uuid.uuid4().hex[:8]}"
    return run_job(
        log, JOB, snapshot_id, [Step(name="write", run=write)], owner, time.time, say
    )
