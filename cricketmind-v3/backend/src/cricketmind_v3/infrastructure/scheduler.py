"""The scheduler (Day 126): APScheduler, in a thread beside the API.

Each job runs at its time (Dhaka time by default), and once when the scheduler starts: a
run missed while the laptop was off, or stopped by a power cut, is caught up then. The job
log makes that safe: a key that finished is skipped, so starting twice changes nothing.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger


@dataclass(frozen=True, kw_only=True)
class Timetable:
    name: str
    run: Callable[[], object]
    at: str = ""  # "06:00": every day at this time
    every_minutes: int = 0  # or every so many minutes
    catch_up: bool = True  # and once at start


def today(timezone: str) -> str:
    """A daily job's key: today's date where the user lives."""
    return datetime.now(ZoneInfo(timezone)).date().isoformat()


def this_hour(timezone: str) -> str:
    """An hourly job's key."""
    return datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%dT%H")


def make_scheduler(jobs: list[Timetable], timezone: str) -> BackgroundScheduler:
    """A scheduler with every job on it, not yet started (the app starts it)."""
    scheduler = BackgroundScheduler(timezone=timezone)
    for job in jobs:
        if job.at:
            hour, minute = job.at.split(":")
            trigger = CronTrigger(hour=int(hour), minute=int(minute), timezone=timezone)
        elif job.every_minutes > 0:
            trigger = IntervalTrigger(minutes=job.every_minutes, timezone=timezone)
        else:
            raise ValueError(f"{job.name} has no time: give at or every_minutes")
        extra = {}
        if job.catch_up:
            extra["next_run_time"] = datetime.now(ZoneInfo(timezone))
        scheduler.add_job(
            job.run,
            trigger,
            id=job.name,
            name=job.name,
            max_instances=1,  # never two copies of one job in this process
            coalesce=True,  # runs missed while busy become one run
            misfire_grace_time=3600,
            replace_existing=True,
            **extra,
        )
    return scheduler
