"""Day 126: the job log on SQLite, a job killed halfway by a real stop (a process ended
with no clean-up, like a power cut), and the scheduler's catch-up at start."""

import sqlite3
import subprocess
import sys
import threading

import pytest

from cricketmind_v3.application.operations.jobs import DONE, RUNNING
from cricketmind_v3.infrastructure.scheduler import (
    Timetable,
    make_scheduler,
    this_hour,
    today,
)
from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog

# A job of three steps that adds rows 1-15 to a table, five per step. Idempotent: each
# row is added with INSERT OR IGNORE on its number, so adding it twice changes nothing.
# "naive" adds rows with a plain INSERT instead. "kill" ends the process in the middle of
# the second step, right after row 8.
JOB = """
import os, sqlite3, sys, time
from cricketmind_v3.application.operations.jobs import Step, run_job
from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog

data, log_path, mode, owner, stale = sys.argv[1:6]
insert = "INSERT OR IGNORE INTO added VALUES (?)"
if mode.startswith("naive"):
    insert = "INSERT INTO added VALUES (?)"
kill = None
if mode.endswith("kill"):
    kill = 8

def rows(first, last):
    def work():
        db = sqlite3.connect(data, isolation_level=None)
        for number in range(first, last + 1):
            db.execute(insert, (number,))
            if number == kill:
                os._exit(9)  # killed: no clean-up, nothing written after this
        db.close()
        return f"rows {first}-{last}"
    return work

steps = [
    Step(name="first", run=rows(1, 5)),
    Step(name="second", run=rows(6, 10)),
    Step(name="third", run=rows(11, 15)),
]
outcome = run_job(SqliteJobLog(log_path), "demo", "2026-11-30", steps, owner,
                  time.time, say=print, stale_after=float(stale))
print(outcome.status, outcome.attempt)
"""


def run_child(tmp_path, mode, owner, stale="120"):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            JOB,
            str(tmp_path / "data.db"),
            str(tmp_path / "jobs.db"),
            mode,
            owner,
            stale,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def make_data(tmp_path, unique=True):
    db = sqlite3.connect(tmp_path / "data.db")
    if unique:
        db.execute("CREATE TABLE added (number INTEGER PRIMARY KEY)")
    else:
        db.execute("CREATE TABLE added (number INTEGER)")
    db.commit()
    db.close()


def numbers(tmp_path) -> list[int]:
    db = sqlite3.connect(tmp_path / "data.db")
    found = []
    for (number,) in db.execute("SELECT number FROM added ORDER BY number"):
        found.append(number)
    db.close()
    return found


def test_a_job_killed_halfway_runs_again_and_adds_nothing_twice(tmp_path):
    make_data(tmp_path)
    killed = run_child(tmp_path, "kill", "first run")
    assert killed.returncode == 9  # it really was killed
    assert numbers(tmp_path) == [1, 2, 3, 4, 5, 6, 7, 8]
    log = SqliteJobLog(tmp_path / "jobs.db")
    assert log.status("demo", "2026-11-30") == RUNNING  # nobody told the log
    # the power is back: the job runs again (the dead run stopped beating long ago)
    again = run_child(tmp_path, "run", "second run", stale="0")
    assert again.returncode == 0, again.stderr
    assert again.stdout.strip().splitlines()[-1] == "done 2"  # the second attempt
    assert "first:" not in again.stdout  # the finished step was not run again
    assert numbers(tmp_path) == list(range(1, 16))  # every row once
    assert log.status("demo", "2026-11-30") == DONE
    third = run_child(tmp_path, "run", "third run")
    assert third.stdout.strip().splitlines()[-1] == "skipped 0"
    assert numbers(tmp_path) == list(range(1, 16))


def test_why_every_step_must_be_idempotent(tmp_path):
    """The same stop, with a step that adds rows without checking: the rerun adds
    rows 6, 7 and 8 a second time. The log alone cannot prevent this."""
    make_data(tmp_path, unique=False)
    killed = run_child(tmp_path, "naive-kill", "first run")
    assert killed.returncode == 9
    again = run_child(tmp_path, "naive", "second run", stale="0")
    assert again.returncode == 0, again.stderr
    found = numbers(tmp_path)
    assert found.count(6) == 2 and found.count(8) == 2 and found.count(9) == 1


def test_the_sqlite_log_lets_one_copy_hold_a_key(tmp_path):
    log = SqliteJobLog(tmp_path / "jobs.db")
    assert log.claim("demo", "k", "first copy", 100.0, 120.0) == 1
    assert log.claim("demo", "k", "second copy", 150.0, 120.0) is None
    log.beat("demo", "k", "first copy", 200.0)
    assert log.claim("demo", "k", "second copy", 300.0, 120.0) is None  # it beat
    assert log.claim("demo", "k", "second copy", 400.0, 120.0) == 2  # it stopped
    log.finish("demo", "k", DONE, "", 410.0)
    runs = log.runs()
    assert runs[0]["status"] == DONE and runs[0]["attempts"] == 2


def test_claims_from_many_threads_give_the_key_to_one(tmp_path):
    log = SqliteJobLog(tmp_path / "jobs.db")
    won = []
    lock = threading.Lock()

    def claim(owner: str) -> None:
        if log.claim("demo", "k", owner, 100.0, 120.0) is not None:
            with lock:
                won.append(owner)

    threads = []
    for number in range(8):
        threads.append(threading.Thread(target=claim, args=(f"copy {number}",)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(won) == 1


def test_the_scheduler_catches_up_at_start():
    ran = threading.Event()

    def job() -> None:
        ran.set()

    scheduler = make_scheduler(
        [Timetable(name="demo", run=job, at="03:00")], "Asia/Dhaka"
    )
    scheduler.start()
    try:
        assert ran.wait(10)  # it ran at start, not at 03:00: a missed run caught up
    finally:
        scheduler.shutdown(wait=False)


def test_a_job_needs_a_time():
    with pytest.raises(ValueError):
        make_scheduler([Timetable(name="demo", run=print)], "Asia/Dhaka")


def test_keys_are_dates_and_hours():
    assert len(today("Asia/Dhaka")) == 10 and today("Asia/Dhaka")[4] == "-"
    assert len(this_hour("Asia/Dhaka")) == 13 and this_hour("Asia/Dhaka")[10] == "T"
