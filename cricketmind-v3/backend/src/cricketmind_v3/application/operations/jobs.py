"""Jobs that run on their own (Day 126): each job is a list of steps, run under a job log.

A job has a name and a key, and the key says which run it is: the refresh of 2026-11-30
is ("refresh", "2026-11-30"). A key that finished never runs again. A run killed halfway
(a power cut) runs again from its first unfinished step. Every step is idempotent: run
twice, it changes nothing the second time. So a step killed after its work but before
the log heard of it is safe to run again: the log only saves time; the steps keep the
data right.

Two copies of one job never run at once: a run holds its key while it beats (every
BEAT_EVERY seconds); a run that stopped beating for STALE_AFTER seconds was killed, and
the next run may take its key.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, Self

DONE = "done"
FAILED = "failed"
RUNNING = "running"
SKIPPED = "skipped"  # this key had finished already
BUSY = "busy"  # another run holds this key

BEAT_EVERY = 30.0  # seconds
STALE_AFTER = 120.0  # no beat for this long: the run was killed


class NothingToDo(Exception):
    """Raised by a step when the job has nothing more to do (the data has not changed):
    the job finishes as done, and its later steps are not run."""


@dataclass(frozen=True, kw_only=True)
class Step:
    name: str
    run: Callable[[], str]  # does the work; says what it did, in a few words


@dataclass(frozen=True, kw_only=True)
class Outcome:
    job: str
    key: str
    status: str  # done, failed, skipped or busy
    said: tuple[str, ...]  # one line for each step run this time
    attempt: int  # 1 the first time; 2 after a run that was killed or failed


class JobLog(Protocol):
    """Where runs and their finished steps are written (SQLite; a fake in tests)."""

    def status(self, job: str, key: str) -> str | None: ...

    def claim(
        self, job: str, key: str, owner: str, now: float, stale_after: float
    ) -> int | None:
        """The attempt number, or None while another live run holds the key."""
        ...

    def beat(self, job: str, key: str, owner: str, now: float) -> None: ...

    def step_done(self, job: str, key: str, step: str) -> bool: ...

    def finish_step(self, job: str, key: str, step: str, said: str) -> None: ...

    def finish(
        self, job: str, key: str, status: str, note: str, now: float
    ) -> None: ...


class Heartbeat:
    """Tells the log every few seconds that this run is alive, until it is stopped."""

    def __init__(self, beat: Callable[[], None], every: float) -> None:
        self.beat = beat
        self.every = every
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self.stopped.wait(self.every):
            self.beat()

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *problem) -> None:
        self.stopped.set()
        self.thread.join()


def run_job(
    log: JobLog,
    job: str,
    key: str,
    steps: list[Step],
    owner: str,
    clock: Callable[[], float],
    say: Callable[[str], None] = print,
    beat_every: float = BEAT_EVERY,
    stale_after: float = STALE_AFTER,
) -> Outcome:
    """Run every unfinished step of this key, in order, and write each one down."""
    if log.status(job, key) == DONE:
        say(f"{job} {key}: done already")
        return Outcome(job=job, key=key, status=SKIPPED, said=(), attempt=0)
    attempt = log.claim(job, key, owner, clock(), stale_after)
    if attempt is None:
        say(f"{job} {key}: another run is doing it")
        return Outcome(job=job, key=key, status=BUSY, said=(), attempt=0)

    def beat() -> None:
        log.beat(job, key, owner, clock())

    said = []
    with Heartbeat(beat, beat_every):
        for step in steps:
            if log.step_done(job, key, step.name):
                continue  # finished before a stop
            try:
                line = step.run()
            except NothingToDo as reason:
                said.append(f"{step.name}: {reason}")
                say(f"{job} {key}: {step.name}: {reason}")
                log.finish_step(job, key, step.name, str(reason))
                log.finish(job, key, DONE, str(reason), clock())
                return Outcome(
                    job=job, key=key, status=DONE, said=tuple(said), attempt=attempt
                )
            except Exception as problem:  # noqa: BLE001 - never kill the scheduler
                note = f"{step.name}: {type(problem).__name__}: {problem}"
                said.append(note)
                say(f"{job} {key}: FAILED at {note}")
                log.finish(job, key, FAILED, note, clock())
                return Outcome(
                    job=job, key=key, status=FAILED, said=tuple(said), attempt=attempt
                )
            log.finish_step(job, key, step.name, line)
            said.append(f"{step.name}: {line}")
            say(f"{job} {key}: {step.name}: {line}")
    log.finish(job, key, DONE, "", clock())
    return Outcome(job=job, key=key, status=DONE, said=tuple(said), attempt=attempt)


class MemoryJobLog:
    """A job log in memory, for tests (the real one is SQLite)."""

    def __init__(self) -> None:
        self.runs = {}  # (job, key) -> {"status", "owner", "beat", "attempts", "note"}
        self.steps = {}  # (job, key, step) -> what it said
        self.lock = threading.Lock()

    def status(self, job: str, key: str) -> str | None:
        with self.lock:
            run = self.runs.get((job, key))
            if run is None:
                return None
            return run["status"]

    def claim(
        self, job: str, key: str, owner: str, now: float, stale_after: float
    ) -> int | None:
        with self.lock:
            run = self.runs.get((job, key))
            if run is None:
                run = {
                    "status": "",
                    "owner": "",
                    "beat": 0.0,
                    "attempts": 0,
                    "note": "",
                }
                self.runs[(job, key)] = run
            alive = now - run["beat"] < stale_after
            if run["status"] == RUNNING and run["owner"] != owner and alive:
                return None
            run["status"] = RUNNING
            run["owner"] = owner
            run["beat"] = now
            run["attempts"] += 1
            return run["attempts"]

    def beat(self, job: str, key: str, owner: str, now: float) -> None:
        with self.lock:
            run = self.runs.get((job, key))
            if run is not None and run["owner"] == owner:
                run["beat"] = now

    def step_done(self, job: str, key: str, step: str) -> bool:
        with self.lock:
            return (job, key, step) in self.steps

    def finish_step(self, job: str, key: str, step: str, said: str) -> None:
        with self.lock:
            self.steps[(job, key, step)] = said

    def finish(self, job: str, key: str, status: str, note: str, now: float) -> None:
        with self.lock:
            run = self.runs[(job, key)]
            run["status"] = status
            run["note"] = note
            run["beat"] = now
