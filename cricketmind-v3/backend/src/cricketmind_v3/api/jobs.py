"""Questions as background jobs (Days 117-119).

A question can take minutes with a local model, so a request never waits for it: POST
gives back a job id at once, and the run goes on in a worker. One worker, so one model run
at a time: one GPU (Section 3). A run that asks the user something pauses (Day 88); the
reply resumes it from its saved state. Every step becomes a live event for the website.
"""

import json
import logging
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langgraph.types import Command

from cricketmind_v3.api.presenters import answer_out, event_of, run_out
from cricketmind_v3.api.schemas import (
    ASKING,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    QueryOut,
)
from cricketmind_v3.application.newsroom.build import build_newsroom, run_config
from cricketmind_v3.application.operations.tracing import Tracing, record_outcome
from cricketmind_v3.infrastructure.container import Container

log = logging.getLogger("cricketmind.api")
FINISHED = (DONE, FAILED)
WAIT = 15.0  # seconds an event stream waits before a keep-alive line


class JobError(ValueError):
    """A job that does not exist, or cannot take what was asked of it."""


@dataclass(kw_only=True)
class Job:
    id: str
    question: str
    clip: str | None
    created: str
    status: str = QUEUED
    asking: str | None = None
    state: dict | None = None  # the graph's notebook, once done
    error: str | None = None
    snapshot: str = ""  # the data it began on; a reply resumes on the same (Day 127)
    release: str = ""  # the prompt files and model that answer it (Day 129)
    events: list[dict] = field(default_factory=list)
    changed: threading.Condition = field(default_factory=threading.Condition)


class JobStore:
    def __init__(self, container: Container) -> None:
        self.container = container
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="newsroom")
        voices = container.make_context().voices
        self.graph = build_newsroom(
            checkpointer=container.make_checkpointer(), voices=voices or None
        )

    # what the routes call

    def submit(self, question: str, clip: str | None, wait: bool = False) -> Job:
        """A new job; with wait, it runs before the call returns (Day 117)."""
        job = Job(
            id=uuid.uuid4().hex[:12],
            question=question,
            clip=clip,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            snapshot=self.container.live_snapshot(),
            release=self.container.release,
        )
        with self.lock:
            self.jobs[job.id] = job
        start = {"question": question, "clip": clip}
        if wait:
            self._run(job, start)
        else:
            self.worker.submit(self._run, job, start)
        return job

    def reply(self, job_id: str, text: str, wait: bool = False) -> Job:
        """The user's answer to a question asked back: the run resumes (Day 88)."""
        job = self.get(job_id)
        if job.status != ASKING:
            raise JobError(f"job {job_id} is {job.status}, not waiting for a reply")
        self._set(job, QUEUED)
        if wait:
            self._run(job, Command(resume=text))
        else:
            self.worker.submit(self._run, job, Command(resume=text))
        return job

    def get(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise JobError(f"no job called {job_id}")
        return job

    def shut(self) -> None:
        self.worker.shutdown(wait=False, cancel_futures=True)

    # the worker

    def _run(self, job: Job, given) -> None:
        config = run_config(job.id)
        try:
            with self.container.gpu:  # one model run at a time, whoever asks
                self._set(job, RUNNING)
                context = self._context(job)
                tracing = context.tracing
                if tracing is None:
                    tracing = Tracing()  # records nothing
                # one trace (Day 130), with how the run went (Day 131)
                with tracing.question(job.id, job.question) as root:
                    for chunk in self.graph.stream(
                        given,
                        config,
                        context=context,
                        stream_mode="updates",
                        durability="sync",
                    ):
                        for node, update in chunk.items():
                            if node == "__interrupt__":
                                continue  # read from the saved state below
                            event = event_of(node, update)
                            if event is not None:
                                self._add(job, event)
                    snapshot = self.graph.get_state(config)
                    record_outcome(
                        root, dict(snapshot.values), bool(snapshot.interrupts)
                    )
            if snapshot.interrupts:
                job.asking = snapshot.interrupts[0].value.get("ask")
                self._add(job, {"type": "asked", "question": job.asking})
                self._set(job, ASKING)
            else:
                job.asking = None
                job.state = dict(snapshot.values)
                self._set(job, DONE)
        except Exception as error:
            log.exception("job %s failed", job.id)
            job.error = f"{type(error).__name__}: {error}"
            self._set(job, FAILED)
        self._save(job)

    def _context(self, job: Job):
        if job.snapshot:
            return self.container.make_context(job.snapshot)
        return self.container.make_context()

    def _set(self, job: Job, status: str) -> None:
        with job.changed:
            job.status = status
            job.events.append({"type": "status", "status": status})
            job.changed.notify_all()

    def _add(self, job: Job, event: dict) -> None:
        with job.changed:
            job.events.append(event)
            job.changed.notify_all()

    def _save(self, job: Job) -> None:
        """Day 120: every finished or paused question is saved, answer and all."""
        store = self.container.reports
        if store is None:
            return
        try:
            body = out_of(job).model_dump_json()
            store.save(job.id, job.question, job.status, job.created, body)
        except Exception:
            log.exception("job %s could not be saved", job.id)

    # Server-Sent Events (Day 119)

    def events(self, job_id: str, start: int = 0) -> Iterator[str]:
        """Every event from `start` on, as SSE lines, until the job is done, failed, or
        waiting for a reply; a keep-alive comment while nothing happens."""
        job = self.get(job_id)
        sent = start
        while True:
            with job.changed:
                if sent >= len(job.events) and job.status not in (*FINISHED, ASKING):
                    job.changed.wait(timeout=WAIT)
                new = job.events[sent:]
                status = job.status
            if not new:
                if status in (*FINISHED, ASKING):
                    return
                yield ": still working\n\n"
                continue
            for event in new:
                sent += 1
                yield f"id: {sent}\ndata: {json.dumps(event)}\n\n"
            if status in (*FINISHED, ASKING) and sent >= len(job.events):
                return


def out_of(job: Job) -> QueryOut:
    """A job as the API shows it."""
    answer = None
    run = None
    if job.state is not None:
        answer = answer_out(job.state)
        run = run_out(job.state)
    return QueryOut(
        id=job.id,
        status=job.status,
        question=job.question,
        asking=job.asking,
        answer=answer,
        run=run,
        error=job.error,
        release=job.release or None,
    )
