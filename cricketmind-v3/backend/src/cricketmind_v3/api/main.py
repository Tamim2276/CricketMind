"""The web API (Days 114-125): the waiter between the website and the kitchen.

    POST /api/queries                 a question -> a job id at once (or the answer, ?wait=true)
    GET  /api/queries/{id}            where the job is, and its answer when done
    POST /api/queries/{id}/reply      the reply to a question the system asked back
    GET  /api/queries/{id}/events     the run, live: Server-Sent Events
    GET  /api/history                 the latest questions asked
    GET  /api/reports/{id}            one saved answer, exactly as it was shown
    POST /api/clips                   a video clip, checked for its type and size
    GET  /api/players?q=koh           names for the question box's autocomplete
    GET  /api/briefs                  the latest checked briefs (Day 132)
    GET  /api/briefs/{snapshot}       one snapshot's brief
    GET  /api/health                  is it up?

The app is made by a factory, so a test can hand it a Container of fakes (Day 116).
"""

import logging
import re
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException

from cricketmind_v3.api.jobs import JobError, JobStore, out_of
from cricketmind_v3.api.schemas import (
    BriefOut,
    ClipOut,
    ErrorBody,
    ErrorOut,
    HealthOut,
    PlayerOut,
    QueryIn,
    QueryOut,
    ReplyIn,
    ReportSummary,
)
from cricketmind_v3.domain.names import names_starting
from cricketmind_v3.infrastructure.container import Container

log = logging.getLogger("cricketmind.api")

CLIP_KINDS = {  # what a clip may be: its type, and the ending it is saved with
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
}
CLIP_ID = re.compile(r"^[0-9a-f]{12}\.(mp4|mov|avi|mkv)$")
SNAPSHOT_ID = re.compile(r"^[0-9a-f]{12}$")  # a snapshot is named by its zip's SHA-256
CHUNK = 1024 * 1024
CODES = {
    400: "bad_request",
    404: "not_found",
    405: "not_allowed",
    409: "conflict",
    413: "too_large",
    415: "unsupported",
    422: "invalid",
}


def app_version() -> str:
    try:
        return version("cricketmind-v3")
    except PackageNotFoundError:
        return "0.0.0"


def jobs_of(request: Request) -> JobStore:
    """The job store, given to each route by dependency injection (Day 116)."""
    return request.app.state.jobs


def container_of(request: Request) -> Container:
    return request.app.state.container


# what a route is given (Day 116): the job store and the container, from the app
Jobs = Annotated[JobStore, Depends(jobs_of)]
Wiring = Annotated[Container, Depends(container_of)]


def error(status: int, message: str, detail: list[str] | None = None) -> JSONResponse:
    body = ErrorOut(
        error=ErrorBody(
            code=CODES.get(status, "error"), message=message, detail=detail or []
        )
    )
    return JSONResponse(status_code=status, content=body.model_dump())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """The scheduler starts with the app and stops with it (Day 126); at the end the
    worker stops and every file is closed (on Windows an open file stays locked)."""
    scheduler = app.state.container.scheduler
    if scheduler is not None:
        scheduler.start()
    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown(wait=False)
        app.state.jobs.shut()
        app.state.container.close()


def create_app(container: Container | None = None) -> FastAPI:
    if container is None:
        from cricketmind_v3.api.settings import load_settings
        from cricketmind_v3.infrastructure.container import (
            live_container,
        )

        container = live_container(load_settings())
    app = FastAPI(
        title="CricketMind",
        version=app_version(),
        description="Checked cricket answers: every number from code, with its receipt.",
        lifespan=lifespan,
    )
    app.state.container = container
    app.state.jobs = JobStore(container)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(container.origins),  # the dev site, never "*" (Day 124)
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Last-Event-ID"],
    )
    _errors(app)
    _routes(app)
    return app


def _errors(app: FastAPI) -> None:
    """One error format for every error (Day 123); a crash says nothing of its insides."""

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, problem: HTTPException) -> JSONResponse:
        return error(problem.status_code, str(problem.detail))

    @app.exception_handler(RequestValidationError)
    async def invalid(
        request: Request, problem: RequestValidationError
    ) -> JSONResponse:
        details = []
        for each in problem.errors():
            where = ".".join(
                str(part) for part in each.get("loc", ()) if part != "body"
            )
            details.append(f"{where}: {each.get('msg', 'not valid')}")
        return error(422, "the request is not valid", details)

    @app.exception_handler(Exception)
    async def crashed(request: Request, problem: Exception) -> JSONResponse:
        log.exception("an error on %s", request.url.path)
        return error(500, "something went wrong on our side")


def _routes(app: FastAPI) -> None:
    @app.get("/api/health", response_model=HealthOut)
    def health() -> HealthOut:
        return HealthOut(status="ok", version=app_version())

    @app.post("/api/queries", response_model=QueryOut, status_code=202)
    def ask(
        asked: QueryIn,
        jobs: Jobs,
        container: Wiring,
        wait: bool = Query(default=False, description="run it before answering"),
    ) -> QueryOut:
        clip = None
        if asked.clip_id is not None:
            if not CLIP_ID.match(asked.clip_id):
                raise HTTPException(422, "a clip id is the one POST /api/clips gave")
            path = container.clips / asked.clip_id
            if not path.exists():
                raise HTTPException(404, f"no clip called {asked.clip_id}")
            clip = str(path)
        job = jobs.submit(asked.question, clip, wait=wait)
        return out_of(job)

    @app.get("/api/queries/{job_id}", response_model=QueryOut)
    def where_is(job_id: str, jobs: Jobs) -> QueryOut:
        try:
            return out_of(jobs.get(job_id))
        except JobError as problem:
            raise HTTPException(404, str(problem)) from None

    @app.post("/api/queries/{job_id}/reply", response_model=QueryOut, status_code=202)
    def reply(
        job_id: str,
        replied: ReplyIn,
        jobs: Jobs,
        wait: bool = Query(default=False),
    ) -> QueryOut:
        try:
            jobs.get(job_id)
        except JobError as problem:
            raise HTTPException(404, str(problem)) from None
        try:
            return out_of(jobs.reply(job_id, replied.reply, wait=wait))
        except JobError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.get("/api/queries/{job_id}/events")
    def events(job_id: str, request: Request, jobs: Jobs):
        try:
            jobs.get(job_id)
        except JobError as problem:
            raise HTTPException(404, str(problem)) from None
        start = 0
        last = request.headers.get("last-event-id")
        if last is not None and last.isdigit():
            start = int(last)  # a dropped stream picks up where it stopped
        return StreamingResponse(
            jobs.events(job_id, start),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/history", response_model=list[ReportSummary])
    def history(
        container: Wiring,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[ReportSummary]:
        if container.reports is None:
            return []
        found = []
        for row in container.reports.recent(limit):
            found.append(
                ReportSummary(
                    id=row.id,
                    question=row.question,
                    status=row.status,
                    created=row.created,
                )
            )
        return found

    @app.get("/api/reports/{report_id}", response_model=QueryOut)
    def report(report_id: str, container: Wiring) -> QueryOut:
        row = None
        if container.reports is not None:
            row = container.reports.get(report_id)
        if row is None:
            raise HTTPException(404, f"no report called {report_id}")
        return QueryOut.model_validate_json(row.body)

    @app.post("/api/clips", response_model=ClipOut, status_code=201)
    def upload(clip: UploadFile, container: Wiring) -> ClipOut:
        """Day 121: only a video, and never more than the limit: read in pieces, so a
        huge file is refused before it is all in memory."""
        ending = CLIP_KINDS.get(clip.content_type or "")
        if ending is None:
            raise HTTPException(415, "a clip must be an MP4, MOV, AVI or MKV video")
        name = (clip.filename or "").lower()
        if name and not name.endswith(ending):
            raise HTTPException(415, "the file's name does not match its type")
        container.clips.mkdir(parents=True, exist_ok=True)
        clip_id = uuid.uuid4().hex[:12] + ending
        path = container.clips / clip_id
        size = 0
        with open(path, "wb") as out:
            while True:
                piece = clip.file.read(CHUNK)
                if not piece:
                    break
                size += len(piece)
                if size > container.max_clip_bytes:
                    out.close()
                    path.unlink()
                    limit = container.max_clip_bytes // (1024 * 1024)
                    raise HTTPException(413, f"a clip may be at most {limit} MB")
                out.write(piece)
        return ClipOut(id=clip_id, bytes=size, kind=clip.content_type)

    @app.get("/api/players", response_model=list[PlayerOut])
    def players(
        container: Wiring,
        q: str = Query(min_length=2, max_length=60),
        limit: int = Query(default=10, ge=1, le=25),
    ) -> list[PlayerOut]:
        """Day 122: names as the user types, most-played first."""
        found = []
        for player in names_starting(q, list(container.players), limit):
            years = None
            if player.first_year is not None:
                years = f"{player.first_year}-{player.last_year}"
            found.append(
                PlayerOut(
                    id=player.person_id,
                    name=player.name,
                    matches=player.matches,
                    years=years,
                )
            )
        return found

    @app.get("/api/briefs", response_model=list[BriefOut])
    def briefs(
        container: Wiring,
        limit: int = Query(default=10, ge=1, le=50),
    ) -> list[BriefOut]:
        """Day 132: the latest finished briefs, newest first."""
        if container.briefs is None:
            return []
        found = []
        for brief in container.briefs.all()[:limit]:
            found.append(brief_out(brief))
        return found

    @app.get("/api/briefs/{snapshot}", response_model=BriefOut)
    def brief(snapshot: str, container: Wiring) -> BriefOut:
        found = None
        if container.briefs is not None and SNAPSHOT_ID.match(snapshot):
            found = container.briefs.get(snapshot)
        if found is None:
            raise HTTPException(404, f"no brief for snapshot {snapshot}")
        return brief_out(found)


def brief_out(brief: dict) -> BriefOut:
    """A saved brief as the API shows it: its answers in the watchlist's order."""
    items = []
    for number in range(1, len(brief["questions"]) + 1):
        item = brief["items"].get(str(number))
        if item is not None:
            items.append(item)
    return BriefOut(
        snapshot=brief["snapshot"],
        data=brief["data"],
        started=brief["started"],
        finished=brief["finished"],
        items=items,
    )
