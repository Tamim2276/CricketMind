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
    POST /api/reviews                 a stat reviewed by the Umpire, and saved (Day 134)
    GET  /api/reviews/{id}            a saved review, as it stands on the newest data
    POST /api/fixtures                a fixture saved; its dossier is built (Day 137)
    GET  /api/fixtures                the saved fixtures
    GET  /api/fixtures/{id}/dossier   its latest dossier (also .html, and .pdf to print)
    GET  /api/fixtures/{id}/preview   a preview for fans, from the dossier (Day 139)
    GET  /api/match-reports           the latest match reports (Day 140)
    GET  /api/match-reports/{id}      one match's report
    GET  /api/match-reports.rss       the reports as a feed
    GET  /api/health                  is it up?

The app is made by a factory, so a test can hand it a Container of fakes (Day 116).
"""

import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException

from cricketmind_v3.api.jobs import JobError, JobStore, out_of
from cricketmind_v3.api.schemas import (
    BriefOut,
    ClipOut,
    DossierFactOut,
    DossierOut,
    ErrorBody,
    ErrorOut,
    FixtureIn,
    FixtureOut,
    GroundOut,
    HealthOut,
    MatchReportOut,
    NoticeOut,
    PlayerOut,
    PlayerPageOut,
    PreviewOut,
    QueryIn,
    QueryOut,
    ReceiptOut,
    ReplyIn,
    ReportLineOut,
    ReportSummary,
    ReviewIn,
    ReviewOut,
    WatchedClaimOut,
)
from cricketmind_v3.application.newsroom.review_build import build_stat_review
from cricketmind_v3.application.operations.jobs import MemoryJobLog
from cricketmind_v3.application.products.dossier import preview_lines
from cricketmind_v3.application.products.stat_review import review_and_keep
from cricketmind_v3.domain.dossier import Fixture
from cricketmind_v3.domain.matches import match_name
from cricketmind_v3.domain.names import names_starting
from cricketmind_v3.domain.verdict_words import LABELS
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.dossier_pages import dossier_html, dossier_pdf
from cricketmind_v3.infrastructure.report_feed import rss
from cricketmind_v3.pipeline.dossiers import make_dossier

log = logging.getLogger("cricketmind.api")

CLIP_KINDS = {  # what a clip may be: its type, and the ending it is saved with
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
}
CLIP_ID = re.compile(r"^[0-9a-f]{12}\.(mp4|mov|avi|mkv)$")
SNAPSHOT_ID = re.compile(r"^[0-9a-f]{12}$")  # a snapshot is named by its zip's SHA-256
FIXTURE_ID = re.compile(r"^fx[0-9a-f]{10}$")  # never a path: it names a folder
MATCH_ID = re.compile(r"^[0-9]{1,12}$")  # Cricsheet's match ids are numbers
CHUNK = 1024 * 1024
CODES = {
    400: "bad_request",
    404: "not_found",
    405: "not_allowed",
    409: "conflict",
    413: "too_large",
    415: "unsupported",
    422: "invalid",
    503: "unavailable",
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
        app.state.products.shutdown(wait=False, cancel_futures=True)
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
    app.state.stat_review = build_stat_review()
    # the products' jobs (Day 137): one at a time, beside the questions' worker
    app.state.products = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="products"
    )
    app.state.building = set()  # the fixtures whose dossier is being made
    app.state.failed = {}  # fixture id -> (what went wrong, dossiers made by then)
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

    @app.post("/api/reviews", response_model=ReviewOut, status_code=201)
    def review(asked: ReviewIn, request: Request, container: Wiring) -> ReviewOut:
        """Day 134: the Umpire reviews a stat while you wait (one model call to read it;
        the verdict is code), and every claim is saved, to be reviewed again after each
        refresh. Nobody is asked back here: the best reading is used."""
        if container.claims is None:
            raise HTTPException(503, "saved reviews are not set up here")
        review_id = "r" + uuid.uuid4().hex[:10]
        with container.gpu:  # one model run at a time, whoever asks
            review_and_keep(
                request.app.state.stat_review,
                container.make_context(),
                asked.text,
                asked.said_on,
                container.claims,
                review_id,
            )
        return review_out(container.claims, review_id)

    @app.get("/api/reviews/{review_id}", response_model=ReviewOut)
    def saved_review(review_id: str, container: Wiring) -> ReviewOut:
        if container.claims is None or container.claims.review(review_id) is None:
            raise HTTPException(404, f"no review called {review_id}")
        return review_out(container.claims, review_id)

    @app.post("/api/fixtures", response_model=FixtureOut, status_code=202)
    def save_fixture(
        asked: FixtureIn, request: Request, container: Wiring
    ) -> FixtureOut:
        """Day 137: the fixture is saved, and its dossier is built in the background;
        ask for it with GET /api/fixtures/{id}/dossier."""
        if container.dossiers is None:
            raise HTTPException(503, "dossiers are not set up here")
        squads = {}
        for team, players in asked.squads.items():
            squads[team] = tuple(players)
        try:
            fixture = Fixture(
                id="fx" + uuid.uuid4().hex[:10],
                mine=asked.mine.strip(),
                other=asked.other,
                ground=asked.ground,
                date=asked.date,
                competition=asked.competition,
                gender=asked.gender,
                scope=asked.scope,
                squads=squads,
            )
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from None
        container.dossiers.save_fixture(fixture)
        request.app.state.building.add(fixture.id)
        request.app.state.products.submit(build_in_background, request.app, fixture.id)
        return fixture_out(request.app, container, fixture)

    @app.get("/api/fixtures", response_model=list[FixtureOut])
    def fixtures(request: Request, container: Wiring) -> list[FixtureOut]:
        if container.dossiers is None:
            return []
        found = []
        for fixture in container.dossiers.fixtures():
            found.append(fixture_out(request.app, container, fixture))
        return found

    @app.get("/api/fixtures/{fixture_id}/dossier", response_model=DossierOut)
    def dossier(fixture_id: str, container: Wiring) -> DossierOut:
        return dossier_out(latest_dossier(container, fixture_id))

    @app.get("/api/fixtures/{fixture_id}/dossier.html", response_class=HTMLResponse)
    def dossier_page(fixture_id: str, container: Wiring) -> HTMLResponse:
        return HTMLResponse(dossier_html(latest_dossier(container, fixture_id)))

    @app.get("/api/fixtures/{fixture_id}/dossier.pdf")
    def dossier_file(fixture_id: str, container: Wiring) -> Response:
        pdf = dossier_pdf(latest_dossier(container, fixture_id))
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{fixture_id}.pdf"'},
        )

    @app.get("/api/fixtures/{fixture_id}/preview", response_model=PreviewOut)
    def preview(fixture_id: str, container: Wiring) -> PreviewOut:
        found = []
        for line in preview_lines(latest_dossier(container, fixture_id)):
            found.append(
                ReportLineOut(
                    kind="preview",
                    text=line["text"],
                    receipts=receipts_out(line["receipts"]),
                    written_by="rules",
                )
            )
        return PreviewOut(fixture=fixture_id, lines=found)

    @app.get("/api/match-reports.rss")
    def match_reports_feed(container: Wiring) -> Response:
        reports = []
        if container.match_reports is not None:
            reports = container.match_reports.latest(30)
        return Response(content=rss(reports), media_type="application/rss+xml")

    @app.get("/api/match-reports", response_model=list[MatchReportOut])
    def match_reports(
        container: Wiring, limit: int = Query(default=20, ge=1, le=100)
    ) -> list[MatchReportOut]:
        if container.match_reports is None:
            return []
        found = []
        for report in container.match_reports.latest(limit):
            found.append(match_report_out(report))
        return found

    @app.get("/api/match-reports/{match_id}", response_model=MatchReportOut)
    def match_report(match_id: str, container: Wiring) -> MatchReportOut:
        found = None
        if container.match_reports is not None and MATCH_ID.match(match_id):
            found = container.match_reports.get(match_id)
        if found is None:
            raise HTTPException(404, f"no report on match {match_id}")
        return match_report_out(found)


def match_report_out(report: dict) -> MatchReportOut:
    lines = []
    for line in report["lines"]:
        lines.append(
            ReportLineOut(
                kind=line["kind"],
                text=line["text"],
                receipts=receipts_out(line["receipts"]),
                written_by=line["written_by"],
            )
        )
    match = report["match"]
    return MatchReportOut(
        match_id=match["match_id"],
        date=match["date"],
        teams=[match["team1"], match["team2"]],
        competition=match["competition"],
        venue=report["venue"],
        lines=lines,
        refused=report["refused"],
        data=report["data"],
        made=report["made"],
    )


def build_in_background(app: FastAPI, fixture_id: str) -> None:
    """A fixture's dossier, on the live data: one model run at a time, whoever asks."""
    container = app.state.container
    job_log = container.jobs
    if job_log is None:
        job_log = MemoryJobLog()
    try:
        with container.gpu:
            context = container.make_context()
            snapshot = container.live_snapshot() or "first"
            outcome = make_dossier(
                container.dossiers, fixture_id, context, snapshot, job_log, say=log.info
            )
        if outcome.status == "failed":
            _failed(app, container, fixture_id, outcome.said[-1])
        else:
            app.state.failed.pop(fixture_id, None)
    except Exception as problem:
        log.exception("the dossier for %s failed", fixture_id)
        _failed(app, container, fixture_id, f"{type(problem).__name__}: {problem}")
    finally:
        app.state.building.discard(fixture_id)


def _failed(app: FastAPI, container: Container, fixture_id: str, why: str) -> None:
    # kept with how many dossiers there were: a newer one means a later build worked
    app.state.failed[fixture_id] = (why, container.dossiers.versions(fixture_id))


def fixture_out(app: FastAPI, container: Container, fixture: Fixture) -> FixtureOut:
    made = container.dossiers.versions(fixture.id)
    failure = app.state.failed.get(fixture.id)
    if failure is not None and made > failure[1]:
        failure = None  # a later build (the scheduled one) made it after all
    status = "waiting"
    error = None
    if fixture.id in app.state.building:
        status = "building"
    elif failure is not None:
        status = "failed"
        error = failure[0]
    elif made > 0:
        status = "ready"
    return FixtureOut(
        id=fixture.id,
        mine=fixture.mine,
        other=fixture.other,
        ground=fixture.ground,
        date=fixture.date,
        competition=fixture.competition,
        gender=fixture.gender,
        scope=fixture.scope,
        dossiers=made,
        status=status,
        error=error,
    )


def latest_dossier(container: Container, fixture_id: str) -> dict:
    found = None
    if container.dossiers is not None and FIXTURE_ID.match(fixture_id):
        found = container.dossiers.latest(fixture_id)
    if found is None:
        raise HTTPException(404, f"no dossier for {fixture_id} yet")
    return found


def receipts_out(receipts: list[dict]) -> list[ReceiptOut]:
    found = []
    for receipt in receipts:
        found.append(ReceiptOut(**receipt))
    return found


def dossier_out(data: dict) -> DossierOut:
    pages = []
    for page in data["players"]:
        facts = []
        for checked in page["facts"]:
            candidate = checked["candidate"]
            facts.append(
                DossierFactOut(
                    label=candidate["label"],
                    metric=candidate["metric"],
                    status=checked["status"],
                    verdict=LABELS[checked["verdict"]],
                    text=checked["text"],
                    warning=checked["warning"],
                    judgment=checked["judgment"],
                    receipts=receipts_out(checked["receipts"]),
                )
            )
        pages.append(
            PlayerPageOut(
                player=page["player"],
                picked_by=page["picked_by"],
                facts=facts,
                left_out=page["left_out"],
            )
        )
    ground = data["ground"]
    return DossierOut(
        fixture=data["fixture"]["id"],
        season=data["season"],
        squad=data["squad"],
        players=pages,
        ground=GroundOut(
            text=ground["text"],
            receipts=receipts_out(ground["receipts"]),
            why=ground["why"],
        ),
        suggestions=data["suggestions"],
        data=data["data"],
        made=data["made"],
        changed=data["changed"],
    )


def review_out(store, review_id: str) -> ReviewOut:
    """A saved review: each claim as it stands now, with the notices it has had."""
    row = store.review(review_id)
    claims = []
    for saved in store.claims(review_id):
        notices = []
        for notice in store.notices(saved.id):
            since = None
            if notice.since is not None:
                since = match_name(notice.since)
            notices.append(
                NoticeOut(
                    was=LABELS[notice.was],
                    now=LABELS[notice.now],
                    since=since,
                    data=notice.data,
                    text=notice.text,
                )
            )
        claims.append(
            WatchedClaimOut(
                id=saved.id,
                words=saved.claim.words,
                verdict=LABELS[saved.verdict],
                value=saved.value,
                data=saved.data,
                until=saved.until,
                notices=notices,
            )
        )
    return ReviewOut(
        id=row["id"],
        text=row["text"],
        made=row["made"],
        answer=row["answer"],
        claims=claims,
    )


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
