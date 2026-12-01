"""The web API's contract (Day 114): every shape that goes in or comes out, decided
before the code. An answer is sent as its parts, not one string: the read-back, the test
of a judgment, the report, what was withheld, what was not found, what a budget stopped,
and a receipt for every number (D-093); and the run itself: its plan and every step
(D-097). FastAPI shows all of it on the /docs page."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from cricketmind_v3.domain.claim_review import is_day

MAX_QUESTION = 500  # characters: a question, not an essay (Day 124)
# words with something in them: spaces alone are not a question
Words = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)
]

# where a question's job is
QUEUED = "queued"  # waiting its turn: one model run at a time (one GPU)
RUNNING = "running"
ASKING = "asking"  # paused on a question back to the user (Day 88)
DONE = "done"
FAILED = "failed"
Status = Literal["queued", "running", "asking", "done", "failed"]


class QueryIn(BaseModel):
    """A question, and the clip it is about, if any (uploaded first: Day 121)."""

    question: Words
    clip_id: str | None = Field(default=None, max_length=64)


class ReplyIn(BaseModel):
    """The user's reply to a question the system asked back."""

    reply: Words


class ReceiptOut(BaseModel):
    """What anyone needs to make a number again (I8)."""

    engine: str
    version: str
    data: str  # the data snapshot's fingerprint
    query: str  # the exact question to the engine
    value: float
    n: int | None


class AnswerOut(BaseModel):
    """The answer, in its parts; `text` is all of them joined, as the terminal shows it."""

    read_back: str
    judgment: str | None
    body: str
    found_nothing: list[str]
    withheld: list[str]
    unfinished: list[str]
    receipts: list[ReceiptOut]
    audience: str | None
    text: str


class SubTaskOut(BaseModel):
    id: str
    specialist: str
    goal: str
    after: list[str]


class StepOut(BaseModel):
    """One step of a specialist's turn: the tool it asked for, and what the code did."""

    specialist: str
    task: str
    tool: str | None
    metric: str | None
    said: str


class RunOut(BaseModel):
    """How the newsroom worked the question out."""

    plan_by: str  # "model", or "rules" when the fallback planned
    plans_made: int
    plan: list[SubTaskOut]
    rounds: int
    steps: list[StepOut]
    verified: list[str]  # the specialists whose findings passed
    model_calls: int


class QueryOut(BaseModel):
    id: str
    status: Status
    question: str
    asking: str | None = None  # the question asked back, while status is "asking"
    answer: AnswerOut | None = None
    run: RunOut | None = None
    error: str | None = None
    release: str | None = None  # its prompt files and model, by id (Day 129)


class BriefItemOut(BaseModel):
    question: str
    status: Literal["shown", "held"]  # held: out of the brief, with why
    text: str  # the answer, as the user would read it
    receipts: list[ReceiptOut]
    why: str = ""


class BriefOut(BaseModel):
    """One snapshot's brief (Day 132): the watchlist's answers on that data."""

    snapshot: str
    data: str  # the snapshot's data fingerprint, which every receipt names
    started: str
    finished: str | None
    items: list[BriefItemOut]


MAX_POST = 2000  # characters: a post or a paragraph with its stats (Day 134)
Post = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_POST)
]


class ReviewIn(BaseModel):
    """A stat to review, and the day it was said, if known (Stat Review, Day 134)."""

    text: Post
    said_on: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")

    @field_validator("said_on")
    @classmethod
    def a_real_day(cls, value: str | None) -> str | None:
        # the pattern lets "2025-02-30" through: the calendar does not
        if value is not None and not is_day(value):
            raise ValueError("said_on is not a day on the calendar")
        return value


class NoticeOut(BaseModel):
    was: str  # the verdict before: "Stands"
    now: str  # the verdict now: "Overturned"
    since: str | None  # the match since which it changed, in words
    data: str  # the data it was reviewed on
    text: str


class WatchedClaimOut(BaseModel):
    """One claim of a review, as it stands on the newest data (claim watch)."""

    id: str
    words: str
    verdict: str  # "Stands", "Overturned", "Umpire's call", "Can't review"
    value: float | None  # what its own cut counts now
    data: str
    until: str | None  # the latest match day in that data
    notices: list[NoticeOut]


class ReviewOut(BaseModel):
    id: str
    text: str
    made: str
    answer: str  # the review as it was written that day, receipts and all
    claims: list[WatchedClaimOut]


Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
]


class FixtureIn(BaseModel):
    """A match to prepare for (Day 137): typed in, because the data holds only matches
    already played. Leave `mine` empty to study both sides as a fan."""

    mine: str = Field(default="", max_length=120)
    other: Name
    ground: Name
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    competition: Name
    gender: Literal["male", "female"] = "male"
    scope: Literal["all", "league"] = (
        "all"  # records from all T20 matches, or the league
    )
    squads: dict[str, list[Name]] = Field(default_factory=dict, max_length=2)


class FixtureOut(BaseModel):
    id: str
    mine: str
    other: str
    ground: str
    date: str
    competition: str
    gender: str
    scope: str
    dossiers: int  # how many have been made for it
    status: Literal["building", "ready", "waiting", "failed"]
    error: str | None = None


class DossierFactOut(BaseModel):
    label: str  # "against spin"
    metric: str
    status: Literal["printed", "warned"]  # warned: an Umpire's call, with its warning
    verdict: str  # "Stands" or "Umpire's call"
    text: str  # every number in it with its tag
    warning: str
    judgment: str  # "a weakness", "strong here", or ""
    receipts: list[ReceiptOut]


class PlayerPageOut(BaseModel):
    player: str
    picked_by: Literal["model", "rules"]
    facts: list[DossierFactOut]
    left_out: list[str]  # checked and not printed, with why


class GroundOut(BaseModel):
    text: str
    receipts: list[ReceiptOut]
    why: str


class DossierOut(BaseModel):
    """A dossier (Days 135-137): each player of the other side, the ground, the
    coach's plan, and what changed since the last one."""

    fixture: str  # the fixture's id
    season: str | None
    squad: list[str]
    players: list[PlayerPageOut]
    ground: GroundOut
    suggestions: list[str]
    data: str
    made: str
    changed: list[str]


class ReportLineOut(BaseModel):
    kind: str  # "result", "milestone", "figures", "collapse"...
    text: str  # every number in it with its tag
    receipts: list[ReceiptOut]
    written_by: Literal["model", "rules"]


class MatchReportOut(BaseModel):
    """A match report (Days 138-140): checked lines, and what was refused and why."""

    match_id: str
    date: str
    teams: list[str]
    competition: str | None
    venue: str
    lines: list[ReportLineOut]
    refused: list[str]  # records that did not Stand, lines that did not pass
    data: str
    made: str


class PreviewOut(BaseModel):
    """A preview for fans, from a fixture's dossier (Day 139)."""

    fixture: str
    lines: list[ReportLineOut]


class HealthOut(BaseModel):
    status: Literal["ok"]
    version: str


class PlayerOut(BaseModel):
    id: str
    name: str
    matches: int
    years: str | None  # "2008-2026"


class ClipOut(BaseModel):
    id: str
    bytes: int
    kind: str


class ReportSummary(BaseModel):
    id: str
    question: str
    status: Status
    created: str  # when it was asked, ISO 8601


class ErrorBody(BaseModel):
    code: str  # "not_found", "invalid", "too_large", "unsupported", "internal"
    message: str
    detail: list[str] = []


class ErrorOut(BaseModel):
    """Every error has this one shape (Day 123)."""

    error: ErrorBody
