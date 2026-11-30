"""The web API's contract (Day 114): every shape that goes in or comes out, decided
before the code. An answer is sent as its parts, not one string: the read-back, the test
of a judgment, the report, what was withheld, what was not found, what a budget stopped,
and a receipt for every number (D-093); and the run itself: its plan and every step
(D-097). FastAPI shows all of it on the /docs page."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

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
