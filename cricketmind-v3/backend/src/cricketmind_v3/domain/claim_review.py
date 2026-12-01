"""A claim to review, as data (Day 99, D-098).

Stat Review reads a stat into this form: whom it is about and its cut (a CricketSubject,
read by the question reader and checked the same way), the measure, the kind of claim,
and the number as written. A written number keeps its precision: "52" stands for 51.5 to
52.5, so a true 52.4 is not called wrong; "52.4" stands for 52.35 to 52.45; "about 50"
for anything within a tenth of it.
"""

import dataclasses
import datetime
import re
from dataclasses import dataclass

from cricketmind_v3.domain.registry import lookup
from cricketmind_v3.domain.subject import CricketSubject

# the kinds of claim
VALUE = "value"  # "Kohli averages 52 in chases"
OVER = "over"  # "over 50", "50+"
UNDER = "under"  # "under 7 an over"
MORE_THAN = "more_than"  # "a better average than Rohit": two subjects, no number
RANK = "rank"  # "the most sixes", "third on the list"
FIRST = "first"  # "the first to 8,000 IPL runs"
ONLY = "only"  # "the only player with ..."
KINDS = (VALUE, OVER, UNDER, MORE_THAN, RANK, FIRST, ONLY)
NEEDS_A_NUMBER = (VALUE, OVER, UNDER)

ABOUT_WORDS = ("about", "around", "nearly", "almost", "roughly", "approximately", "~")
ABOUT = 0.1  # "about 50": within a tenth either way
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_day(text: str) -> bool:
    """A real day, written YYYY-MM-DD: "2025-02-30" is not one."""
    if not DAY.match(text):
        return False
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


class ClaimFormError(ValueError):
    """A claim to review that breaks one of its rules."""


@dataclass(frozen=True, kw_only=True)
class Written:
    """A number as the claim wrote it, and every true value it stands for."""

    text: str  # "52", "about 50", "8%"
    value: float  # 52.0, or 0.08 for "8%"
    low: float
    high: float


def written_number(text: str) -> Written:
    """The number in the words, with its precision. Raises ClaimFormError if none."""
    said = text.strip().lower()
    loose = False
    for word in ABOUT_WORDS:
        if said.startswith(word):
            loose = True
            said = said[len(word) :].strip()
    percent = said.endswith("%")
    digits = said.rstrip("%").rstrip("+").replace(",", "").strip()
    if not re.fullmatch(r"\d+(\.\d+)?", digits):
        raise ClaimFormError(f"'{text}': no number to check")
    value = float(digits)
    places = 0
    if "." in digits:
        places = len(digits.split(".")[1])
    half = 0.5 * 10 ** (-places)
    low = value - half
    high = value + half
    if loose:
        low = min(low, value * (1 - ABOUT))
        high = max(high, value * (1 + ABOUT))
    if percent:  # a share is kept as a fraction, as the engines give it
        value = value / 100
        low = low / 100
        high = high / 100
    return Written(text=text.strip(), value=value, low=low, high=high)


def within(written: Written, actual: float) -> bool:
    """Does the true value fit the number as written? A hair of float error is no error."""
    return written.low - 1e-9 <= actual <= written.high + 1e-9


@dataclass(frozen=True, kw_only=True)
class ClaimToReview:
    """One atomic claim: one measure, one cut, one point."""

    id: str  # "k1": its place in the post
    words: str  # the claim's own words, as written
    metric: str  # a menu row: "batting_average"
    kind: str  # one of KINDS
    subject: CricketSubject  # whom, and the cut: format, dates, opponent, ground...
    number: Written | None = None  # the number as written: VALUE, OVER, UNDER
    other: CricketSubject | None = None  # the other side of MORE_THAN
    rank: int | None = None  # RANK: 1 for "the most", 3 for "third"
    said_on: str | None = None  # the day it was said: "2023-04-12"

    def __post_init__(self):
        if not re.fullmatch(r"k\d+", self.id):
            raise ClaimFormError(f"'{self.id}': a claim's id is 'k' plus digits")
        if self.kind not in KINDS:
            raise ClaimFormError(f"'{self.kind}' is not a kind of claim")
        if lookup(self.metric) is None:
            raise ClaimFormError(f"{self.id}: '{self.metric}' is not on the menu")
        if self.kind in NEEDS_A_NUMBER and self.number is None:
            raise ClaimFormError(f"{self.id}: a {self.kind} claim needs its number")
        if self.kind == MORE_THAN and self.other is None:
            raise ClaimFormError(f"{self.id}: a comparison needs its other side")
        if self.kind == RANK and (self.rank is None or self.rank < 1):
            raise ClaimFormError(f"{self.id}: a rank claim needs its place, 1 or more")
        if self.said_on is not None and not is_day(self.said_on):
            raise ClaimFormError(f"{self.id}: the day it was said is YYYY-MM-DD")


# Saving a claim (Day 134): a reviewed claim is kept, to be reviewed again after each
# refresh (claim watch). Plain data, so it can be written as JSON and read back the same.


def subject_as_data(subject: CricketSubject) -> dict:
    fields = {}
    for field in dataclasses.fields(subject):
        value = getattr(subject, field.name)
        if value is not None:
            fields[field.name] = value
    return fields


def claim_as_data(claim: ClaimToReview) -> dict:
    number = None
    if claim.number is not None:
        number = {
            "text": claim.number.text,
            "value": claim.number.value,
            "low": claim.number.low,
            "high": claim.number.high,
        }
    other = None
    if claim.other is not None:
        other = subject_as_data(claim.other)
    return {
        "id": claim.id,
        "words": claim.words,
        "metric": claim.metric,
        "kind": claim.kind,
        "subject": subject_as_data(claim.subject),
        "number": number,
        "other": other,
        "rank": claim.rank,
        "said_on": claim.said_on,
    }


def claim_from_data(data: dict) -> ClaimToReview:
    number = None
    if data["number"] is not None:
        number = Written(**data["number"])
    other = None
    if data["other"] is not None:
        other = CricketSubject(**data["other"])
    return ClaimToReview(
        id=data["id"],
        words=data["words"],
        metric=data["metric"],
        kind=data["kind"],
        subject=CricketSubject(**data["subject"]),
        number=number,
        other=other,
        rank=data["rank"],
        said_on=data["said_on"],
    )
