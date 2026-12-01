"""Claim watch (Day 134): every saved claim is reviewed again after each refresh, by the
same Umpire. A verdict that changed becomes a notice, naming the match since which it
changed: the days that came in are tried one at a time, and the first day after which
the claim's point turns names its match ("Overturned since Pakistan v Sri Lanka, 20
October 2026"). Claims come from Stat Review, and from every record a report prints.
"""

import dataclasses
from dataclasses import dataclass

from cricketmind_v3.application.assurance.umpire import measure, review_claim
from cricketmind_v3.application.ports import (
    FactSource,
    FilterError,
    MatchIndex,
    Shortlist,
)
from cricketmind_v3.domain.claim_review import (
    FIRST,
    ONLY,
    RANK,
    ClaimToReview,
    claim_as_data,
    claim_from_data,
)
from cricketmind_v3.domain.formats import format_named
from cricketmind_v3.domain.matches import MatchInfo, day_after, match_name
from cricketmind_v3.domain.ranks import QUALIFY
from cricketmind_v3.domain.receipts import UNNAMED
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import (
    CANT_REVIEW,
    STANDS,
    UMPIRES_CALL,
    as_of,
    counts_on,
    point_holds,
)
from cricketmind_v3.domain.verdict_words import LABELS

RIGHT = (STANDS, UMPIRES_CALL)  # the claim's point held on its own cut


@dataclass(frozen=True, kw_only=True)
class SavedClaim:
    id: str  # "r1a2b3c4d5e-k1": its review's id, and its place in the post
    review: str  # the review it came from
    claim: ClaimToReview
    verdict: str
    value: float | None  # what its own cut counted
    data: str  # the data fingerprint it was last reviewed on
    until: str | None  # the day of the latest match in that data
    source: str = "review"  # "review" (Stat Review) or "report" (a printed record)


@dataclass(frozen=True, kw_only=True)
class Notice:
    claim: str  # the saved claim's id
    words: str  # the claim's own words
    was: str
    now: str
    since: MatchInfo | None  # the match since which it changed, when one is found
    data: str  # the data it was reviewed on this time
    text: str  # the notice, in words


def saved_as_data(saved: SavedClaim) -> dict:
    return {
        "id": saved.id,
        "review": saved.review,
        "claim": claim_as_data(saved.claim),
        "verdict": saved.verdict,
        "value": saved.value,
        "data": saved.data,
        "until": saved.until,
        "source": saved.source,
    }


def saved_from_data(row: dict) -> SavedClaim:
    return SavedClaim(
        id=row["id"],
        review=row["review"],
        claim=claim_from_data(row["claim"]),
        verdict=row["verdict"],
        value=row["value"],
        data=row["data"],
        until=row["until"],
        source=row["source"],
    )


def notice_as_data(notice: Notice) -> dict:
    since = None
    if notice.since is not None:
        since = dataclasses.asdict(notice.since)
    return {
        "claim": notice.claim,
        "words": notice.words,
        "was": notice.was,
        "now": notice.now,
        "since": since,
        "data": notice.data,
        "text": notice.text,
    }


def notice_from_data(row: dict) -> Notice:
    since = None
    if row["since"] is not None:
        since = MatchInfo(**row["since"])
    return Notice(
        claim=row["claim"],
        words=row["words"],
        was=row["was"],
        now=row["now"],
        since=since,
        data=row["data"],
        text=row["text"],
    )


def notice_words(words: str, was: str, now: str, since: MatchInfo | None) -> str:
    if since is not None:
        return (
            f'"{words}": {LABELS[now]} since {match_name(since)} '
            f"(it was {LABELS[was]})."
        )
    return f'"{words}": now {LABELS[now]} (it was {LABELS[was]}), on the newer data.'


def _holds_as_of(
    claim: ClaimToReview,
    day: str,
    source: FactSource,
    shortlist: Shortlist | None,
    qualify: int | None,
) -> bool | None:
    # the claim's point, counting everything before this day
    counted = measure(claim, as_of(claim.subject, day), source, shortlist, qualify)
    return point_holds(
        claim, counted.value, counted.place, counted.other, counted.reached
    )


def _fits(subject: CricketSubject, match: MatchInfo) -> bool:
    # a match the cut counts: its competition, men's or women's, and format
    if subject.competition is not None and match.competition != subject.competition:
        return False
    if subject.gender is not None and match.gender != subject.gender:
        return False
    if subject.match_format is not None:
        named = format_named(subject.match_format)
        if named is None or match.match_type not in named.match_types:
            return False
    return True


def _played_on(matches: MatchIndex, day: str, side: CricketSubject) -> list[MatchInfo]:
    # the matches of that day this side played; none when its name is shared
    who = side.player or side.bowler
    if who is None and side.team is None:
        return []
    try:
        return matches.matches_on(day, player=who, team=side.team)
    except FilterError:
        return []


def turned_by(claim: ClaimToReview, day: str, matches: MatchIndex) -> MatchInfo | None:
    """The match of that day that turned the claim: one its own side played, or the other
    side of a comparison; for a claim about a list, the only match that day its cut
    counts. None when that cannot be told."""
    sides = [claim.subject]
    if claim.other is not None:
        sides.append(claim.other)
    for side in sides:
        found = _played_on(matches, day, side)
        if len(found) == 1:
            return found[0]
    if claim.kind not in (RANK, ONLY, FIRST):
        return None  # its own numbers move only when its own sides play
    fitting = []
    for match in matches.matches_on(day):
        if _fits(claim.subject, match):
            fitting.append(match)
    if len(fitting) == 1:
        return fitting[0]
    return None


def changed_since(
    claim: ClaimToReview,
    was_right: bool,
    until: str | None,
    source: FactSource,
    shortlist: Shortlist | None,
    matches: MatchIndex,
) -> MatchInfo | None:
    """The first match after which the claim's point turned: each day that came in, and
    that the claim's own dates count, is tried in order, counting everything up to the
    end of that day. None when no new match turned it: a match added late, or one
    corrected, already turns it on the old data's last day."""
    if until is None:
        return None
    qualify = None
    if claim.kind in (RANK, ONLY):
        qualify = QUALIFY.get(claim.metric)
    before = _holds_as_of(claim, day_after(until), source, shortlist, qualify)
    if before is not None and before != was_right:
        return None
    for day in matches.days_after(until):
        if not counts_on(claim.subject, day):
            continue
        holds = _holds_as_of(claim, day_after(day), source, shortlist, qualify)
        if holds is None or holds == was_right:
            continue
        return turned_by(claim, day, matches)
    return None


def watch(
    saved: list[SavedClaim],
    source: FactSource,
    shortlist: Shortlist | None,
    matches: MatchIndex,
    data: str,
    data_begins: str = "2003",
) -> tuple[list[SavedClaim], list[Notice]]:
    """Every saved claim reviewed on the new data: the claims as they stand now, and a
    notice for each verdict that changed."""
    updated = []
    notices = []
    latest = matches.latest_day()
    for old in saved:
        new = review_claim(old.claim, source, shortlist, data_begins)
        value = None
        if new.measured is not None:
            value = new.measured.value
        updated.append(
            dataclasses.replace(
                old, verdict=new.verdict, value=value, data=data, until=latest
            )
        )
        if new.verdict == old.verdict:
            continue
        since = None
        turned = (old.verdict in RIGHT) != (new.verdict in RIGHT)
        if turned and CANT_REVIEW not in (old.verdict, new.verdict):
            since = changed_since(
                old.claim, old.verdict in RIGHT, old.until, source, shortlist, matches
            )
        notices.append(
            Notice(
                claim=old.id,
                words=old.claim.words,
                was=old.verdict,
                now=new.verdict,
                since=since,
                data=data,
                text=notice_words(old.claim.words, old.verdict, new.verdict, since),
            )
        )
    return updated, notices


def data_of(verdicts) -> str:
    """The data fingerprint the review counted on: its receipts say it."""
    for verdict in verdicts:
        if verdict.measured is None:
            continue
        for receipt in verdict.measured.receipts:
            if receipt.data and receipt.data != UNNAMED:
                return receipt.data
    return ""


def saved_from_verdicts(
    review_id: str, verdicts, until: str | None, source: str = "review"
) -> list[SavedClaim]:
    """Each reviewed claim, kept to be reviewed again after each refresh."""
    data = data_of(verdicts)
    saved = []
    for verdict in verdicts:
        value = None
        if verdict.measured is not None:
            value = verdict.measured.value
        saved.append(
            SavedClaim(
                id=f"{review_id}-{verdict.claim.id}",
                review=review_id,
                claim=verdict.claim,
                verdict=verdict.verdict,
                value=value,
                data=data,
                until=until,
                source=source,
            )
        )
    return saved
