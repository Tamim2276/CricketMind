"""The rank and record tools (Day 102): a quick count shortlists who might lead, and the
engines count each one exactly, with receipts. The ranking carries its own receipt, so the
place shown ("third") can be made again, like any number (I8)."""

import dataclasses

from cricketmind_v3.application.ports import FactSource, FilterError, Shortlist
from cricketmind_v3.domain.ranks import (
    QUALIFY,
    RANK_ENGINE,
    RANK_VERSION,
    Ranked,
    Ranking,
    best_first,
    place_in,
    who_of,
)
from cricketmind_v3.domain.receipts import UNNAMED, Receipt, query_text
from cricketmind_v3.domain.subject import Subject

SHORTLIST = 10  # the quick count's top ten are counted exactly


def without_who(subject: Subject, who: str) -> Subject:
    """The cut alone: the population a ranking is over."""
    return dataclasses.replace(subject, **{who: None})


def ranking(
    metric: str,
    subject: Subject,
    shortlist: Shortlist,
    source: FactSource,
    qualify: int | None = None,
    data: str | None = None,
) -> Ranking | None:
    """Who leads this measure under the subject's cut; the subject's own row is always
    counted too, so its place is known even off the shortlist. None: not rankable.
    `data`: the data's name for the ranking's receipt; by default its rows' own."""
    who = who_of(metric)
    if who is None:
        return None
    if qualify is None:
        qualify = QUALIFY[metric]
    cut = without_who(subject, who)
    try:
        names = shortlist.candidates(metric, cut, who, qualify, SHORTLIST)
    except FilterError:
        return None
    mine = getattr(subject, who)
    if mine is not None and not _listed(names, mine):
        names = [*names, (mine, mine)]
    rows = []
    seen = set()
    for key, name in names:
        if key in seen:
            continue
        seen.add(key)
        asked = dataclasses.replace(cut, **{who: key})
        try:
            fact = source.fact(metric, asked)
        except FilterError:
            fact = None
        if fact is None:  # the shortlist already held each to the minimum
            continue
        rows.append(Ranked(who=key, name=name, fact=fact))
    ordered = best_first(metric, rows)
    query = query_text(f"rank:{metric}:qualify={qualify}", cut, None)
    place = 0.0  # no subject of its own: the ranking's receipt says only its size
    if mine is not None:
        place = float(place_in(metric, ordered, mine) or 0)
    if data is None:
        data = UNNAMED
        for row in ordered:
            if row.fact.receipt is not None:
                data = row.fact.receipt.data  # the rows were counted on it
                break
    receipt = Receipt(
        data=data,
        engine=RANK_ENGINE,
        version=RANK_VERSION,
        query=query,
        value=place,
        n=len(ordered),
        interval=None,
    )
    return Ranking(
        metric=metric, who=who, qualify=qualify, rows=ordered, receipt=receipt
    )


def _listed(names: list[tuple[str, str]], mine: str) -> bool:
    # already on the shortlist, by register id or by name
    for key, name in names:
        if key == mine or name == mine:
            return True
    return False


def first_to(
    metric: str, subject: Subject, mark: float, shortlist: Shortlist
) -> list[tuple[str, str, object]]:
    """Who reached a total first under the cut: (id, name, the day), earliest first."""
    who = who_of(metric)
    if who is None or metric not in ("runs", "wickets"):
        return []
    try:
        return shortlist.first_to(metric, without_who(subject, who), who, mark)
    except FilterError:
        return []
