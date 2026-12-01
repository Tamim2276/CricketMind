"""Every fact a dossier may print (Day 136): counted again by the engines, with
receipts; moved through the Umpire's nearby cuts; and written in a sentence that must
pass the gate (C1-C7), as any finding must.

    Stands          printed as a fact
    Umpire's call   printed only with its warning: never as a plain fact
    untested        Stands, but no nearby cut could be counted ("recently" keeps its
                    dates): printed only with its warning, like an Umpire's call
    anything else   not printed, and the dossier says why

A judgment ("a weakness", "strong here") is written only for a fact that Stands, and
only when a comparison with its range backs it (C7): the batter against the average
batter, under the same cut. A bowler's facts carry no judgment: no comparison is kept
for bowlers.
"""

from dataclasses import dataclass

from cricketmind_v3.application.assurance.faith_check import check_with_receipts
from cricketmind_v3.application.assurance.umpire import review_claim
from cricketmind_v3.application.ports import FactSource, FilterError, Shortlist
from cricketmind_v3.domain.dossier import (
    BATTER,
    Candidate,
    as_claim,
    defining,
    weaker,
)
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.gate import Context
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.ledger import claim_from_entry, file_fact
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.render import render
from cricketmind_v3.domain.specialists import (
    ALLOWED_MEASURES,
    BATTING,
    BOWLING,
    SPECIALISTS,
)
from cricketmind_v3.domain.tools import COUNT, tool_for
from cricketmind_v3.domain.umpire import STANDS, UMPIRES_CALL
from cricketmind_v3.domain.verdict_words import LABELS

PRINTED = "printed"
WARNED = "warned"  # an Umpire's call, or untested: printed with its warning
DROPPED = "dropped"
UNTESTED = "Untested: no nearby cut could be counted, so it may hold only for this cut"
AGENTS = {BATTER: BATTING, "bowler": BOWLING}
COMPARISON = "sr_vs_average"  # the batter against the average batter, same cut


@dataclass(frozen=True, kw_only=True)
class CheckedFact:
    candidate: Candidate
    status: str  # printed, warned or dropped
    verdict: str  # the Umpire's
    text: str  # the sentence, every number with its tag ("" when dropped)
    warning: str  # an Umpire's call's warning, in words
    judgment: str  # "a weakness", "strong here" or ""
    receipts: tuple[Receipt, ...]
    why: str = ""  # why it was dropped


def tools_allowed() -> dict[str, tuple[str, ...]]:
    found = {}
    for specialist_id, specialist in SPECIALISTS.items():
        found[specialist_id] = specialist.tools
    return found


def _fact(source: FactSource, metric: str, subject) -> Fact | None:
    try:
        return source.fact(metric, subject)
    except FilterError:
        return None


def _dropped(candidate: Candidate, verdict: str, why: str) -> CheckedFact:
    return CheckedFact(
        candidate=candidate,
        status=DROPPED,
        verdict=verdict,
        text="",
        warning="",
        judgment="",
        receipts=(),
        why=why,
    )


def _judgment(candidate: Candidate, source: FactSource) -> tuple[str, Fact | None]:
    """A judgment only a comparison with its range can back: its whole range on the
    judgment's side of zero."""
    if candidate.role != BATTER or candidate.metric != "strike_rate":
        return "", None
    comparison = _fact(source, COMPARISON, candidate.subject)
    if comparison is None or comparison.interval is None:
        return "", None
    low, high = comparison.interval
    if weaker(candidate) and high < 0:
        return "a weakness", comparison
    if not weaker(candidate) and low > 0:
        return "strong here", comparison
    return "", None


def check_fact(
    candidate: Candidate,
    source: FactSource,
    shortlist: Shortlist | None,
    names: dict,
    data_begins: str = "2003",
) -> CheckedFact:
    agent = AGENTS[candidate.role]
    cut = _fact(source, candidate.metric, candidate.subject)
    usual = _fact(source, candidate.metric, candidate.usual)
    if cut is None or usual is None or cut.receipt is None or usual.receipt is None:
        return _dropped(candidate, "", "the engines have no count for this cut")
    reviewed = review_claim(
        as_claim(candidate), source, shortlist, data_begins, keep=defining(candidate)
    )
    if reviewed.verdict not in (STANDS, UMPIRES_CALL):
        why = LABELS[reviewed.verdict]
        if reviewed.reason:
            why += f": {reviewed.reason}"
        return _dropped(candidate, reviewed.verdict, why)
    # Stands with nothing near it judged: nothing moved it, so nothing tested it
    untested = reviewed.verdict == STANDS and reviewed.share is None
    judgment = ""
    comparison = None
    if reviewed.verdict == STANDS and not untested:
        judgment, comparison = _judgment(candidate, source)
    tool = tool_for(candidate.metric) or COUNT
    entries = [
        file_fact(tool, candidate.metric, candidate.subject, cut, by=agent),
        file_fact(tool, candidate.metric, candidate.usual, usual, by=agent),
    ]
    template = f"{candidate.player} {candidate.label}: {{c1}}; usually {{c2}}"
    if comparison is not None:
        entries.append(
            file_fact(COUNT, COMPARISON, candidate.subject, comparison, by=agent)
        )
        if judgment == "a weakness":
            template += "; a weakness, at {c3}"
        else:
            template += "; strong here, at {c3}"
    template += "."
    claims = []
    for number, entry in enumerate(entries, start=1):
        claims.append(claim_from_entry(f"c{number}", entry))
    finding = Finding(agent=agent, claims=tuple(claims), template=template)
    ledger = {}
    for entry in entries:
        ledger[entry.id] = entry
    context = Context(
        allowed=ALLOWED_MEASURES, names=names, ledger=ledger, tools=tools_allowed()
    )
    failures, _receipts = check_with_receipts(finding, source, context)
    if failures:
        reasons = []
        for failure in failures:
            reasons.append(f"{failure.check}: {failure.reason}")
        return _dropped(candidate, reviewed.verdict, "; ".join(reasons))
    warning = ""
    status = PRINTED
    if reviewed.verdict == UMPIRES_CALL:
        status = WARNED
        warning = "Umpire's call: this holds only for this cut"
        if reviewed.breaking is not None:
            warning += f"; it does not hold {reviewed.breaking.label}"
    elif untested:
        status = WARNED  # so never a suggestion either
        warning = UNTESTED
    receipts = []
    for entry in entries:
        receipts.append(entry.fact.receipt)
    return CheckedFact(
        candidate=candidate,
        status=status,
        verdict=reviewed.verdict,
        text=render(finding),
        warning=warning,
        judgment=judgment,
        receipts=tuple(receipts),
    )
