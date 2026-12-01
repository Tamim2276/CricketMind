"""The Match Report (Days 138-140, D-098): a reporter that cannot cherry-pick.

One new match -> the stories code finds (domain/match_story.py), career bests and records
(the rank tool) -> the Orchestrator chooses the angle -> for each story, the engines' own
facts, with receipts -> the Writer's sentence, every number a slot, checked at the gate
(C1-C7); a sentence that fails is replaced by code's plain one -> every record through
Stat Review first: only a record that Stands is printed; the rest are listed as refused,
with why. Collapses, big overs and partnerships are told without numbers: no engine
counts them yet (L-118), and a number with no receipt is never printed.
"""

from dataclasses import dataclass

from cricketmind_v3.application.assurance.faith_check import check_with_receipts
from cricketmind_v3.application.assurance.umpire import review_claim
from cricketmind_v3.application.control.match_angle import choose_angle, write_line
from cricketmind_v3.application.evidence.match_records import (
    career_bests,
    season_records,
)
from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.ports import FilterError
from cricketmind_v3.domain.claim_review import RANK, ClaimToReview
from cricketmind_v3.domain.faith.gate import Context
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.ledger import claim_from_entry, file_fact
from cricketmind_v3.domain.match_story import (
    BIG_OVER,
    CAREER_BEST,
    COLLAPSE,
    FIGURES,
    MILESTONE,
    PARTNERSHIP,
    RECORD,
    RESULT,
    SCORE,
    MatchStoryData,
    Story,
    as_named,
    number,
    stories_of,
)
from cricketmind_v3.domain.matches import MatchInfo, day_after
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.render import render, render_claim
from cricketmind_v3.domain.specialists import (
    ALLOWED_MEASURES,
    BATTING,
    BOWLING,
    SPECIALISTS,
    TEAM_MATCH,
)
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.tools import COUNT
from cricketmind_v3.domain.umpire import STANDS
from cricketmind_v3.domain.verdict_words import LABELS


@dataclass(frozen=True, kw_only=True)
class ReportLine:
    kind: str
    text: str  # every number in it with its tag
    receipts: tuple[Receipt, ...]
    written_by: str  # "model", or "rules" when code wrote it


@dataclass(frozen=True, kw_only=True)
class MatchReport:
    match: MatchInfo
    venue: str
    angle_by: str  # who chose the angle: "model" or "rules"
    lines: tuple[ReportLine, ...]
    refused: tuple[str, ...]  # records that did not Stand, and lines not printed
    records: tuple[ClaimToReview, ...]  # the records printed: claim watch keeps them
    data: str
    made: str


def format_of(match: MatchInfo) -> str:
    if match.match_type in ("T20", "IT20"):
        return "T20"
    return match.match_type


def _other(data: MatchStoryData, team: str) -> str:
    if team == data.match.team1:
        return data.match.team2
    return data.match.team1


def in_the_match(data: MatchStoryData, **who) -> CricketSubject:
    """A player's or bowler's numbers in this match alone: that day, against that side.
    A name other players share is asked by register id."""
    asked = {}
    for field, value in who.items():
        if field in ("player", "bowler"):
            value = as_named(data, value)
        asked[field] = value
    return CricketSubject(
        since=data.match.date,
        before=day_after(data.match.date),
        gender=data.match.gender,
        match_format=format_of(data.match),
        **asked,
    )


def record_claim(story: Story, data: MatchStoryData, **narrow) -> ClaimToReview:
    """A record as a claim for Stat Review: first on this season's list, as of the day
    after the match. `narrow` adds filters, as an over-narrow record would."""
    metric = "runs"
    field = "player"
    if story.words.endswith("for wickets"):
        metric = "wickets"
        field = "bowler"
    subject = CricketSubject(
        competition=data.match.competition,
        season=data.season,
        gender=data.match.gender,
        match_format=format_of(data.match),
        before=day_after(data.match.date),
        **{field: as_named(data, story.who)},
        **narrow,
    )
    return ClaimToReview(
        id="k1",
        words=story.words,
        metric=metric,
        kind=RANK,
        subject=subject,
        rank=1,
    )


def plan_line(story: Story, data: MatchStoryData) -> tuple[str, list, str] | None:
    """For one story: the agent who signs it, the facts it needs (metric, subject), and
    code's plain sentence. None: a story this report does not print."""
    who = story.who
    if story.kind == RESULT:
        if data.winner is None:
            said = data.result or "no result"
            return TEAM_MATCH, [], f"{data.match.team1} v {data.match.team2}: {said}."
        loser = _other(data, data.winner)
        metric = "match_won_by_runs"
        if data.won_by_runs is None:
            metric = "match_won_by_wickets"
        subject = CricketSubject(
            team=data.winner,
            opposition=loser,
            date=data.match.date,
            gender=data.match.gender,
        )
        return TEAM_MATCH, [(metric, subject)], f"{data.winner} beat {loser}: {{c1}}."
    bowled = story.kind == FIGURES or (
        story.kind == MILESTONE and number(story, "wickets") is not None
    )
    if bowled:
        against = _other(data, story.team)
        subject = in_the_match(data, bowler=who, opposition=against)
        facts = [("wickets", subject), ("economy", subject)]
        return BOWLING, facts, f"{who} took {{c1}}, at {{c2}}."
    if story.kind in (SCORE, MILESTONE):
        subject = in_the_match(data, player=who, opposition=_other(data, story.team))
        if story.kind == MILESTONE and number(story, "runs") >= 100:
            return BATTING, [("runs", subject)], f"A hundred for {who}: {{c1}}."
        if story.kind == MILESTONE:
            return BATTING, [("runs", subject)], f"A fifty for {who}: {{c1}}."
        return BATTING, [("runs", subject)], f"{who} made {{c1}}."
    if story.kind == PARTNERSHIP:
        one, other = who.split(" and ")
        against = _other(data, story.team)
        facts = [
            ("runs", in_the_match(data, player=one, opposition=against)),
            ("runs", in_the_match(data, player=other, opposition=against)),
        ]
        return BATTING, facts, f"{one} and {other} built the stand: {{c1}} and {{c2}}."
    if story.kind == BIG_OVER:
        return TEAM_MATCH, [], f"An over from {story.who} went for plenty."
    if story.kind == COLLAPSE:
        return TEAM_MATCH, [], f"{story.team} lost wickets in a rush."
    if story.kind == RECORD:
        claim = record_claim(story, data)
        metric = claim.metric
        if metric == "runs":
            sentence = f"{who} now leads this season's run list: {{c1}}."
            return BATTING, [(metric, claim.subject)], sentence
        sentence = f"{who} now leads this season's wicket list: {{c1}}."
        return BOWLING, [(metric, claim.subject)], sentence
    return None  # a career best: no engine counts a past best yet (L-118)


def tools_allowed() -> dict[str, tuple[str, ...]]:
    found = {}
    for specialist_id, specialist in SPECIALISTS.items():
        found[specialist_id] = specialist.tools
    return found


def checked_line(
    story: Story, data: MatchStoryData, source, names: dict, llm
) -> tuple[ReportLine | None, str]:
    """One story's sentence, checked at the gate: (the line, or None and why)."""
    planned = plan_line(story, data)
    if planned is None:
        return None, f"{story.words}: not printed (no engine counts it)"
    agent, asked, plain = planned
    entries = []
    for metric, subject in asked:
        try:
            fact = source.fact(metric, subject)
        except FilterError:
            fact = None
        if fact is None or fact.receipt is None:
            return None, f"{story.words}: the engines have no {metric} for it"
        entries.append(file_fact(COUNT, metric, subject, fact, by=agent))
    claims = []
    slots = []
    for number_of, entry in enumerate(entries, start=1):
        claim = claim_from_entry(f"c{number_of}", entry)
        claims.append(claim)
        slots.append(f"{{c{number_of}}}: {render_claim(claim)}")
    ledger = {}
    for entry in entries:
        ledger[entry.id] = entry
    context = Context(
        allowed=ALLOWED_MEASURES, names=names, ledger=ledger, tools=tools_allowed()
    )
    receipts = []
    for entry in entries:
        receipts.append(entry.fact.receipt)
    written = write_line(llm, story, slots)
    for template, by in ((written, "model"), (plain, "rules")):
        if template is None:
            continue
        try:
            finding = Finding(agent=agent, claims=tuple(claims), template=template)
        except ValueError:
            continue  # its slots and its claims do not match
        failures, _receipts = check_with_receipts(finding, source, context)
        if not failures:
            return (
                ReportLine(
                    kind=story.kind,
                    text=render(finding),
                    receipts=tuple(receipts),
                    written_by=by,
                ),
                "",
            )
    return None, f"{story.words}: its sentence did not pass the checks"


def build_report(match_id: str, context, made: str) -> MatchReport | None:
    """The report on one match, every line checked; None if the match is not there."""
    data = context.match_stories.match(match_id)
    if data is None:
        return None
    source = RoutedSource(context.engines, None)
    names = context.gate_names or context.names
    stories = stories_of(data)
    stories.extend(career_bests(data, stories, context.match_stories))
    stories.extend(season_records(data, stories, context.shortlist, source))
    chosen, angle_by = choose_angle(stories, context.llm)
    lines = []
    refused = []
    records = []
    for story in chosen:
        if story.kind == CAREER_BEST:
            refused.append(f"{story.words}: not printed (no engine counts a past best)")
            continue
        record = None
        if story.kind == RECORD:
            record = record_claim(story, data)
            verdict = review_claim(
                record, source, context.shortlist, context.data_begins
            )
            if verdict.verdict != STANDS:
                why = LABELS[verdict.verdict]
                if verdict.breaking is not None:
                    why += f": it does not hold {verdict.breaking.label}"
                refused.append(f"{story.words}: {why}")
                continue
        line, why = checked_line(story, data, source, names, context.llm)
        if line is None:
            refused.append(why)
            continue
        lines.append(line)
        if record is not None:
            records.append(record)  # printed, so claim watch keeps it
    data_print = ""
    for line in lines:
        for receipt in line.receipts:
            data_print = receipt.data
    return MatchReport(
        match=data.match,
        venue=data.venue,
        angle_by=angle_by,
        lines=tuple(lines),
        refused=tuple(refused),
        records=tuple(records),
        data=data_print,
        made=made,
    )


def report_text(report: MatchReport) -> str:
    """The report as fans read it: a headline (the first line), then the rest."""
    lines = [f"{report.match.team1} v {report.match.team2}, {report.venue}"]
    for line in report.lines:
        lines.append(line.text)
    return "\n".join(lines)
