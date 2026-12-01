"""The Dossier (Days 135-137, D-098): an analyst for a team that has none.

A saved fixture -> the other side's squad (its latest season, or typed in) -> for each
player, the record cut every way and ranked by surprise (code) -> the analyst picks up to
three, plus the matchups with the user's side (an agent; or code) -> each fact counted
again by the engines, moved through the Umpire's nearby cuts and written in a sentence
the gate passes (C1-C7) -> the ground -> the coach's plan, in words -> what changed since
the last dossier. Every number printed has a receipt.
"""

import dataclasses
from dataclasses import dataclass

from cricketmind_v3.application.assurance.dossier_check import (
    DROPPED,
    PRINTED,
    CheckedFact,
    check_fact,
)
from cricketmind_v3.application.assurance.faith_check import check_with_receipts
from cricketmind_v3.application.control.dossier_picks import choose
from cricketmind_v3.application.evidence.dossier_research import matchups, research
from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.ports import FilterError
from cricketmind_v3.domain.dossier import (
    WINDOW,
    Fixture,
    defining,
    ground_named,
    weaker,
)
from cricketmind_v3.domain.faith.gate import Context
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.ledger import claim_from_entry, file_fact
from cricketmind_v3.domain.names import shared_names
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.render import render
from cricketmind_v3.domain.specialists import ALLOWED_MEASURES, SPECIALISTS, VENUE
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.tools import COUNT

MATCHUPS_SHOWN = 2  # the strongest head-to-heads for each player
CLEAR = 2.0  # standard errors: a difference a suggestion may rest on


@dataclass(frozen=True, kw_only=True)
class PlayerPage:
    player: str
    picked_by: str  # "model" or "rules"
    facts: tuple[CheckedFact, ...]  # printed, or printed with their warning
    left_out: tuple[str, ...]  # what was checked and not printed, and why


@dataclass(frozen=True, kw_only=True)
class GroundPage:
    text: str  # the checked sentence; "" if there is none
    receipts: tuple[Receipt, ...]
    why: str = ""


@dataclass(frozen=True, kw_only=True)
class Dossier:
    fixture: Fixture
    season: str | None  # the squad's season, or None when it was typed in
    squad: tuple[str, ...]
    players: tuple[PlayerPage, ...]
    ground: GroundPage
    suggestions: tuple[str, ...]
    data: str  # the data fingerprint every receipt names
    made: str
    changed: tuple[str, ...] = ()  # since the last dossier for this fixture


def squad_of(team: str, fixture: Fixture, squads) -> tuple[str | None, list[str]]:
    """The squad typed in for this fixture, or the side's latest season's."""
    typed = fixture.squads.get(team)
    if typed:
        return None, list(typed)
    if squads is None:
        return None, []
    return squads.latest_squad(team, fixture.competition, fixture.gender)


def ground_page(fixture: Fixture, source, names: dict) -> GroundPage:
    """How the ground plays: first-innings scores, chasing, and pace and spin wickets,
    from the same window as the players' records."""
    since = str(int(fixture.date[:4]) - WINDOW)
    ground = CricketSubject(
        venue=fixture.ground,
        match_format="T20",
        gender=fixture.gender,
        since=since,
    )
    asked = [
        ("venue_first_innings_avg", ground),
        ("venue_chasing_win_share", ground),
        ("venue_wicket_share", dataclasses.replace(ground, bowler_type="pace")),
        ("venue_wicket_share", dataclasses.replace(ground, bowler_type="spin")),
    ]
    entries = []
    for metric, subject in asked:
        try:
            fact = source.fact(metric, subject)
        except FilterError:
            fact = None
        if fact is None or fact.receipt is None:
            measure = metric.removeprefix("venue_").replace("_", " ")
            if subject.bowler_type is not None:
                measure += f" of {subject.bowler_type}"
            why = f"the engines have no {measure} for this ground in this window"
            return GroundPage(text="", receipts=(), why=why)
        entries.append(file_fact(COUNT, metric, subject, fact, by=VENUE))
    claims = []
    for number, entry in enumerate(entries, start=1):
        claims.append(claim_from_entry(f"c{number}", entry))
    finding = Finding(
        agent=VENUE,
        claims=tuple(claims),
        template=(
            f"At {fixture.ground}: {{c1}}; {{c2}}; pace bowlers take {{c3}}, and spin "
            "bowlers {c4}."
        ),
    )
    ledger = {}
    for entry in entries:
        ledger[entry.id] = entry
    tools = {}
    for specialist_id, specialist in SPECIALISTS.items():
        tools[specialist_id] = specialist.tools
    context = Context(allowed=ALLOWED_MEASURES, names=names, ledger=ledger, tools=tools)
    failures, _receipts = check_with_receipts(finding, source, context)
    if failures:
        # said in words: a check's own reason carries numbers with no receipt
        why = "its sentence did not pass the checks"
        too_few = True
        for failure in failures:
            if failure.check != "C3":
                too_few = False
        if too_few:
            why = "too few innings at this ground in this window to say how it plays"
        return GroundPage(text="", receipts=(), why=why)
    receipts = []
    for entry in entries:
        receipts.append(entry.fact.receipt)
    return GroundPage(text=render(finding), receipts=tuple(receipts))


# the coach's plan (Day 137): words only, each pointing to a printed fact; for a cut
# where the player is below the usual, and one where the player is above it
BATTER_PLANS = {
    "against spin": ("bowl spin to {p}", "keep spin away from {p}"),
    "against pace": ("bowl pace to {p}", "keep pace away from {p}"),
    "in the powerplay": ("attack {p} in the powerplay", "contain {p} in the powerplay"),
    "in the middle overs": (
        "squeeze {p} in the middle overs",
        "set a defensive field for {p} in the middle overs",
    ),
    "at the death": (
        "keep {p} on strike at the death",
        "keep {p} off strike at the death",
    ),
    "batting first": (
        "attack {p} when that side bats first",
        "contain {p} when that side bats first",
    ),
    "chasing": (
        "set a target and attack {p} in the chase",
        "keep {p} quiet in the chase",
    ),
    "recently": (
        "test {p} early: the recent record is below the usual",
        "do not trust a slow start from {p}",
    ),
}
BOWLER_PLANS = {
    "to left-handers": (
        "send left-handers in against {p}",
        "keep left-handers away from {p}",
    ),
    "to right-handers": (
        "send right-handers in against {p}",
        "keep right-handers away from {p}",
    ),
    "in the powerplay": (
        "take on {p} in the powerplay",
        "play {p} out in the powerplay",
    ),
    "in the middle overs": (
        "take on {p} in the middle overs",
        "play {p} out in the middle overs",
    ),
    "at the death": (
        "save wickets to take on {p} at the death",
        "play {p} out at the death",
    ),
    "bowling first": ("bat first and take on {p}", "chase against {p}"),
    "defending": ("chase, and take on {p}", "bat first against {p}"),
    "recently": (
        "take on {p}: the recent record is below the usual",
        "respect {p}'s recent form",
    ),
}


def plan_for(checked: CheckedFact) -> str | None:
    """What a coach might do about one fact; which kind of fact it is comes from the
    field that makes its cut, never from its words ("at the death" is no ground)."""
    candidate = checked.candidate
    worse = weaker(candidate)
    player = candidate.player
    made_by = defining(candidate)
    if made_by == ("venue",):
        if worse:
            return f"{player} has done less at this ground: plan to attack"
        return f"{player} has done more at this ground: plan for it"
    if made_by == ("bowler",):  # the batter against one of the user's bowlers
        bowler = candidate.against or candidate.subject.bowler
        if worse:
            return f"bring on {bowler} when {player} bats"
        return f"keep {bowler} away from {player}"
    if made_by == ("player",):  # the bowler to one of the user's batters
        batter = candidate.against or candidate.subject.player
        if worse:
            return f"let {batter} face {player}"
        return f"keep {batter} away from {player}"
    plans = BATTER_PLANS
    if candidate.role == "bowler":
        plans = BOWLER_PLANS
    if candidate.label not in plans:
        return None
    below, above = plans[candidate.label]
    chosen = above
    if worse:
        chosen = below
    return chosen.replace("{p}", player)


def coach_plan(pages: list[PlayerPage]) -> tuple[str, ...]:
    """Suggestions, labelled as such, each pointing to the fact behind it: from facts
    that Stand and differ from the player's usual by two standard errors or more; never
    from an Umpire's call."""
    found = []
    for page in pages:
        for checked in page.facts:
            if checked.status != PRINTED or abs(checked.candidate.z) < CLEAR:
                continue
            words = plan_for(checked)
            if words is None:
                continue
            candidate = checked.candidate
            line = f"Suggestion: {words}. (See {candidate.player} {candidate.label}.)"
            if line not in found:
                found.append(line)
    return tuple(found)


def build_dossier(fixture: Fixture, context, made: str) -> Dossier:
    """The whole dossier, on the context's data."""
    source = RoutedSource(context.engines, None)
    names = context.gate_names or context.names
    if context.grounds:
        # the register's name for the ground, which the engines count by
        fixture = dataclasses.replace(
            fixture, ground=ground_named(fixture.ground, context.grounds)
        )
    season, squad = squad_of(fixture.other, fixture, context.squads)
    mine = []
    if fixture.mine:
        _season, mine = squad_of(fixture.mine, fixture, context.squads)
    # who a register id is: a squad gives one for a name other players share
    shown = {}
    for known in context.players:
        shown[known.person_id] = known.name
    shared = shared_names(list(context.players))
    pages = []
    names_in_squad = []
    for player in squad:
        name = shown.get(player, player)
        names_in_squad.append(name)
        candidates = research(context.deliveries, player, fixture, name)
        picked, by = choose(name, candidates, context.llm)
        heads = matchups(context.deliveries, player, mine, fixture, name, shown)
        heads = heads[:MATCHUPS_SHOWN]
        facts = []
        left_out = []
        if player in shared:
            # typed in by name: the engines cannot tell which one is meant
            left_out.append(
                "several players have this name: type the one you mean by register id"
            )
        for candidate in picked + heads:
            checked = check_fact(
                candidate, source, context.shortlist, names, context.data_begins
            )
            if checked.status == DROPPED:
                left_out.append(f"{candidate.label}, {candidate.metric}: {checked.why}")
            else:
                facts.append(checked)
        pages.append(
            PlayerPage(
                player=name,
                picked_by=by,
                facts=tuple(facts),
                left_out=tuple(left_out),
            )
        )
    ground = ground_page(fixture, source, names)
    data = ""
    for receipt in ground.receipts:
        data = receipt.data
    for page in pages:
        for checked in page.facts:
            for receipt in checked.receipts:
                data = receipt.data
    return Dossier(
        fixture=fixture,
        season=season,
        squad=tuple(names_in_squad),
        players=tuple(pages),
        ground=ground,
        suggestions=coach_plan(pages),
        data=data,
        made=made,
    )


def fact_lines(dossier_data: dict) -> dict[str, str]:
    """A saved dossier's printed facts, by player, cut and measure: what is compared
    when the dossier is made again."""
    found = {}
    for page in dossier_data["players"]:
        for checked in page["facts"]:
            candidate = checked["candidate"]
            key = f"{candidate['player']} {candidate['label']} ({candidate['metric']})"
            shown = checked["text"]
            if checked["warning"]:
                shown += " " + checked["warning"]
            found[key] = shown
    return found


def changes(previous: dict | None, current: dict) -> tuple[str, ...]:
    """What changed since the last dossier: facts new, gone, or moved."""
    if previous is None:
        return ()
    before = fact_lines(previous)
    now = fact_lines(current)
    found = []
    for key in now:
        if key not in before:
            found.append(f"New: {key}.")
        elif now[key] != before[key]:
            found.append(f"Updated: {key}.")
    for key in before:
        if key not in now:
            found.append(f"No longer printed: {key}.")
    return tuple(found)


PREVIEW_FACTS = 4  # the facts a fans' preview tells


def by_surprise_of(checked: dict) -> float:
    return -abs(checked["candidate"]["z"])


def preview_lines(data: dict) -> list[dict]:
    """A preview for fans from a dossier's research (Day 139): the ground, then the
    clearest facts that Stand, each already checked, with its receipts."""
    lines = []
    ground = data["ground"]
    if ground["text"]:
        lines.append({"text": ground["text"], "receipts": ground["receipts"]})
    standing = []
    for page in data["players"]:
        for checked in page["facts"]:
            if checked["status"] == PRINTED and abs(checked["candidate"]["z"]) >= CLEAR:
                standing.append(checked)
    standing.sort(key=by_surprise_of)
    for checked in standing[:PREVIEW_FACTS]:
        lines.append({"text": checked["text"], "receipts": checked["receipts"]})
    return lines
