"""The Dossier's research (Day 135): each player's record cut every way a coach would ask,
counted by code from the balls, and ranked by surprise (domain/dossier.py). Nothing here
is shown: the facts a dossier prints come from the engines, with their receipts."""

import dataclasses

from cricketmind_v3.application.ports import DeliveryRepository, FilterError
from cricketmind_v3.domain.balls import tally
from cricketmind_v3.domain.dossier import (
    BATTER,
    BATTER_MEASURES,
    BOWLER,
    BOWLER_MEASURES,
    FLOOR,
    Candidate,
    Fixture,
    cuts_of,
    ranked,
    spread_of,
    usual_cut,
    z_score,
)


def _counts(repo: DeliveryRepository, subject, seen: dict):
    """The balls of a cut, counted once however many measures ask."""
    if subject not in seen:
        try:
            seen[subject] = tally(repo.deliveries(subject))
        except FilterError:
            seen[subject] = None
    return seen[subject]


def research(
    repo: DeliveryRepository, player: str, fixture: Fixture, name: str = ""
) -> list[Candidate]:
    """Every cut of this player's record that has enough balls, most surprising first.
    An all-rounder is cut as a batter and as a bowler. `player` is as the engines are
    asked (a register id when the name is shared); `name`, as the reader sees it."""
    if not name:
        name = player
    seen = {}
    found = []
    for role, measures in ((BATTER, BATTER_MEASURES), (BOWLER, BOWLER_MEASURES)):
        usual = usual_cut(player, role, fixture)
        usual_counts = _counts(repo, usual, seen)
        if not usual_counts:
            continue
        for metric in measures:
            usual_spread = spread_of(metric, usual_counts)
            if usual_spread is None or usual_spread.n < FLOOR:
                continue  # too little of the player's own record to know the usual
            for label, cut in cuts_of(role, usual, fixture):
                cut_counts = _counts(repo, cut, seen)
                if not cut_counts:
                    continue
                cut_spread = spread_of(metric, cut_counts)
                if cut_spread is None:
                    continue
                z = z_score(cut_spread, usual_spread)
                if z is None:
                    continue  # under the floor: never a candidate
                found.append(
                    Candidate(
                        player=name,
                        role=role,
                        label=label,
                        metric=metric,
                        subject=cut,
                        usual=usual,
                        value=cut_spread.value,
                        usual_value=usual_spread.value,
                        n=cut_spread.n,
                        z=z,
                    )
                )
    return ranked(found)


# head to head with the user's side (Day 136): a batter against each of its bowlers, a
# bowler to each of its batters, when both are in the data on at least the floor's balls
MATCHUPS = (
    (BATTER, "strike_rate", "bowler", "against"),
    (BOWLER, "economy", "player", "to"),
)


def matchups(
    repo: DeliveryRepository,
    player: str,
    others: list[str],
    fixture: Fixture,
    name: str = "",
    shown: dict[str, str] | None = None,
) -> list[Candidate]:
    """Each player of the user's side against this one. `shown`: who a register id is."""
    if not name:
        name = player
    if shown is None:
        shown = {}
    seen = {}
    found = []
    for role, metric, field, word in MATCHUPS:
        usual = usual_cut(player, role, fixture)
        usual_counts = _counts(repo, usual, seen)
        if not usual_counts:
            continue
        usual_spread = spread_of(metric, usual_counts)
        if usual_spread is None or usual_spread.n < FLOOR:
            continue
        for other in others:
            if other == player:
                continue
            cut = dataclasses.replace(usual, **{field: other})
            cut_counts = _counts(repo, cut, seen)
            if not cut_counts:
                continue
            cut_spread = spread_of(metric, cut_counts)
            if cut_spread is None:
                continue
            z = z_score(cut_spread, usual_spread)
            if z is None:
                continue
            against = shown.get(other, other)
            found.append(
                Candidate(
                    player=name,
                    role=role,
                    label=f"{word} {against}",
                    metric=metric,
                    subject=cut,
                    usual=usual,
                    value=cut_spread.value,
                    usual_value=usual_spread.value,
                    n=cut_spread.n,
                    z=z,
                    against=against,
                )
            )
    return ranked(found)
