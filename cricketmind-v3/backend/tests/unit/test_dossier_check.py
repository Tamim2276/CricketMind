"""Day 136, done when: a fragile "weakness" is never printed as one. And the agents'
choice, checked by code. A made-up world: every number invented."""

import dataclasses
import json

from cricketmind_v3.application.assurance.dossier_check import (
    DROPPED,
    PRINTED,
    UNTESTED,
    WARNED,
    check_fact,
)
from cricketmind_v3.application.control.dossier_picks import SYSTEM, choose
from cricketmind_v3.application.ports import FakeLLMByWho
from cricketmind_v3.domain.dossier import Candidate
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.c7_tone import DOWN, UP
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer
from cricketmind_v3.domain.subject import CricketSubject
from tests.world5 import engines

PLAYER = "Iftikhar Ahmed"
NAMES = cricket_gazetteer({PLAYER: ("Iftikhar",), "Fakhar Zaman": ("Fakhar",)})
USUAL = CricketSubject(player=PLAYER, match_format="T20", gender="male", since="2024")
SPIN = dataclasses.replace(USUAL, bowler_type="spin")


def against_spin(value=105.0, usual=130.0, z=-3.3) -> Candidate:
    return Candidate(
        player=PLAYER,
        role="batter",
        label="against spin",
        metric="strike_rate",
        subject=SPIN,
        usual=USUAL,
        value=value,
        usual_value=usual,
        n=400,
        z=z,
    )


def rate(value, n=400) -> Fact:
    return Fact(value=value, n=n)


def world(moved: dict[str, float], comparison=(-30.0, -6.0)):
    """Iftikhar against spin: 105.0 since 2024, the usual 130.0; the other windows as
    given; the comparison with the average batter with its range."""
    rows = [
        ("strike_rate", SPIN, rate(105.0)),
        ("strike_rate", USUAL, rate(130.0, 2000)),
    ]
    for since, value in moved.items():
        if since == "any":
            rows.append(
                ("strike_rate", dataclasses.replace(SPIN, since=None), rate(value, 900))
            )
        else:
            rows.append(
                ("strike_rate", dataclasses.replace(SPIN, since=since), rate(value))
            )
    if comparison is not None:
        low, high = comparison
        middle = (low + high) / 2
        rows.append(
            (
                "sr_vs_average",
                SPIN,
                Fact(value=middle, n=400, interval=(low, high)),
            )
        )
    return engines(*rows)


ROBUST = {"2023": 108.0, "2025": 101.0, "2022": 111.0, "2026": 99.0, "any": 112.0}
FRAGILE = {"2023": 135.0, "2025": 132.0, "2022": 140.0, "2026": 131.0, "any": 137.0}


def tone_words(text: str) -> list[str]:
    found = []
    for word in UP + DOWN:
        if f" {word}" in f" {text.lower()}":
            found.append(word)
    return found


def test_a_robust_weakness_backed_by_its_comparison_is_printed_as_one():
    checked = check_fact(against_spin(), world(ROBUST), None, NAMES)
    assert checked.status == PRINTED and checked.judgment == "a weakness"
    assert checked.text == (
        "Iftikhar Ahmed against spin: a strike rate of 105.0 [D, 400 balls]; usually a "
        "strike rate of 130.0 [D, 2000 balls]; a weakness, at a strike-rate difference "
        "of -18.0 from the average batter [D, 400 balls, range -30.0 to -6.0]."
    )
    assert len(checked.receipts) == 3 and checked.warning == ""


def test_a_fragile_weakness_is_never_printed_as_one():
    """Right on its own window, but not when the seasons move: an Umpire's call. Even
    with a comparison that says worse, no judgment is written; the fact comes only with
    its warning."""
    checked = check_fact(against_spin(), world(FRAGILE), None, NAMES)
    assert checked.status == WARNED and checked.verdict == "umpires_call"
    assert checked.judgment == "" and tone_words(checked.text) == []
    assert checked.warning.startswith("Umpire's call: this holds only for this cut")
    assert "it does not hold from 2023" in checked.warning


def test_no_comparison_no_judgment():
    checked = check_fact(against_spin(), world(ROBUST, comparison=None), None, NAMES)
    assert checked.status == PRINTED and checked.judgment == ""
    assert tone_words(checked.text) == []


def test_a_comparison_whose_range_crosses_zero_backs_nothing():
    checked = check_fact(against_spin(), world(ROBUST, (-20.0, 4.0)), None, NAMES)
    assert checked.status == PRINTED and checked.judgment == ""


def test_a_fact_the_engines_cannot_count_again_is_dropped():
    checked = check_fact(against_spin(), engines(), None, NAMES)
    assert checked.status == DROPPED and checked.text == ""
    assert checked.why == "the engines have no count for this cut"


def test_a_sentence_about_the_wrong_player_is_dropped():
    """The counts are Iftikhar's; a sentence naming Fakhar with them fails C6."""
    wrong = dataclasses.replace(against_spin(), player="Fakhar Zaman")
    checked = check_fact(wrong, world(ROBUST), None, NAMES)
    assert checked.status == DROPPED and "C6" in checked.why


def candidates() -> list[Candidate]:
    made = []
    for label, z in (("against spin", -5.0), ("at the death", 4.0), ("recently", -2.0)):
        made.append(dataclasses.replace(against_spin(), label=label, z=z))
    made.append(dataclasses.replace(against_spin(), metric="dismissal_rate", z=-4.5))
    return made


def test_with_no_model_the_three_most_surprising_one_for_each_cut():
    chosen, by = choose(PLAYER, candidates(), None)
    labels = []
    for candidate in chosen:
        labels.append(candidate.label)
    assert by == "rules" and labels == ["against spin", "at the death", "recently"]


def test_the_model_picks_by_id_and_code_checks_the_pick():
    llm = FakeLLMByWho(
        {SYSTEM[:40]: [json.dumps({"picks": ["d3", "d9", "d1"], "why": "x"})]}
    )
    chosen, by = choose(PLAYER, candidates(), llm)
    labels = []
    for candidate in chosen:
        labels.append(candidate.label)
    assert by == "model" and labels == ["recently", "against spin"]  # d9 is not offered
    nothing = FakeLLMByWho({SYSTEM[:40]: [json.dumps({"picks": ["d42"], "why": "x"})]})
    assert choose(PLAYER, candidates(), nothing)[1] == "rules"


def test_a_fact_nothing_near_could_test_prints_only_with_its_warning():
    """ "Recently" keeps its dates, so no nearby cut moves it: it Stands untested. It is
    printed only with its warning, carries no judgment, and makes no suggestion (the
    Phase 6B review found it printed as a plain fact)."""
    recent = dataclasses.replace(USUAL, since="2026")
    candidate = Candidate(
        player=PLAYER,
        role="batter",
        label="recently",
        metric="strike_rate",
        subject=recent,
        usual=USUAL,
        value=118.0,
        usual_value=130.0,
        n=60,
        z=-2.1,
    )
    source = engines(
        ("strike_rate", recent, Fact(value=118.0, n=60)),
        ("strike_rate", USUAL, Fact(value=130.0, n=2000)),
        ("sr_vs_average", recent, Fact(value=-20.0, n=60, interval=(-30.0, -10.0))),
    )
    checked = check_fact(candidate, source, None, NAMES)
    assert checked.status == WARNED and checked.warning == UNTESTED
    assert checked.judgment == "" and "weakness" not in checked.text
