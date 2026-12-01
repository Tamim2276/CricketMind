"""Day 135, done when: on a made-up squad, the surprising fact ranks first, and a tiny
sample never does. Every ball here is made up."""

import math

import pytest

from cricketmind_v3.application.evidence.dossier_research import research
from cricketmind_v3.application.ports import FakeDeliveryRepository
from cricketmind_v3.domain import measures
from cricketmind_v3.domain.balls import Ball, tally
from cricketmind_v3.domain.dossier import (
    BATTER,
    Fixture,
    Spread,
    cuts_of,
    spread_of,
    usual_cut,
    weaker,
    z_score,
)

FIXTURE = Fixture(
    id="fx1",
    mine="Rangpur Riders",
    other="Fortune Barishal",
    ground="Shere Bangla National Stadium, Mirpur",
    date="2027-01-10",
    competition="Bangladesh Premier League",
)


def ball(runs=0, out=False, wides=0, noballs=0, kind="caught") -> Ball:
    return Ball(
        match_type="T20",
        gender="male",
        batter="Made Up",
        runs_batter=runs,
        wides=wides,
        noballs=noballs,
        player_out="Made Up" if out else None,
        wicket_kind=kind if out else None,
    )


def balls(dots=0, ones=0, fours=0, sixes=0, outs=0) -> list[Ball]:
    made = []
    for _ in range(dots):
        made.append(ball())
    for _ in range(ones):
        made.append(ball(runs=1))
    for _ in range(fours):
        made.append(ball(runs=4))
    for _ in range(sixes):
        made.append(ball(runs=6))
    for _ in range(outs):
        made.append(ball(out=True))
    return made


def test_a_cuts_value_and_spread_are_counted_as_the_engines_count():
    counted = spread_of("strike_rate", tally(balls(dots=2, ones=1, fours=1)))
    assert counted.value == 125.0 and counted.n == 4  # 5 runs off 4 balls
    assert math.isclose(counted.sd, 100 * math.sqrt(2.6875))  # runs 0,0,1,4
    out = spread_of("dismissal_rate", tally(balls(dots=3, outs=1)))
    assert out.value == 0.25 and math.isclose(out.sd, math.sqrt(0.25 * 0.75))
    wide = ball(wides=1)
    economy = spread_of("economy", tally([ball(runs=4), ball(), wide]))
    assert economy.value == 15.0 and economy.n == 2  # 5 conceded off 2 legal balls
    assert spread_of("bowling_strike_rate", tally(balls(dots=5))) is None  # no wicket


def test_the_surprising_fact_ranks_first_and_a_tiny_sample_never():
    usual = Spread(value=130.0, n=2000, sd=150.0)
    spin = z_score(Spread(value=105.0, n=400, sd=140.0), usual)  # a clear difference
    powerplay = z_score(Spread(value=138.0, n=600, sd=150.0), usual)
    tiny = z_score(Spread(value=600.0, n=4, sd=0.0), usual)  # 4 balls, all sixes
    just_enough = z_score(Spread(value=200.0, n=30, sd=200.0), usual)
    assert tiny is None  # under the floor: never a candidate
    assert round(spin, 2) == -3.33 and round(powerplay, 2) == 1.31
    assert abs(just_enough) < abs(spin)  # 30 balls at 200 surprise less than 400 at 105


def test_research_on_a_made_up_squad(tmp_path):
    """A batter: the usual is 130ish; against spin much slower on many balls; at the
    ground very quick on a handful."""
    repo = FakeDeliveryRepository()
    usual = usual_cut("Made Up", BATTER, FIXTURE)
    every = balls(dots=900, ones=600, fours=250, sixes=100, outs=50)  # 1900 balls
    repo.add(usual, every)
    cuts = {}
    for label, cut in cuts_of(BATTER, usual, FIXTURE):
        cuts[label] = cut
    repo.add(
        cuts["against spin"], balls(dots=250, ones=100, fours=20, sixes=5, outs=15)
    )
    repo.add(
        cuts["against pace"], balls(dots=400, ones=300, fours=150, sixes=60, outs=20)
    )
    repo.add(
        cuts["at Shere Bangla National Stadium, Mirpur"], balls(sixes=8, fours=2)
    )  # 10 balls: far too few, however fast
    repo.add(cuts["recently"], balls(dots=40, ones=30, fours=12, sixes=5, outs=3))
    found = research(repo, "Made Up", FIXTURE)
    first = found[0]
    assert first.label == "against spin" and first.metric == "strike_rate"
    assert first.z < -5 and weaker(first)
    labels = []
    for candidate in found:
        labels.append(candidate.label)
    assert "at Shere Bangla National Stadium, Mirpur" not in labels  # 10 balls
    assert first.id == "Made Up | against spin | strike_rate"
    assert first.subject.bowler_type == "spin" and first.usual == usual


def test_a_player_with_too_little_record_has_no_candidates():
    repo = FakeDeliveryRepository()
    repo.add(usual_cut("New Boy", BATTER, FIXTURE), balls(dots=10, fours=5))
    assert research(repo, "New Boy", FIXTURE) == []


def test_the_cuts_of_a_bowler_and_the_league_scope():
    league = Fixture(
        id="fx2",
        mine="",
        other="Mumbai Indians",
        ground="Wankhede Stadium",
        date="2026-04-02",
        competition="Indian Premier League",
        scope="league",
    )
    usual = usual_cut("JJ Bumrah", "bowler", league)
    assert usual.bowler == "JJ Bumrah" and usual.competition == "Indian Premier League"
    labels = []
    for label, _ in cuts_of("bowler", usual, league):
        labels.append(label)
    assert "to left-handers" in labels and "recently" in labels
    assert "against spin" not in labels
    with pytest.raises(ValueError):
        Fixture(
            id="fx3",
            mine="",
            other="A",
            ground="B",
            date="10 Jan",
            competition="C",
        )


def test_an_out_on_a_wide_counts_as_the_engine_counts_it():
    """Stumped off a wide: out, though the wide is no ball faced. The ranking's usual is
    the engine's own (the Phase 6B review found 0.154 ranked where 0.173 is printed)."""
    made = balls(dots=3, outs=1)
    made.append(ball(wides=1, out=True, kind="stumped"))
    counted = spread_of("dismissal_rate", tally(made))
    assert counted.value == measures.dismissal_rate(tally(made)).value == 0.5
    assert counted.n == 4 and math.isclose(counted.sd, 0.5)  # 2 outs, 4 balls faced
    assert spread_of("dismissal_rate", tally([ball(wides=1)])) is None  # none faced
