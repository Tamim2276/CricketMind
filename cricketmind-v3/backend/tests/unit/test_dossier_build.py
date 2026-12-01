"""Days 136-137: a whole dossier in a made-up world. Every ball and number is invented."""

import dataclasses

from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.ports import FakeDeliveryRepository, FakeSquadSource
from cricketmind_v3.application.products.dossier import (
    build_dossier,
    changes,
    ground_page,
    plan_for,
)
from cricketmind_v3.domain import measures
from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.balls import tally
from cricketmind_v3.domain.dossier import BATTER, Fixture, cuts_of, usual_cut
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer
from cricketmind_v3.domain.names import Player, name_list
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.unchecked import unchecked_numbers
from cricketmind_v3.infrastructure.dossier_pages import (
    dossier_html,
    dossier_paragraphs,
    dossier_pdf,
)
from tests.unit.test_dossier_research import balls
from tests.world5 import engines

GROUND = "Shere Bangla National Stadium, Mirpur"
FIXTURE = Fixture(
    id="fx1",
    mine="Rangpur Riders",
    other="Fortune Barishal",
    ground=GROUND,
    date="2027-01-10",
    competition="Bangladesh Premier League",
)
PLAYER = "Iftikhar Ahmed"
BOWLER = "Rashid Khan"
NAMES = cricket_gazetteer({PLAYER: ("Iftikhar",), BOWLER: ("Rashid",)})


def made_up_world(key: str = PLAYER):
    """`key`: how the squad gives the player (a register id when the name is shared)."""
    repo = FakeDeliveryRepository()
    usual = usual_cut(key, BATTER, FIXTURE)
    every = balls(dots=900, ones=600, fours=250, sixes=100, outs=50)
    spin = balls(dots=250, ones=100, fours=20, sixes=5, outs=15)
    against_rashid = balls(dots=30, ones=8, fours=2, outs=3)
    repo.add(usual, every)
    cuts = {}
    for label, cut in cuts_of(BATTER, usual, FIXTURE):
        cuts[label] = cut
    repo.add(cuts["against spin"], spin)
    rashid = dataclasses.replace(usual, bowler=BOWLER)
    repo.add(rashid, against_rashid)
    rows = []
    for subject, made in (
        (usual, every),
        (cuts["against spin"], spin),
        (rashid, against_rashid),
    ):
        rows.append(("strike_rate", subject, measures.strike_rate(tally(made))))
        rows.append(("dismissal_rate", subject, measures.dismissal_rate(tally(made))))
    # the Umpire's nearby cuts: the same balls when the window moves, so the facts
    # are tested (with nothing near them counted, a fact prints only as untested)
    for subject, made in ((cuts["against spin"], spin), (rashid, against_rashid)):
        for since in ("2022", "2023", "2025", "2026", None):
            moved = dataclasses.replace(subject, since=since)
            rows.append(("strike_rate", moved, measures.strike_rate(tally(made))))
            rows.append(("dismissal_rate", moved, measures.dismissal_rate(tally(made))))
    rows.append(
        (
            "sr_vs_average",
            cuts["against spin"],
            Fact(value=-22.0, n=390, interval=(-34.0, -10.0)),
        )
    )
    ground = CricketSubject(
        venue=GROUND, match_format="T20", gender="male", since="2024"
    )
    rows.append(("venue_first_innings_avg", ground, Fact(value=152.0, n=40)))
    rows.append(("venue_chasing_win_share", ground, Fact(value=0.55, n=38)))
    rows.append(
        (
            "venue_wicket_share",
            dataclasses.replace(ground, bowler_type="pace"),
            Fact(value=0.58, n=300),
        )
    )
    rows.append(
        (
            "venue_wicket_share",
            dataclasses.replace(ground, bowler_type="spin"),
            Fact(value=0.42, n=300),
        )
    )
    squads = FakeSquadSource()
    squads.add("Fortune Barishal", "2025/26", [key])
    squads.add("Rangpur Riders", "2025/26", [BOWLER])
    return NewsroomContext(
        engines=engines(*rows), names=NAMES, deliveries=repo, squads=squads
    )


def test_a_dossier_in_a_made_up_world():
    dossier = build_dossier(FIXTURE, made_up_world(), "2026-12-01T10:00:00+00:00")
    assert dossier.season == "2025/26" and dossier.squad == (PLAYER,)
    (page,) = dossier.players
    assert page.picked_by == "rules"
    printed = {}
    for checked in page.facts:
        printed[(checked.candidate.label, checked.candidate.metric)] = checked
    spin = printed[("against spin", "strike_rate")]
    assert spin.status == "printed" and spin.judgment == "a weakness"
    assert spin.text.startswith(
        "Iftikhar Ahmed against spin: a strike rate of 53.8 [D, 390 balls]; usually a "
        "strike rate of 115.8 [D, 1900 balls]; a weakness"
    )
    rashid = printed[("against Rashid Khan", "strike_rate")]
    assert rashid.status == "printed" and "[D, 43 balls]" in rashid.text
    assert dossier.ground.text.startswith(
        f"At {GROUND}: a first-innings average of 152 runs"
    )
    assert (
        "Suggestion: bowl spin to Iftikhar Ahmed. (See Iftikhar Ahmed against spin.)"
        in (dossier.suggestions)
    )
    assert (
        "Suggestion: bring on Rashid Khan when Iftikhar Ahmed bats. (See Iftikhar Ahmed "
        "against Rashid Khan.)"
    ) in dossier.suggestions


def test_every_number_in_a_dossier_has_its_receipt():
    dossier = build_dossier(FIXTURE, made_up_world(), "2026-12-01T10:00:00+00:00")
    for page in dossier.players:
        for checked in page.facts:
            shown = Sections(
                read_back="",
                judgment=None,
                body=checked.text,
                found_nothing=(),
                withheld=(),
                unfinished=(),
                receipts=checked.receipts,
            )
            assert unchecked_numbers(shown) == [], checked.text
    ground = Sections(
        read_back="",
        judgment=None,
        body=dossier.ground.text,
        found_nothing=(),
        withheld=(),
        unfinished=(),
        receipts=dossier.ground.receipts,
    )
    assert unchecked_numbers(ground) == []


def test_the_page_the_pdf_and_what_changed():
    dossier = build_dossier(FIXTURE, made_up_world(), "2026-12-01T10:00:00+00:00")
    data = dataclasses.asdict(dossier)
    paragraphs = dossier_paragraphs(data)
    assert paragraphs[0] == ("title", "Dossier: Fortune Barishal, for Rangpur Riders")
    styles = []
    for style, _ in paragraphs:
        styles.append(style)
    assert "small" in styles  # the receipts
    page = dossier_html(data)
    assert "<h2>The coach&#x27;s plan</h2>" in page and "Suggestion: bowl spin" in page
    assert dossier_pdf(data).startswith(b"%PDF-1.4")
    assert changes(None, data) == ()
    later = dataclasses.asdict(dossier)
    later["players"][0]["facts"] = later["players"][0]["facts"][:1]
    gone = changes(data, later)
    assert gone and gone[0].startswith("No longer printed: Iftikhar Ahmed")


def test_a_plan_points_the_right_way():
    dossier = build_dossier(FIXTURE, made_up_world(), "2026-12-01T10:00:00+00:00")
    spin = dossier.players[0].facts[0]
    quicker = dataclasses.replace(spin.candidate, z=4.0)
    assert plan_for(dataclasses.replace(spin, candidate=quicker)) == (
        "keep spin away from Iftikhar Ahmed"
    )


# Found by the Phase 6B review (2026-12-01)


def test_a_ground_with_too_few_innings_says_why_in_words():
    """C3's own reason has numbers ("8 innings, the floor is 10") with no receipt: the
    page says why in words only."""
    ground = CricketSubject(
        venue=GROUND, match_format="T20", gender="male", since="2024"
    )
    source = engines(
        ("venue_first_innings_avg", ground, Fact(value=152.0, n=8)),
        ("venue_chasing_win_share", ground, Fact(value=0.55, n=38)),
        (
            "venue_wicket_share",
            dataclasses.replace(ground, bowler_type="pace"),
            Fact(value=0.58, n=300),
        ),
        (
            "venue_wicket_share",
            dataclasses.replace(ground, bowler_type="spin"),
            Fact(value=0.42, n=300),
        ),
    )
    page = ground_page(FIXTURE, RoutedSource(source), NAMES)
    assert page.text == "" and page.receipts == ()
    assert page.why == (
        "too few innings at this ground in this window to say how it plays"
    )


def test_a_side_with_no_squad_is_said_so():
    fixture = dataclasses.replace(FIXTURE, other="Barishal Bulls")  # not in the data
    dossier = build_dossier(fixture, made_up_world(), "2026-12-01T10:00:00+00:00")
    assert dossier.squad == () and dossier.players == ()
    data = dataclasses.asdict(dossier)
    texts = []
    for _style, text in dossier_paragraphs(data):
        texts.append(text)
    assert any_in(texts, "The squad: none found.")
    assert any_in(texts, "No squad for Barishal Bulls: none was typed in")


def any_in(texts: list[str], part: str) -> bool:
    for text in texts:
        if part in text:
            return True
    return False


TWO_IFTIKHARS = (
    Player(person_id="aa11bb22", name=PLAYER, aliases=("Iftikhar",), matches=200),
    Player(person_id="cc33dd44", name=PLAYER, matches=3),
    Player(person_id="ee55ff66", name=BOWLER, aliases=("Rashid",), matches=400),
)


def test_a_squad_member_whose_name_others_share():
    """Two players are called Iftikhar Ahmed: the squad gives this one by register id;
    the engines are asked by it, and the page and every sentence say the name."""
    context = dataclasses.replace(
        made_up_world(key="aa11bb22"),
        players=TWO_IFTIKHARS,
        names=cricket_gazetteer(name_list(list(TWO_IFTIKHARS))),
    )
    dossier = build_dossier(FIXTURE, context, "2026-12-01T10:00:00+00:00")
    assert dossier.squad == (PLAYER,)
    (page,) = dossier.players
    assert page.player == PLAYER and len(page.facts) >= 2
    for checked in page.facts:
        assert checked.text.startswith(f"{PLAYER} ") and "aa11bb22" not in checked.text
        assert checked.candidate.subject.player == "aa11bb22"
    assert (
        "Suggestion: bowl spin to Iftikhar Ahmed. (See Iftikhar Ahmed against spin.)"
        in dossier.suggestions
    )


def test_a_typed_name_others_share_is_said_so():
    fixture = dataclasses.replace(FIXTURE, squads={"Fortune Barishal": (PLAYER,)})
    context = dataclasses.replace(made_up_world(), players=TWO_IFTIKHARS)
    dossier = build_dossier(fixture, context, "2026-12-01T10:00:00+00:00")
    (page,) = dossier.players
    assert (
        "several players have this name: type the one you mean by register id"
        in page.left_out
    )
