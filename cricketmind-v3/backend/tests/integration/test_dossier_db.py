"""Days 135-137 on the fixture matches: a side's squad from its latest season, a typed
ground turned into the name the engines count by, and a dossier made end to end on real
engines (one IPL match is too little for most facts, and that is said, not hidden)."""

import pytest

from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.products.dossier import build_dossier
from cricketmind_v3.domain.dossier import Fixture, ground_named
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_repo import DuckDBDeliveryRepository
from cricketmind_v3.infrastructure.duckdb_squads import DuckDBSquads
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.players import load_players
from tests.integration.test_duckdb_repo import build

GROUND = "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh"


@pytest.fixture
def db(tmp_path):
    connection = build(tmp_path)
    yield connection
    connection.close()


def test_a_sides_squad_is_its_latest_season(db):
    season, squad = DuckDBSquads(db).latest_squad(
        "Rajasthan Royals", "Indian Premier League", "male"
    )
    assert season == "2026" and len(squad) == 12
    assert "YBK Jaiswal" in squad and "RA Jadeja" in squad
    assert DuckDBSquads(db).latest_squad(
        "Rangpur Riders", "Bangladesh Premier League", "male"
    ) == (None, [])


def test_a_typed_ground_becomes_the_engines_name(db):
    grounds = list(load_grounds(db))
    assert ground_named(GROUND, grounds) == (
        "Maharaja Yadavindra Singh International Cricket Stadium"
    )
    assert ground_named("Lord's, London", grounds) == "Lord's"
    assert ground_named("Rawalpindi", grounds) == "Rawalpindi Cricket Stadium"
    assert ground_named("Nowhere Park", grounds) == "Nowhere Park"


def test_a_dossier_on_real_engines_says_what_it_cannot_show(db):
    players = tuple(load_players(db))
    context = NewsroomContext(
        engines=engines_on(db.cursor()),
        names=cricket_gazetteer(name_list(list(players))),
        players=players,
        grounds=tuple(load_grounds(db)),
        deliveries=DuckDBDeliveryRepository(db.cursor()),
        squads=DuckDBSquads(db),
    )
    fixture = Fixture(
        id="fx1",
        mine="Sunrisers Hyderabad",
        other="Rajasthan Royals",
        ground=GROUND,
        date="2026-06-01",
        competition="Indian Premier League",
    )
    dossier = build_dossier(fixture, context, "2026-11-30T12:00:00+00:00")
    assert dossier.season == "2026" and len(dossier.players) == 12
    assert (
        dossier.fixture.ground
        == "Maharaja Yadavindra Singh International Cricket Stadium"
    )
    # one match is too little: whatever is printed has its receipts, and the ground's
    # page says which count is missing instead of guessing
    for page in dossier.players:
        for checked in page.facts:
            assert checked.receipts
    assert dossier.ground.text == ""
    assert dossier.ground.why.startswith("the engines have no ")
