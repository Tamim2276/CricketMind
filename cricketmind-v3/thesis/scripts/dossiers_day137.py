"""Day 137, done when: a dossier for a BPL fixture and one for an IPL fixture, every
number with its receipt (N-051). The real data, read-only; no model, so code picks the
facts. Run from backend/, after the code is committed:
    uv run python ../thesis/scripts/dossiers_day137.py ../data/day137_dossiers

Writes each dossier as JSON, a page and a PDF into that folder (data/ is not committed),
prints the counts, and writes thesis/results/dossiers_day137.md with a ledger line.
"""

import dataclasses
import json
import sys
import time
from pathlib import Path

import duckdb
from ledger import RESULTS, add_to_ledger, relative, write_safely

from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.products.dossier import build_dossier
from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.dossier import Fixture
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer, gate_gazetteer
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.domain.unchecked import unchecked_numbers
from cricketmind_v3.infrastructure.dossier_pages import dossier_html, dossier_pdf
from cricketmind_v3.infrastructure.duckdb_engines import engines_on
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from cricketmind_v3.infrastructure.duckdb_repo import DuckDBDeliveryRepository
from cricketmind_v3.infrastructure.duckdb_squads import DuckDBSquads
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.players import load_players
from cricketmind_v3.pipeline.teams import load_teams

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
summary = []
db = duckdb.connect("../data/cricket.duckdb", read_only=True)
players = tuple(load_players(db))
grounds = tuple(load_grounds(db))
teams = tuple(load_teams(db))
said = name_list(list(players))
team_names = []
for team in teams:
    team_names.append(team.name)
ground_names = []
for ground in grounds:
    ground_names.append(ground.name)
context = NewsroomContext(
    engines=engines_on(db.cursor()),
    names=cricket_gazetteer(said),
    gate_names=gate_gazetteer(said, tuple(team_names), tuple(ground_names)),
    players=players,
    grounds=grounds,
    shortlist=DuckDBShortlist(db.cursor()),
    deliveries=DuckDBDeliveryRepository(db.cursor()),
    squads=DuckDBSquads(db.cursor()),
)
FIXTURES = (
    Fixture(
        id="fxbpl0000001",
        mine="Fortune Barishal",
        other="Rangpur Riders",
        ground="Shere Bangla National Stadium, Mirpur",
        date="2027-01-10",
        competition="Bangladesh Premier League",
    ),
    Fixture(
        id="fxipl0000001",
        mine="Mumbai Indians",
        other="Chennai Super Kings",
        ground="Wankhede Stadium, Mumbai",
        date="2027-04-01",
        competition="Indian Premier League",
    ),
)
for fixture in FIXTURES:
    started = time.time()
    dossier = build_dossier(fixture, context, "2026-11-30T12:00:00+00:00")
    data = dataclasses.asdict(dossier)
    printed = 0
    warned = 0
    unchecked = []
    for page in dossier.players:
        for checked in page.facts:
            if checked.status == "printed":
                printed += 1
            else:
                warned += 1
            shown = Sections(
                read_back="",
                judgment=None,
                body=checked.text,
                found_nothing=(),
                withheld=(),
                unfinished=(),
                receipts=checked.receipts,
            )
            unchecked.extend(unchecked_numbers(shown))
    ground = Sections(
        read_back="",
        judgment=None,
        body=dossier.ground.text,
        found_nothing=(),
        withheld=(),
        unfinished=(),
        receipts=dossier.ground.receipts,
    )
    unchecked.extend(unchecked_numbers(ground))
    left = 0
    for page in dossier.players:
        left += len(page.left_out)
    receipts = 0
    for page in dossier.players:
        for checked in page.facts:
            receipts += len(checked.receipts)
    receipts += len(dossier.ground.receipts)
    line = (
        f"{fixture.other} ({fixture.competition}): squad {dossier.season}, "
        f"{len(dossier.squad)} players; {printed} facts printed, {warned} with a warning, "
        f"{left} left out; {receipts} receipts; {len(dossier.suggestions)} suggestions; "
        f"numbers with no receipt: {len(unchecked)} {unchecked[:5]}; "
        f"{time.time() - started:.0f} s"
    )
    print(line)
    summary.append("- " + line)
    name = fixture.id
    (OUT / f"{name}.json").write_text(
        json.dumps(data, indent=2, default=str), encoding="utf-8"
    )
    (OUT / f"{name}.html").write_text(dossier_html(data), encoding="utf-8")
    (OUT / f"{name}.pdf").write_bytes(dossier_pdf(data))
db.close()
lines = ["# Two dossiers on the real data (Day 137)", ""]
lines.extend(summary)
text = "\n".join(lines) + "\n"
results = RESULTS / "dossiers_day137.md"
write_safely(results, text)
add_to_ledger(
    {
        "experiment": "Day 137: a BPL and an IPL dossier, every number with its receipt",
        "data": "the real data, read-only; no model (code picks the facts)",
        "script": "thesis/scripts/dossiers_day137.py",
    },
    results,
)
print(f"wrote {relative(results)}")
