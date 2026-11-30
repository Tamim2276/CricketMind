"""Day 128 (D-106): the rules reader on the practice wordings of Day 59, without and with
the rule that a lone name with a bowler's measure is the bowler. Scored as Day 59 scored:
the kind and the whole subject, exactly. No model; the database is only read.

Run from backend/, after the code is committed (the ledger notes uncommitted code):
    uv run python ../thesis/scripts/rules_bowling_day128.py ../data/cricket.duckdb

Writes thesis/results/rules_bowling_day128.md, with a line in ledger.jsonl.
"""

import dataclasses
import json
import sys

import duckdb
from ledger import PROJECT, RESULTS, add_to_ledger, relative, write_safely

from cricketmind_v3.application.control.reader import read_question
from cricketmind_v3.domain import reading as reading_module
from cricketmind_v3.domain.faith.gazetteer import cricket_gazetteer
from cricketmind_v3.domain.names import name_list
from cricketmind_v3.pipeline.grounds import load_grounds
from cricketmind_v3.pipeline.players import load_players
from cricketmind_v3.pipeline.teams import load_teams

PRACTICE = PROJECT / "thesis" / "practice"
FILES = ("day59_readings.jsonl", "day59b_readings.jsonl")
OUT = RESULTS / "rules_bowling_day128.md"


def filled(subject) -> dict:
    found = {}
    for field in dataclasses.fields(subject):
        value = getattr(subject, field.name)
        if value is not None:
            found[field.name] = value
    return found


def never(words: list[str]) -> bool:
    return False  # the rule switched off: how the rules read before Day 128


def right(row: dict, got) -> bool:
    return got.kind == row["kind"] and filled(got.subject) == row["expected"]


def main(database: str) -> None:
    db = duckdb.connect(database, read_only=True)
    players = tuple(load_players(db))
    grounds = tuple(load_grounds(db))
    teams = tuple(load_teams(db))
    db.close()
    names = cricket_gazetteer(name_list(list(players)))
    the_rule = reading_module._says_bowling

    def read(row: dict, rule):
        reading_module._says_bowling = rule
        try:
            return read_question(
                row["question"], None, players, names, grounds, teams, row["clip"]
            )
        finally:
            reading_module._says_bowling = the_rule

    lines = [
        "# The rules reader with and without the bowling rule (Day 128, D-106)",
        "",
        "| Practice file | Wordings | Right before | Right after |",
        "|---|---|---|---|",
    ]
    changed = []
    for name in FILES:
        rows = []
        for line in (PRACTICE / name).read_text(encoding="utf-8").splitlines():
            rows.append(json.loads(line))
        before = 0
        after = 0
        for row in rows:
            old = read(row, never)
            new = read(row, the_rule)
            if right(row, old):
                before += 1
            if right(row, new):
                after += 1
            if filled(old.subject) != filled(new.subject):
                changed.append(
                    f"- {row['id']} ({name}): right before {right(row, old)}, "
                    f"right after {right(row, new)}: {row['question']}"
                )
        lines.append(f"| {name} | {len(rows)} | {before} | {after} |")
    lines.append("")
    lines.append("Wordings whose reading changed:")
    lines.extend(changed)
    text = "\n".join(lines) + "\n"
    write_safely(OUT, text)
    add_to_ledger(
        {
            "experiment": "Day 128: the rules reader's bowling rule (D-106)",
            "data": "practice wordings of Day 59; the real registers, read-only",
            "script": "thesis/scripts/rules_bowling_day128.py",
        },
        OUT,
    )
    print(text)
    print(f"wrote {relative(OUT)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
