"""The matches by day, on DuckDB (Day 134): what claim watch needs to name the match since
which a claim changed. Read-only."""

import datetime

from cricketmind_v3.domain.matches import MatchInfo
from cricketmind_v3.infrastructure.duckdb_repo import find_person
from cricketmind_v3.infrastructure.filters import names_in

COLUMNS = "m.match_id, m.date, m.team1, m.team2, m.competition, m.gender, m.match_type"


def as_day(value) -> str:
    if isinstance(value, datetime.date):
        return value.isoformat()
    return str(value)[:10]


class DuckDBMatchIndex:
    def __init__(self, db) -> None:
        self.db = db

    def latest_day(self) -> str | None:
        (latest,) = self.db.execute("SELECT MAX(date) FROM matches").fetchone()
        if latest is None:
            return None
        return as_day(latest)

    def days_after(self, day: str) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT date FROM matches WHERE date > ? ORDER BY date",
            [datetime.date.fromisoformat(day)],
        ).fetchall()
        days = []
        for (when,) in rows:
            days.append(as_day(when))
        return days

    def matches_on(
        self, day: str, player: str | None = None, team: str | None = None
    ) -> list[MatchInfo]:
        sql = f"SELECT {COLUMNS} FROM matches m WHERE m.date = ?"
        values = [datetime.date.fromisoformat(day)]
        if player is not None:
            person = find_person(self.db, player)
            if person is None:
                return []
            sql += (
                " AND m.match_id IN (SELECT match_id FROM people WHERE person_id = ?)"
            )
            values.append(person)
        if team is not None:
            one, names = names_in("m.team1", team)
            other, more = names_in("m.team2", team)
            sql += f" AND ({one} OR {other})"
            values.extend(names)
            values.extend(more)
        sql += " ORDER BY m.match_id"
        found = []
        for row in self.db.execute(sql, values).fetchall():
            match_id, when, team1, team2, competition, gender, match_type = row
            found.append(
                MatchInfo(
                    match_id=str(match_id),
                    date=as_day(when),
                    team1=team1,
                    team2=team2,
                    competition=competition,
                    gender=gender,
                    match_type=match_type,
                )
            )
        return found
