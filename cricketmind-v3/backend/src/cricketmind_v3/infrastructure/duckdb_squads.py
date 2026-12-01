"""Who plays for a side (Day 135): its players in its latest season of a competition, as
the register names them, or by register id when other players share the name (Day 58).
Squads change every season (auctions, drafts), so only that season counts; a squad typed
in by the user wins over this. Read-only."""

from cricketmind_v3.infrastructure.filters import names_in


class DuckDBSquads:
    def __init__(self, db) -> None:
        self.db = db

    def latest_squad(
        self, team: str, competition: str, gender: str
    ) -> tuple[str | None, list[str]]:
        played, names = names_in("p.team", team)
        (season,) = self.db.execute(
            "SELECT MAX(m.season) FROM people p JOIN matches m ON m.match_id = p.match_id "
            f"WHERE {played} AND m.competition = ? AND m.gender = ?",
            [*names, competition, gender],
        ).fetchone()
        if season is None:
            return None, []
        rows = self.db.execute(
            "SELECT DISTINCT pl.name, pl.person_id, pl.name IN (SELECT name FROM players "
            "GROUP BY name HAVING COUNT(*) > 1) FROM people p "
            "JOIN matches m ON m.match_id = p.match_id "
            "JOIN players pl ON pl.person_id = p.person_id "
            f"WHERE {played} AND m.competition = ? AND m.gender = ? AND m.season = ? "
            "ORDER BY pl.name, pl.person_id",
            [*names, competition, gender, season],
        ).fetchall()
        players = []
        for name, person_id, shared in rows:
            if shared:
                players.append(person_id)  # as N3 does: others have this name
            else:
                players.append(name)
        return str(season), players
