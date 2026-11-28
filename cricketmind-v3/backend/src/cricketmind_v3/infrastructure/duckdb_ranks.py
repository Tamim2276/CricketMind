"""The DuckDB shortlist for rankings and records (Day 102). A quick count, by SQL, of who
might lead a measure under a cut; the engines then count each one exactly, so a rough
edge here can only change who is counted, never a number shown."""

from datetime import date

from cricketmind_v3.application.ports import FilterError
from cricketmind_v3.domain.subject import Subject
from cricketmind_v3.infrastructure.duckdb_repo import BALLS, DuckDBDeliveryRepository
from cricketmind_v3.infrastructure.filters import MATCH_FILTERS, match_condition

# the quick counts, by whom they rank
RUNS = "SUM(d.runs_batter)"
FACED = "SUM(CASE WHEN d.wides = 0 THEN 1 ELSE 0 END)"
OUT = (
    "SUM(CASE WHEN d.player_out = d.batter AND COALESCE(d.wicket_kind, '') "
    "NOT IN ('retired hurt', 'retired not out') THEN 1 ELSE 0 END)"
)
BOWLED = "SUM(CASE WHEN d.wides = 0 AND d.noballs = 0 THEN 1 ELSE 0 END)"
TAKEN = (
    "SUM(CASE WHEN d.wickets > 0 AND COALESCE(d.wicket_kind, '') NOT IN ('run out', "
    "'retired hurt', 'retired not out', 'obstructing the field', 'retired out') "
    "THEN 1 ELSE 0 END)"
)
CONCEDED = "SUM(d.runs_total - d.byes - d.legbyes)"

PLAYERS = {
    # metric: (the score, the count that qualifies)
    "runs": (RUNS, FACED),
    "strike_rate": (f"{RUNS} * 100.0 / NULLIF({FACED}, 0)", FACED),
    "batting_average": (f"{RUNS} * 1.0 / NULLIF({OUT}, 0)", FACED),
}
BOWLERS = {
    "wickets": (TAKEN, BOWLED),
    "economy": (f"{CONCEDED} * 6.0 / NULLIF({BOWLED}, 0)", BOWLED),
    "bowling_strike_rate": (f"{BOWLED} * 1.0 / NULLIF({TAKEN}, 0)", BOWLED),
}
LOWER = ("economy", "bowling_strike_rate")


class DuckDBShortlist:
    def __init__(self, db) -> None:
        self.db = db
        self.balls = DuckDBDeliveryRepository(db)

    def candidates(
        self, metric: str, cut: Subject, who: str, qualify: int, limit: int
    ) -> list[tuple[str, str]]:
        if who == "team":
            return self._teams(cut, qualify, limit)
        table = PLAYERS if who == "player" else BOWLERS
        if metric not in table:
            return []
        score, counted = table[metric]
        person = "d.batter_id" if who == "player" else "d.bowler_id"
        where, values = self.balls._where(cut, player_is="=")
        if where is None:
            return []
        order = "ASC" if metric in LOWER else "DESC"
        sql = (
            f"SELECT {person}, ANY_VALUE(p.name), {score} AS score FROM {BALLS} "
            f"JOIN players p ON p.person_id = {person} "
            f"WHERE {' AND '.join(where)} GROUP BY {person} "
            f"HAVING {counted} >= ? AND {score} IS NOT NULL "
            f"ORDER BY score {order}, {person} LIMIT ?"
        )
        rows = self.db.execute(sql, [*values, qualify, limit]).fetchall()
        found = []
        for person_id, name, _ in rows:
            found.append((person_id, name))
        return found

    def _teams(self, cut: Subject, qualify: int, limit: int) -> list[tuple[str, str]]:
        where = ["m.winner IS NOT NULL"]
        values = []
        for name in MATCH_FILTERS:
            value = getattr(cut, name, None)
            if value:
                condition, more = match_condition(name, value)
                where.append(condition)
                values.extend(more)
        sql = (
            "WITH sides AS ("
            "SELECT m.team1 AS team, m.winner = m.team1 AS won FROM matches m "
            "JOIN match_venues v ON v.match_id = m.match_id WHERE "
            + " AND ".join(where)
            + " UNION ALL "
            "SELECT m.team2, m.winner = m.team2 FROM matches m "
            "JOIN match_venues v ON v.match_id = m.match_id WHERE "
            + " AND ".join(where)
            + ") SELECT team, AVG(CASE WHEN won THEN 1.0 ELSE 0.0 END) AS share "
            "FROM sides GROUP BY team HAVING COUNT(*) >= ? "
            "ORDER BY share DESC, team LIMIT ?"
        )
        rows = self.db.execute(sql, [*values, *values, qualify, limit]).fetchall()
        found = []
        for team, _ in rows:
            found.append((team, team))
        return found

    def first_to(
        self, metric: str, cut: Subject, who: str, mark: float
    ) -> list[tuple[str, str, date]]:
        """The day each one's running total reached the mark, earliest first."""
        if (metric, who) not in (("runs", "player"), ("wickets", "bowler")):
            raise FilterError(f"no record of the first to a total of {metric}")
        person = "d.batter_id" if who == "player" else "d.bowler_id"
        amount = "d.runs_batter" if metric == "runs" else TAKEN.replace("SUM(", "(", 1)
        where, values = self.balls._where(cut, player_is="=")
        if where is None:
            return []
        sql = (
            f"WITH running AS (SELECT {person} AS who, d.date AS day, "
            f"SUM({amount}) OVER (PARTITION BY {person} ORDER BY d.date, d.match_id, "
            f"d.innings, d.over, d.ball_index) AS total FROM {BALLS} "
            f"WHERE {' AND '.join(where)}) "
            "SELECT r.who, ANY_VALUE(p.name), MIN(r.day) AS reached FROM running r "
            "JOIN players p ON p.person_id = r.who WHERE r.total >= ? "
            "GROUP BY r.who ORDER BY reached, r.who"
        )
        rows = self.db.execute(sql, [*values, mark]).fetchall()
        found = []
        for person_id, name, reached in rows:
            found.append((person_id, name, reached))
        return found
