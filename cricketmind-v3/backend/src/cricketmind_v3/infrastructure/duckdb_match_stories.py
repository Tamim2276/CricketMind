"""One match's balls, for the Match Report (Day 138): read-only, super overs left out."""

from cricketmind_v3.domain.match_story import BallRow, MatchStoryData
from cricketmind_v3.domain.matches import MatchInfo
from cricketmind_v3.infrastructure.duckdb_matches import as_day
from cricketmind_v3.infrastructure.duckdb_repo import find_person

MATCH = (
    "SELECT match_id, date, team1, team2, competition, gender, match_type, venue, "
    "winner, won_by_runs, won_by_wickets, result, season FROM matches "
    "WHERE match_id = ?"
)
BALLS = (
    "SELECT innings, over, ball_index, batting_team, batter, bowler, non_striker, "
    "runs_batter, runs_total, wides, noballs, player_out, wicket_kind "
    "FROM deliveries WHERE match_id = ? AND NOT super_over "
    "ORDER BY innings, over, ball_index"
)
# the match's players whose name other players share: asked about by register id
SHARED = (
    "SELECT DISTINCT p.name, p.person_id FROM people p WHERE p.match_id = ? "
    "AND p.name IN (SELECT name FROM players GROUP BY name HAVING COUNT(*) > 1) "
    "ORDER BY p.name, p.person_id"
)

# a player's innings, and a bowler's matches, before a day: for a career best
BEST_INNINGS = (
    "WITH mine AS (SELECT d.match_id, d.innings, SUM(d.runs_batter) AS runs "
    "FROM deliveries_full d JOIN matches m ON m.match_id = d.match_id "
    "WHERE d.batter_id = ? AND m.date < CAST(? AS DATE) AND m.match_type = ? "
    "AND m.gender = ? AND NOT d.super_over GROUP BY d.match_id, d.innings) "
    "SELECT MAX(runs), COUNT(*) FROM mine"
)
BEST_SPELL = (
    "WITH mine AS (SELECT d.match_id, SUM(CASE WHEN d.wicket_kind IN ('bowled', "
    "'caught', 'caught and bowled', 'lbw', 'stumped', 'hit wicket') THEN 1 ELSE 0 END) "
    "AS wickets FROM deliveries_full d JOIN matches m ON m.match_id = d.match_id "
    "WHERE d.bowler_id = ? AND m.date < CAST(? AS DATE) AND m.match_type = ? "
    "AND m.gender = ? AND NOT d.super_over GROUP BY d.match_id) "
    "SELECT MAX(wickets), COUNT(*) FROM mine"
)


class DuckDBMatchStories:
    def __init__(self, db) -> None:
        self.db = db

    def match(self, match_id: str) -> MatchStoryData | None:
        row = self.db.execute(MATCH, [match_id]).fetchone()
        if row is None:
            return None
        (
            found_id,
            when,
            team1,
            team2,
            competition,
            gender,
            match_type,
            venue,
            winner,
            won_by_runs,
            won_by_wickets,
            result,
            season,
        ) = row
        balls = []
        for ball in self.db.execute(BALLS, [match_id]).fetchall():
            balls.append(
                BallRow(
                    innings=ball[0],
                    over=ball[1],
                    ball=ball[2],
                    batting_team=ball[3],
                    batter=ball[4],
                    bowler=ball[5],
                    non_striker=ball[6],
                    runs_batter=ball[7],
                    runs_total=ball[8],
                    wides=ball[9],
                    noballs=ball[10],
                    player_out=ball[11],
                    wicket_kind=ball[12],
                )
            )
        return MatchStoryData(
            match=MatchInfo(
                match_id=str(found_id),
                date=as_day(when),
                team1=team1,
                team2=team2,
                competition=competition,
                gender=gender,
                match_type=match_type,
            ),
            venue=venue,
            season=season,
            winner=winner,
            won_by_runs=won_by_runs,
            won_by_wickets=won_by_wickets,
            result=result,
            balls=tuple(balls),
            ids=self._shared(match_id),
        )

    def _shared(self, match_id: str) -> tuple[tuple[str, str], ...]:
        rows = self.db.execute(SHARED, [match_id]).fetchall()
        count = {}
        for name, _ in rows:
            count[name] = count.get(name, 0) + 1
        found = []
        for name, person_id in rows:
            if count[name] == 1:  # two of one name in one match: left as the name
                found.append((name, person_id))
        return tuple(found)

    def best_innings(
        self, player: str, before: str, match_type: str, gender: str
    ) -> tuple[int, int] | None:
        person = find_person(self.db, player)
        if person is None:
            return None
        row = self.db.execute(
            BEST_INNINGS, [person, before, match_type, gender]
        ).fetchone()
        if row is None or row[1] == 0:
            return None
        return int(row[0]), int(row[1])

    def best_spell(
        self, bowler: str, before: str, match_type: str, gender: str
    ) -> tuple[int, int] | None:
        person = find_person(self.db, bowler)
        if person is None:
            return None
        row = self.db.execute(
            BEST_SPELL, [person, before, match_type, gender]
        ).fetchone()
        if row is None or row[1] == 0:
            return None
        return int(row[0]), int(row[1])

    def recent_matches(
        self, competitions: tuple[str, ...], since: str
    ) -> list[MatchInfo]:
        if not competitions:
            return []
        marks = ", ".join(["?"] * len(competitions))
        rows = self.db.execute(
            "SELECT match_id, date, team1, team2, competition, gender, match_type "
            f"FROM matches WHERE competition IN ({marks}) AND date >= CAST(? AS DATE) "
            "ORDER BY date, match_id",
            [*competitions, since],
        ).fetchall()
        found = []
        for match_id, when, team1, team2, competition, gender, match_type in rows:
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
