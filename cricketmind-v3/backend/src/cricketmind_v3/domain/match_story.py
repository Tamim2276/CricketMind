"""The Match Report's stories, part 1 (Day 138): what code finds in one match, before any
words. Automated sports writing drifts toward narrow, trivial records (Thomson and Reiter,
2020); here code only finds the candidates, and every record and every "first" must Stand
in Stat Review before it is printed (Day 139). The numbers here choose the angle; every
number a report prints comes from the engines, with its receipt.

    result        who won, and by how much
    score         the top two scores of each innings
    milestone     a fifty or a hundred; four wickets or more
    figures       the top two bowlers of each innings
    collapse      four wickets or more for 30 runs or fewer
    big over      20 runs or more off one over
    partnership   50 runs or more for one wicket
"""

from dataclasses import dataclass

from cricketmind_v3.domain.balls import BOWLERS_WICKETS, NOT_DISMISSALS
from cricketmind_v3.domain.matches import MatchInfo

RESULT = "result"
SCORE = "score"
MILESTONE = "milestone"
FIGURES = "figures"
COLLAPSE = "collapse"
BIG_OVER = "big over"
PARTNERSHIP = "partnership"
CAREER_BEST = "career best"  # found with the player's other matches (Day 138)
RECORD = "record"  # found with the rank tool (Day 138)

TOP = 2  # scores and figures kept for each innings
COLLAPSE_WICKETS = 4
COLLAPSE_RUNS = 30
BIG_OVER_RUNS = 20
PARTNERSHIP_RUNS = 50
HAUL = 4  # wickets


@dataclass(frozen=True, kw_only=True)
class BallRow:
    """One delivery, as a story needs it (super overs left out)."""

    innings: int
    over: int  # from 0, as Cricsheet counts
    ball: int
    batting_team: str
    batter: str
    bowler: str
    non_striker: str
    runs_batter: int
    runs_total: int  # with every extra
    wides: int
    noballs: int
    player_out: str | None
    wicket_kind: str | None


@dataclass(frozen=True, kw_only=True)
class MatchStoryData:
    match: MatchInfo
    venue: str
    season: str | None  # "2025/26", as Cricsheet writes it
    winner: str | None
    won_by_runs: int | None
    won_by_wickets: int | None
    result: str | None  # "tie" or "no result"; None when someone won
    balls: tuple[BallRow, ...]
    # (name, register id) of this match's players whose name others share: "Rashid Khan"
    ids: tuple[tuple[str, str], ...] = ()


def as_named(data: MatchStoryData, name: str) -> str:
    """How the engines are asked about a player of this match: by name, or by register
    id when other players share the name (as N3 does, Day 58)."""
    for shared, person_id in data.ids:
        if shared == name:
            return person_id
    return name


@dataclass(frozen=True, kw_only=True)
class Story:
    kind: str
    who: str  # a player, or a team
    team: str  # the side the story is about
    innings: int | None
    numbers: tuple[tuple[str, float], ...]  # counted by code: to choose, never to print
    weight: float  # how big a story it is, for the angle when no model chooses
    words: str  # what happened, for the Orchestrator to choose from


def number(story: Story, name: str) -> float | None:
    for key, value in story.numbers:
        if key == name:
            return value
    return None


def _other(data: MatchStoryData, team: str) -> str:
    if team == data.match.team1:
        return data.match.team2
    return data.match.team1


def result_story(data: MatchStoryData) -> Story:
    if data.winner is None:
        said = data.result or "no result"
        return Story(
            kind=RESULT,
            who=data.match.team1,
            team=data.match.team1,
            innings=None,
            numbers=(),
            weight=10.0,
            words=f"{data.match.team1} v {data.match.team2}: {said}",
        )
    loser = _other(data, data.winner)
    if data.won_by_runs is not None:
        numbers = (("runs", float(data.won_by_runs)),)
        how = f"by {data.won_by_runs} runs"
    else:
        numbers = (("wickets", float(data.won_by_wickets or 0)),)
        how = f"by {data.won_by_wickets} wickets"
    return Story(
        kind=RESULT,
        who=data.winner,
        team=data.winner,
        innings=None,
        numbers=numbers,
        weight=10.0,
        words=f"{data.winner} beat {loser} {how}",
    )


def batting(balls: tuple[BallRow, ...]) -> list[tuple[int, str, str, int, int, bool]]:
    """Each batter's innings: (innings, team, batter, runs, balls faced, out), in the
    order they first faced."""
    order = []
    found = {}
    for row in balls:
        key = (row.innings, row.batter)
        if key not in found:
            found[key] = [row.innings, row.batting_team, row.batter, 0, 0, False]
            order.append(key)
        entry = found[key]
        entry[3] += row.runs_batter
        if row.wides == 0:
            entry[4] += 1
        if row.player_out is not None and row.wicket_kind not in NOT_DISMISSALS:
            out_key = (row.innings, row.player_out)
            if out_key in found:
                found[out_key][5] = True
    innings = []
    for key in order:
        entry = found[key]
        innings.append((entry[0], entry[1], entry[2], entry[3], entry[4], entry[5]))
    return innings


def bowling(balls: tuple[BallRow, ...]) -> list[tuple[int, str, str, int, int, int]]:
    """Each bowler's spell: (innings, the batting side, bowler, wickets, runs conceded,
    legal balls), in the order they first bowled. Conceded: off the bat, wides and
    no-balls, as the economy counts them."""
    order = []
    found = {}
    for row in balls:
        key = (row.innings, row.bowler)
        if key not in found:
            found[key] = [row.innings, row.batting_team, row.bowler, 0, 0, 0]
            order.append(key)
        entry = found[key]
        entry[4] += row.runs_batter + row.wides + row.noballs
        if row.wides == 0 and row.noballs == 0:
            entry[5] += 1
        if row.wicket_kind in BOWLERS_WICKETS:
            entry[3] += 1
    spells = []
    for key in order:
        entry = found[key]
        spells.append((entry[0], entry[1], entry[2], entry[3], entry[4], entry[5]))
    return spells


def by_runs_then_fewer_balls(entry: tuple) -> tuple[int, int]:
    return (-entry[3], entry[4])


def by_wickets_then_fewer_runs(entry: tuple) -> tuple[int, int]:
    return (-entry[3], entry[4])


def top_with_ties(entries: list[tuple], key) -> list[tuple]:
    """The best TOP, and anyone level with the last of them: two bowlers on 2 for 21
    are both told (found on the IPL fixture, Day 138)."""
    kept = []
    for entry in sorted(entries, key=key):
        if len(kept) < TOP or key(entry) == key(kept[-1]):
            kept.append(entry)
        else:
            break
    return kept


def score_stories(data: MatchStoryData) -> list[Story]:
    stories = []
    played = batting(data.balls)
    for innings in (1, 2):
        mine = []
        for entry in played:
            if entry[0] == innings:
                mine.append(entry)
        for entry in top_with_ties(mine, by_runs_then_fewer_balls):
            _, team, batter, runs, faced, out = entry
            shown = f"{runs} off {faced} balls"
            if not out:
                shown = f"{runs} not out off {faced} balls"
            stories.append(
                Story(
                    kind=SCORE,
                    who=batter,
                    team=team,
                    innings=innings,
                    numbers=(("runs", float(runs)), ("balls", float(faced))),
                    weight=3.0 + runs / 50,
                    words=f"{batter} made {shown} for {team}",
                )
            )
        for entry in mine:
            _, team, batter, runs, faced, _out = entry
            if runs >= 100:
                stories.append(
                    Story(
                        kind=MILESTONE,
                        who=batter,
                        team=team,
                        innings=innings,
                        numbers=(("runs", float(runs)), ("balls", float(faced))),
                        weight=10.0,
                        words=f"a hundred for {batter}: {runs} off {faced} balls",
                    )
                )
            elif runs >= 50:
                stories.append(
                    Story(
                        kind=MILESTONE,
                        who=batter,
                        team=team,
                        innings=innings,
                        numbers=(("runs", float(runs)), ("balls", float(faced))),
                        weight=5.0,
                        words=f"a fifty for {batter}: {runs} off {faced} balls",
                    )
                )
    return stories


def figures_stories(data: MatchStoryData) -> list[Story]:
    stories = []
    spells = bowling(data.balls)
    for innings in (1, 2):
        mine = []
        for entry in spells:
            if entry[0] == innings:
                mine.append(entry)
        for entry in top_with_ties(mine, by_wickets_then_fewer_runs):
            _, batting_side, bowler, wickets, conceded, legal = entry
            team = _other(data, batting_side)
            stories.append(
                Story(
                    kind=FIGURES,
                    who=bowler,
                    team=team,
                    innings=innings,
                    numbers=(
                        ("wickets", float(wickets)),
                        ("runs", float(conceded)),
                        ("balls", float(legal)),
                    ),
                    weight=3.0 + wickets,
                    words=f"{bowler} took {wickets} for {conceded} for {team}",
                )
            )
        for entry in mine:
            _, batting_side, bowler, wickets, conceded, legal = entry
            if wickets >= HAUL:
                team = _other(data, batting_side)
                stories.append(
                    Story(
                        kind=MILESTONE,
                        who=bowler,
                        team=team,
                        innings=innings,
                        numbers=(
                            ("wickets", float(wickets)),
                            ("runs", float(conceded)),
                            ("balls", float(legal)),
                        ),
                        weight=4.0 + wickets,
                        words=f"{wickets} wickets for {bowler}, for {conceded} runs",
                    )
                )
    return stories


def falls(data: MatchStoryData, innings: int) -> list[tuple[int, int]]:
    """Each wicket of an innings: (its number, the score when it fell)."""
    score = 0
    found = []
    for row in data.balls:
        if row.innings != innings:
            continue
        score += row.runs_total
        if row.player_out is not None and row.wicket_kind not in NOT_DISMISSALS:
            found.append((len(found) + 1, score))
    return found


def collapse_stories(data: MatchStoryData) -> list[Story]:
    """The worst run of wickets in each innings: the most wickets for the fewest runs,
    counted from the score at the wicket before (0 at the start)."""
    stories = []
    for innings in (1, 2):
        fell = falls(data, innings)
        best = None
        for start in range(len(fell)):
            before = 0
            if start > 0:
                before = fell[start - 1][1]
            for end in range(start + COLLAPSE_WICKETS - 1, len(fell)):
                runs = fell[end][1] - before
                if runs > COLLAPSE_RUNS:
                    break
                lost = end - start + 1
                if best is None or (lost, -runs) > (best[0], -best[1]):
                    best = (lost, runs, before, fell[end][1], start, end)
        if best is None:
            continue
        lost, runs, before, after, start, end = best
        team = _batting_team(data, innings)
        stories.append(
            Story(
                kind=COLLAPSE,
                who=team,
                team=team,
                innings=innings,
                numbers=(
                    ("wickets", float(lost)),
                    ("runs", float(runs)),
                    ("from", float(before)),
                    ("to", float(after)),
                ),
                weight=3.0 + lost,
                words=(
                    f"{team} lost {lost} wickets for {runs} runs, from {before} for "
                    f"{start} to {after} for {end + 1}"
                ),
            )
        )
    return stories


def _batting_team(data: MatchStoryData, innings: int) -> str:
    for row in data.balls:
        if row.innings == innings:
            return row.batting_team
    return ""


def big_over_stories(data: MatchStoryData) -> list[Story]:
    totals = {}
    order = []
    for row in data.balls:
        key = (row.innings, row.over)
        if key not in totals:
            totals[key] = [0, row.bowler, row.batting_team]
            order.append(key)
        totals[key][0] += row.runs_total
    stories = []
    for key in order:
        runs, bowler, team = totals[key]
        if runs >= BIG_OVER_RUNS:
            innings, over = key
            stories.append(
                Story(
                    kind=BIG_OVER,
                    who=bowler,
                    team=team,
                    innings=innings,
                    numbers=(("runs", float(runs)), ("over", float(over + 1))),
                    weight=2.0 + runs / 10,
                    words=f"{team} took {runs} off over {over + 1}, bowled by {bowler}",
                )
            )
    return stories


def partnership_stories(data: MatchStoryData) -> list[Story]:
    """Each partnership of 50 or more: the runs while the same two were together."""
    stories = []
    for innings in (1, 2):
        pair = None
        runs = 0
        faced = 0
        team = ""
        ended = []
        for row in data.balls:
            if row.innings != innings:
                continue
            together = tuple(sorted((row.batter, row.non_striker)))
            if pair is not None and together != pair:
                ended.append((pair, runs, faced))
                runs = 0
                faced = 0
            pair = together
            team = row.batting_team
            runs += row.runs_total
            if row.wides == 0:
                faced += 1
        if pair is not None:
            ended.append((pair, runs, faced))
        for together, runs, faced in ended:
            if runs < PARTNERSHIP_RUNS:
                continue
            one, other = together
            stories.append(
                Story(
                    kind=PARTNERSHIP,
                    who=f"{one} and {other}",
                    team=team,
                    innings=innings,
                    numbers=(("runs", float(runs)), ("balls", float(faced))),
                    weight=2.0 + runs / 25,
                    words=f"{one} and {other} put on {runs} off {faced} balls for {team}",
                )
            )
    return stories


def by_weight(story: Story) -> float:
    return -story.weight


def stories_of(data: MatchStoryData) -> list[Story]:
    """Every candidate this match offers, the biggest first (the result always first)."""
    found = []
    found.extend(score_stories(data))
    found.extend(figures_stories(data))
    found.extend(collapse_stories(data))
    found.extend(big_over_stories(data))
    found.extend(partnership_stories(data))
    found.sort(key=by_weight)
    stories = [result_story(data)]
    stories.extend(found)
    return stories
