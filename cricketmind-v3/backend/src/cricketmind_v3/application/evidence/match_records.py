"""Career bests and records (Day 138): stories that need more than the match itself. A
career best is found from the player's own earlier innings or matches; a record by the
rank tool, on this season of this competition. Both are only candidates: a record is
printed only if it Stands in Stat Review (Day 139)."""

import dataclasses

from cricketmind_v3.application.evidence.ranks import ranking
from cricketmind_v3.application.ports import (
    FactSource,
    FilterError,
    MatchStorySource,
    Shortlist,
)
from cricketmind_v3.domain.match_story import (
    CAREER_BEST,
    FIGURES,
    RECORD,
    SCORE,
    MatchStoryData,
    Story,
    as_named,
    number,
)
from cricketmind_v3.domain.matches import day_after
from cricketmind_v3.domain.ranks import leads_alone
from cricketmind_v3.domain.subject import CricketSubject

MIN_BEFORE = 10  # a "career best" after a handful of innings says little


def career_bests(
    data: MatchStoryData, stories: list[Story], source: MatchStorySource
) -> list[Story]:
    """A score or a haul past the player's best before this match, in this format."""
    found = []
    told = set()
    match = data.match
    for story in stories:
        if story.who in told or story.kind not in (SCORE, FIGURES):
            continue
        who = as_named(data, story.who)
        try:
            if story.kind == SCORE:
                now = number(story, "runs")
                before = source.best_innings(
                    who, match.date, match.match_type, match.gender
                )
                what = "score"
            else:
                now = number(story, "wickets")
                before = source.best_spell(
                    who, match.date, match.match_type, match.gender
                )
                what = "haul"
        except FilterError:
            continue  # two players of this match share the name: not told apart
        if before is None or before[1] < MIN_BEFORE or now is None or now <= before[0]:
            continue
        told.add(story.who)
        best, times = before
        found.append(
            Story(
                kind=CAREER_BEST,
                who=story.who,
                team=story.team,
                innings=story.innings,
                numbers=(
                    ("now", now),
                    ("before", float(best)),
                    ("times", float(times)),
                ),
                weight=6.0,
                words=(
                    f"a career-best {what} for {story.who}: {now:g}, past {best} "
                    f"in {times} earlier"
                ),
            )
        )
    return found


def season_records(
    data: MatchStoryData,
    stories: list[Story],
    shortlist: Shortlist | None,
    source: FactSource,
) -> list[Story]:
    """The match's top scorer and top wicket-taker, if they now lead this season of
    this competition (the rank tool, counting the match itself)."""
    match = data.match
    if match.competition is None or data.season is None or shortlist is None:
        return []
    season = CricketSubject(
        competition=match.competition,
        season=data.season,
        gender=match.gender,
        match_format="T20",
        before=day_after(match.date),
    )
    leaders = []
    for kind, metric, field in (
        (SCORE, "runs", "player"),
        (FIGURES, "wickets", "bowler"),
    ):
        for story in stories:
            if story.kind == kind:
                leaders.append((story, metric, field))
                break  # the stories come biggest first
    found = []
    for story, metric, field in leaders:
        who = as_named(data, story.who)
        asked = dataclasses.replace(season, **{field: who})
        ranked = ranking(metric, asked, shortlist, source)
        if ranked is None or not leads_alone(ranked, who):
            continue  # not first, or level with someone: no "leads"
        found.append(
            Story(
                kind=RECORD,
                who=story.who,
                team=story.team,
                innings=story.innings,
                numbers=(("place", 1.0),),
                weight=7.0,
                words=(
                    f"{story.who} now leads the {match.competition} {data.season} list "
                    f"for {metric}"
                ),
            )
        )
    return found
