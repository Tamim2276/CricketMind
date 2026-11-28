"""Teams that change their names (Day 101, D-098): the IPL and the BPL above all.

A franchise can play under several names: Delhi Daredevils became Delhi Capitals. A team
value may hold several names joined by "|", "Delhi Daredevils|Delhi Capitals", and then
counts the matches of every one of them. One name alone counts only its own matches, and
the reading says so (D-078).

The BPL has used 34 names in 12 seasons (N-048). A name used by two sides years apart
(Chittagong Kings, in 2012-2013 and again from 2024) is split by the gap in its years, and
the question is asked back. Which BPL names were one franchise under new owners is not
joined here: that needs a public record for each, and none is guessed (L-100). The names
are grouped by their city, which the names themselves say.
"""

from cricketmind_v3.domain.teams import RENAMED_TEAMS, Team

JOINER = "|"
GAP = 4  # this many years or more without a match: a name used again is another side
# (the BPL's own longest pause, 2013 to 2015 and 2020 to 2022, is two years)

# the BPL's cities, as its team names write them -> one spelling
CITIES = {
    "dhaka": "Dhaka",
    "chittagong": "Chattogram",
    "chattogram": "Chattogram",
    "khulna": "Khulna",
    "rajshahi": "Rajshahi",
    "sylhet": "Sylhet",
    "barisal": "Barishal",
    "barishal": "Barishal",
    "rangpur": "Rangpur",
    "comilla": "Cumilla",
    "cumilla": "Cumilla",
    "noakhali": "Noakhali",
}


def team_names(value: str) -> tuple[str, ...]:
    """The names a team value stands for: one, or several joined by "|"."""
    names = []
    for name in value.split(JOINER):
        name = name.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def joined(names: tuple[str, ...] | list[str]) -> str:
    return JOINER.join(names)


def franchise_names(name: str) -> tuple[str, ...]:
    """Every name of the franchise that played as `name`, oldest first: the renames
    checked by hand (RENAMED_TEAMS); a name never renamed is its own franchise."""
    chain = [name]
    changed = True
    while changed:
        changed = False
        for old, new in RENAMED_TEAMS.items():
            if new == chain[0] and old not in chain:
                chain.insert(0, old)
                changed = True
            if old == chain[-1] and new not in chain:
                chain.append(new)
                changed = True
    return tuple(chain)


def sides(team: Team) -> list[tuple[int, int]]:
    """The spans of years a name was used, split where it went unused for GAP years:
    two sides that shared a name. A team with no years known is one side."""
    if not team.years:
        if team.first_year is None:
            return []
        return [(team.first_year, team.last_year)]
    spans = []
    start = team.years[0]
    last = team.years[0]
    for year in team.years[1:]:
        if year - last >= GAP:
            spans.append((start, last))
            start = year
        last = year
    spans.append((start, last))
    return spans


def city_of(name: str) -> str | None:
    """The city a BPL name is for, or None: "Fortune Barishal" -> Barishal."""
    for word in name.lower().split():
        if word in CITIES:
            return CITIES[word]
    return None


def city_sides(city: str, teams: list[Team]) -> list[Team]:
    """Every side named for this city, oldest first."""
    found = []
    for team in teams:
        if city_of(team.name) == city:
            found.append(team)
    found.sort(key=_first_year)
    return found


def _first_year(team: Team) -> tuple[int, str]:
    return (team.first_year or 0, team.name)
