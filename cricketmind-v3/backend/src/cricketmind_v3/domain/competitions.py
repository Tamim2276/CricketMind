"""Which league a question or a claim means (Day 101, D-098): "IPL" is the Indian Premier
League, as Cricsheet writes it. Every name here was found in the data (2026-11-28)."""

# what people call a league -> its name in the data
COMPETITIONS = {
    "ipl": "Indian Premier League",
    "indian premier league": "Indian Premier League",
    "bpl": "Bangladesh Premier League",
    "bangladesh premier league": "Bangladesh Premier League",
    "psl": "Pakistan Super League",
    "pakistan super league": "Pakistan Super League",
    "bbl": "Big Bash League",
    "big bash": "Big Bash League",
    "big bash league": "Big Bash League",
    "cpl": "Caribbean Premier League",
    "caribbean premier league": "Caribbean Premier League",
    "lpl": "Lanka Premier League",
    "lanka premier league": "Lanka Premier League",
    "npl": "Nepal Premier League",
    "nepal premier league": "Nepal Premier League",
    "wpl": "Women's Premier League",
    "women's premier league": "Women's Premier League",
    "wbbl": "Women's Big Bash League",
    "women's big bash league": "Women's Big Bash League",
    "sa20": "SA20",
    "ilt20": "International League T20",
    "international league t20": "International League T20",
}


def competition_named(written: str) -> str | None:
    """The data's name for what was written, or None: "IPL" -> Indian Premier League."""
    said = " ".join(written.lower().replace("’", "'").split())
    return COMPETITIONS.get(said)
