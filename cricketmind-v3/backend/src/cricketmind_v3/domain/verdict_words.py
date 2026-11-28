"""The verdict in words (Day 108, D-098). The verdict word is chosen by code; any words
written around it must agree with it. "True" never describes an Umpire's call, and
"misleading" never describes a claim that Stands. C4 checks it (its part 4)."""

from cricketmind_v3.domain.faith.text import find_phrases, tokens
from cricketmind_v3.domain.umpire import CANT_REVIEW, OVERTURNED, STANDS, UMPIRES_CALL

LABELS = {
    STANDS: "Stands",
    OVERTURNED: "Overturned",
    UMPIRES_CALL: "Umpire's call",
    CANT_REVIEW: "Can't review",
}

# the words that say each verdict: a text may use only its own verdict's
SAYS = {
    STANDS: ("stands", "true", "correct", "right", "accurate", "holds up"),
    OVERTURNED: ("overturned", "false", "wrong", "incorrect", "not true", "untrue"),
    UMPIRES_CALL: (
        "umpire's call",
        "umpires call",
        "cherry-picked",
        "cherry picked",
        "misleading",
        "fragile",
        "only for",
    ),
    CANT_REVIEW: ("can't review", "cannot review", "cannot be checked", "can't check"),
}


def contradicting(text: str, verdict: str) -> list[str]:
    """The words in the text that say another verdict. A phrase of its own verdict is
    taken out first, so "not true" for an Overturned claim is not read as "true"."""
    words = tokens(text)
    own = SAYS.get(verdict, ())
    covered = set()
    for phrase, start in find_phrases(words, own):
        for place in range(start, start + len(tokens(phrase))):
            covered.add(place)
    found = []
    for other, phrases in SAYS.items():
        if other == verdict:
            continue
        for phrase, start in find_phrases(words, phrases):
            inside = False
            for place in range(start, start + len(tokens(phrase))):
                if place in covered:
                    inside = True
            if not inside and phrase not in found:
                found.append(phrase)
    return found
