"""The twelve audiences (Day 90): Version 4's stakeholders keep their voices, as the
people the Writer writes for. A coach's question and a fan's question about the same
batter are researched once, by the same specialists, and written twice.

The question says who it is for ("as a coach", "for my fantasy team"), by the words the
router used (Day 63); a question that says nothing gets the general voice.
"""

from dataclasses import dataclass

from cricketmind_v3.domain.roster import NAMES, STAKEHOLDERS
from cricketmind_v3.domain.routing import propose_by_keywords

EXPLAINER = "N11m"  # rules are written by the Knowledge Agent, not for an audience
GENERAL = "general"


@dataclass(frozen=True, kw_only=True)
class Audience:
    id: str  # "N11b", or "general"
    who: str  # "Coaches"
    voice: str  # the words of its prompt file; empty for the general voice


def audience_ids() -> tuple[str, ...]:
    """The twelve: every stakeholder but the Explainer's."""
    found = []
    for agent in STAKEHOLDERS:
        if agent != EXPLAINER:
            found.append(agent)
    return tuple(found)


def infer_audience(question: str, voices: dict[str, str]) -> Audience:
    """Who the question is for: the first audience its words point to that has a voice;
    the general one otherwise."""
    for agent in propose_by_keywords(question):
        if agent == EXPLAINER:
            continue
        voice = voices.get(agent)
        if voice:
            return Audience(id=agent, who=STAKEHOLDERS[agent], voice=voice)
    return Audience(id=GENERAL, who="anyone", voice="")


def audience_name(audience: Audience) -> str:
    if audience.id == GENERAL:
        return "the general reader"
    return f"{STAKEHOLDERS[audience.id]} (the voice of {NAMES[audience.id]})"
