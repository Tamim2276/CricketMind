"""The agents choose (Day 136): from the facts code ranked for one player, the analyst
picks up to three worth a coach's time. The model only picks among the facts offered, by
their short ids; code checks the pick. With no model, or a pick that does not fit, the
three most surprising are taken, one for each cut."""

from pydantic import BaseModel, Field

from cricketmind_v3.application.ports import LLM, LLMError
from cricketmind_v3.domain.dossier import Candidate

OFFERED = 8  # the most surprising facts a model is shown, one for each cut
LIMIT = 3  # the facts kept for one player

SYSTEM = (
    "You prepare a dossier for a cricket coach. Below are facts about one player, each "
    "with how far it is from the player's own usual record (z, in standard errors: the "
    "bigger, the more surprising) and on how many balls. Choose up to three a coach can "
    "act on. Prefer what is true of this player over what is true of every player (every "
    "bowler goes for more runs at the death). Answer with the facts' ids only."
)


class PickForm(BaseModel):
    picks: list[str] = Field(description="up to three fact ids, the most useful first")
    why: str = Field(description="one sentence: why these")


def offered(candidates: list[Candidate]) -> list[Candidate]:
    """The most surprising facts, one for each cut (its label and role)."""
    shown = []
    cuts = set()
    for candidate in candidates:
        cut = (candidate.role, candidate.label)
        if cut in cuts:
            continue
        cuts.add(cut)
        shown.append(candidate)
        if len(shown) == OFFERED:
            break
    return shown


def _line(short: str, candidate: Candidate) -> str:
    measure = candidate.metric.replace("_", " ")
    return (
        f"{short}: as a {candidate.role}, {candidate.label}: {measure} "
        f"{candidate.value:.2f} against {candidate.usual_value:.2f} usually "
        f"(z {candidate.z:+.1f}, {candidate.n} balls)"
    )


def choose(
    player: str, candidates: list[Candidate], llm: LLM | None, limit: int = LIMIT
) -> tuple[list[Candidate], str]:
    """Up to `limit` facts, and who chose them: "model" or "rules"."""
    shown = offered(candidates)
    by_rules = shown[:limit]
    if llm is None or not shown:
        return by_rules, "rules"
    lines = [f"The player: {player}. The facts:"]
    by_id = {}
    for number, candidate in enumerate(shown, start=1):
        short = f"d{number}"
        by_id[short] = candidate
        lines.append(_line(short, candidate))
    try:
        form = llm.answer(SYSTEM, "\n".join(lines), PickForm)
    except LLMError:
        return by_rules, "rules"
    chosen = []
    for pick in form.picks:
        candidate = by_id.get(pick.strip())
        if candidate is not None and candidate not in chosen and len(chosen) < limit:
            chosen.append(candidate)
    if not chosen:
        return by_rules, "rules"
    return chosen, "model"
