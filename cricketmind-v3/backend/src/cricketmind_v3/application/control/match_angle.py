"""The Match Report's agents (Day 139). The Orchestrator chooses the angle: which of the
stories code found lead the report, picked by number. The Writer writes one sentence for
fans for each, every number as a slot ({c1}); code then checks every sentence at the gate,
and a sentence that does not pass is replaced by the plain one code writes. With no
model, the biggest stories lead, and code writes every sentence."""

from pydantic import BaseModel, Field

from cricketmind_v3.application.ports import LLM, LLMError
from cricketmind_v3.domain.match_story import RESULT, Story

SHOWN = 5  # stories in a report, the result among them

ANGLE_SYSTEM = (
    "You edit a cricket match report for fans. Below are the stories code found in one "
    "match, numbered. Choose what leads, then up to three more, by their numbers. The "
    "result is always told. Prefer what decided the match over what only filled it."
)
WRITER_SYSTEM = (
    "You write one sentence of a cricket match report for fans. Use every slot given, "
    "like {c1}, exactly where its number goes, and type no number yourself: the slots "
    "carry every number, with its receipt. No judgment words like best or worst."
)


class AngleForm(BaseModel):
    lead: int = Field(description="the number of the story that leads")
    more: list[int] = Field(description="up to three more story numbers, in order")
    why: str = Field(description="one sentence: why this angle")


class LineForm(BaseModel):
    template: str = Field(description="one sentence, every number as its slot")


def by_rules(stories: list[Story]) -> list[Story]:
    """The result, then the biggest stories, one for each player or side."""
    chosen = []
    seen = set()
    for story in stories:
        if story.kind == RESULT:
            chosen.append(story)
            seen.add(story.who)
            break
    for story in stories:
        if story.kind == RESULT or story.who in seen:
            continue
        chosen.append(story)
        seen.add(story.who)
        if len(chosen) == SHOWN:
            break
    return chosen


def choose_angle(stories: list[Story], llm: LLM | None) -> tuple[list[Story], str]:
    """The stories the report tells, in order, and who chose them."""
    fallback = by_rules(stories)
    if llm is None:
        return fallback, "rules"
    lines = []
    for number, story in enumerate(stories, start=1):
        lines.append(f"{number}: ({story.kind}) {story.words}")
    try:
        form = llm.answer(ANGLE_SYSTEM, "\n".join(lines), AngleForm)
    except LLMError:
        return fallback, "rules"
    numbers = [form.lead]
    numbers.extend(form.more[:3])
    chosen = []
    for number in numbers:
        if 1 <= number <= len(stories) and stories[number - 1] not in chosen:
            chosen.append(stories[number - 1])
    if not chosen:
        return fallback, "rules"
    result = stories[0]
    if result.kind == RESULT and result not in chosen:
        chosen.insert(0, result)  # the result is always told
    return chosen[:SHOWN], "model"


def write_line(llm: LLM | None, story: Story, slots: list[str]) -> str | None:
    """The Writer's sentence for one story; None when there is no model or no reply that
    fits. `slots` describes each slot: "{c1}: 100 runs off 62 balls"."""
    if llm is None:
        return None
    prompt = f"The story: {story.words}.\nThe slots:\n" + "\n".join(slots)
    try:
        form = llm.answer(WRITER_SYSTEM, prompt, LineForm)
    except LLMError:
        return None
    return form.template.strip()
