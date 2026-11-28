"""The cap on model calls (Day 94, invariant I6): at most 60 for one question.

Every node gets a share of what is left. A call past its share fails like a reply that
does not fit, so every part already knows what to do: the planner falls back to rules, a
specialist hands in what it has, the Writer joins in a fixed order, and the answer says
what was not finished.
"""

from pydantic import BaseModel

from cricketmind_v3.application.ports import LLM, LLMError

MODEL_CALL_CAP = 60
SPENT = "the cap of model calls for this question was reached"


class BudgetSpent(LLMError):
    """This part of the run has used every call it was given."""


class Limited:
    """A language model that answers at most `allowed` times, and counts."""

    def __init__(self, llm: LLM, allowed: int) -> None:
        self.llm = llm
        self.allowed = allowed
        self.used = 0

    def answer[Shape: BaseModel](
        self, system: str, prompt: str, shape: type[Shape]
    ) -> Shape:
        if self.used >= self.allowed:
            raise BudgetSpent(SPENT)
        self.used += 1  # a call that fails is still a call
        return self.llm.answer(system, prompt, shape)


def limited(llm: LLM | None, used: int, shares: int = 1) -> Limited | None:
    """The model, held to its share of what is left of the cap."""
    if llm is None:
        return None
    left = max(0, MODEL_CALL_CAP - used)
    return Limited(llm, left // max(1, shares))


def calls_of(llm: Limited | None) -> int:
    if llm is None:
        return 0
    return llm.used
