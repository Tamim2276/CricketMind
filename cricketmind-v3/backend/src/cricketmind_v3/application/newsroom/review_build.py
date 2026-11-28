"""The Stat Review graph (Day 109, D-098): a third umpire for cricket stats.

    read the post -> ask back? -> the Umpire reviews every claim -> the answer

The model reads the post (one call, and one for each claim's subject); everything after
is code: the counts, the nearby cuts, the verdict, the fairer version and the words. A
vague claim pauses the run with a question, as in the newsroom (Day 88). Every loop is
bounded: five claims, two questions back, 40 nearby cuts a claim, and the cap of model
calls (I6).
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from cricketmind_v3.application.assurance.umpire import ClaimVerdict, review_claim
from cricketmind_v3.application.control.claim_reader import (
    ClaimReading,
    claim_read_back,
    read_claims,
)
from cricketmind_v3.application.evidence.tools import RoutedSource
from cricketmind_v3.application.newsroom.context import NewsroomContext
from cricketmind_v3.application.newsroom.nodes import MAX_QUESTIONS_BACK, what_to_ask
from cricketmind_v3.application.operations.budget import calls_of, limited
from cricketmind_v3.application.ports import CardError
from cricketmind_v3.domain.review_text import review_lines, review_receipts

# the card; read and ask back, thrice; the Umpire; the answer
REVIEW_STEPS = 1 + 2 * (1 + MAX_QUESTIONS_BACK) + 2


class ReviewState(TypedDict, total=False):
    post: str  # the stat as pasted, and any replies to questions asked back
    card: str | None  # a picture of a stat card, read and confirmed first (Day 111)
    said_on: str | None  # the day it was said, if the user knows it
    visited: Annotated[list[str], operator.add]
    found: ClaimReading
    asked: tuple[str, ...]
    reread: bool
    verdicts: tuple[ClaimVerdict, ...]
    model_calls: Annotated[int, operator.add]
    card_note: str  # why a card could not be reviewed
    answer: str


def _given(runtime: Runtime[NewsroomContext]) -> NewsroomContext:
    if runtime.context is None:
        raise ValueError("Stat Review was run without its context (a NewsroomContext)")
    return runtime.context


def read_card(state: ReviewState, runtime: Runtime[NewsroomContext]) -> dict:
    """Day 111: the card's text is read by a tool, shown back, and confirmed by the user
    before anything is reviewed: a misread digit is caught here (L-098)."""
    card = state.get("card")
    if card is None:
        return {"visited": ["read_card"]}
    context = _given(runtime)
    if context.cards is None:
        return {"visited": ["read_card"], "post": "", "card_note": "no card reader"}
    try:
        text = context.cards.read(card)
    except CardError as error:
        return {"visited": ["read_card"], "post": "", "card_note": str(error)}
    if not context.ask_back:
        why = "a card's text must be confirmed, and this run cannot pause to ask"
        return {"visited": ["read_card"], "post": "", "card_note": why}
    reply = str(interrupt({"confirm": text})).strip()
    if reply.lower() in ("yes", "y", "ok", "correct"):
        return {"visited": ["read_card"], "post": text}
    return {"visited": ["read_card"], "post": reply}  # the user's own correction


def read(state: ReviewState, runtime: Runtime[NewsroomContext]) -> dict:
    context = _given(runtime)
    llm = limited(context.llm, state.get("model_calls", 0))
    found = read_claims(
        state["post"],
        llm,
        context.players,
        context.names,
        context.grounds,
        context.teams,
        state.get("said_on"),
    )
    return {"visited": ["read"], "found": found, "model_calls": calls_of(llm)}


def ask_back(state: ReviewState, runtime: Runtime[NewsroomContext]) -> dict:
    """A claim too vague to check is asked back, at most twice (Day 88's rule)."""
    context = _given(runtime)
    asked = state.get("asked", ())
    text = None
    for reading in state["found"].readings:
        text = what_to_ask(reading)
        if text is not None:
            break
    if text is None or not context.ask_back or len(asked) >= MAX_QUESTIONS_BACK:
        return {"visited": ["ask_back"], "reread": False}
    reply = str(interrupt({"ask": text}))
    return {
        "visited": ["ask_back"],
        "asked": (*asked, f"{text} The user: {reply}"),
        "post": f"{state['post']}\nThe user adds: {reply}",
        "reread": True,
    }


def after_asking(state: ReviewState) -> str:
    return "read" if state.get("reread") else "umpire"


def umpire(state: ReviewState, runtime: Runtime[NewsroomContext]) -> dict:
    """Days 103-107: every claim reviewed by code."""
    context = _given(runtime)
    source = RoutedSource(context.engines, context.perception)
    verdicts = []
    for claim in state["found"].claims:
        verdicts.append(
            review_claim(claim, source, context.shortlist, context.data_begins)
        )
    return {"visited": ["umpire"], "verdicts": tuple(verdicts)}


def answer(state: ReviewState) -> dict:
    """The read-back first, then each verdict, what was set aside, and the receipts."""
    found = state["found"]
    lines = []
    if state.get("card_note"):
        lines.append(f"The card could not be read: {state['card_note']}.")
    if not found.claims:
        lines.append("I found no claim I can check in this post.")
        if found.by != "model":
            lines.append(f"Why: {found.by}.")
    else:
        lines.append(f"I read this post as {len(found.claims)} claim(s):")
        for claim, reading in zip(found.claims, found.readings, strict=True):
            lines.append("- " + claim_read_back(claim, dict(reading.shown)))
    for refused in found.refused:
        lines.append(f"Not reviewed: {refused}.")
    for sentence in found.set_aside:
        lines.append(f'Set aside, nothing to count: "{sentence}".')
    for verdict in state.get("verdicts", ()):
        lines.extend(review_lines(verdict))
    lines.extend(review_receipts(state.get("verdicts", ())))
    return {"visited": ["answer"], "answer": "\n".join(lines)}


def build_stat_review(checkpointer=None):
    graph = StateGraph(ReviewState, context_schema=NewsroomContext)
    graph.add_node("read_card", read_card)
    graph.add_node("read", read)
    graph.add_node("ask_back", ask_back)
    graph.add_node("umpire", umpire)
    graph.add_node("answer", answer)
    graph.add_edge(START, "read_card")
    graph.add_edge("read_card", "read")
    graph.add_edge("read", "ask_back")
    graph.add_conditional_edges("ask_back", after_asking, ["read", "umpire"])
    graph.add_edge("umpire", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=checkpointer)
