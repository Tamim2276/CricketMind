"""Stat Review, as the API and the tipline both run it (Days 134, 141): the Umpire
reviews a post while the asker waits, and every claim is saved, to be reviewed again
after each refresh (claim watch). Nobody is asked back here: the best reading is used.
The post is data to review, never an instruction to follow."""

import dataclasses

from cricketmind_v3.application.operations.claim_watch import saved_from_verdicts
from cricketmind_v3.application.operations.tracing import Tracing


def review_and_keep(
    graph, context, text: str, said_on: str | None, claims, review_id: str
) -> dict:
    """Stat Review's notebook for this post; its claims saved under `review_id`."""
    context = dataclasses.replace(context, ask_back=False)
    tracing = context.tracing
    if tracing is None:
        tracing = Tracing()
    with tracing.question(review_id, text):
        state = graph.invoke(
            {"post": text, "card": None, "said_on": said_on}, context=context
        )
    until = None
    if context.matches is not None:
        until = context.matches.latest_day()
    saved = saved_from_verdicts(review_id, state.get("verdicts", ()), until)
    if claims is not None:
        claims.save_review(review_id, text, state["answer"], saved)
    return state
