"""The tipline (Day 141): fact-checkers run tiplines where the public forwards what they
want checked (Kazemi et al., 2022); this one is a Telegram bot for cricket stats.

A forwarded stat, or a picture of a stat card, goes to Stat Review; the reply gives each
claim's verdict in the Umpire's words, the fairer version when there is one, and a link
to the receipts. A message is read as a claim to check, never obeyed: whatever it says,
it only ever reaches the claim reader as a post. Messages are answered one at a time, in
the order they came, and each chat may send only so many in a while.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from cricketmind_v3.application.ports import CardError
from cricketmind_v3.domain.review_text import review_lines

LIMIT = 5  # messages a chat may send...
WINDOW = 600.0  # ...in ten minutes
MAX_REPLY = 4000  # Telegram allows 4096 characters
HELLO = (
    "Send me a cricket stat, as text or as a picture of a stat card, and I will "
    "review it: every number counted again from the ball-by-ball record."
)
TOO_MANY = "Too many at once: please wait a few minutes and send it again."


@dataclass(frozen=True, kw_only=True)
class Tip:
    chat: int
    message: int
    text: str  # the stat as sent ("" for a picture with no words)
    card: str | None = None  # where a picture of a stat card was saved


class RateLimit:
    """Each chat may send LIMIT messages in WINDOW seconds."""

    def __init__(self, limit: int = LIMIT, window: float = WINDOW) -> None:
        self.limit = limit
        self.window = window
        self.seen: dict[int, list[float]] = {}

    def allows(self, chat: int, now: float) -> bool:
        recent = []
        for when in self.seen.get(chat, []):
            if now - when < self.window:
                recent.append(when)
        if len(recent) >= self.limit:
            self.seen[chat] = recent
            return False
        recent.append(now)
        self.seen[chat] = recent
        return True


def reply_for(state: dict, review_id: str, public_url: str, card: str | None) -> str:
    """The review, short enough for a message: each verdict in the Umpire's words, and
    the link to every receipt."""
    lines = []
    if card is not None:
        lines.append(f'I read the card as: "{card}"')
    verdicts = state.get("verdicts", ())
    if not verdicts:
        lines.append("I found no claim I can check in this message.")
    for verdict in verdicts:
        lines.extend(review_lines(verdict))
    if verdicts:
        lines.append(
            f"Every number, with its receipt: {public_url}/api/reviews/{review_id}"
        )
    text = "\n".join(lines)
    if len(text) > MAX_REPLY:
        text = text[: MAX_REPLY - 1] + "…"
    return text


class Tipline:
    def __init__(
        self,
        # (the text, a review id) -> Stat Review's notebook
        review: Callable[[str, str], dict],
        cards,  # reads a stat card (Day 111); None: pictures are not read
        public_url: str,
        clock: Callable[[], float],
        limit: RateLimit | None = None,
    ) -> None:
        self.review = review
        self.cards = cards
        self.public_url = public_url
        self.clock = clock
        self.limit = limit or RateLimit()

    def handle(self, tip: Tip) -> str:
        """The reply to one message."""
        if not self.limit.allows(tip.chat, self.clock()):
            return TOO_MANY
        text = tip.text
        card = None
        if tip.card is not None:
            if self.cards is None:
                return "I cannot read pictures here yet: please send the stat as text."
            try:
                card = self.cards.read(tip.card)
            except CardError as problem:
                return f"I could not read the card: {problem}."
            text = card
        if not text.strip() or text.strip() == "/start":
            return HELLO
        review_id = "t" + uuid.uuid4().hex[:10]
        state = self.review(text, review_id)
        return reply_for(state, review_id, self.public_url, card)
