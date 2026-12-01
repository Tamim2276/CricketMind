"""The tipline's loop (Day 141): ask Telegram for new messages, answer each in the order
they came, and write down how far it got after each answer. After a power cut it carries
on from there: a message is never lost, though the last one may be answered twice. A
reply Telegram refuses for good (the user blocked the bot) is passed over; one it could
not be reached for is tried again.

Run it from backend/, with the bot's token in backend/.env (CRICKETMIND_TELEGRAM_TOKEN),
after the exam is locked, like any real answer:
    uv run python scripts/tipline.py
"""

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

from cricketmind_v3.application.products.tipline import Tip, Tipline
from cricketmind_v3.infrastructure.telegram import TelegramBot, TelegramError


def read_offset(path: Path) -> int:
    if not Path(path).exists():
        return 0
    return int(json.loads(Path(path).read_text(encoding="utf-8"))["offset"])


def write_offset(path: Path, offset: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    temporary.write_text(json.dumps({"offset": offset}), encoding="utf-8")
    os.replace(temporary, path)


def tip_of(update: dict, bot: TelegramBot, cards: Path) -> Tip | None:
    """A message as a tip: its text, or its picture saved for the card reader."""
    message = update.get("message")
    if not message or "chat" not in message:
        return None
    text = message.get("text") or message.get("caption") or ""
    card = None
    photos = message.get("photo")
    if photos:
        largest = photos[-1]  # Telegram lists the sizes smallest first
        saved = Path(cards) / f"{update['update_id']}.jpg"
        try:
            card = str(bot.download(largest["file_id"], saved))
        except TelegramError:
            card = None
    return Tip(
        chat=message["chat"]["id"], message=message["message_id"], text=text, card=card
    )


def poll_once(
    bot: TelegramBot,
    tipline: Tipline,
    state: Path,
    cards: Path,
    say: Callable[[str], None] = print,
    wait: int = 30,
) -> int:
    """One round of messages answered; how many there were."""
    offset = read_offset(state)
    updates = bot.updates(offset, wait)
    for update in updates:
        tip = tip_of(update, bot, cards)
        if tip is not None:
            reply = tipline.handle(tip)
            try:
                bot.send(tip.chat, reply, tip.message)
                say(f"answered message {tip.message} in chat {tip.chat}")
            except TelegramError as problem:
                if not problem.refused():
                    raise  # Telegram out of reach: this message is tried again
                # refused for good (the bot was blocked): said, and passed over
                say(f"message {tip.message} in chat {tip.chat} not answered: {problem}")
        write_offset(state, update["update_id"] + 1)  # how far it got
    return len(updates)


def run(
    bot: TelegramBot,
    tipline: Tipline,
    state: Path,
    cards: Path,
    say: Callable[[str], None] = print,
    stop: threading.Event | None = None,
) -> None:
    """Answer until stopped; a failed round is said and tried again."""
    if stop is None:
        stop = threading.Event()
    while not stop.is_set():
        try:
            poll_once(bot, tipline, state, cards, say)
        except TelegramError as problem:
            say(f"Telegram: {problem}; trying again")
            stop.wait(10)
