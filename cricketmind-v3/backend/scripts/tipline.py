"""The tipline (Day 141), live: a Telegram bot that reviews forwarded stats.

From backend/, with the bot's token in backend/.env (CRICKETMIND_TELEGRAM_TOKEN; get one
from Telegram's @BotFather) and Ollama running:
    uv run python scripts/tipline.py
Stop it with Ctrl+C. It refuses to start before the exam is locked, and on prompts and a
model that have not passed the evaluation gate, like the live app.
"""

import sys
import time

from cricketmind_v3.api.settings import load_settings
from cricketmind_v3.application.newsroom.review_build import build_stat_review
from cricketmind_v3.application.products.stat_review import review_and_keep
from cricketmind_v3.application.products.tipline import Tipline
from cricketmind_v3.infrastructure.container import live_container
from cricketmind_v3.infrastructure.prompt_files import PROMPTS
from cricketmind_v3.infrastructure.release_store import require_passing_release
from cricketmind_v3.infrastructure.telegram import TelegramBot
from cricketmind_v3.infrastructure.tesseract_cards import TesseractCardReader
from cricketmind_v3.pipeline.lock_exam import require_locked_exam
from cricketmind_v3.pipeline.tipline import run


def main() -> int:
    settings = load_settings()
    if not settings.telegram_token:
        print("no token: put CRICKETMIND_TELEGRAM_TOKEN in backend/.env first")
        return 1
    require_locked_exam()
    require_passing_release(settings.releases, PROMPTS, settings.model)
    container = live_container(settings)
    graph = build_stat_review()

    def review(text: str, review_id: str) -> dict:
        with container.gpu:  # one model run at a time, whoever asks
            return review_and_keep(
                graph, container.make_context(), text, None, container.claims, review_id
            )

    tipline = Tipline(review, TesseractCardReader(), settings.public_url, time.time)
    bot = TelegramBot(settings.telegram_token, settings.telegram_api)
    print("the tipline is listening; Ctrl+C to stop")
    try:
        run(bot, tipline, settings.tipline / "offset.json", settings.tipline / "cards")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        container.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
