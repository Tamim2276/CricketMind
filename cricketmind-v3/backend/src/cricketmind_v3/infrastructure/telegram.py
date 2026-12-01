"""Telegram's Bot API, by hand (Day 141): long polling for messages, sending replies, and
fetching a picture. No new package: the standard library's urllib.

The bot's token is a secret: it is read from the settings (backend/.env, never
committed), sent only to the API, and never written into a log, an error or a trace.
"""

import json
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """Telegram said no, or could not be reached; the token is never in the message."""

    def __init__(self, text: str, status: int | None = None) -> None:
        super().__init__(text)
        self.status = status  # Telegram's error code; None when it was not reached

    def refused(self) -> bool:
        """Telegram will never take this one (the user blocked the bot, the message is
        gone): trying again changes nothing. 429 means wait, so it is not one."""
        if self.status is None:
            return False
        return 400 <= self.status < 500 and self.status != 429


class TelegramBot:
    def __init__(self, token: str, base: str = API, timeout: float = 60.0) -> None:
        self._token = token
        self.base = base.rstrip("/")
        self.timeout = timeout

    def _call(self, method: str, params: dict) -> object:
        url = f"{self.base}/bot{self._token}/{method}"
        body = json.dumps(params).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                answer = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as problem:
            raise TelegramError(
                f"{method}: HTTP {problem.code}", problem.code
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as problem:
            raise TelegramError(f"{method}: {type(problem).__name__}") from None
        if not answer.get("ok"):
            raise TelegramError(
                f"{method}: {answer.get('description', 'refused')}",
                answer.get("error_code", 400),
            )
        return answer["result"]

    def updates(self, offset: int, wait: int = 30) -> list[dict]:
        """The messages waiting, oldest first; Telegram holds the line open up to `wait`
        seconds for one to come (long polling)."""
        found = self._call(
            "getUpdates",
            {"offset": offset, "timeout": wait, "allowed_updates": ["message"]},
        )
        return list(found)

    def send(self, chat: int, text: str, reply_to: int | None = None) -> None:
        params = {"chat_id": chat, "text": text}
        if reply_to is not None:
            params["reply_parameters"] = {"message_id": reply_to}
        self._call("sendMessage", params)

    def download(self, file_id: str, path: Path) -> Path:
        """A picture sent to the bot, saved at path."""
        found = self._call("getFile", {"file_id": file_id})
        url = f"{self.base}/file/bot{self._token}/{found['file_path']}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as response:
                data = response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as problem:
            raise TelegramError(f"download: {type(problem).__name__}") from None
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
        return Path(path)
