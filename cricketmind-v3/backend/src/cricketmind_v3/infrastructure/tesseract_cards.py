"""Reading a stat card with Tesseract (Day 111): the OCR program, run as a separate
process, with its English and Bengali models. Install Tesseract first (the user's step);
without it, every card is refused with that reason, never guessed."""

import shutil
import subprocess

from cricketmind_v3.application.ports import CardError

LANGUAGES = "eng+ben"
SECONDS = 60


class TesseractCardReader:
    def read(self, image: str) -> str:
        program = shutil.which("tesseract")
        if program is None:
            raise CardError("Tesseract is not installed")
        try:
            done = subprocess.run(
                [program, image, "stdout", "-l", LANGUAGES],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise CardError("Tesseract took too long") from None
        if done.returncode != 0:
            raise CardError(
                done.stderr.strip().splitlines()[-1]
                if done.stderr
                else "Tesseract failed"
            )
        text = " ".join(done.stdout.split())
        if not text:
            raise CardError("no text could be read from the card")
        return text
