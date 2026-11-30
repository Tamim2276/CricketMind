"""Reading a stat card with Tesseract (Day 111): the OCR program, run as a separate
process, with its English and Bengali models. Without Tesseract, every card is refused
with that reason, never guessed.

Tesseract is found on the PATH, or where its Windows installer puts it. Its language
models are read from models/tessdata/ when that folder exists (git-ignored: English from
the installer, Bengali from tesseract-ocr/tessdata_fast), since the install folder needs
an administrator to add a language.
"""

import shutil
import subprocess
from pathlib import Path

from cricketmind_v3.application.ports import CardError

LANGUAGES = "eng+ben"
SECONDS = 60
ROOT = Path(__file__).resolve().parents[4]
TESSDATA = ROOT / "models" / "tessdata"
WINDOWS_DEFAULT = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")


def find_tesseract() -> str | None:
    found = shutil.which("tesseract")
    if found is not None:
        return found
    if WINDOWS_DEFAULT.exists():
        return str(WINDOWS_DEFAULT)
    return None


class TesseractCardReader:
    def __init__(self, tessdata: Path = TESSDATA) -> None:
        self.tessdata = tessdata

    def read(self, image: str) -> str:
        program = find_tesseract()
        if program is None:
            raise CardError("Tesseract is not installed")
        command = [program, image, "stdout", "-l", LANGUAGES]
        if self.tessdata.exists():
            command.extend(["--tessdata-dir", str(self.tessdata)])
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise CardError("Tesseract took too long") from None
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            raise CardError(lines[-1] if lines else "Tesseract failed")
        text = " ".join(done.stdout.split())
        if not text:
            raise CardError("no text could be read from the card")
        return text
