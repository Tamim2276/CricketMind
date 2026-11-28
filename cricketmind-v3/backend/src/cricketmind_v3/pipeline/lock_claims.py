"""Join the friends' CricClaims files and lock the result (Day 99, D-098): Day 66's lock,
made to take a second set.

Put every friend's CSV in thesis/claims/raw/, unopened. Then, from backend/:
    uv run python -m cricketmind_v3.pipeline.lock_claims

It prints counts, row numbers and the SHA-256, and never a word of a claim, so nobody
reads the set to lock it. Only the known words of a column are ever said (a competition,
a verdict, a language); anything else is "(something else)". If anything is wrong it
names the file and the row, and writes nothing. It refuses to run twice.
"""

import csv
import hashlib
import html
import io
import re
import sys
from pathlib import Path

from cricketmind_v3.pipeline.lock_exam import Row, read_file

ROOT = Path(__file__).resolve().parents[4]
CLAIMS = ROOT / "thesis" / "claims"
FINAL = "cricclaims.csv"
GUIDE = ROOT / "thesis" / "drafts" / "day80_claims_guide.html"
# Claude's practice claims (Day 112): the locked set may not hold one of them
PRACTICE = ROOT / "thesis" / "practice" / "day112_claims.txt"

COLUMNS = (
    "part",
    "id",
    "collector",
    "competition",
    "language",
    "claim",
    "claim_en",
    "source_link",
    "source_type",
    "said_on",
    "true_value",
    "checked_on",
    "verdict",
    "breaking_cut",
    "fair_version",
    "verdict_2",
)
VERDICTS = ("stands", "overturned", "umpires_call", "cant_review")
LANGUAGES = ("en", "bn", "mixed")
SOURCE_TYPES = ("post", "article", "commentary", "fact_check", "made")
ROWS_IN_PART = {"A": 100, "B": 40, "C": 20}
AT_LEAST_IN_A = {"ipl": 30, "bpl": 20}  # the guide's quotas
KNOWN_COMPETITIONS = ("ipl", "bpl", "t20i", "odi", "test", "wpl", "other")
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ClaimsLockedError(ValueError):
    """CricClaims is not locked yet: no run on it before it is."""


def claims_are_locked(folder: Path = CLAIMS) -> bool:
    return (folder / FINAL).exists()


def _cell(row: Row, column: str) -> str:
    return row.cells.get(column, "").strip()


def _where(row: Row) -> str:
    return f"{row.file}, row {row.number}"


def _part(row: Row) -> str:
    return _cell(row, "part").upper()


def _id_number(row: Row) -> int | None:
    found = re.fullmatch(r"([ABC])(\d+)", _cell(row, "id").upper())
    if found is None or found.group(1) != _part(row):
        return None
    return int(found.group(2))


def row_problems(row: Row) -> list[str]:
    """What is wrong with one row. Names columns, never what is written in them."""
    problems = []
    part = _part(row)
    verdict = _cell(row, "verdict").lower()
    if part not in ROWS_IN_PART:
        problems.append(f"{_where(row)}: the part must be A, B or C")
    if _id_number(row) is None:
        problems.append(f"{_where(row)}: the id must be like A1, B1 or C1, in its part")
    if not _cell(row, "claim"):
        problems.append(f"{_where(row)}: no claim")
    if verdict not in VERDICTS:
        problems.append(f"{_where(row)}: the verdict must be one of the four")
    language = _cell(row, "language").lower()
    if language not in LANGUAGES:
        problems.append(f"{_where(row)}: the language must be en, bn or mixed")
    if language in ("bn", "mixed") and not _cell(row, "claim_en"):
        problems.append(f"{_where(row)}: a claim in Bangla needs claim_en")
    if _cell(row, "source_type").lower() not in SOURCE_TYPES:
        problems.append(f"{_where(row)}: source_type is not one of the five")
    for column in ("said_on", "checked_on"):
        if _cell(row, column) and not DAY.match(_cell(row, column)):
            problems.append(f"{_where(row)}: {column} must be YYYY-MM-DD")
    if part in ("A", "C") and not _cell(row, "source_link"):
        problems.append(f"{_where(row)}: no source_link")
    checked = verdict in ("stands", "overturned", "umpires_call")
    unchecked = not _cell(row, "true_value") or not _cell(row, "checked_on")
    if part == "A" and checked and unchecked:
        problems.append(
            f"{_where(row)}: a checked claim needs true_value and checked_on"
        )
    if verdict == "umpires_call" and not _cell(row, "breaking_cut"):
        problems.append(f"{_where(row)}: an umpire's call needs its breaking_cut")
    if part == "B":
        if verdict != "umpires_call":
            problems.append(f"{_where(row)}: every Part B row is umpires_call")
        if not _cell(row, "fair_version"):
            problems.append(f"{_where(row)}: Part B needs its fair_version")
    if part == "C" and verdict != "cant_review":
        problems.append(f"{_where(row)}: every Part C row is cant_review")
    number = _id_number(row)
    second = _cell(row, "verdict_2").lower()
    if number is not None and number % 3 == 0 and second not in VERDICTS:
        problems.append(f"{_where(row)}: rows divisible by 3 need verdict_2")
    if second and second not in VERDICTS:
        problems.append(f"{_where(row)}: verdict_2 must be one of the four")
    return problems


def _plain(text: str) -> str:
    return " ".join(html.unescape(text).lower().split())


def copied_problems(rows: list[Row], guide: Path, practice: Path) -> list[str]:
    """The same claim twice, or one lifted from the guide or from Claude's practice set."""
    taken = ""
    if guide.exists():
        taken += _plain(guide.read_text(encoding="utf-8"))
    practice_claims = set()
    if practice.exists():
        for line in practice.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                practice_claims.add(_plain(line.split("|")[0]))
    problems = []
    seen = {}
    for row in rows:
        claim = _plain(_cell(row, "claim"))
        if not claim:
            continue
        if claim in seen:
            problems.append(f"{_where(row)}: the same claim as {seen[claim]}")
        else:
            seen[claim] = _where(row)
        if claim in taken:
            problems.append(f"{_where(row)}: copied from the guide's examples")
        if claim in practice_claims:
            problems.append(f"{_where(row)}: one of the practice claims")
    return problems


def count_problems(rows: list[Row]) -> list[str]:
    problems = []
    counts = part_counts(rows)
    for part, wanted in ROWS_IN_PART.items():
        if counts[part] != wanted:
            problems.append(f"Part {part} has {counts[part]} rows, not {wanted}")
    in_a = competitions(rows, "A")
    for competition, wanted in AT_LEAST_IN_A.items():
        if in_a.get(competition, 0) < wanted:
            problems.append(
                f"Part A has {in_a.get(competition, 0)} {competition.upper()} claims, "
                f"fewer than {wanted}"
            )
    ids = set()
    for row in rows:
        key = _cell(row, "id").upper()
        if key in ids:
            problems.append(f"{_where(row)}: its id is used by another row")
        ids.add(key)
    return problems


def part_counts(rows: list[Row]) -> dict[str, int]:
    counts = dict.fromkeys(ROWS_IN_PART, 0)
    for row in rows:
        if _part(row) in counts:
            counts[_part(row)] += 1
    return counts


def _known(value: str, known: tuple[str, ...]) -> str:
    # a cell can hold anything someone typed: only the known words are ever said
    value = value.strip().lower()
    if not value:
        return "(left empty)"
    if value in known:
        return value
    return "(something else)"


def competitions(rows: list[Row], part: str | None = None) -> dict[str, int]:
    counts = {}
    for row in rows:
        if part is not None and _part(row) != part:
            continue
        name = _known(_cell(row, "competition"), KNOWN_COMPETITIONS)
        counts[name] = counts.get(name, 0) + 1
    return counts


def counted(rows: list[Row], column: str, known: tuple[str, ...]) -> dict[str, int]:
    counts = {}
    for row in rows:
        name = _known(_cell(row, column), known)
        counts[name] = counts.get(name, 0) + 1
    return counts


def joined_claims(rows: list[Row]) -> bytes:
    """One file: each friend's rows marked w1, w2..., the same bytes on every machine."""
    writers = {}
    for row in rows:
        if row.file not in writers:
            writers[row.file] = f"w{len(writers) + 1}"
    text = io.StringIO(newline="")
    table = csv.writer(text, lineterminator="\n")
    table.writerow(("row", "writer", *COLUMNS))
    for number, row in enumerate(rows, start=1):
        cells = [str(number), writers[row.file]]
        for column in COLUMNS:
            cells.append(_cell(row, column))
        table.writerow(cells)
    return text.getvalue().encode("utf-8")


def lock(
    folder: Path = CLAIMS, guide: Path = GUIDE, practice: Path = PRACTICE, say=print
) -> int:
    """0 if CricClaims is now locked, 1 if not. Says only counts, rows and the SHA."""
    final = folder / FINAL
    if final.exists():
        say(f"{final} already exists: a locked set is never written again")
        return 1
    files = sorted((folder / "raw").glob("*.csv"))
    if not files:
        say(f"no CSV files in {folder / 'raw'}")
        return 1
    rows = []
    problems = []
    for path in files:
        found, wrong = read_file(path, COLUMNS)
        rows.extend(found)
        problems.extend(wrong)
    for row in rows:
        problems.extend(row_problems(row))
    problems.extend(copied_problems(rows, guide, practice))
    problems.extend(count_problems(rows))

    say(f"{len(files)} files, {len(rows)} rows")
    for part, count in part_counts(rows).items():
        say(f"  Part {part}: {count}")
    for name, count in sorted(competitions(rows, "A").items()):
        say(f"  Part A, {name}: {count}")
    for name, count in sorted(counted(rows, "verdict", VERDICTS).items()):
        say(f"  verdict {name}: {count}")
    for name, count in sorted(counted(rows, "language", LANGUAGES).items()):
        say(f"  language {name}: {count}")
    if problems:
        say(f"NOT LOCKED: {len(problems)} problems. Nothing was written.")
        for problem in problems:
            say(f"  {problem}")
        return 1
    content = joined_claims(rows)
    with open(final, "xb") as out:  # "x": never over an existing file
        out.write(content)
    say(f"LOCKED: {final}")
    say(f"SHA-256: {hashlib.sha256(content).hexdigest()}")
    say("Put that SHA-256 in E-059 and commit. Do not open the file until Day 230.")
    return 0


if __name__ == "__main__":
    sys.exit(lock())
