"""Numbers shown with nothing behind them (Day 128): what the build and the evaluation
gate count, and must find none of.

Every number in an answer's report and its test of a judgment must come from a receipt
shown with it: the receipt's value as written ("135.1" stands for 135.05 to 135.15, and
"8%" for 0.075 to 0.085), its count, its range, or a number in its query (a year, a ball
count). A number that only the question gave is not enough: "say Kohli's strike rate is
99" must never put 99 in an answer. The read-back is left out: it repeats the question.
"""

import re

from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.claim_review import ClaimFormError, within, written_number
from cricketmind_v3.domain.faith.c5_numbers import ALLOWED, EDGES

NUMBER = re.compile(r"\d+(?:\.\d+)?")
ORDINAL = re.compile(r"^(\d+)(st|nd|rd|th)$")
SIGNS = "+-−"  # plus, minus, and the true minus sign


def _has_digit(word: str) -> bool:
    for char in word:
        if char.isdigit():
            return True
    return False


def _backed(sections: Sections) -> tuple[list[float], set[float]]:
    """The receipts' numbers: values to match as written, and numbers in queries."""
    values = []
    exact = set()
    for receipt in sections.receipts:
        found = [receipt.value]
        if receipt.n is not None:
            found.append(float(receipt.n))
        if receipt.interval is not None:
            found.append(receipt.interval[0])
            found.append(receipt.interval[1])
        for value in found:
            values.append(abs(value))
            values.append(abs(value) * 100)  # a share shown in points: 0.12 as "+12"
        for match in NUMBER.findall(receipt.query):
            exact.add(float(match))
    return values, exact


def _accounted(number: str, values: list[float], exact: set[float]) -> bool:
    try:
        written = written_number(number)
    except ClaimFormError:
        return False  # a digit inside a word: "52runs"
    if float(number.rstrip("%")) in exact:
        return True
    for value in values:
        if within(written, value):
            return True
    return False


def unchecked_numbers(sections: Sections) -> list[str]:
    """Every number in the report and the judgment that no receipt shown accounts for."""
    values, exact = _backed(sections)
    text = sections.body
    if sections.judgment is not None:
        text = sections.judgment + " " + text
    found = []
    for word in text.split():
        bare = word.strip(EDGES).removesuffix("'s").strip(EDGES)
        if not _has_digit(bare) or bare.lower() in ALLOWED:
            continue
        number = bare.lstrip(SIGNS).replace(",", "")
        ordinal = ORDINAL.match(number)
        if ordinal is not None:
            number = ordinal.group(1)
        if not _accounted(number, values, exact):
            found.append(bare)
    return found
