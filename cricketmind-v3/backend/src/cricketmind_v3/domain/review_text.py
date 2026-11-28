"""Stat Review's answer in words (Days 108-109): written by code from the Umpire's
verdict, so the verdict word is the Umpire's and every number is a counted one, rendered
the way every answer renders it, with its receipt below."""

from cricketmind_v3.domain.readback import subject_words
from cricketmind_v3.domain.render import shown
from cricketmind_v3.domain.umpire import CANT_REVIEW, OVERTURNED, UMPIRES_CALL
from cricketmind_v3.domain.verdict_words import LABELS


def review_lines(verdict, words_shown: dict[str, str] | None = None) -> list[str]:
    """One claim's review: the verdict first, then what was counted and why."""
    claim = verdict.claim
    lines = [f'{claim.id}: "{claim.words}": {LABELS[verdict.verdict]}.']
    if verdict.verdict == CANT_REVIEW:
        lines.append(f"Why: {verdict.reason}.")
        return lines
    measured = verdict.measured
    about = ", ".join(subject_words(claim.subject, words_shown))
    if measured.value is not None:
        lines.append(f"Counted: {shown(claim.metric, measured.value)} ({about}).")
    if measured.place is not None:
        lines.append(f"Counted: place {measured.place} ({about}).")
    if verdict.verdict == OVERTURNED and verdict.true_then:
        lines.append(f"It was true on {claim.said_on}, and is not now.")
    if verdict.share is not None:
        share = round(verdict.share * 100)
        lines.append(f"Its point holds in {share}% of the nearby cuts, by weight.")
    if verdict.verdict == UMPIRES_CALL and verdict.breaking is not None:
        line = f"It breaks {verdict.breaking.label}"
        for cut, counted, _ in verdict.cuts:
            if cut == verdict.breaking and counted.value is not None:
                line += f": {shown(claim.metric, counted.value)}"
        lines.append(line + ".")
    if verdict.verdict == UMPIRES_CALL and verdict.fairer is not None:
        lines.append(f"A fairer version: {verdict.fairer}.")
    return lines


def review_receipts(verdicts) -> list[str]:
    """Each number shown, once: the claim's own count and the breaking cut's."""
    seen = []
    lines = []
    for verdict in verdicts:
        if verdict.measured is None:
            continue
        receipts = list(verdict.measured.receipts)
        for cut, counted, _ in verdict.cuts:
            if cut == verdict.breaking:
                receipts.extend(counted.receipts)
        for receipt in receipts:
            if receipt in seen:
                continue
            seen.append(receipt)
            lines.append(
                f"- {receipt.engine} version {receipt.version}, data {receipt.data[:12]}: "
                f"{receipt.query}"
            )
    if lines:
        lines.insert(0, "Receipts:")
    return lines
