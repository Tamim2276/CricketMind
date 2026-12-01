"""A dossier as a page and as a printable PDF (Day 137): the same paragraphs for both,
read from the saved dossier. Nothing is written here that the dossier does not hold."""

import html

from cricketmind_v3.domain.dossier import LEAGUE, WINDOW
from cricketmind_v3.infrastructure.plain_pdf import text_pdf


def _receipt_line(receipt: dict) -> str:
    return (
        f"{receipt['engine']} version {receipt['version']}, data "
        f"{receipt['data'][:12]}: {receipt['query']}"
    )


def dossier_paragraphs(data: dict) -> list[tuple[str, str]]:
    """(style, text) for each paragraph, in order."""
    fixture = data["fixture"]
    lines = []
    side = fixture["mine"] or "a fan"
    lines.append(("title", f"Dossier: {fixture['other']}, for {side}"))
    against = fixture["mine"] or "their opponents"
    where = f"{fixture['competition']}, {fixture['ground']}, {fixture['date']}"
    lines.append(("body", f"{fixture['other']} v {against}, {where}."))
    record = "all their T20 matches"
    if fixture["scope"] == LEAGUE:
        record = f"the {fixture['competition']} only"
    since = int(fixture["date"][:4]) - WINDOW
    season = data["season"] or "typed in"
    if not data["squad"]:
        season = "none found"
    about = f"Each player's record: {record}, since {since}. The squad: {season}."
    made = f"Data {data['data'][:12]}; made {data['made']}."
    lines.append(("body", about + " " + made))
    if data.get("changed"):
        lines.append(("heading", "What changed since the last dossier"))
        for change in data["changed"]:
            lines.append(("body", change))
    lines.append(("heading", "The ground"))
    ground = data["ground"]
    lines.append(("body", ground["text"] or f"Nothing to show: {ground['why']}."))
    lines.append(("heading", "The players"))
    if not data["squad"]:
        missing = (
            f"No squad for {fixture['other']}: none was typed in, and the data has no "
            + f"season of theirs in the {fixture['competition']}. Type the squad in to "
            + "study its players."
        )
        lines.append(("body", missing))
    for page in data["players"]:
        chosen = "the most surprising"
        if page["picked_by"] == "model":
            chosen = "chosen by the analyst"
        lines.append(("heading", f"{page['player']} ({chosen})"))
        if not page["facts"]:
            lines.append(("body", "No fact to print."))
        for checked in page["facts"]:
            lines.append(("body", checked["text"]))
            if checked["warning"]:
                lines.append(("small", checked["warning"] + "."))
        for why in page["left_out"]:
            lines.append(("small", f"Not printed: {why}."))
    lines.append(("heading", "The coach's plan"))
    if not data["suggestions"]:
        lines.append(("body", "No suggestion: no fact here Stands well enough."))
    for suggestion in data["suggestions"]:
        lines.append(("body", suggestion))
    lines.append(("heading", "Receipts"))
    for receipt in ground["receipts"]:
        lines.append(("small", _receipt_line(receipt)))
    for page in data["players"]:
        for checked in page["facts"]:
            for receipt in checked["receipts"]:
                lines.append(("small", _receipt_line(receipt)))
    return lines


TAGS = {"title": "h1", "heading": "h2", "body": "p", "small": "p class=small"}
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: Georgia, serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem;
       color: #1d1d1f; background: #fff; line-height: 1.5; }}
h1 {{ font-size: 1.6rem; }} h2 {{ font-size: 1.15rem; margin-top: 1.6rem; }}
.small {{ font-size: 0.85rem; color: #555; }}
@media print {{ body {{ margin: 0; max-width: none; }} }}
</style></head><body>
{body}
</body></html>
"""


def dossier_html(data: dict) -> str:
    parts = []
    title = "Dossier"
    for style, text in dossier_paragraphs(data):
        if style == "title":
            title = text
        tag = TAGS[style]
        closing = tag.split(" ")[0]
        parts.append(f"<{tag}>{html.escape(text)}</{closing}>")
    return PAGE.format(title=html.escape(title), body="\n".join(parts))


def dossier_pdf(data: dict) -> bytes:
    return text_pdf(dossier_paragraphs(data))
